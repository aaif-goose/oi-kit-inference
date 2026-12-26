//! Pure checkpoint naming, schemas, and derived-weight recipes for latent-attention decoders.

use std::{collections::BTreeMap, ops::Range};

use oi_kit_inference_checkpoint::schema::{
    matrix_for_linear_format, AlternativeLayoutGroup, CatalogPolicy, GgufCheckpointPlan,
    GgufTensorConstraint, GgufTypeConstraint, LayoutVariant, MatrixScaleNames,
    SafetensorsCheckpointPlan, SafetensorsTensorConstraint, StoredDtypeConstraint, TensorOperation,
};
use oi_kit_inference_checkpoint::{
    expert::{resolve_gated_product_expert_recipes, GatedProductExpertRecipes},
    recipe::RecipeCatalog,
};
use oi_kit_inference_checkpoint::{recipe::DerivedWeightRecipe, store::TensorSelection};
use oi_kit_inference_checkpoint::{LinearFormat, WeightQuantization};

use super::config::{LayerPolicy, MlaMoeArgs};
use oi_kit_inference_nn::{DeclareLogicalParameters, LogicalParameterRole};

pub(crate) mod compressed;
pub(crate) mod expert_sources;
/// Recipes for one independently resident routed expert.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ExpertUnitRecipes {
    /// Fused gate/up projection, optionally restricted to one rank's channels.
    pub gate_up: DerivedWeightRecipe,
    /// Down projection, optionally restricted to one rank's input channels.
    pub down: DerivedWeightRecipe,
}

/// Translates canonical llama.cpp DeepSeek2/V3 tensor names to neutral model
/// parameter identities.
pub fn translate_mla_moe_gguf_weight_name(name: &str) -> String {
    for (source, target) in MLA_MOE_GGUF_ROOTS {
        if name == source || name.starts_with(&format!("{source}.")) {
            return name.replacen(source, target, 1);
        }
    }
    let Some(rest) = name.strip_prefix("blk.") else {
        return name.to_string();
    };
    let Some((layer, parameter)) = rest.split_once('.') else {
        return name.to_string();
    };
    for (source, target) in MLA_MOE_GGUF_EXPERT_PARAMETERS {
        if parameter == source || parameter.starts_with(&format!("{source}.")) {
            let suffix = match parameter.strip_prefix(source).unwrap_or_default() {
                ".weight" => "",
                ".scales" => "_scales",
                ".biases" => "_biases",
                other => other,
            };
            return format!("model.layers.{layer}.{target}{suffix}");
        }
    }
    if matches!(parameter, "exp_probs_b.bias" | "ffn_exp_probs_b.bias") {
        return format!("model.layers.{layer}.mlp.gate.e_score_correction_bias");
    }
    for (source, target) in MLA_MOE_GGUF_PARAMETERS {
        if parameter == source || parameter.starts_with(&format!("{source}.")) {
            return format!(
                "model.layers.{layer}.{}",
                parameter.replacen(source, target, 1)
            );
        }
    }
    name.to_string()
}

const MLA_MOE_GGUF_ROOTS: [(&str, &str); 3] = [
    ("token_embd", "model.embed_tokens"),
    ("output_norm", "model.norm"),
    ("output", "lm_head"),
];

const MLA_MOE_GGUF_EXPERT_PARAMETERS: [(&str, &str); 4] = [
    ("ffn_gate_up_exps", "mlp.experts.gate_up_proj"),
    ("ffn_gate_exps", "mlp.experts.gate_proj"),
    ("ffn_up_exps", "mlp.experts.up_proj"),
    ("ffn_down_exps", "mlp.experts.down_proj"),
];

const MLA_MOE_GGUF_PARAMETERS: [(&str, &str); 20] = [
    ("attn_q", "self_attn.q_proj"),
    ("attn_q_a", "self_attn.q_a_proj"),
    ("attn_q_b", "self_attn.q_b_proj"),
    ("attn_kv_a_mqa", "self_attn.kv_a_proj_with_mqa"),
    ("attn_kv_b", "self_attn.kv_b_proj"),
    ("attn_k_b", "self_attn.k_b_proj"),
    ("attn_v_b", "self_attn.v_b_proj"),
    ("attn_q_a_norm", "self_attn.q_a_layernorm"),
    ("attn_kv_a_norm", "self_attn.kv_a_layernorm"),
    ("attn_output", "self_attn.o_proj"),
    ("attn_norm", "input_layernorm"),
    ("ffn_norm", "post_attention_layernorm"),
    ("ffn_gate", "mlp.gate_proj"),
    ("ffn_up", "mlp.up_proj"),
    ("ffn_down", "mlp.down_proj"),
    ("ffn_gate_shexp", "mlp.shared_experts.gate_proj"),
    ("ffn_up_shexp", "mlp.shared_experts.up_proj"),
    ("ffn_down_shexp", "mlp.shared_experts.down_proj"),
    ("ffn_gate_inp", "mlp.gate"),
    ("rope_freqs", "rope_freqs"),
];

fn mla_moe_gguf_parameter_name(
    parameter: &oi_kit_inference_nn::ParameterSpec,
) -> Result<String, String> {
    let canonical = parameter.id.as_str();
    for (source, target) in MLA_MOE_GGUF_ROOTS {
        if canonical == target || canonical.starts_with(&format!("{target}.")) {
            return Ok(canonical.replacen(target, source, 1));
        }
    }
    if let Some((layer, parameter)) = canonical
        .strip_prefix("model.layers.")
        .and_then(|s| s.split_once('.'))
    {
        if parameter == "mlp.gate.e_score_correction_bias" {
            return Ok(format!("blk.{layer}.exp_probs_b.bias"));
        }
        for (source, target) in MLA_MOE_GGUF_PARAMETERS {
            if parameter == target || parameter.starts_with(&format!("{target}.")) {
                return Ok(format!(
                    "blk.{layer}.{}",
                    parameter.replacen(target, source, 1)
                ));
            }
        }
    }
    Err(format!("unresolved MLA/MoE GGUF declaration {canonical}"))
}

/// Adds canonical fused runtime aliases for translated MLA/MoE GGUF formats.
pub fn normalize_mla_moe_weight_formats<V: Clone>(
    args: &MlaMoeArgs,
    formats: &mut BTreeMap<String, V>,
) {
    for layer in 0..args.layer_schedule.len() {
        let root = format!("model.layers.{layer}.mlp");
        if let Some(format) = formats.get(&format!("{root}.experts.gate_proj")).cloned() {
            formats.insert(format!("{root}.experts.gate_up_proj"), format);
        }
    }
}

/// Derives an MLA/MoE configuration whose physical matrix formats reflect load-time quantization.
pub fn mla_moe_load_time_quantization(
    args: &MlaMoeArgs,
    quantization: WeightQuantization,
) -> Result<MlaMoeArgs, String> {
    quantization.validate().map_err(|error| error.to_string())?;
    args.with_formats(quantization.into(), BTreeMap::new())
        .map_err(|e| e.to_string())
}

/// Applies canonical checkpoint formats to a complete MLA/MoE
/// configuration.
pub fn mla_moe_with_checkpoint_formats(
    args: &MlaMoeArgs,
    mut formats: BTreeMap<String, LinearFormat>,
) -> Result<MlaMoeArgs, String> {
    if args.image.is_some() {
        // The image graph owns its own projection declarations.
        formats.retain(|name, _| {
            !name.starts_with("model.vision_tower.")
                && !name.starts_with("model.multi_modal_projector.")
        });
    }
    normalize_mla_moe_weight_formats(args, &mut formats);
    args.with_formats(args.linear_format, formats)
        .map_err(|e| e.to_string())
}

pub(crate) fn validate_mla_moe_format_references(
    args: &MlaMoeArgs,
) -> Result<(), oi_kit_inference_nn::Error> {
    crate::format_references::validate(
        args.parameters(),
        args.linear_formats
            .iter()
            .map(|(name, format)| (name.as_str(), Some(*format))),
        || {
            let target = args.prediction_target().map_err(|e| e.to_string())?;
            Ok(gguf_format_references(
                mla_moe_gguf_plan(&target)?,
                translate_mla_moe_gguf_weight_name,
                |name| args.linear_format_for(name),
            ))
        },
        || mla_moe_safetensors_plan(args, true),
    )
}

/// Projects primary GGUF matrix references without applying SafeTensors word packing.
pub(crate) fn gguf_format_references(
    plan: GgufCheckpointPlan,
    translate: impl Fn(&str) -> String,
    ordinary_format: impl Fn(&str) -> LinearFormat,
) -> Vec<(String, LinearFormat)> {
    plan.common_tensors
        .into_iter()
        .chain(
            plan.layout_groups
                .into_iter()
                .flat_map(|group| group.variants)
                .flat_map(|variant| variant.tensors),
        )
        .filter_map(|tensor| {
            let name = translate(&tensor.key);
            let format = match tensor.encoding {
                GgufTypeConstraint::OperationClass(TensorOperation::Matrix) => {
                    ordinary_format(&name)
                }
                GgufTypeConstraint::OperationClass(TensorOperation::MxFp4Matrix) => {
                    LinearFormat::MxFp4
                }
                GgufTypeConstraint::OneOf(encodings)
                    if name.contains(".ffn.expert_banks.")
                        && encodings.contains(&oi_kit_inference_gguf::GgmlType::MxFp4) =>
                {
                    match ordinary_format(&name) {
                        LinearFormat::Dense => LinearFormat::MxFp4,
                        format => format,
                    }
                }
                _ => return None,
            };
            Some((name, format))
        })
        .collect()
}

/// Builds the canonical llama.cpp DeepSeek2 GGUF plan. Fused and split MLA
/// KV-B storage are one global alternative layout so a checkpoint cannot mix
/// the two representations across layers.
pub fn mla_moe_gguf_plan(args: &MlaMoeArgs) -> Result<GgufCheckpointPlan, String> {
    args.validate().map_err(|error| error.to_string())?;
    if args.num_nextn_predict_layers != 0 {
        return Err("DeepSeek2 base GGUF does not embed MTP layers".into());
    }
    let statics = &args.parameters().statics;
    let mut tensors = Vec::new();
    add_mla_moe_gguf_declared(&mut tensors, statics.embedding_spec())?;
    add_mla_moe_gguf_declared(&mut tensors, statics.normalization_spec())?;
    add_mla_moe_gguf_declared(
        &mut tensors,
        statics.head_spec().expect("untied MLA/MoE readout"),
    )?;
    let mut fused = Vec::new();
    let mut fused_keys = Vec::new();
    let mut split = Vec::new();
    let mut split_keys = Vec::new();
    for (layer, policy) in args.layer_schedule.iter().copied().enumerate() {
        let root = format!("model.layers.{layer}");
        let block = format!("blk.{layer}");
        for field in ["input_layernorm", "post_attention_layernorm"] {
            let spec = super::specs::normalization_spec(
                args,
                &format!("{root}.{field}.weight"),
                args.hidden_size,
            )
            .map_err(|e| e.to_string())?;
            add_mla_moe_gguf_declared(&mut tensors, &spec)?;
        }
        let attention = super::specs::attention_spec(args, &format!("{root}.self_attn"))
            .map_err(|e| e.to_string())?;
        add_mla_moe_gguf_declared(&mut tensors, &attention.query)?;
        add_mla_moe_gguf_declared(&mut tensors, &attention.kv_a)?;
        add_mla_moe_gguf_declared(&mut tensors, &attention.kv_norm)?;
        add_mla_moe_gguf_declared(&mut tensors, &attention.output)?;
        let fused_key = format!("{block}.attn_kv_b.weight");
        fused_keys.push(fused_key.clone());
        fused.push(gguf_tensor(
            fused_key,
            vec![
                attention
                    .geometry
                    .reconstruction_width()
                    .map_err(|e| e.to_string())? as usize,
                attention.geometry.latent_dimensions() as usize,
            ],
            TensorOperation::Matrix,
        ));
        // The key bank maps each head's non-rotary query into latent space.
        // The value bank maps the attention result back to value space.
        for (local, shape) in [
            (
                "attn_k_b.weight",
                vec![
                    attention.geometry.heads() as usize,
                    attention.geometry.latent_dimensions() as usize,
                    attention.geometry.non_positional_dimensions() as usize,
                ],
            ),
            (
                "attn_v_b.weight",
                vec![
                    attention.geometry.heads() as usize,
                    attention.geometry.value_dimensions() as usize,
                    attention.geometry.latent_dimensions() as usize,
                ],
            ),
        ] {
            let key = format!("{block}.{local}");
            split_keys.push(key.clone());
            split.push(gguf_tensor(key, shape, TensorOperation::Matrix));
        }
        if policy == LayerPolicy::SparseMoe {
            let moe = super::mla_moe::routed_spec(args, layer, None).map_err(|e| e.to_string())?;
            add_mla_moe_gguf_declared(&mut tensors, &moe.parameters.selector)?;
            add_mla_moe_gguf_declared(&mut tensors, &moe.shared)?;
            let bank = &moe.parameters.experts;
            let source = bank
                .packed_parameters()
                .map_err(|error| error.to_string())?;
            let read = source.unfused_shape();
            let mut rows = vec![("ffn_down_exps.weight", source.down().shape.clone())];
            if args.fused_gate_up {
                rows.push(("ffn_gate_up_exps.weight", source.gate_up().shape.clone()));
            } else {
                rows.extend([
                    ("ffn_gate_exps.weight", read.clone()),
                    ("ffn_up_exps.weight", read),
                ]);
            }
            for (local, shape) in rows {
                tensors.push(gguf_tensor(
                    format!("{block}.{local}"),
                    shape,
                    TensorOperation::Matrix,
                ));
            }
        } else {
            let parameters = super::specs::dense_parameters(args, &format!("{root}.mlp"))
                .map_err(|e| e.to_string())?;
            add_mla_moe_gguf_declared(&mut tensors, &parameters)?;
        }
    }
    let layouts = vec![AlternativeLayoutGroup {
        id: "DeepSeek2 MLA KV-B storage".into(),
        required: true,
        variants: vec![
            LayoutVariant {
                id: "fused".into(),
                tensors: fused,
                discriminator_keys: fused_keys,
            },
            LayoutVariant {
                id: "split".into(),
                tensors: split,
                discriminator_keys: split_keys,
            },
        ],
    }];
    let mut policy = CatalogPolicy::strict();
    policy.allowed_prefixes.push("rope_freqs.".into());
    GgufCheckpointPlan::new("DeepSeek2 GGUF", tensors, layouts, policy)
        .map_err(|error| error.to_string())
}

/// Decodes split KV projections and expert pairs without a common block layout.
/// Matching encoded gate/up tensors concatenate along complete rows. Keeping
/// them packed also avoids expanding an entire expert bank into F32 before fusion.
pub(crate) fn prepare_mla_gguf_recipes(
    checkpoint: &oi_kit_inference_gguf::Checkpoint,
) -> Result<Option<oi_kit_inference_gguf::Checkpoint>, oi_kit_inference_gguf::Error> {
    use oi_kit_inference_gguf::QuantizedTensorRepresentation;

    let mut inputs = Vec::new();
    let mut experts = BTreeMap::new();
    for shard in checkpoint.shards() {
        for tensor in shard.tensors() {
            let desc = tensor.descriptor();
            let Some((layer, projection)) = desc
                .name
                .strip_suffix(".weight")
                .and_then(|name| name.rsplit_once('.'))
            else {
                continue;
            };
            if !desc
                .ggml_type
                .block_and_bytes()
                .is_ok_and(|(values, _)| values > 1)
            {
                continue;
            }
            match projection {
                "attn_k_b" | "attn_v_b" => inputs.push(desc.name.clone()),
                "ffn_gate_exps" | "ffn_up_exps" => {
                    let pair = experts.entry(layer).or_insert([None, None]);
                    let index = usize::from(projection == "ffn_up_exps");
                    let format = tensor
                        .is_encoded()
                        .then_some((desc.ggml_type, shard.endian()));
                    pair[index] = Some((&desc.name, format));
                }
                _ => {}
            }
        }
    }
    for pair in experts.into_values() {
        if matches!(pair, [Some((_, Some(gate))), Some((_, Some(up)))] if gate == up) {
            continue;
        }
        inputs.extend(pair.into_iter().flatten().map(|(name, _)| name.clone()));
    }
    if inputs.is_empty() {
        return Ok(None);
    }
    checkpoint
        .clone()
        .into_tensor_representation(inputs, QuantizedTensorRepresentation::DecodedF32)
        .map(Some)
}

fn add_mla_moe_gguf_declared(
    tensors: &mut Vec<GgufTensorConstraint>,
    spec: &impl DeclareLogicalParameters,
) -> Result<(), String> {
    for parameter in spec.logical_parameters().map_err(|e| e.to_string())? {
        tensors.push(gguf_tensor(
            mla_moe_gguf_parameter_name(parameter.parameter)?,
            parameter.shape,
            declared_operation(parameter.role),
        ));
    }
    Ok(())
}

/// Returns the complete neutral recipe catalog for one MLA/MoE unit.
pub fn mla_moe_unit_recipes<C: RecipeCatalog + ?Sized>(
    catalog: &C,
    args: &MlaMoeArgs,
    layer: usize,
    include_experts: bool,
) -> Result<BTreeMap<String, DerivedWeightRecipe>, String> {
    args.validate().map_err(|error| error.to_string())?;
    let target = count(args.num_hidden_layers, "target layer count")?;
    let prediction = count(args.num_nextn_predict_layers, "prediction layer count")?;
    let total = target
        .checked_add(prediction)
        .ok_or_else(|| "MLA/MoE layer count overflowed".to_string())?;
    if layer >= total {
        return Err(format!(
            "MLA/MoE unit {layer} is outside {total} declared layers"
        ));
    }
    let mut recipes = BTreeMap::new();
    if args.static_fp8 {
        super::scales::projections(&mut recipes, args, catalog, layer)?;
    }
    if args.compressed_tensors {
        let root = format!("model.layers.{layer}");
        let block = args
            .parameters()
            .block(&root)
            .map_err(|error| error.to_string())?;
        compressed::projection_recipes(&mut recipes, &block.attention)?;
        if let Some(dense) = &block.dense {
            compressed::projection_recipes(&mut recipes, dense)?;
        }
        if let Some(routed) = &block.routed {
            compressed::projection_recipes(&mut recipes, &routed.shared)?;
        }
        if layer >= target {
            let prediction =
                super::specs::prediction_spec(args, &root).map_err(|error| error.to_string())?;
            compressed::projection_recipes(&mut recipes, &prediction)?;
        }
    }
    if args.split_kv {
        let root = format!("model.layers.{layer}.self_attn");
        for (gguf, mlx, logical) in MLA_HEAD_PROJECTIONS {
            for suffix in ["weight", "scales", "biases"] {
                let name = format!("{root}.{logical}.{suffix}");
                let raw = if args.layout == super::config::MlaLayout::GlmMlx {
                    format!("{root}.{mlx}.{suffix}")
                } else {
                    format!("blk.{layer}.{gguf}.{suffix}")
                };
                let (source, metadata) = match catalog.tensor_metadata(&name) {
                    Ok(metadata) => (name.clone(), metadata),
                    Err(_) => match catalog.tensor_metadata(&raw) {
                        Ok(metadata) => (raw, metadata),
                        Err(error) if suffix == "weight" => return Err(error.to_string()),
                        Err(_) => continue,
                    },
                };
                let [heads, rows, width] = metadata.logical_shape.as_slice() else {
                    return Err(format!("invalid head projection shape for {source}"));
                };
                let rows = heads
                    .checked_mul(*rows)
                    .ok_or("head projection row count overflow")?;
                recipes.insert(
                    name,
                    DerivedWeightRecipe::Reshape {
                        input: Box::new(DerivedWeightRecipe::source(source, TensorSelection::Full)),
                        shape: vec![rows, *width],
                    },
                );
            }
        }
    }

    if include_experts
        && (layer >= target || args.layer_schedule.get(layer) == Some(&LayerPolicy::SparseMoe))
    {
        let expert = mla_moe_expert_recipes(catalog, args, layer)?;
        recipes.extend(super::scales::expert_recipes(
            args, layer, catalog, &expert,
        )?);
    }
    Ok(recipes)
}

// Physical head-bank names in GGUF and MLX-LM, followed by the shared logical name.
const MLA_HEAD_PROJECTIONS: [(&str, &str, &str); 2] = [
    ("attn_k_b", "embed_q", "k_b_proj"),
    ("attn_v_b", "unembed_out", "v_b_proj"),
];

pub(crate) fn mla_moe_static_recipes(
    args: &MlaMoeArgs,
) -> Result<BTreeMap<String, DerivedWeightRecipe>, String> {
    let mut recipes = BTreeMap::new();
    if args.compressed_tensors {
        let readout = args
            .parameters()
            .statics
            .head_spec()
            .expect("untied GLM head");
        compressed::projection_recipes(&mut recipes, readout)?;
    }
    Ok(recipes)
}

/// Resolves independent, split-bank, or fused MLA/MoE experts into the one packed
/// gate/up and down representation consumed by the neutral expert operator.
pub fn mla_moe_expert_recipes<C: RecipeCatalog + ?Sized>(
    catalog: &C,
    args: &MlaMoeArgs,
    layer: usize,
) -> Result<GatedProductExpertRecipes, String> {
    let total = count(
        args.num_hidden_layers + args.num_nextn_predict_layers,
        "MLA/MoE layer count",
    )?;
    if layer >= total {
        return Err(format!(
            "MLA/MoE expert layer {layer} is outside {total} layers"
        ));
    }
    let bank = super::mla_moe::expert_bank_spec(args, layer).map_err(|error| error.to_string())?;
    let source = bank
        .packed_parameters()
        .map_err(|error| error.to_string())?;
    let root = format!("model.layers.{layer}.mlp.experts");
    let mut names = expert_sources::mla_moe_names(&source, &root);
    if args.mlx_switch_mlp {
        let root = format!("model.layers.{layer}.mlp.switch_mlp");
        names.separate_gate = format!("{root}.gate_proj.weight");
        names.separate_up = format!("{root}.up_proj.weight");
        names.separate_down = format!("{root}.down_proj.weight");
    }
    if let Some(physical) = args.source_name {
        let remap = |name: &mut String| -> Result<(), String> {
            if catalog.tensor_metadata(name).is_err() {
                *name = physical(name)?;
            }
            Ok(())
        };
        if args.mlx_switch_mlp {
            remap(&mut names.separate_gate)?;
            remap(&mut names.separate_up)?;
            remap(&mut names.separate_down)?;
        } else if args.independent_experts {
            for expert in &mut names.independent {
                for key in [&mut expert.gate, &mut expert.up, &mut expert.down] {
                    remap(key)?;
                }
            }
        } else {
            remap(&mut names.packed_gate_up)?;
            remap(&mut names.packed_down)?;
        }
    }
    if args.compressed_tensors {
        for expert in &mut names.independent {
            for name in [&mut expert.gate, &mut expert.up, &mut expert.down] {
                if args.linear_format_for(name) == LinearFormat::NvFp4 {
                    *name = format!("{}.weight_packed", compressed::stem(name)?);
                }
            }
        }
    }
    resolve_gated_product_expert_recipes(catalog, &names).map_err(|error| error.to_string())
}

/// Derives one independently resident expert from a canonical routed bank.
///
/// When `intermediate` is present, its semantic range is applied independently
/// to the gate and up segments and to the down-projection input axis. This is
/// the recipe counterpart of the architecture's `PartitionedSegments` plan;
/// concrete backends only materialize the recipes returned here.
pub fn expert_unit_recipes<C: RecipeCatalog + ?Sized>(
    catalog: &C,
    bank: &GatedProductExpertRecipes,
    expert: usize,
    intermediate: Option<Range<usize>>,
) -> Result<ExpertUnitRecipes, String> {
    let expert_selection = TensorSelection::Range {
        axis: 0,
        start: expert,
        end: expert
            .checked_add(1)
            .ok_or_else(|| "expert index overflowed".to_string())?,
    };
    let mut gate_up = oi_kit_inference_runtime::select_parameter_recipe(
        catalog,
        &bank.target_gate_up,
        &bank.gate_up,
        Some(std::slice::from_ref(&expert_selection)),
    )
    .map_err(|error| error.to_string())?;
    let mut down = oi_kit_inference_runtime::select_parameter_recipe(
        catalog,
        &bank.target_down,
        &bank.down,
        Some(std::slice::from_ref(&expert_selection)),
    )
    .map_err(|error| error.to_string())?;

    if let Some(intermediate) = intermediate {
        let metadata = gate_up.infer(catalog).map_err(|error| error.to_string())?;
        let fused = *metadata
            .shape()
            .get(1)
            .ok_or_else(|| "expert gate/up recipe is not rank three".to_string())?;
        if fused % 2 != 0 || intermediate.start >= intermediate.end || intermediate.end > fused / 2
        {
            return Err(format!(
                "expert intermediate range {intermediate:?} is outside 0..{}",
                fused / 2
            ));
        }
        let width = fused / 2;
        gate_up = oi_kit_inference_runtime::select_parameter_recipe(
            catalog,
            &bank.target_gate_up,
            &gate_up,
            Some(&[
                TensorSelection::Range {
                    axis: 1,
                    start: intermediate.start,
                    end: intermediate.end,
                },
                TensorSelection::Range {
                    axis: 1,
                    start: width + intermediate.start,
                    end: width + intermediate.end,
                },
            ]),
        )
        .map_err(|error| error.to_string())?;
        down = oi_kit_inference_runtime::select_parameter_recipe(
            catalog,
            &bank.target_down,
            &down,
            Some(&[TensorSelection::Range {
                axis: 2,
                start: intermediate.start,
                end: intermediate.end,
            }]),
        )
        .map_err(|error| error.to_string())?;
    }

    Ok(ExpertUnitRecipes { gate_up, down })
}

/// Builds the complete MLA/MoE schedule for independently resident routed experts.
pub fn mla_moe_expert_residency_catalog<C: RecipeCatalog + ?Sized>(
    catalog: &C,
    args: &MlaMoeArgs,
    intermediate: Option<Range<usize>>,
) -> Result<crate::ExpertResidencyCatalog, String> {
    let (_, layout) = super::parallel::execution_layout(
        count(args.num_hidden_layers, "MLA/MoE target layer count")?,
        count(
            args.num_nextn_predict_layers,
            "MLA/MoE prediction layer count",
        )?,
    )
    .map_err(|error| error.to_string())?;
    let mut units = Vec::new();
    for (layer, declared) in
        super::mla_moe::expert_bank_specs(args).map_err(|error| error.to_string())?
    {
        let (owner, owner_unit) =
            super::expert_unit_owner(&layout, layer).map_err(|error| error.to_string())?;
        let unit_path = format!("model.layers.{layer}");
        let bank = mla_moe_expert_recipes(catalog, args, layer)?;
        let source = declared
            .packed_parameters()
            .map_err(|error| error.to_string())?;
        append_expert_residency_units(
            &mut units,
            catalog,
            layer,
            &owner,
            owner_unit,
            &unit_path,
            source.group_count(),
            &bank,
            super::scales::expert_recipes(args, layer, catalog, &bank)?,
            intermediate.clone(),
            source.encodings().map_err(|error| error.to_string())?,
        )?;
    }
    crate::ExpertResidencyCatalog::new(units)
        .and_then(|residency| residency.with_inferred_byte_geometry(catalog))
        .map_err(|error| error.to_string())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn append_expert_residency_units<C: RecipeCatalog + ?Sized>(
    units: &mut Vec<crate::ExpertResidencyUnit>,
    catalog: &C,
    identity_layer: usize,
    owner_group: &oi_kit_inference_runtime::ExecutionGroupId,
    owner_unit: usize,
    unit_path: &str,
    experts: usize,
    bank: &GatedProductExpertRecipes,
    outputs: BTreeMap<String, DerivedWeightRecipe>,
    intermediate: Option<Range<usize>>,
    formats: [LinearFormat; 2],
) -> Result<(), String> {
    let selected_outputs = outputs
        .into_iter()
        .filter(|(target, _)| {
            [&bank.target_gate_up, &bank.target_down]
                .into_iter()
                .any(|base| {
                    ["", "_scales", "_biases", "_global_scale"]
                        .into_iter()
                        .any(|suffix| *target == format!("{base}{suffix}"))
                })
        })
        .collect();
    let outputs =
        oi_kit_inference_runtime::ParameterBankRecipes::new(catalog, selected_outputs, experts)
            .map_err(|error| error.to_string())?;
    for expert in 0..experts {
        let parameters = super::encoded_expert_residency::unit_parameters(
            catalog,
            bank,
            &outputs,
            expert,
            intermediate.clone(),
            formats,
        )?;
        units.push(
            crate::ExpertResidencyUnit::new(
                oi_kit_inference_runtime::ParameterBankKey::new(0, identity_layer, expert),
                owner_group.clone(),
                owner_unit,
                unit_path,
                crate::ExpertResidencyDistribution::ExpertParallel,
                parameters,
            )
            .map_err(|error| error.to_string())?,
        );
    }
    Ok(())
}

/// Builds the canonical MLA/MoE SafeTensors catalog plan.
pub fn mla_moe_safetensors_plan(
    args: &MlaMoeArgs,
    allow_packed_experts: bool,
) -> Result<SafetensorsCheckpointPlan, String> {
    args.validate().map_err(|error| error.to_string())?;
    let mut tensors = Vec::new();
    let mut groups = Vec::new();
    let statics = &args.parameters().statics;
    for parameters in [
        statics.embedding_spec().logical_parameters(),
        statics.normalization_spec().logical_parameters(),
        statics
            .head_spec()
            .expect("untied MLA/MoE readout")
            .logical_parameters(),
    ] {
        for parameter in parameters.map_err(|e| e.to_string())? {
            let name = parameter.parameter.id.as_str();
            let operation = declared_operation(parameter.role);
            let format = if args.mlx_switch_mlp || args.compressed_tensors {
                mla_moe_format(args, name, operation)
            } else {
                LinearFormat::Dense
            };
            add_mla_moe_tensor(args, &mut tensors, name, parameter.shape, operation, format)?;
        }
    }
    for (layer, policy) in args.layer_schedule.iter().copied().enumerate() {
        add_mla_moe_layer(
            args,
            layer,
            policy,
            &mut tensors,
            &mut groups,
            allow_packed_experts,
        )?;
    }
    for prediction in 0..count(args.num_nextn_predict_layers, "MTP layer count")? {
        let layer = dimension(args.num_hidden_layers, "layer count")?
            .checked_add(prediction)
            .ok_or_else(|| "MTP layer index overflowed".to_string())?;
        add_mla_moe_layer(
            args,
            layer,
            LayerPolicy::SparseMoe,
            &mut tensors,
            &mut groups,
            allow_packed_experts,
        )?;
        let root = format!("model.layers.{layer}");
        let prediction = super::specs::prediction_spec(args, &root).map_err(|e| e.to_string())?;
        add_mla_moe_declared(args, &mut tensors, &prediction)?;
    }
    let mut policy = CatalogPolicy::strict();
    policy.allowed_prefixes.push("rope_freqs.".into());
    policy.allowed_suffixes.push("rotary_emb.inv_freq".into());
    SafetensorsCheckpointPlan::new("MLA/MoE SafeTensors", tensors, groups, policy)
        .map_err(|error| error.to_string())
}

fn add_mla_moe_layer(
    args: &MlaMoeArgs,
    layer: usize,
    policy: LayerPolicy,
    tensors: &mut Vec<SafetensorsTensorConstraint>,
    groups: &mut Vec<AlternativeLayoutGroup<SafetensorsTensorConstraint>>,
    allow_packed_experts: bool,
) -> Result<(), String> {
    let root = format!("model.layers.{layer}");
    for field in ["input_layernorm", "post_attention_layernorm"] {
        let spec = super::specs::normalization_spec(
            args,
            &format!("{root}.{field}.weight"),
            args.hidden_size,
        )
        .map_err(|e| e.to_string())?;
        add_mla_moe_declared(args, tensors, &spec)?;
    }
    let attention = super::specs::attention_spec(args, &format!("{root}.self_attn"))
        .map_err(|e| e.to_string())?;
    add_mla_moe_declared(args, tensors, &attention)?;
    if policy == LayerPolicy::SparseMoe {
        let moe = super::mla_moe::routed_spec(args, layer, None).map_err(|e| e.to_string())?;
        add_mla_moe_declared(args, tensors, &moe.parameters.selector)?;
        add_mla_moe_declared(args, tensors, &moe.shared)?;
        let bank = &moe.parameters.experts;
        let source = bank
            .packed_parameters()
            .map_err(|error| error.to_string())?;
        let expert_root = format!("{root}.mlp.experts");
        visit_mla_moe_expert_sources(
            &source,
            &expert_root,
            |projection, packed_name, independent, shape| {
                groups.push(mla_moe_expert_group(
                    args,
                    &expert_root,
                    projection,
                    packed_name,
                    independent,
                    shape,
                    allow_packed_experts,
                )?);
                Ok(())
            },
        )?;
    } else {
        let parameters = super::specs::dense_parameters(args, &format!("{root}.mlp"))
            .map_err(|e| e.to_string())?;
        add_mla_moe_declared(args, tensors, &parameters)?;
    }
    Ok(())
}

fn declared_operation(role: LogicalParameterRole) -> TensorOperation {
    if matches!(
        role,
        LogicalParameterRole::LinearWeight | LogicalParameterRole::Embedding
    ) {
        TensorOperation::Matrix
    } else {
        TensorOperation::Vector
    }
}

fn add_mla_moe_declared(
    args: &MlaMoeArgs,
    tensors: &mut Vec<SafetensorsTensorConstraint>,
    spec: &impl DeclareLogicalParameters,
) -> Result<(), String> {
    for parameter in spec.logical_parameters().map_err(|e| e.to_string())? {
        let operation = declared_operation(parameter.role);
        let name = parameter.parameter.id.as_str();
        let mlx_head = match args.layout {
            super::config::MlaLayout::GlmMlx => mlx_absorbed_head(args, name, &parameter.shape)?,
            _ => None,
        };
        if let Some((source, shape)) = mlx_head {
            let mut constraints =
                mla_moe_matrix_constraints(args, &source, shape, args.linear_format_for(name))?;
            for constraint in &mut constraints {
                constraint.role = oi_kit_inference_checkpoint::schema::TensorRole::RecipeInput;
                constraint.linear_companion = None;
            }
            tensors.extend(constraints);
            continue;
        }
        add_mla_moe_tensor(
            args,
            tensors,
            name,
            parameter.shape,
            operation,
            mla_moe_format(args, name, operation),
        )?;
    }
    Ok(())
}

fn mlx_absorbed_head(
    args: &MlaMoeArgs,
    name: &str,
    shape: &[usize],
) -> Result<Option<(String, Vec<usize>)>, String> {
    let Some((root, local)) = name.rsplit_once('.') else {
        return Ok(None);
    };
    let Some((root, projection)) = root.rsplit_once('.') else {
        return Ok(None);
    };
    if local != "weight" || !root.ends_with(".self_attn") {
        return Ok(None);
    }
    let Some((_, mlx, _)) = MLA_HEAD_PROJECTIONS
        .iter()
        .find(|(_, _, logical)| projection == *logical)
    else {
        return Ok(None);
    };
    let heads = dimension(args.num_attention_heads, "MLA heads")?;
    let [rows, width] = shape else {
        return Err(format!("invalid absorbed MLA projection shape for {name}"));
    };
    if !rows.is_multiple_of(heads) {
        return Err(format!("invalid absorbed MLA projection rows for {name}"));
    }
    Ok(Some((
        format!("{root}.{mlx}.weight"),
        vec![heads, rows / heads, *width],
    )))
}

/// Logical ordinary and independent-expert source matrix geometry. Storage
/// layouts reference the retained construction slots before scalar encoding.
pub(crate) fn mla_moe_source_linear_shapes(
    args: &MlaMoeArgs,
) -> Result<BTreeMap<String, Vec<usize>>, String> {
    let declaration =
        super::parallel::mla_moe_parameter_description(args).map_err(|e| e.to_string())?;
    let mut shapes = declaration
        .groups()
        .iter()
        .flat_map(|group| group.members())
        .filter(|member| member.logical_role() == Some(LogicalParameterRole::LinearWeight))
        .filter_map(|member| {
            member
                .logical_shape()
                .filter(|shape| shape.len() == 2)
                .map(|shape| (member.target().to_owned(), shape.to_vec()))
        })
        .collect::<BTreeMap<_, _>>();
    for bank in super::mla_moe::expert_bank_specs(args)
        .map_err(|e| e.to_string())?
        .values()
    {
        let source = bank.packed_parameters().map_err(|e| e.to_string())?;
        let root = source
            .gate_up()
            .parameter
            .id
            .as_str()
            .strip_suffix(".gate_up_proj")
            .ok_or("MLA/MoE expert source has no declared gate/up root")?;
        visit_mla_moe_expert_sources(&source, root, |_, _, independent, shape| {
            for name in independent {
                shapes.insert(name.to_owned(), shape[1..].to_vec());
            }
            Ok(())
        })?;
    }
    Ok(shapes)
}

fn visit_mla_moe_expert_sources(
    source: &oi_kit_inference_nn::PackedGatedProductParameters<'_>,
    root: &str,
    mut visit: impl FnMut(&str, &str, Vec<&str>, Vec<usize>) -> Result<(), String>,
) -> Result<(), String> {
    let names = expert_sources::mla_moe_names(source, root);
    let read = source.unfused_shape();
    for (projection, packed_name, independent, shape) in [
        (
            "gate_proj",
            names.separate_gate.as_str(),
            names
                .independent
                .iter()
                .map(|expert| expert.gate.as_str())
                .collect::<Vec<_>>(),
            read.clone(),
        ),
        (
            "up_proj",
            names.separate_up.as_str(),
            names
                .independent
                .iter()
                .map(|expert| expert.up.as_str())
                .collect::<Vec<_>>(),
            read,
        ),
        (
            "down_proj",
            names.separate_down.as_str(),
            names
                .independent
                .iter()
                .map(|expert| expert.down.as_str())
                .collect::<Vec<_>>(),
            source.down().shape.clone(),
        ),
    ] {
        visit(projection, packed_name, independent, shape)?;
    }
    Ok(())
}

fn mla_moe_expert_group(
    args: &MlaMoeArgs,
    root: &str,
    projection: &str,
    packed_name: &str,
    independent: Vec<&str>,
    packed_shape: Vec<usize>,
    allow_packed: bool,
) -> Result<AlternativeLayoutGroup<SafetensorsTensorConstraint>, String> {
    if args.mlx_switch_mlp {
        let prefix = root.strip_suffix(".experts").expect("V3 expert root");
        let key = format!("{prefix}.switch_mlp.{projection}.weight");
        let mut tensors = mla_moe_matrix_constraints(args, &key, packed_shape, args.linear_format)?;
        for tensor in &mut tensors {
            tensor.role = oi_kit_inference_checkpoint::schema::TensorRole::RecipeInput;
            tensor.linear_companion = None;
        }
        return Ok(AlternativeLayoutGroup {
            id: format!("{root} {projection} storage"),
            required: true,
            variants: vec![LayoutVariant {
                id: "mlx switch".into(),
                discriminator_keys: vec![key],
                tensors,
            }],
        });
    }
    let mut split = Vec::new();
    let mut split_keys = Vec::new();
    for name in independent {
        let constraints = mla_moe_matrix_constraints(
            args,
            name,
            packed_shape[1..].to_vec(),
            args.linear_format_for(name),
        )?;
        split_keys.push(constraints[0].key.clone());
        split.extend(constraints);
    }
    let mut variants = vec![LayoutVariant {
        id: "split".into(),
        tensors: split,
        discriminator_keys: split_keys,
    }];
    if allow_packed && !args.compressed_tensors {
        variants.push(LayoutVariant {
            id: "packed".into(),
            discriminator_keys: vec![packed_name.to_owned()],
            tensors: mla_moe_matrix_constraints(
                args,
                packed_name,
                packed_shape,
                args.linear_format_for(packed_name),
            )?,
        });
    }
    Ok(AlternativeLayoutGroup {
        id: format!("{root} {projection} storage"),
        required: true,
        variants,
    })
}

fn mla_moe_format(args: &MlaMoeArgs, name: &str, operation: TensorOperation) -> LinearFormat {
    if operation != TensorOperation::Matrix
        || (name.ends_with(".mlp.gate.weight") && !args.mlx_switch_mlp)
        || (!args.compressed_tensors
            && matches!(args.linear_format_for(name), LinearFormat::E4M3BlockFp8(_))
            && matches!(name, "model.embed_tokens.weight" | "lm_head.weight"))
    {
        LinearFormat::Dense
    } else {
        args.linear_format_for(name)
    }
}

fn add_mla_moe_tensor(
    args: &MlaMoeArgs,
    output: &mut Vec<SafetensorsTensorConstraint>,
    name: &str,
    shape: Vec<usize>,
    operation: TensorOperation,
    format: LinearFormat,
) -> Result<(), String> {
    if operation == TensorOperation::Matrix {
        output.extend(mla_moe_matrix_constraints(args, name, shape, format)?);
    } else {
        output.push(SafetensorsTensorConstraint::required(
            name,
            shape,
            StoredDtypeConstraint::Floating,
        ));
    }
    Ok(())
}

fn mla_moe_matrix_constraints(
    args: &MlaMoeArgs,
    name: &str,
    shape: Vec<usize>,
    format: LinearFormat,
) -> Result<Vec<SafetensorsTensorConstraint>, String> {
    if args.compressed_tensors {
        match format {
            LinearFormat::E4M3BlockFp8(_) => {
                return compressed::fp8_constraints(name, shape, format);
            }
            LinearFormat::NvFp4 => {
                return compressed::nvfp4_constraints(compressed::stem(name)?, &shape);
            }
            _ => {}
        }
    }
    let scale = matches!(format, LinearFormat::E4M3BlockFp8(_)).then(|| {
        let prefix = name.strip_suffix(".weight").unwrap_or(name);
        MatrixScaleNames {
            key: format!("{prefix}.weight_scale_inv"),
            aliases: Vec::new(),
        }
    });
    matrix_for_linear_format(name, std::iter::empty::<String>(), shape, format, scale)
        .map_err(|error| error.to_string())
}

pub(crate) fn gguf_tensor(
    key: impl Into<String>,
    shape: Vec<usize>,
    operation: TensorOperation,
) -> GgufTensorConstraint {
    GgufTensorConstraint::required(key, shape, GgufTypeConstraint::OperationClass(operation))
}

pub(crate) fn dimension(value: i32, name: &str) -> Result<usize, String> {
    usize::try_from(value)
        .ok()
        .filter(|value| *value > 0)
        .ok_or_else(|| format!("{name} must be positive, got {value}"))
}

pub(crate) fn count(value: i32, name: &str) -> Result<usize, String> {
    usize::try_from(value).map_err(|_| format!("{name} must be nonnegative, got {value}"))
}
