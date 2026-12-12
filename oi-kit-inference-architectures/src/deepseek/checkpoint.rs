//! Pure checkpoint naming, schemas, and derived-weight recipes for MLA/MoE and DeepSeek-V4 decoders.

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
use oi_kit_inference_checkpoint::{LinearFormat, StoredDtype, WeightQuantization};

use super::config::{LayerPolicy, MlaMoeArgs, V4Args};
use oi_kit_inference_nn::{DeclareLogicalParameters, LogicalParameterRole};

pub(crate) mod compressed_glm;
mod expert_sources;
pub(crate) mod v4_mlx;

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

const MLA_MOE_GGUF_EXPERT_PARAMETERS: [(&str, &str); 3] = [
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

/// Translates canonical llama.cpp DeepSeek-V4 tensor names to neutral model
/// parameter identities.
pub fn translate_v4_gguf_weight_name(name: &str) -> String {
    for (source, target, strip_weight) in [
        ("token_embd", "embed", false),
        ("output_norm", "norm", false),
        ("output", "head", false),
        ("output_hc_fn", "hc_head_fn", true),
        ("output_hc_base", "hc_head_base", true),
        ("output_hc_scale", "hc_head_scale", true),
    ] {
        if name == source || name.starts_with(&format!("{source}.")) {
            let mut translated = name.replacen(source, target, 1);
            if strip_weight && translated.ends_with(".weight") {
                translated.truncate(translated.len() - ".weight".len());
            }
            return translated;
        }
    }
    let Some(rest) = name.strip_prefix("blk.") else {
        return name.to_string();
    };
    let Some((layer, parameter)) = rest.split_once('.') else {
        return name.to_string();
    };
    let root = format!("layers.{layer}");
    for (source, target, strip_weight) in [
        ("attn_norm", "attn_norm", false),
        ("attn_sinks", "attn.attn_sink", true),
        ("attn_q_a", "attn.wq_a", false),
        ("attn_q_a_norm", "attn.q_norm", false),
        ("attn_q_b", "attn.wq_b", false),
        ("attn_kv", "attn.wkv", false),
        ("attn_kv_a_norm", "attn.kv_norm", false),
        ("attn_output_a", "attn.wo_a", false),
        ("attn_output_b", "attn.wo_b", false),
        ("hc_attn_fn", "hc_attn_fn", true),
        ("hc_attn_base", "hc_attn_base", true),
        ("hc_attn_scale", "hc_attn_scale", true),
        ("hc_ffn_fn", "hc_ffn_fn", true),
        ("hc_ffn_base", "hc_ffn_base", true),
        ("hc_ffn_scale", "hc_ffn_scale", true),
        ("attn_compressor_kv", "attn.compressor.wkv", false),
        ("attn_compressor_gate", "attn.compressor.wgate", false),
        ("attn_compressor_ape", "attn.compressor.ape", true),
        ("attn_compressor_norm", "attn.compressor.norm", false),
        ("indexer.proj", "attn.indexer.weights_proj", false),
        ("indexer.attn_q_b", "attn.indexer.wq_b", false),
        (
            "indexer_compressor_kv",
            "attn.indexer.compressor.wkv",
            false,
        ),
        (
            "indexer_compressor_gate",
            "attn.indexer.compressor.wgate",
            false,
        ),
        (
            "indexer_compressor_ape",
            "attn.indexer.compressor.ape",
            true,
        ),
        (
            "indexer_compressor_norm",
            "attn.indexer.compressor.norm",
            false,
        ),
        ("ffn_norm", "ffn_norm", false),
        ("ffn_gate_inp", "ffn.gate", false),
        ("exp_probs_b", "ffn.gate", false),
        ("ffn_gate_tid2eid", "ffn.gate.tid2eid", true),
        ("ffn_gate_shexp", "ffn.shared_experts.w1", false),
        ("ffn_down_shexp", "ffn.shared_experts.w2", false),
        ("ffn_up_shexp", "ffn.shared_experts.w3", false),
        ("ffn_gate_exps", "ffn.expert_banks.w1", false),
        ("ffn_down_exps", "ffn.expert_banks.w2", false),
        ("ffn_up_exps", "ffn.expert_banks.w3", false),
    ] {
        if parameter == source || parameter.starts_with(&format!("{source}.")) {
            let mut translated = format!("{root}.{}", parameter.replacen(source, target, 1));
            if target.contains("expert_banks") && translated.ends_with(".scales") {
                translated.truncate(translated.len() - ".scales".len());
                translated.push_str(".scale");
            }
            if strip_weight && translated.ends_with(".weight") {
                translated.truncate(translated.len() - ".weight".len());
            }
            return translated;
        }
    }
    name.to_string()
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

/// Adds canonical fused runtime aliases for translated DeepSeek-V4 GGUF formats.
pub fn normalize_v4_weight_formats<V: Clone>(args: &V4Args, formats: &mut BTreeMap<String, V>) {
    for layer in 0..args.attention_schedule.len() {
        let targets = args.num_hidden_layers as usize;
        let root = if layer < targets {
            format!("layers.{layer}.ffn")
        } else {
            format!("mtp.{}.ffn", layer - targets)
        };
        if let Some(format) = formats
            .get(&format!("{root}.expert_banks.w1.weight"))
            .or_else(|| formats.get(&format!("{root}.expert_banks.w1")))
            .cloned()
        {
            formats.insert(format!("{root}.switch_mlp.gate_up_proj"), format);
        }
        if let Some(format) = formats
            .get(&format!("{root}.expert_banks.w2.weight"))
            .or_else(|| formats.get(&format!("{root}.expert_banks.w2")))
            .cloned()
        {
            formats.insert(format!("{root}.switch_mlp.down_proj"), format);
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

/// Derives a V4 configuration whose target and MTP expert formats reflect load-time quantization.
pub fn v4_load_time_quantization(
    args: &V4Args,
    quantization: WeightQuantization,
) -> Result<V4Args, String> {
    quantization.validate().map_err(|error| error.to_string())?;
    let mut formats = BTreeMap::new();
    for bank in super::v4::expert_bank_specs(args)
        .map_err(|e| e.to_string())?
        .values()
    {
        let oi_kit_inference_nn::GatedProductGroupLayout::Packed { gate_up, down } = bank.layout()
        else {
            return Err("V4 requires packed experts".into());
        };
        for p in [gate_up, down] {
            formats.insert(p.weight().id.to_string(), quantization.into());
        }
    }
    args.with_formats(quantization.into(), formats)
        .map_err(|e| e.to_string())
}

/// Applies canonical checkpoint formats to a complete MLA/MoE
/// configuration.
pub fn mla_moe_with_checkpoint_formats(
    args: &MlaMoeArgs,
    mut formats: BTreeMap<String, LinearFormat>,
) -> Result<MlaMoeArgs, String> {
    normalize_mla_moe_weight_formats(args, &mut formats);
    args.with_formats(args.linear_format, formats)
        .map_err(|e| e.to_string())
}

/// Applies canonical checkpoint formats to a complete DeepSeek V4
/// configuration.
pub fn v4_with_checkpoint_formats(
    args: &V4Args,
    mut formats: BTreeMap<String, LinearFormat>,
) -> Result<V4Args, String> {
    normalize_v4_weight_formats(args, &mut formats);
    args.with_formats(args.linear_format, formats)
        .map_err(|e| e.to_string())
}

pub(super) fn validate_mla_moe_format_references(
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

pub(super) fn validate_v4_format_references(
    args: &V4Args,
) -> Result<(), oi_kit_inference_nn::Error> {
    crate::format_references::validate(
        args.parameters(),
        args.linear_formats
            .iter()
            .map(|(name, format)| (name.as_str(), Some(*format))),
        || {
            let target = args.prediction_target().map_err(|e| e.to_string())?;
            let mut references = gguf_format_references(
                v4_gguf_plan(&target)?,
                translate_v4_gguf_weight_name,
                |name| args.linear_format_for(name),
            );
            // Both normalized packed-bank spellings resolve to the same native source.
            references.extend(
                references
                    .iter()
                    .filter(|(name, _)| name.contains(".expert_banks."))
                    .filter_map(|(name, format)| {
                        name.strip_suffix(".weight")
                            .map(|name| (name.to_owned(), *format))
                    })
                    .collect::<Vec<_>>(),
            );
            Ok(references)
        },
        || v4_safetensors_plan(args),
    )
}

/// Projects primary GGUF matrix references without applying SafeTensors word packing.
fn gguf_format_references(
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
            let spec = super::mla_moe_specs::normalization_spec(
                args,
                &format!("{root}.{field}.weight"),
                args.hidden_size,
            )
            .map_err(|e| e.to_string())?;
            add_mla_moe_gguf_declared(&mut tensors, &spec)?;
        }
        let attention = super::mla_moe_specs::attention_spec(args, &format!("{root}.self_attn"))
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
            for (local, shape) in [
                ("ffn_gate_exps.weight", read.clone()),
                ("ffn_up_exps.weight", read.clone()),
                ("ffn_down_exps.weight", source.down().shape.clone()),
            ] {
                tensors.push(gguf_tensor(
                    format!("{block}.{local}"),
                    shape,
                    TensorOperation::Matrix,
                ));
            }
        } else {
            let parameters = super::mla_moe_specs::dense_parameters(args, &format!("{root}.mlp"))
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

/// Retains floating rows for the source operations that join separate GGUF tensors.
pub(crate) fn prepare_v3_gguf_recipes(
    checkpoint: &oi_kit_inference_gguf::Checkpoint,
) -> Result<Option<oi_kit_inference_gguf::Checkpoint>, oi_kit_inference_gguf::Error> {
    use oi_kit_inference_gguf::QuantizedTensorRepresentation;

    let inputs = checkpoint
        .tensors()
        .map(|tensor| tensor.descriptor())
        .filter(|tensor| {
            matches!(
                tensor.name.splitn(3, '.').nth(2),
                Some(
                    "attn_k_b.weight"
                        | "attn_v_b.weight"
                        | "ffn_gate_exps.weight"
                        | "ffn_up_exps.weight"
                )
            ) && tensor
                .ggml_type
                .block_and_bytes()
                .is_ok_and(|(values, _)| values > 1)
        })
        .map(|tensor| tensor.name.clone())
        .collect::<Vec<_>>();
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
    if args.compressed_glm {
        let root = format!("model.layers.{layer}");
        let block = args
            .parameters()
            .block(&root)
            .map_err(|error| error.to_string())?;
        compressed_glm::projection_recipes(&mut recipes, &block.attention)?;
        if let Some(dense) = &block.dense {
            compressed_glm::projection_recipes(&mut recipes, dense)?;
        }
        if let Some(routed) = &block.routed {
            compressed_glm::projection_recipes(&mut recipes, &routed.shared)?;
        }
        if layer >= target {
            let prediction = super::mla_moe_specs::prediction_spec(args, &root)
                .map_err(|error| error.to_string())?;
            compressed_glm::projection_recipes(&mut recipes, &prediction)?;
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
        recipes.extend(
            oi_kit_inference_checkpoint::expert::gated_product_materialization_recipes(
                catalog, &expert,
            )?,
        );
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
    if args.compressed_glm {
        let readout = args
            .parameters()
            .statics
            .head_spec()
            .expect("untied GLM head");
        compressed_glm::projection_recipes(&mut recipes, readout)?;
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
    if args.compressed_glm {
        for expert in &mut names.independent {
            for name in [&mut expert.gate, &mut expert.up, &mut expert.down] {
                if args.linear_format_for(name) == LinearFormat::NvFp4 {
                    *name = format!("{}.weight_packed", compressed_glm::stem(name)?);
                }
            }
        }
    }
    resolve_gated_product_expert_recipes(catalog, &names).map_err(|error| error.to_string())
}

/// Resolves SafeTensors independent experts or GGUF projection banks into the
/// packed V4 expert representation consumed by target, MTP, and DSpark blocks.
pub fn v4_expert_recipes<C: RecipeCatalog + ?Sized>(
    catalog: &C,
    args: &V4Args,
    layer: usize,
) -> Result<GatedProductExpertRecipes, String> {
    let bank = super::v4::expert_bank_spec(args, layer).map_err(|e| e.to_string())?;
    let source = bank
        .packed_parameters()
        .map_err(|error| error.to_string())?;
    let physical = v4_expert_source_root(args, layer)?;
    let mut names = expert_sources::v4_names(&source, &physical);
    if let Some(layout) = &args.mlx_layout {
        for key in [
            &mut names.separate_gate,
            &mut names.separate_up,
            &mut names.separate_down,
        ] {
            *key = layout.physical(&format!("{key}.weight")).to_owned();
        }
    }
    for key in [
        &mut names.separate_gate,
        &mut names.separate_up,
        &mut names.separate_down,
    ] {
        let weight = format!("{key}.weight");
        if catalog.tensor_metadata(&weight).is_ok() {
            *key = weight;
        }
    }
    resolve_gated_product_expert_recipes(catalog, &names).map_err(|error| error.to_string())
}

fn v4_bank_materialization_recipes<C: RecipeCatalog + ?Sized>(
    catalog: &C,
    args: &V4Args,
    expert: &GatedProductExpertRecipes,
) -> Result<BTreeMap<String, DerivedWeightRecipe>, String> {
    use oi_kit_inference_checkpoint::recipe::RecipeDtype;
    if let Some(layout) = &args.mlx_layout {
        if let Some(recipes) = layout.expanded_expert_recipes(catalog, expert)? {
            return Ok(recipes);
        }
    }
    let mut recipes = oi_kit_inference_checkpoint::expert::gated_product_materialization_recipes(
        catalog, expert,
    )?;
    if args.expert_linear_format() == LinearFormat::MxFp4 {
        for name in [&expert.target_gate_up, &expert.target_down] {
            for (key, from, to, divisor) in [
                (name.clone(), RecipeDtype::I8, RecipeDtype::U32, 4),
                (
                    format!("{name}_scales"),
                    RecipeDtype::F8E8M0,
                    RecipeDtype::U8,
                    1,
                ),
            ] {
                let Some(recipe) = recipes.get_mut(&key) else {
                    continue;
                };
                let metadata = recipe.infer(catalog).map_err(|e| e.to_string())?;
                if metadata.dtype == from {
                    let mut shape = metadata.shape;
                    let width = shape
                        .last_mut()
                        .ok_or_else(|| format!("{key} has no row width"))?;
                    if !width.is_multiple_of(divisor) {
                        return Err(format!("{key} has unaligned storage"));
                    }
                    *width /= divisor;
                    *recipe = DerivedWeightRecipe::View {
                        input: Box::new(recipe.clone()),
                        dtype: to,
                        shape,
                    };
                }
            }
        }
    }
    Ok(recipes)
}

pub(crate) fn v4_unit_recipes<C: RecipeCatalog + ?Sized>(
    catalog: &C,
    args: &V4Args,
    layer: usize,
) -> Result<BTreeMap<String, DerivedWeightRecipe>, String> {
    use oi_kit_inference_checkpoint::recipe::RecipeDtype;
    let expert = v4_expert_recipes(catalog, args, layer)?;
    let mut recipes = v4_bank_materialization_recipes(catalog, args, &expert)?;
    if let Some(layout) = &args.mlx_layout {
        recipes.extend(layout.grouped_output_recipes(args, catalog, layer)?);
    }
    if layer < args.num_hash_layers as usize {
        let name = format!("layers.{layer}.ffn.gate.tid2eid");
        let source = args
            .mlx_layout
            .as_ref()
            .map_or(name.as_str(), |layout| layout.physical(&name));
        let input = DerivedWeightRecipe::source(source, TensorSelection::Full);
        if input.infer(catalog).map_err(|e| e.to_string())?.dtype == RecipeDtype::I64 {
            recipes.insert(
                name,
                DerivedWeightRecipe::Cast {
                    input: Box::new(input),
                    dtype: RecipeDtype::I32,
                },
            );
        }
    }
    Ok(recipes)
}

fn v4_expert_source_root(args: &V4Args, layer: usize) -> Result<String, String> {
    let target_layers = count(args.num_hidden_layers, "V4 target layer count")?;
    let prediction_layers = count(args.num_nextn_predict_layers, "V4 prediction layer count")?;
    let total = target_layers
        .checked_add(prediction_layers)
        .ok_or_else(|| "V4 expert layer count overflowed".to_string())?;
    if layer >= total {
        return Err(format!("V4 expert layer {layer} is outside {total} layers"));
    }
    let block = if layer < target_layers {
        format!("layers.{layer}")
    } else {
        format!("mtp.{}", layer - target_layers)
    };
    Ok(format!("{block}.ffn"))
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
            oi_kit_inference_checkpoint::expert::gated_product_materialization_recipes(
                catalog, &bank,
            )?,
            intermediate.clone(),
            source.encodings().map_err(|error| error.to_string())?,
        )?;
    }
    crate::ExpertResidencyCatalog::new(units)
        .and_then(|residency| residency.with_inferred_byte_geometry(catalog))
        .map_err(|error| error.to_string())
}

/// Builds the complete V4 schedule for independently resident routed experts.
pub fn v4_expert_residency_catalog<C: RecipeCatalog + ?Sized>(
    catalog: &C,
    args: &V4Args,
    intermediate: Option<Range<usize>>,
) -> Result<crate::ExpertResidencyCatalog, String> {
    let (_, layout) = super::parallel::execution_layout(
        count(args.num_hidden_layers, "V4 target layer count")?,
        count(args.num_nextn_predict_layers, "V4 prediction layer count")?,
    )
    .map_err(|error| error.to_string())?;
    let banks = super::v4::expert_bank_specs(args).map_err(|error| error.to_string())?;
    let capacity = banks.values().try_fold(0usize, |capacity, bank| {
        capacity
            .checked_add(bank.group_count() as usize)
            .ok_or_else(|| "V4 expert residency catalog size overflowed".to_string())
    })?;
    let mut units = Vec::with_capacity(capacity);
    for (layer, declared) in banks {
        let (owner, owner_unit) =
            super::expert_unit_owner(&layout, layer).map_err(|error| error.to_string())?;
        let target = layout.group_range(0).expect("declared target group").len();
        let unit_path = if layer < target {
            format!("layers.{layer}")
        } else {
            format!("mtp.{}", layer - target)
        };
        let bank = v4_expert_recipes(catalog, args, layer)?;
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
            v4_bank_materialization_recipes(catalog, args, &bank)?,
            intermediate.clone(),
            source.encodings().map_err(|error| error.to_string())?,
        )?;
    }
    crate::ExpertResidencyCatalog::new(units)
        .and_then(|residency| residency.with_inferred_byte_geometry(catalog))
        .map_err(|error| error.to_string())
}

#[allow(clippy::too_many_arguments)]
fn append_expert_residency_units<C: RecipeCatalog + ?Sized>(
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
            let format = if args.mlx_switch_mlp || args.compressed_glm {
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
        let prediction =
            super::mla_moe_specs::prediction_spec(args, &root).map_err(|e| e.to_string())?;
        add_mla_moe_declared(args, &mut tensors, &prediction)?;
    }
    let mut policy = CatalogPolicy::strict();
    policy.allowed_prefixes.push("rope_freqs.".into());
    policy.allowed_suffixes.push("rotary_emb.inv_freq".into());
    SafetensorsCheckpointPlan::new("MLA/MoE SafeTensors", tensors, groups, policy)
        .map_err(|error| error.to_string())
}

/// Projects the declared compressed GLM policy to its physical SafeTensors schema.
pub fn glm_compressed_safetensors_plan(
    source: &serde_json::Value,
    retain_prediction: bool,
) -> Result<SafetensorsCheckpointPlan, String> {
    let args = super::parse_mla_moe_config(source).map_err(|error| error.to_string())?;
    let args = if retain_prediction {
        args
    } else {
        args.prediction_target()
            .map_err(|error| error.to_string())?
    };
    mla_moe_safetensors_plan(&compressed_glm::with_policy(args, source)?, false)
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
        let spec = super::mla_moe_specs::normalization_spec(
            args,
            &format!("{root}.{field}.weight"),
            args.hidden_size,
        )
        .map_err(|e| e.to_string())?;
        add_mla_moe_declared(args, tensors, &spec)?;
    }
    let attention = super::mla_moe_specs::attention_spec(args, &format!("{root}.self_attn"))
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
        let parameters = super::mla_moe_specs::dense_parameters(args, &format!("{root}.mlp"))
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
    if allow_packed && !args.compressed_glm {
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
        || name.ends_with(".mlp.gate.weight")
        || (!args.compressed_glm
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
    if args.compressed_glm {
        match format {
            LinearFormat::E4M3BlockFp8(_) => {
                return compressed_glm::fp8_constraints(name, shape, format);
            }
            LinearFormat::NvFp4 => {
                return compressed_glm::nvfp4_constraints(compressed_glm::stem(name)?, &shape);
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

#[derive(Debug, Clone)]
pub(crate) struct V4TensorSpec {
    name: String,
    shape: Vec<usize>,
    operation: TensorOperation,
    format: LinearFormat,
    role: LogicalParameterRole,
}

/// Logical matrices consumed by V4's configurable projection operators.
/// The checkpoint also contains rank-two integer routing tables, additive
/// compressor positions and dense hyper-connection coefficients. Those retain
/// their own storage and must never acquire a packed-linear transform merely
/// because their shapes have two axes.
pub(crate) fn v4_source_linear_shapes(
    args: &V4Args,
) -> Result<BTreeMap<String, Vec<usize>>, String> {
    args.validate().map_err(|error| error.to_string())?;
    let mut specs = v4_target_specs(args, v4_expert_storage(args))?;
    append_v4_draft_specs(&mut specs, args)?;
    Ok(specs
        .into_iter()
        .filter(|spec| spec.role == LogicalParameterRole::LinearWeight)
        .map(|spec| (spec.name, spec.shape))
        .collect())
}

/// Reads the native FP4 signature when the source config omits expert precision.
pub(crate) fn resolve_v4_expert_dtype(
    source: &serde_json::Value,
    catalog: &oi_kit_inference_core::checkpoint::TensorCatalog,
) -> Result<Option<V4Args>, String> {
    use oi_kit_inference_core::checkpoint::TensorDtype;

    if source
        .get("expert_dtype")
        .is_some_and(|dtype| !dtype.is_null())
        || !catalog
            .get("layers.0.ffn.experts.0.w1.weight")
            .is_some_and(|tensor| tensor.dtype == TensorDtype::I8)
        || !catalog.get("layers.0.ffn.experts.0.w1.scale").is_some_and(
            |tensor| matches!(&tensor.dtype, TensorDtype::Encoded(name) if name == "F8_E8M0"),
        )
    {
        return Ok(None);
    }
    // The rebuilt plan validates all members before selecting native FP4.
    let mut source = source.clone();
    source["expert_dtype"] = "fp4".into();
    super::parse_v4_config(&source)
        .map(Some)
        .map_err(|error| error.to_string())
}

/// Builds the canonical DeepSeek-V4 SafeTensors catalog plan, including
/// native UE8M0 block-FP8 companions and typed integer hash tables.
pub fn v4_safetensors_plan(args: &V4Args) -> Result<SafetensorsCheckpointPlan, String> {
    args.validate().map_err(|error| error.to_string())?;
    let mut specs = v4_target_specs(args, v4_expert_storage(args))?;
    append_v4_draft_specs(&mut specs, args)?;
    if let Some(layout) = &args.mlx_layout {
        return layout.plan(args, specs);
    }
    let mut tensors = Vec::new();
    for spec in specs {
        match spec.operation {
            TensorOperation::Matrix | TensorOperation::MxFp4Matrix => {
                tensors.extend(v4_matrix_constraints(&spec.name, spec.shape, spec.format)?)
            }
            TensorOperation::I32 => tensors.push(SafetensorsTensorConstraint::required(
                spec.name,
                spec.shape,
                StoredDtypeConstraint::OneOf(vec![StoredDtype::I32, StoredDtype::I64]),
            )),
            TensorOperation::Vector | TensorOperation::Dense => {
                tensors.push(SafetensorsTensorConstraint::required(
                    spec.name,
                    spec.shape,
                    StoredDtypeConstraint::Floating,
                ));
            }
        }
    }
    let mut policy = CatalogPolicy::non_strict();
    policy.allowed_suffixes.push("rotary_emb.inv_freq".into());
    SafetensorsCheckpointPlan::new("DeepSeek-V4 SafeTensors", tensors, Vec::new(), policy)
        .map_err(|error| error.to_string())
}

/// Builds the strict DeepSeek-V4 base-model GGUF plan, including packed routed banks.
pub fn v4_gguf_plan(args: &V4Args) -> Result<GgufCheckpointPlan, String> {
    args.validate().map_err(|error| error.to_string())?;
    if args.num_nextn_predict_layers != 0 {
        return Err("DeepSeek-V4 MTP GGUF files are companion artifacts, not base models".into());
    }
    let specs = v4_target_specs(args, V4ExpertStorage::GgufPacked)?;
    let mut tensors = Vec::new();
    for spec in specs {
        let physical = if spec.operation == TensorOperation::MxFp4Matrix {
            spec.name
        } else {
            v4_gguf_physical_name(&spec.name)?
        };
        if spec.role == LogicalParameterRole::PositionBias {
            tensors.push(GgufTensorConstraint::required(
                physical,
                spec.shape,
                GgufTypeConstraint::OneOf(vec![
                    oi_kit_inference_gguf::GgmlType::F32,
                    oi_kit_inference_gguf::GgmlType::F16,
                    oi_kit_inference_gguf::GgmlType::Bf16,
                    oi_kit_inference_gguf::GgmlType::Q8_0,
                ]),
            ));
        } else if spec.operation == TensorOperation::MxFp4Matrix {
            use oi_kit_inference_gguf::GgmlType::*;
            tensors.push(GgufTensorConstraint::required(
                physical,
                spec.shape,
                GgufTypeConstraint::OneOf(vec![
                    MxFp4, Q2K, IQ1M, IQ1S, IQ2XXS, IQ2XS, IQ2S, IQ3XXS, IQ3S,
                ]),
            ));
        } else {
            tensors.push(gguf_tensor(physical, spec.shape, spec.operation));
        }
    }
    GgufCheckpointPlan::new(
        "DeepSeek-V4 GGUF",
        tensors,
        Vec::new(),
        CatalogPolicy::strict(),
    )
    .map_err(|error| error.to_string())
}

pub(crate) fn prepare_v4_gguf_values(
    checkpoint: &oi_kit_inference_gguf::Checkpoint,
) -> Result<Option<oi_kit_inference_gguf::Checkpoint>, oi_kit_inference_gguf::Error> {
    use oi_kit_inference_gguf::{GgmlType, QuantizedTensorRepresentation};
    // These tensors participate in elementwise equations. The released
    // converter stores them in Q8_0 along with the ordinary linear weights.
    let values = checkpoint
        .tensors()
        .filter_map(|tensor| {
            let d = tensor.descriptor();
            let name = d.name.as_str();
            let value = name == "output_hc_fn.weight"
                || [
                    ".hc_attn_fn.weight",
                    ".hc_ffn_fn.weight",
                    "_compressor_ape.weight",
                ]
                .iter()
                .any(|suffix| name.ends_with(suffix));
            (value && d.ggml_type == GgmlType::Q8_0 && !tensor.is_decoded_f32())
                .then(|| name.to_owned())
        })
        .collect::<Vec<_>>();
    if values.is_empty() {
        return Ok(None);
    }
    checkpoint
        .clone()
        .into_tensor_representation(values, QuantizedTensorRepresentation::DecodedF32)
        .map(Some)
}

pub(crate) fn v4_gguf_expert_formats(
    checkpoint: &oi_kit_inference_gguf::Checkpoint,
    args: &V4Args,
) -> Result<V4Args, String> {
    let mut formats = checkpoint
        .shards()
        .iter()
        .flat_map(|shard| {
            shard.tensors().iter().filter_map(|tensor| {
                let name = &tensor.descriptor().name;
                name.ends_with("_exps.weight").then(|| {
                    Ok((
                        translate_v4_gguf_weight_name(name),
                        crate::linear_format::gguf_tensor_format(tensor, shard.endian())?,
                    ))
                })
            })
        })
        .collect::<Result<BTreeMap<_, _>, String>>()?;
    for (name, format) in &formats {
        if let Some(root) = name.strip_suffix(".w1.weight") {
            if formats.get(&format!("{root}.w3.weight")) != Some(format) {
                return Err(format!(
                    "DeepSeek-V4 gate and up banks use different encodings at {root}"
                ));
            }
        }
    }
    normalize_v4_weight_formats(args, &mut formats);
    formats.retain(|name, _| !name.contains(".expert_banks."));
    v4_with_checkpoint_formats(args, formats)
}

fn v4_gguf_physical_name(name: &str) -> Result<String, String> {
    for (logical, physical) in [
        ("embed.weight", "token_embd.weight"),
        ("norm.weight", "output_norm.weight"),
        ("head.weight", "output.weight"),
        ("hc_head_fn", "output_hc_fn.weight"),
        ("hc_head_base", "output_hc_base.weight"),
        ("hc_head_scale", "output_hc_scale.weight"),
    ] {
        if name == logical {
            return Ok(physical.into());
        }
    }
    let rest = name
        .strip_prefix("layers.")
        .ok_or_else(|| format!("no DeepSeek-V4 GGUF name for {name:?}"))?;
    let (layer, local) = rest
        .split_once('.')
        .ok_or_else(|| format!("invalid DeepSeek-V4 layer name {name:?}"))?;
    let physical = match local {
        "attn.wq_a.weight" => "attn_q_a.weight",
        "attn.q_norm.weight" => "attn_q_a_norm.weight",
        "attn.wq_b.weight" => "attn_q_b.weight",
        "attn.wkv.weight" => "attn_kv.weight",
        "attn.kv_norm.weight" => "attn_kv_a_norm.weight",
        "attn.wo_a.weight" => "attn_output_a.weight",
        "attn.wo_b.weight" => "attn_output_b.weight",
        "attn.attn_sink" => "attn_sinks.weight",
        "attn_norm.weight" => "attn_norm.weight",
        "ffn_norm.weight" => "ffn_norm.weight",
        "hc_attn_fn" => "hc_attn_fn.weight",
        "hc_attn_base" => "hc_attn_base.weight",
        "hc_attn_scale" => "hc_attn_scale.weight",
        "hc_ffn_fn" => "hc_ffn_fn.weight",
        "hc_ffn_base" => "hc_ffn_base.weight",
        "hc_ffn_scale" => "hc_ffn_scale.weight",
        "ffn.gate.weight" => "ffn_gate_inp.weight",
        "ffn.gate.tid2eid" => "ffn_gate_tid2eid.weight",
        "ffn.gate.bias" => "exp_probs_b.bias",
        "ffn.shared_experts.w1.weight" => "ffn_gate_shexp.weight",
        "ffn.shared_experts.w2.weight" => "ffn_down_shexp.weight",
        "ffn.shared_experts.w3.weight" => "ffn_up_shexp.weight",
        "attn.compressor.wkv.weight" => "attn_compressor_kv.weight",
        "attn.compressor.wgate.weight" => "attn_compressor_gate.weight",
        "attn.compressor.ape" => "attn_compressor_ape.weight",
        "attn.compressor.norm.weight" => "attn_compressor_norm.weight",
        "attn.indexer.wq_b.weight" => "indexer.attn_q_b.weight",
        "attn.indexer.weights_proj.weight" => "indexer.proj.weight",
        "attn.indexer.compressor.wkv.weight" => "indexer_compressor_kv.weight",
        "attn.indexer.compressor.wgate.weight" => "indexer_compressor_gate.weight",
        "attn.indexer.compressor.ape" => "indexer_compressor_ape.weight",
        "attn.indexer.compressor.norm.weight" => "indexer_compressor_norm.weight",
        _ => return Err(format!("no DeepSeek-V4 GGUF name for {name:?}")),
    };
    Ok(format!("blk.{layer}.{physical}"))
}

#[derive(Clone, Copy)]
enum V4ExpertStorage {
    Independent,
    MlxPacked,
    GgufPacked,
}

fn v4_expert_storage(args: &V4Args) -> V4ExpertStorage {
    if args.mlx_layout.is_some() {
        V4ExpertStorage::MlxPacked
    } else {
        V4ExpertStorage::Independent
    }
}

fn v4_target_specs(args: &V4Args, experts: V4ExpertStorage) -> Result<Vec<V4TensorSpec>, String> {
    let mut specs = v4_declared_specs(args, &args.parameters().statics)?;
    specs.extend(v4_declared_specs(
        args,
        &super::v4_specs::hyper_head_spec(args, "hc_head").map_err(|e| e.to_string())?,
    )?);
    for layer in 0..dimension(args.num_hidden_layers, "target layers")? {
        specs.extend(v4_block_specs(
            args,
            layer,
            &format!("layers.{layer}"),
            experts,
        )?);
    }
    Ok(specs)
}

fn v4_block_specs(
    args: &V4Args,
    layer: usize,
    root: &str,
    expert_storage: V4ExpertStorage,
) -> Result<Vec<V4TensorSpec>, String> {
    let mut specs = v4_declared_specs(
        args,
        &super::v4_specs::attention_spec(args, layer, &format!("{root}.attn"))
            .map_err(|e| e.to_string())?,
    )?;
    for normalization in
        super::v4_specs::block_normalizations(args, root).map_err(|e| e.to_string())?
    {
        specs.extend(v4_declared_specs(args, &normalization)?);
    }
    specs.extend(v4_declared_specs(
        args,
        &super::v4_specs::hyper_block_spec(args, root).map_err(|e| e.to_string())?,
    )?);
    let moe = super::v4_specs::moe_spec(args, layer, &format!("{root}.ffn"), None)
        .map_err(|e| e.to_string())?;
    // Published routers retain floating source storage, independently of materialization overrides.
    let mut router = v4_declared_specs(args, &moe.routed.parameters.selector)?;
    for tensor in &mut router {
        tensor.format = LinearFormat::Dense;
    }
    specs.extend(router);
    specs.extend(v4_declared_specs(args, &moe.routed.shared)?);
    if let Some(table) = &moe.token_table {
        specs.extend(v4_declared_specs(args, table)?);
    }
    let bank = &moe.routed.parameters.experts;
    let source = bank
        .packed_parameters()
        .map_err(|error| error.to_string())?;
    let read = source.unfused_shape();
    // Independent SafeTensors and packed GGUF banks are explicit layouts of the declared bank.
    match expert_storage {
        V4ExpertStorage::Independent => {
            let names = expert_sources::v4_names(&source, &format!("{root}.ffn"));
            for expert in &names.independent {
                for (name, shape) in [
                    (&expert.gate, read[1..].to_vec()),
                    (&expert.down, source.down().shape[1..].to_vec()),
                    (&expert.up, read[1..].to_vec()),
                ] {
                    specs.push(v4_spec(
                        name,
                        shape,
                        TensorOperation::Matrix,
                        args.expert_linear_format(),
                        LogicalParameterRole::LinearWeight,
                    ));
                }
            }
        }
        V4ExpertStorage::MlxPacked => {
            for (field, shape) in [
                ("w1", read.clone()),
                ("w3", read),
                ("w2", source.down().shape.clone()),
            ] {
                let name = format!("{root}.ffn.expert_banks.{field}.weight");
                specs.push(v4_spec(
                    name.clone(),
                    shape,
                    TensorOperation::Matrix,
                    args.linear_formats
                        .get(&name)
                        .copied()
                        .unwrap_or(LinearFormat::Dense),
                    LogicalParameterRole::LinearWeight,
                ));
            }
        }
        V4ExpertStorage::GgufPacked => {
            for (projection, shape) in [
                ("ffn_gate_exps.weight", read.clone()),
                ("ffn_down_exps.weight", source.down().shape.clone()),
                ("ffn_up_exps.weight", read),
            ] {
                specs.push(v4_spec(
                    format!("blk.{layer}.{projection}"),
                    shape,
                    TensorOperation::MxFp4Matrix,
                    LinearFormat::MxFp4,
                    LogicalParameterRole::LinearWeight,
                ));
            }
        }
    }
    Ok(specs)
}

pub(super) fn append_v4_draft_specs(
    specs: &mut Vec<V4TensorSpec>,
    args: &V4Args,
) -> Result<(), String> {
    let drafts = count(args.num_nextn_predict_layers, "draft layer count")?;
    if drafts == 0 {
        return Ok(());
    }
    let targets = dimension(args.num_hidden_layers, "target layer count")?;
    for depth in 0..drafts {
        specs.extend(v4_block_specs(
            args,
            targets + depth,
            &format!("mtp.{depth}"),
            v4_expert_storage(args),
        )?);
    }
    if args.dspark.is_some() {
        specs.extend(v4_declared_specs(
            args,
            &super::v4_specs::dspark_spec(args).map_err(|e| e.to_string())?,
        )?);
    } else {
        for depth in 0..drafts {
            specs.extend(v4_declared_specs(
                args,
                &super::v4_specs::prediction_spec(args, &format!("mtp.{depth}"))
                    .map_err(|e| e.to_string())?,
            )?);
        }
    }
    Ok(())
}

fn v4_declared_specs(
    args: &V4Args,
    spec: &impl DeclareLogicalParameters,
) -> Result<Vec<V4TensorSpec>, String> {
    spec.logical_parameters()
        .map_err(|e| e.to_string())?
        .into_iter()
        .map(|parameter| {
            let (operation, format) = match parameter.role {
                LogicalParameterRole::LinearWeight => (TensorOperation::Matrix, args.linear_format),
                LogicalParameterRole::Embedding | LogicalParameterRole::ResidualMixWeight => {
                    (TensorOperation::Matrix, LinearFormat::Dense)
                }
                LogicalParameterRole::RoutingTable => (TensorOperation::I32, LinearFormat::Dense),
                LogicalParameterRole::PositionBias => (TensorOperation::Dense, LinearFormat::Dense),
                LogicalParameterRole::Normalization
                | LogicalParameterRole::RoutingCorrection
                | LogicalParameterRole::AttentionSink
                | LogicalParameterRole::ResidualMixBias
                | LogicalParameterRole::ResidualMixScale => {
                    (TensorOperation::Vector, LinearFormat::Dense)
                }
                _ => return Err("unsupported V4 checkpoint declaration role".into()),
            };
            let format = if args.mlx_layout.is_some() {
                parameter
                    .linear_format
                    .map_or(format, |spec| spec.encoding())
            } else {
                format
            };
            Ok(v4_spec(
                parameter.parameter.id.as_str(),
                parameter.shape,
                operation,
                format,
                parameter.role,
            ))
        })
        .collect()
}

fn v4_spec(
    name: impl Into<String>,
    shape: Vec<usize>,
    operation: TensorOperation,
    format: LinearFormat,
    role: LogicalParameterRole,
) -> V4TensorSpec {
    V4TensorSpec {
        name: name.into(),
        shape,
        operation,
        format,
        role,
    }
}

fn v4_matrix_constraints(
    name: &str,
    shape: Vec<usize>,
    format: LinearFormat,
) -> Result<Vec<SafetensorsTensorConstraint>, String> {
    let scale = matches!(format, LinearFormat::E4M3BlockFp8(_) | LinearFormat::MxFp4).then(|| {
        let prefix = name.strip_suffix(".weight").unwrap_or(name);
        if format == LinearFormat::MxFp4 {
            MatrixScaleNames {
                key: format!("{prefix}.scale"),
                aliases: vec![format!("{prefix}.scales")],
            }
        } else {
            MatrixScaleNames {
                key: format!("{prefix}.weight_scale_inv"),
                aliases: vec![format!("{prefix}.scale")],
            }
        }
    });
    let mut constraints =
        matrix_for_linear_format(name, std::iter::empty::<String>(), shape, format, scale)
            .map_err(|error| error.to_string())?;
    if format == LinearFormat::MxFp4 {
        let mut bytes = constraints[0].shape.clone();
        *bytes.last_mut().expect("MXFP4 matrix") *= 4;
        constraints[0].alternate_shapes.push(bytes);
        constraints[0].dtype =
            StoredDtypeConstraint::OneOf(vec![StoredDtype::U32, StoredDtype::I8]);
        constraints[1].dtype = StoredDtypeConstraint::OneOf(vec![
            StoredDtype::F8E8M0,
            StoredDtype::U8,
            StoredDtype::F16,
            StoredDtype::BF16,
            StoredDtype::F32,
        ]);
    }
    Ok(constraints)
}

fn gguf_tensor(
    key: impl Into<String>,
    shape: Vec<usize>,
    operation: TensorOperation,
) -> GgufTensorConstraint {
    GgufTensorConstraint::required(key, shape, GgufTypeConstraint::OperationClass(operation))
}

fn dimension(value: i32, name: &str) -> Result<usize, String> {
    usize::try_from(value)
        .ok()
        .filter(|value| *value > 0)
        .ok_or_else(|| format!("{name} must be positive, got {value}"))
}

fn count(value: i32, name: &str) -> Result<usize, String> {
    usize::try_from(value).map_err(|_| format!("{name} must be nonnegative, got {value}"))
}

/// The two published DeepSeek-V4 GGUF draft precision profiles.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum V4GgufDraftPrecision {
    /// BF16 vocabulary weights and F32 hyper-connection projections.
    Bf16,
    /// BF16 vocabulary, attention, shared experts and context projection.
    Bf16Matrices,
    /// Q8_0 vocabulary and hyper-connection matrices with MXFP4 routed experts.
    MxFp4,
}

/// Exact physical tensor schema for a published split MTP or DSpark companion.
/// The normalized configuration supplies the target geometry and prediction depth.
pub fn v4_gguf_draft_plan(
    args: &V4Args,
    precision: V4GgufDraftPrecision,
) -> Result<GgufCheckpointPlan, String> {
    use oi_kit_inference_gguf::GgmlType;

    args.validate().map_err(|error| error.to_string())?;
    let depth = dimension(args.num_nextn_predict_layers, "draft depth")?;
    let target_layers = dimension(args.num_hidden_layers, "target layers")?;
    let hidden = dimension(args.hidden_size, "hidden size")?;
    let streams = dimension(args.hc_mult, "hyper connection count")?;
    let vocabulary = dimension(args.vocab_size, "vocabulary size")?;
    let dspark = args.dspark.is_some();
    let vocabulary_dtype = match precision {
        V4GgufDraftPrecision::Bf16 | V4GgufDraftPrecision::Bf16Matrices => GgmlType::Bf16,
        V4GgufDraftPrecision::MxFp4 => GgmlType::Q8_0,
    };
    let hyper_dtype = match precision {
        V4GgufDraftPrecision::Bf16 | V4GgufDraftPrecision::Bf16Matrices => GgmlType::F32,
        V4GgufDraftPrecision::MxFp4 => GgmlType::Q8_0,
    };
    if precision == V4GgufDraftPrecision::Bf16Matrices && !dspark {
        return Err("BF16 draft attention matrices are declared for DSpark only".into());
    }
    let matrix_dtype = if precision == V4GgufDraftPrecision::Bf16Matrices {
        GgmlType::Bf16
    } else {
        GgmlType::Q8_0
    };
    let mut tensors = Vec::new();
    let mut emit = |name: String, shape: Vec<usize>, dtype| {
        tensors.push(GgufTensorConstraint::required(
            name,
            shape,
            GgufTypeConstraint::Exact(dtype),
        ));
    };
    for local in 0..depth {
        let layer = target_layers + local;
        let physical_layer = if dspark { local } else { layer };
        let namespace = format!("mtp.{local}");
        for spec in v4_block_specs(args, layer, &namespace, V4ExpertStorage::GgufPacked)? {
            let key = if spec.operation == TensorOperation::MxFp4Matrix {
                spec.name
            } else {
                let name = spec
                    .name
                    .strip_prefix(&namespace)
                    .ok_or("draft parameter escaped its declared block")?;
                v4_gguf_physical_name(&format!("layers.{layer}{name}"))?
            };
            let (_, name) = key
                .strip_prefix("blk.")
                .and_then(|key| key.split_once('.'))
                .ok_or("invalid draft block tensor name")?;
            let dtype = if spec.operation == TensorOperation::MxFp4Matrix {
                GgmlType::MxFp4
            } else if name == "ffn_gate_inp.weight" {
                GgmlType::Bf16
            } else if matches!(name, "hc_attn_fn.weight" | "hc_ffn_fn.weight") {
                hyper_dtype
            } else if spec.shape.len() == 1 {
                GgmlType::F32
            } else {
                matrix_dtype
            };
            emit(format!("blk.{physical_layer}.{name}"), spec.shape, dtype);
        }
    }
    emit("output_norm.weight".into(), vec![hidden], GgmlType::F32);
    emit("output_hc_base.weight".into(), vec![streams], GgmlType::F32);
    emit("output_hc_scale.weight".into(), vec![1], GgmlType::F32);
    emit(
        "output_hc_fn.weight".into(),
        vec![
            streams,
            streams.checked_mul(hidden).ok_or("hyper width overflows")?,
        ],
        hyper_dtype,
    );
    if let Some(dspark) = &args.dspark {
        let captures = args
            .target_capture_policy
            .as_ref()
            .ok_or("missing DSpark target layers")?
            .len();
        let rank = dimension(dspark.markov_rank, "Markov rank")?;
        emit("enc.output_norm.weight".into(), vec![hidden], GgmlType::F32);
        emit(
            "fc.weight".into(),
            vec![
                hidden,
                captures
                    .checked_mul(hidden)
                    .ok_or("capture width overflows")?,
            ],
            matrix_dtype,
        );
        emit(
            "markov_w1.weight".into(),
            vec![vocabulary, rank],
            vocabulary_dtype,
        );
        emit(
            "markov_w2.weight".into(),
            vec![vocabulary, rank],
            vocabulary_dtype,
        );
        let width = hidden
            .checked_add(rank)
            .ok_or("confidence width overflows")?;
        let shape = match precision {
            V4GgufDraftPrecision::Bf16 | V4GgufDraftPrecision::Bf16Matrices => vec![1, width],
            V4GgufDraftPrecision::MxFp4 => vec![width],
        };
        emit("conf_proj.weight".into(), shape, GgmlType::Bf16);
    } else {
        for local in 0..depth {
            let root = format!("blk.{}.nextn", target_layers + local);
            for name in ["enorm.weight", "hnorm.weight", "shared_head_norm.weight"] {
                emit(format!("{root}.{name}"), vec![hidden], GgmlType::F32);
            }
            emit(
                format!("{root}.eh_proj.weight"),
                vec![
                    hidden,
                    hidden
                        .checked_mul(2)
                        .ok_or("MTP projection width overflows")?,
                ],
                GgmlType::Q8_0,
            );
        }
        emit(
            "token_embd.weight".into(),
            vec![vocabulary, hidden],
            vocabulary_dtype,
        );
        emit(
            "output.weight".into(),
            vec![vocabulary, hidden],
            vocabulary_dtype,
        );
    }
    GgufCheckpointPlan::new(
        if dspark {
            "DeepSeek-V4 DSpark GGUF"
        } else {
            "DeepSeek-V4 MTP GGUF"
        },
        tensors,
        Vec::new(),
        CatalogPolicy::strict(),
    )
    .map_err(|error| error.to_string())
}

/// Admits a split GGUF draft against the target's normalized prediction configuration.
pub fn resolve_v4_gguf_draft(
    checkpoint: &oi_kit_inference_gguf::Checkpoint,
    args: &V4Args,
    precision: V4GgufDraftPrecision,
) -> Result<oi_kit_inference_checkpoint::validation::ResolvedCheckpointPlan, String> {
    use oi_kit_inference_gguf::MetadataValue;

    let schema = v4_gguf_draft_plan(args, precision)?;
    let metadata = checkpoint.metadata();
    let namespace = if args.dspark.is_some() {
        "dflash"
    } else {
        "deepseek4"
    };
    if metadata
        .get("general.architecture")
        .and_then(MetadataValue::as_str)
        != Some(namespace)
        || metadata.get("general.type").and_then(MetadataValue::as_str) != Some("model")
    {
        return Err("GGUF artifact does not declare the selected V4 draft role".into());
    }
    let require = |key: &str, expected: i32| {
        let field = format!("{namespace}.{key}");
        if metadata.get(&field).and_then(MetadataValue::as_i64) == Some(i64::from(expected)) {
            Ok(())
        } else {
            Err(format!(
                "GGUF draft {field} differs from the target prediction configuration"
            ))
        }
    };
    require("embedding_length", args.hidden_size)?;
    require("expert_gating_func", 4)?;
    if let Some(dspark) = &args.dspark {
        require("block_count", args.num_nextn_predict_layers)?;
        require("block_size", dspark.block_size)?;
        let policy = args
            .target_capture_policy
            .as_ref()
            .ok_or("missing DSpark target layers")?;
        // GGUF indexes hidden boundaries, with index zero reserved for the embedding.
        let layers = metadata
            .get("dflash.target_layers")
            .and_then(MetadataValue::to_i64_vec)
            .ok_or("GGUF DSpark target layers are missing")?;
        if layers
            .iter()
            .copied()
            .ne(policy.layer_ids().iter().map(|&layer| layer as i64 + 1))
        {
            return Err("GGUF DSpark capture layers differ from the selected target".into());
        }
    } else {
        require(
            "block_count",
            args.num_hidden_layers
                .checked_add(args.num_nextn_predict_layers)
                .ok_or("MTP block count overflows")?,
        )?;
        require("nextn_predict_layers", args.num_nextn_predict_layers)?;
    }
    oi_kit_inference_checkpoint::validation::resolve_gguf_plan(checkpoint, &schema)
        .map_err(|error| format!("{error:?}"))
}
