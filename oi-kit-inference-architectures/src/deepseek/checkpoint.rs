//! Pure checkpoint naming, schemas, and derived-weight recipes for MLA/MoE and DeepSeek-V4 decoders.

use std::{collections::BTreeMap, ops::Range};

use oi_kit_inference_checkpoint::schema::{
    matrix_for_linear_format, CatalogPolicy, GgufCheckpointPlan, GgufTensorConstraint,
    GgufTypeConstraint, MatrixScaleNames, SafetensorsCheckpointPlan, SafetensorsTensorConstraint,
    StoredDtypeConstraint, TensorOperation,
};
use oi_kit_inference_checkpoint::{
    expert::{resolve_gated_product_expert_recipes, GatedProductExpertRecipes},
    recipe::RecipeCatalog,
};
use oi_kit_inference_checkpoint::{recipe::DerivedWeightRecipe, store::TensorSelection};
use oi_kit_inference_checkpoint::{LinearFormat, StoredDtype, WeightQuantization};

use super::config::V4Args;
pub use crate::latent_moe::checkpoint::*;
use oi_kit_inference_nn::{DeclareLogicalParameters, LogicalParameterRole};
pub(crate) mod compressed_glm;
pub(crate) mod v4_mlx;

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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// The two published DeepSeek-V4 GGUF draft precision profiles.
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
