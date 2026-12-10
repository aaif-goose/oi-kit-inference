//! Gemma channel FP8 attention and compressed-tensors NVFP4 feed-forward weights.
use super::*;
use oi_kit_inference_checkpoint::{
    recipe::RecipeDtype, schema::TensorRole, store::TensorSelection, BlockFp8Format,
    BlockFp8ScaleEncoding, LinearFormat, StoredDtype,
};
use oi_kit_inference_nn::{DeclareLogicalParameters, LogicalParameterRole};
use serde_json::Value;

pub(super) fn resolve(family: &FamilyConfig, q: &Value) -> Result<Option<FamilyConfig>, String> {
    if q["quant_method"] != "compressed-tensors" || q["format"] != "mixed-precision" {
        return Ok(None);
    }
    let invalid = || "unsupported Gemma 4 mixed compressed-tensors policy".to_string();
    let groups = q["config_groups"].as_object().ok_or_else(invalid)?;
    let mut formats = groups.values().map(|g| g["format"].as_str());
    if groups.len() != 2
        || !formats.clone().any(|f| f == Some("float-quantized"))
        || !formats.any(|f| f == Some("nvfp4-pack-quantized"))
        || q["quantization_status"] != "compressed"
    {
        return Err(invalid());
    }
    for group in groups.values() {
        let weight = &group["weights"];
        let input = &group["input_activations"];
        let targets = &group["targets"];
        let (bits, strategy) = if group["format"] == "float-quantized" {
            if targets != &serde_json::json!([r"re:.*self_attn\.(q|k|v|o)_proj$"])
                || input["strategy"] != "token"
                || input["dynamic"] != true
            {
                return Err(invalid());
            }
            (8, "channel")
        } else {
            if targets
                != &serde_json::json!([
                    r"re:.*\.experts\.\d+\.(gate|up|down)_proj$",
                    r"re:.*language_model.*\.mlp\.(gate|up|down)_proj$",
                ])
                || weight["group_size"] != 16
                || weight["scale_dtype"] != "torch.float8_e4m3fn"
                || input["strategy"] != "tensor_group"
                || input["dynamic"] != "local"
                || input["group_size"] != 16
                || input["scale_dtype"] != "torch.float8_e4m3fn"
            {
                return Err(invalid());
            }
            (4, "tensor_group")
        };
        if weight["num_bits"] != bits
            || weight["type"] != "float"
            || weight["dynamic"] != false
            || weight["symmetric"] != true
            || weight["strategy"] != strategy
            || !group["output_activations"].is_null()
            || input["num_bits"] != bits
            || input["type"] != "float"
            || input["symmetric"] != true
        {
            return Err(invalid());
        }
    }
    let cache = &q["kv_cache_scheme"];
    if cache["type"] != "float"
        || cache["num_bits"] != 8
        || cache["strategy"] != "tensor"
        || cache["dynamic"] != false
        || cache["symmetric"] != true
    {
        return Err(invalid());
    }
    let mut formats = HashMap::new();
    for attention in family.attention_scopes() {
        for projection in attention.projections() {
            let layout =
                BlockFp8Format::new(1, projection.input, BlockFp8ScaleEncoding::FloatingPoint)
                    .map_err(|error| error.to_string())?;
            formats.insert(
                projection.weight.id.to_string(),
                LinearFormat::E4M3BlockFp8(layout),
            );
        }
    }
    for dense in family.dense_scopes() {
        for slot in dense
            .logical_parameters()
            .map_err(|error| error.to_string())?
        {
            if slot.role == LogicalParameterRole::LinearWeight {
                formats.insert(slot.parameter.id.to_string(), LinearFormat::NvFp4);
            }
        }
    }
    for (_, scope) in family.routed_layers() {
        let bank = scope
            .routed
            .experts
            .packed_parameters()
            .map_err(|error| error.to_string())?;
        for slot in [bank.gate_up(), bank.down()] {
            formats.insert(slot.parameter.id.to_string(), LinearFormat::NvFp4);
        }
    }
    with_matrix_formats(family, formats).map(Some)
}

pub(super) fn attention_constraints(
    source: &str,
    target: &str,
    shape: Vec<usize>,
    format: LinearFormat,
) -> Result<Vec<SafetensorsTensorConstraint>, String> {
    let module = stem(source)?;
    let mut slots = matrix_for_linear_format(
        source,
        [target],
        shape,
        format,
        Some(oi_kit_inference_checkpoint::schema::MatrixScaleNames {
            key: format!("{module}.weight_scale"),
            aliases: vec![],
        }),
    )
    .map_err(|e| e.to_string())?;
    slots[1].dtype = StoredDtypeConstraint::Exact(StoredDtype::BF16);
    slots[1].role = TensorRole::RecipeInput;
    slots[1].linear_companion = None;
    Ok(slots)
}

pub(super) fn weight_constraints(
    module: &str,
    shape: &[usize],
) -> Result<Vec<SafetensorsTensorConstraint>, String> {
    let &[rows, columns] = shape else {
        return Err(format!(
            "compressed NVFP4 projection {module} is not a matrix"
        ));
    };
    let encoding = oi_kit_inference_checkpoint::nvfp4::NvFp4MatrixFormat::new(rows, columns, 1)
        .map_err(|e| e.to_string())?;
    let exact = |suffix, shape: Vec<_>, dtype, role| {
        let mut slot = SafetensorsTensorConstraint::required(
            format!("{module}.{suffix}"),
            shape,
            StoredDtypeConstraint::Exact(dtype),
        );
        slot.role = role;
        slot
    };
    Ok(vec![
        exact(
            "weight_packed",
            encoding.packed_shape().to_vec(),
            StoredDtype::U8,
            TensorRole::RecipeInput,
        ),
        exact(
            "weight_scale",
            encoding.block_scale_shape().to_vec(),
            StoredDtype::F8E4M3,
            TensorRole::RecipeInput,
        ),
        exact(
            "weight_global_scale",
            vec![1],
            StoredDtype::F32,
            TensorRole::RecipeInput,
        ),
        exact(
            "input_global_scale",
            vec![1],
            StoredDtype::F32,
            TensorRole::ArtifactMetadata,
        ),
    ])
}

pub(super) fn kv_cache_constraints(
    path: &str,
) -> impl Iterator<Item = SafetensorsTensorConstraint> + '_ {
    ["k_scale", "v_scale"].into_iter().map(move |suffix| {
        let mut slot = SafetensorsTensorConstraint::required(
            format!("{path}.self_attn.{suffix}"),
            vec![1],
            StoredDtypeConstraint::Exact(StoredDtype::BF16),
        );
        // The portable KV cache operates in its selected floating precision.
        slot.role = TensorRole::ArtifactMetadata;
        slot
    })
}

pub(super) fn dense_recipes(
    dense: &super::super::text::specs::DenseSpec,
    layer: usize,
) -> Result<BTreeMap<String, DerivedWeightRecipe>, String> {
    let mut recipes = BTreeMap::new();
    for parameter in dense
        .logical_parameters()
        .map_err(|error| error.to_string())?
    {
        let target = parameter.parameter.id.to_string();
        let Some((_, local)) = target.split_once(&format!(".layers.{layer}.")) else {
            return Err(format!("invalid Gemma dense parameter {target}"));
        };
        let source = format!("{}.{local}", released_layer_path(layer));
        let module = match parameter.role {
            LogicalParameterRole::LinearWeight => stem(&source)?,
            _ => continue,
        };
        let [rows, columns] = parameter.shape.as_slice() else {
            return Err(format!(
                "compressed NVFP4 projection {module} is not a matrix"
            ));
        };
        let source = |suffix| {
            Box::new(DerivedWeightRecipe::source(
                format!("{module}.{suffix}"),
                TensorSelection::Full,
            ))
        };
        let spec = parameter
            .linear_format
            .ok_or("NVFP4 projection lacks a declared encoding")?;
        recipes.insert(
            target,
            DerivedWeightRecipe::View {
                input: source("weight_packed"),
                dtype: RecipeDtype::U32,
                shape: vec![*rows, *columns / 8],
            },
        );
        let scale = spec.scale().ok_or("NVFP4 projection lacks a block scale")?;
        recipes.insert(
            scale.id.to_string(),
            DerivedWeightRecipe::View {
                input: source("weight_scale"),
                dtype: RecipeDtype::U8,
                shape: vec![*rows, *columns / 16],
            },
        );
        let global = spec
            .global_scale()
            .ok_or("NVFP4 projection lacks a global scale")?;
        recipes.insert(
            global.id.to_string(),
            DerivedWeightRecipe::ReciprocalF32Scale {
                input: Box::new(DerivedWeightRecipe::Reshape {
                    input: source("weight_global_scale"),
                    shape: vec![],
                }),
            },
        );
    }
    Ok(recipes)
}

pub(super) fn attention_recipes(
    attention: &super::super::text::specs::AttentionSpec,
) -> Result<BTreeMap<String, DerivedWeightRecipe>, String> {
    attention
        .projections()
        .into_iter()
        .map(|projection| {
            let name = projection.weight.id.as_str();
            let module = stem(name)?;
            let scale = projection
                .format
                .scale()
                .ok_or("FP8 attention projection lacks a channel scale")?;
            Ok((
                scale.id.to_string(),
                DerivedWeightRecipe::source(
                    format!("{module}.weight_scale"),
                    TensorSelection::Full,
                ),
            ))
        })
        .collect()
}

pub(super) fn stem(name: &str) -> Result<&str, String> {
    name.strip_suffix(".weight")
        .ok_or_else(|| format!("invalid compressed matrix name {name}"))
}
