//! Released source-format extensions over retained assistant parameter declarations.

use super::integration::MuseAssistantConfig;
use crate::external_assistant::AssistantParameterDeclarations;
use oi_kit_inference_checkpoint::{
    schema::{
        matrix_for_linear_format, CatalogPolicy, GgufCheckpointPlan, GgufTensorConstraint,
        GgufTypeConstraint, SafetensorsCheckpointPlan, SafetensorsTensorConstraint,
        StoredDtypeConstraint, TensorOperation,
    },
    LinearFormat, StoredDtype, WeightQuantization,
};
use oi_kit_inference_nn::{DeclareLogicalParameters, LogicalParameterRole};
use std::collections::HashMap;

pub(super) fn safetensors_plan(
    parameters: &AssistantParameterDeclarations,
    config: &MuseAssistantConfig,
) -> Result<SafetensorsCheckpointPlan, String> {
    let glimmer = matches!(config, MuseAssistantConfig::Glimmer(_));
    let mut tensors = Vec::new();
    for parameter in parameters.logical_parameters().map_err(|e| e.to_string())? {
        let name = parameter.parameter.id.as_str();
        let encoding = parameter.linear_format.map(|f| f.encoding());
        if let Some(format) = encoding.filter(|f| glimmer || *f != LinearFormat::Dense) {
            tensors.extend(
                matrix_for_linear_format(
                    name,
                    std::iter::empty::<String>(),
                    parameter.shape,
                    format,
                    None,
                )
                .map_err(|e| e.to_string())?,
            );
            continue;
        }
        let dtype = if glimmer {
            if parameter.role != LogicalParameterRole::Normalization {
                return Err(format!("unsupported DFlash source parameter {name}"));
            }
            StoredDtypeConstraint::Floating
        } else {
            StoredDtypeConstraint::Exact(if parameter.role == LogicalParameterRole::TokenMapping {
                StoredDtype::I64
            } else {
                StoredDtype::BF16
            })
        };
        let mut tensor = SafetensorsTensorConstraint::required(name, parameter.shape, dtype);
        tensor.linear_format = encoding;
        tensors.push(tensor);
    }
    if let MuseAssistantConfig::Spark(config) = config {
        if let Some(package) = config.released().package {
            package.expand(&mut tensors)?;
        }
    }
    let name = match config {
        MuseAssistantConfig::Glimmer(_) => "Muse-Glimmer DFlash SafeTensors",
        MuseAssistantConfig::GemmaDFlash(_) => return Err("Gemma DFlash requires GGUF".into()),
        MuseAssistantConfig::Spark(c) => c.released().identity().architecture(),
    };
    SafetensorsCheckpointPlan::new(name, tensors, Vec::new(), CatalogPolicy::strict())
        .map_err(|e| e.to_string())
}

pub(super) fn gguf_plan(
    parameters: &AssistantParameterDeclarations,
    config: &MuseAssistantConfig,
) -> Result<GgufCheckpointPlan, String> {
    let dflash2 = matches!(config, MuseAssistantConfig::Spark(config) if config.released().gguf());
    if !dflash2
        && !matches!(
            config,
            MuseAssistantConfig::Glimmer(_) | MuseAssistantConfig::GemmaDFlash(_)
        )
    {
        return Err("no released Spark assistant GGUF format is declared".into());
    }
    let mut tensors = Vec::new();
    for parameter in parameters.logical_parameters().map_err(|e| e.to_string())? {
        let name = parameter.parameter.id.as_str();
        let key = dflash_gguf_source_name(name)?;
        let dtype = if dflash2 && name.ends_with(".base_kernel") {
            GgufTypeConstraint::Exact(oi_kit_inference_gguf::GgmlType::F32)
        } else {
            GgufTypeConstraint::OperationClass(match parameter.role {
                LogicalParameterRole::Normalization => TensorOperation::Vector,
                LogicalParameterRole::LinearWeight => TensorOperation::Matrix,
                LogicalParameterRole::Embedding if dflash2 => TensorOperation::Matrix,
                _ => return Err(format!("unsupported DFlash GGUF parameter {name}")),
            })
        };
        tensors.push(GgufTensorConstraint::required(key, parameter.shape, dtype));
    }
    GgufCheckpointPlan::new("DFlash GGUF", tensors, Vec::new(), CatalogPolicy::strict())
        .map_err(|e| e.to_string())
}

const DFLASH_GGUF_STATICS: [(&str, &str); 6] = [
    ("fc.weight", "encoder.fc.weight"),
    ("enc.output_norm.weight", "encoder.output_norm_enc.weight"),
    ("output_norm.weight", "norm.weight"),
    (
        "selector_hidden.weight",
        "candidate_selector.hidden_projection.weight",
    ),
    (
        "selector_predecessor.weight",
        "candidate_selector.predecessor_codebook",
    ),
    (
        "selector_successor.weight",
        "candidate_selector.successor_codebook",
    ),
];
const DFLASH2_GGUF_CONVOLUTIONS: [(&str, &str); 4] = [
    ("attn_conv_base", "attention_conv.base_kernel"),
    (
        "attn_conv_proj.weight",
        "attention_conv.kernel_projection.weight",
    ),
    ("ffn_conv_base", "mlp_conv.base_kernel"),
    ("ffn_conv_proj.weight", "mlp_conv.kernel_projection.weight"),
];
const DFLASH_GGUF_BLOCK_FIELDS: [(&str, &str); 11] = [
    ("attn_norm", "input_layernorm"),
    ("ffn_norm", "post_attention_layernorm"),
    ("attn_q_norm", "self_attn.q_norm"),
    ("attn_k_norm", "self_attn.k_norm"),
    ("attn_q", "self_attn.q_proj"),
    ("attn_k", "self_attn.k_proj"),
    ("attn_v", "self_attn.v_proj"),
    ("attn_output", "self_attn.o_proj"),
    ("ffn_gate", "mlp.gate_proj"),
    ("ffn_up", "mlp.up_proj"),
    ("ffn_down", "mlp.down_proj"),
];
fn dflash_gguf_source_name(target: &str) -> Result<String, String> {
    if let Some((source, _)) = DFLASH_GGUF_STATICS
        .iter()
        .find(|(_, canonical)| *canonical == target)
    {
        return Ok((*source).into());
    }
    if let Some((layer, field)) = target
        .strip_prefix("layers.")
        .and_then(|rest| rest.split_once('.'))
    {
        if let Some((source, _)) = DFLASH2_GGUF_CONVOLUTIONS
            .iter()
            .find(|(_, canonical)| *canonical == field)
        {
            return Ok(format!("blk.{layer}.{source}"));
        }
        for (source, canonical) in DFLASH_GGUF_BLOCK_FIELDS {
            if field == format!("{canonical}.weight") {
                return Ok(format!("blk.{layer}.{source}.weight"));
            }
        }
    }
    Err(format!(
        "DFlash parameter {target} has no GGUF source extension"
    ))
}
/// Translates one released DFlash GGUF tensor to neutral parameter identity.
pub fn translate_dflash_gguf_weight_name(name: &str) -> String {
    // Affine GGUF projections publish scale and bias outputs beside the primary.
    fn translate(source: &str, target: &str, name: &str) -> Option<String> {
        if source == name {
            return Some(target.into());
        }
        let module = source.strip_suffix(".weight")?;
        let companion = name.strip_prefix(module)?.strip_prefix('.')?;
        if !matches!(companion, "scales" | "biases") {
            return None;
        }
        let target_module = target.strip_suffix(".weight").unwrap_or(target);
        Some(format!("{target_module}.{companion}"))
    }

    if let Some(target) = DFLASH_GGUF_STATICS
        .iter()
        .find_map(|(source, target)| translate(source, target, name))
    {
        return target;
    }
    let Some((layer, parameter)) = name
        .strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
    else {
        return name.into();
    };
    if let Some(target) = DFLASH2_GGUF_CONVOLUTIONS
        .iter()
        .find_map(|(source, target)| translate(source, target, parameter))
    {
        return format!("layers.{layer}.{target}");
    }
    for (source, target) in DFLASH_GGUF_BLOCK_FIELDS {
        if parameter == source || parameter.starts_with(&format!("{source}.")) {
            return format!("layers.{layer}.{}", parameter.replacen(source, target, 1));
        }
    }
    name.into()
}

/// Checks the encodings actually retained after complete assistant projection.
pub(super) fn validate_selected_formats(
    parameters: &impl DeclareLogicalParameters,
    formats: &HashMap<String, WeightQuantization>,
) -> Result<(), String> {
    validate_formats(parameters, formats)?;
    crate::format_references::validate_matrices(
        parameters.logical_parameters().map_err(|e| e.to_string())?,
        formats
            .iter()
            .map(|(name, format)| (name.as_str(), Some((*format).into()))),
    )
    .map_err(|e| e.to_string())
}

pub(super) fn validate_formats(
    parameters: &impl DeclareLogicalParameters,
    formats: &HashMap<String, WeightQuantization>,
) -> Result<(), String> {
    let parameters = parameters.logical_parameters().map_err(|e| e.to_string())?;
    for (name, format) in formats {
        let parameter = parameters
            .iter()
            .find(|p| p.parameter.id.as_str() == name && p.linear_format.is_some())
            .ok_or_else(|| format!("{name} is not a declared assistant matrix"))?;
        format.validate().map_err(|e| e.to_string())?;
        oi_kit_inference_checkpoint::schema::matrix_for_linear_format(
            name,
            std::iter::empty::<String>(),
            parameter.shape.clone(),
            (*format).into(),
            None,
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}
