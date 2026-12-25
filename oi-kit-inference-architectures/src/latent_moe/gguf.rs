//! Metadata and geometry shared by latent-attention GGUF decoders.
use super::config::*;
use crate::GgufTensorCatalog;
use oi_kit_inference_checkpoint::LinearFormat;
use oi_kit_inference_core::LayerSchedule;
use oi_kit_inference_gguf::{MetadataArray, MetadataValue};
use std::collections::HashMap;
/// Returns whether a DeepSeek2 catalog stores the MLA B projection as
/// separate key and value tensors rather than one fused tensor.
pub fn mla_moe_uses_split_kv(catalog: &impl GgufTensorCatalog) -> bool {
    catalog.contains("blk.0.attn_k_b.weight")
}

pub(crate) fn parse(
    catalog: &impl GgufTensorCatalog,
    metadata: &HashMap<String, MetadataValue>,
    layout: MlaLayout,
    routing: Routing,
    query_scaling: Option<crate::decoder::PositionQueryScaling>,
) -> Result<MlaMoeArgs, ConfigError> {
    let architecture = gguf_string(metadata, "general.architecture")?;
    let key = |suffix: &str| format!("{architecture}.{suffix}");
    let rope = gguf_i32(metadata, &key("rope.dimension_count"))?;
    let split = mla_moe_uses_split_kv(catalog);
    let fused = catalog.contains("blk.0.attn_kv_b.weight");
    if split == fused {
        return Err(invalid(
            "GGUF catalog must contain exactly one fused or split MLA KV-B layout",
        ));
    }
    // Fused files predating the dedicated MLA keys publish the uncompressed
    // head widths in the ordinary attention keys.
    let width = |ordinary, mla| {
        let field = if fused && !metadata.contains_key(&key(mla)) {
            ordinary
        } else {
            mla
        };
        gguf_i32(metadata, &key(field))
    };
    let key_width = width("attention.key_length", "attention.key_length_mla")?;
    let groups = match (
        metadata.contains_key(&key("expert_group_count")),
        metadata.contains_key(&key("expert_group_used_count")),
    ) {
        (true, true) => (
            gguf_i32(metadata, &key("expert_group_count"))?,
            gguf_i32(metadata, &key("expert_group_used_count"))?,
        ),
        (false, false) => (1, 1),
        _ => {
            return Err(invalid(
                "GGUF expert group counts must be declared together",
            ))
        }
    };
    let nope = key_width
        .checked_sub(rope)
        .ok_or_else(|| invalid("GGUF MLA key length is smaller than its rotary length"))?;
    let query_rank = gguf_optional_i64(metadata, &key("attention.q_lora_rank"))?
        .map(i32::try_from)
        .transpose()
        .map_err(|_| invalid("GGUF query LoRA rank exceeds i32"))?
        .filter(|rank| *rank > 0);
    let rope_scaling = parse_gguf_yarn(metadata, &architecture, true)?;
    let gating = match routing {
        Routing::Softmax => 1,
        Routing::CorrectedSigmoid => 2,
    };
    if gguf_optional_i64(metadata, &key("expert_gating_func"))?.is_some_and(|g| g != gating) {
        return Err(invalid("GGUF expert gating does not match the decoder"));
    }
    let count = gguf_i32(metadata, &key("block_count"))?;
    let dense = gguf_i32(metadata, &key("leading_dense_block_count"))?;
    if !(1..=4096).contains(&count) || !(0..=count).contains(&dense) {
        return Err(invalid("invalid GGUF layer schedule"));
    }
    let layer_schedule = LayerSchedule::new(
        count as usize,
        (0..count)
            .map(|i| {
                if i < dense {
                    LayerPolicy::DenseMlp
                } else {
                    LayerPolicy::SparseMoe
                }
            })
            .collect(),
    )
    .map_err(|e| invalid(e.to_string()))?;
    let mut args = MlaMoeArgs::new(MlaMoePolicy {
        static_fp8: false,
        layer_schedule,
        layout,
        split_kv: split,
        routing,
        query_scaling,
        model_type: layout.family().canonical_name().into(),
        hidden_size: gguf_i32(metadata, &key("embedding_length"))?,
        intermediate_size: gguf_i32(metadata, &key("feed_forward_length"))?,
        moe_intermediate_size: gguf_i32(metadata, &key("expert_feed_forward_length"))?,
        num_hidden_layers: gguf_i32(metadata, &key("block_count"))?,
        num_attention_heads: gguf_i32(metadata, &key("attention.head_count"))?,
        vocab_size: gguf_vocab_size(metadata, &architecture)?,
        rms_norm_eps: gguf_f32(metadata, &key("attention.layer_norm_rms_epsilon"))?,
        max_position_embeddings: gguf_i32(metadata, &key("context_length"))?,
        rope_theta: gguf_optional_f32(metadata, &key("rope.freq_base"))?.unwrap_or(10000.),
        rope_interleave: true,
        rope_scaling,
        q_lora_rank: query_rank,
        kv_lora_rank: gguf_i32(metadata, &key("attention.kv_lora_rank"))?,
        qk_nope_head_dim: nope,
        qk_rope_head_dim: rope,
        v_head_dim: width("attention.value_length", "attention.value_length_mla")?,
        n_routed_experts: gguf_i32(metadata, &key("expert_count"))?,
        n_shared_experts: gguf_optional_i64(metadata, &key("expert_shared_count"))?
            .map(i32::try_from)
            .transpose()
            .map_err(|_| invalid("GGUF shared expert count exceeds i32"))?
            .unwrap_or(1),
        num_experts_per_tok: gguf_i32(metadata, &key("expert_used_count"))?,
        n_group: groups.0,
        topk_group: groups.1,
        norm_topk_prob: gguf_optional_bool(metadata, &key("expert_weights_norm"))?.unwrap_or(true),
        routed_scaling_factor: gguf_optional_f32(metadata, &key("expert_weights_scale"))?
            .unwrap_or(1.0),
        num_nextn_predict_layers: 0,
        tie_word_embeddings: false,
        linear_format: LinearFormat::Dense,
        linear_formats: Default::default(),
    })?;
    args.fused_gate_up = catalog.contains("blk.0.ffn_gate_up_exps.weight");

    Ok(args)
}

pub(crate) fn parse_gguf_yarn(
    metadata: &HashMap<String, MetadataValue>,
    architecture: &str,
    deepseek2_log_multiplier: bool,
) -> Result<Option<YarnConfig>, ConfigError> {
    let key = |suffix: &str| format!("{architecture}.{suffix}");
    match gguf_optional_string(metadata, &key("rope.scaling.type"))? {
        None => Ok(None),
        Some(kind) if matches!(kind.as_str(), "none" | "default") => Ok(None),
        Some(kind) if kind == "yarn" => Ok(Some(YarnConfig {
            r#type: kind,
            factor: gguf_f32(metadata, &key("rope.scaling.factor"))?,
            original_max_position_embeddings: gguf_i32(
                metadata,
                &key("rope.scaling.original_context_length"),
            )?,
            beta_fast: gguf_optional_f32(metadata, &key("rope.scaling.yarn_beta_fast"))?
                .unwrap_or_else(default_beta_fast),
            beta_slow: gguf_optional_f32(metadata, &key("rope.scaling.yarn_beta_slow"))?
                .unwrap_or_else(default_beta_slow),
            mscale: 1.0,
            mscale_all_dim: if deepseek2_log_multiplier {
                gguf_optional_f32(metadata, &key("rope.scaling.yarn_log_multiplier"))?
                    .map(|value| value / 0.1)
                    .unwrap_or(1.0)
            } else {
                0.0
            },
        })),
        Some(kind) => Err(ConfigError::Invalid(format!(
            "{architecture} GGUF RoPE scaling {kind:?} is unsupported"
        ))),
    }
}

pub(crate) fn gguf_vocab_size(
    metadata: &HashMap<String, MetadataValue>,
    architecture: &str,
) -> Result<i32, ConfigError> {
    gguf_i32(metadata, &format!("{architecture}.vocab_size"))
}

pub(crate) fn gguf_string(
    metadata: &HashMap<String, MetadataValue>,
    key: &str,
) -> Result<String, ConfigError> {
    gguf_optional_string(metadata, key)?.ok_or_else(|| gguf_missing(key))
}

pub(crate) fn gguf_optional_string(
    metadata: &HashMap<String, MetadataValue>,
    key: &str,
) -> Result<Option<String>, ConfigError> {
    match metadata.get(key) {
        Some(MetadataValue::String(value)) => Ok(Some(value.clone())),
        Some(_) => Err(gguf_wrong_type(key)),
        None => Ok(None),
    }
}

pub(crate) fn gguf_i32(
    metadata: &HashMap<String, MetadataValue>,
    key: &str,
) -> Result<i32, ConfigError> {
    let value = gguf_optional_i64(metadata, key)?.ok_or_else(|| gguf_missing(key))?;
    i32::try_from(value)
        .map_err(|_| ConfigError::Invalid(format!("GGUF metadata value {key:?} exceeds i32")))
}

pub(crate) fn gguf_optional_i64(
    metadata: &HashMap<String, MetadataValue>,
    key: &str,
) -> Result<Option<i64>, ConfigError> {
    match metadata.get(key) {
        Some(value) => value.as_i64().map(Some).ok_or_else(|| gguf_wrong_type(key)),
        None => Ok(None),
    }
}

pub(crate) fn gguf_f32(
    metadata: &HashMap<String, MetadataValue>,
    key: &str,
) -> Result<f32, ConfigError> {
    gguf_optional_f32(metadata, key)?.ok_or_else(|| gguf_missing(key))
}

pub(crate) fn gguf_optional_f32(
    metadata: &HashMap<String, MetadataValue>,
    key: &str,
) -> Result<Option<f32>, ConfigError> {
    match metadata.get(key) {
        Some(value) => value.as_f32().map(Some).ok_or_else(|| gguf_wrong_type(key)),
        None => Ok(None),
    }
}

pub(crate) fn gguf_optional_bool(
    metadata: &HashMap<String, MetadataValue>,
    key: &str,
) -> Result<Option<bool>, ConfigError> {
    match metadata.get(key) {
        Some(MetadataValue::Bool(value)) => Ok(Some(*value)),
        Some(value) => value
            .as_i64()
            .map(|value| Some(value != 0))
            .ok_or_else(|| gguf_wrong_type(key)),
        None => Ok(None),
    }
}

pub(crate) fn gguf_bool(
    metadata: &HashMap<String, MetadataValue>,
    key: &str,
) -> Result<bool, ConfigError> {
    gguf_optional_bool(metadata, key)?.ok_or_else(|| gguf_missing(key))
}

pub(crate) fn gguf_i32_array(
    metadata: &HashMap<String, MetadataValue>,
    key: &str,
) -> Result<Vec<i32>, ConfigError> {
    metadata
        .get(key)
        .and_then(MetadataValue::to_i64_vec)
        .ok_or_else(|| gguf_wrong_type(key))?
        .into_iter()
        .map(|value| {
            i32::try_from(value).map_err(|_| {
                ConfigError::Invalid(format!("GGUF metadata array {key:?} exceeds i32"))
            })
        })
        .collect()
}

pub(crate) fn gguf_uniform_f32_array(
    metadata: &HashMap<String, MetadataValue>,
    key: &str,
    expected: i32,
) -> Result<f32, ConfigError> {
    let values = match metadata.get(key) {
        Some(MetadataValue::Array(MetadataArray::Float32(values))) => values.clone(),
        Some(MetadataValue::Array(MetadataArray::Float64(values))) => {
            values.iter().map(|value| *value as f32).collect()
        }
        _ => return Err(gguf_wrong_type(key)),
    };
    let expected = usize::try_from(expected)
        .map_err(|_| ConfigError::Invalid("GGUF array length is negative".into()))?;
    if values.len() != expected || values.is_empty() {
        return Err(ConfigError::Invalid(format!(
            "GGUF metadata array {key:?} has {} values, expected {expected}",
            values.len()
        )));
    }
    let first = values[0];
    if values
        .iter()
        .any(|value| value.to_bits() != first.to_bits())
    {
        return Err(ConfigError::Invalid(format!(
            "GGUF metadata array {key:?} must be uniform"
        )));
    }
    Ok(first)
}

pub(crate) fn gguf_missing(key: &str) -> ConfigError {
    ConfigError::Invalid(format!("GGUF metadata is missing required key {key:?}"))
}

pub(crate) fn gguf_wrong_type(key: &str) -> ConfigError {
    ConfigError::Invalid(format!("GGUF metadata key {key:?} has the wrong type"))
}
