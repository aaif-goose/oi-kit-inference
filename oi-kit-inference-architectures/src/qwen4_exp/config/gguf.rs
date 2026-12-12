//! Published qwen4exp text metadata, llama.cpp 2145525a4081d66ff1a87cf43ef809f95a85ac0c;
//! the prediction head (`nextn_predict_layers`) follows llama.cpp
//! 1579b02545274244eb159d204218d8dfab37baf0.
use super::*;
use oi_kit_inference_gguf::{Checkpoint, MetadataArray, MetadataValue};
use serde_json::{json, Map};
use std::collections::BTreeMap;

struct Fields<'a>(&'a BTreeMap<String, MetadataValue>);
impl Fields<'_> {
    fn get(&self, key: &str) -> Option<&MetadataValue> {
        self.0.get(&format!("qwen4exp.{key}"))
    }
    fn integer(&self, key: &str) -> Result<i32, ConfigError> {
        self.get(key)
            .and_then(MetadataValue::as_i64)
            .and_then(|v| i32::try_from(v).ok())
            .filter(|v| *v > 0)
            .ok_or_else(|| invalid(format!("qwen4exp.{key} must be a positive i32 integer")))
    }
    fn float(&self, key: &str) -> Result<f32, ConfigError> {
        self.get(key)
            .and_then(MetadataValue::as_f32)
            .filter(|v| v.is_finite() && *v > 0.)
            .ok_or_else(|| {
                invalid(format!(
                    "qwen4exp.{key} must be positive finite floating metadata"
                ))
            })
    }
    fn integers(&self, key: &str, count: usize) -> Result<Vec<i64>, ConfigError> {
        self.get(key)
            .and_then(MetadataValue::as_array)
            .filter(|v| v.len() == count)
            .and_then(MetadataArray::to_i64_vec)
            .ok_or_else(|| {
                invalid(format!(
                    "qwen4exp.{key} must contain exactly {count} signed-representable integers"
                ))
            })
    }
}

impl Config {
    /// Normalizes the published GGUF text contract using only retained headers.
    /// No sidecar, payload access, tokenizer reconstruction or native context is needed.
    /// Prediction layers declared by `nextn_predict_layers` are trailing blocks
    /// and are not part of the target; a file without the first target block is
    /// a head-only file and is refused as a target. Vision uses a separate
    /// projector and is not fabricated here. `eos[0]` is the literal PLE reset;
    /// tokenizer termination metadata remains owned by the shared text/facade policy.
    pub fn from_gguf(checkpoint: &Checkpoint) -> Result<Self, ConfigError> {
        let f = Fields(checkpoint.metadata());
        if f.0
            .get("general.architecture")
            .and_then(MetadataValue::as_str)
            != Some("qwen4exp")
        {
            return Err(invalid("expected GGUF architecture qwen4exp"));
        }
        let predicted = prediction_layers(&f)?;
        if predicted > 0
            && !checkpoint
                .tensors()
                .any(|t| t.descriptor().name.starts_with("blk.0."))
        {
            return Err(invalid(
                "this qwen4exp file holds only prediction weights; use it as the prediction source of a target",
            ));
        }
        Self::validate_gguf_equations(checkpoint)?;
        let (count, recurrent, ratio) = target_schedule(&f, predicted)?;
        let hidden = f.integer("embedding_length")?;
        let shape = |name: &str| -> Result<Vec<u64>, ConfigError> {
            checkpoint
                .tensors()
                .find(|t| t.descriptor().name == name)
                .map(|t| t.descriptor().row_major_shape())
                .ok_or_else(|| invalid(format!("missing GGUF tensor {name}")))
        };
        let embedding = shape("token_embd.weight")?;
        if embedding.len() != 2 || embedding[1] != hidden as u64 {
            return Err(invalid("token embedding shape differs from hidden width"));
        }
        let vocabulary = i32::try_from(embedding[0])
            .ok()
            .filter(|v| *v > 0)
            .ok_or_else(|| invalid("invalid token vocabulary extent"))?;
        if f.get("vocab_size").is_some() && f.integer("vocab_size")? != vocabulary {
            return Err(invalid("vocab_size differs from token embedding rows"));
        }
        if let Some(tokens) = f.0.get("tokenizer.ggml.tokens") {
            if tokens
                .as_strings()
                .is_none_or(|v| v.len() != vocabulary as usize)
            {
                return Err(invalid("tokenizer token count differs from embedding rows"));
            }
        }
        let output = checkpoint
            .tensors()
            .any(|t| t.descriptor().name == "output.weight");
        if output && shape("output.weight")? != embedding {
            return Err(invalid(
                "output shape differs from token embedding geometry",
            ));
        }
        let head_dim = f.integer("attention.key_length")?;
        if f.get("attention.value_length").is_some()
            && f.integer("attention.value_length")? != head_dim
        {
            return Err(invalid(
                "different attention key/value dimensions are not implemented",
            ));
        }
        let rotary = f.integer("rope.dimension_count")?;
        let sections = f.integers("rope.dimension_sections", 4)?;
        if sections[3] != 0 {
            return Err(invalid(
                "released MRoPE requires three sections and a zero fourth entry",
            ));
        }
        let value_heads = f.integer("ssm.time_step_rank")?;
        let inner = f.integer("ssm.inner_size")?;
        if inner % value_heads != 0 {
            return Err(invalid(
                "recurrent inner size must divide into complete value heads",
            ));
        }
        let table = shape("per_layer_token_embd.weight")?;
        if table.len() != 2 || table[0] == 0 || table[1] == 0 {
            return Err(invalid("invalid GGUF n-gram table shape"));
        }
        let order = f.integer("ple.ngram_size")?;
        let heads = f.integer("ple.heads_per_ngram")?;
        let hash_heads = order
            .checked_sub(1)
            .and_then(|v| v.checked_mul(heads))
            .filter(|v| *v > 0 && *v <= 4096)
            .ok_or_else(|| invalid("invalid bounded n-gram heads"))?;
        let ple_width = i32::try_from(table[1])
            .ok()
            .and_then(|v| v.checked_mul(hash_heads))
            .ok_or_else(|| invalid("n-gram embedding width exceeds i32"))?;
        // The published container has one set of PLE constants, hence one owner.
        let layers = f.integers("ple.layers", 1)?;
        let layer = layers[0];
        if layer < 0 || layer >= count as i64 {
            return Err(invalid("PLE layer is outside the decoder"));
        }
        let reset = f
            .get("ple.eos_token_id")
            .and_then(MetadataValue::as_i64)
            .filter(|v| *v >= 0 && *v < i64::from(vocabulary))
            .ok_or_else(|| invalid("invalid literal PLE reset token"))?;
        let mut text = Map::new();
        for (name, key) in [
            ("num_attention_heads", "attention.head_count"),
            ("num_key_value_heads", "attention.head_count_kv"),
            ("hc_count", "hyper_connection.count"),
            ("hc_lowrank", "hyper_connection.low_rank"),
            ("max_position_embeddings", "context_length"),
            ("indexer_n_heads", "attention.indexer.head_count"),
            ("indexer_head_dim", "attention.indexer.key_length"),
            ("indexer_budget", "attention.indexer.top_k"),
            ("linear_num_key_heads", "ssm.group_count"),
            ("linear_key_head_dim", "ssm.state_size"),
            ("linear_conv_kernel_dim", "ssm.conv_kernel"),
            ("num_experts", "expert_count"),
            ("num_experts_per_tok", "expert_used_count"),
            ("moe_intermediate_size", "expert_feed_forward_length"),
            (
                "shared_expert_intermediate_size",
                "expert_shared_feed_forward_length",
            ),
            ("ple_conv_kernel_size", "ple.conv_kernel"),
        ] {
            text.insert(name.into(), json!(f.integer(key)?));
        }
        for (name, value) in
            [
                ("model_type", json!("qwen4_exp_text")),
                ("hidden_act", json!("silu")),
                // These equations are fixed by qwen4exp's published runner, not optional
                // SafeTensors generation defaults (which would choose SiLU gating).
                ("output_gate_type", json!("sigmoid")),
                ("indexer_kv_heads", json!(1)),
                ("norm_topk_prob", json!(true)),
                ("hidden_size", json!(hidden)),
                ("num_hidden_layers", json!(count)),
                ("vocab_size", json!(vocabulary)),
                ("eos_token_id", json!(reset)),
                ("tie_word_embeddings", json!(!output)),
                ("head_dim", json!(head_dim)),
                ("indexer_compress_ratio", json!(ratio)),
                ("linear_num_value_heads", json!(value_heads)),
                ("linear_value_head_dim", json!(inner / value_heads)),
                (
                    "rms_norm_eps",
                    json!(f.float("attention.layer_norm_rms_epsilon")?),
                ),
                ("ngram_size", json!(order)),
                ("heads_per_ngram", json!(heads)),
                ("ple_embed_dim", json!(ple_width)),
                ("ple_layer_ids", json!([layer + 1])),
                (
                    "layer_types",
                    json!(recurrent
                        .iter()
                        .map(|r| if *r {
                            "linear_attention"
                        } else {
                            "indexed_attention"
                        })
                        .collect::<Vec<_>>()),
                ),
                (
                    "attention_bias",
                    json!(checkpoint.tensors().any(|t| {
                        recurrent.iter().enumerate().any(|(layer, &is_recurrent)| {
                            !is_recurrent
                                && ["attn_q.bias", "attn_k.bias", "attn_v.bias"].iter().any(
                                    |suffix| t.descriptor().name == format!("blk.{layer}.{suffix}"),
                                )
                        })
                    })),
                ),
                (
                    "rope_parameters",
                    json!({"rope_type": "default", "rope_theta": f.float("rope.freq_base")?,
                "partial_rotary_factor": f64::from(rotary) / f64::from(head_dim),
                "mrope_section": &sections[..3], "mrope_interleaved": true}),
                ),
            ]
        {
            text.insert(name.into(), value);
        }
        let config = Self::from_document(
            &Value::Object(text),
            Some(NGramSourceLayout::Gguf { rows: table[0] }),
        )?;
        crate::qwen4_exp::checkpoint::gguf::controls(checkpoint, &config, layer as usize)
            .map_err(|e| invalid(e.to_string()))?;
        Ok(config)
    }
}

impl Config {
    /// Normalizes the prediction head of a GGUF file, embedded in `target`'s
    /// own file or in a head-only file, against the independently admitted
    /// target configuration. The head shares the target's equations, so every
    /// geometry key the file declares must equal the target's; the head adds
    /// its trailing indexed blocks and rotary base. Lexical keys are absent from
    /// head-only files and are never read: the head has no lexical injection.
    pub fn from_gguf_prediction(
        checkpoint: &Checkpoint,
        target: &Config,
    ) -> Result<Self, ConfigError> {
        let f = Fields(checkpoint.metadata());
        if f.0
            .get("general.architecture")
            .and_then(MetadataValue::as_str)
            != Some("qwen4exp")
        {
            return Err(invalid("expected GGUF architecture qwen4exp"));
        }
        let predicted = prediction_layers(&f)?;
        if predicted == 0 {
            return Err(invalid("GGUF file declares no prediction layers"));
        }
        Self::validate_gguf_equations(checkpoint)?;
        let (count, recurrent, ratio) = target_schedule(&f, predicted)?;
        let target_recurrent = target
            .layers
            .iter()
            .map(|kind| *kind == LayerKind::Recurrent)
            .collect::<Vec<_>>();
        if count != target.layers.len()
            || recurrent != target_recurrent
            || ratio != target.attention.ratio
        {
            return Err(invalid(
                "prediction file layer schedule differs from the target",
            ));
        }
        let a = &target.attention;
        let r = &target.recurrent;
        let e = &target.experts;
        for (key, expected) in [
            ("embedding_length", target.hidden_size),
            ("context_length", target.max_positions),
            ("hyper_connection.count", target.residual.streams),
            ("hyper_connection.low_rank", target.residual.rank),
            ("attention.head_count", a.heads),
            ("attention.head_count_kv", a.kv_heads),
            ("attention.key_length", a.head_dim),
            ("attention.indexer.head_count", a.index_heads),
            ("attention.indexer.key_length", a.index_head_dim),
            ("attention.indexer.top_k", a.budget),
            ("rope.dimension_count", a.rotary_dim),
            ("ssm.group_count", r.key_heads),
            ("ssm.state_size", r.key_dim),
            ("ssm.time_step_rank", r.value_heads),
            ("ssm.inner_size", r.value_heads * r.value_dim),
            ("ssm.conv_kernel", r.kernel),
            ("expert_count", e.count),
            ("expert_used_count", e.selected),
            ("expert_feed_forward_length", e.intermediate),
            ("expert_shared_feed_forward_length", e.shared_intermediate),
        ] {
            if f.integer(key)? != expected {
                return Err(invalid(format!(
                    "prediction file qwen4exp.{key} differs from the target"
                )));
            }
        }
        if f.get("attention.value_length").is_some()
            && f.integer("attention.value_length")? != a.head_dim
        {
            return Err(invalid(
                "prediction file attention.value_length differs from the target",
            ));
        }
        if f.float("attention.layer_norm_rms_epsilon")? != target.norm_epsilon {
            return Err(invalid(
                "prediction file RMS epsilon differs from the target",
            ));
        }
        let sections = f.integers("rope.dimension_sections", 4)?;
        let target_sections = a
            .rope
            .get("mrope_section")
            .and_then(serde_json::Value::as_array)
            .and_then(|v| {
                v.iter()
                    .map(serde_json::Value::as_i64)
                    .collect::<Option<Vec<_>>>()
            });
        if Some(&sections[..3]) != target_sections.as_deref() || sections[3] != 0 {
            return Err(invalid(
                "prediction file rotary sections differ from the target",
            ));
        }
        let theta = f.float("rope.freq_base")?;
        if theta != a.rotary.base {
            return Err(invalid(
                "prediction file rotary base differs from the target",
            ));
        }
        // The vocabulary matrices stay with the target; only their shapes are checked.
        for name in ["token_embd.weight", "output.weight"] {
            if let Some(tensor) = checkpoint.tensors().find(|t| t.descriptor().name == name) {
                if tensor.descriptor().row_major_shape()
                    != [target.vocabulary as u64, target.hidden_size as u64]
                {
                    return Err(invalid(format!(
                        "prediction file {name} shape differs from the target vocabulary"
                    )));
                }
            }
        }
        let mut config = target.clone();
        config.prediction = Some(PredictionGeometry {
            layers: oi_kit_inference_core::LayerSchedule::new(
                predicted,
                vec![LayerKind::Indexed; predicted],
            )
            .map_err(|e| invalid(e.to_string()))?,
            rope_theta: theta,
        });
        Ok(config)
    }
    /// Validates the equations declared by either a target or a prediction GGUF.
    pub(in crate::qwen4_exp) fn validate_gguf_equations(
        checkpoint: &Checkpoint,
    ) -> Result<(), ConfigError> {
        let f = Fields(checkpoint.metadata());
        if f.get("rope.scaling.type")
            .is_some_and(|v| v.as_str() != Some("none"))
        {
            return Err(invalid(
                "GGUF rotary scaling beyond the released unscaled contract is not implemented",
            ));
        }
        if f.get("attention.causal")
            .is_some_and(|v| v.as_bool() != Some(true))
        {
            return Err(invalid("released qwen4exp attention is causal"));
        }
        if f.get("expert_gating_func")
            .is_some_and(|v| v.as_i64() != Some(1))
        {
            return Err(invalid("released qwen4exp routing requires softmax gating"));
        }
        Ok(())
    }
}

/// Declared prediction layers: absent or zero for a file without a head.
fn prediction_layers(f: &Fields<'_>) -> Result<usize, ConfigError> {
    let Some(value) = f.get("nextn_predict_layers") else {
        return Ok(0);
    };
    let layers = value
        .as_i64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| invalid("qwen4exp.nextn_predict_layers must be a non-negative integer"))?;
    // Each GGUF head layer carries its own fusion tensors, unlike the one
    // shared fusion of the family's prediction declaration.
    if layers > 1 {
        return Err(invalid(
            "GGUF prediction heads with more than one layer are not implemented",
        ));
    }
    Ok(layers)
}

/// Target layer count, recurrent schedule and the one QSA ratio. Files with
/// a head declare it as trailing blocks, which must be indexed layers with
/// the target's ratio; they are excluded from the target schedule.
fn target_schedule(
    f: &Fields<'_>,
    predicted: usize,
) -> Result<(usize, Vec<bool>, i32), ConfigError> {
    let declared = f.integer("block_count")? as usize;
    // Check before creating schedules, even for malicious tiny headers.
    if declared > 4096 {
        return Err(invalid(
            "GGUF layer schedule exceeds the 4096-entry metadata bound",
        ));
    }
    if predicted >= declared {
        return Err(invalid("prediction layers leave no target layer"));
    }
    let recurrent = match f.get("attention.recurrent_layers") {
        Some(MetadataValue::Array(MetadataArray::Bool(values))) if values.len() == declared => {
            values.clone()
        }
        Some(_) => {
            return Err(invalid(
                "recurrent_layers must be a boolean array covering every layer",
            ))
        }
        None => {
            let interval = if f.get("full_attention_interval").is_some() {
                f.integer("full_attention_interval")?
            } else {
                4
            } as usize;
            // Trailing prediction blocks are indexed layers.
            (0..declared)
                .map(|i| i < declared - predicted && (i + 1) % interval != 0)
                .collect()
        }
    };
    let ratios = f.integers("attention.compress_ratios", declared)?;
    let mut ratio = None;
    for (&is_recurrent, &value) in recurrent.iter().zip(&ratios) {
        if is_recurrent {
            if value != 0 {
                return Err(invalid("recurrent layers must have zero QSA compression"));
            }
        } else {
            let value = i32::try_from(value)
                .ok()
                .filter(|v| *v > 0)
                .ok_or_else(|| invalid("indexed layers require positive QSA compression"))?;
            if ratio
                .replace(value)
                .is_some_and(|previous| previous != value)
            {
                return Err(invalid("layer-varying QSA compression is not implemented"));
            }
        }
    }
    let ratio =
        ratio.ok_or_else(|| invalid("released GGUF schedule requires indexed attention"))?;
    let count = declared - predicted;
    if recurrent[count..].iter().any(|&r| r) {
        return Err(invalid(
            "prediction layers must be indexed attention layers",
        ));
    }
    let mut recurrent = recurrent;
    recurrent.truncate(count);
    if recurrent.iter().all(|&r| r) {
        return Err(invalid("released GGUF schedule requires indexed attention"));
    }
    Ok((count, recurrent, ratio))
}
