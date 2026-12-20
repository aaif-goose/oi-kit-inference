//! Exact released assistant admission, separate from ordinary target discovery.

mod construction;
pub use construction::SparkAssistantLoadConfig;

use oi_kit_inference_gguf::{MetadataArray, MetadataValue};
use serde_json::Value;

use super::super::{DecoderConfig, MuseIdentity};
use super::ProposalLayout;

/// The assistant architecture tag is authoritative even for a `qwen3` config.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum SparkAssistantIdentity {
    /// Causal Muse decoder with a Markov/confidence head and seven sampled slots.
    DSpark,
    /// Qwen-style decoder with dynamic block convolution and a sparse selector.
    DFlash2,
}

impl SparkAssistantIdentity {
    /// Published model architecture marker, independent of the target registry.
    pub const fn architecture(self) -> &'static str {
        match self {
            Self::DSpark => "MuseSparkDSparkModel",
            Self::DFlash2 => "DFlash2DraftModel",
        }
    }
}

/// Assistant-specific equations and auxiliary parameter topology.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum SparkAssistantEquation {
    /// Muse attention/norm/residual equations with a vanilla Markov head.
    MarkovConfidence {
        /// Rank of both vocabulary tables; the confidence head consumes this latent.
        rank: usize,
    },
    /// Qwen3 GQA with dynamic input/output convolution and conditional selection.
    ConvolutionSelector {
        /// Number of dynamic depthwise taps within one proposal block.
        taps: usize,
        /// Channels sharing a dynamic kernel coefficient.
        group_size: usize,
        /// Rank of the hidden projection and transition codebooks.
        rank: usize,
        /// Candidate count for each draft slot.
        top_k: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DraftSource {
    Spark,
    Glimmer,
    GlimmerGguf,
    FlashNextGguf,
}

/// Normalized released geometry without backend tensors or inference policy.
#[derive(Debug, Clone, PartialEq)]
pub struct SparkAssistantConfig {
    pub(crate) package: Option<crate::muse::checkpoint::packed::Package>,
    identity: SparkAssistantIdentity,
    equation: SparkAssistantEquation,
    proposal_layout: ProposalLayout,
    hidden: usize,
    intermediate: usize,
    layers: usize,
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    vocabulary: usize,
    block_size: usize,
    mask_token: u32,
    capture_layers: Vec<usize>,
    context: usize,
    window: usize,
    source: DraftSource,
    rope_theta: f32,
    rms_epsilon: f32,
}

/// Invalid source declaration or incompatible assistant/target pairing.
#[derive(Debug, thiserror::Error)]
#[error("invalid Muse assistant: {0}")]
pub struct SparkAssistantError(String);

impl SparkAssistantConfig {
    // Both serializations declare the same convolution, attention and selector geometry.
    // The target binding independently checks the shared dimensions.
    fn checked_geometry(self) -> Result<Self, SparkAssistantError> {
        if !self.glimmer() {
            return Ok(self);
        }
        let widths = [
            self.hidden,
            self.intermediate,
            self.query_heads,
            self.kv_heads,
            self.head_dim,
            self.context,
            self.window,
            self.vocabulary,
        ];
        if widths.iter().any(|&v| v == 0 || v > i32::MAX as usize)
            || !self.hidden.is_multiple_of(16)
            || !self.intermediate.is_multiple_of(16)
            || !self.query_heads.is_multiple_of(self.kv_heads)
            || !self.head_dim.is_multiple_of(2)
            || self.window > self.context
            || self.vocabulary < 16
            || self.mask_token as usize >= self.vocabulary
            || (self.vocabulary == 202048 || self.hidden == 6656)
                && (widths != [6656, 19968, 32, 8, 128, 1048576, 2048, 202048]
                    || self.mask_token != 201818)
        {
            return Err(SparkAssistantError(
                "invalid Glimmer DFlash2 dimensions or mask".into(),
            ));
        }
        Ok(self)
    }

    /// Recognizes an authoritative assistant declaration before ordinary target discovery.
    /// Complete parsing still validates the exact marker, model type and geometry.
    pub fn declared_by(value: &Value) -> bool {
        value.get("model_type").and_then(Value::as_str) == Some("muse_spark_dspark")
            || value
                .get("architectures")
                .and_then(Value::as_array)
                .is_some_and(|markers| {
                    markers.iter().any(|marker| {
                        matches!(
                            marker.as_str(),
                            Some("MuseSparkDSparkModel" | "DFlash2DraftModel")
                        )
                    })
                })
    }

    /// Selects assistant identity from the complete architecture marker and validates
    /// its released geometry. A DFlash2 config never becomes a Qwen target.
    pub fn from_hf_value(value: &Value) -> Result<Self, SparkAssistantError> {
        let fail = |message: &str| SparkAssistantError(message.into());
        let architectures = value
            .get("architectures")
            .and_then(Value::as_array)
            .ok_or_else(|| fail("architecture marker is missing"))?;
        let identity = match (
            value.get("model_type").and_then(Value::as_str),
            architectures.as_slice(),
        ) {
            (Some("muse_spark_dspark"), [marker]) if marker == "MuseSparkDSparkModel" => {
                SparkAssistantIdentity::DSpark
            }
            (Some("qwen3"), [marker]) if marker == "DFlash2DraftModel" => {
                SparkAssistantIdentity::DFlash2
            }
            _ => return Err(fail("source does not identify a released Spark assistant")),
        };
        let integer = |source: &Value, name: &str| {
            source
                .get(name)
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .filter(|&v| v > 0)
                .ok_or_else(|| fail(&format!("{name} must be a positive integer")))
        };
        let exact = |source: &Value, name: &str, expected: Value| {
            if source.get(name).is_some_and(|actual| {
                if expected.is_number() {
                    actual.is_number() && actual.as_f64() == expected.as_f64()
                } else {
                    actual == &expected
                }
            }) {
                Ok(())
            } else {
                Err(fail(&format!(
                    "{name} disagrees with the released equation"
                )))
            }
        };
        let nested = value
            .get("dflash_config")
            .ok_or_else(|| fail("draft policy is absent"))?;
        let glimmer = identity == SparkAssistantIdentity::DFlash2
            && value.get("num_target_layers").and_then(Value::as_u64) == Some(52);
        let hidden = integer(value, "hidden_size")?;
        let vocabulary = integer(value, "vocab_size")?;
        let context = integer(value, "max_position_embeddings")?;
        let window = integer(value, "sliding_window")?;
        let (
            equation,
            proposal_layout,
            intermediate,
            query_heads,
            kv_heads,
            head_dim,
            block_size,
            mask_token,
            capture_layers,
        ) = match identity {
            SparkAssistantIdentity::DSpark => {
                let metap = value
                    .get("metap")
                    .ok_or_else(|| fail("DSpark output scaling policy is absent"))?;
                for (name, expected) in [
                    ("base_width", 256.0.into()),
                    ("metap_mode", "sp".into()),
                    ("router_has_one_inf_dim", true.into()),
                    ("use_metap", true.into()),
                ] {
                    exact(metap, name, expected)?;
                }
                for (name, expected) in [
                    ("draft_position_mode", Value::from("rope")),
                    ("norm_zero_centered_gamma", true.into()),
                    ("output_norm_gain_center_type", "zero".into()),
                    ("post_norm_gain_center_type", "one".into()),
                    ("residual_dtype", "fp32".into()),
                    ("post_norm_affine", false.into()),
                    ("use_attn_o_gate", true.into()),
                    ("use_attn_o_norm", true.into()),
                    ("use_qk_norm", true.into()),
                    ("use_ffn_learnable_scales", true.into()),
                    ("use_residual_gate", true.into()),
                    ("use_rope", true.into()),
                    ("use_sqrt_attn_scaling", false.into()),
                    ("markov_head_type", "vanilla".into()),
                    ("markov_rank", 512.into()),
                    ("enable_confidence_head", true.into()),
                    ("confidence_head_with_markov", true.into()),
                    ("sample_from_anchor", true.into()),
                    ("use_aux_hidden_state", true.into()),
                    ("target_hidden_size", 8192.into()),
                    ("target_num_hidden_layers", 62.into()),
                    ("target_layer_ids", serde_json::json!([13, 29, 45, 57, 61])),
                    ("num_target_layers", 5.into()),
                    ("block_size", 7.into()),
                    ("mask_token_id", 200018.into()),
                    ("rope_theta", 500000.0.into()),
                    ("rms_post_norm_eps", 1e-8.into()),
                    ("output_soft_cap_temp", 20.0.into()),
                    ("sliding_window_non_causal", false.into()),
                    ("full_attention_causal", false.into()),
                ] {
                    exact(value, name, expected)?;
                }
                for (name, expected) in [
                    ("causal", true.into()),
                    ("use_aux_hidden_state", true.into()),
                    ("mask_token_id", 200018.into()),
                    ("target_layer_ids", serde_json::json!([13, 29, 45, 57, 61])),
                ] {
                    exact(nested, name, expected)?;
                }
                exact(
                    value
                        .get("moe")
                        .ok_or_else(|| fail("MoE declaration is absent"))?,
                    "is_enabled",
                    false.into(),
                )?;
                (
                    SparkAssistantEquation::MarkovConfidence { rank: 512 },
                    ProposalLayout::SampleFromAnchor,
                    16384,
                    128,
                    16,
                    64,
                    7,
                    200018,
                    vec![13, 29, 45, 57, 61],
                )
            }
            SparkAssistantIdentity::DFlash2 if glimmer => {
                for (name, expected) in [
                    ("block_size", 16.into()),
                    ("conv_group_size", 16.into()),
                    ("conv_kernel_size", 2.into()),
                    ("selector_rank", 256.into()),
                    ("selector_top_k", 16.into()),
                    ("target_layer_ids", serde_json::json!([1, 13, 25, 37, 49])),
                ] {
                    exact(nested, name, expected)?;
                }
                exact(value, "is_causal", false.into())?;
                exact(value, "use_sliding_window", true.into())?;
                exact(value, "max_window_layers", 5.into())?;
                let rope = value
                    .get("rope_parameters")
                    .ok_or_else(|| fail("rotary declaration is absent"))?;
                exact(rope, "rope_type", "default".into())?;
                exact(rope, "rope_theta", 500000.into())?;
                for (name, expected) in [
                    ("output_multiplier", 1.into()),
                    ("final_logit_softcapping", 0.into()),
                ] {
                    if nested.get(name).is_some_and(|x| !x.is_null()) {
                        exact(nested, name, expected)?;
                    }
                }
                (
                    SparkAssistantEquation::ConvolutionSelector {
                        taps: 2,
                        group_size: 16,
                        rank: 256,
                        top_k: 16,
                    },
                    ProposalLayout::AnchorThenMasks,
                    integer(value, "intermediate_size")?,
                    integer(value, "num_attention_heads")?,
                    integer(value, "num_key_value_heads")?,
                    integer(value, "head_dim")?,
                    16,
                    u32::try_from(integer(nested, "mask_token_id")?)
                        .map_err(|_| fail("invalid mask token"))?,
                    vec![1, 13, 25, 37, 49],
                )
            }
            SparkAssistantIdentity::DFlash2 => {
                for (name, expected) in [
                    ("attention_mode", "gqa".into()),
                    ("block_size", 8.into()),
                    ("conv_group_size", 16.into()),
                    ("conv_kernel_size", 2.into()),
                    ("selector_rank", 256.into()),
                    ("selector_top_k", 16.into()),
                    ("mask_token_id", 200002.into()),
                    ("target_layer_ids", serde_json::json!([1, 16, 30, 44, 59])),
                    ("final_logit_softcapping", 20.into()),
                    ("output_multiplier", 0.1767766952966369.into()),
                ] {
                    exact(nested, name, expected)?;
                }
                exact(value, "num_target_layers", 62.into())?;
                exact(value, "is_causal", false.into())?;
                exact(value, "rope_theta", 500000.into())?;
                let rope = value
                    .get("rope_parameters")
                    .ok_or_else(|| fail("rotary declaration is absent"))?;
                exact(rope, "rope_type", "default".into())?;
                exact(rope, "rope_theta", 500000.into())?;
                (
                    SparkAssistantEquation::ConvolutionSelector {
                        taps: 2,
                        group_size: 16,
                        rank: 256,
                        top_k: 16,
                    },
                    ProposalLayout::AnchorThenMasks,
                    28672,
                    64,
                    8,
                    128,
                    8,
                    200002,
                    vec![1, 16, 30, 44, 59],
                )
            }
        };
        if integer(value, "num_hidden_layers")? != 5 {
            return Err(fail("expected five assistant layers"));
        }
        if !glimmer {
            for (name, expected) in [
                ("hidden_size", 8192),
                ("intermediate_size", intermediate),
                ("num_attention_heads", query_heads),
                ("num_key_value_heads", kv_heads),
                ("head_dim", head_dim),
                ("vocab_size", 202048),
                ("max_position_embeddings", 1048576),
                ("sliding_window", 2048),
            ] {
                if integer(value, name)? != expected {
                    return Err(fail(&format!("{name} differs from the released geometry")));
                }
            }
        }
        for (name, expected) in [
            ("attention_bias", false.into()),
            ("tie_word_embeddings", false.into()),
            ("hidden_act", "silu".into()),
            ("rms_norm_eps", 1e-5.into()),
            (
                "layer_types",
                serde_json::json!(vec!["sliding_attention"; 5]),
            ),
        ] {
            exact(value, name, expected)?;
        }
        if !glimmer || value.get("draft_vocab_size").is_some() {
            exact(value, "draft_vocab_size", vocabulary.into())?;
        }
        if (!glimmer || value.get("attention_dropout").is_some())
            && value.get("attention_dropout").and_then(Value::as_f64) != Some(0.0)
        {
            return Err(fail("inference dropout must be zero"));
        }
        let package = if glimmer {
            value
                .get("quantization_config")
                .filter(|q| !q.is_null())
                .map(|q| crate::muse::checkpoint::packed::Package::parse(q, true))
                .transpose()
                .map_err(SparkAssistantError)?
        } else {
            None
        };
        Self {
            package,
            identity,
            equation,
            proposal_layout,
            hidden,
            intermediate,
            layers: 5,
            query_heads,
            kv_heads,
            head_dim,
            vocabulary,
            block_size,
            mask_token,
            capture_layers,
            context,
            window,
            source: if glimmer {
                DraftSource::Glimmer
            } else {
                DraftSource::Spark
            },
            rope_theta: 500_000.0,
            rms_epsilon: 1e-5,
        }
        .checked_geometry()
    }

    pub(crate) fn is_flash_next_gguf(
        metadata: &std::collections::HashMap<String, MetadataValue>,
    ) -> bool {
        metadata
            .get("general.base_model.0.repo_url")
            .and_then(MetadataValue::as_str)
            == Some("https://huggingface.co/Qwen/Qwen3.8-Flash-Next")
            && metadata
                .get("general.tags")
                .and_then(MetadataValue::as_strings)
                .is_some_and(|tags| tags.iter().any(|tag| tag == "dflash2"))
    }

    pub(crate) fn is_glimmer_dflash2_gguf(
        metadata: &std::collections::HashMap<String, MetadataValue>,
    ) -> bool {
        metadata
            .get("general.architecture")
            .and_then(MetadataValue::as_str)
            == Some("dflash")
            && metadata.contains_key("dflash.conv_kernel_size")
            && metadata
                .get("dflash.target_layers")
                .and_then(MetadataValue::to_u32_vec)
                .as_deref()
                == Some(&[2, 14, 26, 38, 50])
    }

    /// Reads the published Flash Next DFlash2 policy and validates the shared vocabulary geometry.
    pub fn from_flash_next_gguf(
        metadata: &std::collections::HashMap<String, MetadataValue>,
        vocabulary: usize,
    ) -> Result<Self, SparkAssistantError> {
        if !Self::is_flash_next_gguf(metadata) {
            return Err(SparkAssistantError("expected Flash Next DFlash2".into()));
        }
        Self::from_dflash2_gguf(metadata, vocabulary)
    }

    /// Reads the DFlash2 equations and one-based taps from a GGUF draft.
    /// Binding verifies the decoder dimensions and vocabulary against its target.
    pub fn from_dflash2_gguf(
        metadata: &std::collections::HashMap<String, MetadataValue>,
        vocabulary: usize,
    ) -> Result<Self, SparkAssistantError> {
        let glimmer = Self::is_glimmer_dflash2_gguf(metadata);
        let invalid = |field: &str| SparkAssistantError(format!("invalid DFlash2 {field}"));
        let integer = |key: &str| {
            metadata
                .get(key)
                .and_then(MetadataValue::as_i64)
                .and_then(|x| i32::try_from(x).ok())
                .filter(|&x| x > 0)
                .map(|x| x as usize)
                .ok_or_else(|| invalid(key))
        };
        if glimmer == Self::is_flash_next_gguf(metadata)
            || metadata
                .get("dflash.attention.causal")
                .and_then(MetadataValue::as_bool)
                != Some(false)
        {
            return Err(invalid("identity or attention policy"));
        }
        let layers = integer("dflash.block_count")?;
        let context = integer("dflash.context_length")?;
        let hidden = integer("dflash.embedding_length")?;
        let query_heads = integer("dflash.attention.head_count")?;
        let kv_heads = integer("dflash.attention.head_count_kv")?;
        let head_dim = integer("dflash.attention.key_length")?;
        let window = integer("dflash.attention.sliding_window")?;
        let block_size = integer("dflash.block_size")?;
        let group_size = integer("dflash.conv_group_size")?;
        let rank = integer("dflash.selector_rank")?;
        let top_k = integer("dflash.selector_top_k")?;
        let mask_token = metadata
            .get("tokenizer.ggml.mask_token_id")
            .and_then(MetadataValue::as_i64)
            .and_then(|x| u32::try_from(x).ok())
            .ok_or_else(|| invalid("mask token"))?;
        let taps = metadata
            .get("dflash.target_layers")
            .and_then(MetadataValue::to_u32_vec)
            .and_then(|values| {
                values
                    .into_iter()
                    .map(|one_based| one_based.checked_sub(1).map(|id| id as usize))
                    .collect::<Option<Vec<_>>>()
            })
            .ok_or_else(|| invalid("target taps"))?;
        let positive_float = |key: &str| {
            metadata
                .get(key)
                .and_then(MetadataValue::as_f32)
                .filter(|value| value.is_finite() && *value > 0.0)
                .ok_or_else(|| invalid(key))
        };
        if !query_heads.is_multiple_of(kv_heads)
            || !hidden.is_multiple_of(group_size)
            || integer("dflash.attention.value_length")? != head_dim
            || !head_dim.is_multiple_of(2)
            || (!glimmer
                && metadata
                    .get("dflash.rope.dimension_sections")
                    .and_then(MetadataValue::to_i64_vec)
                    .as_deref()
                    != Some(&[(head_dim / 2) as i64, 0, 0, 0]))
            || !matches!(metadata.get("dflash.attention.sliding_window_pattern"), Some(MetadataValue::Array(MetadataArray::Bool(windowed))) if windowed.len() == layers && windowed.iter().all(|&b| b))
            || !(2..=16).contains(&block_size)
            || window > context
            || top_k > vocabulary
            || vocabulary > i32::MAX as usize
            || mask_token as usize >= vocabulary
            || taps.is_empty()
            || taps.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(invalid("geometry"));
        }
        if glimmer
            && (layers != 5
                || block_size != 16
                || group_size != 16
                || rank != 256
                || top_k != 16
                || integer("dflash.conv_kernel_size")? != 2
                || positive_float("dflash.rope.freq_base")? != 500000.0
                || positive_float("dflash.attention.layer_norm_rms_epsilon")? != 1e-5)
        {
            return Err(invalid("Glimmer 1.5 geometry"));
        }
        Self {
            package: None,
            identity: SparkAssistantIdentity::DFlash2,
            equation: SparkAssistantEquation::ConvolutionSelector {
                taps: integer("dflash.conv_kernel_size")?,
                group_size,
                rank,
                top_k,
            },
            proposal_layout: ProposalLayout::AnchorThenMasks,
            hidden,
            intermediate: integer("dflash.feed_forward_length")?,
            layers,
            query_heads,
            kv_heads,
            head_dim,
            vocabulary,
            block_size,
            mask_token,
            capture_layers: taps,
            context,
            window,
            source: if glimmer {
                DraftSource::GlimmerGguf
            } else {
                DraftSource::FlashNextGguf
            },
            rope_theta: positive_float("dflash.rope.freq_base")?,
            rms_epsilon: positive_float("dflash.attention.layer_norm_rms_epsilon")?,
        }
        .checked_geometry()
    }

    pub(crate) const fn flash_next(&self) -> bool {
        matches!(self.source, DraftSource::FlashNextGguf)
    }

    pub(crate) const fn glimmer(&self) -> bool {
        matches!(self.source, DraftSource::Glimmer | DraftSource::GlimmerGguf)
    }

    pub(crate) const fn gguf(&self) -> bool {
        matches!(
            self.source,
            DraftSource::GlimmerGguf | DraftSource::FlashNextGguf
        )
    }

    pub(crate) fn flash_next_capture_request(
        &self,
        target: &crate::qwen4_exp::config::Config,
    ) -> Result<crate::composite_execution::ExternalPredictionCaptureRequest, SparkAssistantError>
    {
        if !self.flash_next()
            || self.hidden != target.hidden_size as usize
            || self.context != target.max_positions as usize
            || self.vocabulary != target.vocabulary as usize
            || self
                .capture_layers
                .iter()
                .any(|&layer| layer >= target.layers.len())
        {
            return Err(SparkAssistantError(
                "Flash Next DFlash2 target geometry differs".into(),
            ));
        }
        Ok(
            crate::composite_execution::ExternalPredictionCaptureRequest {
                taps: self
                    .capture_layers
                    .iter()
                    .map(
                        |&layer| oi_kit_inference_runtime::speculative::TargetActivationTap {
                            layer,
                            path: crate::qwen4_exp::target::draft_capture_path(layer),
                        },
                    )
                    .collect(),
                sources: Box::default(),
            },
        )
    }

    /// Distinct published assistant identity.
    pub const fn identity(&self) -> SparkAssistantIdentity {
        self.identity
    }
    /// Typed decoder and auxiliary-head equations.
    pub const fn equation(&self) -> SparkAssistantEquation {
        self.equation
    }
    /// Meaning of the first position in the proposal block.
    pub const fn proposal_layout(&self) -> ProposalLayout {
        self.proposal_layout
    }
    /// Total positions evaluated per proposal block.
    pub const fn block_size(&self) -> usize {
        self.block_size
    }
    /// Maximum number of candidate tokens, excluding any retained anchor.
    pub const fn proposal_capacity(&self) -> usize {
        match self.proposal_layout {
            ProposalLayout::SampleFromAnchor => self.block_size,
            ProposalLayout::AnchorThenMasks => self.block_size - 1,
        }
    }
    /// Checkpoint-local mask token in the shared target vocabulary.
    pub const fn mask_token_id(&self) -> u32 {
        self.mask_token
    }
    /// Ordered zero-based post-block target states, without a layer-hook offset.
    pub fn capture_layers(&self) -> &[usize] {
        &self.capture_layers
    }

    /// Hidden width of the released decoder and target-state encoder.
    pub const fn hidden_size(&self) -> usize {
        self.hidden
    }

    /// Global target and released draft vocabulary size.
    pub const fn vocabulary_size(&self) -> usize {
        self.vocabulary
    }

    /// Number of independent proposal decoder blocks.
    pub const fn num_hidden_layers(&self) -> usize {
        self.layers
    }

    /// Freezes exact ordered target output paths after proving released compatibility.
    pub fn capture_request(
        &self,
        target: &DecoderConfig,
    ) -> Result<crate::composite_execution::ExternalPredictionCaptureRequest, SparkAssistantError>
    {
        self.prove_compatibility(target)?;
        Ok(
            crate::composite_execution::ExternalPredictionCaptureRequest {
                sources: Box::default(),
                taps: self
                    .capture_layers
                    .iter()
                    .map(
                        |&layer| oi_kit_inference_runtime::speculative::TargetActivationTap {
                            layer,
                            path: format!("model.layers.{layer}.output"),
                        },
                    )
                    .collect(),
            },
        )
    }

    /// Proves target geometry and capture availability before reading payloads.
    pub fn prove_compatibility(&self, target: &DecoderConfig) -> Result<(), SparkAssistantError> {
        if self.flash_next()
            || target.identity
                != if self.glimmer() {
                    MuseIdentity::Glimmer
                } else {
                    MuseIdentity::Spark
                }
            || (self.glimmer()
                && (target.package != self.package
                    || target.intermediate_size as usize != self.intermediate
                    || target.num_attention_heads as usize != self.query_heads
                    || target.head_dim as usize != self.head_dim))
            || target.hidden_size as usize != self.hidden
            || target.vocab_size as usize != self.vocabulary
            || target.num_hidden_layers != if self.glimmer() { 52 } else { 62 }
            || target.max_position_embeddings as usize != self.context
            || self
                .capture_layers
                .iter()
                .any(|&layer| layer >= target.num_hidden_layers as usize)
            || self.mask_token as usize >= self.vocabulary
        {
            return Err(SparkAssistantError(
                "target identity, vocabulary, context or capture geometry differs".into(),
            ));
        }
        Ok(())
    }

    pub(in crate::muse::assistant) fn dspark_scopes(
        &self,
        formats: &std::collections::HashMap<
            String,
            oi_kit_inference_checkpoint::WeightQuantization,
        >,
    ) -> Result<
        (
            super::body::DsparkBodyParameters,
            super::dspark::DsparkHeadDefinition,
        ),
        SparkAssistantError,
    > {
        if self.identity != SparkAssistantIdentity::DSpark {
            return Err(SparkAssistantError(
                "DFlash2 has no DSpark parameter scopes".into(),
            ));
        }
        let dimension =
            |value| i32::try_from(value).map_err(|e| SparkAssistantError(format!("{e}")));
        let body = super::body::DsparkBodyParameters::new(
            crate::muse::text::specs::AttentionGeometry {
                hidden: dimension(self.hidden)?,
                query_heads: dimension(self.query_heads)?,
                key_value_heads: dimension(self.kv_heads)?,
                head_width: dimension(self.head_dim)?,
            },
            dimension(self.intermediate)?,
            self.layers,
            self.capture_layers.len(),
            |name| {
                formats
                    .get(name)
                    .copied()
                    .map(Into::into)
                    .unwrap_or(oi_kit_inference_checkpoint::LinearFormat::Dense)
            },
            crate::muse::text::specs::DsparkScalarPolicy::released(),
        )
        .map_err(|e| SparkAssistantError(e.to_string()))?;
        let heads =
            super::dspark::DsparkHeadDefinition::new(self.dspark_head_geometry()?, formats.clone())
                .map_err(|e| SparkAssistantError(e.to_string()))?;
        Ok((body, heads))
    }

    pub(in crate::muse::assistant) fn dflash2_scopes(
        &self,
        formats: &std::collections::HashMap<
            String,
            oi_kit_inference_checkpoint::WeightQuantization,
        >,
    ) -> Result<
        (
            super::body::DFlashBodyDefinition,
            super::candidate_selector::CandidateSelectorDefinition,
        ),
        SparkAssistantError,
    > {
        let mut config = self.dflash_decoder_config()?;
        config.quantized_weights = formats.clone();
        Ok((
            super::body::DFlashBodyDefinition::new(config)
                .map_err(|e| SparkAssistantError(e.to_string()))?,
            super::candidate_selector::CandidateSelectorDefinition::new(
                self.candidate_selector_geometry()?,
                formats.clone(),
            )
            .map_err(|e| SparkAssistantError(e.to_string()))?,
        ))
    }

    /// Accepted-context attention window, distinct from the configured context limit.
    pub const fn attention_window(&self) -> usize {
        self.window
    }

    /// Normalizes DFlash2's body for the shared DFlash construction and context
    /// driver. Its candidate selector and target compatibility are independent.
    pub fn dflash_decoder_config(&self) -> Result<super::DFlashDecoderConfig, SparkAssistantError> {
        let SparkAssistantEquation::ConvolutionSelector {
            taps, group_size, ..
        } = self.equation
        else {
            return Err(SparkAssistantError(
                "DSpark does not use the bidirectional DFlash body".into(),
            ));
        };
        Ok(super::DFlashDecoderConfig {
            equation: super::DFlashDecoderEquation::Float32ResidualNorm,
            hidden_size: self.hidden as i32,
            intermediate_size: self.intermediate as i32,
            num_hidden_layers: self.layers as i32,
            num_attention_heads: self.query_heads as i32,
            num_key_value_heads: self.kv_heads as i32,
            head_dim: self.head_dim as i32,
            rms_norm_eps: self.rms_epsilon,
            rope_theta: self.rope_theta,
            sliding_window: self.window as i32,
            attention_windows: vec![Some(self.window as i32); self.num_hidden_layers()],
            sliding_attention: super::ProposalAttentionPolicy::Bidirectional,
            target_readout_softcap: None,
            block_size: self.block_size,
            target_layer_ids: self.capture_layers.clone(),
            context_projection: if self.gguf() {
                super::DFlashContextProjectionLayout::Encoder
            } else {
                super::DFlashContextProjectionLayout::Root
            },
            sublayer: super::DFlashSublayerPolicy::BlockConvolution {
                taps: taps as i32,
                group_size: group_size as i32,
            },
            quantization: None,
            quantized_weights: Default::default(),
        })
    }

    /// Replicated global candidate-table geometry for the released DFlash2 head.
    pub fn candidate_selector_geometry(
        &self,
    ) -> Result<super::candidate_selector::CandidateSelectorGeometry, SparkAssistantError> {
        let SparkAssistantEquation::ConvolutionSelector { rank, top_k, .. } = self.equation else {
            return Err(SparkAssistantError(
                "DSpark does not use a conditional candidate selector".into(),
            ));
        };
        Ok(super::candidate_selector::CandidateSelectorGeometry {
            hidden: self.hidden as i32,
            vocabulary: self.vocabulary as i32,
            rank: rank as i32,
            top_k: top_k as i32,
        })
    }

    /// Normalizes the released causal dense assistant independently of target
    /// checkpoint admission. Shared decoder modules consume the resulting geometry.
    pub fn dspark_decoder_policy(
        &self,
        target: &DecoderConfig,
    ) -> Result<super::super::DecoderPolicy, SparkAssistantError> {
        self.prove_compatibility(target)?;
        if self.identity != SparkAssistantIdentity::DSpark {
            return Err(SparkAssistantError(
                "DFlash2 does not use the causal Muse assistant body".into(),
            ));
        }
        let mut args = target.policy().clone();
        args.hidden_size = self.hidden as i32;
        args.num_hidden_layers = self.layers as i32;
        args.intermediate_size = self.intermediate as i32;
        args.num_attention_heads = self.query_heads as i32;
        args.num_key_value_heads = self.kv_heads as i32;
        args.head_dim = self.head_dim as i32;
        args.layer_uses_rope = vec![true; self.layers];
        args.rope_theta = 500_000.0;
        args.rope_scaling = None;
        args.attention_schedule = oi_kit_inference_core::LayerSchedule::new(
            self.layers,
            vec![
                oi_kit_inference_core::AttentionPolicy::sliding(self.window as u32)
                    .map_err(|e| SparkAssistantError(e.to_string()))?;
                self.layers
            ],
        )
        .map_err(|e| SparkAssistantError(e.to_string()))?;
        args.qk_scale_factor = (43.7840518911_f64 / (self.head_dim as f64).sqrt()) as f32;
        args.weight_convention = super::super::WeightConvention::HuggingFace;
        let scalar_policy = crate::muse::text::specs::DsparkScalarPolicy::released();
        args.rms_norm_eps = scalar_policy.epsilon;
        args.post_norm_eps = scalar_policy.post_epsilon;
        args.block_normalization = super::super::BlockNormalization::InputScaledFeedForward;
        args.residual_equation = super::super::ResidualEquation::Learned {
            temperature: scalar_policy.temperature,
            minimum_variance: scalar_policy.minimum_variance,
        };
        args.output_multiplier = (self.hidden as f64 / 256.0).powf(-0.5) as f32;
        args.final_logit_softcapping = 20.0;
        args.attention_equation = super::super::AttentionEquation::NormalizedHeadsScoreScaled;
        args.moe_intermediate_size = 0;
        args.num_experts = 0;
        args.num_experts_per_tok = 0;
        args.norm_topk_prob = false;
        args.routed_feed_forward = super::super::RoutedFeedForwardEquation::DirectSoftmax;
        args.quantization = None;
        args.quantized_weights = None;
        args.quantized_weight_configs = None;
        args.vision_config = None;
        args.audio_config = None;
        args.validate()
            .map_err(|e| SparkAssistantError(e.to_string()))?;
        Ok(args)
    }

    /// Full-vocabulary transition-head geometry and exact output scaling.
    pub fn dspark_head_geometry(
        &self,
    ) -> Result<super::dspark::DsparkHeadGeometry, SparkAssistantError> {
        let SparkAssistantEquation::MarkovConfidence { rank } = self.equation else {
            return Err(SparkAssistantError(
                "DFlash2 does not use DSpark transition heads".into(),
            ));
        };
        Ok(super::dspark::DsparkHeadGeometry {
            hidden: self.hidden as i32,
            vocabulary: self.vocabulary as i32,
            rank: rank as i32,
            output_multiplier: (self.hidden as f64 / 256.0).powf(-0.5) as f32,
            soft_cap: 20.0,
        })
    }
}
