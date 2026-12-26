//! Validated latent-attention geometry and the parameter topology it determines.
use oi_kit_inference_checkpoint::LinearFormat;
use oi_kit_inference_core::LayerSchedule;
use oi_kit_inference_nn::RotaryAlgorithm;
use serde::Deserialize;
use std::collections::BTreeMap;
/// Invalid or unsupported decoder configuration.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// Configuration JSON could not be decoded.
    #[error("invalid decoder configuration: {0}")]
    Json(#[from] serde_json::Error),
    /// Configuration changes unsupported execution semantics or has invalid geometry.
    #[error("{0}")]
    Invalid(String),
}

pub(crate) fn invalid(message: impl Into<String>) -> ConfigError {
    ConfigError::Invalid(message.into())
}

fn default_float_one() -> f32 {
    1.0
}
pub(crate) fn default_beta_fast() -> f32 {
    32.0
}
pub(crate) fn default_beta_slow() -> f32 {
    1.0
}

/// YaRN configuration for latent-attention decoders.
#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct YarnConfig {
    /// Scaling type; released checkpoints use `yarn`.
    #[serde(alias = "rope_type")]
    pub r#type: String,
    /// Context extension factor.
    pub factor: f32,
    /// Original trained context length.
    pub original_max_position_embeddings: i32,
    /// YaRN fast correction rotations.
    #[serde(default = "default_beta_fast")]
    pub beta_fast: f32,
    /// YaRN slow correction rotations.
    #[serde(default = "default_beta_slow")]
    pub beta_slow: f32,
    /// Rotary concentration coefficient.
    #[serde(default = "default_float_one")]
    pub mscale: f32,
    /// Attention-scale coefficient.
    #[serde(default)]
    pub mscale_all_dim: f32,
}

impl YarnConfig {
    /// Returns the complete backend-neutral rotary algorithm.
    pub fn rotary_algorithm(&self) -> RotaryAlgorithm {
        let scale = |coefficient: f32| {
            if self.factor <= 1.0 {
                1.0
            } else {
                1.0 + 0.1 * coefficient * self.factor.ln()
            }
        };
        RotaryAlgorithm::Yarn {
            factor: self.factor,
            original_max_positions: self.original_max_position_embeddings,
            beta_fast: self.beta_fast,
            beta_slow: self.beta_slow,
            amplitude: scale(self.mscale) / scale(self.mscale_all_dim),
            truncate: true,
        }
    }

    /// Returns DeepSeek's YaRN attention-score multiplier.
    pub fn attention_multiplier(&self) -> f32 {
        if self.mscale_all_dim == 0.0 || self.factor <= 1.0 {
            1.0
        } else {
            let scale = 0.1 * self.mscale_all_dim * self.factor.ln() + 1.0;
            scale * scale
        }
    }
}
/// Feed-forward operator for one latent-attention decoder layer.
#[derive(Debug, Clone, Copy, Eq, Hash, PartialEq)]
pub enum LayerPolicy {
    /// Dense SwiGLU feed-forward block.
    DenseMlp,
    /// Routed and shared expert feed-forward block.
    SparseMoe,
}

/// Source semantics for the shared latent-attention decoder.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MlaLayout {
    /// Mistral latent-attention decoder.
    Mistral4,
    /// DeepSeek-V3/R1 architecture.
    DeepSeekV3,
    /// GLM model published as Transformers weights.
    GlmSafeTensors,
    /// GLM conversion with GGUF normalization metadata and split KV weights.
    GlmGguf,
    /// GLM conversion with absorbed MLX-LM head banks and stacked experts.
    GlmMlx,
}

impl MlaLayout {
    pub(crate) const fn family(self) -> crate::ModelKind {
        match self {
            Self::Mistral4 => crate::ModelKind::Mistral3,
            Self::DeepSeekV3 => crate::ModelKind::DeepSeekV3,
            Self::GlmSafeTensors | Self::GlmGguf | Self::GlmMlx => crate::ModelKind::Glm4MoeLite,
        }
    }
}

/// Router equation, independent of physical expert storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Routing {
    /// Softmax across all experts followed by top-k.
    Softmax,
    /// Sigmoid with learned selection bias, retaining unbiased mixing weights.
    CorrectedSigmoid,
}

/// Geometry, equations and storage policy for the latent-attention decoder.
#[derive(Debug, Clone)]
pub struct MlaMoePolicy {
    /// Source-specific equations and canonical family identity.
    pub layout: MlaLayout,
    /// Router scoring and optional correction to selection logits.
    pub routing: Routing,
    /// Per-projection static activation and weight scaling on E4M3 storage.
    pub static_fp8: bool,
    /// Optional per-position gain applied to the complete rotated query.
    pub query_scaling: Option<crate::decoder::PositionQueryScaling>,
    /// Per-head query absorption and value projection stored in separate GGUF banks.
    pub split_kv: bool,
    /// Canonical model type.
    pub model_type: String,
    /// Model hidden width.
    pub hidden_size: i32,
    /// Dense SwiGLU width.
    pub intermediate_size: i32,
    /// Routed-expert SwiGLU width.
    pub moe_intermediate_size: i32,
    /// Target decoder layer count.
    pub num_hidden_layers: i32,
    /// MLA query head count.
    pub num_attention_heads: i32,
    /// Token vocabulary size.
    pub vocab_size: i32,
    /// RMS normalization epsilon.
    pub rms_norm_eps: f32,
    /// Maximum configured positions.
    pub max_position_embeddings: i32,
    /// Rotary base frequency.
    pub rope_theta: f32,
    /// Pair adjacent rotary coordinates when true, or corresponding coordinates in each half.
    pub rope_interleave: bool,
    /// Optional YaRN extension.
    pub rope_scaling: Option<YarnConfig>,
    /// Optional query LoRA rank.
    pub q_lora_rank: Option<i32>,
    /// Compressed latent width.
    pub kv_lora_rank: i32,
    /// Non-rotary query/key width per head.
    pub qk_nope_head_dim: i32,
    /// Rotary query/key width per head.
    pub qk_rope_head_dim: i32,
    /// Value width per head.
    pub v_head_dim: i32,
    /// Exact dense/MoE layer schedule.
    pub layer_schedule: LayerSchedule<LayerPolicy>,
    /// Routed expert count.
    pub n_routed_experts: i32,
    /// Shared expert count.
    pub n_shared_experts: i32,
    /// Selected experts per token.
    pub num_experts_per_tok: i32,
    /// Router group count.
    pub n_group: i32,
    /// Selected router groups.
    pub topk_group: i32,
    /// Whether selected routes are normalized.
    pub norm_topk_prob: bool,
    /// Final routed contribution multiplier.
    pub routed_scaling_factor: f32,
    /// Embedded MTP layer count.
    pub num_nextn_predict_layers: i32,
    /// Model-wide physical linear encoding.
    pub linear_format: LinearFormat,
    /// Canonical per-parameter overrides used by mixed physical checkpoints.
    pub linear_formats: BTreeMap<String, LinearFormat>,
    /// Whether embedding and output weights are tied.
    pub tie_word_embeddings: bool,
}

/// Validated MLA/MoE policy and its immutable typed parameter authority.
#[derive(Debug, Clone)]
pub struct MlaMoeArgs {
    policy: MlaMoePolicy,
    pub(crate) image: Option<crate::pixtral::ImageConfig>,
    pub(crate) independent_experts: bool,
    pub(crate) source_name: Option<fn(&str) -> Result<String, String>>,
    pub(crate) fused_gate_up: bool,
    pub(crate) mlx_switch_mlp: bool,
    pub(crate) compressed_tensors: bool,
    parameters: Option<std::sync::Arc<super::parameters::Parameters>>,
}
impl std::ops::Deref for MlaMoeArgs {
    type Target = MlaMoePolicy;
    fn deref(&self) -> &MlaMoePolicy {
        &self.policy
    }
}

impl MlaMoeArgs {
    pub(crate) fn new(policy: MlaMoePolicy) -> Result<Self, ConfigError> {
        let mut args = Self {
            policy,
            image: None,
            independent_experts: false,
            source_name: None,
            fused_gate_up: false,
            mlx_switch_mlp: false,
            compressed_tensors: false,
            parameters: None,
        };
        args.validate()?;
        args.parameters = Some(std::sync::Arc::new(
            super::parameters::Parameters::declare(&args)
                .map_err(|error| invalid(error.to_string()))?,
        ));
        Ok(args)
    }
    pub(crate) fn set_compressed_formats(
        &mut self,
        formats: BTreeMap<String, LinearFormat>,
    ) -> Result<(), String> {
        self.policy.linear_formats = formats;
        self.parameters = Some(std::sync::Arc::new(
            super::parameters::Parameters::declare(self).map_err(|error| error.to_string())?,
        ));
        Ok(())
    }

    /// Selects the target-only GLM layout emitted by MLX-LM SafeTensors conversion.
    pub fn glm_mlx_target(&self) -> Result<Self, ConfigError> {
        if self.layout != MlaLayout::GlmSafeTensors {
            return Err(invalid(
                "MLX GLM layout requires a GLM SafeTensors configuration",
            ));
        }
        let mut target = self.clone();
        target.policy.layout = MlaLayout::GlmMlx;
        target.policy.split_kv = true;
        target.policy.num_nextn_predict_layers = 0;
        target.mlx_switch_mlp = true;
        let format = target.linear_format;
        for key in ["model.embed_tokens.weight", "lm_head.weight"] {
            target.policy.linear_formats.insert(key.into(), format);
        }
        target.validate()?;
        target.parameters = Some(std::sync::Arc::new(
            super::parameters::Parameters::declare(&target)
                .map_err(|error| invalid(error.to_string()))?,
        ));
        Ok(target)
    }

    pub(crate) fn parameters(&self) -> &super::parameters::Parameters {
        self.parameters
            .as_deref()
            .expect("MLA/MoE source boundary retains parameter scopes")
    }
    pub(crate) fn select_formats(
        &self,
        default: LinearFormat,
        formats: BTreeMap<String, LinearFormat>,
    ) -> Result<Self, ConfigError> {
        if default == self.linear_format && formats == self.linear_formats {
            return Ok(self.clone());
        }
        let mut selected = self.clone();
        selected.policy.linear_format = default;
        selected.policy.linear_formats = formats;
        selected.validate()?;
        selected.parameters = Some(std::sync::Arc::new(
            self.parameters()
                .with_formats(&selected)
                .map_err(|e| invalid(e.to_string()))?,
        ));
        Ok(selected)
    }
    pub(crate) fn with_local_geometry(
        &self,
        heads: i32,
        dense: i32,
        routed: i32,
    ) -> Result<Self, ConfigError> {
        if heads <= 0
            || heads > self.num_attention_heads
            || dense <= 0
            || dense > self.intermediate_size
            || routed <= 0
            || routed > self.moe_intermediate_size
        {
            return Err(invalid("selected local geometry exceeds retained source"));
        }
        if heads == self.num_attention_heads
            && dense == self.intermediate_size
            && routed == self.moe_intermediate_size
        {
            return Ok(self.clone());
        }
        let mut local = self.clone();
        local.policy.num_attention_heads = heads;
        local.policy.intermediate_size = dense;
        local.policy.moe_intermediate_size = routed;
        local.validate()?;
        local.parameters = Some(std::sync::Arc::new(
            self.parameters()
                .with_geometry(heads, dense, routed)
                .map_err(|e| invalid(e.to_string()))?,
        ));
        Ok(local)
    }

    /// Projects a complete checkpoint configuration onto its ordinary target decoder.
    ///
    /// The returned value deliberately excludes embedded prediction units while
    /// retaining every target-layer geometry and physical-format decision.  It
    /// is used only after the complete artifact has passed admission; prediction
    /// parameters remain owned by the separately typed prediction extension.
    pub fn prediction_target(&self) -> Result<Self, ConfigError> {
        if self.num_nextn_predict_layers == 0 {
            return Ok(self.clone());
        }
        let mut target = self.clone();
        target.policy.num_nextn_predict_layers = 0;
        target.parameters = Some(std::sync::Arc::new(self.parameters().target_only()));
        target.validate()?;
        Ok(target)
    }

    /// Returns whether any normalized decoder layer uses routed experts.
    pub fn has_sparse_moe_layers(&self) -> bool {
        self.num_nextn_predict_layers > 0
            || self
                .layer_schedule
                .iter()
                .any(|policy| *policy == LayerPolicy::SparseMoe)
    }

    pub(crate) fn mlx_affine(&self) -> Option<oi_kit_inference_checkpoint::AffineQuantization> {
        match self.linear_format {
            LinearFormat::Affine(format) if self.mlx_switch_mlp => Some(format),
            _ => None,
        }
    }

    /// Resolves a canonical matrix, preserving the published dense embedding,
    /// readout and router unless an admitted per-parameter transform overrides it.
    pub fn linear_format_for(&self, name: &str) -> LinearFormat {
        self.linear_formats
            .get(name)
            .copied()
            .or_else(|| {
                if !self.compressed_tensors {
                    return None;
                }
                let (root, path) = name.split_once(".experts.")?;
                let (index, projection) = path.split_once('.')?;
                index.parse::<usize>().ok()?;
                let bank = match projection {
                    "gate_proj.weight" | "up_proj.weight" => "gate_up_proj",
                    "down_proj.weight" => "down_proj",
                    _ => return None,
                };
                self.linear_formats
                    .get(&format!("{root}.experts.{bank}"))
                    .copied()
            })
            .unwrap_or_else(|| {
                if matches!(name, "model.embed_tokens.weight" | "lm_head.weight")
                    || name.ends_with(".mlp.gate.weight")
                {
                    LinearFormat::Dense
                } else {
                    self.linear_format
                }
            })
    }

    /// Validates all derived geometry and execution policies.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.model_type != self.layout.family().canonical_name() {
            return Err(invalid(format!(
                "unsupported model_type {:?}",
                self.model_type
            )));
        }
        for (name, value) in [
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("moe_intermediate_size", self.moe_intermediate_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("vocab_size", self.vocab_size),
            ("max_position_embeddings", self.max_position_embeddings),
            ("kv_lora_rank", self.kv_lora_rank),
            ("qk_nope_head_dim", self.qk_nope_head_dim),
            ("qk_rope_head_dim", self.qk_rope_head_dim),
            ("v_head_dim", self.v_head_dim),
        ] {
            if value <= 0 {
                return Err(invalid(format!("{name} must be positive, got {value}")));
            }
        }
        if self.layer_schedule.len() != self.num_hidden_layers as usize {
            return Err(invalid(
                "MLA/MoE target schedule length differs from num_hidden_layers",
            ));
        }
        if self.layout.family() == crate::ModelKind::Glm4MoeLite && self.q_lora_rank.is_none() {
            return Err(invalid("GLM requires a positive query LoRA rank"));
        }
        if self.qk_rope_head_dim % 2 != 0
            || self.q_lora_rank.is_some_and(|rank| rank <= 0)
            || !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.0
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
            || !self.routed_scaling_factor.is_finite()
            || self.routed_scaling_factor <= 0.0
        {
            return Err(invalid(
                "invalid rotary, normalization, or low-rank geometry",
            ));
        }
        let group_capacity = self.n_routed_experts.checked_div(self.n_group.max(1));
        if self.n_routed_experts <= 0
            || self.n_shared_experts <= 0
            || self.num_experts_per_tok <= 0
            || self.num_experts_per_tok > self.n_routed_experts
            || self.n_group <= 0
            || self.n_routed_experts % self.n_group != 0
            || self.topk_group <= 0
            || self.topk_group > self.n_group
            || group_capacity
                .is_none_or(|capacity| self.num_experts_per_tok > self.topk_group * capacity)
        {
            return Err(invalid("invalid routed-expert group geometry"));
        }
        if self.tie_word_embeddings || self.num_nextn_predict_layers < 0 {
            return Err(invalid(
                "MLA/MoE requires untied embeddings and nonnegative MTP layers",
            ));
        }
        if let Some(scaling) = self.query_scaling {
            scaling.validate().map_err(|e| invalid(e.to_string()))?;
        }
        if let Some(yarn) = &self.rope_scaling {
            if yarn.r#type != "yarn" || yarn.rotary_algorithm().validate().is_err() {
                return Err(invalid("invalid YaRN configuration"));
            }
        }
        self.linear_format
            .validate()
            .map_err(|error| invalid(error.to_string()))
    }
}

/// Derives the canonical MLA/MoE cache-relevant architecture fingerprint.
pub fn mla_moe_architecture_fingerprint(args: &MlaMoeArgs) -> String {
    oi_kit_inference_core::cache::derive_prompt_cache_architecture_fingerprint(
        args.layout.family().canonical_name(),
        [
            (
                "mla_equation_revision",
                if args.static_fp8 { "3" } else { "2" }.to_owned(),
            ),
            ("model_type", args.model_type.clone()),
            ("static_fp8", args.static_fp8.to_string()),
            (
                "image_geometry",
                format!(
                    "{:?}",
                    args.image.as_ref().map(|i| (
                        &i.vision,
                        i.spatial_merge_size,
                        i.vision.tower.arithmetic.is_some()
                    ))
                ),
            ),
            ("query_scaling", format!("{:?}", args.query_scaling)),
            ("routing", format!("{:?}", args.routing)),
            ("rope_scaling", format!("{:?}", args.rope_scaling)),
            ("source_layout", format!("{:?}", args.layout)),
            ("absorbed_projections", args.split_kv.to_string()),
            ("rope_interleave", args.rope_interleave.to_string()),
            ("hidden_size", args.hidden_size.to_string()),
            ("num_hidden_layers", args.num_hidden_layers.to_string()),
            ("num_attention_heads", args.num_attention_heads.to_string()),
            ("kv_lora_rank", args.kv_lora_rank.to_string()),
            ("qk_rope_head_dim", args.qk_rope_head_dim.to_string()),
            ("layer_schedule", format!("{:?}", args.layer_schedule)),
            ("linear_format", format!("{:?}", args.linear_format)),
        ],
    )
}

impl MlaMoeArgs {
    pub(crate) fn with_formats(
        &self,
        default: LinearFormat,
        formats: BTreeMap<String, LinearFormat>,
    ) -> Result<Self, ConfigError> {
        if default == self.linear_format && formats == self.linear_formats {
            return Ok(self.clone());
        }
        let selected = self.select_formats(default, formats)?;
        super::checkpoint::validate_mla_moe_format_references(&selected)
            .map_err(|e| invalid(e.to_string()))?;
        Ok(selected)
    }
}
