//! Pixtral tower and patch-merging projector shared across decoder families.
use oi_kit_inference_nn::Error;
use serde::Deserialize;
use serde_json::Value;
pub(crate) mod checkpoint;
pub(crate) mod composite;
pub(crate) mod gguf;
pub mod input;
pub(crate) mod names;
pub mod parallel;
pub mod processing;
pub mod tokenizer;
pub mod vision;

/// Released Pixtral tower and spatial projector geometry.
#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct PixtralPolicy {
    /// Exact tower family identity.
    pub model_type: String,
    /// Patch embedding and residual width.
    pub hidden_size: i32,
    /// SwiGLU intermediate width.
    pub intermediate_size: i32,
    /// Number of independently addressable vision layers.
    pub num_hidden_layers: i32,
    /// Number of vision attention heads.
    pub num_attention_heads: i32,
    /// Independent vision head width.
    pub head_dim: i32,
    /// Number of input image channels.
    pub num_channels: i32,
    /// Patch extent in pixels.
    pub patch_size: i32,
    /// Maximum processed image extent.
    pub image_size: i32,
    /// Released pointwise activation.
    pub hidden_act: String,
    /// Vision rotary construction metadata.
    pub rope_parameters: Value,
}

impl PixtralPolicy {
    /// Validates the released tower equations and all dimensions before allocation.
    pub fn validate(&self) -> Result<(), String> {
        if self.model_type != "pixtral"
            || self.hidden_act != "silu"
            || [
                self.hidden_size,
                self.intermediate_size,
                self.num_hidden_layers,
                self.num_attention_heads,
                self.head_dim,
                self.num_channels,
                self.patch_size,
                self.image_size,
            ]
            .iter()
            .any(|x| *x <= 0)
            || self.num_attention_heads.checked_mul(self.head_dim) != Some(self.hidden_size)
            || self.head_dim % 4 != 0
            || self
                .rope_parameters
                .get("rope_type")
                .and_then(Value::as_str)
                != Some("default")
            || self
                .rope_parameters
                .get("rope_theta")
                .and_then(Value::as_f64)
                .is_none_or(|x| !x.is_finite() || x <= 0.0)
            || self
                .patch_size
                .checked_mul(self.patch_size)
                .and_then(|x| x.checked_mul(self.num_channels))
                .is_none()
        {
            return Err("invalid Pixtral geometry or two-dimensional rotary equations".into());
        }
        Ok(())
    }
}

/// Validated immutable Pixtral policy and its shared patch/block declarations.
#[derive(Clone, Deserialize)]
#[serde(try_from = "PixtralPolicy")]
pub struct PixtralConfig {
    policy: PixtralPolicy,
    pub(crate) tower: std::sync::Arc<vision::specs::TowerSpec>,
}
impl PixtralConfig {
    /// Validates source policy and declares every independently acquired tower scope once.
    pub fn new(policy: PixtralPolicy) -> Result<Self, String> {
        policy.validate()?;
        let tower = vision::specs::TowerSpec::new(&policy).map_err(|e| e.to_string())?;
        Ok(Self {
            policy,
            tower: std::sync::Arc::new(tower),
        })
    }
    /// Retained global source scopes; local invocations project them independently.
    pub fn tower(&self) -> &std::sync::Arc<vision::specs::TowerSpec> {
        &self.tower
    }
    /// Validates the retained scalar policy without rebuilding parameter scopes.
    pub fn validate(&self) -> Result<(), String> {
        self.policy.validate()
    }
}
impl TryFrom<PixtralPolicy> for PixtralConfig {
    type Error = String;
    fn try_from(policy: PixtralPolicy) -> Result<Self, Self::Error> {
        Self::new(policy)
    }
}
impl std::ops::Deref for PixtralConfig {
    type Target = PixtralPolicy;
    fn deref(&self) -> &Self::Target {
        &self.policy
    }
}
impl PartialEq for PixtralConfig {
    fn eq(&self, other: &Self) -> bool {
        self.policy == other.policy
    }
}
// Family cache identity includes policy debug; retained scopes stay outside that identity.
impl std::fmt::Debug for PixtralConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PixtralConfig")
            .field("model_type", &self.policy.model_type)
            .field("hidden_size", &self.policy.hidden_size)
            .field("intermediate_size", &self.policy.intermediate_size)
            .field("num_hidden_layers", &self.policy.num_hidden_layers)
            .field("num_attention_heads", &self.policy.num_attention_heads)
            .field("head_dim", &self.policy.head_dim)
            .field("num_channels", &self.policy.num_channels)
            .field("patch_size", &self.policy.patch_size)
            .field("image_size", &self.policy.image_size)
            .field("hidden_act", &self.policy.hidden_act)
            .field("rope_parameters", &self.policy.rope_parameters)
            .finish()
    }
}

/// Validated image components with no dependency on the text decoder.
#[derive(Clone, Debug)]
pub struct ImageConfig {
    pub(crate) vision: PixtralConfig,
    pub(crate) spatial_merge_size: u32,
    pub(crate) projector: std::sync::Arc<vision::specs::ProjectorSpec>,
    pub(crate) causal: bool,
    pub(crate) image_break: u32,
}
/// Resolves the common image components of a multimodal architecture.
pub trait ImageConfiguration {
    /// Returns validated tower and projector declarations.
    fn image_config(&self) -> Result<ImageConfig, Error>;
}
impl ImageConfiguration for ImageConfig {
    fn image_config(&self) -> Result<ImageConfig, Error> {
        Ok(self.clone())
    }
}
