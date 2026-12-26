//! Content-backed admission of the published Pixtral/projector companion.
use super::{ConfigError, FamilyConfig};
use crate::decoder::Config;
use oi_kit_inference_gguf::Checkpoint;

/// Resolves the published companion geometry for admission and source conversion.
pub(crate) fn companion_geometry(
    config: &FamilyConfig,
) -> Result<&super::PixtralConfig, ConfigError> {
    let invalid = |message: String| ConfigError::Invalid(message);
    config
        .validate_config()
        .map_err(|e| invalid(e.to_string()))?;
    let vision = config
        .vision
        .as_ref()
        .ok_or_else(|| invalid("vision companion requires a Pixtral configuration".into()))?;
    let direct = config.direct_projector_bias.is_some();
    let (width, intermediate, layers, head) = if direct && config.hidden_size() == 12288 {
        (1408, 6144, 40, 88)
    } else if config.is_causal() && config.hidden_size() == 12288 {
        (1664, 8192, 48, 104)
    } else {
        (1024, 4096, 24, 64)
    };
    if (!config.is_causal() && config.hidden_size() != 4096)
        || config.spatial_merge_size != if direct { 1 } else { 2 }
        || vision.hidden_size != width
        || vision.intermediate_size != intermediate
        || vision.num_hidden_layers != layers
        || vision.num_attention_heads != 16
        || vision.head_dim != head
        || vision.num_channels != 3
        || vision.patch_size != if direct { 16 } else { 14 }
        || vision.image_size != if direct { 1024 } else { 1540 }
        || vision.rope_parameters["rope_theta"].as_f64() != Some(10000.0)
    {
        return Err(invalid(
            "vision companion differs from pinned Pixtral geometry".into(),
        ));
    }
    Ok(vision)
}

pub(crate) use crate::pixtral::gguf::vision_pair;
/// The admitted Pixtral companion of a dense decoder.
#[derive(Debug, Clone)]
pub struct VisionGgufPlan(crate::pixtral::gguf::VisionGgufPlan);
impl std::ops::Deref for VisionGgufPlan {
    type Target = crate::pixtral::gguf::VisionGgufPlan;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl VisionGgufPlan {
    /// Opens a pinned companion, preserving the file identity through admission.
    pub fn open(
        path: impl AsRef<std::path::Path>,
        config: &FamilyConfig,
    ) -> Result<(Checkpoint, Self), ConfigError> {
        let profile = Self::profile(config)?;
        crate::pixtral::gguf::VisionGgufPlan::open(path, &profile)
            .map(|(c, p)| (c, Self(p)))
            .map_err(|e| ConfigError::Invalid(e.to_string()))
    }
    fn profile(config: &FamilyConfig) -> Result<crate::pixtral::gguf::Profile, ConfigError> {
        use crate::pixtral::ImageConfiguration;
        companion_geometry(config)?;
        Ok(crate::pixtral::gguf::Profile {
            image: config
                .image_config()
                .map_err(|e| ConfigError::Invalid(e.to_string()))?,
            hidden: config.hidden_size(),
            intermediate: config.intermediate_size(),
            theta: config.dense().rope_theta as f64,
            large_moe: false,
        })
    }
    /// Validates the matching tower, metadata, marker and projection shapes.
    pub fn from_checkpoint(
        checkpoint: &Checkpoint,
        config: &FamilyConfig,
    ) -> Result<Self, ConfigError> {
        crate::pixtral::gguf::VisionGgufPlan::from_checkpoint(checkpoint, &Self::profile(config)?)
            .map(Self)
            .map_err(|e| ConfigError::Invalid(e.to_string()))
    }
    /// Consumes the source receipt to construct a lazy store.
    pub fn into_source(
        self,
        checkpoint: Checkpoint,
        max_cached_readers: usize,
    ) -> Result<oi_kit_inference_checkpoint::gguf_store::GgufWeightStore, ConfigError> {
        self.0
            .into_source(checkpoint, max_cached_readers)
            .map_err(|e| ConfigError::Invalid(e.to_string()))
    }
}
