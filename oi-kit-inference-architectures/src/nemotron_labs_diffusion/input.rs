//! Prepared requests for Pixtral with a dense decoder.
use super::FamilyConfig;
use crate::decoder::Config;
pub use crate::pixtral::input::InputPartPlan;

impl FamilyConfig {
    pub(crate) fn request_geometry(&self) -> crate::pixtral::input::Geometry<'_> {
        crate::pixtral::input::Geometry {
            vision: self.vision.as_ref(),
            spatial_merge_size: self.spatial_merge_size,
            hidden: self.hidden_size(),
            causal: self.is_causal(),
            vocab: self.vocabulary_size() as usize,
            layers: self.num_hidden_layers() as usize,
            identity: self.model_identity(),
        }
    }
}
/// Validates the selected text and image protocol.
pub fn admit_input<T>(
    config: &FamilyConfig,
    input: &oi_kit_inference_core::PreparedModelInput<T>,
    inspector: &impl oi_kit_inference_core::input::PreparedInputInspector<T>,
) -> Result<
    crate::media_plan::AdmittedCompositeInput<InputPartPlan>,
    oi_kit_inference_core::CapabilityError,
> {
    let geometry = config.request_geometry();
    config
        .validate_config()
        .map_err(|e| geometry.reject_input(e.to_string()))?;
    crate::pixtral::input::admit_input(&geometry, input, inspector)
}
