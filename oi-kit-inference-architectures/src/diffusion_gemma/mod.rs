//! DiffusionGemma geometry and shared encoder/decoder parameter construction.

pub mod boundary;
mod checkpoint;
pub mod composite;
/// Shared construction, ownership and placement declarations for decoder feedback.
pub mod conditioning;
mod config;
pub mod model;
pub mod parallel;
pub mod text;
pub(crate) mod topology;
pub mod vision;

/// Shared-stack invocation equations, distinct from parameter and state ownership.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextInvocationPhase {
    /// Appends authoritative context.
    Context,
    /// Reads context while refining an uncommitted canvas.
    Refinement,
}

pub(crate) use checkpoint::resolve_safetensors_formats;
pub use checkpoint::{
    canonical_safetensors_target, expert_recipes, expert_residency_catalog, gguf_plan,
    safetensors_plan, unit_recipes, GgufNames,
};
pub use config::{ConfigError, EncoderAttention, FamilyConfig, FamilyPolicy};

/// Refinement reads the paired K/V of each independent context owner. Shared layers
/// consume invocation-local projections supplied by the owning decoder block.
pub(super) fn refinement_layout(
    config: &FamilyConfig,
    first_layer: usize,
    policies: Vec<oi_kit_inference_core::cache::LayerCachePolicy>,
) -> Result<oi_kit_inference_runtime::StateLayout, oi_kit_inference_runtime::StateError> {
    let count = policies.len();
    let publishers = config
        .text
        .layer_schedule
        .iter()
        .skip(first_layer)
        .take(count)
        .enumerate()
        .filter_map(|(slot, layer)| layer.key_value.owns_state().then_some(slot));
    oi_kit_inference_runtime::StateLayout::new(
        oi_kit_inference_core::LayerSchedule::new(count, policies).map_err(|error| {
            oi_kit_inference_runtime::StateError::InvalidResidency(error.to_string())
        })?,
    )?
    .with_refinement_attention_reads(publishers)
}

/// Declares one authoritative context history per shared text layer. Refinement
/// invocations borrow these histories and own no second key/value state.
pub fn state_layout(
    config: &FamilyConfig,
) -> Result<oi_kit_inference_runtime::StateLayout, oi_kit_inference_runtime::StateError> {
    let layers = config
        .text
        .layer_schedule
        .iter()
        .enumerate()
        .map(|(layer, _)| {
            config
                .attention(layer)
                .and_then(|spec| spec.state_policy(None, Vec::new()))
                .map_err(|error| {
                    oi_kit_inference_runtime::StateError::InvalidResidency(error.to_string())
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    refinement_layout(config, 0, layers)
}
