//! Companion identities consulted during shared artifact inspection.

use oi_kit_inference_core::ArtifactCompanionRole;

/// Portable role for an independently stored DeepSeek-V4 predictor.
pub fn deepseek_draft() -> ArtifactCompanionRole {
    ArtifactCompanionRole::Named("deepseek-v4-draft".into())
}
