//! Family-specific attention equations.

/// Multi-head latent attention.
pub use crate::latent_moe::attention as mla_moe;
/// V4 local, compressed, and indexed attention.
pub mod v4;
