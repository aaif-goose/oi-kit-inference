//! Shared dense decoder and Pixtral tower for Mistral 3 and Nemotron-Labs-Diffusion.
//! The causal policy uses ordinary KV attention and its own image protocol.
//! Only the diffusion policy admits a refinement canvas or a draft adapter.

pub mod adapter;
mod checkpoint;
pub mod composite;
mod config;
pub mod definition;
pub mod generation;
pub mod gguf;
pub mod input;
pub mod model;
pub mod parallel;
pub mod partitioned;
pub use crate::pixtral::processing;
pub mod tokenizer;
pub use crate::pixtral::vision;
pub mod vision_gguf;

pub use checkpoint::{canonical_parameter_name, safetensors_plan, source_recipes};
pub use config::{ConfigError, FamilyConfig, FamilyPolicy, PixtralConfig, PixtralPolicy};
