//! Qwen text, vision and hybrid architectures.

pub mod hybrid;
pub mod ingress;
pub mod vision;
pub mod vl;

pub use crate::gqa::*;
pub use crate::gqa::{
    DenseBlockFactory as QwenBlockFactory, RoutedBlockFactory as RoutedQwenBlockFactory,
    Variant as QwenVariant,
};
