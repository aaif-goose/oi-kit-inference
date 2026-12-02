//! Strided device arrays.
//!
//! A [`Layout`] places the elements of an array in a buffer: shape, signed
//! element strides and an element offset. View transformations produce new
//! layouts without moving data.

mod layout;
mod scalar;

pub use layout::{broadcast_shapes, element_count, Layout, MAX_RANK};
pub use scalar::Scalar;
