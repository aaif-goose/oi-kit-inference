//! Native tensor, operator, completion and memory mechanisms for AMD GPUs
//! through ROCm, built on `saferocm`.
//!
//! A [`RocmContext`] is one execution timeline (a `saferocm` stream) on one
//! device. Every tensor operation and operator enqueues on it and returns;
//! host reads and [`RocmCompletion`]s are the only points that wait.
//! [`RocmNeuralBackend`] implements the neutral neural operator and
//! submission contracts. Index faults recorded by indexed operations are
//! attributed through [`RocmValidationScope`]. Native failures are reported
//! as the neutral `BackendFailure`, attached as the source of the tensor
//! contract's errors ([`backend_failure`], [`into_failure`]).

mod attention;
mod backend;
mod completion;
mod device;
mod error;
mod memory;
mod operators;
mod rotary;
mod tensor;
mod validation;

pub use backend::RocmNeuralBackend;
pub use completion::RocmCompletion;
pub use device::{OperandPromotions, RocmContext, RocmPlacement};
pub use error::{backend_failure, into_failure};
pub use operators::{RocmEmbedding, RocmLinear, RocmNormalization};
pub use rotary::RocmRotary;
pub use tensor::RocmTensor;
pub use validation::RocmValidationScope;
