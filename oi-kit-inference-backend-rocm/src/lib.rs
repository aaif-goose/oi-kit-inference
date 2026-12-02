//! Native tensor, completion and memory mechanisms for AMD GPUs through
//! ROCm, built on `saferocm`.
//!
//! A [`RocmContext`] is one execution timeline (a `saferocm` stream) on one
//! device. Every tensor operation enqueues on it and returns; host reads and
//! [`RocmCompletion`]s are the only points that wait. Index faults recorded
//! by indexed operations are attributed through [`RocmValidationScope`].
//! Native failures are reported as the neutral `BackendFailure`, attached
//! as the source of the tensor contract's errors ([`backend_failure`],
//! [`into_failure`]).

mod completion;
mod device;
mod error;
mod memory;
mod tensor;
mod validation;

pub use completion::RocmCompletion;
pub use device::{RocmContext, RocmPlacement};
pub use error::{backend_failure, into_failure};
pub use tensor::RocmTensor;
pub use validation::RocmValidationScope;
