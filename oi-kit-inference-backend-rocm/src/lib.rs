//! Native tensor, operator, completion and memory mechanisms for AMD GPUs
//! through ROCm, built on `saferocm`.
//!
//! A [`RocmContext`] is one execution timeline (a `saferocm` stream) on one
//! device. Every tensor operation and operator enqueues on it and returns;
//! host reads and [`RocmCompletion`]s are the only points that wait.
//! [`RocmNeuralBackend`] implements the neutral neural operator and
//! submission contracts. Index faults recorded by indexed operations are
//! attributed through [`RocmValidationScope`]. Checkpoint parameters are
//! uploaded through the pinned staging pool without waiting; GGUF blocks stay
//! packed on the device and run through packed products; block formats
//! without device kernels are refused while loading. Key/value caches
//! ([`RocmCacheStorage`]) append into preallocated device capacity in
//! place and attend over strided views of it. [`RocmCapture`] captures
//! activations within admitted bounds, reading only selected values back,
//! and applies activation interventions on the device. Weight residency
//! ([`RocmWeightResidency`]) keeps parameter units on the device, in
//! page-locked host memory or on disk as the neutral residency ledger
//! decides, uploading copies without waiting. Text invocations
//! ([`RocmTextScope`]) own the index faults of their work and release their
//! resources after it completed; token ids are uploaded without waiting
//! ([`upload_token_ids`]). A [`RocmContext`] is also the text session's
//! native backend. Greedy readouts reduce the admitted scores to one word on
//! the device. Host samplers read only the requested score row.
//! [`RocmBackendFactory`] supplies the device, mechanism facts and native
//! resources to the facade's planned loading; external drafting, media
//! inputs and distributed placement are rejected as unsupported there.
//! Native failures are reported as the neutral
//! `BackendFailure`, attached as the source of the tensor contract's errors
//! ([`backend_failure`], [`into_failure`]).

mod attention;
mod backend;
mod block_fp8;
mod cache;
mod capture;
mod checkpoint;
mod completion;
mod component;
mod device;
mod error;
mod factory;
mod grouped;
mod input_transfer;
mod intervention;
mod memory;
mod operators;
mod performance;
mod prediction;
mod prediction_binding;
mod quantized;
mod recurrent;
mod residency;
mod retirement;
mod rotary;
mod rows;
mod sampling;
mod settlement;
mod tensor;
mod text;
mod text_native;
mod transaction;
mod validation;
mod values;

pub use backend::RocmNeuralBackend;
pub use cache::{
    RocmBlockwiseAttention, RocmCacheBuffer, RocmCacheDevice, RocmCacheEvent, RocmCachePrefix,
    RocmCacheStorage, RocmCopyScope,
};
pub use capture::{capabilities as capture_capabilities, RocmCapture};
pub use checkpoint::RocmParameterReadError;
pub use completion::RocmCompletion;
pub use component::RocmCommunicationMetadata;
pub use device::{CachePrefixCopies, OperandPromotions, PackedDecodes, RocmContext, RocmPlacement};
pub use error::{backend_failure, into_failure};
pub use factory::{RocmBackendFactory, RocmDraftBinding};
pub use grouped::{RocmGatedProductGroups, RocmLinearGroups, RocmRelu2Groups, RocmSelector};
pub use input_transfer::{upload_token_ids, RocmInputInspector, RocmPromptTransfer};
pub use intervention::{intervention_mechanisms, RocmInterventionCosts};
pub use operators::{RocmEmbedding, RocmLinear, RocmNormalization};
pub use prediction::{
    RocmAssistantOperators, RocmModuleScope, RocmPredictionMaterializer, RocmPredictionOperators,
    RocmPredictionSource,
};
pub use prediction_binding::RocmIndexedMovement;
pub use residency::{
    RocmBindingNames, RocmHostTensor, RocmParameterLoan, RocmPendingTransfer,
    RocmResidentParameters, RocmUnitLease, RocmUnitOperations, RocmUnitScope, RocmWeightCopy,
    RocmWeightRead, RocmWeightResidency, RocmWeightStorage, RocmWeightTransfer,
};
pub use retirement::{quarantined_owners, retained_owners};
pub use rotary::RocmRotary;
pub use rows::{RocmRowDecoder, RocmRowLookupSupport};
pub use tensor::RocmTensor;
pub use text::{RocmPreparation, RocmToken};
pub use text_native::{RocmObserver, RocmValueInspector};
pub use transaction::{RocmSessionCompletion, RocmTextScope};
pub use validation::RocmValidationScope;
pub use values::RocmTextValues;
