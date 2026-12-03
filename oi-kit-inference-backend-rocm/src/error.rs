//! Translation of `saferocm` failures into the neutral backend failure.

use oi_kit_inference_core::{BackendFailure, BackendFailureKind};
use oi_kit_inference_nn::Error;

/// How a `saferocm` failure is reported and what it implies for the context.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Classification {
    pub(crate) kind: BackendFailureKind,
    /// The failure may have left work enqueued on the context's stream in an
    /// unknown state, so the context must not accept further submissions.
    pub(crate) fences: bool,
}

pub(crate) fn classify(error: &saferocm::Error) -> Classification {
    use saferocm::Error as E;
    let (kind, fences) = match error {
        _ if error.is_out_of_memory() => (BackendFailureKind::ResourceExhausted, false),
        _ if error.is_no_device() => (BackendFailureKind::Unsupported, false),
        E::ExecutionFailed(_) | E::WaitTimedOut { .. } => {
            (BackendFailureKind::InvalidSession, true)
        }
        E::ShapeMismatch { .. }
        | E::DTypeMismatch { .. }
        | E::Layout { .. }
        | E::InvalidArgument(_)
        | E::Overflow(_)
        | E::DeviceMismatch(..)
        | E::IndexCheck { .. } => (BackendFailureKind::InvalidInput, false),
        E::UnsupportedDType { .. }
        | E::Load(_)
        | E::LaunchLimit { .. }
        | E::UnsupportedWavefront(_)
        | E::WavefrontMismatch { .. } => (BackendFailureKind::Unsupported, false),
        E::Io { .. } => (BackendFailureKind::Io, false),
        // Kernel compilation happens before anything is enqueued.
        E::Compile { .. } | E::HipRtc { .. } => (BackendFailureKind::Other, false),
        E::Hip { .. } | E::HipBlasLt { .. } => (BackendFailureKind::Other, true),
    };
    Classification { kind, fences }
}

/// The neutral failure for `error` raised by `operation`. Failures that do
/// not fence the context are raised before any of the operation's work runs
/// or leave only fresh outputs behind, so model state is preserved.
pub(crate) fn failure(error: saferocm::Error, operation: &'static str) -> BackendFailure {
    let classification = classify(&error);
    BackendFailure::new(classification.kind, error)
        .with_operation(operation)
        .with_model_state_preserved(!classification.fences)
}

/// A rejected argument detected by this crate before calling `saferocm`.
pub(crate) fn invalid(detail: impl Into<String>) -> Error {
    Error::from(BackendFailure::invalid_input(detail).with_model_state_preserved(true))
}

/// A tensor operation this backend does not provide.
pub(crate) fn unsupported(detail: impl Into<String>) -> Error {
    Error::from(BackendFailure::unsupported(detail).with_model_state_preserved(true))
}

/// The typed failure carried by `error`, looked up through its source chain.
///
/// Tensor operations return `oi_kit_inference_nn::Error`, which carries the
/// kind but not the operation or the model-state evidence. This finds the
/// failure the backend attached as a source.
pub fn backend_failure(error: &Error) -> Option<&BackendFailure> {
    let mut current: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(cause) = current {
        if let Some(failure) = cause.downcast_ref::<BackendFailure>() {
            return Some(failure);
        }
        current = cause.source();
    }
    None
}

/// Converts a tensor operation error into the neutral failure, keeping the
/// operation and model-state evidence of a failure this backend attached,
/// and otherwise the error's kind.
pub fn into_failure(error: Error) -> BackendFailure {
    match backend_failure(&error) {
        Some(failure) => {
            let (kind, operation, preserved) = (
                failure.kind(),
                failure.operation(),
                failure.model_state_preserved(),
            );
            BackendFailure::new(kind, error)
                .with_operation(operation)
                .with_model_state_preserved(preserved)
        }
        None => BackendFailure::classified(error),
    }
}

/// The ROCm runtime libraries could not be loaded.
#[derive(Debug, thiserror::Error)]
#[error(
    "ROCm runtime unavailable ({rocm_path}): {source}; the HIP runtime ({hip}) is searched in \
     $ROCM_PATH/lib, $ROCM_PATH/lib64, $HIP_PATH/lib, $HIP_PATH/lib64 and then the dynamic \
     loader path (LD_LIBRARY_PATH, ld.so cache); set ROCM_PATH to a ROCm installation, for \
     example /opt/rocm"
)]
pub(crate) struct RuntimeUnavailable {
    rocm_path: String,
    hip: &'static str,
    #[source]
    source: saferocm::Error,
}

/// [`failure`], with the library search explained when the ROCm runtime
/// itself could not be loaded.
pub(crate) fn runtime_failure(error: saferocm::Error, operation: &'static str) -> BackendFailure {
    if !matches!(error, saferocm::Error::Load(_)) {
        return failure(error, operation);
    }
    let rocm_path = std::env::var_os("ROCM_PATH")
        .filter(|path| !path.is_empty())
        .map_or_else(
            || "ROCM_PATH is unset".to_owned(),
            |path| format!("ROCM_PATH={}", path.to_string_lossy()),
        );
    BackendFailure::new(
        BackendFailureKind::Unsupported,
        RuntimeUnavailable {
            rocm_path,
            hip: saferocm::sys::NativeLibrary::Hip.soname(),
            source: error,
        },
    )
    .with_operation(operation)
    .with_model_state_preserved(true)
}
