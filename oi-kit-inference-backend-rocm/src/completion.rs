//! Exact completion of submitted ROCm work.

use std::sync::OnceLock;

use oi_kit_inference_core::{BackendFailure, BackendFailureKind, Completion};
use oi_kit_inference_nn::Error;
use saferocm::array::IndexStatus;

use crate::{
    validation::{Probe, Validation},
    RocmContext, RocmTensor,
};

/// The completion of one submission: everything enqueued on the context's
/// stream up to the submission, every use of the submitted tensors' buffers,
/// and the index faults the submission owns (see
/// [`crate::RocmValidationScope`]).
///
/// Submitting never waits. The status flags are copied to host memory as
/// part of the submission, so observing a completed submission reads them
/// without another round trip; flags set by the owned work fail the
/// completion with `InvalidInput`. Failures are sticky.
///
/// Values of a submission are published only once its completion was
/// observed to succeed (`is_complete` returned true or `wait` returned
/// `Ok`). A completion dropped unobserved discards the faults it owned, so
/// reading its values afterwards is a caller error: an invalid gather reads
/// back as zeros without a report.
#[derive(Debug)]
pub struct RocmCompletion {
    native: saferocm::Completion,
    probe: Probe,
    context: RocmContext,
    failed: OnceLock<Error>,
}

impl RocmCompletion {
    /// A completion with nothing to wait for.
    pub fn ready(context: &RocmContext) -> Self {
        Self {
            native: saferocm::Completion::ready(),
            probe: Probe::default(),
            context: context.clone(),
            failed: OnceLock::new(),
        }
    }

    /// The native completion, for ordering other streams after it.
    pub fn native(&self) -> &saferocm::Completion {
        &self.native
    }

    fn fail(&self, error: Error) -> Error {
        self.failed.get_or_init(|| error).clone()
    }

    fn observe_native(&self, result: saferocm::Result<bool>) -> Result<bool, Error> {
        result.map_err(|error| {
            self.fail(Error::from(
                self.context.failure(error, "observe ROCm completion"),
            ))
        })
    }

    fn check_flags(&self, flags: u32) -> Result<(), Error> {
        if flags == 0 {
            return Ok(());
        }
        Err(self.fail(index_failure(flags)))
    }
}

/// The error for status `flags` set by submitted or read work: invalid
/// indices, or block-FP8 projection inputs that were not finite.
pub(crate) fn index_failure(flags: u32) -> Error {
    let mut reasons = Vec::new();
    if flags & IndexStatus::OUT_OF_RANGE != 0 {
        reasons.push("an index was out of range");
    }
    if flags & IndexStatus::DUPLICATE != 0 {
        reasons.push("a scatter index was repeated");
    }
    if flags & IndexStatus::MASK_COUNT != 0 {
        reasons.push("a mask selected a different number of rows than the source has");
    }
    if flags & IndexStatus::NON_FINITE != 0 {
        reasons.push("a block-FP8 projection input was not finite");
    }
    Error::from(
        BackendFailure::new(
            BackendFailureKind::InvalidInput,
            std::io::Error::other(format!("{} (status flags {flags:#x})", reasons.join("; "))),
        )
        .with_operation(if flags == IndexStatus::NON_FINITE {
            "validate ROCm block-FP8 activations"
        } else {
            "validate ROCm indices"
        }),
    )
}

impl RocmContext {
    /// Submits the work producing `roots` and everything enqueued on this
    /// context before. Returns without waiting.
    ///
    /// Outside a validation scope the completion reports the index faults
    /// recorded on this context since its last observation point; inside a
    /// scope they stay with the scope. Roots produced on another context
    /// are validated by that context's own submissions.
    pub fn submit<'a>(
        &self,
        roots: impl IntoIterator<Item = &'a RocmTensor>,
    ) -> Result<RocmCompletion, BackendFailure> {
        self.submit_with(roots, Validation::submission_probe)
    }

    pub(crate) fn submit_with<'a>(
        &self,
        roots: impl IntoIterator<Item = &'a RocmTensor>,
        probe: impl FnOnce(&mut Validation, &saferocm::Stream) -> saferocm::Result<Probe>,
    ) -> Result<RocmCompletion, BackendFailure> {
        self.check_healthy()?;
        let roots: Vec<&RocmTensor> = roots.into_iter().collect();
        // An empty root has no uses to order, so its device does not matter.
        for root in roots.iter().filter(|root| root.array().element_count() > 0) {
            self.check_device(root.array())
                .map_err(crate::error::into_failure)?;
        }
        // The stream point is taken under the same lock as the probe, so a
        // fault enqueued by another thread lands either before both or
        // after both.
        let mut validation = self.validation();
        let probe = probe(&mut validation, self.stream())
            .map_err(|error| self.failure(error, "submit ROCm work"))?;
        let tail = self.stream().completion();
        drop(validation);
        let uses: Vec<saferocm::Completion> = roots
            .iter()
            .map(|root| root.array().buffer().last_use())
            .collect();
        let native = saferocm::Completion::join(std::iter::once(&tail).chain(&uses));
        Ok(RocmCompletion {
            native,
            probe,
            context: self.clone(),
            failed: OnceLock::new(),
        })
    }

    /// Makes later work on this context wait on the device for `completion`.
    pub fn order_after(&self, completion: &RocmCompletion) -> Result<(), BackendFailure> {
        self.check_healthy()?;
        self.stream()
            .wait(&completion.native)
            .map_err(|error| self.failure(error, "order ROCm stream after completion"))
    }

    /// Keeps `value` alive until `completion` is releasable. A failed
    /// completion quarantines it for the life of the process.
    pub fn retain_until<T: Send + 'static>(&self, completion: &RocmCompletion, value: T) {
        self.device().retain_until(&completion.native, value);
    }
}

impl Completion for RocmCompletion {
    type Error = Error;

    fn is_complete(&self) -> Result<bool, Error> {
        if let Some(error) = self.failed.get() {
            return Err(error.clone());
        }
        if !self.observe_native(self.native.is_complete())? {
            return Ok(false);
        }
        if self.probe.is_empty() {
            return Ok(true);
        }
        match self.probe.try_flags() {
            Ok(Some(flags)) => self.check_flags(flags).map(|()| true),
            // The probe is part of the submitted stream work, so it is
            // complete once the stream point is; this only covers a
            // watermark that has not caught up yet.
            Ok(None) => Ok(false),
            Err(error) => Err(self.fail(Error::from(
                self.context.failure(error, "read ROCm index status"),
            ))),
        }
    }

    fn wait(&self) -> Result<(), Error> {
        let _profile = crate::performance::Profile::in_phase(
            oi_kit_inference_core::performance::Phase::Completion,
        );
        if let Some(error) = self.failed.get() {
            return Err(error.clone());
        }
        self.native.wait().map_err(|error| {
            self.fail(Error::from(
                self.context.failure(error, "wait for ROCm completion"),
            ))
        })?;
        if self.probe.is_empty() {
            return Ok(());
        }
        let flags = self.probe.flags().map_err(|error| {
            self.fail(Error::from(
                self.context.failure(error, "read ROCm index status"),
            ))
        })?;
        self.check_flags(flags)
    }

    fn resources_releasable(&self) -> bool {
        self.native.resources_releasable()
    }
}
