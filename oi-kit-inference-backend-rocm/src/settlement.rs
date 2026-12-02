//! Settlement of device values where a contract establishes completion.
//!
//! [`settle_roots`] waits for every recorded use of the values' buffers,
//! which is the completion of the work that produced them on whichever
//! stream it ran. A [`RocmSettlement`] keeps resources until the work
//! enqueued on its context completed: `finish` waits for it (the contract
//! settles), dropping it retires the resources without waiting.

use oi_kit_inference_core::BackendFailure;

use crate::{into_failure, retirement, RocmContext, RocmTensor};

/// Waits until every recorded use of `roots`' buffers completed. A root
/// that is still being written by another stream is waited for as well.
pub(crate) fn settle_roots<'a>(
    roots: impl IntoIterator<Item = &'a RocmTensor>,
) -> Result<(), BackendFailure> {
    let uses: Vec<saferocm::Completion> = roots
        .into_iter()
        .map(|root| root.array().buffer().last_use())
        .collect();
    if uses.is_empty() {
        return Ok(());
    }
    saferocm::Completion::join(&uses)
        .wait()
        .map_err(|error| crate::error::failure(error, "settle ROCm values"))
}

/// Resources retained until the work enqueued on a context completed.
pub(crate) struct RocmSettlement<R: 'static> {
    pub(crate) context: RocmContext,
    resources: Option<R>,
}

impl<R: 'static> RocmSettlement<R> {
    pub(crate) fn new(context: &RocmContext, resources: R) -> Self {
        Self {
            context: context.clone(),
            resources: Some(resources),
        }
    }

    pub(crate) fn resources(&self) -> &R {
        self.resources.as_ref().expect("live settlement")
    }

    pub(crate) fn resources_mut(&mut self) -> &mut R {
        self.resources.as_mut().expect("live settlement")
    }

    /// Waits for the context's work and its index faults; the resources
    /// are released afterwards, or retired until completion on failure.
    pub(crate) fn finish(mut self) -> Result<R, BackendFailure> {
        let resources = self.resources.take().expect("live settlement");
        let completion = match self.context.submit(std::iter::empty()) {
            Ok(completion) => completion,
            Err(error) => {
                retirement::after(self.context.stream().completion(), resources);
                return Err(error);
            }
        };
        match oi_kit_inference_core::Completion::wait(&completion) {
            Ok(()) => Ok(resources),
            Err(error) => {
                retirement::after(completion.native().clone(), resources);
                Err(into_failure(error))
            }
        }
    }
}

impl<R: 'static> Drop for RocmSettlement<R> {
    fn drop(&mut self) {
        if let Some(resources) = self.resources.take() {
            retirement::after(self.context.stream().completion(), resources);
        }
    }
}
