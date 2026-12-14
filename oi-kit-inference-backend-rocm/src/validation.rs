//! Attribution of device faults to the submission that owns them.
//!
//! Indexed operations (gathers, scatters, masked scatters) record invalid
//! indices in one device status word per context instead of failing at the
//! operation, and block-FP8 projections record inputs that are not finite
//! in the same word (`IndexStatus` names the word after its first use).
//! Who reports those flags depends on whether a validation scope is open on
//! the context:
//!
//! - Inside a [`RocmValidationScope`], the flags belong to the scope. The
//!   scope's [`RocmValidationScope::submit`] hands them to its completion,
//!   which reports them once the work completed. Dropping the scope without
//!   submitting discards them, so abandoned work (cancellation, rejected
//!   speculation, rollback) never fails a later submission. Host reads
//!   inside the scope report the flags set so far without clearing them,
//!   and plain submissions leave them with the scope.
//! - Outside a scope, the next host read or plain submission reports the
//!   flags and clears them, so each fault is reported once, at the first
//!   observation point after the faulting work was enqueued.
//!
//! Flags are copied to the host asynchronously; no step here waits.

use oi_kit_inference_core::{BackendFailure, BackendFailureKind};
use saferocm::array::{IndexStatus, StatusObservation};

use crate::RocmContext;

/// Per-context index status and scope state, behind the context's lock.
pub(crate) struct Validation {
    status: IndexStatus,
    /// Indexed work was enqueued since the word was last cleared.
    dirty: bool,
    scope_open: bool,
    /// Flags of unscoped work moved aside when a scope began; the next
    /// unscoped observation point reports them.
    unreported: Vec<StatusObservation>,
}

impl Validation {
    pub(crate) fn new(status: IndexStatus) -> Self {
        Self {
            status,
            dirty: false,
            scope_open: false,
            unreported: Vec::new(),
        }
    }

    /// The status word an indexed operation updates; marks the context as
    /// having indexed work to observe.
    pub(crate) fn status_for_update(&mut self) -> &IndexStatus {
        self.dirty = true;
        &self.status
    }

    /// Flags for a host read: inside a scope, observed without clearing;
    /// outside, observed and cleared together with flags moved aside.
    pub(crate) fn read_probe(&mut self, stream: &saferocm::Stream) -> saferocm::Result<Probe> {
        if self.scope_open {
            let mut probe = Probe::default();
            if self.dirty {
                probe.observations.push(self.status.observe(stream)?);
            }
            return Ok(probe);
        }
        self.unscoped_probe(stream)
    }

    /// Flags for a plain submission: outside a scope it takes the flags
    /// recorded since the last observation point; inside, none.
    pub(crate) fn submission_probe(
        &mut self,
        stream: &saferocm::Stream,
    ) -> saferocm::Result<Probe> {
        if self.scope_open {
            return Ok(Probe::default());
        }
        self.unscoped_probe(stream)
    }

    fn unscoped_probe(&mut self, stream: &saferocm::Stream) -> saferocm::Result<Probe> {
        let mut probe = Probe {
            observations: std::mem::take(&mut self.unreported),
        };
        if self.dirty {
            probe
                .observations
                .push(self.status.observe_and_reset(stream)?);
            self.dirty = false;
        }
        Ok(probe)
    }

    fn begin(&mut self, stream: &saferocm::Stream) -> saferocm::Result<()> {
        if self.dirty {
            let observation = self.status.observe_and_reset(stream)?;
            self.unreported.push(observation);
            self.dirty = false;
        }
        self.scope_open = true;
        Ok(())
    }

    fn finish(&mut self, stream: &saferocm::Stream) -> saferocm::Result<Probe> {
        let mut probe = Probe::default();
        if self.dirty {
            probe
                .observations
                .push(self.status.observe_and_reset(stream)?);
            self.dirty = false;
        }
        self.scope_open = false;
        Ok(probe)
    }

    fn abandon(&mut self, stream: &saferocm::Stream) -> saferocm::Result<()> {
        self.scope_open = false;
        if self.dirty {
            self.status.reset(stream)?;
            self.dirty = false;
        }
        Ok(())
    }
}

/// Pending host copies of status flags; their union is the reported set.
#[derive(Debug, Default)]
pub(crate) struct Probe {
    observations: Vec<StatusObservation>,
}

impl Probe {
    pub(crate) fn is_empty(&self) -> bool {
        self.observations.is_empty()
    }

    /// The union of the flags once every copy completed, `None` before.
    /// Never blocks.
    pub(crate) fn try_flags(&self) -> saferocm::Result<Option<u32>> {
        let mut flags = 0;
        for observation in &self.observations {
            match observation.try_flags()? {
                Some(value) => flags |= value,
                None => return Ok(None),
            }
        }
        Ok(Some(flags))
    }

    /// The union of the flags, after waiting for the copies.
    pub(crate) fn flags(&self) -> saferocm::Result<u32> {
        let mut flags = 0;
        for observation in &self.observations {
            flags |= observation.flags()?;
        }
        Ok(flags)
    }
}

/// An open validation scope on one context: index faults of the work
/// enqueued on the context while it is open are reported by the completion
/// that [`Self::submit`] returns, and discarded if the scope is dropped
/// without submitting. Scopes do not nest; one context has at most one.
#[derive(Debug)]
pub struct RocmValidationScope {
    context: RocmContext,
    open: bool,
}

impl RocmContext {
    /// Opens the validation scope of this context. Flags of earlier work
    /// outside any scope stay with the next host read or plain submission
    /// outside a scope. Enqueues at most a copy and a clear of the status
    /// word and does not wait.
    pub fn begin_validation(&self) -> Result<RocmValidationScope, BackendFailure> {
        self.check_healthy()?;
        let mut validation = self.validation();
        if validation.scope_open {
            return Err(BackendFailure::new(
                BackendFailureKind::InvalidInput,
                std::io::Error::other("a ROCm validation scope is already open on this context"),
            )
            .with_operation("begin ROCm validation scope")
            .with_model_state_preserved(true));
        }
        validation
            .begin(self.stream())
            .map_err(|error| self.failure(error, "begin ROCm validation scope"))?;
        Ok(RocmValidationScope {
            context: self.clone(),
            open: true,
        })
    }
}

impl RocmValidationScope {
    /// The context this scope validates.
    pub fn context(&self) -> &RocmContext {
        &self.context
    }

    /// Submits `roots` and everything enqueued on the context before, and
    /// closes the scope. The returned completion reports every index fault
    /// of the work enqueued while the scope was open. Does not wait.
    pub fn submit<'a>(
        mut self,
        roots: impl IntoIterator<Item = &'a crate::RocmTensor>,
    ) -> Result<crate::RocmCompletion, BackendFailure> {
        self.open = false;
        let context = self.context.clone();
        let submitted = context.submit_with(roots, |validation, stream| validation.finish(stream));
        if submitted.is_err() {
            let mut validation = context.validation();
            if validation.scope_open && validation.abandon(context.stream()).is_err() {
                drop(validation);
                context.fence();
            }
        }
        submitted
    }
}

impl Drop for RocmValidationScope {
    fn drop(&mut self) {
        if !self.open {
            return;
        }
        let mut validation = self.context.validation();
        if validation.abandon(self.context.stream()).is_err() {
            // The clear could not be enqueued, so the stream has failed;
            // nothing on it can complete successfully any more.
            drop(validation);
            self.context.fence();
        }
    }
}
