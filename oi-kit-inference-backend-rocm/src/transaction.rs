//! Submission scopes of text invocations and transactions.
//!
//! A [`RocmTextScope`] owns the validation scope of its context for the
//! whole invocation, so index faults of the invocation's work (an invalid
//! token id in an embedding lookup, a bad cache index) belong to it: they
//! fail its completion, its token validation or its settlement, and they
//! are discarded with the work when the invocation is abandoned, which is
//! how a rolled-back step never fails a later submission.
//!
//! The resource root and the submission lease are released only after the
//! invocation's work completed: the lease through the device's deferred
//! queue (it is `Send`, and resolving it only stores an atomic), the root
//! through this thread's retirement list (it is not `Send`). A failed
//! completion keeps both, so the session stays busy and fenced.
//!
//! Host waits, each where the contract establishes completion:
//! `validate_tokens` (settles token validation), `settle` (a synchronous
//! state transaction) and a `finish` that returns an error (the caller has
//! no completion to wait on, and the session must be idle when the error
//! reaches it). A successful `finish` and `abandon` never wait.

use std::{any::Any, rc::Rc};

use oi_kit_inference_core::{
    backend::{TextSubmissionScope, TextTransactionError, TextTransactionMechanisms},
    session_authority::{SessionAuthorityError, SessionRetirement},
    BackendFailure, BackendFailureKind, Completion, Submission, SubmissionLease,
};

use crate::{
    into_failure, retirement, RocmCompletion, RocmContext, RocmTensor, RocmValidationScope,
};

/// Keeps a submission lease unresolved until it is dropped.
pub(crate) struct LeaseGuard(#[allow(dead_code)] pub(crate) SubmissionLease);

/// The completion of one text invocation, reporting the neutral failure.
#[derive(Debug)]
pub struct RocmSessionCompletion(RocmCompletion);

impl RocmSessionCompletion {
    /// The underlying completion.
    pub fn completion(&self) -> &RocmCompletion {
        &self.0
    }
}

impl From<RocmCompletion> for RocmSessionCompletion {
    fn from(completion: RocmCompletion) -> Self {
        Self(completion)
    }
}

impl Completion for RocmSessionCompletion {
    type Error = BackendFailure;

    fn is_complete(&self) -> Result<bool, BackendFailure> {
        self.0.is_complete().map_err(into_failure)
    }

    fn wait(&self) -> Result<(), BackendFailure> {
        self.0.wait().map_err(into_failure)
    }

    fn resources_releasable(&self) -> bool {
        self.0.resources_releasable()
    }
}

/// Submission authority, resource root and index validation of one text
/// invocation on one context.
pub struct RocmTextScope {
    context: RocmContext,
    lease: Option<SubmissionLease>,
    validation: Option<RocmValidationScope>,
}

impl std::fmt::Debug for RocmTextScope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RocmTextScope")
            .field("context", &self.context)
            .field("validating", &self.validation.is_some())
            .finish()
    }
}

impl RocmTextScope {
    /// Opens the scope of one invocation holding `lease`, after releasing
    /// what earlier invocations retired.
    pub fn begin(context: &RocmContext, lease: SubmissionLease) -> Result<Self, BackendFailure> {
        context.refresh_native_session()?;
        Ok(Self {
            validation: Some(context.begin_validation()?),
            context: context.clone(),
            lease: Some(lease),
        })
    }

    /// The context the invocation runs on.
    pub fn context(&self) -> &RocmContext {
        &self.context
    }

    /// Submits the work enqueued so far together with `roots`, closing the
    /// validation scope; the completion reports the scope's faults.
    fn submit(&mut self, roots: &[&RocmTensor]) -> Result<RocmCompletion, BackendFailure> {
        match self.validation.take() {
            Some(validation) => validation.submit(roots.iter().copied()),
            None => self.context.submit(roots.iter().copied()),
        }
    }

    /// Discards the invocation's index faults and waits for the work
    /// enqueued so far, so that lease and root are released before the
    /// caller sees the error: the caller has no completion to wait on. A
    /// failed stream keeps both, as with any failed completion.
    fn settle_failed(mut self, root: Rc<dyn Any>) {
        drop(self.validation.take());
        let tail = self.context.stream().completion();
        let _ = tail.wait();
        self.retain(root, &tail);
    }

    /// Releases the lease and the root once `completion` is releasable.
    fn retain(mut self, root: Rc<dyn Any>, completion: &saferocm::Completion) {
        if let Some(lease) = self.lease.take() {
            self.context
                .device()
                .retain_until(completion, LeaseGuard(lease));
        }
        retirement::after(completion.clone(), root);
    }
}

impl Drop for RocmTextScope {
    /// A scope dropped without `abandon`, `finish` or `settle` keeps its
    /// lease until the work enqueued so far completed.
    fn drop(&mut self) {
        drop(self.validation.take());
        if let Some(lease) = self.lease.take() {
            self.context
                .device()
                .retain_until(&self.context.stream().completion(), LeaseGuard(lease));
        }
    }
}

impl TextSubmissionScope<RocmTensor, BackendFailure> for RocmTextScope {
    type Completion = RocmSessionCompletion;

    /// Discards the invocation's index faults and keeps the root and lease
    /// until the work enqueued so far completed. Never waits.
    fn abandon(mut self, root: Rc<dyn Any>) {
        drop(self.validation.take());
        let tail = self.context.stream().completion();
        self.retain(root, &tail);
    }

    /// Submits the output and everything enqueued before it. Never waits,
    /// except when it returns an error: then it waits for the work enqueued
    /// so far.
    fn finish(
        mut self,
        root: Rc<dyn Any>,
        output: Result<RocmTensor, BackendFailure>,
    ) -> Result<Submission<RocmTensor, RocmSessionCompletion>, BackendFailure> {
        let output = match output {
            Ok(output) => output,
            Err(error) => {
                self.settle_failed(root);
                return Err(error);
            }
        };
        let completion = match self.submit(&[&output]) {
            Ok(completion) => completion,
            Err(error) => {
                self.settle_failed(root);
                return Err(error);
            }
        };
        self.retain(root, completion.native());
        Ok(Submission {
            output,
            completion: completion.into(),
        })
    }

    /// Waits for the work enqueued so far and reports the index faults it
    /// recorded; later work is validated by a new scope.
    fn validate_tokens(&mut self) -> Result<(), BackendFailure> {
        let completion = self.submit(&[])?;
        self.validation = Some(self.context.begin_validation()?);
        completion.wait().map_err(into_failure)
    }

    /// Waits for the invocation's work and reports the operation's error,
    /// else the work's failure, else the value.
    fn settle<T>(
        mut self,
        root: Rc<dyn Any>,
        result: Result<T, BackendFailure>,
    ) -> Result<T, BackendFailure> {
        let completion = match self.submit(&[]) {
            Ok(completion) => completion,
            Err(error) => {
                self.abandon(root);
                return Err(result.err().unwrap_or(error));
            }
        };
        let settled = completion.wait().map_err(into_failure);
        self.retain(root, completion.native());
        let value = result?;
        settled.map(|()| value)
    }
}

impl SessionRetirement for RocmContext {
    type Error = BackendFailure;

    /// Releases retired owners whose work completed. Never waits.
    fn refresh_native_session(&self) -> Result<(), BackendFailure> {
        retirement::reclaim();
        self.device().poll_retired();
        self.check_healthy()
    }

    fn native_session_fenced(&self) -> bool {
        self.fenced()
    }

    fn submission_authority_error(error: SessionAuthorityError) -> BackendFailure {
        error.into()
    }
}

impl TextTransactionMechanisms for RocmContext {
    type Scores = RocmTensor;
    type Scope<'a> = RocmTextScope;

    fn open_transaction(&self, lease: SubmissionLease) -> Result<RocmTextScope, BackendFailure> {
        RocmTextScope::begin(self, lease)
    }

    fn transaction_error(error: TextTransactionError) -> BackendFailure {
        let kind = match error {
            TextTransactionError::Busy => BackendFailureKind::Busy,
            TextTransactionError::AbsentAuthority => BackendFailureKind::InvalidSession,
        };
        BackendFailure::new(kind, error)
    }
}
