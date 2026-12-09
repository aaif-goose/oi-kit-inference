//! Consumers of resident and bounded parameter units.
//!
//! A bounded unit's lease holds the residency transfer that acquired its
//! weights and, once the consumer's work is submitted, that work's
//! completion. The transfer (and with it the pin on the copies) is released
//! only after the consumer completed, also when the lease is dropped early.
//!
//! Host waits, each where the contract establishes completion: `retire`
//! (retires one consumer), `finish_output` (settles the exported output),
//! a preparation scope's `finish`, and a reclamation after this thread
//! dropped a lease whose consumer was never submitted (an aborted forward),
//! which waits for that lease's context so the unit is unpinned before the
//! next forward evicts it.

use std::cell::RefCell;

use oi_kit_inference_core::{
    checkpoint_mechanisms::unit_binding::{ComponentPreparationScope, ImmutableUnitStorage},
    residency::{
        NativeBoundedUnits, NativeResidentUnits, ResidencyTransferOrdering, UnitRetirement,
    },
    resources::ResourceIdentity,
    BackendFailure, Completion,
};
use oi_kit_inference_nn::Tensor;

use super::RocmWeightTransfer;
use crate::{into_failure, retirement, RocmCompletion, RocmContext, RocmNeuralBackend, RocmTensor};

/// Unit transfer, submission and retirement on one execution context.
#[derive(Clone, Debug)]
pub struct RocmUnitOperations(RocmContext);

impl RocmUnitOperations {
    /// Unit operations whose retirement progresses `context`'s device.
    pub fn new(context: &RocmContext) -> Self {
        Self(context.clone())
    }

    fn reclaim_now(&self) {
        let dropped = DROPPED_UNSUBMITTED
            .try_with(|dropped| std::mem::take(&mut *dropped.borrow_mut()))
            .unwrap_or_default();
        for tail in dropped {
            // A failure keeps the transfer retained and fences the context.
            let _ = tail.wait();
        }
        retirement::reclaim();
        self.0.device().poll_retired();
    }
}

/// One populated unit, its weights' transfer and its consumer's
/// completion.
pub struct RocmUnitLease<U> {
    unit: Box<U>,
    transfer: Option<RocmWeightTransfer>,
    context: RocmContext,
    completion: Option<RocmCompletion>,
}

impl<U> RocmUnitLease<U> {
    fn transfer(&self) -> Result<&RocmWeightTransfer, BackendFailure> {
        self.transfer.as_ref().ok_or_else(|| {
            BackendFailure::invalid_input("parameter unit lease was already retired")
        })
    }
}

impl<U> std::ops::Deref for RocmUnitLease<U> {
    type Target = U;
    fn deref(&self) -> &U {
        &self.unit
    }
}

impl<U> std::ops::DerefMut for RocmUnitLease<U> {
    fn deref_mut(&mut self) -> &mut U {
        &mut self.unit
    }
}

thread_local! {
    /// Context tails of leases this thread dropped before their consumer
    /// was submitted; the next reclamation on this thread waits for them.
    static DROPPED_UNSUBMITTED: RefCell<Vec<saferocm::Completion>> =
        const { RefCell::new(Vec::new()) };
}

impl<U> Drop for RocmUnitLease<U> {
    fn drop(&mut self) {
        let Some(transfer) = self.transfer.take() else {
            return;
        };
        match &self.completion {
            Some(completion) => retirement::after(completion.native().clone(), transfer),
            // Kernels reading the weights may be enqueued without a submit
            // (an aborted or failed consumer), and the context is ordered
            // after the uploads, so its tail covers both.
            None => {
                let tail = self.context.stream().completion();
                let _ =
                    DROPPED_UNSUBMITTED.try_with(|dropped| dropped.borrow_mut().push(tail.clone()));
                retirement::after(tail, transfer);
            }
        }
    }
}

impl UnitRetirement for RocmUnitOperations {
    type Error = BackendFailure;
    type RetainedResource<T: 'static> = Box<T>;

    /// Device buffers outlive their recorded uses by construction, so owned
    /// resources need no further retention.
    fn retain_resource<T: 'static>(resource: T) -> Box<T> {
        Box::new(resource)
    }
}

impl NativeBoundedUnits for RocmUnitOperations {
    type Tensor = RocmTensor;
    type Context = RocmContext;
    type Parameters = RocmNeuralBackend;
    type Lease<U: 'static> = RocmUnitLease<U>;
    type Transfer = RocmWeightTransfer;

    fn reclaim(&mut self, _: bool) {
        self.reclaim_now();
    }

    fn reclaim_retired(&mut self) {
        self.reclaim_now();
    }

    fn token_width(&self, input: &RocmTensor) -> usize {
        input.shape().get(1).copied().unwrap_or_default() as usize
    }

    /// Never waits.
    fn is_complete<U: 'static>(&self, lease: &RocmUnitLease<U>) -> Result<bool, BackendFailure> {
        let Some(completion) = &lease.completion else {
            return Ok(false);
        };
        if !completion.is_complete().map_err(into_failure)? {
            return Ok(false);
        }
        lease.transfer()?.is_complete().map_err(Into::into)
    }

    /// Waits for the consumer (the contract retires it), then releases the
    /// transfer.
    fn retire<U: 'static>(&mut self, mut lease: RocmUnitLease<U>) -> Result<(), BackendFailure> {
        if let Some(completion) = &lease.completion {
            completion.wait().map_err(into_failure)?;
        }
        let transfer = lease.transfer.take();
        if let Some(transfer) = &transfer {
            transfer.wait()?;
        }
        drop(transfer);
        Ok(())
    }

    /// Orders `context` after the weights' uploads on the device.
    fn bind_lease<U: 'static>(
        &mut self,
        unit: U,
        transfer: RocmWeightTransfer,
        context: &RocmContext,
    ) -> Result<RocmUnitLease<U>, BackendFailure> {
        transfer.order_after(context)?;
        Ok(RocmUnitLease {
            unit: Box::new(unit),
            transfer: Some(transfer),
            context: context.clone(),
            completion: None,
        })
    }

    fn unit_weights<U: 'static>(
        lease: &mut RocmUnitLease<U>,
    ) -> Result<Vec<(String, RocmTensor)>, BackendFailure> {
        lease.transfer()?.unit_weights(0).map_err(Into::into)
    }

    /// Attaches the completion of the consumer's work. Never waits.
    fn submit<'a, U: 'static>(
        &mut self,
        lease: &mut RocmUnitLease<U>,
        roots: impl Iterator<Item = &'a RocmTensor>,
    ) -> Result<(), BackendFailure> {
        lease.completion = Some(lease.context.submit(roots)?);
        Ok(())
    }

    fn submit_inspection<U: 'static>(
        &mut self,
        lease: &mut RocmUnitLease<U>,
        context: &RocmContext,
    ) -> Result<(), BackendFailure> {
        lease.completion = Some(context.submit(std::iter::empty())?);
        Ok(())
    }

    /// Waits for `output` (the contract settles it).
    fn finish_output(
        &mut self,
        output: &RocmTensor,
        context: &RocmContext,
    ) -> Result<(), BackendFailure> {
        context.submit([output])?.wait().map_err(into_failure)
    }
}

impl NativeResidentUnits<RocmNeuralBackend, RocmWeightTransfer> for RocmUnitOperations {
    type Module<U: 'static> = Box<U>;
    type Parameters = RocmNeuralBackend;

    fn order_resident_transfer(
        transfer: &RocmWeightTransfer,
        context: &RocmContext,
    ) -> Result<usize, BackendFailure> {
        transfer.order_after(context)?;
        Ok(transfer.leases().len())
    }

    fn resident_weights(
        transfer: &RocmWeightTransfer,
        ordinal: usize,
    ) -> Result<Vec<(String, RocmTensor)>, BackendFailure> {
        transfer.unit_weights(ordinal).map_err(Into::into)
    }

    fn retain_unit<U: 'static>(unit: U) -> Box<U> {
        Box::new(unit)
    }
}

/// Certificate of parameters kept resident on their execution context.
#[derive(Clone, Copy, Debug, Default)]
pub struct RocmResidentParameters;

impl ImmutableUnitStorage<RocmContext> for RocmResidentParameters {
    fn identity(&self, _: &RocmContext) -> Option<&ResourceIdentity> {
        None
    }
}

/// Retirement of one component or unit preparation on a context.
#[derive(Debug)]
pub struct RocmUnitScope(RocmContext);

impl RocmUnitScope {
    /// Opens a preparation scope on `context`.
    pub fn begin(context: &RocmContext) -> Result<Self, BackendFailure> {
        context.check_healthy()?;
        Ok(Self(context.clone()))
    }
}

impl ComponentPreparationScope for RocmUnitScope {
    /// Waits for the preparation's work (the contract settles it), then
    /// returns the preparation's own result.
    fn finish<T, E>(self, result: Result<T, E>) -> Result<T, E>
    where
        E: From<BackendFailure>,
    {
        self.0
            .submit(std::iter::empty())
            .and_then(|completion| completion.wait().map_err(into_failure))
            .map_err(E::from)?;
        result
    }
}
