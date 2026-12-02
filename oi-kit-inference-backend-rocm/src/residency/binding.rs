//! Parameter units, banks and local components bound to a ROCm context.
//!
//! Units are populated through the residency driver on the context's own
//! execution stream, so their consumers are ordered after the uploads
//! without waiting. A parameter loan keeps its leases and the values
//! derived from them until the consumer's work completed.
//!
//! Host waits, each where the contract establishes completion: a loan's
//! `finish` and `settle_local_values`.

use oi_kit_inference_core::{
    checkpoint_mechanisms::{
        bounded_quantization::BoundedQuantizationBackend,
        unit_binding::{
            LocalComponentBinding, NativeParameterUnitBinding, ParameterStorageBinding,
        },
        ExactParameterMaterializer,
    },
    residency::{
        parameter_binding::{physical_binding_bytes, WeightBinding},
        MemoryTier, NativeBankMechanisms, ParameterLoan,
    },
    BackendFailure,
};
use oi_kit_inference_nn::{Index, Tensor};

use super::{RocmWeightResidency, RocmWeightTransfer};
use crate::{
    settlement::{settle_roots, RocmSettlement},
    RocmContext, RocmNeuralBackend, RocmParameterReadError, RocmResidentParameters, RocmTensor,
    RocmUnitOperations, RocmUnitScope,
};

impl ParameterStorageBinding<RocmNeuralBackend> for RocmContext {
    type UnitOperations = RocmUnitOperations;
    type ImmutableParameters = RocmResidentParameters;
    type ResidencyMechanisms = RocmWeightResidency;
    type Parameters = RocmNeuralBackend;

    fn unit_quantizer(&self) -> Result<Box<dyn BoundedQuantizationBackend + '_>, BackendFailure> {
        RocmNeuralBackend::quantizer(self)
    }

    /// The bindings' payload in page-locked memory.
    fn unit_host_capacity(&self, bindings: &[WeightBinding]) -> Result<u64, BackendFailure> {
        physical_binding_bytes(bindings).map_err(BackendFailure::from_error)
    }

    /// Copies are written on this context's execution stream, so consumers
    /// on it are ordered after them without waiting.
    fn unit_residency_context(&self, _: bool) -> Result<RocmContext, BackendFailure> {
        self.check_healthy()?;
        Ok(self.clone())
    }

    fn retain_parameter(value: &RocmTensor) -> RocmTensor {
        value.clone()
    }

    fn unit_operations(&self) -> RocmUnitOperations {
        RocmUnitOperations::new(self)
    }
}

impl NativeParameterUnitBinding<RocmNeuralBackend> for RocmContext {
    type Scope = RocmUnitScope;
    type UnitError = BackendFailure;

    fn begin_unit_binding(&self) -> Result<RocmUnitScope, BackendFailure> {
        RocmUnitScope::begin(self)
    }

    fn unit_executor(&self) -> &RocmContext {
        self
    }

    fn resident_parameter_certificate(&self) -> Result<RocmResidentParameters, BackendFailure> {
        self.check_healthy()?;
        Ok(RocmResidentParameters)
    }
}

impl LocalComponentBinding<RocmNeuralBackend> for RocmContext {
    fn local_executor(&self) -> RocmContext {
        self.clone()
    }
}

impl oi_kit_inference_core::backend::LocalComponentStorage for RocmNeuralBackend {
    type CacheStorage = crate::RocmCacheStorage;

    /// Waits for the work producing `values` (the contract settles them).
    fn settle_local_values<'a>(
        values: impl Iterator<Item = &'a RocmTensor>,
    ) -> Result<(), BackendFailure> {
        settle_roots(values)
    }
}

/// Acquired bank rows and the values derived from them, retained until
/// the consumer's work on the loan's context completed.
pub struct RocmParameterLoan(RocmSettlement<(RocmWeightTransfer, Vec<RocmTensor>)>);

impl RocmParameterLoan {
    pub(crate) fn transfer(&self) -> &RocmWeightTransfer {
        &self.0.resources().0
    }

    pub(crate) fn check_context(&self, context: &RocmContext) -> Result<(), BackendFailure> {
        if !self.0.context.same_context(context) {
            return Err(BackendFailure::invalid_input(
                "parameter loan belongs to a different ROCm context",
            ));
        }
        context.check_healthy()
    }
}

impl ParameterLoan<RocmTensor, RocmContext> for RocmParameterLoan {
    type Error = BackendFailure;

    fn copy_binding(
        &mut self,
        name: &str,
        context: &RocmContext,
    ) -> Result<RocmTensor, BackendFailure> {
        self.check_context(context)?;
        let value = RocmWeightResidency::member(self, 0, name)?
            .compact(context)
            .map_err(crate::into_failure)?;
        self.retain(&value);
        Ok(value)
    }

    fn retain(&mut self, tensor: &RocmTensor) {
        self.0.resources_mut().1.push(tensor.clone());
    }

    /// Waits for `output` and everything enqueued before it on the loan's
    /// context (the contract settles the loan).
    fn finish(mut self, output: &RocmTensor) -> Result<(), BackendFailure> {
        self.retain(output);
        self.0.finish().map(drop)
    }
}

impl NativeBankMechanisms for RocmWeightResidency {
    type Backend = RocmNeuralBackend;
    type BankError = BackendFailure;
    type Loan = RocmParameterLoan;

    fn host_capacity_exhausted(error: &RocmParameterReadError) -> bool {
        matches!(
            error,
            RocmParameterReadError::Residency(
                oi_kit_inference_core::residency::ResidencyLedgerError::BudgetExhausted {
                    tier: MemoryTier::Host,
                    ..
                }
            )
        )
    }

    fn member(
        loan: &RocmParameterLoan,
        index: usize,
        name: &str,
    ) -> Result<RocmTensor, BackendFailure> {
        let lease = loan
            .transfer()
            .leases()
            .get(index)
            .ok_or_else(|| BackendFailure::invalid_input("missing parameter bank lease"))?;
        lease
            .device_value(name)
            .cloned()
            .map_err(RocmParameterReadError::into_failure)
    }

    fn replacement(
        value: &RocmTensor,
        row: usize,
        context: &RocmContext,
    ) -> Result<RocmTensor, BackendFailure> {
        let row = i32::try_from(row).map_err(BackendFailure::from_error)?;
        let end = row
            .checked_add(1)
            .ok_or_else(|| BackendFailure::invalid_input("parameter bank row exceeds i32"))?;
        value
            .index(&[Index::Range(row, end)], context)
            .map_err(crate::into_failure)
    }

    fn concatenate(
        values: &[RocmTensor],
        context: &RocmContext,
    ) -> Result<RocmTensor, BackendFailure> {
        RocmTensor::concatenate(values, 0, context).map_err(crate::into_failure)
    }

    fn begin_loan(
        transfer: RocmWeightTransfer,
        context: &RocmContext,
    ) -> Result<RocmParameterLoan, BackendFailure> {
        context.check_healthy()?;
        use oi_kit_inference_core::residency::ResidencyTransferOrdering;
        transfer.order_after(context)?;
        Ok(RocmParameterLoan(RocmSettlement::new(
            context,
            (transfer, Vec::new()),
        )))
    }

    fn assemble_members(
        values: Vec<RocmTensor>,
        context: &RocmContext,
    ) -> Result<RocmTensor, BackendFailure> {
        Self::concatenate(&values, context)
    }
}
