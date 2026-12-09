//! Decoding of leased parameter rows.
//!
//! ROCm reports no addressable row storage, so the runtime never admits a
//! row bank here and every model's embeddings stay whole parameters. The
//! decoder still decodes dense rows (concatenation and a cast on the
//! device) and refuses encoded rows with a typed failure.

use oi_kit_inference_core::{
    preparation::rows::{
        NativeRowLookupSupport, RowDecode, RowDecodeGeometry, RowDecodeRequest, RowEncoding,
        RowLookupWorkspace,
    },
    residency::{AddressableStorageCapabilities, NativeBankMechanisms, ParameterLoan},
    BackendFailure,
};
use oi_kit_inference_nn::{Tensor, TensorElementType};

use crate::{
    residency::{RocmParameterLoan, RocmWeightResidency, RocmWeightTransfer},
    RocmContext, RocmNeuralBackend, RocmTensor,
};

/// Row lookup facts of a ROCm placement: no addressable row storage.
#[derive(Clone, Copy, Debug, Default)]
pub struct RocmRowLookupSupport;

impl NativeRowLookupSupport for RocmRowLookupSupport {
    fn row_storage(&self) -> Option<AddressableStorageCapabilities> {
        None
    }

    fn row_workspace(
        &self,
        _: RowDecodeRequest<'_>,
    ) -> Result<Option<RowLookupWorkspace>, BackendFailure> {
        Ok(None)
    }
}

fn geometry_width(geometry: RowDecodeGeometry<'_>) -> Result<i32, BackendFailure> {
    if !matches!(
        geometry.output_type,
        TensorElementType::F32 | TensorElementType::F16 | TensorElementType::Bf16
    ) {
        return Err(BackendFailure::invalid_input(
            "row decoding requires a floating output dtype",
        ));
    }
    let width = geometry.dimensions;
    if width <= 0 {
        return Err(BackendFailure::invalid_input(
            "row decoding requires a positive width",
        ));
    }
    Ok(width)
}

/// Decoder for leased dense parameter rows.
#[derive(Debug)]
pub struct RocmRowDecoder {
    scale: Option<RocmTensor>,
}

impl RocmRowDecoder {
    /// A decoder retaining the prepared row scale, if any.
    pub fn new(
        scale: Option<(oi_kit_inference_checkpoint::recipe::RecipeDtype, RocmTensor)>,
    ) -> Result<Self, BackendFailure> {
        Ok(Self {
            scale: scale.map(|(_, value)| value),
        })
    }
}

impl RowDecode<RocmNeuralBackend, RocmWeightResidency> for RocmRowDecoder {
    type Error = BackendFailure;
    type Loan = RocmParameterLoan;

    fn begin_loan(
        transfer: RocmWeightTransfer,
        context: &RocmContext,
    ) -> Result<RocmParameterLoan, BackendFailure> {
        RocmWeightResidency::begin_loan(transfer, context)
    }

    /// The concatenated rows and their cast.
    fn workspace(
        &self,
        rows: u64,
        bytes: u64,
        geometry: RowDecodeGeometry<'_>,
    ) -> Result<u64, BackendFailure> {
        let width = geometry_width(geometry)? as u64;
        bytes
            .checked_add(width * 4)
            .and_then(|bytes| bytes.checked_mul(rows))
            .ok_or_else(|| BackendFailure::invalid_input("row decode workspace overflows"))
    }

    fn decode(
        &mut self,
        loan: &mut RocmParameterLoan,
        binding: &str,
        geometry: RowDecodeGeometry<'_>,
        context: &RocmContext,
    ) -> Result<RocmTensor, BackendFailure> {
        loan.check_context(context)?;
        let width = geometry_width(geometry)?;
        if !matches!(*geometry.encoding, RowEncoding::Dense) || self.scale.is_some() {
            return Err(BackendFailure::unsupported(
                "ROCm decodes only dense parameter rows",
            ));
        }
        let rows = loan.transfer().leases().len();
        let values = (0..rows)
            .map(|index| RocmWeightResidency::member(loan, index, binding))
            .collect::<Result<Vec<_>, _>>()?;
        let encoded = RocmTensor::concatenate(&values, 0, context).map_err(crate::into_failure)?;
        loan.retain(&encoded);
        if encoded.shape() != [rows as i32, width] {
            return Err(BackendFailure::invalid_input(
                "decoded rows differ from admitted geometry",
            ));
        }
        encoded
            .cast_float(geometry.output_type, context)
            .and_then(|value| value.compact(context))
            .map_err(crate::into_failure)
    }
}
