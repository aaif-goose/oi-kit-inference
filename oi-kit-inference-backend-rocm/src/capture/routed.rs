//! Reads of exact routed coordinates and selected units, and element
//! gathers by flat index.
//!
//! Flat indices arrive as host values; they are checked against the
//! source's element count before anything is enqueued, so the gathers and
//! scatters they drive cannot record index faults.

use oi_kit_inference_core::{
    capture::RoutedReadout, BackendFailure, TensorObservation, TensorObservationData,
};
use saferocm::{Array, DType};

use super::{flatten, invalid, native_failure, read_f32};
use crate::{into_failure, RocmContext, RocmTensor};

pub(crate) struct NativeRoutedReadout<'a>(pub &'a RocmContext);

/// `indices` uploaded as a one-dimensional index array, after checking that
/// each addresses one of `bound` elements.
pub(crate) fn native_indices(
    indices: &[u64],
    bound: usize,
    context: &RocmContext,
) -> Result<Array, BackendFailure> {
    if indices.iter().any(|&index| index >= bound as u64) {
        return Err(invalid("element index outside the native value"));
    }
    let upload = if bound <= i32::MAX as usize {
        let values: Vec<i32> = indices.iter().map(|&index| index as i32).collect();
        Array::from_slice(context.stream(), &[values.len()], &values)
    } else {
        let values: Vec<i64> = indices.iter().map(|&index| index as i64).collect();
        Array::from_slice(context.stream(), &[values.len()], &values)
    };
    upload.map_err(native_failure(context, "upload element indices"))
}

/// The elements of `tensor` at flat row-major `indices`, as a
/// one-dimensional array.
pub(crate) fn select_elements(
    tensor: &RocmTensor,
    indices: &[u64],
    context: &RocmContext,
) -> Result<Array, BackendFailure> {
    context.check_device(tensor.array()).map_err(into_failure)?;
    let flat = flatten(tensor.array(), context)?;
    let ids = native_indices(indices, flat.element_count(), context)?;
    flat.take(context.stream(), &ids, 0, None)
        .map_err(native_failure(context, "gather elements"))
}

impl RoutedReadout<RocmTensor> for NativeRoutedReadout<'_> {
    type Error = BackendFailure;

    fn ids(
        &self,
        tensor: &RocmTensor,
        indices: Option<&[u64]>,
    ) -> Result<Vec<u32>, BackendFailure> {
        let context = self.0;
        let values = match indices {
            Some(indices) => select_elements(tensor, indices, context)?,
            None => flatten(tensor.array(), context)?,
        };
        let read = |values: &Array| -> Result<Vec<i64>, BackendFailure> {
            let wide = values
                .cast(context.stream(), DType::I64)
                .map_err(native_failure(context, "convert routing indices"))?;
            RocmTensor::from_array(wide.clone())
                .and_then(|tensor| tensor.read::<i64>(&wide, context))
                .map_err(into_failure)
        };
        match values.dtype() {
            DType::I32 | DType::I64 | DType::U32 => read(&values)?
                .into_iter()
                .map(|id| u32::try_from(id).map_err(|_| invalid("routing index outside u32")))
                .collect(),
            _ => Err(invalid("wrong routing index dtype")),
        }
    }

    fn coefficients(
        &self,
        tensor: &RocmTensor,
        indices: &[u64],
    ) -> Result<Vec<f32>, BackendFailure> {
        read_f32(&select_elements(tensor, indices, self.0)?, self.0)
    }

    fn units(
        &self,
        tensor: &RocmTensor,
        row: usize,
        columns: &[u64],
    ) -> Result<TensorObservation, BackendFailure> {
        let context = self.0;
        if columns.is_empty() {
            return TensorObservation::new(vec![0], TensorObservationData::F32(vec![]))
                .map_err(|error| invalid(&error.to_string()));
        }
        let array = tensor.array();
        if array.rank() != 2 || row >= array.shape()[0] {
            return Err(invalid("unit row outside the routed values"));
        }
        let values = array
            .narrow(0, row, 1)
            .and_then(|values| values.squeeze(0))
            .map_err(native_failure(context, "select unit row"))?;
        let ids = native_indices(columns, values.element_count(), context)?;
        let selected = values
            .take(context.stream(), &ids, 0, None)
            .map_err(native_failure(context, "gather unit columns"))?;
        TensorObservation::new(
            vec![columns.len()],
            TensorObservationData::F32(read_f32(&selected, context)?),
        )
        .map_err(|error| invalid(&error.to_string()))
    }
}
