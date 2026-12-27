//! Prepared model inputs: token ids to the device, inspection of prepared
//! tensors, and copies of prepared tensors to another context.
//!
//! Token ids are uploaded through the pinned staging pool without waiting.
//! An id that does not fit the device's I32 index type is rejected before
//! anything is enqueued; an id beyond the vocabulary is an index fault of
//! the embedding lookup, reported by the validation scope of the
//! invocation that looks it up (see `transaction`).
//!
//! Host waits: `i32_values` and `bool_values` return host values. A copy
//! to a context on another device goes through the host and waits for the
//! read: peer-to-peer copies between cards are not verified yet.

use oi_kit_inference_core::{
    input::{InputTensorTransfer, PreparedInputInspector},
    BackendFailure, CapabilityError, InputTensorIdentity, PreparedInputError,
};
use oi_kit_inference_nn::Tensor;
use saferocm::{Array, DType};

use crate::{into_failure, RocmContext, RocmTensor};

/// Uploads `ids` as an I32 tensor of shape `[1, ids.len()]` on `context`.
/// Never waits beyond the staging pool's flow control.
pub fn upload_token_ids(ids: &[u32], context: &RocmContext) -> Result<RocmTensor, BackendFailure> {
    let _profile = crate::performance::Profile::begin();
    context.check_healthy()?;
    let values = ids
        .iter()
        .map(|&id| {
            i32::try_from(id).map_err(|_| {
                BackendFailure::invalid_input(format!("token id {id} exceeds the ROCm index range"))
                    .with_operation("upload token ids")
                    .with_model_state_preserved(true)
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let count = i32::try_from(values.len())
        .map_err(|_| BackendFailure::invalid_input("token span exceeds i32"))?;
    RocmTensor::from_i32_slice(&values, &[1, count], context).map_err(into_failure)
}

fn observation(error: impl std::fmt::Display) -> CapabilityError {
    CapabilityError::Observation(error.to_string())
}

/// Identity and host reads of prepared tensors, read on one context.
#[derive(Clone, Debug)]
pub struct RocmInputInspector(RocmContext);

impl RocmInputInspector {
    /// Inspects tensors by reading them on `context`.
    pub fn new(context: &RocmContext) -> Self {
        Self(context.clone())
    }
}

/// The neutral identity of a prepared tensor. Enqueues nothing.
pub(crate) fn identity(tensor: &RocmTensor) -> Result<InputTensorIdentity, PreparedInputError> {
    InputTensorIdentity::new(
        crate::capture::portable_dtype(tensor.dtype()),
        tensor.shape().iter().map(|&dim| dim as usize).collect(),
    )
}

impl PreparedInputInspector<RocmTensor> for RocmInputInspector {
    fn identity(&self, tensor: &RocmTensor) -> Result<InputTensorIdentity, PreparedInputError> {
        identity(tensor)
    }

    /// Reads integer values (waits: host values are returned).
    fn i32_values(&self, tensor: &RocmTensor) -> Result<Vec<i32>, CapabilityError> {
        let context = &self.0;
        let values = match tensor.dtype() {
            DType::I32 => tensor.clone(),
            DType::I8 | DType::I16 | DType::I64 | DType::U8 | DType::U16 | DType::U32 => tensor
                .cast_dtype(DType::I32, context)
                .map_err(observation)?,
            dtype => {
                return Err(observation(format!(
                    "expected integer metadata, got {dtype}"
                )))
            }
        };
        values.to_i32_vec(context).map_err(observation)
    }

    /// Reads Boolean values (waits: host values are returned).
    fn bool_values(&self, tensor: &RocmTensor) -> Result<Vec<bool>, CapabilityError> {
        if tensor.dtype() != DType::Bool {
            return Err(observation("expected Boolean metadata"));
        }
        let context = &self.0;
        let bytes = tensor
            .array()
            .cast(context.stream(), DType::U8)
            .map_err(|error| observation(context.failure(error, "read Boolean metadata")))?;
        Ok(tensor
            .read::<u8>(&bytes, context)
            .map_err(observation)?
            .into_iter()
            .map(|value| value != 0)
            .collect())
    }
}

/// Copies of prepared tensors from one source context to a destination.
#[derive(Clone, Debug)]
pub struct RocmPromptTransfer {
    source: RocmContext,
}

impl RocmPromptTransfer {
    /// Copies tensors produced on `source`.
    pub fn new(source: &RocmContext) -> Self {
        Self {
            source: source.clone(),
        }
    }
}

impl PreparedInputInspector<RocmTensor> for RocmPromptTransfer {
    fn identity(&self, value: &RocmTensor) -> Result<InputTensorIdentity, PreparedInputError> {
        RocmInputInspector::new(&self.source).identity(value)
    }

    fn i32_values(&self, value: &RocmTensor) -> Result<Vec<i32>, CapabilityError> {
        RocmInputInspector::new(&self.source).i32_values(value)
    }

    fn bool_values(&self, value: &RocmTensor) -> Result<Vec<bool>, CapabilityError> {
        RocmInputInspector::new(&self.source).bool_values(value)
    }
}

impl InputTensorTransfer for RocmPromptTransfer {
    type Tensor = RocmTensor;
    type Context = RocmContext;
    type Error = BackendFailure;

    /// A copy on one device stages nothing on the host; a copy between
    /// devices holds the payload in host memory once.
    fn host_staging_capacity(&self, payload_bytes: u64) -> Result<u64, BackendFailure> {
        Ok(payload_bytes)
    }

    /// Copies each value into a new allocation of the destination. On one
    /// device the copy is enqueued on the destination's stream, which
    /// `saferocm` orders after the value's pending writes; nothing waits.
    fn copy_input_tensors(
        &self,
        values: Vec<&RocmTensor>,
        context: &RocmContext,
        staging_capacity_bytes: u64,
    ) -> Result<Vec<RocmTensor>, BackendFailure> {
        self.source.check_healthy()?;
        context.check_healthy()?;
        let same_device = self.source.placement() == context.placement();
        for value in &values {
            self.source
                .check_device(value.array())
                .map_err(into_failure)?;
            let bytes = value.array().element_count() as u64 * value.dtype().size() as u64;
            if !same_device && self.host_staging_capacity(bytes)? > staging_capacity_bytes {
                return Err(BackendFailure::invalid_input(
                    "prepared input tensor exceeds its admitted copy mechanism",
                ));
            }
        }
        values
            .into_iter()
            .map(|value| {
                if same_device {
                    copy_on_device(value, context)
                } else {
                    copy_through_host(value, &self.source, context)
                }
            })
            .collect()
    }
}

fn copy_on_device(value: &RocmTensor, context: &RocmContext) -> Result<RocmTensor, BackendFailure> {
    let fail = |error| context.failure(error, "copy prepared input");
    let array = value.array();
    let mut copy = Array::empty_on(context.stream(), array.dtype(), array.shape()).map_err(fail)?;
    array.copy_into(context.stream(), &mut copy).map_err(fail)?;
    RocmTensor::from_array(copy).map_err(into_failure)
}

// host path: copies between devices are read to the host and uploaded.
fn copy_through_host(
    value: &RocmTensor,
    source: &RocmContext,
    context: &RocmContext,
) -> Result<RocmTensor, BackendFailure> {
    let array = value.array();
    let dense = copy_on_device(value, source)?;
    let bytes = dense
        .read::<u8>(&reinterpret_bytes(dense.array(), source)?, source)
        .map_err(into_failure)?;
    let upload = Array::from_bytes(context.stream(), array.dtype(), array.shape(), &bytes)
        .map_err(|error| context.failure(error, "upload prepared input"))?;
    RocmTensor::from_array(upload).map_err(into_failure)
}

fn reinterpret_bytes(array: &Array, context: &RocmContext) -> Result<Array, BackendFailure> {
    array
        .reshape(&[array.element_count()])
        .and_then(|flat| flat.reinterpret(DType::U8))
        .map_err(|error| context.failure(error, "view prepared input bytes"))
}

/// An independent copy of `value` on `context`: enqueued on one device,
/// read through the host between devices.
pub(crate) fn copy_tensor(
    value: &RocmTensor,
    context: &RocmContext,
) -> Result<RocmTensor, BackendFailure> {
    context.check_healthy()?;
    let ordinal = value.array().device().ordinal() as usize;
    if ordinal == context.placement().ordinal() {
        return copy_on_device(value, context);
    }
    let source = crate::cache::inspection_context(ordinal)?;
    copy_through_host(value, &source, context)
}
