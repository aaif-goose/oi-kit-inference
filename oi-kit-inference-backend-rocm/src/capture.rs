//! Bounded capture of native activations and the memory reports of a ROCm
//! placement.
//!
//! A [`RocmCapture`] borrows one context for one observer call. Region
//! selection is a strided view of the borrowed source; the selected values
//! are copied and converted on the device, and only the selected (or, for
//! score transforms, the one admitted score row) values are read back,
//! because `CaptureBackend::transform` returns host records. That read is
//! the only host wait of a capture; it waits for the work that produces the
//! source, on this context's stream. No native handle survives the call:
//! temporaries return to the allocator once their reads complete.
//!
//! Statistics (summaries, histograms) and score ranking run on the host
//! over the read values with the shared host transforms, so they are
//! computed exactly as on every other backend from the same F32 values.

pub(crate) mod routed;

use std::num::NonZeroU64;

use oi_kit_inference_core::{
    capability::{
        NativeExecutionMemory, NativePlacementMemory, NativeWorkspaceEstimate, ParameterMemoryFacts,
    },
    capture::{
        add,
        host::{estimate_host_transform, transform_f32, transform_scores},
        mul, CaptureBackend, CaptureCapabilities, CaptureError, CapturePayload, CaptureSelection,
        CaptureTokenDomain, CaptureTransform, CaptureTransformKind, CaptureUsage, CaptureWorkspace,
        CaptureWorkspaceModel, ResolvedCaptureSlice, RoutedCaptureWorkspace, RoutedUnitCapture,
        RoutedUnitCaptureSource, RoutedUnitGeometry,
    },
    checkpoint::TensorDtype,
    BackendFailure, BackendFailureKind, TensorObservation, TensorObservationData,
};
use saferocm::{Array, DType};

use crate::{into_failure, RocmContext, RocmTensor};

/// Logical storage of the capture mechanisms, per element of the source,
/// the selection and the transform's temporary.
///
/// - Source: the borrowed source stays alive until the read of its
///   selection completes (at most 8 bytes per element).
/// - Selection: a contiguous copy in the source dtype plus its conversion
///   to the payload dtype (F32, I64, U64 or Bool; at most 8 + 8 bytes).
/// - Temporary: the preview prefix or the F32 score row (at most 16).
const CAPTURE_WORKSPACE: CaptureWorkspaceModel = CaptureWorkspaceModel {
    max_index: i32::MAX as u64,
    // Statistics run on the host over the read values; this only sizes the
    // shared estimator's per-chunk host allowance.
    reduction_chunk: NonZeroU64::new(8192).unwrap(),
    source_bytes_per_element: 8,
    selected_bytes_per_element: 16,
    workspace_base_bytes: 4096,
    workspace_bytes_per_element: 16,
    routed: Some(RoutedCaptureWorkspace {
        base_bytes: 4096,
        // Contiguous copy of the coordinate tensors and the F32 conversion
        // of gathered values.
        source_bytes_per_element: 16,
        // Uploaded flat index, gathered coordinate and coefficient, and
        // their F32 or I32 conversions.
        bytes_per_route: 64,
    }),
};

/// Host bytes of the raw staging copy a host read makes before the typed
/// values, per element read (elements are at most 8 bytes).
const READ_COPY_BYTES: u64 = 8;

impl CaptureWorkspace for RocmContext {
    fn capture_workspace() -> CaptureWorkspaceModel {
        CAPTURE_WORKSPACE
    }

    fn estimate_capture(
        source: &[u64],
        selection: &CaptureSelection,
        slice: &ResolvedCaptureSlice,
    ) -> Result<CaptureUsage, CaptureError> {
        estimate_local_capture(source, selection, slice)
    }
}

/// The ordinary local capture estimate: the shared workspace model, the
/// host staging of the shared host transforms, and the raw copy of every
/// element read back.
pub(crate) fn estimate_local_capture(
    source: &[u64],
    selection: &CaptureSelection,
    slice: &ResolvedCaptureSlice,
) -> Result<CaptureUsage, CaptureError> {
    let mut usage = estimate_host_transform(CAPTURE_WORKSPACE, source, selection, slice)?;
    let read = match &selection.transform {
        CaptureTransform::TopCandidates { .. } | CaptureTransform::TokenScores { .. } => {
            source.last().copied().unwrap_or(0)
        }
        CaptureTransform::Preview { max_elements } => {
            oi_kit_inference_core::capture::elements(&slice.shape)?.min(*max_elements)
        }
        _ => oi_kit_inference_core::capture::elements(&slice.shape)?,
    };
    usage.host_bytes = add(usage.host_bytes, mul(read, READ_COPY_BYTES)?)?;
    Ok(usage)
}

/// Transforms the ROCm collector provides.
pub fn capabilities() -> CaptureCapabilities {
    use CaptureTransformKind::*;
    CaptureCapabilities {
        transformations: vec![
            Preview,
            Slice,
            FullTensor,
            Summary,
            Histogram,
            TopCandidates,
            TokenScores,
            RoutedUnits,
        ],
        max_histogram_bins: 128,
        physical_native_limit: false,
        conditions: vec![
            "selections are copied on the device; only selected values or the admitted score row are read to the host, after reservation".into(),
            "a transform waits for the work producing its source on the context's stream; no native handle survives the observer call".into(),
            "statistics and candidate ranking use the shared host transforms over F32 values".into(),
            "logical capture storage is bounded; allocator size classes and inference allocations are excluded".into(),
        ],
    }
}

/// Local capture and activation intervention on one ROCm context, for one
/// observer call. Capture transforms read selected values to the host;
/// intervention primitives only enqueue device work.
pub struct RocmCapture<'a> {
    pub(crate) context: &'a RocmContext,
    domain: Option<CaptureTokenDomain<'a>>,
}

impl<'a> RocmCapture<'a> {
    /// A collector on `context`; `domain` is the sampler's token domain for
    /// candidate membership, when known.
    pub fn new(context: &'a RocmContext, domain: Option<CaptureTokenDomain<'a>>) -> Self {
        Self { context, domain }
    }

    /// The context the collector enqueues on.
    pub fn context(&self) -> &'a RocmContext {
        self.context
    }
}

/// A capture or intervention argument error, keeping the capture error as
/// the failure's source.
pub(crate) fn capture_failure(error: CaptureError) -> BackendFailure {
    let kind = match &error {
        CaptureError::Unsupported(_) => BackendFailureKind::Unsupported,
        _ => BackendFailureKind::InvalidInput,
    };
    BackendFailure::new(kind, error).with_model_state_preserved(true)
}

pub(crate) fn invalid(detail: &str) -> BackendFailure {
    capture_failure(CaptureError::Invalid(detail.into()))
}

/// A native failure of `operation`, fencing the context when the stream may
/// be in an unknown state.
pub(crate) fn native_failure<'a>(
    context: &'a RocmContext,
    operation: &'static str,
) -> impl Fn(saferocm::Error) -> BackendFailure + 'a {
    move |error| context.failure(error, operation)
}

pub(crate) fn portable_dtype(dtype: DType) -> TensorDtype {
    match dtype {
        DType::F32 => TensorDtype::F32,
        DType::F16 => TensorDtype::F16,
        DType::BF16 => TensorDtype::Bf16,
        DType::F64 => TensorDtype::F64,
        DType::I8 => TensorDtype::I8,
        DType::I16 => TensorDtype::I16,
        DType::I32 => TensorDtype::I32,
        DType::I64 => TensorDtype::I64,
        DType::U8 => TensorDtype::U8,
        DType::U16 => TensorDtype::U16,
        DType::U32 => TensorDtype::U32,
        DType::U64 => TensorDtype::U64,
        DType::Bool => TensorDtype::Bool,
    }
}

/// The positive-stride region of `array` as a view; enqueues nothing.
pub(crate) fn select(
    array: &Array,
    slice: &ResolvedCaptureSlice,
    context: &RocmContext,
) -> Result<Array, BackendFailure> {
    let rank = array.rank();
    if [&slice.starts, &slice.ends, &slice.strides, &slice.shape]
        .iter()
        .any(|values| values.len() != rank)
    {
        return Err(invalid("capture slice rank differs from the source"));
    }
    let index = |value: u64| {
        usize::try_from(value).map_err(|_| invalid("capture slice exceeds the address space"))
    };
    let mut view = array.clone();
    for axis in 0..rank {
        view = view
            .slice(
                axis,
                index(slice.starts[axis])?,
                index(slice.ends[axis])?,
                index(slice.strides[axis])?,
            )
            .map_err(native_failure(context, "select capture region"))?;
    }
    if view
        .shape()
        .iter()
        .map(|&n| n as u64)
        .ne(slice.shape.iter().copied())
    {
        return Err(invalid("capture slice extents differ from its bounds"));
    }
    Ok(view)
}

/// Host values of `array` in row-major order, converted on the device to
/// the observation's representation: floats to F32, signed integers to I64,
/// unsigned integers to U64. Waits for the work producing `array`.
pub(crate) fn observe(
    array: &Array,
    context: &RocmContext,
) -> Result<TensorObservationData, BackendFailure> {
    let read = |array: &Array| -> Result<RocmTensor, BackendFailure> {
        RocmTensor::from_array(array.clone()).map_err(into_failure)
    };
    let convert = |dtype: DType| {
        array
            .cast(context.stream(), dtype)
            .map_err(native_failure(context, "convert capture values"))
    };
    Ok(match array.dtype() {
        DType::Bool => {
            let bytes = array
                .contiguous(context.stream())
                .and_then(|values| values.reinterpret(DType::U8))
                .map_err(native_failure(context, "read capture values"))?;
            TensorObservationData::Bool(
                read(&bytes)?
                    .read::<u8>(&bytes, context)
                    .map_err(into_failure)?
                    .into_iter()
                    .map(|value| value != 0)
                    .collect(),
            )
        }
        DType::U8 | DType::U16 | DType::U32 | DType::U64 => {
            let values = convert(DType::U64)?;
            TensorObservationData::U64(
                read(&values)?
                    .read::<u64>(&values, context)
                    .map_err(into_failure)?,
            )
        }
        DType::I8 | DType::I16 | DType::I32 | DType::I64 => {
            let values = convert(DType::I64)?;
            TensorObservationData::I64(
                read(&values)?
                    .read::<i64>(&values, context)
                    .map_err(into_failure)?,
            )
        }
        DType::F32 | DType::F16 | DType::BF16 | DType::F64 => {
            TensorObservationData::F32(read_f32(array, context)?)
        }
    })
}

/// Host F32 values of a floating `array`; waits for the work producing it.
pub(crate) fn read_f32(array: &Array, context: &RocmContext) -> Result<Vec<f32>, BackendFailure> {
    let values = array
        .cast(context.stream(), DType::F32)
        .map_err(native_failure(context, "convert capture values"))?;
    RocmTensor::from_array(values.clone())
        .and_then(|tensor| tensor.read::<f32>(&values, context))
        .map_err(into_failure)
}

/// The array flattened to one axis; copies only when the layout cannot be
/// viewed as one axis.
pub(crate) fn flatten(array: &Array, context: &RocmContext) -> Result<Array, BackendFailure> {
    let count = array.element_count();
    match array.reshape(&[count]) {
        Ok(view) => Ok(view),
        Err(_) => array
            .contiguous(context.stream())
            .and_then(|copy| copy.reshape(&[count]))
            .map_err(native_failure(context, "flatten capture values")),
    }
}

impl RocmCapture<'_> {
    fn score_row(&self, tensor: &RocmTensor, row: Option<u64>) -> Result<Vec<f32>, BackendFailure> {
        let array = tensor.array();
        let vocabulary = array
            .shape()
            .last()
            .copied()
            .filter(|&width| width != 0)
            .ok_or_else(|| invalid("expected logits with a vocabulary axis"))?;
        let rows = array.element_count() / vocabulary;
        let row = row
            .and_then(|row| usize::try_from(row).ok())
            .filter(|&row| row < rows)
            .ok_or_else(|| invalid("no admitted score row"))?;
        // Narrow every leading axis to the row's coordinate, so at most the
        // row itself is copied.
        let mut view = array.clone();
        let mut rest = row;
        for axis in (0..array.rank() - 1).rev() {
            let extent = array.shape()[axis];
            view = view
                .narrow(axis, rest % extent, 1)
                .map_err(native_failure(self.context, "select score row"))?;
            rest /= extent;
        }
        read_f32(&flatten(&view, self.context)?, self.context)
    }
}

impl CaptureBackend for RocmCapture<'_> {
    type Tensor = RocmTensor;
    type Error = BackendFailure;

    fn estimate_routed_units(
        &self,
        shape: &[u64],
        selection: &CaptureSelection,
        slice: &ResolvedCaptureSlice,
    ) -> Result<CaptureUsage, CaptureError> {
        CAPTURE_WORKSPACE.estimate(shape, selection, slice)
    }

    fn capture_routed_units(
        &mut self,
        source: &RoutedUnitCaptureSource<'_, RocmTensor>,
        geometry: RoutedUnitGeometry,
        slice: &ResolvedCaptureSlice,
    ) -> Option<Result<RoutedUnitCapture, BackendFailure>> {
        Some(oi_kit_inference_core::capture::capture_routed_units(
            &routed::NativeRoutedReadout(self.context),
            source,
            geometry,
            slice,
            None,
        ))
    }

    fn shape(&self, tensor: &RocmTensor) -> Result<Vec<u64>, BackendFailure> {
        Ok(oi_kit_inference_nn::Tensor::shape(tensor)
            .iter()
            .map(|&n| n as u64)
            .collect())
    }

    fn source_dtype(&self, tensor: &RocmTensor) -> Option<TensorDtype> {
        if tensor.is_packed() {
            return Some(TensorDtype::F32);
        }
        Some(portable_dtype(tensor.array().dtype()))
    }

    fn estimate(
        &self,
        tensor: &RocmTensor,
        selection: &CaptureSelection,
        slice: &ResolvedCaptureSlice,
    ) -> Result<CaptureUsage, CaptureError> {
        let shape = self
            .shape(tensor)
            .map_err(|error| CaptureError::Invalid(error.to_string()))?;
        estimate_local_capture(&shape, selection, slice)
    }

    fn transform(
        &mut self,
        tensor: &RocmTensor,
        selection: &CaptureSelection,
        slice: &ResolvedCaptureSlice,
        score_row: Option<u64>,
    ) -> Result<CapturePayload, BackendFailure> {
        let tensor = &*tensor.logical(self.context).map_err(into_failure)?;
        self.context
            .check_device(tensor.array())
            .map_err(into_failure)?;
        match &selection.transform {
            CaptureTransform::TopCandidates { .. } | CaptureTransform::TokenScores { .. } => {
                let row = self.score_row(tensor, score_row)?;
                transform_scores(&row, &selection.transform, self.domain).map_err(capture_failure)
            }
            CaptureTransform::Summary | CaptureTransform::Histogram { .. } => {
                let selected = select(tensor.array(), slice, self.context)?;
                let values = read_f32(&selected, self.context)?;
                transform_f32(values, &slice.shape, &selection.transform).map_err(capture_failure)
            }
            CaptureTransform::Preview { max_elements } => {
                let selected = select(tensor.array(), slice, self.context)?;
                let count = selected
                    .element_count()
                    .min(usize::try_from(*max_elements).unwrap_or(usize::MAX));
                let prefix = flatten(&selected, self.context)?
                    .narrow(0, 0, count)
                    .map_err(native_failure(self.context, "select capture preview"))?;
                TensorObservation::new(vec![count], observe(&prefix, self.context)?)
                    .map(CapturePayload::Tensor)
                    .map_err(|error| invalid(&error.to_string()))
            }
            CaptureTransform::Slice | CaptureTransform::FullTensor => {
                let selected = select(tensor.array(), slice, self.context)?;
                let shape = selected.shape().to_vec();
                TensorObservation::new(shape, observe(&selected, self.context)?)
                    .map(CapturePayload::Tensor)
                    .map_err(|error| invalid(&error.to_string()))
            }
            CaptureTransform::RoutedUnits => Err(capture_failure(CaptureError::Unsupported(
                "capture transform requires native routed evidence".into(),
            ))),
        }
    }
}

impl NativePlacementMemory for RocmContext {
    fn placement_memory(&self) -> Result<ParameterMemoryFacts, BackendFailure> {
        Ok(self.parameter_memory())
    }

    fn scratch_memory_upper_bound(&self) -> Option<u64> {
        None
    }
}

impl NativeExecutionMemory<Self> for RocmContext {
    fn refinement_workspace() -> NativeWorkspaceEstimate {
        NativeWorkspaceEstimate {
            lower: 0,
            upper: 16,
            evidence:
                "device F32 score conversion and the host F32 row read through pinned staging",
        }
    }

    fn sampling_workspace() -> NativeWorkspaceEstimate {
        NativeWorkspaceEstimate {
            lower: 4,
            upper: 64,
            evidence: "device F32 score row, its pinned staging and host copies, and portable host sampling rows, sorting indices and residual",
        }
    }

    fn placement_memory(backend: &Self) -> Result<ParameterMemoryFacts, BackendFailure> {
        NativePlacementMemory::placement_memory(backend)
    }

    fn capture_completes_per_step() -> bool {
        // Transforms wait for their reads, and no capture temporary
        // survives the observer call.
        true
    }
}
