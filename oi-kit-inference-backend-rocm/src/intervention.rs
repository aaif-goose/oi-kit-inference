//! Activation interventions on the device and their admission costs.
//!
//! Every primitive enqueues on the collector's context and returns a fresh
//! value; none waits and none reads values back. Regions are strided views:
//! `update_region` copies the whole source once and writes the replacement
//! into the view of the copy, so the source is never mutated. Masks, fill
//! values and replacement payloads are host data uploaded through the
//! pinned staging pool. Arithmetic rounds once to the activation's dtype,
//! with scalars rounded to that dtype first.
//!
//! Routing interventions (expert exclusion, contribution zeroing, score
//! biases, forced experts) need the grouped selection operators, which ROCm
//! does not provide, so the mechanism facts do not list them and their
//! estimates are `Unsupported`.

use oi_kit_inference_core::{
    backend::local_text::NoTextTransport,
    capture::{
        add, elements, mul, CaptureError, CaptureSelection, CaptureUsage, CaptureWorkspace,
        CaptureWorkspaceModel, ResolvedCaptureSlice, RoutedUnitCaptureSource, RoutedUnitGeometry,
        SpeculativeCapturePrimitives,
    },
    intervention::{
        InterventionAction, InterventionBackend, InterventionDtype, InterventionEstimator,
        InterventionKind, InterventionMechanisms, InterventionRoutingPolicy, InterventionTensor,
        InterventionValues, RoutedUnitLocations,
    },
    speculative::SpeculativeQueueMechanisms,
    BackendFailure,
};
use saferocm::{Array, BinaryOp, DType, Scalar};

use crate::{
    capture::{
        capture_failure, estimate_local_capture, flatten, invalid, native_failure,
        routed::{native_indices, select_elements, NativeRoutedReadout},
        select, RocmCapture,
    },
    into_failure, RocmContext, RocmTensor, RocmTextValues,
};

pub(crate) fn wrap(array: Array) -> Result<RocmTensor, BackendFailure> {
    RocmTensor::from_array(array).map_err(into_failure)
}

fn extents(shape: &[u64]) -> Result<Vec<usize>, BackendFailure> {
    shape
        .iter()
        .map(|&extent| usize::try_from(extent).map_err(|_| invalid("extent exceeds usize")))
        .collect()
}

fn activation_dtype(dtype: InterventionDtype) -> DType {
    match dtype {
        InterventionDtype::Float32 => DType::F32,
        InterventionDtype::Float16 => DType::F16,
        InterventionDtype::Bfloat16 => DType::BF16,
    }
}

/// Checks a region against the source geometry and the native limits
/// (rank, and extents that fit the `i32` tensor shape).
fn validate_region(source: &[u64], slice: &ResolvedCaptureSlice) -> Result<(), CaptureError> {
    if source.len() > saferocm::array::MAX_RANK
        || source.iter().any(|&extent| extent > i32::MAX as u64)
    {
        return Err(CaptureError::Unsupported(
            "activation exceeds the ROCm tensor geometry".into(),
        ));
    }
    let rank = source.len();
    if [&slice.starts, &slice.ends, &slice.strides, &slice.shape]
        .iter()
        .any(|values| values.len() != rank)
        || (0..rank).any(|axis| {
            let (start, end, stride) = (slice.starts[axis], slice.ends[axis], slice.strides[axis]);
            stride == 0
                || start > end
                || end > source[axis]
                || (end - start).div_ceil(stride) != slice.shape[axis]
        })
    {
        return Err(CaptureError::Invalid(
            "activation region differs from source geometry".into(),
        ));
    }
    Ok(())
}

impl RocmCapture<'_> {
    fn require_float(&self, value: &RocmTensor) -> Result<DType, BackendFailure> {
        self.context
            .check_device(value.array())
            .map_err(into_failure)?;
        self.intervention_dtype(value).map(activation_dtype)
    }

    /// Keeps the elements of `value` where `keep` is true and fills the
    /// others with `fill` rounded to the value's dtype; `keep` broadcasts
    /// against the value's shape.
    fn keep_where(
        &self,
        value: &RocmTensor,
        keep: Array,
        fill: f32,
    ) -> Result<RocmTensor, BackendFailure> {
        let dtype = self.require_float(value)?;
        let stream = self.context.stream();
        let fail = native_failure(self.context, "fill activation elements");
        let fill = Array::full(stream, dtype, &[], Scalar::from(fill)).map_err(&fail)?;
        wrap(
            keep.where_select(stream, value.array(), &fill)
                .map_err(&fail)?,
        )
    }

    /// A last-axis Bool mask that is `!selected` everywhere except at
    /// `indices`, where it is `selected`.
    fn component_mask(
        &self,
        value: &RocmTensor,
        indices: &[u32],
        selected: bool,
    ) -> Result<Array, BackendFailure> {
        let width = value
            .array()
            .shape()
            .last()
            .copied()
            .ok_or_else(|| invalid("missing component axis"))?;
        let mut mask = vec![!selected; width];
        for &index in indices {
            *mask
                .get_mut(index as usize)
                .ok_or_else(|| invalid("component outside activation"))? = selected;
        }
        Array::from_bools(self.context.stream(), &[width], &mask)
            .map_err(native_failure(self.context, "upload component mask"))
    }

    /// A fresh contiguous copy of `value`.
    fn copy(&self, value: &RocmTensor) -> Result<Array, BackendFailure> {
        let fail = native_failure(self.context, "copy activation");
        let mut out = Array::empty_on(
            self.context.stream(),
            value.array().dtype(),
            value.array().shape(),
        )
        .map_err(&fail)?;
        value
            .array()
            .copy_into(self.context.stream(), &mut out)
            .map_err(&fail)?;
        Ok(out)
    }
}

impl InterventionBackend for RocmCapture<'_> {
    fn routed_unit_locations(
        &mut self,
        source: &RoutedUnitCaptureSource<'_, RocmTensor>,
        geometry: RoutedUnitGeometry,
    ) -> Option<Result<RoutedUnitLocations, BackendFailure>> {
        Some(oi_kit_inference_core::capture::routed_unit_locations(
            &NativeRoutedReadout(self.context),
            source,
            geometry,
            None,
        ))
    }

    fn select_elements(
        &mut self,
        value: &RocmTensor,
        indices: &[u64],
    ) -> Option<Result<RocmTensor, BackendFailure>> {
        let value = match value.logical(self.context) {
            Ok(value) => value,
            Err(error) => return Some(Err(into_failure(error))),
        };
        let value = &*value;
        Some(select_elements(value, indices, self.context).and_then(wrap))
    }

    fn update_elements(
        &mut self,
        value: &RocmTensor,
        indices: &[u64],
        replacement: &RocmTensor,
    ) -> Option<Result<RocmTensor, BackendFailure>> {
        let value = match value.logical(self.context) {
            Ok(value) => value,
            Err(error) => return Some(Err(into_failure(error))),
        };
        let value = &*value;
        let replacement = match replacement.logical(self.context) {
            Ok(replacement) => replacement,
            Err(error) => return Some(Err(into_failure(error))),
        };
        let replacement = &*replacement;
        Some((|| {
            self.context
                .check_device(replacement.array())
                .map_err(into_failure)?;
            if replacement.array().shape() != [indices.len()]
                || value.array().dtype() != replacement.array().dtype()
            {
                return Err(invalid("activation replacement geometry or dtype differs"));
            }
            let mut sorted = indices.to_vec();
            sorted.sort_unstable();
            if sorted.windows(2).any(|pair| pair[0] == pair[1]) {
                return Err(invalid("element indices must be distinct"));
            }
            let shape = value.array().shape().to_vec();
            let fail = native_failure(self.context, "update activation elements");
            let mut flat = flatten(&self.copy(value)?, self.context)?;
            let ids = native_indices(indices, flat.element_count(), self.context)?;
            flat.scatter_along_axis(
                self.context.stream(),
                0,
                &ids,
                replacement.array(),
                saferocm::array::ScatterMode::Overwrite,
                None,
            )
            .map_err(&fail)?;
            wrap(flat.reshape(&shape).map_err(&fail)?)
        })())
    }

    fn intervention_dtype(&self, tensor: &RocmTensor) -> Result<InterventionDtype, BackendFailure> {
        if tensor.is_packed() {
            return Ok(InterventionDtype::Float32);
        }
        match tensor.array().dtype() {
            DType::F32 => Ok(InterventionDtype::Float32),
            DType::F16 => Ok(InterventionDtype::Float16),
            DType::BF16 => Ok(InterventionDtype::Bfloat16),
            _ => Err(invalid("activation editing requires a floating tensor")),
        }
    }

    fn validate_intervention_geometry(
        &self,
        source: &[u64],
        slice: &ResolvedCaptureSlice,
    ) -> Result<(), CaptureError> {
        validate_region(source, slice)
    }

    fn select_region(
        &mut self,
        value: &RocmTensor,
        slice: &ResolvedCaptureSlice,
    ) -> Result<RocmTensor, BackendFailure> {
        let value = value.logical(self.context).map_err(into_failure)?;
        let value = &*value;
        self.context
            .check_device(value.array())
            .map_err(into_failure)?;
        wrap(select(value.array(), slice, self.context)?)
    }

    fn update_region(
        &mut self,
        value: &RocmTensor,
        slice: &ResolvedCaptureSlice,
        replacement: &RocmTensor,
    ) -> Result<RocmTensor, BackendFailure> {
        let value = value.logical(self.context).map_err(into_failure)?;
        let value = &*value;
        let replacement = replacement.logical(self.context).map_err(into_failure)?;
        let replacement = &*replacement;
        for tensor in [value, replacement] {
            self.context
                .check_device(tensor.array())
                .map_err(into_failure)?;
        }
        let source: Vec<u64> = value.array().shape().iter().map(|&n| n as u64).collect();
        validate_region(&source, slice).map_err(capture_failure)?;
        if replacement.array().shape() != extents(&slice.shape)?
            || value.array().dtype() != replacement.array().dtype()
        {
            return Err(invalid("activation replacement geometry or dtype differs"));
        }
        let out = self.copy(value)?;
        let mut region = select(&out, slice, self.context)?;
        replacement
            .array()
            .copy_into(self.context.stream(), &mut region)
            .map_err(native_failure(self.context, "write activation region"))?;
        wrap(out)
    }

    fn zeros(
        &mut self,
        shape: &[u64],
        dtype: InterventionDtype,
    ) -> Result<RocmTensor, BackendFailure> {
        wrap(
            Array::zeros(
                self.context.stream(),
                activation_dtype(dtype),
                &extents(shape)?,
            )
            .map_err(native_failure(self.context, "allocate activation zeros"))?,
        )
    }

    fn scale(&mut self, value: &RocmTensor, factor: f32) -> Result<RocmTensor, BackendFailure> {
        let value = value.logical(self.context).map_err(into_failure)?;
        let value = &*value;
        self.require_float(value)?;
        wrap(
            value
                .array()
                .binary_scalar(self.context.stream(), BinaryOp::Mul, Scalar::from(factor))
                .map_err(native_failure(self.context, "scale activation"))?,
        )
    }

    fn fill_masked(
        &mut self,
        value: &RocmTensor,
        keep: &[bool],
        fill: f32,
    ) -> Result<RocmTensor, BackendFailure> {
        let value = value.logical(self.context).map_err(into_failure)?;
        let value = &*value;
        if keep.len() != value.array().element_count() {
            return Err(invalid("activation mask extent differs"));
        }
        let mask = Array::from_bools(self.context.stream(), value.array().shape(), keep)
            .map_err(native_failure(self.context, "upload activation mask"))?;
        self.keep_where(value, mask, fill)
    }

    fn mask_components(
        &mut self,
        value: &RocmTensor,
        indices: &[u32],
        keep_selected: bool,
    ) -> Result<RocmTensor, BackendFailure> {
        let value = value.logical(self.context).map_err(into_failure)?;
        let value = &*value;
        let mask = self.component_mask(value, indices, keep_selected)?;
        self.keep_where(value, mask, 0.0)
    }

    fn realize_tensor(
        &mut self,
        tensor: &InterventionTensor,
    ) -> Result<RocmTensor, BackendFailure> {
        let shape = extents(&tensor.shape)?;
        let stream = self.context.stream();
        let bits = |values: &[u16], dtype: DType| {
            Array::from_slice(stream, &shape, values).and_then(|array| array.reinterpret(dtype))
        };
        let array = match &tensor.values {
            InterventionValues::Float32(values) => Array::from_slice(stream, &shape, values),
            InterventionValues::Float16(values) => bits(values, DType::F16),
            InterventionValues::Bfloat16(values) => bits(values, DType::BF16),
        };
        wrap(array.map_err(native_failure(self.context, "upload activation values"))?)
    }

    fn add(&mut self, left: &RocmTensor, right: &RocmTensor) -> Result<RocmTensor, BackendFailure> {
        let left = left.logical(self.context).map_err(into_failure)?;
        let left = &*left;
        let right = right.logical(self.context).map_err(into_failure)?;
        let right = &*right;
        self.require_float(left)?;
        self.context
            .check_device(right.array())
            .map_err(into_failure)?;
        if left.array().shape() != right.array().shape()
            || left.array().dtype() != right.array().dtype()
        {
            return Err(invalid(
                "activation addition requires identical shape and dtype",
            ));
        }
        wrap(
            left.array()
                .binary(self.context.stream(), BinaryOp::Add, right.array())
                .map_err(native_failure(self.context, "add activations"))?,
        )
    }

    fn fill_columns(
        &mut self,
        value: &RocmTensor,
        ids: &[u32],
        fill: f32,
    ) -> Result<RocmTensor, BackendFailure> {
        let value = value.logical(self.context).map_err(into_failure)?;
        let value = &*value;
        let mask = self.component_mask(value, ids, false)?;
        self.keep_where(value, mask, fill)
    }
}

/// The activation interventions ROCm applies natively: every activation
/// operation in F32, F16 and BF16, and routed-unit element edits. Routing
/// operations are absent (see the module documentation).
pub fn intervention_mechanisms() -> InterventionMechanisms {
    use InterventionKind as K;
    let all = InterventionMechanisms::all_local();
    InterventionMechanisms {
        routed_units: true,
        operations: vec![
            K::Zero,
            K::Scale,
            K::Mask,
            K::MaskComponents,
            K::Replace,
            K::Add,
            K::MaskLogits,
        ],
        dtypes: all.dtypes,
        score_stages: Vec::new(),
    }
}

/// Admission costs of the ROCm activation interventions.
#[derive(Clone, Copy, Debug, Default)]
pub struct RocmInterventionCosts;

impl InterventionEstimator for RocmInterventionCosts {
    fn routed_unit_usage(
        &self,
        geometry: RoutedUnitGeometry,
        source: &[u64],
        slice: &ResolvedCaptureSlice,
        action: &InterventionAction,
    ) -> Result<CaptureUsage, CaptureError> {
        oi_kit_inference_core::intervention::estimate_local_routed_unit_edit(
            geometry, source, slice, action,
        )
    }

    fn validate_geometry(
        &self,
        source: &[u64],
        slice: &ResolvedCaptureSlice,
    ) -> Result<(), CaptureError> {
        validate_region(source, slice)
    }

    /// Floating activations take at most 4 bytes per element. Per source
    /// element: the updated copy and the source kept alive until the update
    /// executes. Per region element: the uploaded payload or mask, the
    /// replacement and an addition result (the selection is a view). Host:
    /// the payload or mask staged for upload.
    fn activation_usage(
        &self,
        source: &[u64],
        slice: &ResolvedCaptureSlice,
        _: &InterventionAction,
    ) -> Result<CaptureUsage, CaptureError> {
        validate_region(source, slice)?;
        let source = elements(source)?;
        let region = elements(&slice.shape)?;
        Ok(CaptureUsage {
            retained_bytes: add(add(mul(source, 8)?, mul(region, 16)?)?, 4096)?,
            host_bytes: add(mul(region, 8)?, 4096)?,
            ..CaptureUsage::default()
        })
    }

    fn capture_usage(
        &self,
        source: &[u64],
        selection: &CaptureSelection,
        slice: &ResolvedCaptureSlice,
    ) -> Result<CaptureUsage, CaptureError> {
        estimate_local_capture(source, selection, slice)
    }

    fn original_route_usage(
        &self,
        _: &InterventionRoutingPolicy,
        _: u64,
    ) -> Result<CaptureUsage, CaptureError> {
        Err(CaptureError::Unsupported(
            "routing interventions need grouped selection, which ROCm does not provide".into(),
        ))
    }
}

impl CaptureWorkspace for RocmTextValues {
    fn capture_workspace() -> CaptureWorkspaceModel {
        RocmContext::capture_workspace()
    }

    fn estimate_capture(
        source: &[u64],
        selection: &CaptureSelection,
        slice: &ResolvedCaptureSlice,
    ) -> Result<CaptureUsage, CaptureError> {
        estimate_local_capture(source, selection, slice)
    }
}

impl SpeculativeQueueMechanisms for RocmContext {
    type Queue = Self;
    type Root = RocmTensor;
    type Handoff = ();
    type Error = BackendFailure;

    fn same_queue(left: &Self, right: &Self) -> bool {
        left.same_context(right)
    }

    fn same_device(left: &Self, right: &Self) -> Result<bool, BackendFailure> {
        Ok(left.placement() == right.placement())
    }

    /// Orders the consumer's stream on the device after the last recorded
    /// use of each root's buffer; nothing waits on the host.
    fn order_roots<'a>(
        roots: impl IntoIterator<Item = &'a RocmTensor>,
        consumer: &Self,
    ) -> Result<(), BackendFailure> {
        consumer.check_healthy()?;
        for root in roots {
            consumer.check_device(root.array()).map_err(into_failure)?;
            consumer
                .stream()
                .wait(&root.array().buffer().last_use())
                .map_err(native_failure(consumer, "order speculative roots"))?;
        }
        Ok(())
    }

    fn invalid_assignment(message: String) -> BackendFailure {
        BackendFailure::invalid_input(message)
    }
}

impl SpeculativeCapturePrimitives for RocmTextValues {
    type Queues = RocmContext;
    type Transport = NoTextTransport;
    type InvocationTensor = RocmTensor;
    type ObserverError = BackendFailure;
    type Scores = RocmTensor;
    type Tensor = RocmTensor;
    type Error = BackendFailure;
    type InvocationError = BackendFailure;
    type Backend<'a> = RocmCapture<'a>;

    fn capture_backend<'a>(
        queue: &'a RocmContext,
        _: Option<&'a NoTextTransport>,
    ) -> Self::Backend<'a> {
        RocmCapture::new(queue, None)
    }

    fn intervention_mechanisms() -> InterventionMechanisms {
        intervention_mechanisms()
    }

    fn intervention_estimator() -> std::sync::Arc<dyn InterventionEstimator> {
        std::sync::Arc::new(RocmInterventionCosts)
    }

    /// A generated projection input is an F32 fragment of `shape`.
    fn generated_creation_bytes(shape: &[u64]) -> Result<u64, CaptureError> {
        add(mul(elements(shape)?, 4)?, 4096)
    }

    fn observation_failure(error: BackendFailure) -> BackendFailure {
        error
    }

    fn invocation_failure(error: &dyn std::error::Error) -> BackendFailure {
        BackendFailure::from_error(std::io::Error::other(error.to_string()))
    }
}
