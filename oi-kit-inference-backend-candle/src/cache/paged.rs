use super::*;
use crate::device::CandleSettlement;

#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal;
mod ordered;
use candle_core::D;
use oi_kit_inference_core::cache::mechanisms::{
    AttentionScan, CacheAttentionAccumulator, CacheAttentionInput, CacheReadSubmission,
    LiveCacheReadSubmissionBackend, LiveCacheSelectedReadBackend, PagedAttentionGeometry,
    PagedAttentionOperands, PagedKeyValueStorage,
};
use oi_kit_inference_nn::{
    paged_attention::{
        mask_columns, merge_softmax, page_visibility, requires_value_pass, retained_page_ranges,
        softmax_partial_workspace, SoftmaxPartial,
    },
    IndexedAttentionInput, RelativeAttentionInput,
};
use ordered::{OrderedCpuAttention, OrderedCpuMode};

enum OrderedAttention {
    Cpu(OrderedCpuAttention),
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Metal(metal::OrderedMetalAttention),
}

impl OrderedAttention {
    fn begin_pass(&mut self, pass: usize, end: i64) -> Result<(), BackendFailure> {
        match self {
            Self::Cpu(cpu) => cpu.begin_pass(pass, end),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(metal) => metal.begin_pass(pass, end),
        }
    }

    fn accumulate(
        &mut self,
        start: i64,
        scores: &NativeTensor,
        values: &NativeTensor,
    ) -> Result<u64, Error> {
        match self {
            Self::Cpu(cpu) => {
                cpu.accumulate(start, scores, values)?;
                Ok(cpu.scratch_bytes())
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(metal) => {
                metal.accumulate(start, scores, values)?;
                Ok(metal.scratch_bytes())
            }
        }
    }

    fn finish(self, end: i64, queue: &CandleContext) -> Result<CandleTensor, BackendFailure> {
        match self {
            Self::Cpu(cpu) => cpu.finish(end, queue),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(metal) => metal.finish(end, queue),
        }
    }
}

impl LiveCacheSelectedReadBackend for CandleCacheStorage {
    fn copy_token_slice(
        tensor: &CandleTensor,
        axis: usize,
        range: Range<i32>,
        queue: &CandleContext,
        retention: impl Sized + 'static,
    ) -> Result<CandleTensor, BackendFailure> {
        queue.check_healthy()?;
        queue.validate_tensor_device(tensor)?;
        let mut scope = CandleSettlement::new(queue, (retention, vec![tensor.clone()]));
        let slice = Self::slice_tokens(tensor, axis, range, queue)?;
        let copy = slice.compact(queue).map_err(BackendFailure::from_error)?;
        scope.resources_mut().1.push(copy.clone());
        scope.finish()?;
        Ok(copy)
    }

    fn gather_token_rows(
        tensors: [&CandleTensor; 2],
        batch: i32,
        rows: &[i32],
        queue: &CandleContext,
        retention: impl Sized + 'static,
    ) -> Result<[CandleTensor; 2], BackendFailure> {
        queue.check_healthy()?;
        for tensor in tensors {
            queue.validate_tensor_device(tensor)?;
        }
        let end = batch
            .checked_add(1)
            .ok_or_else(|| BackendFailure::invalid_input("batch index overflow"))?;
        let count = i32::try_from(rows.len()).map_err(BackendFailure::from_error)?;
        let mut scope =
            CandleSettlement::new(queue, (retention, tensors.map(Clone::clone).to_vec()));
        let indices = CandleTensor::from_i32_slice(rows, &[count], queue)
            .map_err(BackendFailure::from_error)?;
        scope.resources_mut().1.push(indices.clone());
        let mut gather = |tensor| -> Result<_, BackendFailure> {
            let result = Self::slice_tokens(tensor, 0, batch..end, queue)?
                .take_axis(&indices, 2, queue)
                .map_err(BackendFailure::from_error)?;
            scope.resources_mut().1.push(result.clone());
            Ok(result)
        };
        let output = [gather(tensors[0])?, gather(tensors[1])?];
        scope.finish()?;
        Ok(output)
    }
}

impl<R: 'static> CacheReadSubmission for CandleSettlement<R> {
    fn settle(self) -> Result<(), BackendFailure> {
        self.finish().map(drop)
    }
}

impl LiveCacheReadSubmissionBackend for CandleCacheStorage {
    fn begin_cache_read(
        queue: &CandleContext,
        retention: impl Sized + 'static,
    ) -> Result<impl CacheReadSubmission, BackendFailure> {
        queue.check_healthy()?;
        Ok(CandleSettlement::read(queue, retention))
    }
}

impl oi_kit_inference_core::cache::mechanisms::BlockAttentionStorage for CandleCacheStorage {
    fn block_attention(
        input: PagedAttentionOperands<'_, CandleTensor>,
        geometry: PagedAttentionGeometry,
        queue: &CandleContext,
    ) -> Result<impl CacheAttentionAccumulator<CandleTensor, CandleContext>, BackendFailure> {
        CandlePagedAttention::new(input, geometry, queue)
    }
    fn read_only_block_attention(
        input: PagedAttentionOperands<'_, CandleTensor>,
        geometry: PagedAttentionGeometry,
        queue: &CandleContext,
    ) -> Result<impl CacheAttentionAccumulator<CandleTensor, CandleContext>, BackendFailure> {
        RetainedHeadScan::new(input, geometry, queue)
    }
}

impl PagedKeyValueStorage for CandleCacheStorage {
    fn describe_paged_append(
        invocation: &MechanismInvocation,
    ) -> Result<MechanismMemoryContract, Error> {
        MechanismMemoryContract::unknown(invocation)
    }

    fn paged_relative_attention(
        input: &RelativeAttentionInput<'_, CandleTensor>,
        geometry: PagedAttentionGeometry,
        queue: &CandleContext,
    ) -> Result<impl CacheAttentionAccumulator<CandleTensor, CandleContext>, BackendFailure> {
        Self::device(queue)?;
        CandlePagedAttention::relative(input, geometry, queue).map_err(BackendFailure::from_error)
    }

    fn indexed_positions(
        input: &IndexedAttentionInput<'_, CandleTensor>,
        batch: i32,
        query: i32,
        _: &CandleContext,
    ) -> Result<Vec<Option<i32>>, BackendFailure> {
        crate::attention::indexed_positions(input, batch, query).map_err(BackendFailure::from_error)
    }

    fn attend_indexed_row(
        input: &IndexedAttentionInput<'_, CandleTensor>,
        batch: i32,
        query: i32,
        slots: &[Option<i32>],
        gathered: Option<[CandleTensor; 2]>,
        queue: &CandleContext,
    ) -> Result<CandleTensor, BackendFailure> {
        crate::attention::attend_indexed_row(input, batch, query, slots, gathered, queue)
            .map_err(BackendFailure::from_error)
    }
}

/// Each score head borrows its original K/V head. A fixed sequence tile bounds
/// dtype conversion and native reduction workspace independently of prefix length.
pub(crate) fn resident_retained_attention(
    request: oi_kit_inference_nn::AttentionRequest<'_, CandleTensor>,
    queue: &CandleContext,
    scratch: &oi_kit_inference_nn::AttentionScanScratch,
) -> Result<CandleTensor, Error> {
    request.validate()?;
    let end = i64::from(request.keys.dim(2));
    let mut scan = RetainedHeadScan::new(
        PagedAttentionOperands {
            queries: &request.queries,
            scale: request.scale,
            mask: request.mask,
            sinks: request.sinks,
            softcap: request.softcap,
            arithmetic: request.arithmetic,
        },
        PagedAttentionGeometry {
            query_start: end - 1,
            context_end: end,
            window: None,
            prefix: 0,
            transient_context_start: None,
        },
        queue,
    )?;
    for pass in 0..scan.scan().passes() {
        if pass != 0 {
            scan.begin_pass(pass, queue)?;
        }
        scratch.record(scan.accumulate(
            CacheAttentionInput::RetainedTail,
            0..end,
            [&request.keys, &request.values],
            queue,
            (),
        )?);
    }
    scan.finish(queue).map_err(Error::from)
}

struct RetainedHeadScan {
    heads: Vec<CandlePagedAttention>,
    inputs: CandleSettlement<Vec<Box<dyn std::any::Any>>>,
}

impl RetainedHeadScan {
    fn new(
        input: PagedAttentionOperands<'_, CandleTensor>,
        geometry: PagedAttentionGeometry,
        queue: &CandleContext,
    ) -> Result<Self, BackendFailure> {
        let heads = input.queries.dim(1);
        if heads <= 0 || input.queries.dim(2) <= 0 {
            return Err(BackendFailure::invalid_input(
                "empty retained attention query",
            ));
        }
        let mut scans = Vec::with_capacity(heads as usize);
        for head in 0..heads {
            let view = |t: &CandleTensor, axis| {
                t.wrap_view(t.value.narrow(axis, head as usize, 1))
                    .map_err(BackendFailure::from_error)
            };
            let q = view(input.queries, 1)?;
            let mask = input
                .mask
                .map(|m| match m.shape().len().checked_sub(3) {
                    Some(axis) if m.shape()[axis] > 1 => view(m, axis),
                    _ => Ok(m.clone()),
                })
                .transpose()?;
            let sink = input.sinks.map(|s| view(s, 0)).transpose()?;
            scans.push(CandlePagedAttention::new(
                PagedAttentionOperands {
                    queries: &q,
                    scale: input.scale,
                    mask: mask.as_ref(),
                    sinks: sink.as_ref(),
                    softcap: input.softcap,
                    arithmetic: input.arithmetic,
                },
                geometry,
                queue,
            )?);
        }
        Ok(Self {
            heads: scans,
            inputs: CandleSettlement::read(queue, Vec::new()),
        })
    }

    fn tile(
        &mut self,
        page: Range<i64>,
        selected: Range<i64>,
        tensors: [&CandleTensor; 2],
        queue: &CandleContext,
    ) -> Result<u64, Error> {
        let groups = tensors[0].dim(1) as usize;
        let heads = self.heads.len();
        if groups == 0 || !heads.is_multiple_of(groups) || tensors[0].dim(1) != tensors[1].dim(1) {
            return Err(Error::backend("invalid retained K/V head count"));
        }
        let mut workspace = 0u64;
        for (head, scan) in self.heads.iter_mut().enumerate() {
            let group = head / (heads / groups);
            let view = |t: &CandleTensor| t.wrap_view(t.value.narrow(1, group, 1));
            let (k, v) = (view(tensors[0])?, view(tensors[1])?);
            workspace = workspace.saturating_add(scan.accumulate_page(
                page.clone(),
                selected.clone(),
                [&k, &v],
                queue,
            )?);
        }
        Ok(workspace)
    }
}

impl CacheAttentionAccumulator<CandleTensor, CandleContext> for RetainedHeadScan {
    fn scan(&self) -> AttentionScan {
        self.heads[0].scan()
    }
    fn begin_pass(&mut self, pass: usize, queue: &CandleContext) -> Result<(), BackendFailure> {
        for scan in &mut self.heads {
            scan.begin_pass(pass, queue)?;
        }
        Ok(())
    }
    fn accumulate(
        &mut self,
        source: CacheAttentionInput,
        positions: Range<i64>,
        tensors: [&CandleTensor; 2],
        queue: &CandleContext,
        retention: impl Sized + 'static,
    ) -> Result<u64, BackendFailure> {
        let geometry = self.heads[0].geometry;
        let mut scan_range = |range: Range<i64>| {
            (range.start..range.end)
                .step_by(32)
                .try_fold(0u64, |peak, start| {
                    self.tile(
                        positions.clone(),
                        start..(start + 32).min(range.end),
                        tensors,
                        queue,
                    )
                    .map(|bytes| peak.max(bytes))
                })
        };
        let result = if let Some(start) = geometry.transient_context_start {
            retained_page_ranges(positions.clone(), geometry.prefix, start)
                .into_iter()
                .try_fold(0, |peak, range| {
                    scan_range(range).map(|bytes| peak.max(bytes))
                })
        } else {
            scan_range(positions.clone())
        };
        let owner = (retention, tensors.map(Clone::clone));
        if source == CacheAttentionInput::SealedPage {
            // Release a page before admitting its successor. Failure fences the
            // queue and preserves both the page lease and the partial reduction.
            if let Err(error) = CandleSettlement::read(queue, owner).finish() {
                queue.quarantine(std::mem::take(&mut self.heads));
                return Err(error);
            }
        } else {
            self.inputs.resources_mut().push(Box::new(owner));
        }
        result.map_err(BackendFailure::from_error)
    }
    fn finish(mut self, queue: &CandleContext) -> Result<CandleTensor, BackendFailure> {
        let heads = self
            .heads
            .into_iter()
            .map(|scan| Ok(scan.finish(queue)?.value))
            .collect::<Result<Vec<_>, BackendFailure>>()?;
        let output =
            CandleTensor::wrap(NativeTensor::cat(&heads, 1)).map_err(BackendFailure::from_error)?;
        self.inputs.resources_mut().push(Box::new(output.clone()));
        self.inputs.finish()?;
        Ok(output)
    }
}

pub(crate) fn resident_relative_attention(
    input: &RelativeAttentionInput<'_, CandleTensor>,
    queue: &CandleContext,
) -> Result<CandleTensor, Error> {
    let start = i64::from(input.key_offset);
    let end = start + i64::from(input.keys.dim(2));
    let geometry = PagedAttentionGeometry {
        query_start: i64::from(input.query_offset),
        context_end: end,
        window: input.window,
        prefix: 0,
        transient_context_start: None,
    };
    let mut attention = CandlePagedAttention::relative(input, geometry, queue)?;
    for pass in 0..attention.scan().passes() {
        if pass > 0 {
            attention.begin_pass(pass, queue).map_err(Error::from)?;
        }
        attention.accumulate_page(start..end, start..end, [input.keys, input.values], queue)?;
    }
    attention.finish(queue).map_err(Error::from)
}

struct CandlePagedAttention {
    queries: CandleTensor,
    scale: f32,
    mask: Option<CandleTensor>,
    sinks: Option<CandleTensor>,
    softcap: Option<f32>,
    relative: Option<crate::attention::RelativeScores>,
    output_dtype: DType,
    arithmetic: oi_kit_inference_nn::AttentionArithmetic,
    geometry: PagedAttentionGeometry,
    rounded: bool,
    bf16_scores: bool,
    ordered: Option<OrderedAttention>,
    partial: Option<SoftmaxPartial<CandleTensor>>,
    value_pass: bool,
    value: Option<NativeTensor>,
}

fn supports_paged_float(dtype: DType, queue: &CandleContext) -> bool {
    matches!(dtype, DType::F16 | DType::BF16 | DType::F32)
        || (dtype == DType::F64 && queue.placement().is_cpu())
}

impl CandlePagedAttention {
    fn new(
        input: PagedAttentionOperands<'_, CandleTensor>,
        geometry: PagedAttentionGeometry,
        queue: &CandleContext,
    ) -> Result<Self, BackendFailure> {
        CandleCacheStorage::device(queue)?;
        if !input.scale.is_finite()
            || input.scale <= 0.
            || input
                .softcap
                .is_some_and(|cap| !cap.is_finite() || cap <= 0.)
            || input.sinks.is_some_and(|sinks| {
                input.queries.shape().get(1).map(std::slice::from_ref) != Some(sinks.shape())
            })
        {
            return Err(BackendFailure::invalid_input(
                "invalid paged attention scale, softcap or sink geometry",
            ));
        }
        let dtype = input.queries.value.dtype();
        if !supports_paged_float(dtype, queue) {
            return Err(BackendFailure::unsupported(
                "paged attention requires F16, BF16, F32, or CPU F64 tensors",
            ));
        }
        let context_end =
            usize::try_from(geometry.context_end).map_err(BackendFailure::from_error)?;
        let bf16_scores =
            crate::matmul::ordered_bf16_attention(&input.queries.value, input.arithmetic);
        let bf16_cpu = bf16_scores && queue.placement().is_cpu();
        let mode = if bf16_cpu {
            Some(OrderedCpuMode::Bfloat16)
        } else if crate::float_cpu::applies(&input.queries.value) {
            Some(OrderedCpuMode::ArmFloat)
        } else if crate::float_cpu::ordered_f32(&input.queries.value) {
            Some(OrderedCpuMode::AvxFloat)
        } else {
            None
        };
        let ordered_geometry = geometry.window.is_none()
            && geometry.transient_context_start.is_none()
            && input.sinks.is_none()
            && input.softcap.is_none();
        let ordered = mode
            .filter(|_| ordered_geometry)
            .map(|mode| OrderedAttention::Cpu(OrderedCpuAttention::new(mode, context_end)));
        #[cfg(all(feature = "metal", target_os = "macos"))]
        let ordered = if ordered_geometry && bf16_scores && !bf16_cpu {
            Some(OrderedAttention::Metal(metal::OrderedMetalAttention::new(
                geometry.context_end,
            )))
        } else {
            ordered
        };
        Ok(CandlePagedAttention {
            queries: input.queries.clone(),
            scale: input.scale,
            mask: input.mask.cloned(),
            sinks: input.sinks.cloned(),
            softcap: input.softcap,
            relative: None,
            output_dtype: dtype,
            arithmetic: input.arithmetic,
            bf16_scores,
            rounded: requires_value_pass(input.arithmetic) || bf16_scores,
            ordered,
            geometry,
            partial: None,
            value_pass: false,
            value: None,
        })
    }
    fn compute_dtype(&self) -> DType {
        if self.queries.value.dtype() == DType::F64
            && self.arithmetic == oi_kit_inference_nn::AttentionArithmetic::Fused
        {
            DType::F64
        } else {
            DType::F32
        }
    }

    fn relative(
        input: &RelativeAttentionInput<'_, CandleTensor>,
        geometry: PagedAttentionGeometry,
        queue: &CandleContext,
    ) -> Result<Self, Error> {
        let (queries, relative) = crate::attention::RelativeScores::prepare(input, queue)?;
        Ok(Self {
            queries,
            scale: if input.arithmetic == oi_kit_inference_nn::AttentionArithmetic::Fused {
                1.
            } else {
                input.scale
            },
            mask: None,
            sinks: input.sinks.cloned(),
            softcap: None,
            relative: Some(relative),
            output_dtype: input.queries.value.dtype(),
            arithmetic: input.arithmetic,
            geometry,
            rounded: requires_value_pass(input.arithmetic),
            bf16_scores: false,
            ordered: None,
            partial: None,
            value_pass: false,
            value: None,
        })
    }

    fn merge_sink(&mut self, queue: &CandleContext) -> Result<(), Error> {
        let Some(sinks) = &self.sinks else {
            return Ok(());
        };
        let partial = self
            .partial
            .as_ref()
            .ok_or_else(|| Error::backend("empty paged attention scan"))?;
        let compute = self.compute_dtype();
        let minimum = if compute == DType::F64 {
            f64::MIN
        } else {
            f64::from(f32::MIN)
        };
        let dtype = if self.rounded {
            self.queries.value.dtype()
        } else {
            compute
        };
        let maximum = CandleTensor::wrap(
            crate::tensor::sink_scores(
                sinks,
                partial.maximum.value.dims4().map_err(Error::other_source)?,
                dtype,
            )
            .and_then(|value| value.to_dtype(compute)),
        )?;
        let sink = SoftmaxPartial {
            mass: CandleTensor::wrap(
                maximum
                    .value
                    .gt(f64::NEG_INFINITY)
                    .and_then(|valid| valid.to_dtype(compute)),
            )?,
            maximum: CandleTensor::wrap(maximum.value.clamp(minimum, -minimum))?,
            weighted_values: CandleTensor::wrap(NativeTensor::zeros_like(
                &partial.weighted_values.value,
            ))?,
        };
        self.partial = Some(merge_softmax(
            partial,
            &sink,
            queue,
            |left, right, _| CandleTensor::wrap(left.value.broadcast_maximum(&right.value)),
            |value, _| CandleTensor::wrap(value.value.exp()),
        )?);
        Ok(())
    }

    fn accumulate_page(
        &mut self,
        page: Range<i64>,
        selected: Range<i64>,
        tensors: [&CandleTensor; 2],
        queue: &CandleContext,
    ) -> Result<u64, Error> {
        let product = |lhs: &NativeTensor, rhs: &NativeTensor, transpose_rhs| {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            if crate::metal_f32::applies(lhs) && (!lhs.is_contiguous() || !rhs.is_contiguous()) {
                return crate::metal_f32::attention_product(lhs, rhs, transpose_rhs);
            }
            if crate::float_cpu::ordered_f32(&self.queries.value) {
                crate::float_cpu::attention_product(lhs, rhs, transpose_rhs)
            } else {
                crate::matmul::attention_product(lhs, rhs, transpose_rhs)
            }
        };
        let (batch, heads, queries, _) = self.queries.value.dims4().map_err(Error::other_source)?;
        if selected.start < page.start || selected.end > page.end || selected.is_empty() {
            return Err(Error::backend("invalid attention page slice"));
        }
        let dtype = self.queries.value.dtype();
        let compute = self.compute_dtype();
        let product_dtype = if dtype == DType::F64
            && self.arithmetic == oi_kit_inference_nn::AttentionArithmetic::InputScores
        {
            dtype
        } else {
            compute
        };
        let width = (selected.end - selected.start) as usize;
        let start = (selected.start - page.start) as usize;
        let offset = selected.start;
        let convert = |tensor: &NativeTensor, dtype: DType| {
            let converted = tensor.to_dtype(dtype)?;
            let bytes = if tensor.dtype() == dtype {
                0
            } else {
                converted.elem_count().saturating_mul(dtype.size_in_bytes())
            };
            Ok::<_, candle_core::Error>((converted, bytes))
        };
        let select = |tensor: &CandleTensor, dtype| {
            let slice = tensor.value.narrow(2, start, width)?;
            let (slice, converted_bytes) = convert(&slice, dtype)?;
            if converted_bytes != 0 {
                oi_kit_inference_core::cache::copy_profiling::record_conversion(|| {
                    converted_bytes as u64
                });
            }
            Ok::<_, candle_core::Error>((
                crate::tensor::expand_attention_heads(&slice, heads)?,
                converted_bytes,
            ))
        };
        let (scores, visible, values, score_operand_workspace) = (|| -> candle_core::Result<_> {
            let (values, value_bytes) = select(tensors[1], product_dtype)?;
            let score_operand_dtype = if self.bf16_scores {
                DType::BF16
            } else {
                product_dtype
            };
            let (mut scores, score_operand_workspace) = {
                let (keys, key_bytes) = select(tensors[0], score_operand_dtype)?;
                let (queries, query_bytes) = convert(&self.queries.value, score_operand_dtype)?;
                let (scores, native_workspace) = if self.bf16_scores {
                    let (scores, workspace) = crate::matmul::bf16_attention_page_scores(
                        &queries,
                        &keys,
                        self.geometry.context_end as usize,
                    )?;
                    if workspace != 0 {
                        oi_kit_inference_core::cache::copy_profiling::record_conversion(|| {
                            (keys.elem_count() * DType::F32.size_in_bytes()) as u64
                        });
                    }
                    (scores.to_dtype(DType::F32)?, workspace)
                } else {
                    (product(&queries, &keys, true)?, 0)
                };
                (
                    scores,
                    key_bytes
                        .saturating_add(query_bytes)
                        .saturating_add(native_workspace),
                )
            };
            if self.rounded {
                scores = scores.to_dtype(dtype)?.to_dtype(product_dtype)?;
            }
            scores = scores.affine(self.scale.into(), 0.)?;
            if self.rounded {
                scores = scores.to_dtype(dtype)?.to_dtype(product_dtype)?;
            }
            if let Some(cap) = self.softcap {
                scores = crate::tensor::softcap_scores(scores, cap, queue)
                    .map_err(candle_core::Error::wrap)?;
                if self.rounded {
                    scores = scores.to_dtype(dtype)?.to_dtype(product_dtype)?;
                }
            }
            if let Some(relative) = &self.relative {
                scores = scores.add(&relative.bias(selected.clone())?.to_dtype(product_dtype)?)?;
                if self.rounded {
                    scores = scores.to_dtype(dtype)?.to_dtype(product_dtype)?;
                }
            }
            let visible = if self.geometry.transient_context_start.is_some() {
                vec![1; queries * width]
            } else {
                page_visibility(
                    self.geometry.query_start,
                    queries as i32,
                    selected.clone(),
                    self.geometry.window,
                    self.geometry.prefix,
                )
                .map_err(candle_core::Error::wrap)?
                .into_iter()
                .map(u8::from)
                .collect()
            };
            let mut visible = NativeTensor::from_vec(visible, (queries, width), &queue.device)?
                .broadcast_as(scores.shape())?;
            if let Some(mask) = &self.mask {
                let mask_width = *mask.shape().last().ok_or_else(|| {
                    candle_core::Error::Msg("attention mask lacks a key axis".into())
                })?;
                let columns = mask_columns(
                    selected,
                    self.geometry.context_end - i64::from(mask_width),
                    mask_width,
                )
                .map_err(candle_core::Error::wrap)?;
                let mask_slice = mask
                    .value
                    .narrow(D::Minus1, columns.start as usize, width)?;
                if mask.value.dtype() == DType::U8 {
                    visible = visible.broadcast_mul(&mask_slice)?;
                } else {
                    let additive = mask_slice.to_dtype(product_dtype)?;
                    visible = visible.broadcast_mul(&additive.gt(f32::NEG_INFINITY as f64)?)?;
                    scores = scores.broadcast_add(&additive)?;
                    if self.rounded {
                        scores = scores.to_dtype(dtype)?.to_dtype(product_dtype)?;
                    }
                }
            }
            let masked = match compute {
                DType::F64 => NativeTensor::full(f64::MIN, (), &queue.device)?,
                _ => NativeTensor::full(f32::MIN, (), &queue.device)?,
            }
            .broadcast_as(scores.shape())?;
            let scores = visible.where_cond(&scores.to_dtype(compute)?, &masked)?;
            Ok((
                scores,
                visible.to_dtype(compute)?,
                values,
                score_operand_workspace.saturating_add(value_bytes),
            ))
        })()
        .map_err(Error::other_source)?;

        let scalar_bytes = product_dtype.size_in_bytes();
        let per_score_bytes = scalar_bytes * if self.relative.is_some() { 8 } else { 4 };
        let scratch = scores
            .elem_count()
            .saturating_mul(per_score_bytes)
            // Converted query and key operands coexist with V at the score product.
            .saturating_add(score_operand_workspace)
            .saturating_add(
                self.relative
                    .as_ref()
                    .map_or(0, |relative| relative.prepared_bytes(&self.queries)),
            ) as u64;
        if let Some(ordered) = &mut self.ordered {
            let ordered_scratch = ordered.accumulate(offset, &scores, &values)?;
            return Ok(scratch.saturating_add(ordered_scratch));
        }

        let safe_mass = |mass: &NativeTensor| {
            mass.gt(0.)?
                .where_cond(mass, &NativeTensor::ones_like(mass)?)
        };
        let recurrence_workspace;
        if self.value_pass {
            let normalizer = self
                .partial
                .as_ref()
                .ok_or_else(|| Error::backend("attention needs its normalization pass"))?;
            let next = (|| {
                let exponent = scores.broadcast_sub(&normalizer.maximum.value)?;
                let probabilities = visible
                    .gt(0.)?
                    .where_cond(
                        &exponent,
                        &NativeTensor::full(f32::NEG_INFINITY, scores.shape(), scores.device())?,
                    )?
                    .exp()?
                    .broadcast_div(&safe_mass(&normalizer.mass.value)?)?
                    .to_dtype(dtype)?
                    .to_dtype(product_dtype)?;
                let next = product(&probabilities, &values, false)?;
                match &self.value {
                    Some(previous) => previous.add(&next),
                    None => Ok(next),
                }
            })()
            .map_err(Error::other_source)?;
            // The normalization partial survives the value sweep. Adding a product
            // keeps the preceding value, this product and their sum live.
            let product_bytes = (next.elem_count() * next.dtype().size_in_bytes()) as u64;
            recurrence_workspace = CandleCacheStorage::bytes(&normalizer.maximum)
                .saturating_add(CandleCacheStorage::bytes(&normalizer.mass))
                .saturating_add(CandleCacheStorage::bytes(&normalizer.weighted_values))
                .saturating_add(product_bytes.saturating_mul(if self.value.is_some() {
                    3
                } else {
                    1
                }));
            self.value = Some(next);
        } else {
            let maximum = CandleTensor::wrap(scores.max_keepdim(D::Minus1))?;
            let weights = scores
                .broadcast_sub(&maximum.value)
                .and_then(|x| x.exp())
                .and_then(|x| x.mul(&visible))
                .map_err(Error::other_source)?;
            let mass = CandleTensor::wrap(weights.sum_keepdim(D::Minus1))?;
            let weighted_values = CandleTensor::wrap(if self.rounded {
                NativeTensor::zeros(
                    (batch, heads, queries, values.dims()[3]),
                    compute,
                    &queue.device,
                )
            } else {
                product(&weights, &values, false)
            })?;
            recurrence_workspace = softmax_partial_workspace(
                CandleCacheStorage::bytes(&maximum),
                CandleCacheStorage::bytes(&weighted_values),
                self.partial.is_some() || self.sinks.is_some(),
            );
            let partial = SoftmaxPartial {
                maximum,
                mass,
                weighted_values,
            };
            self.partial = Some(match self.partial.as_ref() {
                None => partial,
                Some(previous) => merge_softmax(
                    previous,
                    &partial,
                    queue,
                    |left, right, _| CandleTensor::wrap(left.value.broadcast_maximum(&right.value)),
                    |value, _| CandleTensor::wrap(value.value.exp()),
                )?,
            });
        }
        Ok(scratch.saturating_add(recurrence_workspace))
    }
}

impl CacheAttentionAccumulator<CandleTensor, CandleContext> for CandlePagedAttention {
    fn scan(&self) -> AttentionScan {
        if self.ordered.is_some() {
            AttentionScan::MaximumThenMassThenValues
        } else if self.rounded {
            AttentionScan::OnlineThenValues
        } else {
            AttentionScan::Online
        }
    }

    fn begin_pass(&mut self, index: usize, queue: &CandleContext) -> Result<(), BackendFailure> {
        if let Some(ordered) = &mut self.ordered {
            return ordered.begin_pass(index, self.geometry.context_end);
        }
        if index != 1 || !self.rounded || self.value_pass || self.partial.is_none() {
            return Err(BackendFailure::invalid_input(
                "invalid paged attention normalization pass",
            ));
        }
        self.merge_sink(queue).map_err(BackendFailure::from_error)?;
        self.value_pass = true;
        Ok(())
    }

    fn accumulate(
        &mut self,
        _: CacheAttentionInput,
        positions: Range<i64>,
        tensors: [&CandleTensor; 2],
        queue: &CandleContext,
        _retention: impl Sized + 'static,
    ) -> Result<u64, BackendFailure> {
        let accumulated = (|| {
            if let Some(suffix) = self.geometry.transient_context_start {
                let mut peak = 0;
                for selection in
                    retained_page_ranges(positions.clone(), self.geometry.prefix, suffix)
                {
                    peak = peak.max(self.accumulate_page(
                        positions.clone(),
                        selection,
                        tensors,
                        queue,
                    )?);
                }
                Ok(peak)
            } else {
                self.accumulate_page(positions.clone(), positions, tensors, queue)
            }
        })();
        if let Err(error) = queue.synchronize() {
            queue.quarantine((
                _retention,
                tensors.map(Clone::clone),
                self.queries.clone(),
                self.mask.clone(),
                self.sinks.clone(),
                self.relative.take(),
                self.partial.take(),
                self.value.take(),
                self.ordered.take(),
            ));
            return Err(error);
        }
        accumulated.map_err(BackendFailure::from_error)
    }

    fn finish(mut self, queue: &CandleContext) -> Result<CandleTensor, BackendFailure> {
        if let Some(ordered) = self.ordered {
            return ordered.finish(self.geometry.context_end, queue);
        }
        let needs_completion = self.sinks.is_some() || self.relative.is_some();
        let result = (|| {
            let value = if self.rounded {
                self.value.as_ref().cloned().ok_or_else(|| {
                    BackendFailure::invalid_input("missing paged attention value pass")
                })?
            } else {
                self.merge_sink(queue).map_err(BackendFailure::from_error)?;
                let partial = self
                    .partial
                    .as_ref()
                    .ok_or_else(|| BackendFailure::invalid_input("empty paged attention scan"))?;
                (|| {
                    let mass = &partial.mass.value;
                    let safe_mass = mass
                        .gt(0.)?
                        .where_cond(mass, &NativeTensor::ones_like(mass)?)?;
                    partial.weighted_values.value.broadcast_div(&safe_mass)
                })()
                .map_err(BackendFailure::from_error)?
            };
            CandleTensor::wrap(value.to_dtype(self.output_dtype))
                .map_err(BackendFailure::from_error)
        })();
        if needs_completion {
            if let Err(error) = queue.synchronize() {
                queue.quarantine((
                    self.sinks,
                    self.relative,
                    self.queries,
                    self.partial,
                    self.value,
                    result.ok(),
                ));
                return Err(error);
            }
        }
        result
    }
}

impl oi_kit_inference_core::cache::mechanisms::CompressedCacheStorage for CandleCacheStorage {}

/// Single-pass FP32 online attention over already selected key and value blocks.
pub struct CandleBlockwiseAttention {
    attention: CandlePagedAttention,
    last_end: i64,
}

impl oi_kit_inference_nn::BlockwiseAttentionBackend for CandleNeuralBackend {
    type BlockwiseAccumulator = CandleBlockwiseAttention;

    fn begin_blockwise_attention(
        spec: oi_kit_inference_nn::BlockwiseAttentionSpec<'_, CandleTensor>,
        queue: &CandleContext,
    ) -> Result<Self::BlockwiseAccumulator, Error> {
        let (_, heads, queries, _) = spec.queries.value.dims4().map_err(Error::other_source)?;
        if !spec.scale.is_finite()
            || spec.scale <= 0.0
            || spec.query_start < 0
            || spec
                .query_start
                .checked_add(queries as i64)
                .is_none_or(|end| end > spec.context_end)
            || spec.prefix_tokens < 0
            || spec.prefix_tokens > spec.context_end
            || spec.sliding_window.is_some_and(|window| window <= 0)
            || spec
                .sinks
                .is_some_and(|value| value.value.elem_count() != heads)
            || !supports_paged_float(spec.queries.value.dtype(), queue)
        {
            return Err(Error::backend(
                "invalid blockwise attention geometry or precision",
            ));
        }
        let mut attention = CandlePagedAttention::new(
            PagedAttentionOperands {
                queries: spec.queries,
                scale: spec.scale,
                mask: spec.mask,
                sinks: spec.sinks,
                softcap: None,
                arithmetic: spec.arithmetic,
            },
            PagedAttentionGeometry {
                query_start: spec.query_start,
                context_end: spec.context_end,
                window: spec.sliding_window,
                prefix: spec.prefix_tokens,
                transient_context_start: None,
            },
            queue,
        )?;
        if spec.arithmetic == oi_kit_inference_nn::AttentionArithmetic::Fused {
            attention.ordered = None;
            attention.bf16_scores = false;
            attention.rounded = false;
        }
        Ok(CandleBlockwiseAttention {
            attention,
            last_end: 0,
        })
    }

    fn blockwise_attention_passes(accumulator: &Self::BlockwiseAccumulator) -> usize {
        accumulator.attention.scan().passes()
    }

    fn begin_blockwise_attention_pass(
        accumulator: &mut Self::BlockwiseAccumulator,
        pass: usize,
        context: &CandleContext,
    ) -> Result<(), Error> {
        accumulator.attention.begin_pass(pass, context)?;
        accumulator.last_end = 0;
        Ok(())
    }

    fn accumulate_blockwise_attention(
        accumulator: &mut Self::BlockwiseAccumulator,
        start: i64,
        end: i64,
        keys: CandleTensor,
        values: CandleTensor,
        context: &CandleContext,
    ) -> Result<u64, Error> {
        if start < accumulator.last_end
            || end <= start
            || end > accumulator.attention.geometry.context_end
        {
            return Err(Error::backend(
                "blockwise attention blocks must be ordered within the selected context",
            ));
        }
        let width = i32::try_from(end - start).map_err(Error::from)?;
        if keys.shape().get(2) != Some(&width) || values.shape().get(2) != Some(&width) {
            return Err(Error::backend(
                "blockwise attention tensor length differs from its position range",
            ));
        }
        let scratch = accumulator.attention.accumulate_page(
            start..end,
            start..end,
            [&keys, &values],
            context,
        )?;
        accumulator.last_end = end;
        Ok(scratch)
    }

    fn finish_blockwise_attention(
        accumulator: Self::BlockwiseAccumulator,
        context: &CandleContext,
    ) -> Result<CandleTensor, Error> {
        accumulator.attention.finish(context).map_err(Error::from)
    }
}
