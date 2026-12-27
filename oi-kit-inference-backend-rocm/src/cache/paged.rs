//! Attention over pages selected by the portable paged cache, selected
//! reads, and blockwise attention over reconstructed blocks.
//!
//! Paged attention writes each page's scores (scale folded into the
//! product, then softcap, mask and visibility, as resident attention
//! applies them) into its columns of one score buffer, so the softmax over
//! the buffer is resident attention's softmax over the same row; then each
//! page's probabilities multiply its values, accumulated in F32. Where the
//! portable reference rounds probabilities to the input dtype (InputScores,
//! and BF16 scores) the scan sweeps the pages twice, scores then values, as
//! the reference does; otherwise it sweeps once, keeps each value page until
//! `finish` (reported as scratch) and does the value products there, so
//! page leasing and residency follow the reference's access order. Per page that is
//! one product in the first sweep and one product (plus casts of the
//! page's probabilities and values to F32 for F16 and BF16) in the second;
//! pages whose keys every query sees need no mask. The value products of
//! all pages accumulate in one F32 sum rounded once, as resident attention
//! rounds its value product once.
//!
//! The page lease passed with each page is released as soon as the work
//! reading the page is enqueued. That is safe without waiting: a page is
//! never written after it is sealed, and its device buffer returns to the
//! allocator only after every enqueued read of it completed. Until then the
//! allocator reports the bytes as retiring rather than active.

use std::ops::Range;

use oi_kit_inference_core::{
    cache::mechanisms::{
        AttentionScan, BlockAttentionStorage, CacheAttentionAccumulator, CacheAttentionInput,
        CacheReadSubmission, CompressedCacheStorage, LiveCacheReadSubmissionBackend,
        LiveCacheSelectedReadBackend, PagedAttentionGeometry, PagedAttentionOperands,
        PagedKeyValueStorage,
    },
    BackendFailure,
};
use oi_kit_inference_nn::{
    mechanism_memory::{MechanismInvocation, MechanismMemoryContract},
    paged_attention::{mask_columns, retained_page_ranges},
    AttentionArithmetic, BlockwiseAttentionSpec, Error, IndexedAttentionInput,
    RelativeAttentionInput, Tensor,
};
use saferocm::{array::ReduceOp, Array, BinaryOp, DType, Scalar, UnaryOp};

use super::{invalid, native, payload_bytes, tensor, RocmCacheStorage};
use crate::{error, into_failure, RocmContext, RocmNeuralBackend, RocmTensor};

impl LiveCacheSelectedReadBackend for RocmCacheStorage {
    fn copy_token_slice(
        tensor: &RocmTensor,
        axis: usize,
        range: Range<i32>,
        queue: &RocmContext,
        retention: impl Sized + 'static,
    ) -> Result<RocmTensor, BackendFailure> {
        use oi_kit_inference_core::cache::mechanisms::{LiveCacheAppendBackend, LiveCacheBackend};
        let slice = Self::slice_tokens(tensor, axis, range, queue)?;
        let copy = Self::copy_tensor(&slice, queue)?;
        drop(retention);
        Ok(copy)
    }

    fn gather_token_rows(
        tensors: [&RocmTensor; 2],
        batch: i32,
        rows: &[i32],
        queue: &RocmContext,
        retention: impl Sized + 'static,
    ) -> Result<[RocmTensor; 2], BackendFailure> {
        queue.check_healthy()?;
        let end = batch
            .checked_add(1)
            .ok_or_else(|| invalid("batch index overflow"))?;
        let count = i32::try_from(rows.len()).map_err(|_| invalid("too many cache rows"))?;
        let indices = RocmTensor::from_i32_slice(rows, &[count], queue).map_err(into_failure)?;
        let gather = |tensor: &RocmTensor| -> Result<RocmTensor, BackendFailure> {
            use oi_kit_inference_core::cache::mechanisms::LiveCacheAppendBackend;
            Self::slice_tokens(tensor, 0, batch..end, queue)?
                .take_axis(&indices, 2, queue)
                .map_err(into_failure)
        };
        let output = [gather(tensors[0])?, gather(tensors[1])?];
        drop(retention);
        Ok(output)
    }
}

/// A cache read scope: the source owner is released once the reads are
/// enqueued (see the module documentation).
pub struct RocmCacheRead<R: 'static> {
    context: RocmContext,
    retention: R,
}

impl<R: 'static> CacheReadSubmission for RocmCacheRead<R> {
    /// Never waits; reports a failure the context already observed.
    fn settle(self) -> Result<(), BackendFailure> {
        drop(self.retention);
        self.context.check_healthy()
    }
}

impl LiveCacheReadSubmissionBackend for RocmCacheStorage {
    fn begin_cache_read(
        queue: &RocmContext,
        retention: impl Sized + 'static,
    ) -> Result<impl CacheReadSubmission, BackendFailure> {
        queue.check_healthy()?;
        Ok(RocmCacheRead {
            context: queue.clone(),
            retention,
        })
    }
}

/// Whether every query in `query_start..query_start + queries` sees every
/// key of `keys` under causal visibility with an optional window and an
/// always-visible prefix.
fn fully_visible(
    query_start: i64,
    queries: i64,
    keys: &Range<i64>,
    window: Option<i32>,
    prefix: i64,
) -> bool {
    let causal = keys.end - 1 <= query_start;
    let windowed = window.is_none_or(|window| {
        keys.end <= prefix || keys.start >= query_start + queries - 1 - i64::from(window - 1)
    });
    causal && windowed
}

/// Bool `[queries, keys]`: key `k` is visible to query `q` when `k <= q`
/// and, with a window, `k < prefix` or `k >= q - (window - 1)`.
fn visibility(
    query_start: i64,
    queries: usize,
    keys: &Range<i64>,
    window: Option<i32>,
    prefix: i64,
    context: &RocmContext,
) -> Result<Array, BackendFailure> {
    let stream = context.stream();
    let fail = native(context, "paged attention visibility");
    let width = (keys.end - keys.start) as usize;
    let query = Array::arange(stream, DType::I64, query_start, 1, queries)
        .and_then(|query| query.reshape(&[queries, 1]))
        .map_err(&fail)?;
    let key = Array::arange(stream, DType::I64, keys.start, 1, width)
        .and_then(|key| key.reshape(&[1, width]))
        .map_err(&fail)?;
    let causal = key.binary(stream, BinaryOp::Le, &query).map_err(&fail)?;
    let Some(window) = window else {
        return Ok(causal);
    };
    let recent = query
        .binary_scalar(stream, BinaryOp::Sub, Scalar::I64(i64::from(window - 1)))
        .and_then(|earliest| key.binary(stream, BinaryOp::Ge, &earliest))
        .map_err(&fail)?;
    let pinned = key
        .binary_scalar(stream, BinaryOp::Lt, Scalar::I64(prefix))
        .map_err(&fail)?;
    pinned
        .binary(stream, BinaryOp::Or, &recent)
        .and_then(|allowed| causal.binary(stream, BinaryOp::And, &allowed))
        .map_err(&fail)
}

/// Writes `-inf` into `scores` where `visible` is false, in place.
fn hide_in_place(
    scores: &mut Array,
    visible: &Array,
    context: &RocmContext,
) -> Result<(), BackendFailure> {
    let stream = context.stream();
    let fail = native(context, "paged attention mask");
    let hidden =
        Array::full(stream, scores.dtype(), &[], Scalar::from(f64::NEG_INFINITY)).map_err(&fail)?;
    let source = scores.clone();
    visible
        .where_into(stream, &source, &hidden, scores)
        .map_err(&fail)?;
    Ok(())
}

/// Shapes shared by paged and blockwise attention.
struct Geometry {
    batch: usize,
    heads: usize,
    key_heads: usize,
    queries: usize,
    width: usize,
}

impl Geometry {
    fn of(queries: &RocmTensor, sinks: Option<&RocmTensor>) -> Result<Self, BackendFailure> {
        let &[batch, heads, query_len, width] = queries.shape() else {
            return Err(invalid("paged attention requires rank-four queries"));
        };
        if batch < 0 || heads <= 0 || query_len < 0 || width < 0 {
            return Err(invalid("invalid paged attention query geometry"));
        }
        if sinks.is_some_and(|sinks| sinks.shape() != [heads]) {
            return Err(invalid("attention sinks must match heads"));
        }
        Ok(Self {
            batch: batch as usize,
            heads: heads as usize,
            key_heads: 0,
            queries: query_len as usize,
            width: width as usize,
        })
    }

    fn group(&self) -> usize {
        self.heads / self.key_heads
    }

    /// Binds the key/value heads of the first block and checks later ones.
    fn check_block(
        &mut self,
        keys: &RocmTensor,
        values: &RocmTensor,
    ) -> Result<usize, BackendFailure> {
        let (&[kb, kh, kt, kd], &[vb, vh, vt, _]) = (keys.shape(), values.shape()) else {
            return Err(invalid("cache pages must be rank four"));
        };
        let valid = kb as usize == self.batch
            && vb == kb
            && vh == kh
            && vt == kt
            && kd as usize == self.width
            && kh > 0
            && self.heads.is_multiple_of(kh as usize)
            && (self.key_heads == 0 || self.key_heads == kh as usize);
        if !valid {
            return Err(invalid("cache page geometry differs from the queries"));
        }
        self.key_heads = kh as usize;
        Ok(kt as usize)
    }
}

fn work_dtype(dtype: DType, arithmetic: AttentionArithmetic) -> Result<DType, BackendFailure> {
    if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
        return Err(BackendFailure::unsupported(
            "paged attention requires F16, BF16 or F32 tensors",
        ));
    }
    Ok(if arithmetic.uses_float32() {
        DType::F32
    } else {
        dtype
    })
}

fn cast(array: &Array, dtype: DType, context: &RocmContext) -> Result<Array, BackendFailure> {
    if array.dtype() == dtype {
        return Ok(array.clone());
    }
    array
        .cast(context.stream(), dtype)
        .map_err(native(context, "paged attention cast"))
}

/// One page's selected range and its first score column.
struct Columns {
    page: Range<i64>,
    selected: Range<i64>,
    column: usize,
}

/// A page's positions, keys and values.
type Page = (Range<i64>, RocmTensor, RocmTensor);

/// The single-decode-query path: pages are copied into one position-major
/// key and one value buffer of the whole context as they arrive, two pages
/// per launch, and attended in one launch in `finish`.
struct Gathered {
    /// The queries as given.
    queries: RocmTensor,
    /// `[1, context, key_heads, width]` keys and values, allocated at the
    /// first page.
    buffers: Option<(Array, Array)>,
    /// Pages not copied yet, at most half of `MAX_COPY_PAIRS`.
    pending: Vec<Page>,
    /// Positions of every page taken, in order.
    ranges: Vec<Range<i64>>,
}

impl Gathered {
    fn end(&self) -> i64 {
        self.ranges.last().map_or(0, |range| range.end)
    }
}

struct RocmPagedAttention {
    context: RocmContext,
    geometry: Geometry,
    queries: RocmTensor,
    output: DType,
    work: DType,
    scale: f32,
    softcap: Option<f32>,
    mask: Option<RocmTensor>,
    sinks: Option<RocmTensor>,
    scan: PagedAttentionGeometry,
    /// `[batch, heads, queries, capacity]` in the work dtype.
    scores: Option<Array>,
    columns: Vec<Columns>,
    used: usize,
    probabilities: Option<Array>,
    cursor: usize,
    /// `[batch, key_heads, group * queries, value_width]` in F32.
    values: Option<Array>,
    /// Whether the scan sweeps the pages twice; otherwise the value pages
    /// of the single sweep are kept until `finish`.
    two_sweeps: bool,
    /// Value pages of a single sweep, in scan order.
    kept: Vec<(Range<i64>, RocmTensor)>,
    /// For one decode query at the end of the context, the gathered
    /// context (see [`Gathered`]); `None` once a page does not continue it.
    gathered: Option<Gathered>,
    /// Index of the current sweep.
    pass: usize,
}

impl RocmPagedAttention {
    fn new(
        operands: PagedAttentionOperands<'_, RocmTensor>,
        scan: PagedAttentionGeometry,
        context: &RocmContext,
    ) -> Result<Self, BackendFailure> {
        context.check_healthy()?;
        if !operands.scale.is_finite()
            || operands
                .softcap
                .is_some_and(|cap| !cap.is_finite() || cap <= 0.)
            || scan.window.is_some_and(|window| window <= 0)
        {
            return Err(invalid("invalid paged attention scale, softcap or window"));
        }
        let geometry = Geometry::of(operands.queries, operands.sinks)?;
        let dtype = operands.queries.array().dtype();
        let work = work_dtype(dtype, operands.arithmetic)?;
        // The same sweeps as the portable reference: a second one only where
        // probabilities are rounded to the input dtype.
        let two_sweeps =
            oi_kit_inference_nn::paged_attention::requires_value_pass(operands.arithmetic)
                || (dtype == DType::BF16 && !operands.arithmetic.uses_float32());
        let gathered = (geometry.queries == 1
            && geometry.batch == 1
            && scan.context_end > 0
            && scan.query_start == scan.context_end - 1
            && matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
            && operands.mask.is_none()
            && scan.transient_context_start.is_none()
            && (scan.window.is_none() || scan.prefix <= 0)
            && operands.sinks.is_none_or(|sinks| {
                matches!(sinks.dtype(), DType::F32 | DType::F16 | DType::BF16)
            }))
        .then(|| Gathered {
            queries: operands.queries.clone(),
            buffers: None,
            pending: Vec::new(),
            ranges: Vec::new(),
        });
        Ok(Self {
            context: context.clone(),
            geometry,
            queries: operands
                .queries
                .cast_dtype(work, context)
                .map_err(into_failure)?,
            output: dtype,
            work,
            scale: operands.scale,
            softcap: operands.softcap,
            mask: operands.mask.cloned(),
            sinks: operands.sinks.cloned(),
            scan,
            scores: None,
            columns: Vec::new(),
            used: 0,
            probabilities: None,
            cursor: 0,
            values: None,
            two_sweeps,
            kept: Vec::new(),
            gathered,
            pass: 0,
        })
    }

    fn score_columns(&self) -> usize {
        self.scores.as_ref().map_or(0, |scores| scores.shape()[3])
    }

    /// Makes room for `width` more columns plus a sink column.
    fn reserve(&mut self, width: usize) -> Result<(), BackendFailure> {
        let needed = self.used + width + 1;
        if needed <= self.score_columns() {
            return Ok(());
        }
        let initial = usize::try_from(self.scan.context_end.max(0)).unwrap_or(0) + 1;
        let capacity = needed
            .max(self.score_columns() * 2)
            .max(initial.min(needed * 2));
        let g = &self.geometry;
        let scores = Array::empty_on(
            self.context.stream(),
            self.work,
            &[g.batch, g.heads, g.queries, capacity],
        )
        .map_err(native(&self.context, "paged attention scores"))?;
        if let Some(previous) = &self.scores {
            if self.used > 0 {
                let mut destination = scores
                    .narrow(3, 0, self.used)
                    .map_err(native(&self.context, "paged attention scores"))?;
                previous
                    .narrow(3, 0, self.used)
                    .and_then(|used| used.copy_into(self.context.stream(), &mut destination))
                    .map_err(native(&self.context, "paged attention scores"))?;
            }
        }
        self.scores = Some(scores);
        Ok(())
    }

    fn grouped(&self, array: &Array) -> Result<Array, BackendFailure> {
        let g = &self.geometry;
        let shape = array.shape();
        array
            .reshape(&[g.batch, g.key_heads, g.group() * g.queries, shape[3]])
            .map_err(native(&self.context, "paged attention grouping"))
    }

    fn page_scores(
        &mut self,
        page: &Range<i64>,
        selected: Range<i64>,
        keys: &RocmTensor,
    ) -> Result<(), BackendFailure> {
        let context = self.context.clone();
        let stream = context.stream();
        let fail = native(&context, "paged attention scores");
        let width = (selected.end - selected.start) as usize;
        let offset = (selected.start - page.start) as usize;
        self.reserve(width)?;
        let column = self.used;
        let scores = self.scores.as_ref().expect("reserved");
        let mut view = scores.narrow(3, column, width).map_err(&fail)?;
        let mut grouped = self.grouped(&view)?;
        let queries = self
            .queries
            .array()
            .reshape(&[
                self.geometry.batch,
                self.geometry.key_heads,
                self.geometry.group() * self.geometry.queries,
                self.geometry.width,
            ])
            .or_else(|_| {
                self.queries.array().contiguous(stream).and_then(|q| {
                    q.reshape(&[
                        self.geometry.batch,
                        self.geometry.key_heads,
                        self.geometry.group() * self.geometry.queries,
                        self.geometry.width,
                    ])
                })
            })
            .map_err(&fail)?;
        let keys = keys
            .array()
            .narrow(2, offset, width)
            .map_err(&fail)
            .and_then(|keys| cast(&keys, self.work, &context))?;
        let keys_t = keys.transpose(2, 3).map_err(&fail)?;
        context
            .gemm()
            .array_matmul_into(stream, &queries, &keys_t, &mut grouped, self.scale, 0.0)
            .map_err(&fail)?;
        drop(grouped);
        if let Some(cap) = self.softcap {
            let wide =
                RocmTensor::from_array(cast(&view, DType::F32, &context)?).map_err(into_failure)?;
            let capped =
                oi_kit_inference_nn::arithmetic::softcap_attention_scores(&wide, cap, &context)
                    .map_err(into_failure)?;
            capped.array().cast_into(stream, &mut view).map_err(&fail)?;
        }
        if let Some(mask) = &self.mask {
            let mask_width = *mask
                .shape()
                .last()
                .ok_or_else(|| invalid("attention mask lacks a key axis"))?;
            let columns = mask_columns(
                selected.clone(),
                self.scan.context_end - i64::from(mask_width),
                mask_width,
            )
            .map_err(into_failure)?;
            let last = mask.shape().len() - 1;
            let slice = mask
                .array()
                .narrow(last, columns.start as usize, width)
                .map_err(&fail)?;
            if matches!(slice.dtype(), DType::Bool | DType::U8) {
                let visible = match slice.dtype() {
                    DType::Bool => slice,
                    _ => slice
                        .binary_scalar(stream, BinaryOp::Ne, Scalar::I64(0))
                        .map_err(&fail)?,
                };
                hide_in_place(&mut view, &visible, &context)?;
            } else {
                let additive = cast(&slice, self.work, &context)?;
                let source = view.clone();
                source
                    .binary_into(stream, BinaryOp::Add, &additive, &mut view)
                    .map_err(&fail)?;
            }
        }
        let g = &self.geometry;
        if self.scan.transient_context_start.is_none()
            && !fully_visible(
                self.scan.query_start,
                g.queries as i64,
                &selected,
                self.scan.window,
                self.scan.prefix,
            )
        {
            let visible = visibility(
                self.scan.query_start,
                g.queries,
                &selected,
                self.scan.window,
                self.scan.prefix,
                &context,
            )?;
            hide_in_place(&mut view, &visible, &context)?;
        }
        self.columns.push(Columns {
            page: page.clone(),
            selected,
            column,
        });
        self.used += width;
        Ok(())
    }

    fn page_values(
        &mut self,
        page: &Range<i64>,
        values: &RocmTensor,
    ) -> Result<(), BackendFailure> {
        let context = self.context.clone();
        let stream = context.stream();
        let fail = native(&context, "paged attention values");
        let Columns {
            page: recorded,
            selected,
            column,
        } = self
            .columns
            .get(self.cursor)
            .ok_or_else(|| invalid("paged attention value sweep exceeds its pages"))?;
        if recorded != page {
            return Err(invalid("paged attention sweeps differ in their pages"));
        }
        let (selected, column) = (selected.clone(), *column);
        self.cursor += 1;
        let width = (selected.end - selected.start) as usize;
        let offset = (selected.start - page.start) as usize;
        let probabilities = self
            .probabilities
            .as_ref()
            .ok_or_else(|| invalid("paged attention needs its score sweep"))?;
        let probabilities = probabilities.narrow(3, column, width).map_err(&fail)?;
        let probabilities = self.grouped(&probabilities)?;
        // Probabilities and values of the work dtype widen exactly to F32,
        // so every page's products accumulate in one F32 sum that is
        // rounded once in `finish`, as resident attention rounds its
        // value product once.
        let probabilities = cast(&probabilities, DType::F32, &context)?;
        let values = values
            .array()
            .narrow(2, offset, width)
            .map_err(&fail)
            .and_then(|values| cast(&values, DType::F32, &context))?;
        match &mut self.values {
            Some(accumulated) => context
                .gemm()
                .array_matmul_into(stream, &probabilities, &values, accumulated, 1.0, 1.0)
                .map(drop),
            None => context
                .gemm()
                .array_matmul(stream, &probabilities, &values)
                .map(|(product, _)| self.values = Some(product)),
        }
        .map_err(&fail)?;
        Ok(())
    }

    fn normalize(&mut self) -> Result<(), BackendFailure> {
        let context = self.context.clone();
        let stream = context.stream();
        let fail = native(&context, "paged attention softmax");
        if self.used == 0 {
            return Err(invalid("empty paged attention scan"));
        }
        let scores = self.scores.as_ref().expect("scores of a nonempty scan");
        let g = &self.geometry;
        let mut columns = self.used;
        if let Some(sinks) = &self.sinks {
            let sink = cast(sinks.array(), self.work, &context)?
                .reshape(&[1, g.heads, 1, 1])
                .map_err(&fail)?;
            let mut destination = scores.narrow(3, self.used, 1).map_err(&fail)?;
            sink.copy_into(stream, &mut destination).map_err(&fail)?;
            columns += 1;
        }
        let probabilities = scores
            .narrow(3, 0, columns)
            .and_then(|scores| scores.softmax(stream, 3))
            .map_err(&fail)?;
        self.probabilities = Some(probabilities);
        Ok(())
    }

    fn scratch(&self) -> u64 {
        let bytes = |array: &Option<Array>| {
            array.as_ref().map_or(0, |array| {
                (array.element_count() * array.dtype().size()) as u64
            })
        };
        let kept: u64 = self
            .kept
            .iter()
            .map(|(_, values)| payload_bytes(values))
            .sum();
        let gathered: u64 = self.gathered.as_ref().map_or(0, |gathered| {
            let buffers = gathered.buffers.as_ref().map_or(0, |(keys, values)| {
                ((keys.element_count() + values.element_count()) * keys.dtype().size()) as u64
            });
            let pending: u64 = gathered
                .pending
                .iter()
                .map(|(_, keys, values)| payload_bytes(keys) + payload_bytes(values))
                .sum();
            buffers + pending
        });
        bytes(&self.scores) + bytes(&self.probabilities) + bytes(&self.values) + kept + gathered
    }

    /// Takes one page into the gathered context: `false` when it does not
    /// continue it (another dtype or width, or not the next positions).
    fn gather(
        &mut self,
        positions: &Range<i64>,
        keys: &RocmTensor,
        values: &RocmTensor,
    ) -> Result<bool, BackendFailure> {
        let context = self.context.clone();
        let fail = native(&context, "paged decode attention");
        let (key_heads, width) = (self.geometry.key_heads, self.geometry.width);
        let length = self.scan.context_end as usize;
        let Some(gathered) = &mut self.gathered else {
            return Ok(false);
        };
        let dtype = gathered.queries.array().dtype();
        let value_width = values.shape()[3] as usize;
        if positions.start != gathered.end()
            || positions.end > self.scan.context_end
            || keys.array().dtype() != dtype
            || values.array().dtype() != dtype
            || gathered
                .buffers
                .as_ref()
                .is_some_and(|(_, buffer)| buffer.shape()[3] != value_width)
        {
            return Ok(false);
        }
        if gathered.buffers.is_none() {
            // Position-major buffers, so each page's destination is one
            // contiguous span; attention reads them through transposed views.
            let buffer = |width: usize| {
                Array::empty_on(context.stream(), dtype, &[1, length, key_heads, width])
                    .map_err(&fail)
            };
            gathered.buffers = Some((buffer(width)?, buffer(value_width)?));
        }
        gathered.ranges.push(positions.clone());
        gathered
            .pending
            .push((positions.clone(), keys.clone(), values.clone()));
        if gathered.pending.len() * 2 >= saferocm::array::MAX_COPY_PAIRS {
            Self::flush(gathered, &context)?;
        }
        Ok(true)
    }

    /// Copies the pending pages into the gathered buffers in one launch.
    fn flush(gathered: &mut Gathered, context: &RocmContext) -> Result<(), BackendFailure> {
        let fail = native(context, "paged decode attention");
        let pages = std::mem::take(&mut gathered.pending);
        let Some((keys, values)) = &gathered.buffers else {
            return Ok(());
        };
        if pages.is_empty() {
            return Ok(());
        }
        let mut destinations = Vec::with_capacity(pages.len() * 2);
        for (positions, _, _) in &pages {
            destinations.push(position_view(keys, positions).map_err(&fail)?);
            destinations.push(position_view(values, positions).map_err(&fail)?);
        }
        let mut pairs: Vec<(&Array, &mut Array)> = pages
            .iter()
            .flat_map(|(_, keys, values)| [keys.array(), values.array()])
            .zip(destinations.iter_mut())
            .collect();
        Array::copy_pairs(context.stream(), &mut pairs).map_err(&fail)?;
        Ok(())
    }

    /// Leaves the gathered path: scores every gathered page from views of
    /// the gathered buffers and returns those pages, with value views.
    fn degrade(&mut self) -> Result<Vec<Page>, BackendFailure> {
        let Some(mut gathered) = self.gathered.take() else {
            return Ok(Vec::new());
        };
        let context = self.context.clone();
        Self::flush(&mut gathered, &context)?;
        let fail = native(&context, "paged decode attention");
        let mut pages = Vec::with_capacity(gathered.ranges.len());
        if let Some((keys, values)) = &gathered.buffers {
            for range in &gathered.ranges {
                let view =
                    |buffer: &Array| position_view(buffer, range).map_err(&fail).and_then(tensor);
                pages.push((range.clone(), view(keys)?, view(values)?));
            }
        }
        for (positions, keys, _) in &pages {
            self.page_scores(positions, positions.clone(), keys)?;
        }
        Ok(pages)
    }

    /// Attention of the decode query over the gathered context in one
    /// launch of the decode attention kernel, exactly as resident attention
    /// attends the same keys, once the pages covered the whole context.
    fn gathered_decode(&self, gathered: Gathered) -> Result<RocmTensor, BackendFailure> {
        let context = &self.context;
        let stream = context.stream();
        let fail = native(context, "paged decode attention");
        let (keys, values) = gathered
            .buffers
            .ok_or_else(|| invalid("paged decode attention without pages"))?;
        let keys = keys.transpose(1, 2).map_err(&fail)?;
        let values = values.transpose(1, 2).map_err(&fail)?;
        let end = self.scan.context_end;
        let first_visible = self
            .scan
            .window
            .map_or(0, |window| (end - i64::from(window)).max(0) as usize);
        let (output, form) = gathered
            .queries
            .array()
            .decode_attention(
                stream,
                &keys,
                &values,
                &saferocm::array::DecodeAttentionParams {
                    scale: self.scale,
                    softcap: self.softcap,
                    mask: None,
                    first_visible,
                    sinks: self.sinks.as_ref().map(RocmTensor::array),
                    work: self.work,
                },
            )
            .map_err(&fail)?;
        crate::attention::record_decode_form(form);
        tensor(output)
    }
}

/// The span of `positions` in a position-major gathered buffer, as a
/// `[1, key_heads, len, width]` view like a page.
fn position_view(buffer: &Array, positions: &Range<i64>) -> saferocm::Result<Array> {
    buffer
        .narrow(
            1,
            positions.start as usize,
            (positions.end - positions.start) as usize,
        )
        .and_then(|span| span.transpose(1, 2))
}

impl CacheAttentionAccumulator<RocmTensor, RocmContext> for RocmPagedAttention {
    fn scan(&self) -> AttentionScan {
        if self.two_sweeps {
            AttentionScan::OnlineThenValues
        } else {
            AttentionScan::Online
        }
    }

    fn begin_pass(&mut self, index: usize, queue: &RocmContext) -> Result<(), BackendFailure> {
        queue.check_healthy()?;
        if index != 1 || !self.two_sweeps || self.probabilities.is_some() || self.pass != 0 {
            return Err(invalid("invalid paged attention pass"));
        }
        self.pass = 1;
        if self.gathered.is_some() {
            return Ok(());
        }
        self.normalize()
    }

    fn accumulate(
        &mut self,
        _: CacheAttentionInput,
        positions: Range<i64>,
        tensors: [&RocmTensor; 2],
        queue: &RocmContext,
        retention: impl Sized + 'static,
    ) -> Result<u64, BackendFailure> {
        queue.check_healthy()?;
        if !queue.same_context(&self.context) {
            return Err(invalid("paged attention pages must use one context"));
        }
        let length = self.geometry.check_block(tensors[0], tensors[1])?;
        if positions.start < 0 || positions.end - positions.start != length as i64 {
            return Err(invalid("cache page length differs from its positions"));
        }
        if self.gathered.is_some() {
            if self.pass != 0 {
                drop(retention);
                return Ok(self.scratch());
            }
            match self.gather(&positions, tensors[0], tensors[1]) {
                Ok(true) => {
                    drop(retention);
                    return Ok(self.scratch());
                }
                Ok(false) => {
                    let pages = self.degrade()?;
                    if !self.two_sweeps {
                        self.kept.extend(
                            pages
                                .into_iter()
                                .map(|(positions, _, values)| (positions, values)),
                        );
                    }
                }
                Err(error) => return Err(error),
            }
        }
        let result = (|| {
            if self.probabilities.is_none() {
                let selections: Vec<Range<i64>> = match self.scan.transient_context_start {
                    Some(suffix) => {
                        retained_page_ranges(positions.clone(), self.scan.prefix, suffix).collect()
                    }
                    None => vec![positions.clone()],
                };
                for selected in selections {
                    self.page_scores(&positions, selected, tensors[0])?;
                }
                if !self.two_sweeps {
                    self.kept.push((positions.clone(), tensors[1].clone()));
                }
            } else {
                while self
                    .columns
                    .get(self.cursor)
                    .is_some_and(|columns| columns.page == positions)
                {
                    self.page_values(&positions, tensors[1])?;
                }
            }
            Ok(self.scratch())
        })();
        drop(retention);
        result
    }

    fn finish(mut self, queue: &RocmContext) -> Result<RocmTensor, BackendFailure> {
        queue.check_healthy()?;
        if let Some(mut gathered) = self.gathered.take() {
            if !gathered.ranges.is_empty() && gathered.end() == self.scan.context_end {
                Self::flush(&mut gathered, queue)?;
                return self.gathered_decode(gathered);
            }
            self.gathered = Some(gathered);
            let pages = self.degrade()?;
            self.normalize()?;
            for (positions, _, values) in &pages {
                while self
                    .columns
                    .get(self.cursor)
                    .is_some_and(|columns| columns.page == *positions)
                {
                    self.page_values(positions, values)?;
                }
            }
        } else if !self.two_sweeps {
            self.normalize()?;
            for (page, values) in std::mem::take(&mut self.kept) {
                while self
                    .columns
                    .get(self.cursor)
                    .is_some_and(|columns| columns.page == page)
                {
                    self.page_values(&page, &values)?;
                }
            }
        }
        if self.cursor != self.columns.len() {
            return Err(invalid("paged attention value sweep missed pages"));
        }
        let values = self
            .values
            .as_ref()
            .ok_or_else(|| invalid("missing paged attention value sweep"))?;
        let g = &self.geometry;
        let width = values.shape()[3];
        let output = values
            .reshape(&[g.batch, g.heads, g.queries, width])
            .map_err(native(queue, "paged attention output"))?;
        tensor(cast(&output, self.output, queue)?)
    }
}

impl BlockAttentionStorage for RocmCacheStorage {
    fn block_attention(
        operands: PagedAttentionOperands<'_, RocmTensor>,
        geometry: PagedAttentionGeometry,
        queue: &RocmContext,
    ) -> Result<impl CacheAttentionAccumulator<RocmTensor, RocmContext>, BackendFailure> {
        RocmPagedAttention::new(operands, geometry, queue)
    }
}

impl PagedKeyValueStorage for RocmCacheStorage {
    fn describe_paged_append(
        invocation: &MechanismInvocation,
    ) -> Result<MechanismMemoryContract, Error> {
        MechanismMemoryContract::unknown(invocation)
    }

    fn paged_relative_attention(
        _: &RelativeAttentionInput<'_, RocmTensor>,
        _: PagedAttentionGeometry,
        _: &RocmContext,
    ) -> Result<impl CacheAttentionAccumulator<RocmTensor, RocmContext>, BackendFailure> {
        Err::<RocmPagedAttention, _>(BackendFailure::unsupported(
            "relative attention is not available on ROCm",
        ))
    }

    fn indexed_positions(
        _: &IndexedAttentionInput<'_, RocmTensor>,
        _: i32,
        _: i32,
        _: &RocmContext,
    ) -> Result<Vec<Option<i32>>, BackendFailure> {
        Err(BackendFailure::unsupported(
            "indexed attention is not available on ROCm",
        ))
    }

    fn attend_indexed_row(
        _: &IndexedAttentionInput<'_, RocmTensor>,
        _: i32,
        _: i32,
        _: &[Option<i32>],
        _: Option<[RocmTensor; 2]>,
        _: &RocmContext,
    ) -> Result<RocmTensor, BackendFailure> {
        Err(BackendFailure::unsupported(
            "indexed attention is not available on ROCm",
        ))
    }
}

impl CompressedCacheStorage for RocmCacheStorage {}

/// Online softmax over reconstructed blocks, in F32: a running row maximum,
/// the row mass and the weighted values, rescaled when the maximum grows.
/// Only the current block's scores are live.
pub struct RocmBlockwiseAttention {
    context: RocmContext,
    geometry: Geometry,
    queries: Array,
    output: DType,
    scale: f32,
    mask: Option<RocmTensor>,
    sinks: Option<RocmTensor>,
    query_start: i64,
    context_end: i64,
    window: Option<i32>,
    prefix: i64,
    last_end: i64,
    /// `[b, h, s, 1]` maximum and mass, `[b, h, s, dv]` weighted values.
    state: Option<(Array, Array, Array)>,
}

impl RocmBlockwiseAttention {
    fn block(
        &mut self,
        start: i64,
        end: i64,
        keys: &RocmTensor,
        values: &RocmTensor,
    ) -> Result<u64, BackendFailure> {
        let context = self.context.clone();
        let stream = context.stream();
        let fail = native(&context, "blockwise attention");
        let width = self.geometry.check_block(keys, values)?;
        if width as i64 != end - start {
            return Err(invalid(
                "blockwise attention tensor length differs from its position range",
            ));
        }
        let g = &self.geometry;
        let (batch, heads, key_heads, queries) = (g.batch, g.heads, g.key_heads, g.queries);
        let rows = g.group() * queries;
        let grouped_queries = self
            .queries
            .reshape(&[batch, key_heads, rows, g.width])
            .or_else(|_| {
                self.queries
                    .contiguous(stream)
                    .and_then(|q| q.reshape(&[batch, key_heads, rows, g.width]))
            })
            .map_err(&fail)?;
        let keys = cast(keys.array(), DType::F32, &context)?;
        let values = cast(values.array(), DType::F32, &context)?;
        let mut scores = Array::empty_on(
            context.stream(),
            DType::F32,
            &[batch, key_heads, rows, width],
        )
        .map_err(&fail)?;
        context
            .gemm()
            .array_matmul_into(
                stream,
                &grouped_queries,
                &keys.transpose(2, 3).map_err(&fail)?,
                &mut scores,
                self.scale,
                0.0,
            )
            .map_err(&fail)?;
        let mut scores = scores
            .reshape(&[batch, heads, queries, width])
            .map_err(&fail)?;
        if let Some(mask) = &self.mask {
            let mask_width = *mask
                .shape()
                .last()
                .ok_or_else(|| invalid("attention mask lacks a key axis"))?;
            let columns = mask_columns(
                start..end,
                self.context_end - i64::from(mask_width),
                mask_width,
            )
            .map_err(into_failure)?;
            let last = mask.shape().len() - 1;
            let slice = mask
                .array()
                .narrow(last, columns.start as usize, width)
                .map_err(&fail)?;
            if matches!(slice.dtype(), DType::Bool | DType::U8) {
                let visible = match slice.dtype() {
                    DType::Bool => slice,
                    _ => slice
                        .binary_scalar(stream, BinaryOp::Ne, Scalar::I64(0))
                        .map_err(&fail)?,
                };
                hide_in_place(&mut scores, &visible, &context)?;
            } else {
                scores = scores
                    .binary(stream, BinaryOp::Add, &cast(&slice, DType::F32, &context)?)
                    .map_err(&fail)?;
            }
        }
        let keys_range = start..end;
        if !fully_visible(
            self.query_start,
            queries as i64,
            &keys_range,
            self.window,
            self.prefix,
        ) {
            let visible = visibility(
                self.query_start,
                queries,
                &keys_range,
                self.window,
                self.prefix,
                &context,
            )?;
            hide_in_place(&mut scores, &visible, &context)?;
        }
        let maximum = scores
            .reduce(stream, ReduceOp::Max, &[3], true)
            .and_then(|maximum| {
                maximum.binary_scalar(stream, BinaryOp::Max, Scalar::from(f64::from(f32::MIN)))
            })
            .map_err(&fail)?;
        let weights = scores
            .binary(stream, BinaryOp::Sub, &maximum)
            .and_then(|shifted| shifted.unary(stream, UnaryOp::Exp))
            .map_err(&fail)?;
        let mass = weights
            .reduce(stream, ReduceOp::Sum, &[3], true)
            .map_err(&fail)?;
        let value_width = values.shape()[3];
        let weighted = weights
            .reshape(&[batch, key_heads, rows, width])
            .and_then(|weights| {
                context
                    .gemm()
                    .array_matmul(stream, &weights, &values)
                    .map(|(product, _)| product)
            })
            .and_then(|product| product.reshape(&[batch, heads, queries, value_width]))
            .map_err(&fail)?;
        let scratch = (scores.element_count() * 2 + weighted.element_count()) as u64 * 4;
        self.state = Some(match self.state.take() {
            None => (maximum, mass, weighted),
            Some(previous) => merge(previous, (maximum, mass, weighted), &context)?,
        });
        self.last_end = end;
        Ok(scratch)
    }
}

/// Merges two online-softmax partials `(maximum, mass, weighted values)`.
fn merge(
    (old_maximum, old_mass, old_values): (Array, Array, Array),
    (new_maximum, new_mass, new_values): (Array, Array, Array),
    context: &RocmContext,
) -> Result<(Array, Array, Array), BackendFailure> {
    let stream = context.stream();
    let fail = native(context, "blockwise attention merge");
    let maximum = old_maximum
        .binary(stream, BinaryOp::Max, &new_maximum)
        .map_err(&fail)?;
    let rescale = |partial: &Array| {
        partial
            .binary(stream, BinaryOp::Sub, &maximum)
            .and_then(|shifted| shifted.unary(stream, UnaryOp::Exp))
    };
    let old_scale = rescale(&old_maximum).map_err(&fail)?;
    let new_scale = rescale(&new_maximum).map_err(&fail)?;
    let combine = |old: &Array, new: &Array| {
        old.binary(stream, BinaryOp::Mul, &old_scale)
            .and_then(|old| {
                new.binary(stream, BinaryOp::Mul, &new_scale)
                    .and_then(|new| old.binary(stream, BinaryOp::Add, &new))
            })
    };
    let mass = combine(&old_mass, &new_mass).map_err(&fail)?;
    let values = combine(&old_values, &new_values).map_err(&fail)?;
    Ok((maximum, mass, values))
}

impl oi_kit_inference_nn::BlockwiseAttentionBackend for RocmNeuralBackend {
    type BlockwiseAccumulator = RocmBlockwiseAttention;

    fn begin_blockwise_attention(
        spec: BlockwiseAttentionSpec<'_, RocmTensor>,
        context: &RocmContext,
    ) -> Result<RocmBlockwiseAttention, Error> {
        let geometry = Geometry::of(spec.queries, spec.sinks).map_err(Error::from)?;
        let dtype = spec.queries.array().dtype();
        if !spec.scale.is_finite()
            || spec.scale <= 0.0
            || spec.query_start < 0
            || spec
                .query_start
                .checked_add(geometry.queries as i64)
                .is_none_or(|end| end > spec.context_end)
            || spec.prefix_tokens < 0
            || spec.prefix_tokens > spec.context_end
            || spec.sliding_window.is_some_and(|window| window <= 0)
            || !matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
            || spec.arithmetic == AttentionArithmetic::InputScores
        {
            return Err(error::invalid(
                "invalid blockwise attention geometry or precision",
            ));
        }
        Ok(RocmBlockwiseAttention {
            context: context.clone(),
            geometry,
            queries: cast(spec.queries.array(), DType::F32, context).map_err(Error::from)?,
            output: dtype,
            scale: spec.scale,
            mask: spec.mask.cloned(),
            sinks: spec.sinks.cloned(),
            query_start: spec.query_start,
            context_end: spec.context_end,
            window: spec.sliding_window,
            prefix: spec.prefix_tokens,
            last_end: 0,
            state: None,
        })
    }

    fn blockwise_attention_passes(_: &RocmBlockwiseAttention) -> usize {
        1
    }

    fn begin_blockwise_attention_pass(
        _: &mut RocmBlockwiseAttention,
        _: usize,
        _: &RocmContext,
    ) -> Result<(), Error> {
        Err(error::invalid("ROCm blockwise attention runs in one pass"))
    }

    fn accumulate_blockwise_attention(
        accumulator: &mut RocmBlockwiseAttention,
        start: i64,
        end: i64,
        keys: RocmTensor,
        values: RocmTensor,
        _: &RocmContext,
    ) -> Result<u64, Error> {
        if start < accumulator.last_end || end <= start || end > accumulator.context_end {
            return Err(error::invalid(
                "blockwise attention blocks must be ordered within the selected context",
            ));
        }
        accumulator
            .block(start, end, &keys, &values)
            .map_err(Error::from)
    }

    fn finish_blockwise_attention(
        accumulator: RocmBlockwiseAttention,
        _: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        let context = accumulator.context.clone();
        let stream = context.stream();
        let fail = |error| Error::from(context.failure(error, "blockwise attention"));
        let (mut maximum, mut mass, mut values) = accumulator
            .state
            .ok_or_else(|| error::invalid("empty blockwise attention scan"))?;
        if let Some(sinks) = &accumulator.sinks {
            let sink = cast(sinks.array(), DType::F32, &context)
                .map_err(Error::from)?
                .reshape(&[1, accumulator.geometry.heads, 1, 1])
                .map_err(fail)?;
            let one = Array::full(stream, DType::F32, &[], Scalar::from(1.0))
                .and_then(|one| one.broadcast_to(sink.shape()))
                .map_err(fail)?;
            let zero = Array::zeros(stream, DType::F32, &[1, 1, 1, 1]).map_err(fail)?;
            (maximum, mass, values) =
                merge((maximum, mass, values), (sink, one, zero), &context).map_err(Error::from)?;
        }
        drop(maximum);
        let positive = mass
            .binary_scalar(stream, BinaryOp::Gt, Scalar::from(0.0))
            .map_err(fail)?;
        let one = Array::full(stream, DType::F32, &[], Scalar::from(1.0)).map_err(fail)?;
        let safe = positive.where_select(stream, &mass, &one).map_err(fail)?;
        let output = values.binary(stream, BinaryOp::Div, &safe).map_err(fail)?;
        RocmTensor::from_array(cast(&output, accumulator.output, &context).map_err(Error::from)?)
    }
}
