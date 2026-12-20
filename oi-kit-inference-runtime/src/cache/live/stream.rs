//! Shared append, truncation, and tail sealing for key/value, latent, and record streams.

use super::*;
use oi_kit_inference_core::cache::mechanisms::LiveCacheAppendBackend;
use std::ops::Range;

/// Address and visibility policy for one mutable stream in a live cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LiveCacheStream {
    /// Exact global layer owning the stream.
    pub global_layer: usize,
    /// Physical page representation and stream identity.
    pub representation: CacheRepresentation,
    /// Rank-local cache ownership, when partitioned.
    pub rank: Option<CacheRankIdentity>,
    /// Number of leading tokens protected from sliding eviction.
    pub protected_prefix: i64,
}

impl LiveCacheStream {
    /// Earliest past position required by the first query of an invocation.
    pub fn history_start(query_start: i64, sliding_window: Option<i64>) -> i64 {
        sliding_window.map_or(0, |window| {
            query_start
                .saturating_sub(window.saturating_sub(1).max(0))
                .max(0)
        })
    }
}

/// Exact source intervals for a contiguous range read.
struct CacheStreamRead {
    /// Sealed pages and their page-local slices in stream order.
    pub pages: Vec<(CacheBlockId, Range<i32>)>,
    /// Tail-local slice, when the range includes unsealed values.
    pub tail: Option<Range<i32>>,
}

/// Block-local row indices for an indexed attention read.
struct CacheIndexedRead {
    /// Sealed pages and their requested rows.
    pub pages: Vec<(CacheBlockId, Vec<i32>)>,
    /// Requested rows from the unsealed tail.
    pub tail: Vec<i32>,
}

/// Exact retained history and query positions for attention.
pub struct CacheAttentionRead {
    /// Sealed pages intersecting the retained history and protected prefix.
    pages: Vec<CacheBlockId>,
    /// Start of the first query in this invocation.
    pub query_start: i64,
    query_len: i64,
    /// Start of the retained sliding window.
    pub visible_start: i64,
    /// End including any ephemeral context supplied for this read.
    pub context_end: i64,
}

/// Runtime-owned tail and logical positions in one append stream.
#[derive(Debug, Clone)]
pub struct CacheStreamState<T> {
    /// Allocated suffix beyond the immutable tail view.
    pub(crate) spare: u64,
    // Dense full-attention prefix. It has no published pages until conversion.
    pub(crate) deferred: bool,
    // Packed widths may coincide after rounding. Keep logical identity across page boundaries.
    kv_layout: Option<([i32; 2], &'static str)>,
    // Latest publication visible at this cursor's frontier.
    publication: u64,
    window: Option<i64>,
    /// Mutable tail tensors, present as a pair.
    pub tail: Option<[T; 2]>,
    /// Absolute start of the current tail.
    pub tail_start: i64,
    /// Absolute stream frontier.
    pub offset: i64,
}

impl<T> CacheStreamState<T> {
    pub(crate) fn operand_layout(
        &self,
        index: usize,
        encoding: oi_kit_inference_core::KvEncoding,
    ) -> Result<Option<(i32, &'static str)>, CacheResidencyError> {
        if encoding == oi_kit_inference_core::KvEncoding::Dense {
            return Ok(None);
        }
        let (widths, dtype) = self.kv_layout.ok_or_else(|| {
            CacheResidencyError::ArrayMismatch("encoded stream has no logical geometry".into())
        })?;
        Ok(Some((widths[index], dtype)))
    }
    /// Copies the private tail while retaining the stream's visibility frontier.
    pub(crate) fn fork_cursor(
        &self,
        copy: impl Fn(&T) -> Result<T, BackendFailure>,
    ) -> Result<Self, BackendFailure> {
        let tail = match &self.tail {
            Some([first, second]) => Some([copy(first)?, copy(second)?]),
            None => None,
        };
        Ok(Self { tail, ..*self })
    }

    pub(crate) fn reset(&mut self) {
        *self = Self {
            window: self.window,
            ..Self::at_offset(0)
        };
    }

    /// Starts a stream at a committed frontier with no unsealed tail.
    pub fn at_offset(offset: i64) -> Self {
        Self {
            publication: PAGE_PUBLICATION.load(Ordering::Relaxed),
            spare: 0,
            window: None,
            kv_layout: None,
            deferred: false,
            tail: None,
            tail_start: offset,
            offset,
        }
    }
}

pub(crate) struct AdmittedCacheRange<T> {
    pub operands: [T; 2],
    pub costs: oi_kit_inference_nn::DenseAttentionCosts,
    pub owner: std::rc::Rc<dyn std::any::Any>,
}

impl<M: LiveCacheAppendBackend> CacheResidencyManager<M> {
    /// Only private, full-attention prefixes can stay dense. Charge the old
    /// and new allocations during concatenation and leave room for conversion.
    pub(crate) fn stage_prefill(
        &self,
        stream: &LiveCacheStream,
        state: &mut CacheStreamState<M::Tensor>,
        inputs: [&M::Tensor; 2],
        queue: &Queue<M>,
    ) -> Result<bool, CacheResidencyError> {
        use oi_kit_inference_core::KvCompressionSchedule;
        let length = M::shape(inputs[0])[2];
        if self.options().kv_compression_schedule() != KvCompressionSchedule::AfterPrefill
            || self.options().kv_compression().is_dense()
            || length <= 1
            || (state.offset != 0 && !state.deferred)
        {
            return Ok(false);
        }
        let Some(end) = state.offset.checked_add(i64::from(length)) else {
            return Ok(false);
        };
        if end > i64::from(i32::MAX)
            || !matches!(
                M::dtype(inputs[0]),
                StoredDtype::F32 | StoredDtype::F16 | StoredDtype::BF16
            )
        {
            return Ok(false);
        }
        for (tensor, codec) in inputs.into_iter().zip(self.encodings(stream)) {
            codec
                .packed_bytes(M::shape(tensor)[3] as usize)
                .map_err(|e| CacheResidencyError::ArrayMismatch(e.to_string()))?;
        }
        let old: u64 = state.tail.iter().flatten().map(M::bytes).sum();
        let delta = M::bytes(inputs[0]).saturating_add(M::bytes(inputs[1]));
        let budget = self.options().device_budget_bytes();
        if self
            .pool()
            .report()?
            .current_device_bytes
            .saturating_add(delta)
            > budget / 2
        {
            return Ok(false);
        }
        let Ok(reservation) = self.pool().reserve(crate::cache::CachePoolUsage {
            device_bytes: old.saturating_add(delta),
            ..Default::default()
        }) else {
            return Ok(false);
        };
        self.bind_transfer_device(queue)?;
        let extend = |i: usize| -> Result<M::Tensor, CacheResidencyError> {
            let next = inputs[i];
            let combined = if let Some(prev) = &state.tail {
                let shape = M::shape(&prev[i]);
                if shape[..2] != M::shape(next)[..2]
                    || shape[3] != M::shape(next)[3]
                    || M::dtype(&prev[i]) != M::dtype(next)
                {
                    return Err(CacheResidencyError::ArrayMismatch(
                        "staged KV layout changed".into(),
                    ));
                }
                M::concatenate_tokens(&[&prev[i], next], 2, queue)?
            } else {
                next.clone()
            };
            Ok(M::retain_tail(combined, queue)?)
        };
        let pair = [extend(0)?, extend(1)?];
        M::settle_tensors(&pair.each_ref())?;
        drop(reservation);
        self.set_tail_state(
            stream.global_layer,
            stream.representation,
            pair.iter().map(M::bytes).sum(),
            end,
        )?;
        state.tail = Some(pair);
        state.deferred = true;
        state.offset = end;
        Ok(true)
    }

    pub(crate) fn finish_prefill(
        &self,
        stream: &LiveCacheStream,
        state: &mut CacheStreamState<M::Tensor>,
    ) -> Result<(), CacheResidencyError> {
        if state.deferred {
            let device = self.lock()?.transfer_device();
            let queue = M::transfer_queue(device, CacheTransferLane::Persistence)?;
            self.flush_prefix(stream, state, &queue)?;
        } else if state.spare > 0 {
            let queue = M::transfer_queue(
                self.lock()?.transfer_device(),
                CacheTransferLane::Persistence,
            )?;
            if let Some([k, v]) = &state.tail {
                let tail = [M::compact_tokens(k, &queue)?, M::compact_tokens(v, &queue)?];
                self.set_tail_state(
                    stream.global_layer,
                    stream.representation,
                    tail.iter().map(M::bytes).sum(),
                    state.offset,
                )?;
                state.tail = Some(tail);
                state.spare = 0;
            }
        }
        Ok(())
    }

    fn flush_prefix(
        &self,
        stream: &LiveCacheStream,
        state: &mut CacheStreamState<M::Tensor>,
        queue: &Queue<M>,
    ) -> Result<crate::cache::CachePoolReservation, CacheResidencyError> {
        let Some([keys, values]) = &state.tail else {
            return Err(CacheResidencyError::Runtime("missing staged prefix".into()));
        };
        let bytes = M::bytes(keys) + M::bytes(values);
        let mut packed = CacheStreamState::at_offset(0);
        let page = CacheBlockArrays::KeyValue {
            keys: keys.clone(),
            values: values.clone(),
        };
        // The source stays live while append_pages replaces the mutable tail.
        let guard = self.pool().reserve(crate::cache::CachePoolUsage {
            device_bytes: bytes,
            ..Default::default()
        })?;
        if let Err(operation) = self.append_immediate(stream, &mut packed, page, None, queue) {
            drop(guard);
            return match self.set_tail_state(
                stream.global_layer,
                stream.representation,
                bytes,
                state.offset,
            ) {
                Ok(()) => Err(operation),
                Err(rollback) => Err(CacheResidencyError::Rollback {
                    operation: Box::new(operation),
                    rollback: Box::new(rollback),
                }),
            };
        }
        *state = packed;
        Ok(guard)
    }

    /// Appends native values, sealing full pages and restoring the original
    /// accounting when the append fails. Publishes the cursor
    /// after all page operations succeed. The caller owns exclusive mutation
    /// of this stream while the operation is in progress.
    pub fn append_pages(
        &self,
        stream: &LiveCacheStream,
        previous: &mut CacheStreamState<M::Tensor>,
        input: Page<M>,
        sliding_window: Option<i64>,
        queue: &Queue<M>,
    ) -> Result<(), CacheResidencyError> {
        if previous.deferred {
            let saved = previous.clone();
            let source = self.flush_prefix(stream, previous, queue)?;
            let result = self.append_immediate(stream, previous, input, sliding_window, queue);
            drop(source);
            if let Err(operation) = result {
                return match self.restore_stream(stream, previous, &saved, queue) {
                    Ok(()) => Err(operation),
                    Err(rollback) => Err(CacheResidencyError::Rollback {
                        operation: Box::new(operation),
                        rollback: Box::new(rollback),
                    }),
                };
            }
            return Ok(());
        }
        self.append_immediate(stream, previous, input, sliding_window, queue)
    }

    fn append_immediate(
        &self,
        stream: &LiveCacheStream,
        previous: &mut CacheStreamState<M::Tensor>,
        input: Page<M>,
        sliding_window: Option<i64>,
        queue: &Queue<M>,
    ) -> Result<(), CacheResidencyError> {
        if previous.offset < 0
            || previous.tail_start < 0
            || stream.protected_prefix < 0
            || sliding_window.is_some_and(|window| window <= 0)
        {
            return Err(CacheResidencyError::ArrayMismatch(
                "cache append positions and visibility must be valid".into(),
            ));
        }
        if input.representation() != stream.representation {
            return Err(CacheResidencyError::ArrayMismatch(
                "append payload does not match the cache stream".into(),
            ));
        }
        let inputs = input.arrays();
        let axis = sequence_axis(stream.representation, M::shape(inputs[0]))?;
        let length = M::shape(inputs[0])[axis];
        if length <= 0 {
            return Err(CacheResidencyError::ArrayMismatch(
                "cache append must contain at least one position".into(),
            ));
        }
        validate_block_arrays::<M>(&input, i64::from(length), Default::default())?;
        let encodings = self.encodings(stream);
        let kv_layout = if encodings != [oi_kit_inference_core::KvEncoding::Dense; 2] {
            let layout = (
                inputs.map(|t| M::shape(t)[axis + 1]),
                dtype_name(M::dtype(inputs[0]))?,
            );
            if previous.kv_layout.is_some_and(|prior| prior != layout) {
                return Err(CacheResidencyError::ArrayMismatch(
                    "compressed KV vector layout changed".into(),
                ));
            }
            Some(layout)
        } else {
            None
        };
        let block_size = self.options().block_size_tokens();
        if let Some(tail) = &previous.tail {
            for ((retained, incoming), encoding) in tail.iter().zip(inputs).zip(encodings) {
                let retained_shape = M::shape(retained);
                let mut incoming_shape = M::shape(incoming).to_vec();
                let mut dtype = M::dtype(incoming);
                if let Some(bytes) = encoding
                    .packed_bytes(incoming_shape[axis + 1] as usize)
                    .map_err(|e| CacheResidencyError::ArrayMismatch(e.to_string()))?
                {
                    incoming_shape[axis + 1] = bytes as i32;
                    dtype = StoredDtype::U8;
                }
                if retained_shape.len() != incoming_shape.len()
                    || retained_shape.iter().zip(&incoming_shape).enumerate().any(
                        |(dimension, (retained, incoming))| {
                            dimension != axis && retained != incoming
                        },
                    )
                    || M::dtype(retained) != dtype
                    || !(1..block_size).contains(&retained_shape[axis])
                    || previous
                        .tail_start
                        .checked_add(i64::from(retained_shape[axis]))
                        != Some(previous.offset)
                {
                    return Err(CacheResidencyError::ArrayMismatch(
                        "cache append does not match the retained tail".into(),
                    ));
                }
            }
        }
        self.bind_transfer_device(queue)?;
        let end = previous
            .offset
            .checked_add(i64::from(length))
            .ok_or_else(|| {
                CacheResidencyError::Runtime("cache append frontier overflowed".into())
            })?;
        let mut sealed = Vec::new();
        let result = (|| {
            let mut tail = previous.tail.clone();
            let mut tail_start = previous.tail_start;
            let mut input_start = 0;
            let mut tail_len = tail.as_ref().map_or(0, |values| M::shape(&values[0])[axis]);
            while input_start < length {
                if tail.is_none() {
                    tail_start = previous.offset + i64::from(input_start);
                }
                let take = (block_size - tail_len).min(length - input_start);
                let input_end = input_start + take;
                let append = |index: usize| -> Result<M::Tensor, CacheResidencyError> {
                    let next = M::slice_tokens(inputs[index], axis, input_start..input_end, queue)?;
                    let next = if encodings[index] == oi_kit_inference_core::KvEncoding::Dense {
                        next
                    } else {
                        self.convert_rows(&next, encodings[index], None, queue)?
                    };
                    let part = match &tail {
                        Some(values) => {
                            M::concatenate_tokens(&[&values[index], &next], axis, queue)?
                        }
                        None => next,
                    };
                    // A standalone slice can pin the whole prefill allocation after
                    // its sibling pages spill. Keep only the admitted page extent.
                    let compact = match stream.representation {
                        CacheRepresentation::AppendStream { .. } => index == 0,
                        _ => {
                            encodings[index] == oi_kit_inference_core::KvEncoding::Dense
                                && tail.is_none()
                                && take < length
                                && M::bytes(&part) != 0
                        }
                    };
                    if tail_len + take < block_size {
                        Ok(M::retain_tail(part, queue)?)
                    } else if compact {
                        Ok(M::compact_tokens(&part, queue)?)
                    } else {
                        Ok(part)
                    }
                };
                let first = append(0)?;
                let second = append(1)?;
                let tail_end = tail_start + i64::from(tail_len + take);
                self.set_tail_state(
                    stream.global_layer,
                    stream.representation,
                    M::bytes(&first) + M::bytes(&second),
                    tail_end,
                )?;
                tail = if tail_len + take == block_size {
                    let block =
                        CacheBlockArrays::from_parts(stream.representation, [first, second]);
                    sealed.push(
                        self.seal_pending_page(stream, tail_start, tail_end, block, kv_layout)?,
                    );
                    tail_start = tail_end;
                    tail_len = 0;
                    None
                } else {
                    tail_len += take;
                    Some([first, second])
                };
                input_start = input_end;
            }
            if let Some(window) = sliding_window {
                self.discard_stream_history(stream, end, window)?;
            }
            Ok(CacheStreamState {
                spare: 0,
                kv_layout,
                deferred: false,
                tail,
                tail_start,
                offset: end,
                publication: PAGE_PUBLICATION.load(Ordering::Relaxed),
                window: sliding_window.or(previous.window),
            })
        })();
        *previous = result.map_err(|operation| {
            let mut rollback = None;
            for id in sealed.iter().rev() {
                match self.remove_block(id) {
                    Ok(())
                    | Err(CacheResidencyError::Lifecycle(CacheLifecycleError::MissingBlock(_))) => {
                    }
                    Err(error) => {
                        rollback.get_or_insert(error);
                    }
                }
            }
            let prior_bytes =
                previous.tail.iter().flatten().map(M::bytes).sum::<u64>() + previous.spare;
            if let Err(error) = self.set_tail_state(
                stream.global_layer,
                stream.representation,
                prior_bytes,
                previous.offset,
            ) {
                rollback.get_or_insert(error);
            }
            match rollback {
                Some(rollback) => CacheResidencyError::Rollback {
                    operation: Box::new(operation),
                    rollback: Box::new(rollback),
                },
                None => operation,
            }
        })?;
        Ok(())
    }

    /// Reads the context required by the earliest query before publishing the
    /// append, whose final frontier can discard history that query still needs.
    pub fn append_with_visible_history(
        &self,
        stream: &LiveCacheStream,
        state: &mut CacheStreamState<M::Tensor>,
        input: Page<M>,
        window: i64,
        queue: &Queue<M>,
    ) -> Result<[M::Tensor; 2], CacheResidencyError>
    where
        M: oi_kit_inference_core::cache::mechanisms::LiveCacheReadSubmissionBackend<Event: 'static>,
    {
        let [first, second] = input.arrays();
        let start = LiveCacheStream::history_start(state.offset, Some(window));
        let visible = if start < state.offset {
            let [past_first, past_second] =
                self.read_stream_range(stream, state, start..state.offset, queue)?;
            let axis = sequence_axis(stream.representation, M::shape(first))?;
            [
                M::concatenate_tokens(&[&past_first, first], axis, queue)?,
                M::concatenate_tokens(&[&past_second, second], axis, queue)?,
            ]
        } else {
            [first.clone(), second.clone()]
        };
        self.append_pages(stream, state, input, Some(window), queue)?;
        Ok(visible)
    }

    /// Exact result allocation and temporary compacted page slices for a dense
    /// realization. A sole tail slice aliases its existing backing.
    pub(crate) fn realization_bytes(
        &self,
        stream: &LiveCacheStream,
        state: &CacheStreamState<M::Tensor>,
        range: Range<i64>,
        row_bytes: u64,
    ) -> Result<(u64, u64), CacheResidencyError> {
        let tail = state.tail.as_ref().map(|_| state.tail_start..state.offset);
        let read = self.plan_stream_read(stream, tail, range.clone())?;
        let bytes = |positions: u64| {
            positions.checked_mul(row_bytes).ok_or_else(|| {
                CacheResidencyError::Runtime("attention realization extent overflow".into())
            })
        };
        if !state.deferred
            && self
                .encodings(stream)
                .iter()
                .any(|e| *e != oi_kit_inference_core::KvEncoding::Dense)
        {
            let total = bytes((range.end - range.start) as u64)?;
            return Ok((
                total,
                if read.pages.len() + usize::from(read.tail.is_some()) > 1 {
                    total
                } else {
                    0
                },
            ));
        }
        let sealed = bytes(read.pages.iter().map(|(_, r)| r.len() as u64).sum())?;
        Ok(if read.pages.len() + usize::from(read.tail.is_some()) > 1 {
            (bytes((range.end - range.start) as u64)?, sealed)
        } else {
            (sealed, 0)
        })
    }

    pub(crate) fn realize_attention_range(
        &self,
        stream: &LiveCacheStream,
        cursor: &CacheStreamState<M::Tensor>,
        range: Range<i64>,
        row_bytes: u64,
        usage: &oi_kit_inference_nn::AttentionRealizationUsage,
        queue: &Queue<M>,
    ) -> Result<AdmittedCacheRange<M::Tensor>, oi_kit_inference_nn::Error>
    where
        M: oi_kit_inference_core::cache::mechanisms::LiveCacheReadSubmissionBackend<Event: 'static>,
    {
        use oi_kit_inference_core::cache::mechanisms::CacheReadSubmission;
        use std::{cell::OnceCell, rc::Rc};
        let (result_bytes, staging_bytes) =
            self.realization_bytes(stream, cursor, range.clone(), row_bytes)?;
        let reserve = |bytes| -> Result<_, oi_kit_inference_nn::Error> {
            let allocation = self
                .pool()
                .reserve_attention_workspace(bytes)
                .map_err(CacheResidencyError::from)?;
            Ok((allocation, usage.retain(bytes)?))
        };
        let (retained_bytes, tail_owner) = if result_bytes == 0 {
            let [keys, values] = cursor.tail.as_ref().ok_or_else(|| {
                oi_kit_inference_nn::Error::backend("tail-only realization has no backing")
            })?;
            let bytes = M::bytes(keys)
                .checked_add(M::bytes(values))
                .ok_or_else(|| {
                    oi_kit_inference_nn::Error::backend("attention tail backing extent overflow")
                })?;
            (bytes, Some(self.tail_membership()))
        } else {
            (result_bytes, None)
        };
        let result = Rc::new((reserve(result_bytes)?, tail_owner));
        let staging = reserve(staging_bytes)?;
        let peak_bytes = usage.live_bytes();
        let roots = Rc::new(OnceCell::new());
        // Recovery owns both reservations and the source before the first page
        // read. It also owns the packed roots before asking the backend to evaluate.
        let scope = M::begin_cache_read(
            queue,
            (
                self.clone(),
                cursor.clone(),
                roots.clone(),
                result.clone(),
                staging,
            ),
        )?;
        let pair = self.read_stream_range(stream, cursor, range, queue)?;
        let pair = roots.get_or_init(|| pair);
        let evaluated = M::settle_tensors(&[&pair[0], &pair[1]]);
        scope.settle()?;
        evaluated?;
        Ok(AdmittedCacheRange {
            operands: pair.clone(),
            costs: oi_kit_inference_nn::DenseAttentionCosts {
                retained_bytes,
                materialized_bytes: result_bytes,
                peak_workspace_bytes: peak_bytes,
            },
            owner: result,
        })
    }

    /// Reads a covered interval from sealed pages and the current tail.
    pub(crate) fn read_stream_range(
        &self,
        stream: &LiveCacheStream,
        state: &CacheStreamState<M::Tensor>,
        requested: Range<i64>,
        queue: &Queue<M>,
    ) -> Result<[M::Tensor; 2], CacheResidencyError>
    where
        M: oi_kit_inference_core::cache::mechanisms::LiveCacheReadSubmissionBackend<Event: 'static>,
    {
        use oi_kit_inference_core::cache::mechanisms::CacheReadSubmission;

        let tail = state.tail.as_ref().map(|_| state.tail_start..state.offset);
        let read = self.plan_stream_read(stream, tail, requested.clone())?;
        let mut pages = self.prefetch_blocks(read.pages.iter().map(|(id, _)| id), queue)?;
        let mut parts = [Vec::new(), Vec::new()];
        let mut axis = None;
        let mut slice_pair = |tensors: [&M::Tensor; 2], range: Range<i32>, compact: bool| {
            let selected_axis = sequence_axis(stream.representation, M::shape(tensors[0]))?;
            axis = Some(selected_axis);
            for (index, ((parts, tensor), encoding)) in parts
                .iter_mut()
                .zip(tensors)
                .zip(if state.deferred {
                    Default::default()
                } else {
                    self.encodings(stream)
                })
                .enumerate()
            {
                let slice = M::slice_tokens(tensor, selected_axis, range.clone(), queue)?;
                parts.push(if encoding != oi_kit_inference_core::KvEncoding::Dense {
                    self.convert_rows(
                        &slice,
                        encoding,
                        state.operand_layout(index, encoding)?,
                        queue,
                    )?
                } else if compact {
                    M::compact_tokens(&slice, queue)?
                } else {
                    slice
                });
            }
            Ok::<_, CacheResidencyError>(())
        };
        for (_, slice) in &read.pages {
            let lease = pages.next_block()?.ok_or_else(|| {
                CacheResidencyError::Runtime("planned cache page is missing".into())
            })?;
            let [first, second] = lease.arrays().arrays().map(Clone::clone);
            let scope = M::begin_cache_read(queue, lease)?;
            slice_pair([&first, &second], slice.clone(), true)?;
            scope.settle()?;
        }
        if let Some(slice) = read.tail {
            let [first, second] = state.tail.as_ref().ok_or_else(|| {
                CacheResidencyError::Runtime("planned cache tail is missing".into())
            })?;
            slice_pair([first, second], slice, false)?;
        }
        let Some(axis) = axis else {
            return Err(CacheResidencyError::InvalidTokenRange {
                start: requested.start,
                end: requested.end,
            });
        };
        let join = |mut parts: Vec<M::Tensor>| -> Result<M::Tensor, BackendFailure> {
            if parts.len() == 1 {
                return Ok(parts.pop().expect("one selected slice"));
            }
            M::concatenate_tokens(&parts.iter().collect::<Vec<_>>(), axis, queue)
        };
        let [first, second] = parts;
        let pair = [join(first)?, join(second)?];
        if pair.iter().any(|value| {
            M::shape(value).get(axis).copied().map(i64::from)
                != Some(requested.end - requested.start)
        }) {
            return Err(CacheResidencyError::ArrayMismatch(
                "visible cache range is incomplete".into(),
            ));
        }
        Ok(pair)
    }

    /// Reinstalls a saved cursor after discarding pages beyond its sealed
    /// prefix. As with append, the caller owns exclusive mutation of this stream.
    /// Missing or replaced checkpoint history is rejected before mutation.
    pub fn restore_stream(
        &self,
        stream: &LiveCacheStream,
        state: &mut CacheStreamState<M::Tensor>,
        saved: &CacheStreamState<M::Tensor>,
        queue: &Queue<M>,
    ) -> Result<(), CacheResidencyError> {
        self.validate_checkpoint_history(stream, saved)?;
        self.truncate_stream(stream, state, saved.tail_start, queue)?;
        self.set_tail_state(
            stream.global_layer,
            stream.representation,
            saved.tail.iter().flatten().map(M::bytes).sum::<u64>() + saved.spare,
            saved.offset,
        )?;
        *state = saved.clone();
        Ok(())
    }

    fn validate_checkpoint_history(
        &self,
        stream: &LiveCacheStream,
        saved: &CacheStreamState<M::Tensor>,
    ) -> Result<(), CacheResidencyError> {
        let catalog = self.lock()?;
        let visible = saved
            .window
            .map_or(0, |w| saved.offset.saturating_sub(w).max(0));
        let prefix_end = stream.protected_prefix.min(saved.tail_start);
        let stale = CacheResidencyError::StaleCheckpoint {
            layer: stream.global_layer,
        };
        for range in [0..prefix_end, visible.max(prefix_end)..saved.tail_start] {
            if range.is_empty() {
                continue;
            }
            let mut frontier = range.start;
            let pages = catalog.blocks.stream_overlapping(
                self.session_id(),
                stream.global_layer,
                stream.representation,
                range.start,
                range.end,
            );
            for (id, record) in pages.filter(|(id, _)| id.rank == stream.rank) {
                if id.start.max(range.start) != frontier
                    || record.publication > saved.publication
                    || id.end > saved.tail_start
                {
                    return Err(stale);
                }
                frontier = id.end.min(range.end);
            }
            if frontier != range.end {
                return Err(stale);
            }
        }
        Ok(())
    }

    /// Truncates one stream, holding any crossing page's lease until the
    /// replacement is ready and the catalog transaction commits.
    pub fn truncate_stream(
        &self,
        stream: &LiveCacheStream,
        previous: &mut CacheStreamState<M::Tensor>,
        end: i64,
        queue: &Queue<M>,
    ) -> Result<(), CacheResidencyError> {
        let mut next = previous.clone();
        let mut change = self.prepare_truncation(stream, &mut next, end, queue)?;
        self.commit_truncations(std::slice::from_mut(&mut change))?;
        *previous = next;
        Ok(())
    }

    // The caller installs this cursor only after all layers commit.
    pub(crate) fn prepare_truncation(
        &self,
        stream: &LiveCacheStream,
        previous: &mut CacheStreamState<M::Tensor>,
        end: i64,
        queue: &Queue<M>,
    ) -> Result<PreparedTruncation<M>, CacheResidencyError> {
        if !(0..=previous.offset).contains(&end)
            || !(0..=previous.offset).contains(&previous.tail_start)
        {
            return Err(CacheResidencyError::InvalidTokenRange { start: 0, end });
        }
        if end >= previous.tail_start {
            let length = i32::try_from(end - previous.tail_start).map_err(|_| {
                CacheResidencyError::InvalidTokenRange {
                    start: previous.tail_start,
                    end,
                }
            })?;
            let tail = match (length, previous.tail.as_ref()) {
                (0, _) | (_, None) => None,
                (_, Some(pair)) if end == previous.offset => Some(pair.clone()),
                (_, Some([first, second])) => {
                    let axis = sequence_axis(stream.representation, M::shape(first))?;
                    Some([
                        M::retain_tail(M::slice_tokens(first, axis, 0..length, queue)?, queue)?,
                        M::retain_tail(M::slice_tokens(second, axis, 0..length, queue)?, queue)?,
                    ])
                }
            };
            if end != previous.offset {
                previous.spare = 0;
            }
            let bytes = tail.iter().flatten().map(M::bytes).sum::<u64>() + previous.spare;
            if let Some(pair) = &tail {
                M::settle_tensors(&[&pair[0], &pair[1]])?;
            }
            previous.deferred &= tail.is_some();
            previous.tail = tail;
            previous.offset = end;
            return Ok(PreparedTruncation::tail(
                stream,
                MutableCacheTail { bytes, end },
            ));
        }

        let crossing = self
            .lock()?
            .blocks
            .stream_overlapping(
                self.session_id(),
                stream.global_layer,
                stream.representation,
                end,
                end,
            )
            .next()
            .map(|(id, _)| id.clone());
        let replacement = if let Some(id) = crossing {
            let lease = self.lease_block(&id, queue)?;
            let length = i32::try_from(end - id.start).map_err(|_| {
                CacheResidencyError::InvalidTokenRange {
                    start: id.start,
                    end,
                }
            })?;
            let [first, second] = lease.arrays().arrays();
            let axis = sequence_axis(stream.representation, M::shape(first))?;
            let first = M::slice_tokens(first, axis, 0..length, queue)?;
            let second = M::slice_tokens(second, axis, 0..length, queue)?;
            M::settle_tensors(&[&first, &second])?;
            let page = CacheBlockArrays::from_parts(
                stream.representation,
                [
                    M::copy_tensor(&first, queue)?,
                    M::copy_tensor(&second, queue)?,
                ],
            );
            Some((lease, page))
        } else {
            None
        };
        let change = PreparedTruncation::suffix(stream, end, replacement)?;
        *previous = CacheStreamState {
            window: previous.window,
            kv_layout: previous.kv_layout,
            ..CacheStreamState::at_offset(end)
        };
        Ok(change)
    }
}

impl<M: LiveCacheBackend> CacheResidencyManager<M> {
    /// Opens a cursor at the frontier already installed in the page catalog.
    pub fn open_stream(
        &self,
        stream: &LiveCacheStream,
        window: Option<i64>,
    ) -> Result<CacheStreamState<M::Tensor>, CacheResidencyError> {
        if stream.protected_prefix < 0 || window.is_some_and(|window| window <= 0) {
            return Err(CacheResidencyError::ArrayMismatch(
                "invalid cache stream visibility".into(),
            ));
        }
        if stream.representation == CacheRepresentation::KeyValue
            && window.is_none()
            && !self.options().full_attention_enabled()
        {
            return Err(CacheResidencyError::Runtime(
                "paged full attention requires explicit blockwise full-attention enablement".into(),
            ));
        }
        let catalog = self.lock()?;
        let mut state = CacheStreamState::at_offset(0);
        state.window = window;
        for (id, record) in catalog
            .blocks
            .stream_before(
                self.session_id,
                stream.global_layer,
                stream.representation,
                i64::MAX,
            )
            .filter(|(id, _)| id.rank == stream.rank)
        {
            if state.offset > 0 && state.kv_layout != record.kv_layout {
                return Err(CacheResidencyError::ArrayMismatch(
                    "inconsistent sealed KV geometry".into(),
                ));
            }
            state.kv_layout = record.kv_layout;
            state.offset = state.offset.max(id.end);
        }
        state.tail_start = state.offset;
        Ok(state)
    }

    /// Clears the source pages and resets the cursor only after publication.
    pub fn clear_stream(
        &self,
        stream: &LiveCacheStream,
        state: &mut CacheStreamState<M::Tensor>,
    ) -> Result<(), CacheResidencyError> {
        self.commit_truncations(&mut [PreparedTruncation::suffix(stream, 0, None)?])?;
        state.reset();
        Ok(())
    }

    /// Discards history no longer needed by subsequent queries.
    pub fn discard_stream_history(
        &self,
        stream: &LiveCacheStream,
        offset: i64,
        window: i64,
    ) -> Result<(), CacheResidencyError> {
        self.discard_before(
            stream.global_layer,
            stream.representation,
            offset.saturating_sub(window).max(stream.protected_prefix),
            stream.protected_prefix,
        )
    }

    /// Validates coverage and selects page-local slices before opening any leases.
    fn plan_stream_read(
        &self,
        stream: &LiveCacheStream,
        tail: Option<Range<i64>>,
        requested: Range<i64>,
    ) -> Result<CacheStreamRead, CacheResidencyError> {
        let invalid = || CacheResidencyError::InvalidTokenRange {
            start: requested.start,
            end: requested.end,
        };
        if requested.start < 0
            || requested.start >= requested.end
            || tail
                .as_ref()
                .is_some_and(|tail| tail.start < 0 || tail.end < tail.start)
        {
            return Err(invalid());
        }
        let ids = self.layer_block_ids(
            stream.global_layer,
            stream.representation,
            requested.start,
            requested.end,
            0,
        )?;
        let mut frontier = requested.start;
        let mut pages = Vec::with_capacity(ids.len());
        for id in ids {
            let start = requested.start.max(id.start);
            let end = requested.end.min(id.end);
            if start != frontier || end <= start {
                return Err(invalid());
            }
            let range = i32::try_from(start - id.start).map_err(|_| invalid())?
                ..i32::try_from(end - id.start).map_err(|_| invalid())?;
            pages.push((id, range));
            frontier = end;
        }
        let tail = if frontier == requested.end {
            None
        } else {
            let tail = tail.ok_or_else(invalid)?;
            if frontier != tail.start.max(requested.start) || requested.end > tail.end {
                return Err(invalid());
            }
            Some(
                i32::try_from(frontier - tail.start).map_err(|_| invalid())?
                    ..i32::try_from(requested.end - tail.start).map_err(|_| invalid())?,
            )
        };
        Ok(CacheStreamRead { pages, tail })
    }

    /// Validates indexed coverage and projects the selected rows onto their pages.
    fn plan_indexed_read(
        &self,
        stream: &LiveCacheStream,
        offset: i64,
        tail_start: Option<i64>,
        positions: &[i32],
    ) -> Result<CacheIndexedRead, CacheResidencyError> {
        let invalid = || CacheResidencyError::InvalidTokenRange {
            start: 0,
            end: offset,
        };
        if offset < 0
            || tail_start.is_some_and(|start| !(0..=offset).contains(&start))
            || positions.windows(2).any(|pair| pair[0] > pair[1])
        {
            return Err(invalid());
        }
        if let Some(&position) = positions
            .iter()
            .find(|&&position| position < 0 || i64::from(position) >= offset)
        {
            return Err(CacheResidencyError::IndexedPositionOutOfRange { position, offset });
        }
        let ids =
            self.selected_layer_block_ids(stream.global_layer, stream.representation, positions)?;
        let mut remaining = positions;
        let mut pages = Vec::with_capacity(ids.len());
        for id in ids {
            if remaining.first().is_some_and(|&p| i64::from(p) < id.start) {
                return Err(invalid());
            }
            let end = remaining.partition_point(|&p| i64::from(p) < id.end);
            let rows = remaining[..end]
                .iter()
                .map(|&position| {
                    i32::try_from(i64::from(position) - id.start).map_err(|_| invalid())
                })
                .collect::<Result<Vec<_>, _>>()?;
            pages.push((id, rows));
            remaining = &remaining[end..];
        }
        let tail = if remaining.is_empty() {
            Vec::new()
        } else {
            let start = tail_start.ok_or_else(invalid)?;
            remaining
                .iter()
                .map(|&position| {
                    i32::try_from(i64::from(position) - start)
                        .ok()
                        .filter(|&local| local >= 0)
                        .ok_or_else(invalid)
                })
                .collect::<Result<Vec<_>, _>>()?
        };
        Ok(CacheIndexedRead { pages, tail })
    }

    /// Selects the retained pages needed by an attention invocation.
    pub fn plan_attention_read(
        &self,
        stream: &LiveCacheStream,
        offset: i64,
        query_len: i64,
        transient_len: Option<i64>,
        sliding_window: Option<i64>,
    ) -> Result<CacheAttentionRead, CacheResidencyError> {
        if offset < 0
            || query_len <= 0
            || transient_len.is_some_and(|len| len < 0)
            || sliding_window.is_some_and(|window| window <= 0)
            || (transient_len.is_none() && query_len > offset)
        {
            return Err(CacheResidencyError::InvalidTokenRange {
                start: 0,
                end: query_len,
            });
        }
        let query_start = if transient_len.is_some() {
            offset
        } else {
            offset
                .checked_sub(query_len)
                .ok_or(CacheResidencyError::InvalidTokenRange {
                    start: 0,
                    end: query_len,
                })?
        };
        let context_end = offset
            .checked_add(transient_len.unwrap_or(0))
            .ok_or_else(|| {
                CacheResidencyError::Runtime("attention context extent overflowed".into())
            })?;
        let visible_start = LiveCacheStream::history_start(query_start, sliding_window);
        let pages = self.layer_block_ids(
            stream.global_layer,
            stream.representation,
            visible_start,
            offset,
            stream.protected_prefix,
        )?;
        Ok(CacheAttentionRead {
            pages,
            query_start,
            query_len,
            visible_start,
            context_end,
        })
    }

    /// Seals the current dirty tail without changing its caller-owned tensors on failure.
    pub fn seal_stream(
        &self,
        stream: &LiveCacheStream,
        state: &mut CacheStreamState<M::Tensor>,
    ) -> Result<(), CacheResidencyError> {
        if let Some(tail) = &state.tail {
            state.tail_start =
                self.seal_stream_tail(stream, state.tail_start, tail.clone(), state.kv_layout)?;
            state.publication = PAGE_PUBLICATION.load(Ordering::Relaxed);
            state.tail = None;
            state.spare = 0;
        }
        Ok(())
    }

    /// Seals a dirty tail without changing its caller-owned tensors on failure.
    fn seal_stream_tail(
        &self,
        stream: &LiveCacheStream,
        start: i64,
        values: [M::Tensor; 2],
        kv_layout: Option<([i32; 2], &'static str)>,
    ) -> Result<i64, CacheResidencyError> {
        let shape = M::shape(&values[0]);
        let axis = sequence_axis(stream.representation, shape)?;
        let end = start
            .checked_add(i64::from(shape[axis]))
            .ok_or_else(|| CacheResidencyError::Runtime("cache tail frontier overflowed".into()))?;
        let page = CacheBlockArrays::from_parts(stream.representation, values);
        self.seal_pending_page(stream, start, end, page, kv_layout)?;
        Ok(end)
    }

    fn seal_pending_page(
        &self,
        stream: &LiveCacheStream,
        start: i64,
        end: i64,
        page: Page<M>,
        kv_layout: Option<([i32; 2], &'static str)>,
    ) -> Result<CacheBlockId, CacheResidencyError> {
        let bytes = page_bytes::<M>(&page);
        self.set_tail_state(stream.global_layer, stream.representation, 0, end)?;
        let result = self.publish_page(
            CacheBlockId {
                session_id: self.session_id,
                global_layer: stream.global_layer,
                representation: stream.representation,
                start,
                end,
                rank: stream.rank,
            },
            page,
            end <= stream.protected_prefix,
            kv_layout,
        );
        result.map_err(|operation| {
            match self.set_tail_state(stream.global_layer, stream.representation, bytes, end) {
                Ok(()) => operation,
                Err(rollback) => CacheResidencyError::Rollback {
                    operation: Box::new(operation),
                    rollback: Box::new(rollback),
                },
            }
        })
    }
}

fn sequence_axis(
    representation: CacheRepresentation,
    shape: &[i32],
) -> Result<usize, CacheResidencyError> {
    match representation {
        CacheRepresentation::CompressedLatentRotary if shape.len() == 3 => Some(1),
        CacheRepresentation::CompressedLatentRotary => None,
        _ => shape.len().checked_sub(2),
    }
    .ok_or_else(|| CacheResidencyError::ArrayMismatch("cache tensor has no sequence axis".into()))
}

impl<M> CacheResidencyManager<M>
where
    M: oi_kit_inference_core::cache::mechanisms::LiveCacheSelectedReadBackend<Event: 'static>,
{
    /// Reads precisely the selected positions. Each page is copied and retired
    /// separately so the next page can reuse its device budget.
    pub fn read_indexed_stream(
        &self,
        stream: &LiveCacheStream,
        state: &CacheStreamState<M::Tensor>,
        batch: i32,
        positions: &[i32],
        queue: &Queue<M>,
    ) -> Result<([M::Tensor; 2], u64), CacheResidencyError> {
        let read = self.plan_indexed_read(
            stream,
            state.offset,
            state.tail.as_ref().map(|_| state.tail_start),
            positions,
        )?;
        let mut pages = self.prefetch_blocks(read.pages.iter().map(|(id, _)| id), queue)?;
        let mut parts = [Vec::new(), Vec::new()];
        let mut selected_bytes = 0u64;
        for (_, rows) in &read.pages {
            let lease = pages.next_block()?.ok_or_else(|| {
                CacheResidencyError::Runtime("planned indexed cache page is missing".into())
            })?;
            self.record_selected_attention(stream.global_layer, 1, lease.bytes(), 0)?;
            let CacheBlockArrays::KeyValue { keys, values } = lease.arrays() else {
                return Err(CacheResidencyError::ArrayMismatch(
                    "selected history has incompatible representation".into(),
                ));
            };
            let [keys, values] = [keys.clone(), values.clone()];
            let copied = M::gather_token_rows([&keys, &values], batch, rows, queue, lease)?;
            let (copied, _) = self.decoded_pair(stream, state, copied.each_ref(), queue)?;
            for (parts, tensor) in parts.iter_mut().zip(copied) {
                selected_bytes = selected_bytes.saturating_add(M::bytes(&tensor));
                parts.push(tensor);
            }
        }
        if !read.tail.is_empty() {
            let [keys, values] = state.tail.as_ref().ok_or_else(|| {
                CacheResidencyError::Runtime("planned indexed cache tail is missing".into())
            })?;
            let copied = M::gather_token_rows([keys, values], batch, &read.tail, queue, ())?;
            let (copied, _) = self.decoded_pair(stream, state, copied.each_ref(), queue)?;
            let bytes = copied.iter().map(M::bytes).sum::<u64>();
            selected_bytes = selected_bytes.saturating_add(bytes);
            self.record_selected_attention(stream.global_layer, 1, bytes, 0)?;
            for (parts, tensor) in parts.iter_mut().zip(copied) {
                parts.push(tensor);
            }
        }
        let [keys, values] = parts;
        let join = |parts: &[M::Tensor]| {
            M::concatenate_tokens(&parts.iter().collect::<Vec<_>>(), 2, queue)
        };
        Ok((
            [join(&keys)?, join(&values)?],
            selected_bytes.saturating_mul(2),
        ))
    }

    /// Copies a requested append-stream interval without pinning its entire
    /// history. Each compact copy is complete before acquiring the next page.
    pub fn read_append_stream(
        &self,
        stream: &LiveCacheStream,
        state: &CacheStreamState<M::Tensor>,
        range: Range<i64>,
        queue: &Queue<M>,
    ) -> Result<M::Tensor, CacheResidencyError> {
        let tail = state.tail.as_ref().map(|_| state.tail_start..state.offset);
        let read = self.plan_stream_read(stream, tail, range)?;
        let mut parts = Vec::with_capacity(read.pages.len() + usize::from(read.tail.is_some()));
        for (id, slice) in read.pages {
            let lease = self.lease_block(&id, queue)?;
            self.record_append_stream_read(stream.global_layer, 1, lease.bytes(), 0)?;
            let CacheBlockArrays::AppendStream { records, .. } = lease.arrays() else {
                return Err(CacheResidencyError::ArrayMismatch(
                    "append stream has incompatible stored representation".into(),
                ));
            };
            let records = records.clone();
            parts.push(M::copy_token_slice(&records, 2, slice, queue, lease)?);
        }
        if let Some(slice) = read.tail {
            let [records, _] = state.tail.as_ref().ok_or_else(|| {
                CacheResidencyError::Runtime("planned append-stream tail is missing".into())
            })?;
            parts.push(M::slice_tokens(records, 2, slice, queue)?);
        }
        M::concatenate_tokens(&parts.iter().collect::<Vec<_>>(), 2, queue).map_err(Into::into)
    }
}

impl<M: LiveCacheAppendBackend<Event: 'static>> CacheResidencyManager<M> {
    /// Drives one admitted attention scan and accounts for the exact blocks used.
    pub fn run_attention_scan(
        &self,
        stream: &LiveCacheStream,
        state: &CacheStreamState<M::Tensor>,
        read: CacheAttentionRead,
        transient: Option<[&M::Tensor; 2]>,
        window: Option<i64>,
        queue: &Queue<M>,
        reported_scratch: Option<&oi_kit_inference_nn::AttentionScanScratch>,
        mut accumulator: impl oi_kit_inference_core::cache::mechanisms::CacheAttentionAccumulator<
            M::Tensor,
            Queue<M>,
        >,
    ) -> Result<M::Tensor, CacheResidencyError> {
        use oi_kit_inference_core::cache::mechanisms::CacheAttentionInput;

        let mut scanned_blocks = 0u64;
        let mut scanned_bytes = 0u64;
        let mut scratch = 0u64;
        let mut record = |bytes| {
            scratch = scratch.max(bytes);
            if let Some(report) = reported_scratch {
                report.record(bytes);
            } else if transient.is_some() {
                oi_kit_inference_nn::AttentionScanScratch::record_submission(bytes);
            }
        };
        let packed_strides = if let Some((widths, name)) = state.kv_layout {
            let dtype = stored_dtype(name)?;
            if self
                .attention_tables(stream, widths, dtype.clone())?
                .is_some_and(|binding| {
                    (transient.is_none() || !binding.rotated.contains(&true))
                        && accumulator.bind_packed_kv(binding)
                })
            {
                let mut expected = widths.map(|w| (dtype.clone(), w));
                for (i, encoding) in self.encodings(stream).into_iter().enumerate() {
                    if let Some(bytes) = encoding
                        .packed_bytes(widths[i] as usize)
                        .map_err(|e| CacheResidencyError::ArrayMismatch(e.to_string()))?
                    {
                        expected[i] = (StoredDtype::U8, bytes as i32);
                    }
                }
                Some(expected)
            } else {
                None
            }
        } else {
            None
        };
        // Never pin extra pages during promotion, fallback reconstruction
        // or multi-row prefill. Bound both graph depth and score workspace.
        let batch_size = if read.query_len == 1
            && transient.is_none()
            && (state.kv_layout.is_none() || packed_strides.is_some())
            && self.options().host_budget_bytes() == 0
            && matches!(
                self.options().live_disk_policy(),
                LiveCacheDiskPolicy::Disabled
            )
            && accumulator.supports_page_batch()
        {
            // Larger resident budgets allow longer groups without changing
            // the caller's page geometry or the order of the recurrence.
            let tokens = if self.options().device_budget_bytes() >= 1 << 30 {
                16384
            } else {
                4096
            };
            (tokens / self.options().block_size_tokens()).clamp(1, 8) as usize
        } else {
            1
        };
        let passes = accumulator.scan().passes();
        let operands = |pair: [&M::Tensor; 2]| {
            if let Some(strides) = &packed_strides {
                for (tensor, (dtype, stride)) in pair.into_iter().zip(strides) {
                    if &M::dtype(tensor) != dtype || M::shape(tensor).last() != Some(stride) {
                        return Err(CacheResidencyError::ArrayMismatch(
                            "invalid packed attention operand".into(),
                        ));
                    }
                }
                Ok((pair.map(Clone::clone), 0))
            } else {
                self.decoded_pair(stream, state, pair, queue)
            }
        };
        for pass in 0..passes {
            if pass > 0 {
                accumulator.begin_pass(pass, queue)?;
            }
            let mut pages = self.prefetch_blocks(&read.pages, queue)?;
            let mut batch = Vec::new();
            while let Some(lease) = pages.next_block()? {
                let id = lease.id();
                let positions = id.start..id.end;
                let ([first, second], decoded) = operands(lease.arrays().arrays())?;
                scanned_blocks += 1;
                scanned_bytes += lease.bytes();
                if batch_size > 1 {
                    batch.push(
                        oi_kit_inference_core::cache::mechanisms::CacheAttentionPage {
                            positions,
                            tensors: [first, second],
                            lease,
                        },
                    );
                    if batch.len() == batch_size {
                        record(accumulator.accumulate_pages(std::mem::take(&mut batch), queue)?);
                    }
                    continue;
                }
                record(
                    accumulator
                        .accumulate(
                            CacheAttentionInput::SealedPage,
                            positions,
                            [&first, &second],
                            queue,
                            lease,
                        )?
                        .saturating_add(decoded),
                );
            }
            if !batch.is_empty() {
                record(accumulator.accumulate_pages(batch, queue)?);
            }
            if let Some([first, second]) = state.tail.as_ref().filter(|_| state.deferred) {
                let size = self.options().block_size_tokens();
                let mut start = 0i32;
                while start < state.offset as i32 {
                    let end = start.saturating_add(size).min(state.offset as i32);
                    let k = M::slice_tokens(first, 2, start..end, queue)?;
                    let v = M::slice_tokens(second, 2, start..end, queue)?;
                    scanned_blocks += 1;
                    scanned_bytes += M::bytes(&k) + M::bytes(&v);
                    record(accumulator.accumulate(
                        CacheAttentionInput::SealedPage,
                        i64::from(start)..i64::from(end),
                        [&k, &v],
                        queue,
                        (),
                    )?);
                    start = end;
                }
            } else if let Some([first, second]) = &state.tail {
                scanned_blocks += 1;
                scanned_bytes += M::bytes(first) + M::bytes(second);
                let (dense, decoded) = operands([first, second])?;
                record(
                    accumulator
                        .accumulate(
                            CacheAttentionInput::RetainedTail,
                            state.tail_start..state.offset,
                            dense.each_ref(),
                            queue,
                            (),
                        )?
                        .saturating_add(decoded),
                );
            }
            if let Some([first, second]) = transient {
                scanned_blocks += 1;
                scanned_bytes += M::bytes(first) + M::bytes(second);
                record(accumulator.accumulate(
                    CacheAttentionInput::Transient,
                    state.offset..read.context_end,
                    [first, second],
                    queue,
                    (),
                )?);
            }
        }
        let fused = accumulator.fused_pages();
        let output = accumulator.finish(queue)?;
        if fused > 0 {
            self.inner
                .kv_tables
                .lock()
                .map_err(|_| CacheResidencyError::ManagerPoisoned)?
                .fused += fused;
        }
        if packed_strides.is_some() {
            self.inner
                .kv_tables
                .lock()
                .map_err(|_| CacheResidencyError::ManagerPoisoned)?
                .direct += scanned_blocks
                - if transient.is_some() {
                    passes as u64
                } else {
                    0
                };
        }
        if transient.is_none() {
            if let Some(window) = window {
                self.discard_stream_history(stream, state.offset, window)?;
            }
        }
        self.record_attention_scan(
            stream.global_layer,
            read.query_len > 1,
            scanned_blocks,
            scanned_bytes,
            scratch,
        )?;
        Ok(output)
    }
}

impl<M> CacheResidencyManager<M>
where
    M: oi_kit_inference_core::cache::mechanisms::LiveCacheReadSubmissionBackend<Event: 'static>,
{
    /// Supplies compressed history to the portable reconstruction operator.
    /// Each source page remains leased until the reconstructed block settles.
    pub fn scan_compressed_history<T: oi_kit_inference_nn::Tensor>(
        &self,
        stream: &LiveCacheStream,
        state: &CacheStreamState<M::Tensor>,
        query_tokens: i32,
        queue: &Queue<M>,
        tensor: impl Fn(M::Tensor) -> T,
        mut visit: impl FnMut(
            oi_kit_inference_nn::CompressedAttentionBlock<T>,
        ) -> Result<u64, oi_kit_inference_nn::Error>,
    ) -> Result<oi_kit_inference_nn::CompressedAttentionScan, oi_kit_inference_nn::Error> {
        use oi_kit_inference_core::cache::mechanisms::CacheReadSubmission;
        use oi_kit_inference_nn::{
            CompressedAttentionBlock, CompressedAttentionScan, CompressedAttentionState, Error,
        };

        let ids = self
            .layer_block_ids(
                stream.global_layer,
                stream.representation,
                0,
                state.offset,
                0,
            )
            .map_err(Error::backend)?;
        let mut pages = self.prefetch_blocks(ids, queue).map_err(Error::backend)?;
        let mut scan = CompressedAttentionScan::default();
        let mut accumulate = |start, end, [latent, rotary]: [&M::Tensor; 2], bytes| {
            let scratch = visit(CompressedAttentionBlock {
                start,
                end,
                state: CompressedAttentionState {
                    latent: tensor(latent.clone()),
                    rotary: tensor(rotary.clone()),
                },
            })?;
            scan.blocks += 1;
            scan.bytes += bytes;
            scan.reconstruction_scratch_bytes = scan.reconstruction_scratch_bytes.max(scratch);
            Ok::<_, Error>(())
        };
        while let Some(lease) = pages.next_block().map_err(Error::backend)? {
            let (start, end, bytes) = (lease.id().start, lease.id().end, lease.bytes());
            let [latent, rotary] = lease.arrays().arrays().map(Clone::clone);
            let scope = M::begin_cache_read(queue, lease).map_err(Error::backend)?;
            accumulate(start, end, [&latent, &rotary], bytes)?;
            scope.settle().map_err(Error::backend)?;
        }
        if let Some([latent, rotary]) = &state.tail {
            accumulate(
                state.tail_start,
                state.offset,
                [latent, rotary],
                M::bytes(latent) + M::bytes(rotary),
            )?;
        }
        self.record_attention_scan(
            stream.global_layer,
            query_tokens > 1,
            scan.blocks,
            scan.bytes,
            scan.reconstruction_scratch_bytes,
        )
        .map_err(Error::backend)?;
        Ok(scan)
    }
}
