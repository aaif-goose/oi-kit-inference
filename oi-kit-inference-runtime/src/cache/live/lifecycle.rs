//! Session lifecycle, block catalog mutation, and manager reset operations.

use super::*;
use oi_kit_inference_core::execution_control::SnapshotEstimate;

/// Retained CPU catalog estimate shared by live snapshots and publication forecasts.
pub(crate) fn catalog_metadata_bytes(pages: u64, streams: u64) -> Option<u64> {
    65536_u64
        .checked_add(pages.checked_mul(8192)?)?
        .checked_add(streams.checked_mul(256)?)
}

impl<M: LiveCacheBackend> CacheResidencyManager<M> {
    /// Creates an empty manager with globally shared finite limits.
    pub fn new(options: PagedCacheOptions) -> Result<Self, CacheResidencyError> {
        if let LiveCacheDiskPolicy::Enabled { directory, .. } = options.live_disk_policy() {
            fs::create_dir_all(directory).map_err(|source| CacheResidencyError::Io {
                action: "create live cache directory",
                path: directory.clone(),
                source,
            })?;
        }
        let queue_capacity = match options.live_disk_policy() {
            LiveCacheDiskPolicy::Disabled => 0,
            LiveCacheDiskPolicy::Enabled { queue_capacity, .. } => *queue_capacity,
        };
        let effective_queue_capacity = queue_capacity.max(1);
        let telemetry = CacheResidencyTelemetry::new(effective_queue_capacity);
        let (disk_worker, host_demotion_worker) = match options.worker_context() {
            Some(context) => context.start(effective_queue_capacity)?,
            None => {
                let disk = DiskWorker::new(effective_queue_capacity)?;
                let (demotion, _thread) = HostDemotionWorker::new()?;
                (Arc::new(disk), Arc::new(demotion))
            }
        };
        let recent_device_blocks = options.recent_device_blocks();
        let eviction_policy = options.eviction_policy();
        let device_budget_bytes = options.device_budget_bytes();
        let host_budget_bytes = options.host_budget_bytes();
        let disk_budget_bytes = match options.live_disk_policy() {
            LiveCacheDiskPolicy::Disabled => None,
            LiveCacheDiskPolicy::Enabled { budget_bytes, .. } => Some(*budget_bytes),
        };
        let session_id = NEXT_SESSION_ID.fetch_add(1, Ordering::Relaxed);
        let pool = match options.pool().cloned() {
            Some(pool) => pool,
            None => options.create_pool()?,
        };
        let pool_membership = Arc::new(pool.register_manager(session_id)?);
        Ok(Self {
            session_id,
            inner: Arc::new(CacheResidencyManagerInner {
                kv_tables: Default::default(),
                options,
                state: Arc::new(Mutex::new(CacheManagerState {
                    pool,
                    usage: CachePoolUsage::default(),
                    pool_membership: Arc::clone(&pool_membership),
                    generation: 0,
                    background_disk_error: None,
                    blocks: PageCatalog::new(eviction_policy),
                    history_retentions: Vec::new(),
                    host_write_reservations: HashMap::new(),
                    retiring_host_demotions: HashMap::new(),
                    retiring_disk_reads: HashMap::new(),
                    transfer_device: None,
                    telemetry,
                    recent_device_blocks,
                    device_budget_bytes,
                    host_budget_bytes,
                    disk_budget_bytes,
                })),
                host_demotion_worker,
                disk_worker: Some(disk_worker),
                pool_membership,
            }),
        })
    }

    /// Returns the live cache identity included in every block id.
    pub const fn session_id(&self) -> u64 {
        self.session_id
    }

    /// Creates an independent mapping and private tail accounting in the same pool.
    /// Each mapping retains the current immutable resources. A pending transfer
    /// stays with its submitting namespace; its stable source is sufficient here.
    pub fn fork_session(&self, stream: &Queue<M>) -> Result<Self, CacheResidencyError> {
        self.bind_transfer_device(stream)?;
        self.fork_catalog(|_| true)
    }

    pub(crate) fn fork_streams(
        &self,
        queue: &Queue<M>,
        streams: impl IntoIterator<Item = CacheStreamId>,
    ) -> Result<Self, CacheResidencyError> {
        self.bind_transfer_device(queue)?;
        let streams = streams
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>();
        self.fork_catalog(|id| streams.contains(&id))
    }

    /// Forks namespace metadata on the bound device without selecting a queue.
    pub(crate) fn fork_catalog(
        &self,
        includes: impl Fn(CacheStreamId) -> bool,
    ) -> Result<Self, CacheResidencyError> {
        self.fork_catalog_range(includes, None)
    }

    /// Retains only sealed pages intersecting this read and its complete append-only tail.
    pub(crate) fn fork_attention_stream(
        &self,
        queue: &Queue<M>,
        stream: CacheStreamId,
        range: std::ops::Range<i64>,
    ) -> Result<Self, CacheResidencyError> {
        self.bind_transfer_device(queue)?;
        self.fork_catalog_range(|id| id == stream, Some(range))
    }

    fn fork_catalog_range(
        &self,
        includes: impl Fn(CacheStreamId) -> bool,
        range: Option<std::ops::Range<i64>>,
    ) -> Result<Self, CacheResidencyError> {
        let fork = Self::new(self.options().clone().with_pool(self.pool().clone())?)?;
        {
            let mut source = self.lock()?;
            if let Some(error) = source.background_disk_error.take() {
                return Err(error.into());
            }
            let mut child = fork.lock()?;
            child.transfer_device.clone_from(&source.transfer_device);
            for (id, record) in source.blocks.iter().filter(|(id, _)| {
                includes(CacheStreamId::from(*id))
                    && range
                        .as_ref()
                        .is_none_or(|r| id.start < r.end && id.end > r.start)
            }) {
                let protected = source.blocks.lifecycle.is_protected_prefix(id)?;
                let id = CacheBlockId {
                    session_id: fork.session_id,
                    ..id.clone()
                };
                let backing = record.physical.backing().cloned();
                let physical = if let Some(device) = record.physical.device_resource() {
                    LiveCacheBlockStorage::device(id.clone(), device.clone(), backing)
                } else if let Some(host) = record.host_block() {
                    LiveCacheBlockStorage::host(id.clone(), host.clone(), backing)
                } else {
                    LiveCacheBlockStorage::disk(
                        id.clone(),
                        backing.expect("disk page owns backing"),
                    )
                };
                child.blocks.lifecycle.insert(id.clone(), protected)?;
                child.blocks.insert(
                    id,
                    CacheBlockRecord {
                        physical,
                        kv_layout: record.kv_layout,
                        publication: record.publication,
                        bytes: record.bytes,
                        shapes: record.shapes.clone(),
                        dtypes: record.dtypes.clone(),
                        imported: record.imported,
                    },
                );
            }
            for (stream, tail) in source
                .blocks
                .lifecycle
                .tails()
                .filter(|(id, _)| includes(*id))
            {
                child.blocks.lifecycle.set_tail(stream, tail);
            }
            let bytes = u64::try_from(child.blocks.lifecycle.tail_bytes()).map_err(|_| {
                CachePoolError::AccountingOverflow {
                    operation: "forked mutable tails",
                }
            })?;
            child.pool_membership.admit_initial_tails(bytes)?;
            publish_usage(&mut child);
        }
        Ok(fork)
    }

    /// Each mapping retains the logical pages and copies only catalog metadata.
    pub fn snapshot_estimate(&self) -> Option<SnapshotEstimate> {
        self.estimate_catalog(|_| true)
    }

    pub(crate) fn estimate_streams(
        &self,
        streams: impl IntoIterator<Item = CacheStreamId>,
    ) -> Option<SnapshotEstimate> {
        let streams = streams
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>();
        self.estimate_catalog(|id| streams.contains(&id))
    }

    fn estimate_catalog(
        &self,
        includes: impl Fn(CacheStreamId) -> bool,
    ) -> Option<SnapshotEstimate> {
        let state = self.lock().ok()?;
        // Manager and worker bookkeeping, page indices and descriptors, and the
        // per-stream frontier map (which can be populated even without pages).
        let (pages, payload) = state
            .blocks
            .iter()
            .filter(|(id, _)| includes(CacheStreamId::from(*id)))
            .try_fold((0u64, 0u64), |(pages, bytes), (_, record)| {
                Some((pages.checked_add(1)?, bytes.checked_add(record.bytes)?))
            })?;
        let streams = u64::try_from(
            state
                .blocks
                .lifecycle
                .tails()
                .filter(|(id, _)| includes(*id))
                .count(),
        )
        .ok()?;
        let copy_bytes = catalog_metadata_bytes(pages, streams)?;
        let retained_bytes = copy_bytes.checked_add(payload)?;
        Some(SnapshotEstimate {
            retained_bytes,
            copy_bytes,
        })
    }

    /// Returns validated paged-cache options.
    pub fn options(&self) -> &PagedCacheOptions {
        &self.inner.options
    }

    /// Returns the aggregate process pool accounting for this manager.
    pub fn pool(&self) -> &CacheResidencyPool {
        self.inner.pool_membership.pool()
    }

    pub(super) fn lock(&self) -> Result<MutexGuard<'_, CacheManagerState<M>>, CacheResidencyError> {
        self.inner
            .state
            .lock()
            .map_err(|_| CacheResidencyError::ManagerPoisoned)
    }

    /// The filtered, immutable reader's tail charge can outlive its catalog.
    pub(crate) fn tail_membership(&self) -> Arc<super::super::CachePoolMembership> {
        Arc::clone(&self.inner.pool_membership)
    }

    /// Binds the manager to the transfer device selected by `stream`.
    pub fn bind_transfer_device(&self, stream: &Queue<M>) -> Result<(), CacheResidencyError> {
        let device = M::device(stream)?;
        let mut state = self.lock()?;
        match &state.transfer_device {
            Some(bound) if *bound != device => Err(CacheResidencyError::Runtime(format!(
                "paged cache is bound to device {bound:?} but received {device:?}"
            ))),
            Some(_) => Ok(()),
            None => {
                state.transfer_device = Some(device);
                Ok(())
            }
        }
    }

    /// Updates the mutable tail's logical byte count and end position.
    pub fn set_tail_state(
        &self,
        layer: usize,
        representation: CacheRepresentation,
        bytes: u64,
        end: i64,
    ) -> Result<(), CacheResidencyError> {
        let mut state = self.lock()?;
        let stream = CacheStreamId::new(layer, representation);
        let previous_bytes = state
            .blocks
            .lifecycle
            .tail(stream)
            .map_or(0, |tail| tail.bytes);
        state.check_device_growth(bytes.saturating_sub(previous_bytes))?;
        let previous = state
            .blocks
            .lifecycle
            .set_tail(stream, MutableCacheTail { bytes, end });
        let allocated = previous.is_none_or(|tail| tail.bytes == 0) && bytes > 0;
        if allocated {
            state.telemetry.report.tail_allocations += 1;
        }
        if let Err(error) = self.rebalance(state, None, false) {
            let mut state = self.lock()?;
            state.blocks.lifecycle.restore_tail(stream, previous);
            if allocated {
                state.telemetry.report.tail_allocations =
                    state.telemetry.report.tail_allocations.saturating_sub(1);
            }
            publish_usage(&mut state);
            return Err(error);
        }
        Ok(())
    }

    /// Publishes a completed mutable tail range as an immutable cache block.
    pub fn seal_block(
        &self,
        global_layer: usize,
        start: i64,
        end: i64,
        rank: Option<CacheRankIdentity>,
        arrays: Page<M>,
        protected_prefix: bool,
    ) -> Result<CacheBlockId, CacheResidencyError> {
        let id = CacheBlockId {
            session_id: self.session_id,
            global_layer,
            representation: arrays.representation(),
            start,
            end,
            rank,
        };
        self.publish_page(id, arrays, protected_prefix, None)
    }

    pub(super) fn publish_page(
        &self,
        id: CacheBlockId,
        arrays: Page<M>,
        protected_prefix: bool,
        kv_layout: Option<([i32; 2], &'static str)>,
    ) -> Result<CacheBlockId, CacheResidencyError> {
        if id.representation == CacheRepresentation::KeyValue
            && !self.options().kv_compression().is_dense()
            && kv_layout.is_none()
        {
            return Err(CacheResidencyError::ArrayMismatch(
                "encoded pages require logical KV geometry from stream append".into(),
            ));
        }
        if id.start < 0 || id.end <= id.start {
            return Err(CacheResidencyError::InvalidTokenRange {
                start: id.start,
                end: id.end,
            });
        }
        validate_block_arrays::<M>(&arrays, id.end - id.start, self.options().kv_compression())?;
        M::settle_tensors(&arrays.arrays())?;
        let mut state = self.lock()?;
        if state.blocks.contains_key(&id) {
            return Err(CacheLifecycleError::DuplicateBlock(id).into());
        }
        let bytes = page_bytes::<M>(&arrays);
        state.check_device_growth(bytes)?;
        let record = CacheBlockRecord {
            kv_layout,
            publication: next_page_publication(),
            shapes: page_shapes::<M>(&arrays),
            dtypes: page_dtypes::<M>(&arrays)?,
            physical: LiveCacheBlockStorage::device(
                id.clone(),
                DevicePage::new(&state.pool, arrays)?,
                None,
            ),
            bytes,
            imported: false,
        };
        state
            .blocks
            .lifecycle
            .insert(id.clone(), protected_prefix)
            .map_err(CacheResidencyError::from)?;
        state.blocks.insert(id.clone(), record);
        if let Err(error) = self.rebalance(state, Some(&id), false) {
            let mut state = self.lock()?;
            if let Some(record) = state.blocks.remove(&id) {
                state.blocks.lifecycle.remove(&id)?;
                cancel_record_operation(&record, &mut state.telemetry.report);
            }
            publish_usage(&mut state);
            return Err(error);
        }
        let mut state = self.lock()?;
        state.telemetry.report.block_seals += 1;
        Ok(id)
    }

    /// Checks retained named records without promoting payloads or changing counters.
    /// A mutable tail must be restored by its owning state, never reconstructed from pages.
    pub fn validate_append_stream_layout(
        &self,
        layer: usize,
        lane: u32,
        rank: Option<CacheRankIdentity>,
        spec: &oi_kit_inference_core::cache::append_stream::AppendStreamSpec,
        limits: oi_kit_inference_core::cache::append_stream::AppendStreamLimits,
    ) -> Result<(), CacheResidencyError> {
        use oi_kit_inference_nn::TensorElementType as T;
        let dtype = dtype_name(match spec.element {
            T::Bool => StoredDtype::Bool,
            T::F16 => StoredDtype::F16,
            T::Bf16 => StoredDtype::BF16,
            T::F32 => StoredDtype::F32,
            T::F64 => StoredDtype::F64,
            T::I8 => StoredDtype::I8,
            T::I16 => StoredDtype::I16,
            T::I32 => StoredDtype::I32,
            T::I64 => StoredDtype::I64,
            T::U8 => StoredDtype::U8,
            T::U16 => StoredDtype::U16,
            T::U32 => StoredDtype::U32,
            T::U64 => StoredDtype::U64,
            T::Complex64 => StoredDtype::C64,
        })?;
        let representation = CacheRepresentation::AppendStream {
            slot: spec.slot,
            lane,
        };
        let state = self.lock()?;
        if state
            .blocks
            .lifecycle
            .tail(CacheStreamId::new(layer, representation))
            .is_some_and(|tail| tail.bytes != 0)
        {
            return Err(CacheResidencyError::ArrayMismatch(
                "cannot reopen an append stream with an unsealed mutable tail".into(),
            ));
        }
        let mut frontier = 0;
        for (id, record) in
            state
                .blocks
                .stream_before(self.session_id, layer, representation, i64::MAX)
        {
            let count = id.end - id.start;
            if id.start != frontier
                || count <= 0
                || count > limits.page_entries as i64
                || id.end > limits.entries as i64
                || id.rank != rank
                || record.shapes
                    != [
                        vec![1, 1, count as i32, spec.width],
                        vec![1, 1, count as i32, 0],
                    ]
                || record.dtypes.iter().any(|actual| *actual != dtype)
            {
                return Err(CacheResidencyError::ArrayMismatch(
                    "stored append stream differs from its declared geometry or range".into(),
                ));
            }
            frontier = id.end;
        }
        Ok(())
    }

    /// Returns ordered block identities for a layer and visible token range.
    pub fn layer_block_ids(
        &self,
        layer: usize,
        representation: CacheRepresentation,
        visible_start: i64,
        visible_end: i64,
        prefix_tokens: i64,
    ) -> Result<Vec<CacheBlockId>, CacheResidencyError> {
        let state = self.lock()?;
        let catalog = &state.blocks;
        if visible_start <= prefix_tokens.max(0) {
            return Ok(catalog
                .stream_before(self.session_id, layer, representation, visible_end)
                .map(|(id, _)| id.clone())
                .collect());
        }
        let mut ids = Vec::new();
        if prefix_tokens > 0 {
            ids.extend(
                catalog
                    .stream_before(
                        self.session_id,
                        layer,
                        representation,
                        prefix_tokens.min(visible_end),
                    )
                    .map(|(id, _)| id.clone()),
            );
        }
        ids.extend(
            catalog
                .stream_overlapping(
                    self.session_id,
                    layer,
                    representation,
                    visible_start,
                    visible_end,
                )
                .filter(|(id, _)| id.start >= prefix_tokens)
                .map(|(id, _)| id.clone()),
        );
        Ok(ids)
    }

    /// Catalogs only blocks intersecting sorted selected positions. The returned
    /// metadata is bounded by the selection, including widely separated rows.
    pub fn selected_layer_block_ids(
        &self,
        layer: usize,
        representation: CacheRepresentation,
        positions: &[i32],
    ) -> Result<Vec<CacheBlockId>, CacheResidencyError> {
        let state = self.lock()?;
        Ok(state
            .blocks
            .stream_overlapping(
                self.session_id,
                layer,
                representation,
                positions.first().copied().map_or(0, i64::from),
                positions.last().map_or(0, |p| i64::from(*p) + 1),
            )
            .filter(|(id, _)| {
                let index = positions.partition_point(|p| i64::from(*p) < id.start);
                positions.get(index).is_some_and(|p| i64::from(*p) < id.end)
            })
            .map(|(id, _)| id.clone())
            .collect())
    }

    /// Returns the greatest logical end position stored for a layer.
    pub fn layer_end(
        &self,
        layer: usize,
        representation: CacheRepresentation,
    ) -> Result<i64, CacheResidencyError> {
        let state = self.lock()?;
        Ok(state
            .blocks
            .stream_before(self.session_id, layer, representation, i64::MAX)
            .map(|(id, _)| id.end)
            .max()
            .unwrap_or(0))
    }

    /// Removes one unleased cache block from all tiers.
    pub fn remove_block(&self, id: &CacheBlockId) -> Result<(), CacheResidencyError> {
        let mut state = self.lock()?;
        if !state.blocks.contains_key(id) {
            return Err(CacheLifecycleError::MissingBlock(id.clone()).into());
        }
        state.blocks.lifecycle.remove(id)?;
        let tickets = advance_generation_locked(&mut state);
        state
            .blocks
            .remove(id)
            .expect("validated cache block still present");
        publish_usage(&mut state);
        drop(state);
        self.retire_tickets(&tickets)?;
        Ok(())
    }

    /// Retains a checkpoint's sealed sliding prefix without materializing it.
    /// Existing blocks remain charged to this manager and its finite pool, and
    /// may still move between tiers. Dead metadata is pruned on every admission
    /// and discard; live storage is proportional to outstanding checkpoints.
    pub fn retain_history(
        &self,
        global_layer: usize,
        representation: CacheRepresentation,
        start: i64,
        end: i64,
    ) -> Result<Arc<CacheHistoryRetention>, CacheResidencyError> {
        let mut state = self.lock()?;
        state
            .history_retentions
            .retain(|entry| entry.strong_count() > 0);
        let retained = Arc::new(CacheHistoryRetention {
            global_layer,
            representation,
            start,
            end,
        });
        state.history_retentions.push(Arc::downgrade(&retained));
        Ok(retained)
    }

    /// Discards layer blocks entirely before every live checkpoint's window.
    pub fn discard_before(
        &self,
        layer: usize,
        representation: CacheRepresentation,
        visible_start: i64,
        prefix_tokens: i64,
    ) -> Result<(), CacheResidencyError> {
        if self.options().retains_discarded_for_persistence() {
            return Ok(());
        }
        let mut state = self.lock()?;
        state
            .history_retentions
            .retain(|entry| entry.strong_count() > 0);
        // A nonempty page ending at or before visible_start starts strictly before it.
        let ids = state
            .blocks
            .stream_before(self.session_id, layer, representation, visible_start)
            .filter(|(id, record)| {
                id.end <= visible_start
                    && id.end > prefix_tokens
                    && state.blocks.lifecycle.lease_count(id).ok() == Some(0)
                    && !record.imported
                    && !state.history_retentions.iter().any(|entry| {
                        entry
                            .upgrade()
                            .is_some_and(|retained| retained.contains(id))
                    })
            })
            .map(|(id, _)| id.clone())
            .collect::<Vec<_>>();
        let tickets = if ids.is_empty() {
            Vec::new()
        } else {
            advance_generation_locked(&mut state)
        };
        for id in ids {
            if state.blocks.remove(&id).is_some() {
                state.blocks.lifecycle.remove(&id)?;
                state.telemetry.report.discarded_sliding_blocks += 1;
            }
        }
        publish_usage(&mut state);
        drop(state);
        self.retire_tickets(&tickets)?;
        Ok(())
    }

    /// Clears every live block and advances the manager generation.
    pub fn clear(&self) -> Result<(), CacheResidencyError> {
        let mut state = self.lock()?;
        state.blocks.lifecycle.clear()?;
        let tickets = advance_generation_locked(&mut state);

        state.blocks.clear();
        publish_usage(&mut state);
        drop(state);
        self.retire_tickets(&tickets)?;
        Ok(())
    }
}

pub(super) fn validate_block_arrays<M: LiveCacheBackend>(
    arrays: &Page<M>,
    token_count: i64,
    compression: oi_kit_inference_core::KvCompression,
) -> Result<(), CacheResidencyError> {
    let [first, second] = arrays.arrays();
    let first_dtype = M::dtype(first);
    let second_dtype = M::dtype(second);
    let first = M::shape(first);
    let second = M::shape(second);
    if matches!(arrays, CacheBlockArrays::AppendStream { .. })
        && (first.len() != 4
            || second.len() != 4
            || first[..2] != [1, 1]
            || first[3] <= 0
            || second[..2] != [1, 1]
            || second[3] != 0)
    {
        return Err(CacheResidencyError::ArrayMismatch(
            "append stream block has invalid record geometry".into(),
        ));
    }
    // Independently encoded KV operands may pair a U8 payload with a native tensor.
    if matches!(arrays, CacheBlockArrays::KeyValue { .. }) && !compression.is_dense() {
        for (encoding, dtype) in [
            (compression.keys, first_dtype),
            (compression.values, second_dtype),
        ] {
            if (encoding != oi_kit_inference_core::KvEncoding::Dense) != (dtype == StoredDtype::U8)
            {
                return Err(CacheResidencyError::ArrayMismatch(
                    "physical KV dtype differs from encoding".into(),
                ));
            }
        }
    } else if first_dtype != second_dtype {
        return Err(CacheResidencyError::ArrayMismatch(
            "both arrays in a cache block must share a dtype".into(),
        ));
    }
    let sequence_axis = match arrays {
        CacheBlockArrays::KeyValue { .. } | CacheBlockArrays::AppendStream { .. } => {
            if first.len() < 2 || second.len() < 2 {
                return Err(CacheResidencyError::ArrayMismatch(
                    "key/value blocks must have a sequence axis".into(),
                ));
            }
            first.len() - 2
        }
        CacheBlockArrays::CompressedLatentRotary { .. } => {
            if first.len() != 3 || second.len() != 3 {
                return Err(CacheResidencyError::ArrayMismatch(
                    "compressed latent blocks must be rank-3".into(),
                ));
            }
            1
        }
    };
    if first.get(sequence_axis).copied().unwrap_or(-1) as i64 != token_count
        || second.get(sequence_axis).copied().unwrap_or(-1) as i64 != token_count
    {
        return Err(CacheResidencyError::ArrayMismatch(
            "cache block range does not match its sequence dimensions".into(),
        ));
    }
    match arrays {
        CacheBlockArrays::KeyValue { .. } | CacheBlockArrays::AppendStream { .. } => {
            if first.len() != second.len() || first[..first.len() - 2] != second[..second.len() - 2]
            {
                return Err(CacheResidencyError::ArrayMismatch(
                    "key and value blocks must share leading dimensions".into(),
                ));
            }
        }
        CacheBlockArrays::CompressedLatentRotary { .. } => {
            if first[0] != second[0] || first[1] != second[1] {
                return Err(CacheResidencyError::ArrayMismatch(
                    "compressed latent and rotary blocks must share batch and sequence dimensions"
                        .into(),
                ));
            }
        }
    }
    Ok(())
}

fn cancel_record_operation<M: LiveCacheBackend>(
    record: &CacheBlockRecord<M>,
    report: &mut CacheResidencyReport,
) {
    if let Some(pending) = record.pending_disk() {
        if pending.ticket.cancel() {
            report.cancellations += 1;
        }
    }
}

pub(super) fn advance_generation_locked<M: LiveCacheBackend>(
    state: &mut CacheManagerState<M>,
) -> Vec<PendingCacheOperation<M>> {
    state.generation = state.generation.wrapping_add(1);
    state.background_disk_error = None;
    let mut tickets = Vec::new();
    let mut demotion_reservations = Vec::new();
    let mut read_reservations = Vec::new();
    for id in state.blocks.pending_ids().cloned().collect::<Vec<_>>() {
        let record = &state.blocks[&id];
        if let Some(ticket) = record.host_demotion_ticket().cloned() {
            demotion_reservations.push((
                ticket.operation_id,
                RetiringHostDemotion {
                    id: record.physical.id().clone(),
                    device_bytes: record.bytes,
                    host_bytes: ticket.reserved_host_bytes,
                },
            ));
            tickets.push(PendingCacheOperation::HostDemotion(ticket));
        }
        if let Some(pending) = record.pending_disk().cloned() {
            state.telemetry.report.cancellations += u64::from(pending.ticket.cancel());
            tickets.push(PendingCacheOperation::Disk(pending.ticket.clone()));
            if pending.ticket.key.kind != CacheIoOperationKind::Write {
                if let Some(reserved_host_bytes) = pending.reserved_host_bytes {
                    read_reservations.push((
                        pending.ticket.key.clone(),
                        (id.global_layer, reserved_host_bytes),
                    ));
                }
                state.blocks.edit(&id, |record| {
                    record.physical.fail_io_if_matches(&pending.ticket.key)
                });
            }
        }
    }
    state.retiring_host_demotions.extend(demotion_reservations);
    state.retiring_disk_reads.extend(read_reservations);
    tickets
}
