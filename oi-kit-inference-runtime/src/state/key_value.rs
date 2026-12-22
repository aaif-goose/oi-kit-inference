//! Model-wide key/value state realization and transactions.

use oi_kit_inference_core::execution_control::SnapshotEstimate;
use std::{
    ops::{Deref, DerefMut},
    sync::Arc,
};

use oi_kit_inference_core::{
    cache::{
        mechanisms::{PagedKeyValueStorage, ResidentKeyValueStorage},
        CacheRankIdentity, CacheRepresentation, CacheStreamId, LayerCachePolicy,
        PromptCacheDescriptor,
    },
    scheduler::SemanticStateTransaction,
    BackendFailure,
};
use oi_kit_inference_nn::{
    AttentionCache, AttentionRequest, Error as ComputeError, NeuralBackend, ReadOnlyAttentionCache,
};

use crate::{
    cache::{
        live::{CacheExport, CacheResidencyError, CacheResidencyManager},
        PagedKeyValueCache, ResidentKeyValueCache,
    },
    CacheResidencyReport, LayerRuntimeState, ResettableRuntimeLayerState, ResettableRuntimeState,
    RuntimeLayerState, RuntimeState, StateError, StateLayout, StateSegmentId, StateSegmentSpec,
};

type RetainedValues<'a, M> = std::iter::Flatten<
    std::array::IntoIter<
        Option<&'a <M as oi_kit_inference_core::cache::mechanisms::CacheTensorStorage>::Value>,
        2,
    >,
>;

/// Failures during portable key/value state assembly and lifecycle.
#[derive(Debug, thiserror::Error)]
pub enum KeyValueStateError {
    /// The layout or requested transaction conflicts with retained state.
    #[error("{0}")]
    InvalidState(String),
    /// A page operation failed.
    #[error(transparent)]
    Cache(#[from] CacheResidencyError),
    /// The backend could not complete a storage operation.
    #[error(transparent)]
    Native(#[from] BackendFailure),
}

impl oi_kit_inference_nn::ClassifiedError for KeyValueStateError {
    fn failure_kind(&self) -> oi_kit_inference_nn::BackendFailureKind {
        use oi_kit_inference_nn::BackendFailureKind;
        match self {
            Self::Cache(e) => e.failure_kind(),
            Self::Native(e) => e.kind(),
            Self::InvalidState(_) => BackendFailureKind::InvalidSession,
        }
    }
}

pub(super) fn invalid_state(message: impl Into<String>) -> KeyValueStateError {
    KeyValueStateError::InvalidState(message.into())
}

/// Key/value storage for one physical invocation.
#[derive(Debug, Clone)]
pub enum KeyValueLayerState<M: ResidentKeyValueStorage + PagedKeyValueStorage> {
    /// Only the retained-plus-transient operation is available during its invocation.
    Committed(ScopedLayerAttention<M>),
    /// A physical invocation with no mutable attention state.
    Stateless,
    /// Contiguous execution-device keys and values.
    Device(ResidentKeyValueCache<M>),
    /// Block-addressable keys and values managed by finite residency budgets.
    Paged(PagedKeyValueCache<M>),
}

/// Read capability over an exact layer cursor. Only the runtime scope owns the cursor.
#[derive(Debug, Clone)]
pub struct ScopedLayerAttention<M: ResidentKeyValueStorage + PagedKeyValueStorage> {
    cursor: std::sync::Weak<KeyValueLayerState<M>>,
    frontier: i32,
    window: Option<i32>,
    retained_positions: Option<u64>,
}

impl<M: ResidentKeyValueStorage + PagedKeyValueStorage> KeyValueLayerState<M> {
    pub(super) fn scoped_attention(&self, scope: &mut super::AttentionReadScope) -> Self {
        match self {
            Self::Stateless | Self::Committed(_) => self.clone(),
            _ => Self::Committed(ScopedLayerAttention {
                cursor: scope.keep(self.clone()),
                frontier: self.offset(),
                window: self.max_size(),
                retained_positions: self.memory_retained_positions(),
            }),
        }
    }

    /// Creates append-only key/value storage on the execution device.
    pub fn resident(window: Option<i32>, key_only: bool) -> Self {
        Self::Device(match (window, key_only) {
            (Some(window), true) => {
                ResidentKeyValueCache::new_key_only_append_only_for_sliding_attention(window)
            }
            (Some(window), false) => {
                ResidentKeyValueCache::new_append_only_for_sliding_attention(window)
            }
            (None, true) => ResidentKeyValueCache::new_key_only_append_only(),
            (None, false) => ResidentKeyValueCache::new_append_only(),
        })
    }

    /// Opens an exact key/value stream in the selected paging catalog.
    pub fn paged(
        manager: CacheResidencyManager<M>,
        global_layer: usize,
        window: Option<i32>,
        key_only: bool,
        rank: Option<CacheRankIdentity>,
    ) -> Result<Self, CacheResidencyError> {
        if key_only {
            PagedKeyValueCache::new_key_only_with_layout(manager, global_layer, window, 0, rank)
        } else {
            PagedKeyValueCache::new_with_layout(manager, global_layer, window, 0, rank)
        }
        .map(Self::Paged)
    }

    pub(crate) fn paged_stream(&self) -> Option<(&CacheResidencyManager<M>, CacheStreamId)> {
        match self {
            Self::Paged(cache) => Some((
                cache.manager(),
                CacheStreamId::new(cache.global_layer(), CacheRepresentation::KeyValue),
            )),
            _ => None,
        }
    }

    pub(super) fn copy_candidate(
        &self,
        manager: Option<&CacheResidencyManager<M>>,
        queue: &M::Queue,
        isolated: bool,
    ) -> Result<Self, KeyValueStateError> {
        match self {
            Self::Stateless | Self::Committed(_) => Ok(self.clone()),
            Self::Device(cache) if !isolated => Ok(Self::Device(cache.checkpoint_clone_state()?)),
            Self::Device(cache) => Ok(Self::Device(cache.isolated_snapshot(queue)?)),
            Self::Paged(cache) => {
                let manager = manager.ok_or_else(|| {
                    invalid_state("copied paged attention requires a paging catalog")
                })?;
                // Stream append and truncation replace their tails. The catalog
                // reserves private growth even while these views are shared.
                Ok(Self::Paged(
                    cache.fork_into(manager.clone(), |tensor| Ok(tensor.clone()))?,
                ))
            }
        }
    }

    /// Stages each cursor and resident buffer, then publishes every paged edit
    /// under the original catalog lock. Sequential checkpoints keep their identity.
    pub(super) fn truncate_layers<'a>(
        layers: impl Iterator<Item = &'a mut Self>,
        length: i32,
        queue: &M::Queue,
    ) -> Result<(), KeyValueStateError> {
        let mut manager: Option<CacheResidencyManager<M>> = None;
        let mut changes = Vec::new();
        let mut candidates = Vec::new();
        for layer in layers {
            let next = match &*layer {
                Self::Committed(_) => {
                    return Err(invalid_state("cannot truncate committed attention"))
                }
                Self::Stateless => continue,
                Self::Device(cache) => {
                    let mut candidate = cache.checkpoint_clone_state()?;
                    candidate.truncate(length, queue)?;
                    Self::Device(candidate)
                }
                Self::Paged(cache) => {
                    if manager
                        .get_or_insert_with(|| cache.manager().clone())
                        .session_id()
                        != cache.manager().session_id()
                    {
                        return Err(invalid_state(
                            "causal truncation requires a common page catalog",
                        ));
                    }
                    let mut candidate = cache.clone();
                    changes.push(candidate.prepare_truncation(length, queue)?);
                    Self::Paged(candidate)
                }
            };
            M::settle_tensors(
                &next
                    .retained_values()
                    .map(M::storage_ref)
                    .collect::<Vec<_>>(),
            )?;
            candidates.push((layer, next));
        }
        if let Some(manager) = manager {
            manager.commit_truncations(&mut changes)?;
        }
        for (layer, next) in candidates {
            *layer = next;
        }
        Ok(())
    }

    pub(super) fn same_storage_layout(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Paged(a), Self::Paged(b)) => a.has_same_geometry(b),
            _ => std::mem::discriminant(self) == std::mem::discriminant(other),
        }
    }

    /// Borrows the retained roots of the selected storage.
    pub fn retained_values(&self) -> RetainedValues<'_, M> {
        let mut values = [None, None];
        match self {
            Self::Committed(_) | Self::Stateless => {}
            Self::Device(cache) => {
                for (slot, tensor) in values.iter_mut().zip(cache.arrays()) {
                    *slot = Some(M::borrow_value(tensor));
                }
            }
            Self::Paged(cache) => {
                for (slot, tensor) in values.iter_mut().zip(cache.arrays()) {
                    *slot = Some(M::borrow_value(tensor));
                }
            }
        }
        values.into_iter().flatten()
    }

    /// Truncates the selected cache to the exact token frontier.
    pub fn truncate_prefix(
        &mut self,
        length: i32,
        stream: &M::Queue,
    ) -> Result<(), KeyValueStateError> {
        match self {
            Self::Committed(_) => Err(invalid_state("cannot change committed attention")),
            Self::Stateless => Ok(()),
            Self::Device(cache) => cache
                .truncate(length, stream)
                .map_err(KeyValueStateError::from),
            Self::Paged(cache) => cache
                .truncate(i64::from(length), stream)
                .map_err(KeyValueStateError::from),
        }
    }

    /// Clears retained keys and values without changing storage placement.
    pub fn clear(&mut self) -> Result<(), KeyValueStateError> {
        match self {
            Self::Committed(_) => Err(invalid_state("cannot change committed attention")),
            Self::Stateless => Ok(()),
            Self::Device(cache) => {
                cache.clear();
                Ok(())
            }
            Self::Paged(cache) => cache.clear().map_err(KeyValueStateError::from),
        }
    }

    pub(super) fn deep_clone_state(&self) -> Result<Self, KeyValueStateError> {
        match self {
            Self::Stateless | Self::Committed(_) => Ok(self.clone()),
            Self::Device(cache) => cache
                .checkpoint_clone_state()
                .map(Self::Device)
                .map_err(KeyValueStateError::from),
            Self::Paged(cache) => cache
                .checkpoint_clone_state()
                .map(Self::Paged)
                .map_err(KeyValueStateError::from),
        }
    }

    pub(super) fn restore_checkpoint(
        &mut self,
        checkpoint: &Self,
        stream: &M::Queue,
    ) -> Result<(), KeyValueStateError> {
        match (self, checkpoint) {
            (Self::Committed(a), Self::Committed(b)) if a.cursor.ptr_eq(&b.cursor) => Ok(()),
            (Self::Stateless, Self::Stateless) => Ok(()),
            (Self::Device(current), Self::Device(previous)) => {
                *current = previous
                    .checkpoint_clone_state()
                    .map_err(KeyValueStateError::from)?;
                Ok(())
            }
            (Self::Paged(current), Self::Paged(previous)) => current
                .restore_checkpoint(previous, stream)
                .map_err(KeyValueStateError::from),
            _ => Err(invalid_state("key/value checkpoint representation changed")),
        }
    }
}

impl<B, M> RuntimeLayerState<B> for KeyValueLayerState<M>
where
    B: NeuralBackend<Tensor = M::Value>,
    M: ResidentKeyValueStorage + PagedKeyValueStorage,
{
    type RetainedValues<'a> = RetainedValues<'a, M>;

    fn retained_values(&self) -> Self::RetainedValues<'_> {
        self.retained_values()
    }
}

impl<B, M> ResettableRuntimeLayerState<B> for KeyValueLayerState<M>
where
    B: NeuralBackend<Tensor = M::Value>,
    M: ResidentKeyValueStorage + PagedKeyValueStorage,
{
    fn reset(&mut self) -> Result<(), StateError> {
        self.clear()
            .map_err(|error| StateError::ResetFailed(error.to_string()))
    }
}

/// Model-wide key/value state created from a selected portable layout.
#[derive(Debug, Clone)]
pub struct KeyValueState<M: ResidentKeyValueStorage + PagedKeyValueStorage> {
    layout: Arc<StateLayout>,
    global_layer_start: usize,
    layers: Vec<KeyValueLayerState<M>>,
}

/// Unpublished branch of a model-wide key/value state.
///
/// The private wrapper prevents callers from satisfying a semantic transaction
/// with the public shallow [`Clone`] implementation. The branch records its source and candidate catalog
/// identities for commit and checkpoints resident state.
#[derive(Debug)]
pub struct KeyValueTransactionBranch<M: ResidentKeyValueStorage + PagedKeyValueStorage> {
    state: KeyValueState<M>,
    catalogs: Option<(u64, u64)>,
}

impl<M: ResidentKeyValueStorage + PagedKeyValueStorage> Deref for KeyValueTransactionBranch<M> {
    type Target = KeyValueState<M>;

    fn deref(&self) -> &Self::Target {
        &self.state
    }
}

impl<M: ResidentKeyValueStorage + PagedKeyValueStorage> DerefMut for KeyValueTransactionBranch<M> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.state
    }
}

impl<M: ResidentKeyValueStorage + PagedKeyValueStorage> KeyValueState<M> {
    /// Returns the installed layer and segment layout.
    pub fn layout(&self) -> &StateLayout {
        &self.layout
    }

    /// Borrows one mutable physical layer.
    pub fn layer(&mut self, layer: usize) -> Result<&mut KeyValueLayerState<M>, StateError> {
        let count = self.layers.len();
        self.layers
            .get_mut(layer)
            .ok_or(StateError::UnknownLayer { layer, count })
    }

    /// Clears the layers of an admitted state segment.
    pub fn reset_segment(&mut self, segment: &StateSegmentId) -> Result<(), StateError> {
        let range = self
            .layout
            .segment(segment)
            .map(StateSegmentSpec::layers)
            .ok_or_else(|| StateError::UnknownSegment {
                segment: segment.clone(),
            })?;
        for layer in &mut self.layers[range] {
            layer
                .clear()
                .map_err(|error| StateError::ResetFailed(error.to_string()))?;
        }
        Ok(())
    }

    /// Bounds token storage after an admitted continuation.
    pub fn continuation_capacity_bound(&self, additional: u64) -> Option<u64> {
        self.layers.iter().try_fold(0, |bound, layer| match layer {
            // The canonical state owner accounts for backing. This projection has no writable continuation.
            KeyValueLayerState::Committed(_) => Some(bound),
            KeyValueLayerState::Stateless => Some(bound),
            KeyValueLayerState::Device(cache) => {
                Some(bound.max(cache.continuation_capacity_bound(additional)?))
            }
            KeyValueLayerState::Paged(cache) => Some(
                bound.max(
                    u64::try_from(cache.offset())
                        .ok()?
                        .checked_add(additional)?,
                ),
            ),
        })
    }

    /// Creates contiguous execution-device state for every declared layer.
    pub fn device(layout: StateLayout) -> Result<Self, KeyValueStateError> {
        Self::device_with_global_layer_start(layout, 0)
    }

    /// Creates contiguous state addressed from an architecture-global layer.
    pub fn device_with_global_layer_start(
        layout: StateLayout,
        global_layer_start: usize,
    ) -> Result<Self, KeyValueStateError> {
        let layers = layout
            .layers()
            .iter()
            .enumerate()
            .map(|(layer, policy)| {
                if *policy == LayerCachePolicy::NoState {
                    return Ok(KeyValueLayerState::Stateless);
                }
                let window = key_value_window(layer, policy)?;
                Ok(KeyValueLayerState::resident(window, false))
            })
            .collect::<Result<Vec<_>, KeyValueStateError>>()?;
        Ok(Self {
            layout: Arc::new(layout),
            global_layer_start,
            layers,
        })
    }

    /// Creates block-addressable state using one shared residency manager.
    pub fn paged(
        layout: StateLayout,
        manager: CacheResidencyManager<M>,
        rank: Option<CacheRankIdentity>,
    ) -> Result<Self, KeyValueStateError> {
        Self::paged_with_global_layer_start(layout, manager, rank, 0)
    }

    /// Creates block-addressable state addressed from an architecture-global layer.
    pub fn paged_with_global_layer_start(
        layout: StateLayout,
        manager: CacheResidencyManager<M>,
        rank: Option<CacheRankIdentity>,
        global_layer_start: usize,
    ) -> Result<Self, KeyValueStateError> {
        let layers = layout
            .layers()
            .iter()
            .enumerate()
            .map(|(layer, policy)| {
                if *policy == LayerCachePolicy::NoState {
                    return Ok(KeyValueLayerState::Stateless);
                }
                let window = key_value_window(layer, policy)?;
                let global_layer = global_layer_start.checked_add(layer).ok_or_else(|| {
                    invalid_state("key/value state global layer index overflowed")
                })?;
                KeyValueLayerState::paged(manager.clone(), global_layer, window, false, rank)
                    .map_err(KeyValueStateError::from)
            })
            .collect::<Result<Vec<_>, KeyValueStateError>>()?;
        Ok(Self {
            layout: Arc::new(layout),
            global_layer_start,
            layers,
        })
    }

    /// Realizes the exact key/value storage requested for each layer.
    pub fn allocate_layers(
        allocation: &crate::state::StateAllocation<'_>,
        manager: Option<CacheResidencyManager<M>>,
        rank: Option<CacheRankIdentity>,
        global_layer_start: usize,
    ) -> Result<Self, KeyValueStateError> {
        use oi_kit_inference_core::cache::mechanisms::AttentionStorageKind;
        let layers = allocation
            .layers()
            .iter()
            .enumerate()
            .map(|(layer, request)| {
                let window = match request.attention {
                    None if request.fixed.is_empty() && request.streams.is_empty() => {
                        return Ok(KeyValueLayerState::Stateless)
                    }
                    Some((
                        AttentionStorageKind::KeyValue {
                            window,
                            key_only: false,
                        },
                        _,
                    )) if request.fixed.is_empty() && request.streams.is_empty() => window,
                    _ => {
                        return Err(invalid_state(format!(
                            "expected ordinary key/value storage at layer {layer}"
                        )))
                    }
                };
                if matches!(request.attention, Some((_, true))) {
                    let manager = manager.as_ref().ok_or_else(|| {
                        invalid_state(format!(
                            "paged key/value state has no residency manager at layer {layer}"
                        ))
                    })?;
                    let global_layer = global_layer_start.checked_add(layer).ok_or_else(|| {
                        invalid_state("key/value state global layer index overflowed")
                    })?;
                    KeyValueLayerState::paged(manager.clone(), global_layer, window, false, rank)
                        .map_err(KeyValueStateError::from)
                } else {
                    Ok(KeyValueLayerState::resident(window, false))
                }
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            layout: Arc::new(allocation.layout().clone()),
            global_layer_start,
            layers,
        })
    }

    /// Returns the common absolute token offset, or zero for an empty state.
    pub fn offset(&self) -> i32 {
        self.layers.first().map_or(0, AttentionCache::offset)
    }

    /// Retains a full-attention causal prefix atomically. Sliding histories use replay.
    pub fn retain_causal_prefix(
        &mut self,
        length: i32,
        stream: &M::Queue,
    ) -> Result<bool, KeyValueStateError> {
        if !self.layout.layers().iter().all(|policy| match policy {
            LayerCachePolicy::NoState => true,
            LayerCachePolicy::KeyValue { attention, .. } => attention
                .sliding_window_i32()
                .is_ok_and(|window| window.is_none()),
            _ => false,
        }) {
            return Ok(false);
        }
        if length < 0 || length > self.offset() {
            return Err(invalid_state(
                "causal prefix is outside the verified frontier",
            ));
        }
        KeyValueLayerState::truncate_layers(self.layers.iter_mut(), length, stream)?;
        Ok(true)
    }

    /// Clears retained arrays without changing residency or attention windows.
    pub fn clear(&mut self) -> Result<(), KeyValueStateError> {
        for layer in &mut self.layers {
            layer.clear()?;
        }
        Ok(())
    }

    /// Borrows every native array retained by the complete model state.
    pub fn retained_arrays(&self) -> Vec<&M::Tensor> {
        self.layers
            .iter()
            .flat_map(KeyValueLayerState::retained_values)
            .map(M::storage_ref)
            .collect()
    }

    /// Captures a sequential rollback checkpoint, including retained sliding history.
    pub fn deep_clone_state(&self) -> Result<Self, KeyValueStateError> {
        self.copy_layers(KeyValueLayerState::deep_clone_state)
    }

    fn copy_layers(
        &self,
        copy: impl Fn(&KeyValueLayerState<M>) -> Result<KeyValueLayerState<M>, KeyValueStateError>,
    ) -> Result<Self, KeyValueStateError> {
        Ok(Self {
            layout: self.layout.clone(),
            global_layer_start: self.global_layer_start,
            layers: self.layers.iter().map(copy).collect::<Result<_, _>>()?,
        })
    }

    fn stream_ids(&self) -> impl Iterator<Item = CacheStreamId> + '_ {
        self.layers
            .iter()
            .filter_map(KeyValueLayerState::paged_stream)
            .map(|(_, id)| id)
    }

    fn paging_manager(&self) -> Option<&CacheResidencyManager<M>> {
        self.layers.iter().find_map(|layer| match layer {
            KeyValueLayerState::Paged(cache) => Some(cache.manager()),
            _ => None,
        })
    }

    /// Reports whether this state can fork a single coherent page catalog.
    pub fn supports_isolated_snapshot(&self) -> bool {
        let mut manager = None;
        self.layers.iter().all(|layer| match layer {
            KeyValueLayerState::Committed(_)
            | KeyValueLayerState::Stateless
            | KeyValueLayerState::Device(_) => true,
            KeyValueLayerState::Paged(cache) => {
                let id = cache.manager().session_id();
                *manager.get_or_insert(id) == id
            }
        })
    }

    /// Reports the bytes charged for backing and catalog metadata.
    pub fn snapshot_auxiliary_estimate(&self) -> Option<SnapshotEstimate> {
        let paged = self
            .paging_manager()
            .map(|manager| manager.estimate_streams(self.stream_ids()))
            .unwrap_or(Some(SnapshotEstimate::default()))?;
        self.layers
            .iter()
            .try_fold(paged, |bytes, layer| match layer {
                KeyValueLayerState::Device(cache) => {
                    bytes.with_copied_bytes(cache.spare_capacity_bytes()?)
                }
                _ => Some(bytes),
            })
    }

    /// Bounds additional paging metadata after advancement.
    pub fn isolated_snapshot_auxiliary_growth(&self, additional: u64) -> Option<u64> {
        // At most one new block per token per layer. This conservative catalog
        // bound also covers partial tails becoming sealed during advancement.
        let paged = self
            .layers
            .iter()
            .filter(|layer| matches!(layer, KeyValueLayerState::Paged(_)))
            .count() as u64;
        additional
            .checked_add(1)?
            .checked_mul(paged)?
            .checked_mul(8192)
    }

    /// Reports whether later operations preserve all current device roots.
    pub fn has_immutable_roots(&self) -> bool {
        self.layers.iter().all(|layer| match layer {
            KeyValueLayerState::Committed(_) | KeyValueLayerState::Stateless => true,
            KeyValueLayerState::Device(cache) => cache.has_immutable_roots(),
            KeyValueLayerState::Paged(_) => false,
        })
    }

    /// Creates a transaction candidate with independent page ownership.
    pub fn transaction_candidate(&self, stream: &M::Queue) -> Result<Self, KeyValueStateError> {
        self.copy_candidate(stream, false)
    }

    /// Shares immutable prefixes and replaces tails independently on append.
    /// Every paged branch has its own namespace in the same finite pool.
    pub fn isolated_snapshot(&self, stream: &M::Queue) -> Result<Self, KeyValueStateError> {
        self.copy_candidate(stream, true)
    }

    fn copy_candidate(
        &self,
        stream: &M::Queue,
        isolated: bool,
    ) -> Result<Self, KeyValueStateError> {
        if !self.supports_isolated_snapshot() {
            return Err(invalid_state(
                "isolated state contains inconsistent paging managers",
            ));
        }
        let manager = self
            .paging_manager()
            .map(|manager| manager.fork_streams(stream, self.stream_ids()))
            .transpose()?;
        self.copy_layers(|layer| layer.copy_candidate(manager.as_ref(), stream, isolated))
    }

    /// Forks the prediction target and its shared paging session.
    pub fn fork_prediction_target_state(
        &self,
        stream: &M::Queue,
    ) -> Result<Self, KeyValueStateError> {
        self.copy_candidate(stream, false)
    }

    /// Checks that a branch is eligible to publish into this state.
    pub fn has_same_transaction_identity(&self, other: &Self) -> bool {
        self.layout == other.layout
            && self.global_layer_start == other.global_layer_start
            && self.layers.len() == other.layers.len()
            && self
                .layers
                .iter()
                .zip(&other.layers)
                .all(|(canonical, branch)| match (canonical, branch) {
                    (KeyValueLayerState::Committed(a), KeyValueLayerState::Committed(b)) => {
                        a.cursor.ptr_eq(&b.cursor)
                    }
                    (KeyValueLayerState::Stateless, KeyValueLayerState::Stateless) => true,
                    (KeyValueLayerState::Device(_), KeyValueLayerState::Device(_)) => true,
                    (KeyValueLayerState::Paged(canonical), KeyValueLayerState::Paged(branch)) => {
                        canonical.has_same_transaction_identity(branch)
                    }
                    _ => false,
                })
    }

    /// Checks whether a snapshot can realize the same layer layout.
    pub fn has_same_snapshot_layout(&self, other: &Self) -> bool {
        self.layout == other.layout
            && self.global_layer_start == other.global_layer_start
            && self.layers.len() == other.layers.len()
            && self
                .layers
                .iter()
                .zip(&other.layers)
                .all(|(a, b)| a.same_storage_layout(b))
    }

    /// Restores every append-only layer to an exact speculative checkpoint.
    pub fn restore_checkpoint(
        &mut self,
        checkpoint: &Self,
        stream: &M::Queue,
    ) -> Result<(), KeyValueStateError> {
        if !self.has_same_transaction_identity(checkpoint) {
            return Err(invalid_state(
                "key/value state checkpoint layout does not match canonical state",
            ));
        }
        for (current, previous) in self.layers.iter_mut().zip(&checkpoint.layers) {
            current.restore_checkpoint(previous, stream)?;
        }
        Ok(())
    }

    /// Returns aggregate telemetry when this is paged state.
    pub fn residency_report(&self) -> Result<Option<CacheResidencyReport>, KeyValueStateError> {
        self.layers
            .iter()
            .find_map(|layer| match layer {
                KeyValueLayerState::Paged(cache) => Some(cache.report()),
                KeyValueLayerState::Committed(_)
                | KeyValueLayerState::Stateless
                | KeyValueLayerState::Device(_) => None,
            })
            .transpose()
            .map_err(KeyValueStateError::from)
    }

    /// Finalizes paged tails and exposes native storage for the portable publisher.
    pub fn cache_export(
        &mut self,
        descriptor: &PromptCacheDescriptor,
    ) -> Result<CacheExport<M>, KeyValueStateError> {
        let mut manager = None;
        for layer in &mut self.layers {
            if matches!(layer, KeyValueLayerState::Stateless) {
                continue;
            }
            let KeyValueLayerState::Paged(cache) = layer else {
                return Err(invalid_state(
                    "prompt-cache persistence requires explicitly paged state",
                ));
            };
            cache.finalize().map_err(KeyValueStateError::from)?;
            manager.get_or_insert_with(|| cache.manager().clone());
        }
        manager
            .ok_or_else(|| invalid_state("cannot persist empty paged state"))?
            .cache_export(descriptor, Vec::new())
            .map_err(|error| invalid_state(error.to_string()))
    }
}

impl<M: ResidentKeyValueStorage + PagedKeyValueStorage> SemanticStateTransaction
    for KeyValueState<M>
{
    type Branch = KeyValueTransactionBranch<M>;
    type Error = KeyValueStateError;

    fn branch(&self) -> Result<Self::Branch, Self::Error> {
        if !self.supports_isolated_snapshot() {
            return Err(invalid_state(
                "transaction contains inconsistent paging managers",
            ));
        }
        let source = self.paging_manager();
        let candidate = source
            .map(|manager| {
                let streams = self.stream_ids().collect::<std::collections::BTreeSet<_>>();
                manager.fork_catalog(|id| streams.contains(&id))
            })
            .transpose()?;
        let catalogs = source
            .zip(candidate.as_ref())
            .map(|(parent, child)| (parent.session_id(), child.session_id()));
        let state = self.copy_layers(|layer| match layer {
            KeyValueLayerState::Paged(cache) => Ok(KeyValueLayerState::Paged(
                cache.fork_into(
                    candidate
                        .as_ref()
                        .expect("paged layer owns a catalog")
                        .clone(),
                    M::fork_tensor,
                )?,
            )),
            layer => layer.deep_clone_state(),
        })?;
        Ok(KeyValueTransactionBranch { state, catalogs })
    }

    fn commit_branch(&mut self, branch: Self::Branch) -> Result<(), Self::Error> {
        if !self.has_same_snapshot_layout(&branch.state)
            || !self
                .layers
                .iter()
                .zip(&branch.state.layers)
                .all(|(source, child)| match (source, child) {
                    (KeyValueLayerState::Paged(a), KeyValueLayerState::Paged(b)) => {
                        branch.catalogs
                            == Some((a.manager().session_id(), b.manager().session_id()))
                            && a.has_same_geometry(b)
                    }
                    _ => true,
                })
        {
            return Err(invalid_state(
                "key/value transaction branch identity does not match canonical state",
            ));
        }
        *self = branch.state;
        Ok(())
    }

    fn permits_parallel_branches(&self) -> bool {
        self.layers.iter().all(|layer| {
            matches!(
                layer,
                KeyValueLayerState::Stateless | KeyValueLayerState::Device(_)
            )
        })
    }
}

impl<M: ResidentKeyValueStorage + PagedKeyValueStorage>
    oi_kit_inference_nn::RetainedTensorRoots<M::Value> for KeyValueState<M>
{
    fn visit_retained_tensors<'a>(&'a self, visitor: &mut dyn FnMut(&'a M::Value)) {
        self.layers
            .iter()
            .flat_map(KeyValueLayerState::retained_values)
            .for_each(visitor);
    }
}

impl<B, M> RuntimeState<B> for KeyValueState<M>
where
    B: NeuralBackend<Tensor = M::Value>,
    M: ResidentKeyValueStorage + PagedKeyValueStorage,
{
    fn scoped_attention(&self, scope: &mut super::AttentionReadScope) -> Result<Self, StateError> {
        Ok(Self {
            layout: self.layout.clone(),
            global_layer_start: self.global_layer_start,
            layers: self
                .layers
                .iter()
                .enumerate()
                .map(|(slot, layer)| {
                    if self
                        .layout
                        .retained_with_transient()
                        .binary_search(&slot)
                        .is_ok()
                    {
                        layer.scoped_attention(scope)
                    } else {
                        KeyValueLayerState::Stateless
                    }
                })
                .collect(),
        })
    }

    type RetainedValues<'a> = RetainedValues<'a, M>;

    fn layout(&self) -> &StateLayout {
        self.layout()
    }

    fn retained_values(
        &self,
        ordinal: usize,
        _address: crate::ExecutionUnitAddress,
    ) -> Result<Self::RetainedValues<'_>, StateError> {
        let layer = ordinal;
        self.layers
            .get(layer)
            .map(KeyValueLayerState::retained_values)
            .ok_or(StateError::UnknownLayer {
                layer,
                count: self.layers.len(),
            })
    }
}

impl<B, M> LayerRuntimeState<B> for KeyValueState<M>
where
    B: NeuralBackend<Tensor = M::Value>,
    M: ResidentKeyValueStorage + PagedKeyValueStorage,
{
    type LayerState = KeyValueLayerState<M>;

    fn layer(&mut self, layer: usize) -> Result<&mut Self::LayerState, StateError> {
        self.layer(layer)
    }
}

impl<B, M> ResettableRuntimeState<B> for KeyValueState<M>
where
    B: NeuralBackend<Tensor = M::Value>,
    M: ResidentKeyValueStorage + PagedKeyValueStorage,
{
    fn reset_segment(&mut self, segment: &StateSegmentId) -> Result<(), StateError> {
        self.reset_segment(segment)
    }
}

impl<M: ResidentKeyValueStorage + PagedKeyValueStorage> AsRef<[KeyValueLayerState<M>]>
    for KeyValueState<M>
{
    fn as_ref(&self) -> &[KeyValueLayerState<M>] {
        &self.layers
    }
}

impl<M: ResidentKeyValueStorage + PagedKeyValueStorage> AsMut<[KeyValueLayerState<M>]>
    for KeyValueState<M>
{
    fn as_mut(&mut self) -> &mut [KeyValueLayerState<M>] {
        &mut self.layers
    }
}

fn key_value_window(
    layer: usize,
    policy: &LayerCachePolicy,
) -> Result<Option<i32>, KeyValueStateError> {
    match policy {
        LayerCachePolicy::KeyValue { attention, .. } => attention
            .sliding_window_i32()
            .map_err(|error| invalid_state(error.to_string())),
        _ => Err(invalid_state(format!(
            "key/value state cannot realize non-key/value policy at layer {layer}: {policy:?}"
        ))),
    }
}

fn stateless_attention() -> ComputeError {
    ComputeError::backend("stateless invocation has no key/value attention state")
}

impl<M: ResidentKeyValueStorage + PagedKeyValueStorage> AttentionCache<M::Value>
    for KeyValueLayerState<M>
{
    fn retain_attention(
        &self,
        k: &M::Value,
        v: &M::Value,
        queue: &M::Queue,
    ) -> Result<oi_kit_inference_nn::RetainedAttention<M::Value>, ComputeError> {
        match self {
            Self::Committed(_) => Err(ComputeError::backend(
                "committed layer admits only transient attention",
            )),
            Self::Stateless => Err(stateless_attention()),
            Self::Device(c) => c.retain_attention(k, v, queue),
            Self::Paged(c) => c.retain_attention(k, v, queue),
        }
    }
    fn memory_retained_positions(&self) -> Option<u64> {
        match self {
            Self::Committed(read) => read.retained_positions,
            Self::Stateless => None,
            Self::Device(cache) => cache.memory_retained_positions(),
            Self::Paged(cache) => cache.memory_retained_positions(),
        }
    }

    fn update_memory_contract(
        &self,
        invocation: &oi_kit_inference_nn::mechanism_memory::MechanismInvocation,
    ) -> Result<oi_kit_inference_nn::mechanism_memory::MechanismMemoryContract, ComputeError> {
        match self {
            Self::Committed(_) => Err(ComputeError::backend(
                "committed layer admits only transient attention",
            )),
            Self::Stateless => Err(stateless_attention()),
            Self::Device(cache) => cache.update_memory_contract(invocation),
            Self::Paged(cache) => cache.update_memory_contract(invocation),
        }
    }

    fn try_fractional_causal(
        &mut self,
        queries: &M::Value,
        keys: &M::Value,
        values: &M::Value,
        scale: f32,
        context: &M::Queue,
    ) -> Result<Option<M::Value>, oi_kit_inference_nn::Error> {
        match self {
            Self::Device(cache) => {
                cache.try_fractional_causal(queries, keys, values, scale, context)
            }
            _ => Ok(None),
        }
    }

    fn update_fractional4(
        &mut self,
        keys: M::Value,
        values: M::Value,
        context: &M::Queue,
    ) -> Result<(M::Value, M::Value), oi_kit_inference_nn::Error> {
        match self {
            Self::Device(cache) => cache.update_fractional4(keys, values, context),
            Self::Paged(cache) => cache.update_fractional4(keys, values, context),
            Self::Committed(_) | Self::Stateless => {
                self.update_for_attention(keys, values, context)
            }
        }
    }

    fn uses_blockwise_attention(&self) -> bool {
        matches!(self, Self::Paged(_))
    }

    fn offset(&self) -> i32 {
        match self {
            Self::Committed(read) => read.frontier,
            Self::Stateless => 0,
            Self::Device(cache) => cache.offset(),
            Self::Paged(cache) => cache.offset(),
        }
    }

    fn max_size(&self) -> Option<i32> {
        match self {
            Self::Committed(read) => read.window,
            Self::Stateless => None,
            Self::Device(cache) => cache.max_size(),
            Self::Paged(cache) => cache.max_size(),
        }
    }

    fn update_for_attention(
        &mut self,
        keys: M::Value,
        values: M::Value,
        queue: &M::Queue,
    ) -> Result<(M::Value, M::Value), ComputeError> {
        match self {
            Self::Committed(_) => Err(ComputeError::backend(
                "committed layer admits only transient attention",
            )),
            Self::Stateless => Err(stateless_attention()),
            Self::Device(cache) => AttentionCache::update_for_attention(cache, keys, values, queue),
            Self::Paged(cache) => AttentionCache::update_for_attention(cache, keys, values, queue),
        }
    }

    fn attention(
        &mut self,
        request: AttentionRequest<'_, M::Value>,
        queue: &M::Queue,
    ) -> Result<M::Value, ComputeError> {
        match self {
            Self::Committed(_) => Err(ComputeError::backend(
                "committed layer admits only transient attention",
            )),
            Self::Stateless => Err(stateless_attention()),
            Self::Device(cache) => cache.attention(request, queue),
            Self::Paged(cache) => cache.attention(request, queue),
        }
    }

    fn indexed_attention<B: NeuralBackend<Tensor = M::Value>>(
        &mut self,
        request: oi_kit_inference_nn::IndexedAttentionInput<'_, M::Value>,
        queue: &M::Queue,
    ) -> Result<M::Value, ComputeError> {
        match self {
            Self::Committed(_) => Err(ComputeError::backend(
                "committed layer admits only transient attention",
            )),
            Self::Stateless => Err(stateless_attention()),
            Self::Device(cache) => cache.indexed_attention::<B>(request, queue),
            Self::Paged(cache) => cache.indexed_attention::<B>(request, queue),
        }
    }

    fn relative_attention<B: NeuralBackend<Tensor = M::Value>>(
        &mut self,
        request: oi_kit_inference_nn::RelativeAttentionInput<'_, M::Value>,
        queue: &M::Queue,
    ) -> Result<M::Value, ComputeError> {
        match self {
            Self::Committed(_) => Err(ComputeError::backend(
                "committed layer admits only transient attention",
            )),
            Self::Stateless => Err(stateless_attention()),
            Self::Device(cache) => cache.relative_attention::<B>(request, queue),
            Self::Paged(cache) => cache.relative_attention::<B>(request, queue),
        }
    }
}

impl<M: ResidentKeyValueStorage + PagedKeyValueStorage> ReadOnlyAttentionCache<M::Value>
    for KeyValueLayerState<M>
{
    fn attention_with_transient(
        &self,
        request: AttentionRequest<'_, M::Value>,
        queue: &M::Queue,
    ) -> Result<M::Value, ComputeError> {
        match self {
            Self::Committed(read) => read
                .cursor
                .upgrade()
                .ok_or_else(|| ComputeError::backend("committed attention invocation has ended"))?
                .attention_with_transient(request, queue),
            Self::Stateless => Err(stateless_attention()),
            Self::Device(cache) => cache.attention_with_transient(request, queue),
            Self::Paged(cache) => cache.attention_with_transient(request, queue),
        }
    }
}
