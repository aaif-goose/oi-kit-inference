use oi_kit_inference_core::{execution_control::SnapshotEstimate, BackendFailure};

use crate::cache::live::CacheResidencyManager;
use oi_kit_inference_core::cache::mechanisms::LiveCacheBackend;
use oi_kit_inference_core::cache::CacheStreamId;
use std::collections::{BTreeMap, BTreeSet};

fn catalog_streams<T, C: LiveCacheBackend>(
    states: &[T],
    stream: impl Fn(&T) -> Option<(&CacheResidencyManager<C>, CacheStreamId)>,
) -> BTreeMap<u64, (&CacheResidencyManager<C>, BTreeSet<CacheStreamId>)> {
    let mut groups = BTreeMap::new();
    for (manager, id) in states.iter().filter_map(stream) {
        groups
            .entry(manager.session_id())
            .or_insert_with(|| (manager, BTreeSet::new()))
            .1
            .insert(id);
    }
    groups
}

pub(super) fn sequence_estimate<T, C: LiveCacheBackend>(
    states: &[T],
    stream: impl Fn(&T) -> Option<(&CacheResidencyManager<C>, CacheStreamId)>,
    estimate: impl Fn(&T) -> Option<SnapshotEstimate>,
) -> Option<SnapshotEstimate> {
    let host = (std::mem::size_of::<Vec<T>>() as u64)
        .checked_add((states.len() as u64).checked_mul(std::mem::size_of::<T>() as u64)?)?;
    let mut total = SnapshotEstimate::default().with_copied_bytes(host)?;
    for (manager, ids) in catalog_streams(states, stream).into_values() {
        let catalog = manager.estimate_streams(ids)?;
        total.copy_bytes = total.copy_bytes.checked_add(catalog.copy_bytes)?;
        total.retained_bytes = total.retained_bytes.checked_add(catalog.retained_bytes)?;
    }
    for state in states {
        let item = estimate(state)?;
        total.copy_bytes = total.copy_bytes.checked_add(item.copy_bytes)?;
        total.retained_bytes = total.retained_bytes.checked_add(item.retained_bytes)?;
    }
    Some(total)
}

pub(super) fn sequence_copy<T, C: LiveCacheBackend>(
    states: &[T],
    queue: &C::Queue,
    stream: impl Fn(&T) -> Option<(&CacheResidencyManager<C>, CacheStreamId)>,
    copy: impl Fn(&T, Option<&CacheResidencyManager<C>>) -> Result<Option<T>, BackendFailure>,
) -> Result<Option<Vec<T>>, BackendFailure> {
    let mut catalogs = BTreeMap::new();
    for (key, (manager, ids)) in catalog_streams(states, &stream) {
        catalogs.insert(
            key,
            manager
                .fork_streams(queue, ids)
                .map_err(BackendFailure::from_error)?,
        );
    }
    states
        .iter()
        .map(|state| {
            let child = stream(state).map(|(manager, _)| &catalogs[&manager.session_id()]);
            copy(state, child)
        })
        .collect()
}

/// Composes ordinary state membership; native producers own capacity facts.
pub(super) fn sequence_memory<T>(
    states: &[T],
    observe: impl Fn(
        &T,
    ) -> Option<
        oi_kit_inference_core::speculative::SpeculativePredictionMemoryObservation,
    >,
) -> Option<oi_kit_inference_core::speculative::SpeculativePredictionMemoryObservation> {
    let mut result = oi_kit_inference_core::speculative::SpeculativePredictionMemoryObservation {
        layer_positions: Vec::new(),
        current_state_bytes: Some(0),
        peak_state_bytes: Some(0),
    };
    for state in states {
        let observation = observe(state)?;
        result.layer_positions.extend(observation.layer_positions);
        result.current_state_bytes = result
            .current_state_bytes
            .zip(observation.current_state_bytes)
            .and_then(|(a, b)| a.checked_add(b));
        result.peak_state_bytes = result
            .peak_state_bytes
            .zip(observation.peak_state_bytes)
            .and_then(|(a, b)| a.checked_add(b));
    }
    Some(result)
}
