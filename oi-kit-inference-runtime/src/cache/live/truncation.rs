//! Prepare private tensors and validate every affected stream before publishing a causal prefix.
use super::*;

struct Replacement<M: LiveCacheBackend> {
    id: CacheBlockId,
    arrays: Page<M>,
    shapes: [Vec<i32>; 2],
    dtypes: [String; 2],
    bytes: u64,
    publication: u64,
    protected: bool,
}

pub(crate) struct PreparedTruncation<M: LiveCacheBackend> {
    stream: CacheStreamId,
    tail: MutableCacheTail,
    trim_pages: bool,
    lease: Option<CacheBlockLease<M>>,
    replacement: Option<Replacement<M>>,
}

impl<M: LiveCacheBackend> PreparedTruncation<M> {
    pub(super) fn tail(stream: &LiveCacheStream, tail: MutableCacheTail) -> Self {
        Self {
            stream: CacheStreamId::new(stream.global_layer, stream.representation),
            tail,
            trim_pages: false,
            lease: None,
            replacement: None,
        }
    }

    pub(super) fn suffix(
        stream: &LiveCacheStream,
        end: i64,
        crossing: Option<(CacheBlockLease<M>, Page<M>)>,
    ) -> Result<Self, CacheResidencyError> {
        let mut change = Self::tail(stream, MutableCacheTail { bytes: 0, end });
        change.trim_pages = true;
        if let Some((lease, arrays)) = crossing {
            validate_block_arrays::<M>(
                &arrays,
                end - lease.id().start,
                lease.manager.options().kv_compression(),
            )?;
            M::settle_tensors(&arrays.arrays())?;
            change.replacement = Some(Replacement {
                id: CacheBlockId {
                    end,
                    ..lease.id().clone()
                },
                shapes: page_shapes::<M>(&arrays),
                dtypes: page_dtypes::<M>(&arrays)?,
                bytes: page_bytes::<M>(&arrays),
                arrays,
                publication: next_page_publication(),
                protected: end <= stream.protected_prefix,
            });
            change.lease = Some(lease);
        }
        Ok(change)
    }
}

impl<M: LiveCacheBackend> CacheResidencyManager<M> {
    pub(crate) fn commit_truncations(
        &self,
        changes: &mut [PreparedTruncation<M>],
    ) -> Result<(), CacheResidencyError> {
        if let [change] = changes {
            if !change.trim_pages {
                return self.set_tail_state(
                    change.stream.global_layer,
                    change.stream.representation,
                    change.tail.bytes,
                    change.tail.end,
                );
            }
        }
        let trims_pages = changes.iter().any(|change| change.trim_pages);
        let mut state = self.lock()?;
        // Retiring a transfer can fail. Do that work before publishing any layer.
        // Recheck under the catalog lock after each wait.
        loop {
            if let Some(error) = state.background_disk_error.take() {
                return Err(error.into());
            }
            if !trims_pages || state.blocks.pending_ids().next().is_none() {
                break;
            }
            let tickets = lifecycle::advance_generation_locked(&mut state);
            drop(state);
            self.retire_tickets(&tickets)?;
            state = self.lock()?;
        }

        let mut streams = std::collections::BTreeSet::new();
        let mut removals = Vec::with_capacity(changes.len());
        let mut sizes = Vec::new();
        let mut released = 0u64;
        for change in changes.iter() {
            if !streams.insert(change.stream) {
                return Err(CacheLifecycleError::StreamMismatch.into());
            }
            let mut removed = Vec::new();
            if change.trim_pages {
                let mut crossing = None;
                for (id, record) in state.blocks.stream_overlapping(
                    self.session_id,
                    change.stream.global_layer,
                    change.stream.representation,
                    change.tail.end,
                    i64::MAX,
                ) {
                    if id.start < change.tail.end {
                        crossing = Some(id);
                    }
                    let leased =
                        usize::from(change.lease.as_ref().is_some_and(|lease| lease.id() == id));
                    if record
                        .physical
                        .device_resource()
                        .is_some_and(|page| Arc::strong_count(page) == 1 + leased)
                    {
                        released += record.bytes;
                    }
                    removed.push((id.clone(), leased));
                }
                if crossing != change.lease.as_ref().map(CacheBlockLease::id) {
                    return Err(CacheResidencyError::ArrayMismatch(
                        "crossing page changed during truncation".into(),
                    ));
                }
            }
            let replacement = change.replacement.as_ref();
            state.blocks.lifecycle.validate_replacement(
                &removed,
                replacement.map(|r| &r.id),
                change.stream,
            )?;
            if let Some(r) = replacement {
                sizes.push(r.bytes);
            }
            let previous = state
                .blocks
                .lifecycle
                .tail(change.stream)
                .map_or(0, |tail| tail.bytes);
            released += previous.checked_sub(change.tail.bytes).ok_or_else(|| {
                CacheResidencyError::ArrayMismatch(
                    "truncated tail exceeds its registered source".into(),
                )
            })?;
            removals.push(removed);
        }
        state
            .blocks
            .lifecycle
            .validate_access_ticks(sizes.len() as u64)?;
        let mut charges = if sizes.is_empty() {
            Vec::new()
        } else {
            state.pool.replace_device_pages(&sizes, released)?
        }
        .into_iter();

        if trims_pages {
            // Fence work that released the lock between acquisition and publication.
            state.generation = state.generation.wrapping_add(1);
        }
        for (change, removed) in changes.iter_mut().zip(removals) {
            state.blocks.lifecycle.install_replacement(
                &removed,
                change
                    .replacement
                    .as_ref()
                    .map(|r| (r.id.clone(), r.protected)),
                change.stream,
                change.tail,
            );
            let kv_layout = change
                .lease
                .as_ref()
                .and_then(|lease| state.blocks[lease.id()].kv_layout);
            for (id, _) in removed {
                state.blocks.remove(&id);
            }
            if let Some(replacement) = change.replacement.take() {
                let id = replacement.id;
                let physical = LiveCacheBlockStorage::device(
                    id.clone(),
                    Arc::new(DevicePage {
                        arrays: replacement.arrays,
                        _charge: charges.next().expect("one charge per replacement"),
                    }),
                    None,
                );
                state.blocks.insert(
                    id,
                    CacheBlockRecord {
                        kv_layout,
                        physical,
                        publication: replacement.publication,
                        bytes: replacement.bytes,
                        shapes: replacement.shapes,
                        dtypes: replacement.dtypes,
                        imported: false,
                    },
                );
                change
                    .lease
                    .as_mut()
                    .expect("replacement owns crossing page")
                    .released = true;
                state.telemetry.report.block_seals += 1;
            }
        }
        publish_usage(&mut state);
        Ok(())
    }
}
