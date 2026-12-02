//! Host-side bookkeeping of the pinned staging pool, independent of HIP.
//!
//! Host transfers go through reusable pinned chunks. A request of up to
//! `chunk_bytes` takes a chunk of its size class: the next power of two of
//! at least [`MIN_STAGING_CLASS`] bytes, at most `chunk_bytes`. Larger
//! transfers are split by the caller into pieces no larger than the class
//! each acquisition returned, since the limits can change between pieces.
//! A chunk is *in use* while its holder fills or drains it on the host, *in flight*
//! from its release until the completion of the copies that used it is
//! releasable, and *cached* afterwards, ready for reuse. A chunk whose
//! completion failed is quarantined: never reused nor freed.
//!
//! `cap_bytes` bounds in-use, in-flight and cached bytes together. A
//! request that does not fit takes the smallest cached chunk of a larger
//! class if there is one; otherwise the holder waits for the oldest
//! in-flight chunk and retries, so the pool applies backpressure instead of
//! growing. With nothing in flight it takes the largest cached chunk of a
//! smaller class, so the caller copies in more pieces. A request never
//! frees cached chunks, since `hipHostFree` waits for the whole device;
//! only changing the limits or trimming does. Only when nothing is cached
//! or in flight (every chunk is held on the host by callers) does a
//! request allocate beyond the cap.
//!
//! This module depends only on `std` and [`crate::timeline`], so the
//! bookkeeping can be exercised with fake completions.

use std::collections::{BTreeMap, VecDeque};
use std::ops::Bound::{self, Excluded, Included, Unbounded};

use crate::timeline::{Releasable, Status};

/// The smallest staging size class.
pub(crate) const MIN_STAGING_CLASS: usize = 64 << 10;
/// The default largest chunk.
pub(crate) const DEFAULT_STAGING_CHUNK: usize = 4 << 20;
/// The default bound on staging bytes.
pub(crate) const DEFAULT_STAGING_CAP: usize = 64 << 20;

/// Byte accounting of the staging pool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StagingStats {
    pub in_use_bytes: usize,
    pub in_flight_bytes: usize,
    pub cached_bytes: usize,
    pub quarantined_bytes: usize,
    pub allocations: u64,
    pub reuses: u64,
    pub waits: u64,
}

/// What the holder of a request does next.
pub(crate) enum Acquire<C> {
    /// Use this cached chunk of class `class`: the requested class, or
    /// another one when the pool is at its cap without a cached chunk of
    /// the requested class.
    Reuse { ptr: usize, class: usize },
    /// Allocate a new chunk of the class. Its bytes already count as in
    /// use; call [`StagingLedger::abandon`] if the allocation fails.
    Allocate,
    /// Wait for this completion of the oldest in-flight chunk, then retry.
    Wait(C),
}

pub(crate) struct StagingLedger<C> {
    chunk_bytes: usize,
    cap_bytes: usize,
    free: BTreeMap<usize, Vec<usize>>,
    in_flight: VecDeque<(C, usize, usize)>,
    quarantined: Vec<(usize, usize)>,
    stats: StagingStats,
}

impl<C> Default for StagingLedger<C> {
    fn default() -> Self {
        Self {
            chunk_bytes: DEFAULT_STAGING_CHUNK,
            cap_bytes: DEFAULT_STAGING_CAP,
            free: BTreeMap::new(),
            in_flight: VecDeque::new(),
            quarantined: Vec::new(),
            stats: StagingStats::default(),
        }
    }
}

impl<C: Releasable + Clone> StagingLedger<C> {
    pub(crate) fn stats(&self) -> StagingStats {
        self.stats
    }

    pub(crate) fn chunk_bytes(&self) -> usize {
        self.chunk_bytes
    }

    pub(crate) fn cap_bytes(&self) -> usize {
        self.cap_bytes
    }

    fn total(&self) -> usize {
        self.stats.in_use_bytes + self.stats.in_flight_bytes + self.stats.cached_bytes
    }

    /// The class of a request of `bytes`, at most the current chunk size.
    /// The class is the chunk's capacity and may be smaller than `bytes`.
    pub(crate) fn class(&self, bytes: usize) -> usize {
        bytes
            .min(self.chunk_bytes)
            .max(MIN_STAGING_CLASS)
            .checked_next_power_of_two()
            .map_or(self.chunk_bytes, |class| class.min(self.chunk_bytes))
    }

    /// Changes the limits and returns the cached chunks to free: every one
    /// larger than the new chunk size, then the largest until the pool
    /// fits the new cap. `chunk_bytes` is raised to the smallest class and
    /// `cap_bytes` to `chunk_bytes`.
    pub(crate) fn set_limits(
        &mut self,
        chunk_bytes: usize,
        cap_bytes: usize,
    ) -> Vec<(usize, usize)> {
        self.chunk_bytes = chunk_bytes.max(MIN_STAGING_CLASS);
        self.cap_bytes = cap_bytes.max(self.chunk_bytes);
        let mut evicted = Vec::new();
        let oversized: Vec<usize> = self
            .free
            .range(self.chunk_bytes + 1..)
            .map(|(&class, _)| class)
            .collect();
        for class in oversized {
            for ptr in self.free.remove(&class).unwrap_or_default() {
                self.stats.cached_bytes -= class;
                evicted.push((ptr, class));
            }
        }
        self.evict_until(0, None, &mut evicted);
        evicted
    }

    /// Evicts cached chunks, largest classes first and never of class
    /// `keep`, until `extra` more bytes fit under the cap or nothing is
    /// cached.
    fn evict_until(&mut self, extra: usize, keep: Option<usize>, out: &mut Vec<(usize, usize)>) {
        while self.total() + extra > self.cap_bytes {
            let Some(class) = self
                .free
                .iter()
                .rev()
                .find(|(&class, ptrs)| Some(class) != keep && !ptrs.is_empty())
                .map(|(&class, _)| class)
            else {
                return;
            };
            let ptrs = self.free.get_mut(&class).expect("class present");
            let ptr = ptrs.pop().expect("non-empty");
            if ptrs.is_empty() {
                self.free.remove(&class);
            }
            self.stats.cached_bytes -= class;
            out.push((ptr, class));
        }
    }

    /// Moves every in-flight chunk whose completion is releasable to the
    /// cache and quarantines those whose completion failed.
    pub(crate) fn poll(&mut self) {
        let mut index = 0;
        while index < self.in_flight.len() {
            match self.in_flight[index].0.release_status() {
                Status::Pending => index += 1,
                Status::Complete => {
                    let (_, ptr, class) = self.in_flight.remove(index).expect("index valid");
                    self.stats.in_flight_bytes -= class;
                    self.stats.cached_bytes += class;
                    self.free.entry(class).or_default().push(ptr);
                }
                Status::Failed(_) => {
                    let (_, ptr, class) = self.in_flight.remove(index).expect("index valid");
                    self.stats.in_flight_bytes -= class;
                    self.stats.quarantined_bytes += class;
                    self.quarantined.push((ptr, class));
                }
            }
        }
    }

    /// Plans a request for a chunk of `class`, after polling.
    pub(crate) fn acquire(&mut self, class: usize) -> Acquire<C> {
        self.poll();
        if let Some(ptr) = self.free.get_mut(&class).and_then(Vec::pop) {
            if self.free.get(&class).is_some_and(Vec::is_empty) {
                self.free.remove(&class);
            }
            self.stats.cached_bytes -= class;
            self.stats.in_use_bytes += class;
            self.stats.reuses += 1;
            return Acquire::Reuse { ptr, class };
        }
        if self.total() + class > self.cap_bytes {
            // Freeing a cached chunk to make room would call `hipHostFree`,
            // which waits for all of the device's outstanding work. A cached
            // larger chunk carries the transfer instead, or the oldest
            // in-flight chunk is waited for, or a cached smaller chunk
            // carries the transfer in more pieces.
            let chunk_bytes = self.chunk_bytes.max(class);
            if let Some(reuse) = self.take_cached((Excluded(class), Included(chunk_bytes)), false) {
                return reuse;
            }
            if let Some((completion, _, _)) = self.in_flight.front() {
                self.stats.waits += 1;
                return Acquire::Wait(completion.clone());
            }
            if let Some(reuse) = self.take_cached((Unbounded, Excluded(class)), true) {
                return reuse;
            }
        }
        self.stats.in_use_bytes += class;
        self.stats.allocations += 1;
        Acquire::Allocate
    }

    /// Takes a cached chunk of a class in `range`: the smallest one, or the
    /// largest one if `largest`.
    fn take_cached(
        &mut self,
        range: (Bound<usize>, Bound<usize>),
        largest: bool,
    ) -> Option<Acquire<C>> {
        let mut classes = self
            .free
            .range(range)
            .filter(|(_, ptrs)| !ptrs.is_empty())
            .map(|(&class, _)| class);
        let class = if largest {
            classes.next_back()
        } else {
            classes.next()
        }?;
        let ptrs = self.free.get_mut(&class).expect("class present");
        let ptr = ptrs.pop().expect("non-empty");
        if ptrs.is_empty() {
            self.free.remove(&class);
        }
        self.stats.cached_bytes -= class;
        self.stats.in_use_bytes += class;
        self.stats.reuses += 1;
        Some(Acquire::Reuse { ptr, class })
    }

    /// Undoes the accounting of an [`Acquire::Allocate`] whose allocation
    /// failed.
    pub(crate) fn abandon(&mut self, class: usize) {
        self.stats.in_use_bytes -= class;
    }

    /// Returns an in-use chunk; it is reused once `completion` is
    /// releasable.
    pub(crate) fn release(&mut self, ptr: usize, class: usize, completion: C) {
        self.stats.in_use_bytes -= class;
        self.stats.in_flight_bytes += class;
        self.in_flight.push_back((completion, ptr, class));
    }

    /// Removes every cached chunk for freeing.
    pub(crate) fn trim(&mut self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for (class, ptrs) in std::mem::take(&mut self.free) {
            for ptr in ptrs {
                self.stats.cached_bytes -= class;
                out.push((ptr, class));
            }
        }
        out
    }
}
