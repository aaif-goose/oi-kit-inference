//! Device and pinned host memory with deferred retirement.
//!
//! Every device allocation goes through the device's allocator, which keeps
//! byte accounting and a size-class cache on top of plain `hipMalloc` and
//! `hipFree`.
//!
//! Buffers are reference-counted. Each submission that reads or writes a
//! buffer stores its `(stream, sequence number)` as that stream's last use
//! of the buffer, keeping the maximum per stream. When the last handle is
//! dropped, the allocation joins the device's deferred queue with a
//! [`Completion`] over those uses, the same queue that holds values passed
//! to [`Device::retain_until`]. It becomes reusable once that completion is
//! releasable. The queue is polled without blocking on each allocation,
//! retention and buffer drop, and by [`Device::poll_retired`]; no host
//! callbacks are involved. An allocation for work on a stream
//! ([`Stream::allocate`]) may instead take a retiring buffer whose pending
//! uses are all on that stream, carrying those uses over.
//!
//! When a completion fails, its allocation or value is quarantined: the
//! memory is never reused or freed, and the bytes are reported in
//! [`MemoryStats`]. Quarantine never blocks further allocation; the device
//! separately reports the failure through [`Device::failure`].

use std::any::Any;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

use saferocm_sys as sys;

use crate::completion::Completion;
use crate::device::{activate, Device};
use crate::error::{add, hip_check, mul, Error, Result};
use crate::staging::{Acquire, StagingLedger};
use crate::stream::{Stream, StreamInner};
use crate::sync::lock;
use crate::timeline::{Access, DeferredQueue, SmallList, Status, UseSet};

/// Plain-old-data element types that may be copied to and from device
/// memory byte-for-byte.
///
/// # Safety
/// Implementors must have no padding, no invalid bit patterns and no
/// pointers or drop glue.
pub unsafe trait Pod: Copy + Send + Sync + 'static {}

macro_rules! pod {
    ($($ty:ty),*) => { $(
        // SAFETY: primitive numeric type without padding or invalid values.
        unsafe impl Pod for $ty {}
    )* };
}
pod!(
    u8,
    i8,
    u16,
    i16,
    u32,
    i32,
    u64,
    i64,
    f32,
    f64,
    half::f16,
    half::bf16
);

pub(crate) fn as_bytes<T: Pod>(values: &[T]) -> &[u8] {
    // SAFETY: `T: Pod` has no padding, so every byte is initialized.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

pub(crate) fn as_bytes_mut<T: Pod>(values: &mut [T]) -> &mut [u8] {
    // SAFETY: `T: Pod` accepts every bit pattern.
    unsafe {
        std::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), std::mem::size_of_val(values))
    }
}

const MIN_CLASS: usize = 512;
const SMALL_LIMIT: usize = 1 << 20;
const LARGE_GRANULE: usize = 2 << 20;

/// The allocation size used for a request of `bytes`: powers of two from
/// 512 bytes up to 1 MiB, then multiples of 2 MiB.
pub fn size_class(bytes: usize) -> Result<usize> {
    let bytes = bytes.max(MIN_CLASS);
    if bytes <= SMALL_LIMIT {
        Ok(bytes.next_power_of_two())
    } else {
        let granules = bytes.div_ceil(LARGE_GRANULE);
        mul(granules, LARGE_GRANULE, "allocation size class")
    }
}

/// Byte accounting of one device's allocator and deferred queue.
///
/// For the neutral `NativeMemoryFacts`, `active_allocation_bytes`
/// corresponds to `active_bytes + retiring_bytes + quarantined_bytes`
/// (device memory not available for reuse), `allocator_cache_bytes` to
/// `cached_bytes`, and `device_allocated_bytes` to `reserved_bytes`.
/// `DeviceInfo::integrated` decides between unified and separate physical
/// memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryStats {
    /// Size-class bytes held by live buffers.
    pub active_bytes: usize,
    /// Bytes of dropped buffers whose last use is not releasable yet.
    pub retiring_bytes: usize,
    /// Bytes held in the size-class cache, ready for reuse.
    pub cached_bytes: usize,
    /// All bytes currently obtained from `hipMalloc` and not freed,
    /// including quarantined bytes.
    pub reserved_bytes: usize,
    /// The maximum of `reserved_bytes` so far.
    pub peak_reserved_bytes: usize,
    /// Device bytes that are never reused or freed because their last use
    /// failed or `hipFree` failed.
    pub quarantined_bytes: usize,
    /// Pinned host bytes, including staging chunks, that are never freed
    /// because their last use failed.
    pub quarantined_host_bytes: usize,
    /// Values retained until a completion that has not become releasable.
    pub retained_values: usize,
    /// Values kept forever because their completion failed.
    pub quarantined_values: usize,
    /// Allocations served from the cache.
    pub cache_hits: u64,
    /// Allocations that called `hipMalloc`.
    pub cache_misses: u64,
    /// Allocations for work on a stream served by a dropped buffer whose
    /// pending uses were all on that stream (see [`Stream::allocate`]).
    pub stream_reuses: u64,
    /// Pinned staging bytes held by transfers: being filled or drained on
    /// the host, or used by copies that are not releasable yet.
    pub staging_in_use_bytes: usize,
    /// Pinned staging bytes cached for reuse.
    pub staging_cached_bytes: usize,
    /// Staging chunks obtained from `hipHostMalloc`.
    pub staging_allocations: u64,
    /// Staging requests served from the cache.
    pub staging_reuses: u64,
    /// Times a staging request waited for an in-flight chunk because the
    /// pool was at its cap.
    pub staging_waits: u64,
}

/// Bounds of one device's allocator.
///
/// `cache_limit` bounds the bytes kept in the size-class cache: an
/// allocation released beyond it frees the least recently cached
/// allocations of any class until it fits (one larger than the limit is
/// freed instead of cached).
/// `retiring_limit` bounds the bytes of dropped buffers whose last use has
/// not completed yet: an allocation that misses the cache while more than
/// this many bytes are retiring first waits on the host for the oldest
/// retiring buffers until the retiring bytes are back within the limit, so a
/// host that enqueues faster than the device runs cannot grow device memory
/// with queued temporaries. `None` leaves either unbounded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocatorPolicy {
    pub cache_limit: Option<usize>,
    pub retiring_limit: Option<usize>,
}

impl AllocatorPolicy {
    /// No cache bound and no backpressure.
    pub const UNBOUNDED: Self = Self {
        cache_limit: None,
        retiring_limit: None,
    };

    /// The default policy for a device with `total_bytes` of memory of
    /// which `free_bytes` are free: with `basis` the smaller of the two,
    /// the cache holds at most `basis / 4` and retiring buffers at most
    /// `basis / 32` (at least 2 MiB) before an allocation that misses the
    /// cache waits for them.
    pub fn for_device_memory(total_bytes: usize, free_bytes: usize) -> Self {
        let basis = total_bytes.min(free_bytes);
        Self {
            cache_limit: Some(basis / 4),
            retiring_limit: Some((basis / 32).max(LARGE_GRANULE)),
        }
    }
}

enum Retained {
    /// `stream` is the id of the only stream with pending uses, if there is
    /// exactly one.
    Device {
        ptr: usize,
        class: usize,
        stream: Option<u64>,
    },
    Host {
        ptr: usize,
        len: usize,
    },
    Value(#[allow(dead_code)] Box<dyn Any + Send>),
}

pub(crate) struct AllocatorState {
    ordinal: i32,
    /// Cached pointers per size class with the release count at which each
    /// was cached, oldest first.
    cache: BTreeMap<usize, VecDeque<(usize, u64)>>,
    /// Releases into the cache so far.
    releases: u64,
    deferred: DeferredQueue<Completion, Retained>,
    /// Pointers whose `hipFree` failed; their bytes count as quarantined.
    lost: Vec<usize>,
    /// Retiring device buffers in `deferred` per `(stream id, class)` whose
    /// pending uses are all on that stream.
    stream_retiring: HashMap<(u64, usize), usize>,
    policy: AllocatorPolicy,
    /// Whether `Device::set_allocator_policy` (or `set_cache_limit`) replaced
    /// the policy derived from the device's memory.
    policy_set: bool,
    /// The streams deferred entries wait on: the highest sequence number
    /// waited for and the stream's (completed, failed-from) marks when the
    /// queue was last judged. Rebuilt whenever a poll releases an entry, so
    /// it keeps no stream alive after the last entry waiting on it is gone.
    waiting: SmallList<Waiting>,
    /// Deferred entries below this position were judged pending against the
    /// marks in `waiting`.
    judged: usize,
    polls: u64,
    /// Calls of `hipFree` and of `hipHostFree` for retained pinned memory,
    /// each a potential host wait: HIP waits for the device's outstanding
    /// work before freeing.
    pub(crate) frees: u64,
    stats: MemoryStats,
}

/// Polls between two polls that judge every deferred entry.
const FULL_POLL_INTERVAL: u64 = 256;

/// Marks no stream reports, so that the next poll judges every entry.
const UNJUDGED_MARKS: (u64, u64) = (u64::MAX, 0);

fn forget_stream_retiring(counts: &mut HashMap<(u64, usize), usize>, key: (u64, usize)) {
    if let Some(count) = counts.get_mut(&key) {
        *count -= 1;
        if *count == 0 {
            counts.remove(&key);
        }
    }
}

/// Notes in `waiting` the streams `completion` waits on.
fn wait_on(waiting: &mut SmallList<Waiting>, completion: &Completion) {
    completion.visit_points(&mut |stream, seq| match waiting
        .as_mut_slice()
        .iter_mut()
        .find(|entry| entry.stream.id() == stream.id())
    {
        Some(entry) => entry.seq = entry.seq.max(seq),
        None => waiting.push(Waiting {
            stream: Arc::clone(stream),
            seq,
            marks: stream.marks(),
        }),
    });
}

struct Waiting {
    stream: Arc<StreamInner>,
    seq: u64,
    marks: (u64, u64),
}

/// Values released by a poll. They are dropped by the caller after the
/// allocator lock is released, because dropping them may drop buffers.
#[must_use]
struct Released(#[allow(dead_code)] Vec<Box<dyn Any + Send>>);

impl Released {
    fn absorb(&mut self, other: Released) {
        if self.0.is_empty() {
            self.0 = other.0;
        } else {
            self.0.extend(other.0);
        }
    }
}

impl AllocatorState {
    pub(crate) fn new(ordinal: i32, policy: AllocatorPolicy) -> Self {
        Self {
            ordinal,
            cache: BTreeMap::new(),
            releases: 0,
            deferred: DeferredQueue::default(),
            lost: Vec::new(),
            stream_retiring: HashMap::new(),
            policy,
            policy_set: false,
            waiting: SmallList::Empty,
            judged: 0,
            polls: 0,
            frees: 0,
            stats: MemoryStats::default(),
        }
    }

    /// Returns `class` bytes at `ptr` to HIP. On failure the pointer is
    /// kept and its bytes are reported as quarantined.
    fn free(&mut self, ptr: usize, class: usize) -> Result<()> {
        let Some(_open) = crate::teardown::open() else {
            // The process is exiting: the operating system reclaims it.
            return Ok(());
        };
        self.frees += 1;
        let result = activate(self.ordinal).and_then(|hip| {
            // SAFETY: `ptr` came from `hipMalloc` on this device and no queued
            // work uses it any more.
            hip_check(unsafe { hip.hipFree(ptr as *mut _) }, "hipFree")
        });
        match result {
            Ok(()) => self.stats.reserved_bytes -= class,
            Err(_) => {
                self.lost.push(ptr);
                self.stats.quarantined_bytes += class;
            }
        }
        result
    }

    /// Caches `class` bytes at `ptr`. Beyond the cache limit the least
    /// recently cached allocations of any class are freed first, so the
    /// cache follows the current working set (after a long prompt, the
    /// decode tokens' buffers displace the prompt's large temporaries); an
    /// allocation larger than the limit itself is freed.
    fn release_to_cache(&mut self, ptr: usize, class: usize) {
        if let Some(limit) = self.policy.cache_limit {
            if class > limit {
                // A failure is accounted as quarantined by `free`.
                let _ = self.free(ptr, class);
                return;
            }
            while self.stats.cached_bytes + class > limit {
                let Some(oldest) = self.evict_oldest() else {
                    break;
                };
                let _ = self.free(oldest.0, oldest.1);
            }
        }
        self.releases += 1;
        self.cache
            .entry(class)
            .or_default()
            .push_back((ptr, self.releases));
        self.stats.cached_bytes += class;
    }

    /// Removes the least recently cached allocation from the cache and
    /// returns its pointer and class.
    fn evict_oldest(&mut self) -> Option<(usize, usize)> {
        let class = self
            .cache
            .iter()
            .filter_map(|(&class, ptrs)| ptrs.front().map(|&(_, released)| (released, class)))
            .min()?
            .1;
        let ptrs = self.cache.get_mut(&class)?;
        let (ptr, _) = ptrs.pop_front()?;
        if ptrs.is_empty() {
            self.cache.remove(&class);
        }
        self.stats.cached_bytes -= class;
        Some((ptr, class))
    }

    fn push_deferred(&mut self, completion: Completion, payload: Retained) {
        if let Retained::Device {
            class,
            stream: Some(stream),
            ..
        } = payload
        {
            *self.stream_retiring.entry((stream, class)).or_insert(0) += 1;
        }
        wait_on(&mut self.waiting, &completion);
        self.deferred.push(completion, payload);
    }

    /// Takes a retiring buffer of `class` whose pending uses are all on
    /// `stream`, for work on that stream, with the completion of those uses.
    fn take_stream_retiring(&mut self, stream: u64, class: usize) -> Option<(usize, Completion)> {
        let key = (stream, class);
        if self
            .stream_retiring
            .get(&key)
            .is_none_or(|&count| count == 0)
        {
            return None;
        }
        let (completion, payload, index) = self.deferred.take_last(|completion, payload| {
            matches!(payload, Retained::Device { class: c, stream: Some(s), .. } if *c == class && *s == stream)
                && !matches!(completion.known_release_status(), Status::Failed(_))
        })?;
        let Retained::Device { ptr, .. } = payload else {
            unreachable!("matched a device entry");
        };
        forget_stream_retiring(&mut self.stream_retiring, key);
        if index < self.judged {
            self.judged -= 1;
        }
        self.stats.retiring_bytes -= class;
        self.stats.stream_reuses += 1;
        Some((ptr, completion))
    }

    /// Releases every deferred entry whose completion is releasable and
    /// quarantines those whose completion failed.
    ///
    /// Each stream the queue waits on is advanced once (with at most one
    /// event in flight, see `StreamInner::refresh`), and entries are judged
    /// from the watermarks alone: all of them when a watermark or failure
    /// point moved, otherwise only those added since the last poll. A poll
    /// thus costs one event query per waiting stream, not per entry.
    fn poll(&mut self) -> (usize, Released) {
        // Every so often all entries are judged, even when no noted
        // watermark or failure point moved.
        self.polls = self.polls.wrapping_add(1);
        let mut moved = self.polls.is_multiple_of(FULL_POLL_INTERVAL);
        for entry in self.waiting.as_mut_slice() {
            entry.stream.refresh(entry.seq);
            let marks = entry.stream.marks();
            if marks != entry.marks {
                entry.marks = marks;
                moved = true;
            }
        }
        let from = if moved { 0 } else { self.judged };
        let stats = &mut self.stats;
        let stream_retiring = &mut self.stream_retiring;
        let released =
            self.deferred.poll(
                from,
                Completion::known_release_status,
                |payload, _| match payload {
                    Retained::Device { class, stream, .. } => {
                        if let Some(stream) = stream {
                            forget_stream_retiring(stream_retiring, (*stream, *class));
                        }
                        stats.retiring_bytes -= class;
                        stats.quarantined_bytes += class;
                    }
                    Retained::Host { len, .. } => stats.quarantined_host_bytes += len,
                    Retained::Value(_) => {
                        stats.retained_values -= 1;
                        stats.quarantined_values += 1;
                    }
                },
            );
        if moved || !released.is_empty() {
            // Entries were judged against the marks read before judging. A
            // watermark another thread advanced since then must still count
            // as moved at the next poll, so the rebuilt list keeps those
            // marks instead of reading the current ones.
            let judged_against = std::mem::take(&mut self.waiting);
            for (completion, _) in self.deferred.pending() {
                wait_on(&mut self.waiting, completion);
            }
            for entry in self.waiting.as_mut_slice() {
                entry.marks = judged_against
                    .as_slice()
                    .iter()
                    .find(|old| old.stream.id() == entry.stream.id())
                    .map_or(UNJUDGED_MARKS, |old| old.marks);
            }
        }
        self.judged = self.deferred.len();
        let count = released.len();
        let mut values = Vec::new();
        for payload in released {
            match payload {
                Retained::Device { ptr, class, stream } => {
                    if let Some(stream) = stream {
                        forget_stream_retiring(&mut self.stream_retiring, (stream, class));
                    }
                    self.stats.retiring_bytes -= class;
                    self.release_to_cache(ptr, class);
                }
                Retained::Host { ptr, .. } => {
                    let Some(_open) = crate::teardown::open() else {
                        continue;
                    };
                    self.frees += 1;
                    if let Ok(hip) = activate(self.ordinal) {
                        // SAFETY: `ptr` came from `hipHostMalloc` and the work
                        // that used it is complete.
                        unsafe {
                            hip.hipHostFree(ptr as *mut _);
                        }
                    }
                }
                Retained::Value(value) => {
                    self.stats.retained_values -= 1;
                    values.push(value);
                }
            }
        }
        (count, Released(values))
    }

    /// The completions of every deferred entry, for waiting without the
    /// allocator lock.
    fn deferred_completions(&self) -> Vec<Completion> {
        self.deferred
            .pending()
            .map(|(completion, _)| completion.clone())
            .collect()
    }

    /// The completion of the oldest retiring device buffer, if the retiring
    /// bytes exceed the policy's limit.
    fn over_retiring_limit(&self) -> Option<Completion> {
        let limit = self.policy.retiring_limit?;
        if self.stats.retiring_bytes <= limit {
            return None;
        }
        self.deferred
            .oldest(|payload| matches!(payload, Retained::Device { .. }))
            .cloned()
    }

    /// Frees every cached allocation. Continues past failures and returns
    /// the bytes released and the first failure.
    fn trim(&mut self) -> (usize, Option<Error>) {
        let mut freed = 0;
        let mut first_error = None;
        let cache = std::mem::take(&mut self.cache);
        for (class, ptrs) in cache {
            for (ptr, _) in ptrs {
                self.stats.cached_bytes -= class;
                match self.free(ptr, class) {
                    Ok(()) => freed += class,
                    Err(error) => {
                        first_error.get_or_insert(error);
                    }
                }
            }
        }
        (freed, first_error)
    }

    fn malloc(&mut self, class: usize) -> Result<usize> {
        let Some(_open) = crate::teardown::open() else {
            return Err(Error::ExecutionFailed("the process is exiting".into()));
        };
        let hip = activate(self.ordinal)?;
        let mut ptr = std::ptr::null_mut();
        // SAFETY: valid out-pointer.
        hip_check(unsafe { hip.hipMalloc(&mut ptr, class) }, "hipMalloc")?;
        self.stats.reserved_bytes = add(self.stats.reserved_bytes, class, "reserved bytes")?;
        self.stats.peak_reserved_bytes = self
            .stats
            .peak_reserved_bytes
            .max(self.stats.reserved_bytes);
        Ok(ptr as usize)
    }

    fn cached(&mut self, class: usize) -> Option<usize> {
        let (ptr, _) = self.cache.get_mut(&class).and_then(VecDeque::pop_back)?;
        self.stats.cached_bytes -= class;
        self.stats.cache_hits += 1;
        Some(ptr)
    }

    /// Takes `class` bytes from the cache or from HIP, without polling.
    fn allocate(&mut self, class: usize) -> Result<usize> {
        if let Some(ptr) = self.cached(class) {
            return Ok(ptr);
        }
        self.stats.cache_misses += 1;
        self.malloc(class)
    }
}

#[derive(Default)]
struct UseState {
    all: UseSet<Arc<StreamInner>>,
    writes: UseSet<Arc<StreamInner>>,
    /// The stream and access of each submission using the resource that is
    /// between its conflict check and its recorded use.
    #[cfg(any(debug_assertions, feature = "submit-race-check"))]
    submitting: Vec<(u64, Access)>,
}

/// The last use and the last write of one resource on each stream that used
/// it.
#[derive(Default)]
pub(crate) struct Uses(Mutex<UseState>);

impl Uses {
    fn lock(&self) -> MutexGuard<'_, UseState> {
        lock(&self.0)
    }

    pub(crate) fn record(&self, stream: &Arc<StreamInner>, seq: u64, access: Access) {
        let mut state = self.lock();
        state.all.record(stream, seq);
        if access == Access::Write {
            state.writes.record(stream, seq);
        }
    }

    /// Calls `found` for every use of other streams than `stream` that a
    /// new use with `access` must be ordered after: their writes for a
    /// read, every use for a write.
    pub(crate) fn conflicts(
        &self,
        stream: u64,
        access: Access,
        found: impl FnMut(&Arc<StreamInner>, u64),
    ) {
        let state = self.lock();
        match access {
            Access::Read => state.writes.others(stream, found),
            Access::Write => state.all.others(stream, found),
        }
    }

    /// Registers a submission on `stream` in progress and returns a
    /// submission of another stream in progress whose access conflicts
    /// with `access`, if any.
    #[cfg(any(debug_assertions, feature = "submit-race-check"))]
    fn begin_submit(&self, stream: u64, access: Access) -> Option<(u64, Access)> {
        let mut state = self.lock();
        let racing = state
            .submitting
            .iter()
            .find(|&&(other, other_access)| {
                other != stream && (access == Access::Write || other_access == Access::Write)
            })
            .copied();
        state.submitting.push((stream, access));
        racing
    }

    #[cfg(any(debug_assertions, feature = "submit-race-check"))]
    fn end_submit(&self, stream: u64, access: Access) {
        let mut state = self.lock();
        if let Some(index) = state
            .submitting
            .iter()
            .position(|&entry| entry == (stream, access))
        {
            state.submitting.swap_remove(index);
        }
    }

    /// Removes every use and returns their completion. No event is
    /// recorded: the device's deferred queue advances the streams itself.
    pub(crate) fn take(&self) -> Completion {
        let mut state = self.lock();
        drop(state.writes.take());
        Completion::from_points(state.all.take())
    }

    /// The completion of every recorded use, with events recorded.
    pub(crate) fn completion(&self) -> Completion {
        let completion = Completion::from_points(self.lock().all.snapshot());
        completion.ensure_recorded();
        completion
    }

    /// Forgets every use that has completed, observing the streams'
    /// events without blocking, so that a resource kept for later reuse no
    /// longer holds the streams of its finished uses.
    pub(crate) fn forget_completed(&self) {
        let snapshot = self.lock().all.snapshot();
        let mut done: SmallList<(Arc<StreamInner>, u64)> = SmallList::Empty;
        for (stream, seq) in snapshot {
            if stream.status(seq) == Status::Complete {
                done.push((stream, seq));
            }
        }
        let mut state = self.lock();
        state.all.forget(done.as_slice());
        state.writes.forget(done.as_slice());
    }

    /// Blocks until every recorded use has completed, then forgets them.
    pub(crate) fn wait(&self) -> Result<()> {
        let snapshot = self.lock().all.snapshot();
        Completion::from_points(snapshot.clone()).wait()?;
        let mut state = self.lock();
        state.all.forget(snapshot.as_slice());
        state.writes.forget(snapshot.as_slice());
        Ok(())
    }
}

/// Something stream work can read or write; its use is recorded so that it
/// outlives the work.
pub(crate) trait Tracked {
    fn uses(&self) -> &Uses;

    /// Names the resource in a report of racing submissions.
    #[cfg(any(debug_assertions, feature = "submit-race-check"))]
    fn describe(&self) -> String {
        format!("resource {:p}", self.uses())
    }
}

/// Detects conflicting submissions on two streams that run at the same
/// time, which are not ordered with each other (see the README's
/// "Cross-stream ordering"): it registers a submission's resources from
/// before its conflict check until its uses are recorded, and panics when
/// another stream's submission in that window conflicts on a resource.
/// Active in debug builds and with the `submit-race-check` feature.
#[cfg(any(debug_assertions, feature = "submit-race-check"))]
pub(crate) struct Submitting<'a, 'b> {
    stream: u64,
    resources: &'a [(&'b dyn Tracked, Access)],
    entered: usize,
}

#[cfg(any(debug_assertions, feature = "submit-race-check"))]
impl<'a, 'b> Submitting<'a, 'b> {
    pub(crate) fn enter(stream: u64, resources: &'a [(&'b dyn Tracked, Access)]) -> Self {
        let mut guard = Self {
            stream,
            resources,
            entered: 0,
        };
        for (resource, access) in resources {
            let racing = resource.uses().begin_submit(stream, *access);
            guard.entered += 1;
            if let Some((other, other_access)) = racing {
                panic!(
                    "racing submissions: a {access:?} of {} on stream {stream} was submitted \
                     while a {other_access:?} of it on stream {other} was being submitted by \
                     another thread; conflicting submissions on two streams are unordered \
                     unless one is handed off after the other returned",
                    resource.describe()
                );
            }
        }
        guard
    }
}

#[cfg(any(debug_assertions, feature = "submit-race-check"))]
impl Drop for Submitting<'_, '_> {
    fn drop(&mut self) {
        for (resource, access) in &self.resources[..self.entered] {
            resource.uses().end_submit(self.stream, *access);
        }
    }
}

struct BufferInner {
    device: Device,
    ptr: usize,
    len: usize,
    class: usize,
    uses: Uses,
}

impl Drop for BufferInner {
    fn drop(&mut self) {
        let completion = self.uses.take();
        let class = self.class;
        let stream = match completion.points() {
            [(stream, _)] => Some(stream.id()),
            _ => None,
        };
        self.device.defer(
            completion,
            Retained::Device {
                ptr: self.ptr,
                class,
                stream,
            },
            |stats| {
                stats.active_bytes -= class;
                stats.retiring_bytes += class;
            },
        );
    }
}

/// A reference-counted device allocation of `len` bytes.
///
/// Clones share the allocation. The memory returns to the allocator only
/// after the last clone is dropped and all work that used it has completed.
/// The contents are uninitialized until written.
///
/// `DeviceBuffer` is `Send` and `Sync`: it holds the device address as an
/// integer and is only accessed through stream operations.
#[derive(Clone)]
pub struct DeviceBuffer {
    inner: Arc<BufferInner>,
}

impl fmt::Debug for DeviceBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceBuffer")
            .field("device", &self.inner.device.ordinal())
            .field("len", &self.inner.len)
            .finish()
    }
}

impl DeviceBuffer {
    pub fn len(&self) -> usize {
        self.inner.len
    }

    pub fn is_empty(&self) -> bool {
        self.inner.len == 0
    }

    pub fn device(&self) -> &Device {
        &self.inner.device
    }

    /// The device address. Valid while any clone of this buffer lives and
    /// until work recorded against it completes.
    pub fn device_ptr(&self) -> usize {
        self.inner.ptr
    }

    /// The completion of every recorded use of this buffer so far.
    pub fn last_use(&self) -> Completion {
        self.inner.uses.completion()
    }

    /// Whether `self` and `other` are handles to the same allocation.
    pub fn same_allocation(&self, other: &DeviceBuffer) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Whether this is the only handle to the allocation. Recorded uses do
    /// not hold handles, so an exclusive owner can write the allocation
    /// without any other holder observing the change; pending reads of
    /// earlier work are still ordered before the write.
    pub fn is_exclusive(&self) -> bool {
        Arc::strong_count(&self.inner) == 1
    }

    /// Checks that `offset..offset + bytes` lies within the buffer and
    /// returns the device address of `offset`.
    pub(crate) fn range(&self, offset: usize, bytes: usize) -> Result<usize> {
        let end = add(offset, bytes, "buffer range")?;
        if end > self.inner.len {
            return Err(Error::InvalidArgument(format!(
                "range {offset}..{end} exceeds device buffer of {} bytes",
                self.inner.len
            )));
        }
        add(self.inner.ptr, offset, "device address")
    }
}

impl Tracked for DeviceBuffer {
    fn uses(&self) -> &Uses {
        &self.inner.uses
    }

    #[cfg(any(debug_assertions, feature = "submit-race-check"))]
    fn describe(&self) -> String {
        format!(
            "device buffer {:#x} ({} bytes) on device {}",
            self.inner.ptr,
            self.inner.len,
            self.inner.device.ordinal()
        )
    }
}

impl Device {
    pub(crate) fn allocator(&self) -> MutexGuard<'_, AllocatorState> {
        lock(&self.inner.allocator)
    }

    /// Adds `payload` to the deferred queue until `completion` is
    /// releasable, then polls. `account` updates the statistics under the
    /// same lock.
    fn defer(
        &self,
        completion: Completion,
        payload: Retained,
        account: impl FnOnce(&mut MemoryStats),
    ) {
        let Some(_open) = crate::teardown::open() else {
            return;
        };
        let mut state = self.allocator();
        account(&mut state.stats);
        state.push_deferred(completion, payload);
        let (_, released) = state.poll();
        drop(state);
        drop(released);
    }

    /// Allocates `len` bytes of device memory.
    ///
    /// A request the cache cannot serve while the retiring bytes exceed the
    /// policy's `retiring_limit` first waits on the host for the oldest
    /// retiring buffers (see [`AllocatorPolicy`]); these waits are counted in
    /// [`crate::EventStats::host_waits`]. Out of memory is reported as an
    /// error for which [`Error::is_out_of_memory`] holds, after waiting for
    /// every retiring buffer, trimming the cache and retrying once.
    pub fn allocate(&self, len: usize) -> Result<DeviceBuffer> {
        self.allocate_for(len, None)
    }

    /// Allocates `len` bytes, for work on `stream` when one is given: a
    /// request the cache cannot serve then takes a retiring buffer of its
    /// size class whose pending uses are all on `stream`, carrying those
    /// uses over (see [`Stream::allocate`]).
    pub(crate) fn allocate_for(
        &self,
        len: usize,
        stream: Option<&Arc<StreamInner>>,
    ) -> Result<DeviceBuffer> {
        let class = size_class(len)?;
        let mut state = self.allocator();
        let mut released = state.poll().1;
        let mut carried = None;
        if !state.cache.get(&class).is_some_and(|ptrs| !ptrs.is_empty()) {
            carried = stream.and_then(|stream| {
                state
                    .take_stream_retiring(stream.id(), class)
                    .map(|(ptr, completion)| (ptr, completion, Arc::clone(stream)))
            });
        }
        if carried.is_none() && !state.cache.get(&class).is_some_and(|ptrs| !ptrs.is_empty()) {
            while let Some(oldest) = state.over_retiring_limit() {
                drop(state);
                // A failure is quarantined by the poll below.
                let _ = oldest.wait();
                state = self.allocator();
                released.absorb(state.poll().1);
            }
        }
        let mut allocated = match &carried {
            Some((ptr, _, _)) => Ok(*ptr),
            None => state.allocate(class),
        };
        if allocated.as_ref().is_err_and(Error::is_out_of_memory) {
            // Wait for the deferred work without the lock, so other threads
            // can keep submitting, dropping and allocating, then return
            // everything reclaimable to HIP and retry once.
            let pending = state.deferred_completions();
            drop(state);
            for completion in pending {
                // Failures are quarantined by the poll below.
                let _ = completion.wait();
            }
            state = self.allocator();
            released.absorb(state.poll().1);
            let _ = state.trim();
            allocated = state.allocate(class);
        }
        let allocated = allocated.and_then(|ptr| {
            state.stats.active_bytes = add(state.stats.active_bytes, class, "active bytes")?;
            Ok(ptr)
        });
        let held = state.stats.reserved_bytes;
        drop(state);
        drop(released);
        let allocated = allocated.map_err(|error| self.describe_out_of_memory(error, len, held));
        let uses = Uses::default();
        if let Some((_, completion, stream)) = &carried {
            // Later work on `stream` runs after these uses by stream order;
            // work on other streams is ordered after them like after any
            // write of the buffer.
            for (_, seq) in completion.points() {
                uses.record(stream, *seq, Access::Write);
            }
        }
        let ptr = allocated?;
        crate::profiling::record(|s| {
            s.allocations += 1;
            s.allocated_bytes = s.allocated_bytes.saturating_add(len as u64);
        });
        Ok(DeviceBuffer {
            inner: Arc::new(BufferInner {
                device: self.clone(),
                ptr,
                len,
                class,
                uses,
            }),
        })
    }

    /// Checks that the device reports at least `bytes` free for an
    /// allocation made outside the allocator (by a library), after the same
    /// waiting for retiring memory and trimming of the cache as an
    /// allocation that ran out of memory. Otherwise an out-of-memory error
    /// naming `call`.
    pub(crate) fn ensure_free(&self, bytes: usize, call: &'static str) -> Result<()> {
        if self.memory_info()?.free >= bytes {
            return Ok(());
        }
        let pending = self.allocator().deferred_completions();
        for completion in pending {
            // Failures are quarantined by the poll below.
            let _ = completion.wait();
        }
        let mut state = self.allocator();
        let released = state.poll().1;
        let _ = state.trim();
        let held = state.stats.reserved_bytes;
        drop(state);
        drop(released);
        if self.memory_info()?.free >= bytes {
            return Ok(());
        }
        Err(self.describe_out_of_memory(
            Error::Hip {
                call,
                code: sys::hipErrorOutOfMemory as i32,
                name: "hipErrorOutOfMemory".into(),
                message: String::new(),
            },
            bytes,
            held,
        ))
    }

    /// `error` with the sizes involved when it reports exhausted device
    /// memory: the request, the device's free and total memory and what
    /// this process holds on it.
    fn describe_out_of_memory(&self, error: Error, len: usize, held: usize) -> Error {
        let Error::Hip {
            call,
            code,
            name,
            message,
        } = error
        else {
            return error;
        };
        if code != sys::hipErrorOutOfMemory as i32 {
            return Error::Hip {
                call,
                code,
                name,
                message,
            };
        }
        let device = match self.memory_info() {
            Ok(info) => format!("{} free of {}", mib(info.free), mib(info.total)),
            Err(_) => "free memory unknown".into(),
        };
        Error::Hip {
            call,
            code,
            name,
            message: format!(
                "out of device memory on ROCm device {}: {} requested, {device}, {} held by this process",
                self.ordinal(),
                mib(len),
                mib(held)
            ),
        }
    }

    /// Allocates room for `count` elements of `T`.
    pub fn allocate_elements<T: Pod>(&self, count: usize) -> Result<DeviceBuffer> {
        self.allocate(mul(count, std::mem::size_of::<T>(), "buffer bytes")?)
    }

    /// Keeps `value` alive until `completion` is releasable, then drops it
    /// during a later poll. If the completion fails, `value` is quarantined:
    /// it is never dropped.
    pub fn retain_until<T: Send + 'static>(&self, completion: &Completion, value: T) {
        completion.ensure_recorded();
        self.defer(
            completion.clone(),
            Retained::Value(Box::new(value)),
            |stats| stats.retained_values += 1,
        );
    }

    /// Current allocator and staging pool accounting.
    pub fn memory_stats(&self) -> MemoryStats {
        let mut stats = self.allocator().stats;
        let staging = self.staging().stats();
        stats.staging_in_use_bytes = staging.in_use_bytes + staging.in_flight_bytes;
        stats.staging_cached_bytes = staging.cached_bytes;
        stats.staging_allocations = staging.allocations;
        stats.staging_reuses = staging.reuses;
        stats.staging_waits = staging.waits;
        stats.quarantined_host_bytes += staging.quarantined_bytes;
        stats
    }

    /// Releases every deferred allocation and value whose completion is
    /// releasable, without blocking, and returns how many were released.
    /// Staging chunks whose copies are releasable return to the staging
    /// cache as well, and the pooled index status slabs of this device
    /// forget their finished copies, which lets go of the streams those
    /// copies ran on.
    pub fn poll_retired(&self) -> usize {
        let (count, released) = self.allocator().poll();
        drop(released);
        self.staging().poll();
        crate::array::poll_status_slabs(self.ordinal());
        count
    }

    /// Frees every cached allocation and returns the bytes released. Every
    /// cached allocation is processed; the first `hipFree` failure is
    /// returned after the others were freed.
    pub fn trim_cache(&self) -> Result<usize> {
        let mut state = self.allocator();
        let (_, released) = state.poll();
        let (freed, error) = state.trim();
        drop(state);
        drop(released);
        error.map_or(Ok(freed), Err)
    }

    /// The cache limit of the allocator policy, or `None` when the cache
    /// is unbounded. The default is derived from the device's memory (see
    /// [`AllocatorPolicy::for_device_memory`]).
    pub fn cache_limit(&self) -> Option<usize> {
        self.allocator().policy.cache_limit
    }

    /// Limits the bytes kept in the cache. An allocation released beyond
    /// the limit frees the least recently cached allocations first (see
    /// [`AllocatorPolicy`]). `None` removes the limit.
    pub fn set_cache_limit(&self, limit: Option<usize>) -> Result<()> {
        let policy = AllocatorPolicy {
            cache_limit: limit,
            ..self.allocator_policy()
        };
        self.set_allocator_policy(policy)
    }

    /// The allocator's current bounds. A device starts with
    /// [`AllocatorPolicy::for_device_memory`] of its total memory and the
    /// memory free when it was first opened in this process.
    pub fn allocator_policy(&self) -> AllocatorPolicy {
        self.allocator().policy
    }

    /// Whether the allocator still runs the policy derived from the
    /// device's memory, i.e. nothing in this process has called
    /// [`Self::set_allocator_policy`] or [`Self::set_cache_limit`] on this
    /// device ordinal, even with an unchanged value.
    pub fn allocator_policy_is_default(&self) -> bool {
        !self.allocator().policy_set
    }

    /// Replaces the allocator's bounds, for example with
    /// [`AllocatorPolicy::UNBOUNDED`] or a policy derived from a smaller
    /// memory size. A cache above the new limit is trimmed.
    pub fn set_allocator_policy(&self, policy: AllocatorPolicy) -> Result<()> {
        let mut state = self.allocator();
        state.policy = policy;
        state.policy_set = true;
        if policy
            .cache_limit
            .is_some_and(|limit| state.stats.cached_bytes > limit)
        {
            if let (_, Some(error)) = state.trim() {
                return Err(error);
            }
        }
        Ok(())
    }
}

/// Page-locked host memory from `hipHostMalloc`, the source or destination
/// of asynchronous host transfers.
///
/// Transfers that write the buffer from the device take `&mut self`, so no
/// host reference obtained earlier can still be alive while they are
/// enqueued. Host access waits for every recorded transfer, so a host
/// reference never coexists with a pending device write. Transfers that only
/// read the buffer take `&self` and may overlap host reads.
///
/// Dropping the buffer does not block: the allocation is freed once every
/// recorded transfer completed, and is quarantined if one failed.
///
/// `PinnedBuffer` is `Send` and `Sync`: it owns its memory like a `Vec<u8>`,
/// and through `&self` both the host and the device only read it.
pub struct PinnedBuffer {
    device: Device,
    ptr: usize,
    len: usize,
    uses: Uses,
}

/// The number of `T` in `len` bytes at `address`, or an error when `T` is
/// zero-sized, `address` is not aligned for `T` or `len` is not a multiple
/// of its size.
fn element_count<T: Pod>(address: usize, len: usize) -> Result<usize> {
    let size = std::mem::size_of::<T>();
    if size == 0 {
        return Err(Error::InvalidArgument(
            "pinned buffers have no view of zero-sized elements".into(),
        ));
    }
    if !address.is_multiple_of(std::mem::align_of::<T>()) {
        return Err(Error::InvalidArgument(format!(
            "pinned buffer at {address:#x} is not aligned to the {}-byte alignment of the element",
            std::mem::align_of::<T>()
        )));
    }
    if !len.is_multiple_of(size) {
        return Err(Error::InvalidArgument(
            "pinned buffer length is not a multiple of the element size".into(),
        ));
    }
    Ok(len / size)
}

impl PinnedBuffer {
    /// Allocates `len` zero-initialized bytes of pinned memory, accessible
    /// from `device`.
    pub fn new(device: &Device, len: usize) -> Result<Self> {
        let hip = device.activate()?;
        let mut ptr = std::ptr::null_mut();
        // SAFETY: valid out-pointer and flags.
        hip_check(
            unsafe { hip.hipHostMalloc(&mut ptr, len.max(1), sys::hipHostMallocDefault) },
            "hipHostMalloc",
        )?;
        // SAFETY: `ptr` points to at least `len.max(1)` writable bytes.
        unsafe { std::ptr::write_bytes(ptr.cast::<u8>(), 0, len.max(1)) };
        Ok(Self {
            device: device.clone(),
            ptr: ptr as usize,
            len,
            uses: Uses::default(),
        })
    }

    /// The device whose streams may use this buffer.
    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The contents, after waiting for every recorded transfer.
    pub fn as_slice(&self) -> Result<&[u8]> {
        self.uses.wait()?;
        // SAFETY: the allocation holds `len` initialized bytes. Device writes
        // are enqueued only through `&mut self`, which cannot coexist with the
        // returned borrow, and every earlier one has completed.
        Ok(unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) })
    }

    /// The contents for writing, after waiting for every recorded transfer.
    pub fn as_mut_slice(&mut self) -> Result<&mut [u8]> {
        self.uses.wait()?;
        // SAFETY: as above, and `&mut self` excludes other host references
        // and new device reads.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.len) })
    }

    /// The contents as elements of `T`. `T` must not be zero-sized, the
    /// buffer must be aligned for it and `len` must be a multiple of its
    /// size.
    pub fn as_elements<T: Pod>(&self) -> Result<&[T]> {
        let bytes = self.as_slice()?;
        let count = element_count::<T>(bytes.as_ptr() as usize, bytes.len())?;
        // SAFETY: `element_count` checked that the bytes are aligned for `T`
        // and hold `count` whole elements, and `T: Pod` accepts every bit
        // pattern.
        Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), count) })
    }

    /// Mutable element view, see [`Self::as_elements`].
    pub fn as_elements_mut<T: Pod>(&mut self) -> Result<&mut [T]> {
        let bytes = self.as_mut_slice()?;
        let count = element_count::<T>(bytes.as_ptr() as usize, bytes.len())?;
        // SAFETY: as in `as_elements`.
        Ok(unsafe { std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast(), count) })
    }

    /// The `u32` at byte `offset`, read without waiting for recorded
    /// transfers.
    ///
    /// # Safety
    /// Every transfer that writes these four bytes must have completed, and
    /// no other transfer may write them until the read returns. Transfers
    /// into other bytes of the buffer may be pending.
    pub(crate) unsafe fn read_u32_unsynchronized(&self, offset: usize) -> Result<u32> {
        if !offset.is_multiple_of(4) {
            return Err(Error::InvalidArgument(format!(
                "unaligned pinned u32 offset {offset}"
            )));
        }
        let address = self.range(offset, 4)?;
        // SAFETY: the four bytes lie within the allocation and are aligned
        // (page-aligned base, offset a multiple of four); by the caller's
        // contract no device write to them is pending, and a volatile read
        // of these bytes creates no reference that overlaps bytes the device
        // may be writing.
        Ok(unsafe { std::ptr::read_volatile(address as *const u32) })
    }

    fn range(&self, offset: usize, bytes: usize) -> Result<usize> {
        let end = add(offset, bytes, "pinned range")?;
        if end > self.len {
            return Err(Error::InvalidArgument(format!(
                "range {offset}..{end} exceeds pinned buffer of {} bytes",
                self.len
            )));
        }
        add(self.ptr, offset, "host address")
    }
}

impl Tracked for PinnedBuffer {
    fn uses(&self) -> &Uses {
        &self.uses
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        let completion = self.uses.take();
        self.device.defer(
            completion,
            Retained::Host {
                ptr: self.ptr,
                len: self.len,
            },
            |_| {},
        );
    }
}

impl Stream {
    /// Allocates `len` bytes of device memory for work on this stream, as
    /// [`Device::allocate`] does, except that a request the cache cannot
    /// serve first takes a dropped buffer of its size class whose pending
    /// uses are all on this stream, before those uses completed. Later work
    /// on this stream runs after them in stream order, so the buffer can be
    /// written at once; the new buffer carries them as its first recorded
    /// uses, so work on another stream is ordered after them on the device
    /// as after any earlier write. Such allocations are counted in
    /// [`MemoryStats::stream_reuses`] and never wait.
    pub fn allocate(&self, len: usize) -> Result<DeviceBuffer> {
        self.device().allocate_for(len, Some(&self.inner))
    }

    fn check_device(&self, buffer: &DeviceBuffer) -> Result<()> {
        self.device().same_as(buffer.device())
    }

    /// Copies `bytes` from `src` to `dst`; `read` and `written` are the
    /// tracked resources holding them, `None` for pageable host memory that
    /// the caller waits for.
    #[allow(clippy::too_many_arguments)]
    fn memcpy(
        &self,
        read: Option<&dyn Tracked>,
        written: Option<&dyn Tracked>,
        dst: usize,
        src: usize,
        bytes: usize,
        kind: sys::hipMemcpyKind,
    ) -> Result<Completion> {
        let pair;
        let one;
        let resources: &[(&dyn Tracked, Access)] = match (read, written) {
            (Some(read), Some(written)) => {
                pair = [(read, Access::Read), (written, Access::Write)];
                &pair
            }
            (Some(read), None) => {
                one = [(read, Access::Read)];
                &one
            }
            (None, Some(written)) => {
                one = [(written, Access::Write)];
                &one
            }
            (None, None) => &[],
        };
        self.inner
            .submit(resources, |hip, raw| {
                // SAFETY: callers checked both ranges against live
                // allocations, which the recorded uses keep alive.
                hip_check(
                    unsafe { hip.hipMemcpyAsync(dst as *mut _, src as *const _, bytes, kind, raw) },
                    "hipMemcpyAsync",
                )
            })
            .map(|(completion, ())| {
                crate::profiling::record(|s| {
                    if kind == sys::hipMemcpyHostToDevice {
                        s.uploads += 1;
                        s.uploaded_bytes = s.uploaded_bytes.saturating_add(bytes as u64);
                    } else if kind == sys::hipMemcpyDeviceToHost {
                        s.downloads += 1;
                        s.downloaded_bytes = s.downloaded_bytes.saturating_add(bytes as u64);
                    }
                });
                completion
            })
    }

    /// Copies `bytes` from pinned host memory into a device buffer.
    pub fn copy_host_to_device(
        &self,
        src: &PinnedBuffer,
        src_offset: usize,
        dst: &DeviceBuffer,
        dst_offset: usize,
        bytes: usize,
    ) -> Result<Completion> {
        self.check_device(dst)?;
        let s = src.range(src_offset, bytes)?;
        let d = dst.range(dst_offset, bytes)?;
        self.memcpy(
            Some(src),
            Some(dst),
            d,
            s,
            bytes,
            sys::hipMemcpyHostToDevice,
        )
    }

    /// Copies `bytes` from a device buffer into pinned host memory. Taking
    /// `dst` mutably keeps host references out while the write is enqueued;
    /// later host access waits for it.
    pub fn copy_device_to_host(
        &self,
        src: &DeviceBuffer,
        src_offset: usize,
        dst: &mut PinnedBuffer,
        dst_offset: usize,
        bytes: usize,
    ) -> Result<Completion> {
        self.check_device(src)?;
        let s = src.range(src_offset, bytes)?;
        let d = dst.range(dst_offset, bytes)?;
        let dst: &PinnedBuffer = dst;
        self.memcpy(
            Some(src),
            Some(dst),
            d,
            s,
            bytes,
            sys::hipMemcpyDeviceToHost,
        )
    }

    /// Copies `bytes` between two buffers of this stream's device.
    pub fn copy_device_to_device(
        &self,
        src: &DeviceBuffer,
        src_offset: usize,
        dst: &DeviceBuffer,
        dst_offset: usize,
        bytes: usize,
    ) -> Result<Completion> {
        self.check_device(src)?;
        self.check_device(dst)?;
        let s = src.range(src_offset, bytes)?;
        let d = dst.range(dst_offset, bytes)?;
        self.memcpy(
            Some(src),
            Some(dst),
            d,
            s,
            bytes,
            sys::hipMemcpyDeviceToDevice,
        )
    }

    /// Sets `bytes` bytes of `dst` to `value`.
    pub fn memset(
        &self,
        dst: &DeviceBuffer,
        offset: usize,
        bytes: usize,
        value: u8,
    ) -> Result<Completion> {
        self.check_device(dst)?;
        let d = dst.range(offset, bytes)?;
        self.inner
            .submit(&[(dst, Access::Write)], |hip, raw| {
                // SAFETY: the range was checked and the buffer is kept alive
                // by the recorded use.
                hip_check(
                    unsafe { hip.hipMemsetD8Async(d as sys::hipDeviceptr_t, value, bytes, raw) },
                    "hipMemsetD8Async",
                )
            })
            .map(|(completion, ())| completion)
    }

    /// Waits for a copy between a device buffer and `staging`, pageable
    /// memory owned by the call, and returns the staging once the copy
    /// completed. If the submission or the wait fails, the copy may still be
    /// queued or running, so the staging goes to the device's deferred queue
    /// until the stream's work up to the copy is releasable, and is
    /// quarantined like any value retained there if that work failed.
    fn finish_staged(
        &self,
        submitted: Result<Completion>,
        staging: Box<[u8]>,
    ) -> Result<Box<[u8]>> {
        let completion = match submitted {
            Ok(completion) => completion,
            Err(error) => {
                self.device().retain_until(&self.completion(), staging);
                return Err(error);
            }
        };
        match completion.wait() {
            Ok(()) => Ok(staging),
            Err(error) => {
                self.device().retain_until(&completion, staging);
                Err(error)
            }
        }
    }

    /// Copies `values` into `dst` from pageable memory and waits for the
    /// copy. The copy reads a staging copy of `values` owned by the call,
    /// so `values` need not outlive the call, also when it fails.
    pub fn upload<T: Pod>(&self, values: &[T], dst: &DeviceBuffer) -> Result<()> {
        self.check_device(dst)?;
        let bytes = as_bytes(values);
        let d = dst.range(0, bytes.len())?;
        let staging: Box<[u8]> = bytes.into();
        let completion = self.memcpy(
            None,
            Some(dst),
            d,
            staging.as_ptr() as usize,
            staging.len(),
            sys::hipMemcpyHostToDevice,
        );
        self.finish_staged(completion, staging).map(drop)
    }

    /// Copies the start of `src` into `values` and waits for the copy. The
    /// copy writes a staging buffer owned by the call, which is copied into
    /// `values` once it completed; a failed call leaves `values` unchanged.
    pub fn download<T: Pod>(&self, src: &DeviceBuffer, values: &mut [T]) -> Result<()> {
        self.check_device(src)?;
        let bytes = as_bytes_mut(values);
        let s = src.range(0, bytes.len())?;
        let mut staging = vec![0u8; bytes.len()].into_boxed_slice();
        let completion = self.memcpy(
            Some(src),
            None,
            staging.as_mut_ptr() as usize,
            s,
            staging.len(),
            sys::hipMemcpyDeviceToHost,
        );
        bytes.copy_from_slice(&self.finish_staged(completion, staging)?);
        Ok(())
    }
}

impl Device {
    fn staging(&self) -> MutexGuard<'_, StagingLedger<Completion>> {
        lock(&self.inner.staging)
    }

    fn free_host(&self, chunks: Vec<(usize, usize)>) {
        if chunks.is_empty() {
            return;
        }
        let Some(_open) = crate::teardown::open() else {
            return;
        };
        if let Ok(hip) = self.activate() {
            for (ptr, _) in chunks {
                self.count_host_wait();
                // SAFETY: `ptr` came from `hipHostMalloc` and the ledger hands
                // out cached chunks only, whose copies have completed.
                unsafe {
                    hip.hipHostFree(ptr as *mut _);
                }
            }
        }
    }

    /// Sets the pinned staging pool's largest chunk and its bound on
    /// staging bytes, and frees cached chunks that no longer fit. The
    /// chunk size is at least 64 KiB and the cap at least one chunk. The
    /// defaults are 4 MiB chunks and a 64 MiB cap.
    pub fn set_staging_limits(&self, chunk_bytes: usize, cap_bytes: usize) {
        let evicted = self.staging().set_limits(chunk_bytes, cap_bytes);
        self.free_host(evicted);
    }

    /// The staging pool's largest chunk and cap in bytes.
    pub fn staging_limits(&self) -> (usize, usize) {
        let staging = self.staging();
        (staging.chunk_bytes(), staging.cap_bytes())
    }

    /// Frees every cached staging chunk and returns the bytes released.
    pub fn trim_staging(&self) -> usize {
        let mut staging = self.staging();
        staging.poll();
        let chunks = staging.trim();
        drop(staging);
        let bytes = chunks.iter().map(|(_, class)| class).sum();
        self.free_host(chunks);
        bytes
    }

    /// Takes a staging chunk for up to `len` bytes, waiting for the oldest
    /// in-flight chunk while the pool is at its cap. The chunk's class is
    /// decided under the staging lock from the chunk size current at that
    /// moment and may be smaller than `len`; at the pool's cap a cached
    /// chunk of another class may serve the request. Callers copy at most
    /// [`StagingChunk::capacity`] bytes through it.
    fn acquire_staging(&self, len: usize) -> Result<StagingChunk> {
        loop {
            let (class, plan) = {
                let mut staging = self.staging();
                let class = staging.class(len);
                (class, staging.acquire(class))
            };
            let (ptr, class) = match plan {
                Acquire::Reuse { ptr, class } => (ptr, class),
                Acquire::Wait(completion) => {
                    // The chunk belongs to another transfer: its failure is
                    // not this one's, and the next poll quarantines it.
                    if let Err(error) = completion.wait() {
                        if crate::teardown::closed() {
                            return Err(error);
                        }
                    }
                    continue;
                }
                Acquire::Allocate => {
                    let open = crate::teardown::open();
                    let allocated = match &open {
                        None => Err(Error::ExecutionFailed("the process is exiting".into())),
                        Some(_) => self.activate().and_then(|hip| {
                            let mut ptr = std::ptr::null_mut();
                            // SAFETY: valid out-pointer and flags.
                            hip_check(
                                unsafe {
                                    hip.hipHostMalloc(&mut ptr, class, sys::hipHostMallocDefault)
                                },
                                "hipHostMalloc",
                            )?;
                            Ok(ptr as usize)
                        }),
                    };
                    drop(open);
                    match allocated {
                        Ok(ptr) => (ptr, class),
                        Err(error) => {
                            self.staging().abandon(class);
                            return Err(error);
                        }
                    }
                }
            };
            return Ok(StagingChunk {
                device: self.clone(),
                ptr,
                class,
                uses: Uses::default(),
            });
        }
    }
}

/// One pinned chunk of the staging pool, held by a transfer. Device copies
/// record their use of it; dropping it returns it to the pool, which reuses
/// it once those copies are releasable.
struct StagingChunk {
    device: Device,
    ptr: usize,
    class: usize,
    uses: Uses,
}

impl StagingChunk {
    fn capacity(&self) -> usize {
        self.class
    }

    /// Checks that `len` bytes fit and returns the chunk's address.
    fn range(&self, len: usize) -> Result<usize> {
        if len > self.class {
            return Err(Error::InvalidArgument(format!(
                "{len} bytes exceed staging chunk of {} bytes",
                self.class
            )));
        }
        Ok(self.ptr)
    }

    /// The first `len` bytes for host access, after waiting for every
    /// recorded copy.
    fn host(&mut self, len: usize) -> Result<&mut [u8]> {
        self.range(len)?;
        self.uses.wait()?;
        // SAFETY: the chunk holds `class >= len` bytes from `hipHostMalloc`;
        // it is exclusively held by this transfer, `&mut self` excludes new
        // device copies while the slice lives, and every recorded copy has
        // completed.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, len) })
    }
}

impl Tracked for StagingChunk {
    fn uses(&self) -> &Uses {
        &self.uses
    }
}

impl Drop for StagingChunk {
    fn drop(&mut self) {
        let Some(_open) = crate::teardown::open() else {
            return;
        };
        let completion = self.uses.take();
        completion.ensure_recorded();
        self.device
            .staging()
            .release(self.ptr, self.class, completion);
    }
}

impl Stream {
    /// Copies `bytes` into `dst` at `dst_offset` through the device's
    /// pinned staging pool, in pieces of at most the pool's chunk size at
    /// the time each piece's chunk is acquired.
    /// Each piece is copied into a staging chunk before the device copy is
    /// enqueued, so `bytes` need not outlive the call; the call blocks only
    /// while the pool is at its cap. Returns the completion of the last
    /// piece, which covers every piece on this stream.
    pub fn upload_staged(
        &self,
        bytes: &[u8],
        dst: &DeviceBuffer,
        dst_offset: usize,
    ) -> Result<Completion> {
        self.check_device(dst)?;
        dst.range(dst_offset, bytes.len())?;
        let device = self.device();
        let mut completion = Completion::ready();
        let mut start = 0;
        while start < bytes.len() {
            let mut chunk = device.acquire_staging(bytes.len() - start)?;
            let n = chunk.capacity().min(bytes.len() - start);
            chunk.host(n)?.copy_from_slice(&bytes[start..start + n]);
            let s = chunk.range(n)?;
            let d = dst.range(dst_offset + start, n)?;
            completion =
                self.memcpy(Some(&chunk), Some(dst), d, s, n, sys::hipMemcpyHostToDevice)?;
            start += n;
        }
        Ok(completion)
    }

    /// Reads `len` bytes of `src` from `src_offset` through the staging
    /// pool and waits for them and everything before them on this stream.
    /// Two pieces are in flight at a time, so draining one overlaps the
    /// copy of the next.
    pub fn read_staged(
        &self,
        src: &DeviceBuffer,
        src_offset: usize,
        len: usize,
    ) -> Result<Vec<u8>> {
        self.check_device(src)?;
        src.range(src_offset, len)?;
        let device = self.device();
        let mut out = vec![0u8; len];
        let mut pending: std::collections::VecDeque<(StagingChunk, usize, usize)> =
            Default::default();
        let drain = |(mut chunk, start, n): (StagingChunk, usize, usize), out: &mut [u8]| {
            out[start..start + n].copy_from_slice(chunk.host(n)?);
            Ok::<(), Error>(())
        };
        let mut start = 0;
        while start < len {
            let chunk = device.acquire_staging(len - start)?;
            let n = chunk.capacity().min(len - start);
            let d = chunk.range(n)?;
            let s = src.range(src_offset + start, n)?;
            self.memcpy(Some(src), Some(&chunk), d, s, n, sys::hipMemcpyDeviceToHost)?;
            pending.push_back((chunk, start, n));
            if pending.len() >= 2 {
                drain(pending.pop_front().expect("non-empty"), &mut out)?;
            }
            start += n;
        }
        while let Some(piece) = pending.pop_front() {
            drain(piece, &mut out)?;
        }
        Ok(out)
    }
}

fn mib(bytes: usize) -> String {
    format!("{:.1} MiB", bytes as f64 / f64::from(1u32 << 20))
}
