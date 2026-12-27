//! Streams, their submission timelines and pooled completion events.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use saferocm_sys as sys;

use crate::completion::Completion;
use crate::device::{activate, Device};
use crate::error::{hip_check, Error, Result};
use crate::memory::Tracked;
use crate::sync::lock;
use crate::timeline::{Access, Marker, RecordPlan, SmallList, Status, Watermark};

/// Recorded events a stream keeps in flight before it re-records its newest
/// unshared event instead of taking another one from the pool.
pub(crate) const MAX_PENDING_EVENTS: usize = 32;

/// Every this many submissions a stream records a progress event, which
/// only bounded waits observe, so that a wait sees the device work through
/// a long queue.
const PROGRESS_INTERVAL: u64 = 64;

/// Progress events a stream keeps in flight; beyond them it records none.
const MAX_PROGRESS_EVENTS: usize = 32;

/// The polling interval of a bounded wait.
const WAIT_POLL_INTERVAL: Duration = Duration::from_micros(100);

/// The default bound of one host wait without progress, in seconds.
const DEFAULT_WAIT_TIMEOUT_SECS: u64 = 300;

/// How long a host wait may see no event of its stream complete before it
/// fails the stream: `$SAFEROCM_WAIT_TIMEOUT_SECS` seconds if set to an
/// integer (`0` for no bound), otherwise 300 seconds. Read once.
fn wait_bound() -> Option<Duration> {
    static BOUND: OnceLock<Option<Duration>> = OnceLock::new();
    *BOUND.get_or_init(|| {
        let secs = std::env::var("SAFEROCM_WAIT_TIMEOUT_SECS")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_WAIT_TIMEOUT_SECS);
        (secs > 0).then(|| Duration::from_secs(secs))
    })
}

/// Producer points a stream remembers having been ordered after, so that
/// repeated reads of another stream's pending write wait for it once.
const ORDERED_MEMO: usize = 16;

/// A HIP event from the device's pool. Dropping it returns it to the pool.
pub(crate) struct PooledEvent {
    device: Device,
    raw: usize,
}

impl PooledEvent {
    fn raw(&self) -> sys::hipEvent_t {
        self.raw as sys::hipEvent_t
    }
}

impl Marker for PooledEvent {
    fn query(&self) -> Status {
        // Once the process exits the runtime is being destroyed; the work
        // stays pending for the rest of the process.
        let Some(_open) = crate::teardown::open() else {
            return Status::Pending;
        };
        let code = match activate(self.device.ordinal()) {
            // SAFETY: the event is live while this value exists.
            Ok(hip) => unsafe { hip.hipEventQuery(self.raw()) },
            Err(error) => return Status::Failed(error.to_string()),
        };
        if code == sys::hipErrorNotReady {
            Status::Pending
        } else {
            match hip_check(code, "hipEventQuery") {
                Ok(()) => Status::Complete,
                Err(error) => Status::Failed(error.to_string()),
            }
        }
    }
}

impl Drop for PooledEvent {
    fn drop(&mut self) {
        self.device.return_event(self.raw);
    }
}

/// Counts of one device's pooled completion events.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EventStats {
    /// Events created with `hipEventCreateWithFlags` so far.
    pub created: u64,
    /// Events idle in the pool.
    pub pooled: usize,
    /// Times the host blocked, or may have blocked, on submitted work of
    /// this device: a wait on a completion point not yet known to be
    /// complete (including readbacks, staging waits and the allocator's
    /// backpressure), a device synchronization, the synchronization after a
    /// failed pageable copy, and every `hipFree` of device memory and
    /// `hipHostFree` of pinned host memory, which wait for the device's
    /// outstanding work.
    pub host_waits: u64,
    /// Device-side waits (`hipStreamWaitEvent`) that cross-stream ordering
    /// inserted because a submission conflicted with pending work of
    /// another stream on a shared buffer. Never a host wait.
    pub stream_orderings: u64,
}

#[derive(Default)]
pub(crate) struct EventPool {
    free: Mutex<Vec<usize>>,
    created: AtomicU64,
    host_waits: AtomicU64,
    stream_orderings: AtomicU64,
}

impl Device {
    fn take_event(&self) -> Result<PooledEvent> {
        if let Some(raw) = lock(&self.inner.events.free).pop() {
            return Ok(PooledEvent {
                device: self.clone(),
                raw,
            });
        }
        let hip = self.activate()?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: valid out-pointer and flags.
        hip_check(
            unsafe { hip.hipEventCreateWithFlags(&mut raw, sys::hipEventDisableTiming) },
            "hipEventCreateWithFlags",
        )?;
        self.inner.events.created.fetch_add(1, Ordering::Relaxed);
        Ok(PooledEvent {
            device: self.clone(),
            raw: raw as usize,
        })
    }

    fn return_event(&self, raw: usize) {
        lock(&self.inner.events.free).push(raw);
    }

    /// Counts of this device's pooled completion events. Events in flight
    /// are `created - pooled`.
    pub fn event_stats(&self) -> EventStats {
        // Not nested in the event pool's lock: allocations take that lock
        // while holding the allocator's.
        let frees = self.allocator().frees;
        EventStats {
            created: self.inner.events.created.load(Ordering::Relaxed),
            pooled: lock(&self.inner.events.free).len(),
            host_waits: self.inner.events.host_waits.load(Ordering::Relaxed) + frees,
            stream_orderings: self.inner.events.stream_orderings.load(Ordering::Relaxed),
        }
    }

    pub(crate) fn count_host_wait(&self) {
        self.inner.events.host_waits.fetch_add(1, Ordering::Relaxed);
    }
}

pub(crate) struct StreamInner {
    device: Device,
    raw: sys::hipStream_t,
    id: u64,
    /// The newest assigned sequence number; held across each enqueue.
    tail: Mutex<u64>,
    timeline: Mutex<Watermark<PooledEvent>>,
    completed: AtomicU64,
    /// The first failed sequence number, `u64::MAX` while none failed.
    failed_from: AtomicU64,
    /// `(producer stream id, sequence number)` points of other streams that
    /// later work on this stream is already ordered after.
    ordered: Mutex<SmallList<(u64, u64)>>,
    /// Progress events, oldest first: recorded after every
    /// `PROGRESS_INTERVAL`th submission and observed only by bounded waits,
    /// so the timeline and everything judged from it are unaffected.
    progress: Mutex<VecDeque<PooledEvent>>,
    /// The stream's hipBLASLt handle, created on its first product.
    blas: OnceLock<crate::gemm::BlasHandle>,
}

// SAFETY: the stream handle is an opaque runtime object that HIP allows to be
// used from any host thread; the host-side state is behind mutexes.
unsafe impl Send for StreamInner {}
// SAFETY: as above; HIP entry points taking the handle are thread-safe.
unsafe impl Sync for StreamInner {}

static NEXT_STREAM_ID: AtomicU64 = AtomicU64::new(0);

impl crate::timeline::Timeline for Arc<StreamInner> {
    fn id(&self) -> u64 {
        self.id
    }

    fn completed(&self) -> u64 {
        self.completed.load(Ordering::Acquire)
    }
}

impl StreamInner {
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    pub(crate) fn raw(&self) -> sys::hipStream_t {
        self.raw
    }

    pub(crate) fn blas(&self) -> &OnceLock<crate::gemm::BlasHandle> {
        &self.blas
    }

    /// Enqueues work through `enqueue` under the submission lock and assigns
    /// it the next sequence number, recording it as the last use (and, for
    /// writes, the last write) of every resource. The number is consumed and
    /// the uses are recorded even when `enqueue` fails, because a failing
    /// call may have enqueued part of its work.
    ///
    /// Before that, the stream is ordered on the device after the conflicting
    /// work of other streams on the same resources: for a read, their pending
    /// writes; for a write, every pending use. Only uses recorded before the
    /// check are seen, so a conflicting submission another thread makes at
    /// the same time is not ordered with this one. Conflicting work of a
    /// stream on another device fails with [`Error::DeviceMismatch`] before
    /// anything is enqueued.
    pub(crate) fn submit<T>(
        self: &Arc<Self>,
        resources: &[(&dyn Tracked, Access)],
        enqueue: impl FnOnce(&sys::Hip, sys::hipStream_t) -> Result<T>,
    ) -> Result<(Completion, T)> {
        if let Some((_, reason)) = lock(&self.timeline).failure() {
            return Err(Error::ExecutionFailed(reason.clone()));
        }
        #[cfg(any(debug_assertions, feature = "submit-race-check"))]
        let _submitting = crate::memory::Submitting::enter(self.id, resources);
        self.order_after_conflicts(resources)?;
        let hip = self.device.activate()?;
        let mut tail = lock(&self.tail);
        let result = enqueue(hip, self.raw);
        *tail += 1;
        let seq = *tail;
        for (resource, access) in resources {
            resource.uses().record(self, seq, *access);
        }
        if seq.is_multiple_of(PROGRESS_INTERVAL) {
            self.record_progress();
        }
        drop(tail);
        crate::profiling::record(|s| s.submissions += 1);
        result.map(|value| (Completion::point(Arc::clone(self), seq), value))
    }

    /// Orders later work on this stream after every use of `resources` by
    /// other streams that conflicts with the given access. Runs without the
    /// submission lock, because ordering records events on the producers
    /// under theirs.
    fn order_after_conflicts(&self, resources: &[(&dyn Tracked, Access)]) -> Result<()> {
        let mut conflicts: SmallList<(Arc<StreamInner>, u64)> = SmallList::Empty;
        for (resource, access) in resources {
            resource
                .uses()
                .conflicts(self.id, *access, |producer, seq| {
                    conflicts.push((Arc::clone(producer), seq));
                });
        }
        for (producer, seq) in conflicts {
            if producer.device.ordinal() != self.device.ordinal() {
                return Err(Error::DeviceMismatch(
                    producer.device.ordinal(),
                    self.device.ordinal(),
                ));
            }
            let known = lock(&self.ordered)
                .as_slice()
                .iter()
                .any(|&(id, ordered)| id == producer.id && ordered >= seq);
            if known {
                continue;
            }
            if self.order_after(&producer, seq)? {
                self.device
                    .inner
                    .events
                    .stream_orderings
                    .fetch_add(1, Ordering::Relaxed);
            }
            let mut ordered = lock(&self.ordered);
            match ordered
                .as_mut_slice()
                .iter_mut()
                .find(|(id, _)| *id == producer.id)
            {
                Some(entry) => entry.1 = entry.1.max(seq),
                None => {
                    if ordered.len() >= ORDERED_MEMO {
                        ordered.remove_first();
                    }
                    ordered.push((producer.id, seq));
                }
            }
        }
        Ok(())
    }

    /// Records a progress event at the tail after dropping the completed ones;
    /// with `MAX_PROGRESS_EVENTS` in flight it records none. Called with the
    /// submission lock held. A failure to record leaves the progress events as
    /// they are: the stream's own events report failed work.
    fn record_progress(&self) {
        let Some(_open) = crate::teardown::open() else {
            return;
        };
        let mut progress = lock(&self.progress);
        drain_completed(&mut progress);
        if progress.len() >= MAX_PROGRESS_EVENTS {
            return;
        }
        let Ok(event) = self.device.take_event() else {
            return;
        };
        let Ok(hip) = self.device.activate() else {
            return;
        };
        // SAFETY: both handles are live and belong to this device.
        if unsafe { hip.hipEventRecord(event.raw(), self.raw) } == sys::hipSuccess {
            progress.push_back(event);
        }
    }

    /// Whether a progress event completed since the last call.
    fn progressed(&self) -> bool {
        drain_completed(&mut lock(&self.progress))
    }

    /// The newest assigned sequence number.
    pub(crate) fn tail(&self) -> u64 {
        *lock(&self.tail)
    }

    /// Makes sure a recorded event covers `seq`. A failure to record fails
    /// the stream from `seq` on, so dependents are quarantined rather than
    /// released early.
    pub(crate) fn ensure_recorded(&self, seq: u64) {
        if seq <= self.completed.load(Ordering::Acquire) {
            return;
        }
        let Some(_open) = crate::teardown::open() else {
            return;
        };
        let tail = lock(&self.tail);
        let mut timeline = lock(&self.timeline);
        let event = match timeline.plan(seq, MAX_PENDING_EVENTS) {
            RecordPlan::Covered => return,
            RecordPlan::Reuse(event) => Ok(event),
            RecordPlan::Fresh => self.device.take_event().map(Arc::new),
        };
        let recorded = event.and_then(|event| {
            let hip = self.device.activate()?;
            // SAFETY: both handles are live and belong to this device.
            hip_check(
                unsafe { hip.hipEventRecord(event.raw(), self.raw) },
                "hipEventRecord",
            )?;
            Ok(event)
        });
        match recorded {
            Ok(event) => timeline.recorded_at(*tail, event),
            Err(error) => {
                let reason = error.to_string();
                timeline.fail(seq, reason.clone());
                self.publish_failure(&timeline);
                self.device.mark_failed(reason);
            }
        }
    }

    fn publish_failure(&self, timeline: &Watermark<PooledEvent>) {
        if let Some((from, _)) = timeline.failure() {
            self.failed_from.fetch_min(*from, Ordering::AcqRel);
        }
    }

    /// Advances the completed watermark over completed events.
    pub(crate) fn poll(&self) {
        let mut timeline = lock(&self.timeline);
        let (released, failed) = timeline.advance();
        self.completed
            .store(timeline.completed(), Ordering::Release);
        self.publish_failure(&timeline);
        drop(timeline);
        drop(released);
        if let Some(reason) = failed {
            self.device.mark_failed(reason);
        }
    }

    /// The status of submission `seq` from the completed watermark and the
    /// failure point, without recording or querying events.
    pub(crate) fn known_status(&self, seq: u64) -> Status {
        if seq >= self.failed_from.load(Ordering::Acquire) {
            return lock(&self.timeline).status(seq);
        }
        if seq <= self.completed.load(Ordering::Acquire) {
            Status::Complete
        } else {
            Status::Pending
        }
    }

    /// The completed watermark and the first failed sequence number
    /// (`u64::MAX` if none), without polling.
    pub(crate) fn marks(&self) -> (u64, u64) {
        (
            self.completed.load(Ordering::Acquire),
            self.failed_from.load(Ordering::Acquire),
        )
    }

    /// Advances the watermark towards `seq` with at most one event in
    /// flight: an event is recorded only when none is pending, so polling
    /// many retiring resources costs one query per stream rather than one
    /// recorded event per resource. Resources beyond the pending event are
    /// covered by the next refresh after it completes.
    pub(crate) fn refresh(&self, seq: u64) {
        if seq <= self.completed.load(Ordering::Acquire) {
            return;
        }
        if lock(&self.timeline).pending_markers() == 0 {
            self.ensure_recorded(seq);
        }
        self.poll();
    }

    /// The status of submission `seq`, recording an event for it if needed.
    pub(crate) fn status(&self, seq: u64) -> Status {
        if seq <= self.completed.load(Ordering::Acquire) {
            return Status::Complete;
        }
        self.ensure_recorded(seq);
        self.poll();
        lock(&self.timeline).status(seq)
    }

    /// Blocks until submission `seq` completes, polling the stream's events.
    /// A wait that sees neither the completed watermark move nor a progress
    /// event complete for the wait bound ([`wait_bound`]) fails the stream
    /// from `seq` on with [`Error::WaitTimedOut`]: a stalled card keeps
    /// reporting its events as not ready and every HIP call as successful, so
    /// nothing else ends it. With a progress event every
    /// [`PROGRESS_INTERVAL`] submissions, the bound is on the device time of
    /// at most that many consecutive submissions, not on the whole queue.
    pub(crate) fn wait(&self, seq: u64) -> Result<()> {
        let mut timer = crate::profiling::Wait::start();
        if seq <= self.completed.load(Ordering::Acquire) {
            return Ok(());
        }
        self.device.count_host_wait();
        let bound = wait_bound();
        let mut progress = (self.completed.load(Ordering::Acquire), Instant::now());
        loop {
            match self.status(seq) {
                Status::Complete => return Ok(()),
                Status::Failed(reason) => return Err(Error::ExecutionFailed(reason)),
                Status::Pending => crate::profiling::Wait::pending(&mut timer),
            }
            if crate::teardown::open().is_none() {
                return Err(Error::ExecutionFailed("the process is exiting".into()));
            }
            let completed = self.completed.load(Ordering::Acquire);
            if self.progressed() || completed != progress.0 {
                progress = (completed, Instant::now());
            } else if let Some(bound) = bound {
                let waited = progress.1.elapsed();
                if waited >= bound {
                    let error = Error::WaitTimedOut {
                        waited_secs: waited.as_secs(),
                    };
                    let reason = error.to_string();
                    let mut timeline = lock(&self.timeline);
                    timeline.fail(seq, reason.clone());
                    self.publish_failure(&timeline);
                    drop(timeline);
                    self.device.mark_failed(reason);
                    return Err(error);
                }
            }
            std::hint::spin_loop();
        }
    }

    /// Blocks until submission `seq` completes or `deadline` passes, by
    /// polling, so the deadline holds also for work that never completes.
    /// Returns whether it completed; a wait that had to sleep counts as one
    /// host wait.
    pub(crate) fn wait_until(&self, seq: u64, deadline: Instant) -> Result<bool> {
        let mut timer = crate::profiling::Wait::start();
        let mut counted = false;
        loop {
            match self.status(seq) {
                Status::Complete => return Ok(true),
                Status::Failed(reason) => return Err(Error::ExecutionFailed(reason)),
                Status::Pending => crate::profiling::Wait::pending(&mut timer),
            }
            if crate::teardown::open().is_none() {
                return Err(Error::ExecutionFailed("the process is exiting".into()));
            }
            if Instant::now() >= deadline {
                return Ok(false);
            }
            if !counted {
                self.device.count_host_wait();
                counted = true;
            }
            std::thread::sleep(WAIT_POLL_INTERVAL);
        }
    }

    /// Orders later work on `self` after submission `seq` of `producer`.
    /// Returns whether a device-side wait was enqueued.
    pub(crate) fn order_after(&self, producer: &StreamInner, seq: u64) -> Result<bool> {
        if producer.id == self.id {
            return Ok(false);
        }
        match producer.status(seq) {
            Status::Complete => return Ok(false),
            Status::Failed(reason) => return Err(Error::ExecutionFailed(reason)),
            Status::Pending => {}
        }
        let Some(event) = lock(&producer.timeline).covering(seq) else {
            // Completed between the status check and the lookup.
            return Ok(false);
        };
        let hip = self.device.activate()?;
        // SAFETY: both handles are live; holding `event` keeps the producer
        // from re-recording it before the wait captures its state.
        hip_check(
            unsafe { hip.hipStreamWaitEvent(self.raw, event.raw(), 0) },
            "hipStreamWaitEvent",
        )?;
        Ok(true)
    }

    pub(crate) fn pending_events(&self) -> usize {
        lock(&self.timeline).pending_markers()
    }
}

/// Drops the completed events at the front of `progress`; returns whether
/// any completed.
fn drain_completed(progress: &mut VecDeque<PooledEvent>) -> bool {
    let mut completed = false;
    while progress
        .front()
        .is_some_and(|event| event.query() == Status::Complete)
    {
        progress.pop_front();
        completed = true;
    }
    completed
}

impl Drop for StreamInner {
    fn drop(&mut self) {
        let Some(_open) = crate::teardown::open() else {
            return;
        };
        // Every completion and retained use holds this stream, so nothing
        // depends on its events any more; they return to the pool.
        drop(lock(&self.timeline).drain());
        if let Some(blas) = self.blas.take() {
            // The handle's device memory may still be in use by products
            // enqueued here, so a stream with pending work is synchronized
            // first, which is a counted host wait. A completion of this
            // work would hold the stream, so the deferred queue cannot
            // retire the handle instead. A failed stream may never drain,
            // so its handle is leaked rather than waited for.
            let drained = self.failed_from.load(Ordering::Acquire) == u64::MAX
                && self.device.activate().is_ok_and(|hip| {
                    // SAFETY: `raw` is live until destroyed below.
                    unsafe {
                        hip.hipStreamQuery(self.raw) == sys::hipSuccess || {
                            self.device.count_host_wait();
                            hip.hipStreamSynchronize(self.raw) == sys::hipSuccess
                        }
                    }
                });
            if drained {
                drop(blas);
            } else {
                std::mem::forget(blas);
            }
        }
        if let Ok(hip) = self.device.activate() {
            // SAFETY: `raw` is live and destroyed once. HIP lets pending work
            // finish before releasing the stream's resources.
            unsafe {
                hip.hipStreamDestroy(self.raw);
            }
        }
    }
}

/// A non-blocking HIP stream on one device.
///
/// Work submitted to a stream runs in submission order and asynchronously to
/// the host. Each submission gets the next sequence number of the stream's
/// timeline and returns a [`Completion`] for it. Streams do not synchronize
/// with the legacy null stream.
///
/// Clones share the stream. The native stream lives until the last clone,
/// completion and recorded buffer use referring to it are gone.
///
/// `Stream` is `Send` and `Sync`: submissions are serialized by the
/// stream's submission lock.
#[derive(Clone)]
pub struct Stream {
    pub(crate) inner: Arc<StreamInner>,
}

impl std::fmt::Debug for Stream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Stream")
            .field("device", &self.inner.device.ordinal())
            .field("id", &self.inner.id)
            .field("tail", &self.inner.tail())
            .finish()
    }
}

impl Stream {
    /// Creates a stream with `hipStreamNonBlocking`.
    pub fn new(device: &Device) -> Result<Self> {
        let hip = device.activate()?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: valid out-pointer and flag.
        hip_check(
            unsafe { hip.hipStreamCreateWithFlags(&mut raw, sys::hipStreamNonBlocking) },
            "hipStreamCreateWithFlags",
        )?;
        Ok(Self {
            inner: Arc::new(StreamInner {
                device: device.clone(),
                raw,
                id: NEXT_STREAM_ID.fetch_add(1, Ordering::Relaxed),
                tail: Mutex::new(0),
                timeline: Mutex::new(Watermark::default()),
                completed: AtomicU64::new(0),
                failed_from: AtomicU64::new(u64::MAX),
                ordered: Mutex::new(SmallList::Empty),
                progress: Mutex::new(VecDeque::new()),
                blas: OnceLock::new(),
            }),
        })
    }

    pub fn device(&self) -> &Device {
        &self.inner.device
    }

    /// A completion for all work submitted so far.
    pub fn completion(&self) -> Completion {
        Completion::point(Arc::clone(&self.inner), self.inner.tail())
    }

    /// Makes later work on this stream wait on the device for every
    /// submission `completion` covers, without blocking the host. The
    /// submissions may belong to other streams of this or, through peer
    /// access, other devices.
    pub fn wait(&self, completion: &Completion) -> Result<()> {
        for (producer, seq) in completion.points() {
            self.inner.order_after(producer, *seq)?;
        }
        Ok(())
    }

    /// Blocks until all work submitted so far completes.
    pub fn synchronize(&self) -> Result<()> {
        crate::profiling::record(|s| s.synchronizations += 1);
        self.completion().wait()
    }

    /// Whether all submitted work has completed, without blocking.
    pub fn is_idle(&self) -> Result<bool> {
        self.completion().is_complete()
    }

    /// Submissions (kernel launches, copies and fills) enqueued on this
    /// stream so far, including failed ones; waits on other streams are not
    /// counted. The difference across a piece of host code counts the device
    /// operations it enqueued.
    pub fn submissions(&self) -> u64 {
        self.inner.tail()
    }

    /// Recorded events this stream currently has in flight.
    pub fn pending_events(&self) -> usize {
        self.inner.pending_events()
    }
}
