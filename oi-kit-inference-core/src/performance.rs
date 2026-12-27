//! Optional execution measurements on the calling thread.
//!
//! The recorder observes existing operations. It never submits, polls or waits.
//! A counter covers only the instrumented call sites. In particular library
//! calls can dispatch an unknown number of kernels, and elapsed time inside a
//! wait includes driver overhead. Missing counters serialize as null.

use serde::{Deserialize, Serialize};
use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    marker::PhantomData,
    rc::Rc,
    time::Instant,
};

/// Attribution at the point work is issued or observed. Device execution may
/// overlap a later phase or run on another thread.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    /// Prompt ingestion and final prefill.
    Prefill,
    /// Cached forward.
    Decode,
    /// Score processing, selection and token exchange.
    Sampling,
    /// Cache storage operations.
    Cache,
    /// Iterative generation and speculation.
    Refinement,
    /// Completion observation and result access.
    Completion,
    /// Work outside an attributed scope.
    #[default]
    Other,
}

/// Measurements at instrumented sites in one phase. Counts saturate.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Counters {
    /// Portable forward invocations, independent of how they are realized.
    pub forwards: u64,
    /// Explicit backend implementation choices, including ordinary fallbacks.
    pub implementations: BTreeMap<String, u64>,
    /// Direct native kernel launches.
    pub kernel_launches: Option<u64>,
    /// Native library operations whose internal dispatches are opaque.
    pub library_calls: Option<u64>,
    /// Native submissions, e.g. command buffer commits.
    pub submissions: Option<u64>,
    /// Lazy evaluation requests. A request can reuse evaluated values.
    pub evaluations: Option<u64>,
    /// Explicit native synchronization calls.
    pub synchronizations: Option<u64>,
    /// Completion wait calls, including already completed work.
    pub completion_waits: Option<u64>,
    /// Elapsed wall time inside instrumented waits, including driver overhead.
    pub wait_ns: Option<u64>,
    /// Elapsed wait time where work was known to be outstanding on entry.
    pub pending_wait_ns: Option<u64>,
    /// Explicit host-to-device transfers.
    pub host_to_device: Option<u64>,
    /// Bytes in explicit host-to-device transfers.
    pub host_to_device_bytes: Option<u64>,
    /// Explicit device-to-host transfers.
    pub device_to_host: Option<u64>,
    /// Bytes in explicit device-to-host transfers.
    pub device_to_host_bytes: Option<u64>,
    /// Logical host reads, including shared memory.
    pub readbacks: Option<u64>,
    /// Requested payload of logical host reads.
    pub readback_bytes: Option<u64>,
    /// Logical payload requested from independent cache copies.
    pub cache_copy_bytes: Option<u64>,
    /// Logical result bytes of explicit cache concatenations.
    pub cache_pack_bytes: Option<u64>,
    /// Logical result bytes of K/V dtype changes.
    pub cache_conversion_bytes: Option<u64>,
    /// Queue-specific cache read completions issued.
    pub cache_read_completions: Option<u64>,
    /// Native allocation calls.
    pub allocations: Option<u64>,
    /// Bytes requested by native allocation calls.
    pub allocated_bytes: Option<u64>,
    /// Maximum simultaneously live tracked scratch storage.
    pub peak_scratch_bytes: Option<u64>,
}

/// Counts grouped by the phase on the submitting thread.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PerformanceReport {
    /// Phases with observations.
    pub phases: BTreeMap<Phase, Counters>,
}

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static PHASE: Cell<Phase> = const { Cell::new(Phase::Other) };
    static REPORT: RefCell<PerformanceReport> = const {
        RefCell::new(PerformanceReport { phases: BTreeMap::new() })
    };
}

/// Exclusive measurement interval on this thread. Dropping the recorder
/// without finishing discards the measurements, including during unwinding.
#[must_use]
pub struct Recorder(PhantomData<Rc<()>>);

impl Recorder {
    /// Starts recording, or returns None if the caller already has a recorder.
    pub fn start() -> Option<Self> {
        (!ACTIVE.replace(true)).then(|| Self(PhantomData))
    }

    /// Ends the interval without requesting device completion.
    pub fn finish(self) -> PerformanceReport {
        REPORT.take()
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        ACTIVE.set(false);
        REPORT.take();
    }
}

/// Whether instrumentation should collect native observations on this thread.
#[inline]
pub fn enabled() -> bool {
    ACTIVE.get()
}

/// Updates the active phase. The callback must only update counters.
#[inline]
pub fn record(f: impl FnOnce(&mut Counters)) {
    if enabled() {
        REPORT.with_borrow_mut(|r| f(r.phases.entry(PHASE.get()).or_default()));
    }
}

/// Adds an observed count, distinguishing an observed zero from unavailable.
pub fn add(counter: &mut Option<u64>, value: u64) {
    *counter = Some(counter.unwrap_or_default().saturating_add(value));
}

/// Records a high water mark.
pub fn peak(counter: &mut Option<u64>, value: u64) {
    *counter = Some(counter.unwrap_or_default().max(value));
}

/// Records a named mechanism choice. Names are static to bound cardinality.
#[inline]
pub fn implementation(name: &'static str) {
    record(|c| {
        let count = match c.implementations.get_mut(name) {
            Some(count) => count,
            None => c.implementations.entry(name.to_owned()).or_default(),
        };
        *count = count.saturating_add(1);
    });
}

/// Restores the parent phase on drop.
#[must_use]
pub struct PhaseScope(Option<Phase>, PhantomData<Rc<()>>);

/// Attributes observations for the lifetime of the returned guard.
#[inline]
pub fn phase(next: Phase) -> PhaseScope {
    PhaseScope(enabled().then(|| PHASE.replace(next)), PhantomData)
}

impl Drop for PhaseScope {
    fn drop(&mut self) {
        if let Some(previous) = self.0 {
            PHASE.set(previous);
        }
    }
}

/// Elapsed time in an existing native wait.
#[must_use]
pub struct WaitTimer(Option<Instant>, PhantomData<Rc<()>>);

/// Starts a wall clock timer only when recording is enabled.
#[inline]
pub fn time_wait() -> WaitTimer {
    WaitTimer(enabled().then(Instant::now), PhantomData)
}

impl Drop for WaitTimer {
    fn drop(&mut self) {
        if let Some(start) = self.0 {
            let ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
            record(|c| add(&mut c.wait_ns, ns));
        }
    }
}
