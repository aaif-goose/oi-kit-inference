//! Optional counters at the native API boundary. A scope collects only calls
//! on the current thread. Nested scopes account for their own calls, so a
//! caller can attribute a cache copy separately from its enclosing forward.
//! Reading counters never polls events or waits for the device.

use std::{
    cell::{Cell, RefCell},
    marker::PhantomData,
    rc::Rc,
    time::Instant,
};

/// Totals for the current host scope, independent of GPU execution time.
#[derive(Clone, Copy, Debug, Default)]
pub struct Statistics {
    /// Successful hipModuleLaunchKernel calls.
    pub launches: u64,
    /// Successful hipBLASLt products. Their internal launches are opaque.
    pub products: u64,
    /// Stream operations assigned a timeline point, including failed enqueues.
    pub submissions: u64,
    /// Explicit stream or device synchronization requests.
    pub synchronizations: u64,
    /// Stream point waits, including points already known complete.
    pub waits: u64,
    /// Wall time in stream point waits.
    pub wait_ns: u64,
    /// Wall time from the first observed pending status to wait exit.
    pub pending_wait_ns: u64,
    /// Successful host-to-device copies.
    pub uploads: u64,
    /// Payload of those copies.
    pub uploaded_bytes: u64,
    /// Successful device-to-host copies.
    pub downloads: u64,
    /// Payload of those copies.
    pub downloaded_bytes: u64,
    /// Successful device buffer allocations, including reuse.
    pub allocations: u64,
    /// Requested sizes before size-class rounding.
    pub allocated_bytes: u64,
    /// Largest simultaneously held set of tracked workspace buffers
    /// (attention, reductions including projection candidates, and
    /// hipBLASLt). Excludes allocator padding.
    pub peak_scratch_bytes: Option<u64>,
}

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static STATS: RefCell<Statistics> = RefCell::new(Statistics::default());
}

/// A thread-local measurement interval. Drop scopes in reverse order of
/// creation. A scope never holds any native object.
#[must_use]
pub struct Scope {
    parent: Option<Statistics>,
    thread: PhantomData<Rc<()>>,
}

impl Scope {
    /// Start a new interval and pause the parent, if any.
    pub fn start() -> Self {
        let parent = ACTIVE.replace(true).then(|| STATS.take());
        Self {
            parent,
            thread: PhantomData,
        }
    }

    /// Take a snapshot before ending the current interval.
    pub fn statistics(&self) -> Statistics {
        STATS.with_borrow(|stats| *stats)
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        ACTIVE.set(self.parent.is_some());
        STATS.set(self.parent.take().unwrap_or_default());
    }
}

#[inline]
pub(crate) fn record(update: impl FnOnce(&mut Statistics)) {
    if ACTIVE.get() {
        STATS.with_borrow_mut(update);
    }
}

impl Statistics {
    pub(crate) fn scratch(&mut self, bytes: usize) {
        self.peak_scratch_bytes = Some(
            self.peak_scratch_bytes
                .unwrap_or_default()
                .max(bytes as u64),
        );
    }
}

pub(crate) struct Wait {
    start: Instant,
    pending: Option<Instant>,
}

impl Wait {
    #[inline]
    pub(crate) fn start() -> Option<Self> {
        ACTIVE.get().then(|| Self {
            start: Instant::now(),
            pending: None,
        })
    }

    #[inline]
    pub(crate) fn pending(timer: &mut Option<Self>) {
        if let Some(wait) = timer {
            wait.pending.get_or_insert_with(Instant::now);
        }
    }
}

impl Drop for Wait {
    fn drop(&mut self) {
        let end = Instant::now();
        let elapsed =
            |start| u64::try_from(end.duration_since(start).as_nanos()).unwrap_or(u64::MAX);
        record(|s| {
            s.waits += 1;
            s.wait_ns = s.wait_ns.saturating_add(elapsed(self.start));
            if let Some(start) = self.pending {
                s.pending_wait_ns = s.pending_wait_ns.saturating_add(elapsed(start));
            }
        });
    }
}
