//! Optional accounting of payload copies requested from native cache storage.
//! Measurement covers the issuing thread, independently of pager registration and
//! the lifetime of the resulting allocation.

use crate::performance::{add, phase, record, Phase};

#[cfg(feature = "cache-copy-profiling")]
use std::cell::RefCell;

#[cfg(feature = "cache-copy-profiling")]
thread_local! {
    static COPIES: RefCell<Option<CachePayloadTraffic>> = const { RefCell::new(None) };
}

/// Native copy and sequence-packing requests observed during one operation.
#[cfg(feature = "cache-copy-profiling")]
#[derive(Debug, Default)]
pub struct CachePayloadTraffic {
    /// Logical byte sizes of independent copies and compacted slices.
    pub copies: Vec<u64>,
    /// Logical result sizes of explicit sequence concatenations.
    pub packed: Vec<u64>,
    /// Result bytes of K/V dtype conversions issued by the attention operator.
    pub conversions: Vec<u64>,
    /// Scoped native read completions issued on this thread.
    pub read_completions: usize,
}

/// Records a K/V conversion where its native dtype actually changes.
#[inline]
pub fn record_conversion(bytes: impl FnOnce() -> u64) {
    let bytes = std::cell::LazyCell::new(bytes);
    let _phase = phase(Phase::Cache);
    record(|c| add(&mut c.cache_conversion_bytes, *bytes));
    #[cfg(feature = "cache-copy-profiling")]
    COPIES.with_borrow_mut(|traffic| {
        if let Some(traffic) = traffic {
            traffic.conversions.push(*bytes);
        }
    });
}

/// Counts a queue-specific native read completion.
#[inline]
pub fn record_read_completion() {
    let _phase = phase(Phase::Cache);
    record(|c| add(&mut c.cache_read_completions, 1));
    #[cfg(feature = "cache-copy-profiling")]
    COPIES.with_borrow_mut(|traffic| {
        if let Some(traffic) = traffic {
            traffic.read_completions += 1;
        }
    });
}

/// Records an explicit sequence concatenation at its native boundary.
#[inline]
pub fn record_pack(bytes: impl FnOnce() -> u64) {
    let bytes = std::cell::LazyCell::new(bytes);
    let _phase = phase(Phase::Cache);
    record(|c| add(&mut c.cache_pack_bytes, *bytes));
    #[cfg(feature = "cache-copy-profiling")]
    COPIES.with_borrow_mut(|traffic| {
        if let Some(traffic) = traffic {
            traffic.packed.push(*bytes);
        }
    });
}

/// Records the logical size of one native copy at submission, including temporary copies.
#[inline]
pub fn record_copy(bytes: impl FnOnce() -> u64) {
    let bytes = std::cell::LazyCell::new(bytes);
    let _phase = phase(Phase::Cache);
    record(|c| add(&mut c.cache_copy_bytes, *bytes));
    #[cfg(feature = "cache-copy-profiling")]
    COPIES.with_borrow_mut(|copies| {
        if let Some(copies) = copies {
            copies.copies.push(*bytes);
        }
    });
}

/// Runs an operation and returns the sizes of all native cache copies it issued.
#[cfg(feature = "cache-copy-profiling")]
pub fn measure<R>(operation: impl FnOnce() -> R) -> (R, Vec<u64>) {
    let (result, traffic) = measure_traffic(operation);
    (result, traffic.copies)
}

/// Measures copies and explicit sequence packing independently on the issuing thread.
#[cfg(feature = "cache-copy-profiling")]
pub fn measure_traffic<R>(operation: impl FnOnce() -> R) -> (R, CachePayloadTraffic) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            COPIES.take();
        }
    }
    COPIES.with_borrow_mut(|copies| {
        assert!(copies.is_none(), "cache copy measurements cannot nest");
        *copies = Some(CachePayloadTraffic::default());
    });
    let _reset = Reset;
    let result = operation();
    (
        result,
        COPIES.take().expect("active cache copy measurement"),
    )
}

#[cfg(feature = "cache-copy-profiling")]
thread_local! {
    static WORKSPACE: std::cell::Cell<Option<(u64,u64)>> = const { std::cell::Cell::new(None) };
}

/// Records actual source pool admission and release independently of executor telemetry.
#[inline]
pub fn source_workspace(_bytes: u64, _acquire: bool) {
    #[cfg(feature = "cache-copy-profiling")]
    if let Some((live, peak)) = WORKSPACE.get() {
        let live = if _acquire {
            live + _bytes
        } else {
            live - _bytes
        };
        WORKSPACE.set(Some((live, peak.max(live))));
    }
}

/// Measures the high-water mark of source pool reservations made inside this scope.
#[cfg(feature = "cache-copy-profiling")]
pub fn measure_source_workspace<R>(operation: impl FnOnce() -> R) -> (R, u64) {
    assert!(WORKSPACE.replace(Some((0, 0))).is_none());
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            WORKSPACE.set(None);
        }
    }
    let _reset = Reset;
    let result = operation();
    let (live, peak) = WORKSPACE.get().unwrap();
    assert_eq!(live, 0, "source workspace remains live");
    (result, peak)
}
