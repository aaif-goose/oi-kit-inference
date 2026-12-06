//! Optional accounting of payload copies requested from native cache storage.
//! Measurement covers the issuing thread, independently of pager registration and
//! the lifetime of the resulting allocation.

#[cfg(feature = "cache-copy-profiling")]
use std::cell::RefCell;

#[cfg(feature = "cache-copy-profiling")]
thread_local! {
    static COPIES: RefCell<Option<Vec<u64>>> = const { RefCell::new(None) };
}

/// Records the logical size of one native copy at submission, including temporary copies.
#[inline]
pub fn record_copy(_bytes: impl FnOnce() -> u64) {
    #[cfg(feature = "cache-copy-profiling")]
    COPIES.with_borrow_mut(|copies| {
        if let Some(copies) = copies {
            copies.push(_bytes());
        }
    });
}

/// Runs an operation and returns the sizes of all native cache copies it issued.
#[cfg(feature = "cache-copy-profiling")]
pub fn measure<R>(operation: impl FnOnce() -> R) -> (R, Vec<u64>) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            COPIES.take();
        }
    }
    COPIES.with_borrow_mut(|copies| {
        assert!(copies.is_none(), "cache copy measurements cannot nest");
        *copies = Some(Vec::new());
    });
    let _reset = Reset;
    let result = operation();
    (
        result,
        COPIES.take().expect("active cache copy measurement"),
    )
}
