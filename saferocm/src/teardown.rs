//! Releases during process exit.
//!
//! The HIP runtime tears itself down in its exit handlers (static
//! destructors of `libamdhip64` destroy queues, events and memory pools).
//! A thread that is still running at that point, such as a detached worker
//! dropping the last handle to a buffer, would then call into a runtime that
//! is being destroyed: `hipHostFree` or `hipEventQuery` racing with the
//! teardown corrupts the heap or faults.
//!
//! Every release path (frees, event and stream destruction, module unload,
//! library handles) therefore runs under [`open`]. An exit handler,
//! registered once the HIP library is loaded so that it runs before the
//! runtime's own handlers, closes the gate after releases in progress have
//! finished, or after [`CLOSE_DEADLINE`]. Native queries, frees and
//! allocations reached from ordinary operations (allocator polls, staging,
//! event queries and waits) take the same gate. From then on releases are
//! skipped and queries report pending work: the process is ending, so
//! the operating system reclaims the memory and the runtime's handlers
//! destroy its objects. Nothing is skipped while the process runs.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Once;

/// Releases in progress, with [`CLOSED`] set once the process exits.
static STATE: AtomicUsize = AtomicUsize::new(0);
const CLOSED: usize = 1 << (usize::BITS - 1);
static REGISTERED: Once = Once::new();

extern "C" {
    fn atexit(callback: extern "C" fn()) -> std::ffi::c_int;
}

/// How long the exit handler waits for releases in progress. A release
/// can block in the runtime behind a hung device; exit then proceeds
/// without it.
const CLOSE_DEADLINE: std::time::Duration = std::time::Duration::from_secs(10);

extern "C" fn close() {
    STATE.fetch_or(CLOSED, Ordering::AcqRel);
    let started = std::time::Instant::now();
    while STATE.load(Ordering::Acquire) != CLOSED {
        if started.elapsed() >= CLOSE_DEADLINE {
            eprintln!(
                "saferocm: {} ROCm release(s) still in progress after {} s at process exit; exiting without them",
                STATE.load(Ordering::Acquire) & !CLOSED,
                CLOSE_DEADLINE.as_secs()
            );
            return;
        }
        std::thread::sleep(std::time::Duration::from_micros(100));
    }
}

/// Registers the exit handler that closes the gate. Called after the HIP
/// library is loaded (exit handlers run in reverse order of registration).
pub(crate) fn register() {
    REGISTERED.call_once(|| {
        // SAFETY: `close` is a plain `extern "C"` function without
        // arguments, valid for the whole process.
        unsafe {
            atexit(close);
        }
    });
}

/// A release in progress; the exit handler waits until none is.
pub(crate) struct Open(());

impl Drop for Open {
    fn drop(&mut self) {
        STATE.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Whether the process is exiting.
pub(crate) fn closed() -> bool {
    STATE.load(Ordering::Acquire) & CLOSED != 0
}

/// A guard to hold while releasing a runtime resource, or `None` once the
/// process is exiting and the release must be skipped. Guards nest.
pub(crate) fn open() -> Option<Open> {
    let mut state = STATE.load(Ordering::Acquire);
    loop {
        if state & CLOSED != 0 {
            return None;
        }
        match STATE.compare_exchange_weak(state, state + 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return Some(Open(())),
            Err(current) => state = current,
        }
    }
}
