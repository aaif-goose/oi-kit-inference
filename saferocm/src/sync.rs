//! Locking shared by the crate's host-side state.

use std::sync::{Mutex, MutexGuard};

/// Locks `mutex`, also when another thread panicked while holding it: every
/// piece of state behind these locks stays consistent between statements, so
/// a poisoned lock is used as it is.
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poison| poison.into_inner())
}
