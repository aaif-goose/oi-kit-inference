//! Host-side owners kept until the device work that uses them completes.
//!
//! Device buffers need none of this: `saferocm` frees a buffer only after
//! every recorded use completed. What is kept here are owners whose release
//! has host-side effects that must wait for completion: the resource root
//! of a text invocation, residency leases (releasing one unpins a copy in
//! the residency ledger), residency settlements (which publish a copy) and
//! the resources of a cache copy whose settlement failed. None of them may
//! go into `saferocm`'s per-device deferred queue: roots and settlement
//! tickets are not `Send`, copy resources need not be, and the queue
//! releases at any allocation, which may happen while the residency lock is
//! held, where unpinning or publishing would deadlock.
//!
//! Owners are kept in a list of the thread that retired them and released
//! by [`reclaim`] once their completion is releasable. `reclaim` runs only
//! at points that hold no residency lock: residency progress, unit
//! reclamation and session refresh. When the thread exits, the list waits
//! for the work of each owner it still holds and releases the owner once
//! that work completed. An owner whose work failed, or whose completion
//! cannot be established, is never released (quarantined, as `saferocm`
//! quarantines the work's buffers) and counted in [`quarantined_owners`].

use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};

/// An owner released once `poll` reports that it may be.
pub(crate) trait Pending {
    /// Releases what may be released; `true` once nothing is left.
    fn poll(&mut self) -> bool;

    /// Waits for the work the owner waits for, then releases what may be
    /// released; `true` once nothing is left. `false` when the work failed
    /// or its completion cannot be established.
    fn settle(&mut self) -> bool;
}

struct AfterCompletion<T> {
    completion: saferocm::Completion,
    value: Option<T>,
}

impl<T> Pending for AfterCompletion<T> {
    fn poll(&mut self) -> bool {
        if self.completion.resources_releasable() {
            self.value = None;
        }
        self.value.is_none()
    }

    fn settle(&mut self) -> bool {
        self.value.is_none() || (self.completion.wait().is_ok() && self.poll())
    }
}

/// The owners of one thread. Dropped when the thread exits, it settles the
/// owners it still holds (see [`release_at_exit`]).
struct Retired(Vec<Box<dyn Pending>>);

impl Drop for Retired {
    fn drop(&mut self) {
        for owner in std::mem::take(&mut self.0) {
            release_at_exit(owner);
        }
    }
}

thread_local! {
    static RETIRED: RefCell<Retired> = const { RefCell::new(Retired(Vec::new())) };
}

/// Owners never released because their work failed or its completion
/// could not be established when their thread exited.
static QUARANTINED: AtomicUsize = AtomicUsize::new(0);

/// Releases `owner` once its work completed, waiting for it, or keeps it
/// forever when that work failed or cannot be waited for.
fn release_at_exit(mut owner: Box<dyn Pending>) {
    if !owner.poll() && !owner.settle() {
        QUARANTINED.fetch_add(1, Ordering::Relaxed);
        std::mem::forget(owner);
    }
}

/// Keeps `value` until `completion` is releasable.
pub(crate) fn after<T: 'static>(completion: saferocm::Completion, value: T) {
    if completion.resources_releasable() {
        return;
    }
    defer(completion, value);
}

/// Keeps `value` until the first reclamation at which `completion` is
/// releasable, even when it already is.
pub(crate) fn defer<T: 'static>(completion: saferocm::Completion, value: T) {
    retire(Box::new(AfterCompletion {
        completion,
        value: Some(value),
    }));
}

/// Keeps `pending` until it reports that it is released. During thread
/// teardown, once the list itself is being destroyed, `pending` is settled
/// at once as the list settles the owners it held.
pub(crate) fn retire(pending: Box<dyn Pending>) {
    let mut pending = Some(pending);
    let _ = RETIRED.try_with(|retired| {
        if let Ok(mut retired) = retired.try_borrow_mut() {
            retired.0.extend(pending.take());
        }
    });
    if let Some(pending) = pending {
        release_at_exit(pending);
    }
}

/// Releases every owner of this thread that may be released, including
/// owners retired by releasing others. Never waits.
pub(crate) fn reclaim() {
    reclaim_owners();
    // Owners released above may have retired residency leases.
    crate::residency::reclaim_leases();
}

fn reclaim_owners() {
    loop {
        // Releasing an owner may retire further owners, so the list is
        // taken out while it is polled.
        let Ok(mut pending) =
            RETIRED.try_with(|retired| std::mem::take(&mut retired.borrow_mut().0))
        else {
            return;
        };
        let before = pending.len();
        pending.retain_mut(|owner| !owner.poll());
        let released = before - pending.len();
        let Ok(retired_meanwhile) = RETIRED.try_with(|retired| {
            let retired = &mut retired.borrow_mut().0;
            let added = retired.len();
            pending.append(retired);
            *retired = std::mem::take(&mut pending);
            added
        }) else {
            return;
        };
        if released == 0 || retired_meanwhile == 0 {
            return;
        }
    }
}

/// Host-side owners retired on this thread and not released yet: they
/// wait for device work to complete, or for the next reclamation.
pub fn retained_owners() -> usize {
    RETIRED
        .try_with(|retired| retired.borrow().0.len())
        .unwrap_or(0)
}

/// Host-side owners of exited threads kept forever because their device
/// work failed or its completion could not be established, in the whole
/// process.
pub fn quarantined_owners() -> usize {
    QUARANTINED.load(Ordering::Relaxed)
}
