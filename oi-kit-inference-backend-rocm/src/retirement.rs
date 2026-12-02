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
//! reclamation and session refresh. An owner whose work failed is kept for
//! the life of the thread, as `saferocm` quarantines the work's buffers.

use std::cell::RefCell;

/// An owner released once `poll` reports that it may be.
pub(crate) trait Pending {
    /// Releases what may be released; `true` once nothing is left.
    fn poll(&mut self) -> bool;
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
}

thread_local! {
    static RETIRED: RefCell<Vec<Box<dyn Pending>>> = const { RefCell::new(Vec::new()) };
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
/// teardown, after the list itself was destroyed, `pending` is released at
/// once, as the list's destruction releases every owner it still held:
/// device buffers stay valid regardless, as `saferocm` defers their frees.
pub(crate) fn retire(pending: Box<dyn Pending>) {
    let mut pending = Some(pending);
    let _ = RETIRED.try_with(|retired| {
        if let Ok(mut retired) = retired.try_borrow_mut() {
            retired.extend(pending.take());
        }
    });
    drop(pending);
}

/// Releases every owner of this thread that may be released, including
/// owners retired by releasing others. Never waits.
pub(crate) fn reclaim() {
    loop {
        // Releasing an owner may retire further owners, so the list is
        // taken out while it is polled.
        let Ok(mut pending) =
            RETIRED.try_with(|retired| std::mem::take(&mut *retired.borrow_mut()))
        else {
            return;
        };
        let before = pending.len();
        pending.retain_mut(|owner| !owner.poll());
        let released = before - pending.len();
        let Ok(retired_meanwhile) = RETIRED.try_with(|retired| {
            let mut retired = retired.borrow_mut();
            let added = retired.len();
            pending.append(&mut retired);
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
        .try_with(|retired| retired.borrow().len())
        .unwrap_or(0)
}
