//! Values kept alive until device work completes.
//!
//! A cache copy scope whose settlement failed must keep its resources, an
//! arbitrary value that need not be `Send` and so cannot join the device's
//! deferred queue. It is kept in a list of the calling thread instead and
//! dropped by a later poll on that thread once the work is releasable,
//! which a failed completion never is. Values still listed when the thread
//! exits are dropped then; the device buffers they reference stay allocated
//! until their recorded uses complete either way.

use std::{any::Any, cell::RefCell};

thread_local! {
    static RETAINED: RefCell<Vec<(saferocm::Completion, Box<dyn Any>)>> =
        const { RefCell::new(Vec::new()) };
}

/// Keeps `value` until `completion` is releasable.
pub(crate) fn retain(completion: &saferocm::Completion, value: impl Any) {
    poll();
    RETAINED.with(|retained| {
        retained
            .borrow_mut()
            .push((completion.clone(), Box::new(value)));
    });
}

/// Drops the values whose completion is releasable. Never blocks.
pub(crate) fn poll() {
    let released: Vec<_> = RETAINED.with(|retained| {
        let mut retained = retained.borrow_mut();
        let (done, pending): (Vec<_>, Vec<_>) = retained.drain(..).partition(|(completion, _)| {
            completion.is_complete().unwrap_or(false) && completion.resources_releasable()
        });
        *retained = pending;
        done
    });
    drop(released);
}
