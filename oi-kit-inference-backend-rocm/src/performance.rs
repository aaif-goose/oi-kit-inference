//! Translate native host-thread measurements at existing submission, cache
//! and completion boundaries. Nested scopes exclude their work from the
//! enclosing scope. No event is recorded or polled for diagnostics.

use oi_kit_inference_core::performance::{self, add, peak, Phase, PhaseScope};

pub struct Profile {
    native: Option<saferocm::profiling::Scope>,
    _phase: Option<PhaseScope>,
}

impl Profile {
    pub(crate) fn begin() -> Self {
        Self {
            native: performance::enabled().then(saferocm::profiling::Scope::start),
            _phase: None,
        }
    }

    pub(crate) fn in_phase(phase: Phase) -> Self {
        let mut profile = Self::begin();
        profile._phase = Some(performance::phase(phase));
        profile
    }
}

impl Drop for Profile {
    fn drop(&mut self) {
        let Some(native) = &self.native else {
            return;
        };
        let stats = native.statistics();
        performance::record(|c| {
            add(&mut c.kernel_launches, stats.launches);
            add(&mut c.library_calls, stats.products);
            add(&mut c.submissions, stats.submissions);
            add(&mut c.synchronizations, stats.synchronizations);
            add(&mut c.completion_waits, stats.waits);
            add(&mut c.wait_ns, stats.wait_ns);
            add(&mut c.pending_wait_ns, stats.pending_wait_ns);
            add(&mut c.host_to_device, stats.uploads);
            add(&mut c.host_to_device_bytes, stats.uploaded_bytes);
            add(&mut c.device_to_host, stats.downloads);
            add(&mut c.device_to_host_bytes, stats.downloaded_bytes);
            add(&mut c.allocations, stats.allocations);
            add(&mut c.allocated_bytes, stats.allocated_bytes);
            if let Some(bytes) = stats.peak_scratch_bytes {
                peak(&mut c.peak_scratch_bytes, bytes);
            }
        });
    }
}
