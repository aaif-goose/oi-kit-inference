//! Admission of additional activation workspace for one prefill.

use std::cell::Cell;

use oi_kit_inference_core::{backend::PrefillWorkspace, capability::MemoryDomain};

// Leave headroom for the rest of the decoder, other processes and changes
// since observation. A long prompt cannot claim the whole physical pool.
/// Maximum discretionary workspace one prefill may admit from headroom.
pub const MAX_EXTRA_PREFILL_WORKSPACE_BYTES: u64 = 512 << 20;

/// Reusable allowance for the extra workspace of an active prefill.
#[derive(Default)]
pub struct PrefillWorkspaceGrant {
    domain: std::cell::OnceCell<MemoryDomain>,
    requested: Cell<u64>,
    held: Cell<u64>,
}

impl PrefillWorkspace for PrefillWorkspaceGrant {
    fn reserve_extra(
        &self,
        domain: &MemoryDomain,
        requested: u64,
        headroom: &dyn Fn() -> Option<u64>,
    ) -> u64 {
        if self.domain.get_or_init(|| domain.clone()) != domain {
            return 0;
        }
        if requested > self.requested.get() {
            self.requested.set(requested);
            let limit = (headroom().unwrap_or(0) / 32).min(MAX_EXTRA_PREFILL_WORKSPACE_BYTES);
            self.held.set(self.held.get().max(requested.min(limit)));
        }
        self.held.get().min(requested)
    }
}
