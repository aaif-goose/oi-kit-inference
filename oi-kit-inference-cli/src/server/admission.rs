use oi_kit_inference::api::{MemoryAdmissionCapacity, MemoryBytes, MemoryDomain};
use std::{
    collections::BTreeMap,
    sync::{Condvar, Mutex},
    time::{Duration, Instant},
};

/// One server's reservations, keyed by worker. All updates are atomic across
/// physical pools. Native work and HTTP delivery run outside the ledger lock.
pub(super) struct Admission {
    capacity: MemoryAdmissionCapacity,
    limit: Option<u64>,
    reserve: u64,
    state: Mutex<State>,
    retired: Condvar,
}

#[derive(Default)]
struct State {
    workers: BTreeMap<usize, Claim>,
    pressure: u64,
    fenced: bool,
}

struct Claim {
    demand: Demand,
    idle: bool,
}

#[derive(Clone, Default)]
pub(super) struct Demand {
    bytes: BTreeMap<MemoryDomain, u64>,
    incomplete: bool,
}

impl Demand {
    pub(super) fn incomplete(mut self) -> Self {
        self.incomplete = true;
        self
    }

    fn max_with(&self, mut other: Self) -> Self {
        for (domain, &bytes) in &self.bytes {
            let maximum = other.bytes.entry(domain.clone()).or_default();
            *maximum = (*maximum).max(bytes);
        }
        other.incomplete |= self.incomplete;
        other
    }
}

#[derive(Debug)]
pub(super) enum AdmissionError {
    TooLarge,
    Busy,
    Unknown,
    Fenced,
}

impl std::fmt::Display for AdmissionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::TooLarge => "request is larger than the server's memory budget",
            Self::Busy => "there is not enough memory budget available for another request",
            Self::Unknown => "the selected execution has no complete forecast for the explicit server memory budget",
            Self::Fenced => "the inference server could not establish native settlement",
        })
    }
}

impl Admission {
    pub(super) fn new(capacity: MemoryAdmissionCapacity, limit: Option<u64>, reserve: u64) -> Self {
        Self {
            capacity,
            limit,
            reserve,
            state: Mutex::default(),
            retired: Condvar::new(),
        }
    }

    pub(super) fn backend_overhead_override(&self) -> Option<MemoryBytes> {
        self.capacity.backend_overhead_override()
    }

    pub(super) fn capacity(&self) -> &MemoryAdmissionCapacity {
        &self.capacity
    }

    pub(super) fn demand<'a>(
        &self,
        peaks: impl IntoIterator<Item = (&'a MemoryDomain, &'a MemoryBytes)>,
    ) -> Demand {
        let mut bytes = BTreeMap::<_, u64>::new();
        let mut incomplete = false;
        for (domain, peak) in peaks {
            let domain = self.capacity.domain(domain);
            let sum = bytes.entry(domain).or_default();
            incomplete |= peak.upper_bytes.is_none();
            *sum = sum.saturating_add(peak.upper_bytes.unwrap_or(peak.lower_bytes));
        }
        incomplete |= bytes.is_empty();
        Demand { bytes, incomplete }
    }

    pub(super) fn prompt_cache(&self, mut demand: Demand, bytes: u64, speculative: bool) -> Demand {
        if bytes != 0 {
            if speculative {
                for total in demand.bytes.values_mut() {
                    *total = total.saturating_add(bytes);
                }
            } else {
                let total = demand
                    .bytes
                    .entry(self.capacity.domain(&MemoryDomain::Host))
                    .or_default();
                *total = total.saturating_add(bytes);
            }
        }
        demand
    }

    fn limit(&self, domain: &MemoryDomain) -> Option<u64> {
        match (self.capacity.available(domain), self.limit) {
            (Some(available), Some(limit)) => Some(available.min(limit)),
            (observed, explicit) => observed.or(explicit),
        }
        .map(|bytes| {
            bytes
                .saturating_sub(self.reserve)
                .saturating_sub(self.capacity.shared_allocator_bytes(domain))
        })
    }

    fn checked(&self, mut demand: Demand) -> Result<Demand, AdmissionError> {
        for (domain, &bytes) in &demand.bytes {
            if bytes == 0 {
                continue;
            }
            match self.limit(domain) {
                Some(limit) if bytes > limit => return Err(AdmissionError::TooLarge),
                None => demand.incomplete = true,
                _ => {}
            }
        }
        if demand.incomplete && self.limit.is_some() {
            return Err(AdmissionError::Unknown);
        }
        Ok(demand)
    }

    fn replace(&self, worker: usize, demand: Demand) -> Result<(), AdmissionError> {
        let demand = self.checked(demand)?;
        let mut state = self.state.lock().expect("server memory ledger");
        let deadline = Instant::now() + Duration::from_secs(1);
        let mut requested_eviction = false;
        loop {
            if state.fenced {
                return Err(AdmissionError::Fenced);
            }
            let mut other = state.workers.iter().filter(|(id, _)| **id != worker);
            let busy = other
                .clone()
                .any(|(_, claim)| claim.demand.incomplete || demand.incomplete)
                || demand.bytes.iter().any(|(domain, bytes)| {
                    let Some(limit) = self.limit(domain) else {
                        return false;
                    };
                    other
                        .clone()
                        .filter_map(|(_, claim)| claim.demand.bytes.get(domain))
                        .try_fold(*bytes, |total, charge| total.checked_add(*charge))
                        .is_none_or(|total| total > limit)
                });
            if !busy {
                state.workers.insert(
                    worker,
                    Claim {
                        demand,
                        idle: false,
                    },
                );
                return Ok(());
            }
            let Some(wait) = deadline.checked_duration_since(Instant::now()) else {
                return Err(AdmissionError::Busy);
            };
            // Idle leases can be evicted. Active computations never wait on
            // each other while holding their own model reservations.
            if !other.any(|(_, claim)| claim.idle) {
                return Err(AdmissionError::Busy);
            }
            if !requested_eviction {
                state.pressure = state.pressure.wrapping_add(1);
                requested_eviction = true;
            }
            let (next, _) = self
                .retired
                .wait_timeout(state, wait)
                .expect("server memory ledger");
            state = next;
        }
    }

    pub(super) fn load(
        &self,
        worker: usize,
        loading: Demand,
        idle: Demand,
    ) -> Result<ResidentLease<'_>, AdmissionError> {
        let idle = self.checked(idle)?;
        self.replace(worker, idle.max_with(loading))?;
        Ok(ResidentLease {
            admission: self,
            worker,
            idle,
            settled: false,
        })
    }

    pub(super) fn pressure(&self) -> u64 {
        self.state.lock().expect("server memory ledger").pressure
    }
}

/// The model is dropped before this lease. A failed or abandoned native
/// operation leaves its charge in place and fences new admissions.
pub(super) struct ResidentLease<'a> {
    admission: &'a Admission,
    worker: usize,
    idle: Demand,
    settled: bool,
}

impl<'server> ResidentLease<'server> {
    pub(super) fn settle(&mut self) {
        self.admission
            .state
            .lock()
            .expect("server memory ledger")
            .workers
            .insert(
                self.worker,
                Claim {
                    demand: self.idle.clone(),
                    idle: false,
                },
            );
        self.settled = true;
    }

    pub(super) fn set_idle(&self, idle: bool) {
        self.admission
            .state
            .lock()
            .expect("server memory ledger")
            .workers
            .get_mut(&self.worker)
            .expect("live resident lease")
            .idle = idle;
        self.admission.retired.notify_all();
    }

    pub(super) fn is_settled(&self) -> bool {
        self.settled
    }

    pub(super) fn request(
        &mut self,
        peak: Demand,
    ) -> Result<RequestLease<'_, 'server>, AdmissionError> {
        self.admission
            .replace(self.worker, self.idle.max_with(peak))?;
        self.settled = false;
        Ok(RequestLease(self))
    }
}

impl Drop for ResidentLease<'_> {
    fn drop(&mut self) {
        let mut state = self.admission.state.lock().expect("server memory ledger");
        if self.settled {
            state.workers.remove(&self.worker);
        } else {
            state.fenced = true;
        }
        self.admission.retired.notify_all();
    }
}

pub(super) struct RequestLease<'request, 'server>(&'request mut ResidentLease<'server>);

impl RequestLease<'_, '_> {
    pub(super) fn settle(self) {
        self.0.settle();
    }
}
