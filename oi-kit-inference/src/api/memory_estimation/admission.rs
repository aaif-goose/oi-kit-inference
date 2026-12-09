use super::*;
use oi_kit_inference_core::{HardwareDeviceKind, HardwareMemorySemantics, HardwareProfile};
use std::collections::BTreeMap;

/// Shared physical pools and their available headroom before the application
/// installs models. Availability can change independently of application leases.
#[derive(Debug)]
pub struct MemoryAdmissionCapacity {
    unified: bool,
    available: BTreeMap<MemoryDomain, u64>,
    shared_allocator_bytes: Option<u64>,
}

impl MemoryAdmissionCapacity {
    /// Projects backend hardware facts onto the same physical pools as forecasts.
    pub fn from_hardware(hardware: &HardwareProfile) -> Self {
        let unified = hardware.physical_memory_semantics == HardwareMemorySemantics::Unified;
        let mut available = BTreeMap::new();
        if let Some(bytes) = hardware.available_memory_bytes.value() {
            let host = if unified {
                MemoryDomain::Unified
            } else {
                MemoryDomain::Host
            };
            available.insert(host, *bytes);
        }
        if hardware.physical_memory_semantics == HardwareMemorySemantics::SeparateTiers {
            for backend in hardware.backends.iter().filter(|backend| backend.available) {
                for device in backend
                    .devices
                    .iter()
                    .filter(|device| device.kind != HardwareDeviceKind::Cpu)
                {
                    if let Some(bytes) = device.available_memory_bytes.value() {
                        available.insert(
                            MemoryDomain::Device(format!("{}/{}", backend.backend, device.id)),
                            *bytes,
                        );
                    }
                }
            }
        }
        Self {
            unified,
            available,
            shared_allocator_bytes: None,
        }
    }

    /// Includes a known shared allocator cache as a single application charge.
    /// Call after configuring allocator policy and before loading model replicas.
    pub fn for_backend(
        hardware: &HardwareProfile,
        backend: &impl crate::api::BackendInspection,
    ) -> Result<Self, oi_kit_inference_core::BackendFailure> {
        let mut capacity = Self::from_hardware(hardware);
        if capacity.unified && backend.shares_unified_allocator_cache() {
            capacity.shared_allocator_bytes =
                backend.allocator_observation()?.and_then(|observation| {
                    Some(
                        observation
                            .cache_policy?
                            .limit_bytes
                            .max(observation.telemetry.cache_bytes?),
                    )
                });
        }
        Ok(capacity)
    }

    /// The allocator cache allowance reserved once outside per-model forecasts.
    pub fn shared_allocator_bytes(&self, domain: &MemoryDomain) -> u64 {
        if *domain == MemoryDomain::Unified {
            self.shared_allocator_bytes.unwrap_or(0)
        } else {
            0
        }
    }

    /// Overhead to apply to cold and loaded forecasts when the allocator cache
    /// is already charged by the scheduler. Per-execution driver costs remain.
    pub fn backend_overhead_override(&self) -> Option<MemoryBytes> {
        self.shared_allocator_bytes
            .map(|_| crate::api::ForecastCalibration::default().allocator_overhead(0, 0))
    }

    /// Canonicalizes a forecast's host or execution-device pool for this backend.
    /// Cold forecasts may use an unqualified device label, while loaded reports
    /// retain a backend-qualified device identity.
    pub fn domain(&self, domain: &MemoryDomain) -> MemoryDomain {
        match domain {
            MemoryDomain::Host if self.unified => MemoryDomain::Unified,
            MemoryDomain::Device(label) if !label.contains('/') => {
                let mut candidates = self.available.keys().filter(|key| {
                    matches!(key, MemoryDomain::Device(name) if name.split_once('/').is_some_and(|(_, device)| device == label))
                });
                match (candidates.next(), candidates.next()) {
                    (Some(key), None) => key.clone(),
                    _ => domain.clone(),
                }
            }
            _ => domain.clone(),
        }
    }

    /// Physical headroom observed before model loading.
    pub fn available(&self, domain: &MemoryDomain) -> Option<u64> {
        self.available.get(domain).copied()
    }
}

/// Cold estimates for one model replica in a physical memory pool.
#[derive(Debug, Clone)]
pub struct ModelResidencyAdmission {
    /// Physical pool charged while loading or keeping the replica warm.
    pub domain: MemoryDomain,
    /// Peak while preparing and materializing the selected target.
    pub loading: MemoryBytes,
    /// Conservative allowance while the selected target is idle.
    pub idle: MemoryBytes,
}

/// Estimates loading and idle memory for a selected target. A separate drafter
/// requires its own cold load forecast. Idle memory allows optional parameter
/// conversions to reach their configured limit and includes initial state.
pub fn forecast_model_residency_for_admission(
    inspection: &ModelInspectionOutcome,
    options: &GenerationMemoryOptions,
) -> Result<Vec<ModelResidencyAdmission>, CapabilityError> {
    let mut options = options.clone();
    options.input = oi_kit_inference_core::InputTokenCount::text(1);
    options.max_output_tokens = Some(1);
    options.prefill_chunk_tokens = 1;
    let selected = inspection.selected().ok_or_else(|| {
        CapabilityError::Observation("memory admission requires a selected model".into())
    })?;
    let mut request = inspected_generation_memory_request_for_target(
        inspection,
        &options,
        selected.preparation().prediction_realization().is_some(),
    )?;
    // An idle text session holds no prepared prompt. The minimum text horizon
    // models its initial fixed state without including unprovided media.
    for domain in &mut request.domains {
        domain.retained_input = MemoryBytes::exact(0);
    }
    oi_kit_inference_runtime::memory_forecast::ForecastCalibration::default()
        .apply(&mut request)?;
    let estimate = estimate_generation_memory(&request)?;
    let conversions = retention_growth(&request)?;
    estimate
        .domains
        .into_iter()
        .zip(request.domains)
        .map(|(estimate, plan)| {
            let loading = estimate
                .phases
                .into_iter()
                .find(|phase| phase.phase == MemoryPhase::Loading)
                .expect("generation estimator reports loading separately")
                .total;
            let mut idle = estimate.generation_peak;
            if !plan.executions.is_empty() {
                idle = idle.add(&conversions)?;
            }
            Ok(ModelResidencyAdmission {
                domain: estimate.domain,
                loading,
                idle,
            })
        })
        .collect()
}

/// Total per-request generation demand by pool, including potential retention
/// growth and the runtime's discretionary unified-memory prefill allowance.
///
/// The generation forecast already includes resident weights and current
/// conversion claims. Conservative additional allowances cover conversions that
/// remain live across later phases and optional prefill workspace that can be
/// admitted from headroom at invocation time.
pub fn forecast_request_memory_for_admission(
    forecast: &crate::api::GenerationForecast,
) -> Result<Vec<(MemoryDomain, MemoryBytes)>, CapabilityError> {
    let draft = forecast
        .speculative
        .as_ref()
        .and_then(|plan| plan.draft.as_ref());
    let mut requests = Vec::from([&forecast.request]);
    requests.extend(draft);
    forecast.estimate.domains.iter().map(|pool| {
        let mut peak = pool.generation_peak.clone();
        for request in &requests {
            if request.domains.iter().any(|plan| plan.domain == pool.domain && !plan.executions.is_empty()) {
                peak = peak.add(&retention_growth(request)?)?;
                if pool.domain == MemoryDomain::Unified {
                    peak = peak.add(&MemoryBytes::estimated(
                        0,
                        oi_kit_inference_runtime::prefill_workspace::MAX_EXTRA_PREFILL_WORKSPACE_BYTES,
                        "optional unified-memory prefill workspace allowance",
                    ))?;
                }
            }
        }
        Ok((pool.domain.clone(), peak))
    }).collect()
}

fn retention_growth(request: &GenerationMemoryRequest) -> Result<MemoryBytes, CapabilityError> {
    request.parameter_conversion_retention.as_ref().map_or_else(
        || Ok(MemoryBytes::exact(0)),
        |retention| {
            retention
                .groups
                .iter()
                .try_fold(MemoryBytes::exact(0), |total, group| {
                    total.add(&group.additional_admission_payload)
                })
        },
    )
}
