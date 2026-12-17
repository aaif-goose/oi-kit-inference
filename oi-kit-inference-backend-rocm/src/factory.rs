//! Native placement and resources for the portable execution-plan driver.

use std::{convert::Infallible, marker::PhantomData};

use oi_kit_inference_core::{
    automatic::{
        ColdPlanPlacement, DraftBindingResources, ExecutionPlanNativeFactory, ExternalDraftBinding,
        HardwareBackendProfile, HardwareDeviceKind, HardwareDeviceProfile,
    },
    eager_completion::EagerRetainedPayload,
    preparation::{BackendInspection, PlanMechanismFacts, ResidencyDiagnostics},
    AllocatorObservation, AutomaticPlanningError, BackendFailure, BackendFailureKind,
    BackendHardware, BackendId, DevicePlan, HardwareProfile, MediaFeatureAvailability, Observed,
};

use crate::error::runtime_failure;
use crate::{RocmContext, RocmPlacement, RocmPreparation, RocmSummationOrder};

/// Opens the exact configured ROCm device (`rocm` backend, device `gpu:N`)
/// for a portable execution plan.
///
/// Configuring a factory loads no ROCm library; the runtime is loaded at
/// hardware discovery or when the device is opened, and a missing runtime
/// or device is reported there.
#[derive(Clone, Copy, Debug)]
pub struct RocmBackendFactory {
    placement: RocmPlacement,
    diagnostics: ResidencyDiagnostics,
    summation_order: RocmSummationOrder,
}

impl Default for RocmBackendFactory {
    /// The factory for `gpu:0`.
    fn default() -> Self {
        Self {
            placement: RocmPlacement::gpu(0),
            diagnostics: ResidencyDiagnostics::default(),
            summation_order: RocmSummationOrder::default(),
        }
    }
}

impl RocmBackendFactory {
    /// Configures device-specific cold mechanism facts without creating a device.
    pub fn for_device(device: &DevicePlan) -> Result<Self, AutomaticPlanningError> {
        Ok(Self {
            placement: RocmPlacement::from_plan(device)?,
            diagnostics: ResidencyDiagnostics::default(),
            summation_order: RocmSummationOrder::default(),
        })
    }

    /// Enables device and current-process observations for bounded residency.
    pub const fn with_residency_diagnostics(mut self, backend: bool, process: bool) -> Self {
        self.diagnostics = ResidencyDiagnostics::new(backend, process);
        self
    }

    /// Opens contexts whose F16 and BF16 projections run in `order`.
    pub const fn with_summation_order(mut self, order: RocmSummationOrder) -> Self {
        self.summation_order = order;
        self
    }

    /// The configured placement.
    pub const fn placement(&self) -> RocmPlacement {
        self.placement
    }

    /// Opens a new execution timeline on the configured device.
    pub fn open(self) -> Result<RocmContext, BackendFailure> {
        RocmContext::open_placement_ordered(self.placement, self.summation_order)
    }

    /// Checks, without opening a device, that the configured device can be
    /// used: the HIP runtime and hipRTC load and the device is visible with
    /// readable properties. No device state, stream, kernel or library
    /// handle is created, so the check is cheap and leaves the process as
    /// it was apart from the loaded libraries.
    pub fn probe(&self) -> Result<(), BackendFailure> {
        const OPERATION: &str = "probe the ROCm runtime";
        let versions = saferocm::versions().map_err(|error| runtime_failure(error, OPERATION))?;
        if versions.hiprtc.is_none() {
            return Err(BackendFailure::new(
                BackendFailureKind::Unsupported,
                std::io::Error::other("the ROCm runtime loads but hipRTC does not"),
            )
            .with_operation(OPERATION)
            .with_model_state_preserved(true));
        }
        self.placement.check_present(OPERATION)?;
        saferocm::device_info(self.placement.ordinal())
            .map(drop)
            .map_err(|error| runtime_failure(error, OPERATION))
    }

    fn device(&self, operation: &'static str) -> Result<saferocm::Device, BackendFailure> {
        self.placement.native_device(operation)
    }
}

impl BackendHardware for RocmBackendFactory {
    fn backend_id(&self) -> BackendId {
        BackendId::new("rocm").expect("valid backend identifier")
    }

    /// Every visible card with its architecture as the family, the
    /// configured one first. A missing runtime or configured device makes
    /// the backend unavailable with the reason as the detail. Only the
    /// configured device is opened; the others are described from their
    /// static properties, without their free memory.
    fn discover_hardware(&self) -> Result<HardwareProfile, AutomaticPlanningError> {
        let (memory, profile) = match self.device("discover ROCm hardware") {
            Ok(device) => {
                let memory = crate::memory::available_memory(&device);
                let (total, available) = match &memory.device {
                    Some(capacity) => (
                        capacity.total_bytes.clone(),
                        capacity.available_bytes.clone(),
                    ),
                    None => (
                        memory.physical_memory_bytes.clone(),
                        memory.available_memory_bytes.clone(),
                    ),
                };
                let profile = HardwareDeviceProfile {
                    id: self.placement.device_plan().device().to_owned(),
                    kind: HardwareDeviceKind::Gpu,
                    family: device.info().gcn_arch_name.clone(),
                    index: self.placement.ordinal(),
                    total_memory_bytes: total,
                    available_memory_bytes: available,
                };
                (memory, Ok(profile))
            }
            Err(failure) => (
                oi_kit_inference_core::host_memory::observe(
                    oi_kit_inference_core::PhysicalMemorySemantics::Unknown,
                ),
                Err(failure),
            ),
        };
        let (available, detail, devices) = match profile {
            Ok(profile) => {
                let configured = profile.index;
                let others = (0..saferocm::device_count().unwrap_or(0))
                    .filter(|&ordinal| ordinal != configured)
                    .filter_map(unopened_profile);
                (true, None, std::iter::once(profile).chain(others).collect())
            }
            Err(failure) => (false, Some(failure.to_string()), Vec::new()),
        };
        Ok(HardwareProfile::observe_host(
            memory.physical_memory_bytes,
            memory.available_memory_bytes,
            memory.physical_semantics.into(),
            vec![HardwareBackendProfile {
                backend: self.backend_id(),
                available,
                detail,
                devices,
            }],
        ))
    }
}

/// Card `ordinal` from its static properties, without opening it; `None`
/// when they cannot be read.
fn unopened_profile(ordinal: usize) -> Option<HardwareDeviceProfile> {
    let info = saferocm::device_info(ordinal).ok()?;
    Some(HardwareDeviceProfile {
        id: RocmPlacement::gpu(ordinal)
            .device_plan()
            .device()
            .to_owned(),
        kind: HardwareDeviceKind::Gpu,
        family: info.gcn_arch_name,
        index: ordinal,
        total_memory_bytes: Observed::exact(
            u64::try_from(info.total_memory).unwrap_or(u64::MAX),
            "HIP device properties total global memory",
        ),
        available_memory_bytes: Observed::unavailable(
            "free memory is observed only on the configured device, which is the only one opened",
        ),
    })
}

impl PlanMechanismFacts for RocmBackendFactory {
    type Preparation = RocmPreparation;

    fn preparation_mechanisms(&self, _: Option<&DevicePlan>) -> RocmPreparation {
        RocmPreparation::new(self.placement)
    }

    /// External drafting is not implemented on ROCm, so a draft device is
    /// rejected before anything is prepared.
    fn draft_preparation_mechanisms(
        &self,
        _: &DevicePlan,
    ) -> Result<RocmPreparation, AutomaticPlanningError> {
        Err(drafting_unsupported())
    }

    fn residency_diagnostics(&self) -> ResidencyDiagnostics {
        self.diagnostics
    }

    fn media_features(&self) -> MediaFeatureAvailability {
        MediaFeatureAvailability {
            image: false,
            audio: false,
        }
    }
}

fn cache_limit(bytes: u64) -> Result<usize, BackendFailure> {
    usize::try_from(bytes).map_err(|_| {
        BackendFailure::invalid_input(format!(
            "allocator cache limit of {bytes} bytes exceeds the address space"
        ))
        .with_operation("allocator cache policy")
    })
}

impl BackendInspection for RocmBackendFactory {
    fn device_uses_host_memory(&self, device: &DevicePlan) -> Result<bool, BackendFailure> {
        self.plan_placement(device, None)
            .map_err(|error| BackendFailure::new(BackendFailureKind::InvalidInput, error))?;
        Ok(false)
    }

    /// The allowance the device's allocator would have with this cache
    /// limit: the limit plus the device's retiring limit (see
    /// [`crate::memory::allocator_allowance`]).
    fn proposed_allocator_cache_limit(&self, bytes: u64) -> Result<u64, BackendFailure> {
        let operation = "allocator cache policy";
        let limit = cache_limit(bytes)?;
        let policy = self.device(operation)?.allocator_policy();
        crate::memory::allocator_allowance(saferocm::AllocatorPolicy {
            cache_limit: Some(limit),
            ..policy
        })
        .ok_or_else(|| {
            BackendFailure::invalid_input("the device's allocator has no retiring limit")
                .with_operation(operation)
        })
    }

    /// Bounds the cache of the device's shared allocator, which every
    /// context on that card uses.
    fn set_allocator_cache_limit(&self, bytes: u64) -> Result<(), BackendFailure> {
        let operation = "allocator cache policy";
        self.device(operation)?
            .set_cache_limit(Some(cache_limit(bytes)?))
            .map_err(|error| crate::error::failure(error, operation))
    }

    fn allocator_observation(&self) -> Result<Option<AllocatorObservation>, BackendFailure> {
        let device = self.device("observe ROCm allocator")?;
        Ok(Some(crate::memory::allocator_observation(&device)))
    }
}

impl ColdPlanPlacement for RocmBackendFactory {
    type Placement = RocmPlacement;

    fn plan_placement(
        &self,
        device: &DevicePlan,
        rank: Option<(usize, usize)>,
    ) -> Result<RocmPlacement, AutomaticPlanningError> {
        let placement = RocmPlacement::from_plan(device)?;
        if placement != self.placement {
            return Err(AutomaticPlanningError::Invalid(format!(
                "ROCm device {} differs from the configured placement {}",
                device.device(),
                self.placement.device_plan().device()
            )));
        }
        if rank.is_some() {
            return Err(AutomaticPlanningError::Unsupported {
                reason: "ROCm distributed placement is unsupported".into(),
            });
        }
        Ok(placement)
    }
}

impl ExecutionPlanNativeFactory for RocmBackendFactory {
    type Backend<D: 'static> = RocmContext;
    type AssistantBinder = RocmContext;
    type DraftBinding<D: 'static, P: 'static> = RocmDraftBinding<P>;

    fn realize_placement<D: 'static>(
        &self,
        device: &DevicePlan,
        placement: &RocmPlacement,
    ) -> Result<RocmContext, AutomaticPlanningError> {
        if self.plan_placement(device, None)? != *placement {
            return Err(AutomaticPlanningError::Invalid(
                "ROCm device differs from the retained placement".into(),
            ));
        }
        self.open()
            .map_err(|error| AutomaticPlanningError::backend("open_rocm_device", error))
    }

    fn open_draft<D: 'static, P: 'static>(
        &self,
        _: ExternalDraftBinding<'_, RocmContext>,
    ) -> Result<RocmDraftBinding<P>, AutomaticPlanningError> {
        Err(drafting_unsupported())
    }
}

/// Draft binding resources of a ROCm target. External drafting is
/// unsupported, so no value of this type exists.
#[doc(hidden)]
pub struct RocmDraftBinding<P>(Infallible, PhantomData<fn() -> P>);

impl<P: 'static> DraftBindingResources for RocmDraftBinding<P> {
    type Generation = oi_kit_inference_core::backend::CausalTextGeneration;
    type Backend = RocmContext;
    type AssistantBinder = RocmContext;
    type Payload = P;
    type Resources = EagerRetainedPayload<P, RocmContext>;

    fn assistant_binder(&self) -> RocmContext {
        match self.0 {}
    }

    fn model_binding(&self) -> (&RocmContext, RocmPlacement) {
        match self.0 {}
    }

    fn finish_binding(self, _: P) -> Result<Self::Resources, AutomaticPlanningError> {
        match self.0 {}
    }
}

fn drafting_unsupported() -> AutomaticPlanningError {
    AutomaticPlanningError::Unsupported {
        reason: "speculative decoding with an external draft model is unsupported on ROCm".into(),
    }
}
