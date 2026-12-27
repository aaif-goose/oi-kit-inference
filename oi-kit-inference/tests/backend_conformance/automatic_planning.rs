//! Automatic planning against independently addressable routed banks.
use super::*;
use oi_kit_inference_core::{
    backend::AdmissionFacts, residency::CacheEvictionPolicy, AutomaticMemoryWorkload,
    AutomaticModelPlanning, AutomaticPlannerPolicy, BackendHardware, CandidateMemoryPeaks,
    ExecutionTelemetry, ExpertCachePlan, PagedStatePlan, PlanningMemoryRange, PlanningPoolPeaks,
    TimingTelemetry, WeightResidencyStrategy::*, WeightTransformationPlan,
};
use std::{cell::RefCell, time::Duration};

const ORDINARY: u64 = 3072;
const EXPERTS: u64 = 8192;

#[derive(Default)]
struct RoutedModel {
    admitted: RefCell<Vec<ExecutionPlan>>,
    free: u64,
    reject_cache: bool,
}

impl BackendHardware for RoutedModel {
    fn backend_id(&self) -> BackendId {
        MockBackend.backend_id()
    }

    fn discover_hardware(&self) -> Result<HardwareProfile, AutomaticPlanningError> {
        let mut hardware = MockBackend.discover_hardware()?;
        hardware.physical_memory_semantics = HardwareMemorySemantics::Unified;
        let device = &mut hardware.backends[0].devices[0];
        device.total_memory_bytes = hardware.physical_memory_bytes.clone();
        device.available_memory_bytes = Observed::exact(self.free, "fixture");
        Ok(hardware)
    }
}

impl AutomaticPlanningBackend<()> for RoutedModel {
    type Inspection = ();
    type ModelFacts<'a> = &'a Self;

    fn planning_inputs(&self, _: Option<&ExecutionPlan>) -> Result<&Self, AutomaticPlanningError> {
        Ok(self)
    }
}

impl<'a> AdmissionFacts for &'a RoutedModel {
    type Inputs = &'a RoutedModel;
    fn from_inputs(input: Self::Inputs) -> Self {
        input
    }
}

impl AutomaticModelPlanning<()> for &RoutedModel {
    type Artifact = ();

    fn inspect(self, path: &Path) -> Result<(ModelResourceProfile, ()), AutomaticPlanningError> {
        let mut resources =
            ModelResourceProfile::unmeasured(path.into(), ArtifactFormat::SafeTensors);
        resources.materialized_parameter_bytes = Observed::exact(ORDINARY + EXPERTS, "fixture");
        Ok((resources, ()))
    }

    fn admit(
        self,
        _: &(),
        plan: &ExecutionPlan,
    ) -> Result<CandidateAdmission, AutomaticPlanningError> {
        self.admitted.borrow_mut().push(plan.clone());
        let supported = !(self.reject_cache && plan.expert_cache().is_some());
        Ok(CandidateAdmission {
            supported,
            rejection: (!supported).then(|| "routed bank layout unsupported".into()),
        })
    }

    fn minimum_expert_cache(self, _: &(), _: &ExecutionPlan) -> Option<ExpertCachePlan> {
        // One routed row selects two of sixteen equal-sized experts.
        let row = 2 * (EXPERTS / 16);
        Some(ExpertCachePlan::new(
            Some(row),
            Some(0),
            row,
            row,
            CacheEvictionPolicy::LeastRecentlyUsed,
        ))
    }

    fn memory_peaks(
        self,
        _: &(),
        plan: &ExecutionPlan,
        _: &HardwareProfile,
        _: AutomaticMemoryWorkload,
    ) -> Option<CandidateMemoryPeaks> {
        if !matches!(plan.residency(), ResidencyPlan::FullyResident) {
            return None;
        }
        let bytes = ORDINARY
            + plan.expert_cache().map_or(EXPERTS, |cache| {
                cache.device_budget_bytes().unwrap() + cache.scratch_bytes()
            });
        let exact = PlanningMemoryRange {
            lower_bytes: bytes,
            upper_bytes: Some(bytes),
        };
        Some(CandidateMemoryPeaks {
            execution: PlanningPoolPeaks {
                loading: exact,
                generation: exact,
            },
            materialized_bytes: Some(bytes),
            resident_expert_bytes: if plan.expert_cache().is_none() {
                EXPERTS
            } else {
                0
            },
            ..Default::default()
        })
    }

    fn bounded_requirement(
        self,
        _: &(),
        _: &ExecutionPlan,
    ) -> Result<BoundedResidencyRequirement, AutomaticPlanningError> {
        Ok(BoundedResidencyRequirement {
            static_bytes: 1024,
            window_bytes: 2048,
            required_bytes: ORDINARY,
            depth: 1,
        })
    }
}

fn request() -> AutomaticPlanRequest {
    AutomaticPlanRequest::new("routed", DevicePlan::new("mock", "gpu:0").unwrap())
}

#[test]
fn resident_weights_use_an_independent_cache_only_when_needed_and_permitted() {
    let mut model = RoutedModel {
        free: 16384,
        ..Default::default()
    };
    let request = request();
    let mut policy: AutomaticPlannerPolicy = serde_json::from_str("{}").unwrap();
    let unrestricted = AutomaticPlanner::new(policy.clone());
    policy.allowed_weight_residencies = [FullyResident].into();
    let planner = AutomaticPlanner::new(policy.clone());
    let full = planner.plan(&model, &request).unwrap();
    assert_eq!(full.plan.residency(), &ResidencyPlan::FullyResident);
    assert!(full.plan.expert_cache().is_none());

    model.free = 8192;
    let unrestricted = unrestricted.plan(&model, &request).unwrap();
    let cache = unrestricted.plan.expert_cache().unwrap();
    assert_eq!(unrestricted.plan.residency(), &ResidencyPlan::FullyResident);
    let pages = PagedStatePlan::new(16, 512, 0).unwrap();
    let quantization = WeightTransformationPlan::Affine {
        bits: 4,
        group_size: 64,
    };
    model.admitted.borrow_mut().clear();
    let selected = planner
        .plan_retained_with_overrides(&model, &request, |plan, _| {
            assert_eq!(plan.residency(), &ResidencyPlan::FullyResident);
            Ok(plan
                .clone()
                .with_paged_state(pages.clone())
                .with_prompt_cache_persistence(true)
                .with_weight_transformation(quantization))
        })
        .unwrap();
    let plan = &selected.report().plan;
    assert_eq!(plan.expert_cache(), Some(cache));
    assert!(cache.device_budget_bytes().unwrap() > 0);
    assert!(
        ORDINARY + cache.device_budget_bytes().unwrap() + cache.scratch_bytes()
            <= model.free * 90 / 100
    );
    assert!(model.admitted.borrow().contains(plan));
    assert!(model.admitted.borrow().iter().all(|candidate| {
        candidate.paged_state() == Some(&pages)
            && candidate.prompt_cache_persistence()
            && candidate.weight_transformation() == quantization
    }));

    model.reject_cache = true;
    assert!(matches!(planner.plan(&model, &request),
        Err(AutomaticPlanningError::ResourceExhausted { reason })
            if reason.contains("routed bank layout unsupported") && reason.contains("device minimum")));
    model.reject_cache = false;

    model.admitted.borrow_mut().clear();
    policy.allow_independent_expert_cache = false;
    let strict = AutomaticPlanner::new(policy);
    assert!(matches!(strict.plan(&model, &request),
        Err(AutomaticPlanningError::ResourceExhausted { reason })
            if reason.contains("independent expert cache: prohibited")));
    assert!(model
        .admitted
        .borrow()
        .iter()
        .all(|p| p.expert_cache().is_none() && p.residency() == &ResidencyPlan::FullyResident));

    // Unrestricted callers can still force full residency by override.
    assert!(matches!(
        AutomaticPlanner::default().plan_retained_with_overrides(&model, &request, |plan, _| Ok(
            plan.clone().with_residency(ResidencyPlan::FullyResident)
        )),
        Err(AutomaticPlanningError::ResourceExhausted { .. })
    ));
    model.admitted.borrow_mut().clear();
    for invalid in [
        plan.clone(),
        plan.clone()
            .with_expert_cache(None)
            .with_residency(ResidencyPlan::LayerwiseHost {
                device_layer_window: 1,
                device_budget_bytes: None,
                host_budget_bytes: None,
            }),
        full.plan.with_max_cached_shards(0),
    ] {
        assert!(matches!(
            strict.plan_retained_with_overrides(&model, &request, |_, _| Ok(invalid.clone())),
            Err(AutomaticPlanningError::Invalid(_))
        ));
    }
    assert!(model.admitted.borrow().is_empty());
}

fn measured(report: ExecutionPlanReport, tokens: usize) -> ExecutionTelemetry {
    ExecutionTelemetry {
        performance: None,
        schema_version: AUTOMATIC_SCHEMA_VERSION,
        effective_model_type: "routed".into(),
        plan: Some(report.plan),
        plan_explanation: None,
        hardware: Some(report.hardware),
        resources: Some(report.resources),
        prompt_tokens: 1,
        generated_tokens: tokens,
        stop_reason: "length".into(),
        timing: TimingTelemetry::new(
            Duration::ZERO,
            Duration::from_secs(1),
            None,
            tokens,
            Duration::from_secs(1),
        ),
        allocator: None,
        residency: None,
        expert_cache: None,
        speculative: None,
    }
}

#[test]
fn feedback_ranks_only_permitted_ordinary_and_expert_placements() {
    let model = RoutedModel {
        free: 8192,
        ..Default::default()
    };
    let request = request();
    let mut policy = AutomaticPlannerPolicy::default();
    policy.allowed_weight_residencies = [DenseDiskStream].into();
    let mut disk = AutomaticPlanner::new(policy.clone())
        .plan(&model, &request)
        .unwrap();
    assert!(matches!(
        disk.plan.residency(),
        ResidencyPlan::DenseDiskStream { .. }
    ));
    assert!(disk.plan.expert_cache().is_some());
    // Isolate the ordinary placement restriction from the cache restriction.
    disk.plan = disk.plan.with_expert_cache(None);
    policy.allowed_weight_residencies = [LayerwiseHost].into();
    let host = AutomaticPlanner::new(policy.clone())
        .plan(&model, &request)
        .unwrap();
    assert!(host.plan.expert_cache().is_some());
    policy.allow_independent_expert_cache = false;
    let planner = AutomaticPlanner::new(policy);
    let mut permitted = planner.plan(&model, &request).unwrap();
    permitted.plan = permitted.plan.with_max_cached_shards(9);
    model.admitted.borrow_mut().clear();
    let request = request.with_prior_telemetry([
        measured(disk, 100),
        measured(host, 80),
        measured(permitted, 10),
    ]);
    let result = planner.plan(&model, &request).unwrap();
    assert_eq!(result.plan.max_cached_shards(), 9);
    assert!(model.admitted.borrow().iter().all(|p| matches!(
        p.residency(),
        ResidencyPlan::LayerwiseHost { .. }
    ) && p.expert_cache().is_none()));
}
