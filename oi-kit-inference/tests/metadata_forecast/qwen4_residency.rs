//! Released single-file Q4_K_M planning with Candle CPU operators and discrete GPU capacities.
use oi_kit_inference::{
    api::{
        forecast_inspected_generation, inspect_execution, GenerationMemoryOptions, MemoryBytes,
        MemoryPhase,
    },
    backends::CandleBackendFactory,
};
use oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan;
use oi_kit_inference_core::{
    automatic::{HardwareDeviceKind, HardwareMemorySemantics},
    backend::AdmissionFacts,
    capability::MemoryDomain,
    AutomaticPlanRequest, AutomaticPlanner, AutomaticPlanningBackend, AutomaticPlanningError,
    BackendHardware, BackendId, DevicePlan, ExecutionPlan, HardwareProfile, Observed,
    ResidencyPlan,
};

struct DiscreteCapacity {
    factory: CandleBackendFactory,
    free: u64,
}

impl BackendHardware for DiscreteCapacity {
    fn backend_id(&self) -> BackendId {
        self.factory.backend_id()
    }

    fn discover_hardware(&self) -> Result<HardwareProfile, AutomaticPlanningError> {
        let mut hw = self.factory.discover_hardware()?;
        hw.physical_memory_semantics = HardwareMemorySemantics::SeparateTiers;
        hw.physical_memory_bytes = Observed::exact(96 << 30, "acceptance host capacity");
        hw.available_memory_bytes = Observed::exact(64 << 30, "acceptance host availability");
        let device = &mut hw.backends[0].devices[0];
        device.kind = HardwareDeviceKind::Gpu;
        device.available_memory_bytes =
            Observed::exact(self.free, "acceptance device availability");
        device.total_memory_bytes = Observed::exact(32 << 30, "acceptance device capacity");
        Ok(hw)
    }
}

impl AutomaticPlanningBackend<ArtifactArchitecturePlan> for DiscreteCapacity {
    type Inspection =
        <CandleBackendFactory as AutomaticPlanningBackend<ArtifactArchitecturePlan>>::Inspection;
    type ModelFacts<'a> = <CandleBackendFactory as AutomaticPlanningBackend<
        ArtifactArchitecturePlan,
    >>::ModelFacts<'a>;

    fn planning_inputs(
        &self,
        plan: Option<&ExecutionPlan>,
    ) -> Result<<Self::ModelFacts<'_> as AdmissionFacts>::Inputs, AutomaticPlanningError> {
        <CandleBackendFactory as AutomaticPlanningBackend<ArtifactArchitecturePlan>>::planning_inputs(&self.factory, plan)
    }
}

#[test]
#[ignore = "requires the pinned Qwen4-35B-A3B-Q4_K_M header, see doc/qwen4-exp-validation.md"]
fn released_q4_k_m_resident_plan() {
    let path =
        std::env::var_os("OI_KIT_INFERENCE_METADATA_GGUF").expect("OI_KIT_INFERENCE_METADATA_GGUF");
    let device = DevicePlan::new("candle", "cpu:0").unwrap();
    let mut backend = DiscreteCapacity {
        factory: CandleBackendFactory::for_device(&device).unwrap(),
        free: 33_065_795_584,
    };
    let request = AutomaticPlanRequest::new(path, device);
    let planner = AutomaticPlanner::default();
    let report = planner.plan(&backend, &request).unwrap();
    assert_eq!(
        report.resources.materialized_parameter_bytes.value(),
        Some(&21_916_594_688)
    );
    assert_eq!(report.plan.residency(), &ResidencyPlan::FullyResident);
    assert!(report.plan.expert_cache().is_none());

    let inspection =
        inspect_execution(&backend.factory, &request.model_path, &report.plan, None).unwrap();
    let workload = request.memory_workload;
    let mut options = GenerationMemoryOptions::for_hardware_device(
        workload.input,
        &report.hardware,
        &request.device,
        false,
    )
    .unwrap();
    options.backend_overhead = MemoryBytes::exact(0); // Default planner reserves overhead in the physical budget.
    options.batch_size = workload.batch_size;
    options.max_output_tokens = Some(workload.output_tokens);
    let forecast =
        forecast_inspected_generation(&inspection, &options, &Default::default()).unwrap();
    let pool = |domain| {
        forecast
            .estimate
            .domains
            .iter()
            .find(|d| d.domain == domain)
            .unwrap()
    };
    let host = pool(MemoryDomain::Host);
    let gpu = pool(MemoryDomain::Device(request.device.device().to_owned()));
    let loading = |pool: &oi_kit_inference::api::DomainMemoryEstimate| {
        pool.phases
            .iter()
            .find(|p| p.phase == MemoryPhase::Loading)
            .unwrap()
            .total
            .upper_bytes
            .unwrap()
    };
    let source_bytes = *report.resources.stored_tensor_bytes.value().unwrap();
    assert!(loading(host) >= source_bytes);
    assert!(loading(gpu) < source_bytes);
    assert!(loading(gpu) <= 29_759_216_025);
    assert!(gpu.generation_peak.upper_bytes.unwrap() <= 29_759_216_025);
    println!(
        "{}\npublic forecast: host loading {}, device loading {}, device generation {:?}",
        report
            .explanation
            .entries
            .iter()
            .find(|e| e.code == "candidate_memory_peak")
            .unwrap()
            .detail,
        loading(host),
        loading(gpu),
        gpu.generation_peak
    );

    options.placement = oi_kit_inference::api::GenerationMemoryPlacement::Unified;
    let unified =
        forecast_inspected_generation(&inspection, &options, &Default::default()).unwrap();
    let shared = &unified.estimate.domains[0];
    assert_eq!(shared.domain, MemoryDomain::Unified);
    // Source and destination coexist, with one combined temporary allowance.
    assert_eq!(loading(shared), source_bytes + loading(gpu));

    // A 24.3 GB budget fits the weights but falls below the phase peaks.
    backend.free = 27_000_000_000;
    let constrained = planner.plan(&backend, &request).unwrap();
    assert!(
        constrained.plan.residency() != &ResidencyPlan::FullyResident
            || constrained.plan.expert_cache().is_some()
    );
}
