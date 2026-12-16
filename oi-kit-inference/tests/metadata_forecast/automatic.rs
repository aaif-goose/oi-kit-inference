//! Automatic residency conformance using header-only artifacts and simulated pools.
use super::{
    qwen4_safetensors_config, qwen4_safetensors_with_config, safetensors_fixture, Qwen4Mechanisms,
    MEDIA,
};
use oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan;
use oi_kit_inference_core::{
    artifact::ArtifactInspection, automatic::HardwareMemorySemantics, backend::AdmissionFacts,
    residency::CacheEvictionPolicy, AutomaticPlanRequest, AutomaticPlanner,
    AutomaticPlanningBackend, AutomaticPlanningError, BackendHardware, BackendId, DevicePlan,
    ExecutionPlan, ExpertCachePlan, HardwareBackendProfile, HardwareDeviceKind,
    HardwareDeviceProfile, HardwareProfile, Observed, PagedStatePlan, ResidencyPlan,
};
use oi_kit_inference_runtime::{
    execution_plan::ExecutionPlanPreparation, AutomaticModelFacts, ResidencyDiagnostics,
};

struct Capacity {
    available: u64,
    semantics: HardwareMemorySemantics,
}

impl BackendHardware for Capacity {
    fn backend_id(&self) -> BackendId {
        BackendId::new("mock").unwrap()
    }

    fn discover_hardware(&self) -> Result<HardwareProfile, AutomaticPlanningError> {
        let total = Observed::exact(self.available.max(8_000_000_000), "installed");
        let available = Observed::exact(self.available, "application headroom");
        let host = if self.semantics == HardwareMemorySemantics::Unified {
            available.clone()
        } else {
            Observed::exact(64 << 30, "host")
        };
        Ok(HardwareProfile::observe_host(
            if self.semantics == HardwareMemorySemantics::Unified {
                total.clone()
            } else {
                host.clone()
            },
            host,
            self.semantics,
            vec![HardwareBackendProfile {
                backend: self.backend_id(),
                available: true,
                detail: None,
                devices: vec![HardwareDeviceProfile {
                    id: "gpu:0".into(),
                    kind: HardwareDeviceKind::Gpu,
                    family: "mock".into(),
                    index: 0,
                    total_memory_bytes: total,
                    available_memory_bytes: available,
                }],
            }],
        ))
    }
}

impl AutomaticPlanningBackend<ArtifactArchitecturePlan> for Capacity {
    type Inspection = ArtifactInspection<ArtifactArchitecturePlan>;
    type ModelFacts<'a> = AutomaticModelFacts<Qwen4Mechanisms>;
    fn planning_inputs(
        &self,
        _: Option<&ExecutionPlan>,
    ) -> Result<<Self::ModelFacts<'_> as AdmissionFacts>::Inputs, AutomaticPlanningError> {
        Ok((
            ExecutionPlanPreparation {
                diagnostics: ResidencyDiagnostics::new(false, false),
                native_support: Ok(()),
                parallel: None,
            },
            Qwen4Mechanisms,
            MEDIA,
        ))
    }
}

#[test]
fn automatic_expert_residency() {
    // Hybrid attention, shared experts, an n-gram table and over 24 GB of
    // routed parameters. Only the SafeTensors header occupies disk blocks.
    let mut config = qwen4_safetensors_config(1);
    let text = &mut config["text_config"];
    text["num_experts"] = 128.into();
    text["hidden_size"] = 1024.into();
    text["moe_intermediate_size"] = 4096.into();
    text["vocab_size"] = 65536.into();
    let root = qwen4_safetensors_with_config(config);
    let device = DevicePlan::new("mock", "gpu:0").unwrap();
    let request = AutomaticPlanRequest::new(root.path(), device.clone());
    let planner = AutomaticPlanner::default();
    let mut hardware = Capacity {
        available: 8_000_000_000,
        semantics: HardwareMemorySemantics::Unified,
    };
    let plan = |hw: &Capacity, paged: bool| {
        planner.plan_retained_with_overrides(hw, &request, |plan, _| {
            let plan = plan
                .clone()
                .with_drafting(oi_kit_inference_core::DraftingPlan::Disabled);
            Ok(if paged {
                plan.with_paged_state(PagedStatePlan::new(64, 512 << 20, 64 << 20).unwrap())
                    .with_prompt_cache_persistence(true)
            } else {
                plan
            })
        })
    };
    use oi_kit_inference_core::AutomaticModelPlanning;
    let selected = plan(&hardware, false).unwrap();
    let (report, inspection) = selected.into_parts();
    assert!(*report.resources.stored_tensor_bytes.value().unwrap() > 24_000_000_000);
    assert_eq!(
        report.plan.residency(),
        &ResidencyPlan::FullyResident,
        "{:?}",
        report.explanation
    );
    let cache = report.plan.expert_cache().unwrap();
    assert!(cache.device_budget_bytes().unwrap() < hardware.available);
    let forecast = hardware
        .model_facts(Some(&report.plan))
        .unwrap()
        .memory_peaks(
            &inspection,
            &report.plan,
            &hardware.discover_hardware().unwrap(),
            request.memory_workload,
        )
        .unwrap();
    assert!(
        forecast.execution.generation.upper_bytes.unwrap() <= 7_200_000_000
            && forecast.execution.loading.upper_bytes.unwrap() <= 7_200_000_000,
        "{forecast:?}"
    );
    // Two distinct routes, each with three 1024 x 4096 F32 projections.
    let row = 2 * 3 * 1024 * 4096 * 4;
    for (device_bytes, scratch) in [(row - 1, row), (row, row - 1)] {
        let bad = ExecutionPlan::fully_resident(device.clone()).with_expert_cache(Some(
            ExpertCachePlan::new(
                Some(device_bytes),
                Some(0),
                scratch,
                scratch,
                CacheEvictionPolicy::LeastRecentlyUsed,
            ),
        ));
        assert!(
            !hardware
                .admit_candidate(&inspection, &bad)
                .unwrap()
                .supported
        );
    }
    let paged = plan(&hardware, true).unwrap();
    let paged = &paged.report().plan;
    assert_eq!(paged.residency(), &ResidencyPlan::FullyResident);
    assert!(
        paged.expert_cache().is_some()
            && paged.paged_state().is_some()
            && paged.prompt_cache_persistence()
    );

    // The pinned embedding and output alone occupy 512 MiB, before
    // accounting for headroom or acquiring any expert.
    hardware.available = 512 << 20;
    assert!(matches!(
        plan(&hardware, false),
        Err(AutomaticPlanningError::ResourceExhausted { .. })
    ));
    hardware.available = 96 << 30;
    let full = plan(&hardware, false).unwrap();
    assert_eq!(
        full.report().plan.residency(),
        &ResidencyPlan::FullyResident
    );
    assert!(full.report().plan.expert_cache().is_none());

    hardware.available = 8_000_000_000;
    hardware.semantics = HardwareMemorySemantics::SeparateTiers;
    let split = plan(&hardware, false).unwrap();
    assert_eq!(
        split.report().plan.residency(),
        &ResidencyPlan::FullyResident
    );
    assert!(split.report().plan.expert_cache().is_some());
    let (dense, _) = safetensors_fixture(false);
    let dense = planner
        .plan(&hardware, &AutomaticPlanRequest::new(dense.path(), device))
        .unwrap();
    assert_eq!(dense.plan.residency(), &ResidencyPlan::FullyResident);
    assert!(dense.plan.expert_cache().is_none());
}

/// Published tensor geometry and real MLX selection, with only capacity simulated.
#[cfg(all(feature = "mlx", feature = "metal", target_vendor = "apple"))]
#[test]
#[ignore = "set OI_KIT_INFERENCE_METADATA_GGUF to Qwen4-35B-A3B or Inkling 2 Mini"]
fn released_metal_expert_residency() {
    use oi_kit_inference::backends::MlxBackendFactory;
    struct Metal(MlxBackendFactory);
    impl BackendHardware for Metal {
        fn backend_id(&self) -> BackendId {
            self.0.backend_id()
        }

        fn discover_hardware(&self) -> Result<HardwareProfile, AutomaticPlanningError> {
            let mut profile = self.0.discover_hardware()?;
            let capacity = Observed::exact(8_000_000_000, "simulated unified capacity");
            profile.physical_memory_semantics = HardwareMemorySemantics::Unified;
            profile.available_memory_bytes = capacity.clone();
            profile.physical_memory_bytes = capacity.clone();
            for device in &mut profile.backends[0].devices {
                device.total_memory_bytes = capacity.clone();
                device.available_memory_bytes = capacity.clone();
            }
            Ok(profile)
        }
    }
    impl AutomaticPlanningBackend<ArtifactArchitecturePlan> for Metal {
        type Inspection = ArtifactInspection<ArtifactArchitecturePlan>;
        type ModelFacts<'a> = <MlxBackendFactory as AutomaticPlanningBackend<
            ArtifactArchitecturePlan,
        >>::ModelFacts<'a>;
        fn planning_inputs(
            &self,
            plan: Option<&ExecutionPlan>,
        ) -> Result<<Self::ModelFacts<'_> as AdmissionFacts>::Inputs, AutomaticPlanningError>
        {
            <MlxBackendFactory as AutomaticPlanningBackend<ArtifactArchitecturePlan>>::planning_inputs(&self.0,plan)
        }
    }
    let file = std::env::var_os("OI_KIT_INFERENCE_METADATA_GGUF").unwrap();
    let request = AutomaticPlanRequest::new(file, DevicePlan::new("mlx", "metal:0").unwrap());
    let backend = Metal(MlxBackendFactory::default());
    let selected = AutomaticPlanner::default()
        .plan_retained_with_overrides(&backend, &request, |plan, _| {
            Ok(plan
                .clone()
                .with_paged_state(PagedStatePlan::new(64, 512 << 20, 64 << 20).unwrap())
                .with_prompt_cache_persistence(true))
        })
        .unwrap();
    let report = selected.report();
    assert!(*report.resources.stored_tensor_bytes.value().unwrap() > 16_000_000_000);
    assert_eq!(report.plan.residency(), &ResidencyPlan::FullyResident);
    assert!(report.plan.expert_cache().is_some());
    for entry in &report.explanation.entries {
        println!("{}", entry.detail);
    }
}
