use super::*;
use oi_kit_inference_core::{
    cache::{LayerCachePolicy, StateTensorDimension},
    AttentionPolicy, EstimationCompleteness, LayerSchedule,
};

fn workspace(
    execution: &ExecutionMemoryPlan,
    request: &GenerationMemoryRequest,
    positions: u64,
    query: u64,
    persistent: u64,
) -> Result<MemoryBytes, CapabilityError> {
    super::workspace(
        MemoryPhase::Decode,
        execution,
        request,
        positions,
        query,
        persistent..=persistent,
    )
}

fn request() -> GenerationMemoryRequest {
    let state_layout = StateMemoryLayout::new(
        LayerSchedule::new(
            2,
            vec![LayerCachePolicy::key_only(AttentionPolicy::Full, 1, 8).unwrap(); 2],
        )
        .unwrap(),
        vec![0; 2],
        32,
        8,
        EstimationCompleteness::Complete,
    )
    .unwrap();
    GenerationMemoryRequest {
        prefill_invocation_limit: None,
        parameter_conversion_retention: None,
        input: InputTokenCount::text(17),
        max_output_tokens: Some(4),
        forecast_output_tokens: 128,
        batch_size: 1,
        prefill_chunk_tokens: 8,
        scalar_bytes: NonZeroU8::new(2).unwrap(),
        domains: vec![DomainMemoryPlan {
            pinned_host_bytes: 0,
            domain: MemoryDomain::Unified,
            resident_parameters: MemoryBytes::exact(4096),
            already_resident_bytes: 4096,
            retained_input: MemoryBytes::exact(128),
            staging: MemoryBytes::exact(256),
            backend_overhead: MemoryBytes::estimated(0, 512, "test allowance"),
            loading_peak: MemoryBytes::exact(0),
            executions: vec![ExecutionMemoryPlan {
                execution_topology: None,
                input_score_attention_mechanism: None,
                state_layout,
                workspace: Some(WorkspaceGeometry {
                    hidden_size: 32,
                    intermediate_size: 64,
                    query_width: 32,
                    key_value_width: 8,
                    query_heads: 4,
                    vocabulary_size: 128,
                    relative_routing: None,
                    gated_convolution: None,
                    input_score_attention: None,
                    mixed_precision_parameter_bytes: None,
                }),
                attention: AttentionWorkspace::Materialized,
                cache_update: CacheUpdateWorkspace::InPlace,
                logits: LogitsWorkspace::FinalPosition,
                workspace_overlap: WorkspaceOverlap::single_layer(),
            }],
            budget: MemoryBudget {
                application_limit_bytes: Some(1_000_000),
                available_bytes: None,
                reserve_bytes: 1024,
            },
        }],
    }
}

#[test]
fn phase_overlap_and_uneven_chunks_are_explicit() {
    let result = estimate_generation_memory(&request()).unwrap();
    let domain = &result.domains[0];
    let phases = &domain.phases;
    assert_eq!((phases[0].positions, phases[0].query_positions), (16, 8));
    assert_eq!((phases[1].positions, phases[1].query_positions), (17, 1));
    assert_eq!((phases[2].positions, phases[2].query_positions), (21, 1));
    // Rounded cache: 2 layers * 8 key scalars * 16 positions * 2 bytes.
    assert_eq!(phases[0].persistent_state.lower_bytes, 512);
    assert_eq!(phases[1].persistent_state.lower_bytes, 768);
    let p = &phases[0];
    // The request retains a sequence header and up to four committed token IDs.
    let sequence_bytes = std::mem::size_of::<oi_kit_inference_core::GenerationSequence>()
        + std::mem::size_of::<[u32; 4]>();
    assert_eq!(
        p.retained_input.upper_bytes,
        Some(128 + sequence_bytes as u64)
    );
    assert_eq!(
        p.total.lower_bytes,
        p.parameters.lower_bytes
            + p.persistent_state.lower_bytes
            + p.retained_input.lower_bytes
            + p.workspace.lower_bytes
            + p.staging.lower_bytes
    );
    assert!(phases[0].total.lower_bytes > phases[1].total.lower_bytes);
    assert_eq!(
        domain.generation_peak.upper_bytes,
        phases[..3]
            .iter()
            .map(|p| p.total.upper_bytes.unwrap())
            .max()
    );
    assert_eq!(domain.generation_fit, MemoryFit::LikelyFit);
}

#[test]
fn forecast_exposes_growth_without_claiming_a_lifetime_peak() {
    let mut request = request();
    request.max_output_tokens = None;
    let result = estimate_generation_memory(&request).unwrap();
    assert!(result.is_forecast);
    assert_eq!(result.requested_positions, 145);
    assert_eq!(result.domains[0].state_growth_bytes_per_position, 32);
    request.batch_size = 3;
    let result = estimate_generation_memory(&request).unwrap();
    assert_eq!(result.domains[0].state_growth_bytes_per_position, 96);
}

#[test]
fn sliding_and_recurrent_state_use_the_existing_exact_layout() {
    use oi_kit_inference_core::cache::{StateTensorDtype, StateTensorPolicy, StateTensorRole};
    use std::num::NonZeroU32;
    let mut request = request();
    let recurrent = StateTensorPolicy::new(
        StateTensorRole::Recurrent,
        vec![
            StateTensorDimension::Batch,
            StateTensorDimension::Fixed(NonZeroU32::new(64).unwrap()),
        ],
        StateTensorDtype::Float32,
        oi_kit_inference_core::cache::MutableStateResidency::LayerScopedOffloadable,
    )
    .unwrap();
    request.domains[0].executions[0].state_layout = StateMemoryLayout::new(
        LayerSchedule::new(
            2,
            vec![
                LayerCachePolicy::key_only(
                    AttentionPolicy::Sliding {
                        window: NonZeroU32::new(4).unwrap(),
                    },
                    1,
                    8,
                )
                .unwrap(),
                LayerCachePolicy::fixed_only(vec![recurrent]).unwrap(),
            ],
        )
        .unwrap(),
        vec![0; 2],
        32,
        8,
        EstimationCompleteness::Complete,
    )
    .unwrap();
    let result = estimate_generation_memory(&request).unwrap();
    assert_eq!(result.domains[0].state_growth_bytes_per_position, 0);
    assert_eq!(
        result.domains[0].phases[0].persistent_state.lower_bytes,
        4 * 8 * 2 + 64 * 4
    );
}

#[test]
fn remainder_state_cannot_claim_an_endpoint_is_the_lifetime_peak() {
    use oi_kit_inference_core::cache::{StateTensorDtype, StateTensorPolicy, StateTensorRole};
    use std::num::NonZeroU32;
    let mut request = request();
    let remainder = StateTensorPolicy::new(
        StateTensorRole::Recurrent,
        vec![
            StateTensorDimension::Batch,
            StateTensorDimension::PrefixTokensRem(NonZeroU32::new(8).unwrap()),
        ],
        StateTensorDtype::Float32,
        oi_kit_inference_core::cache::MutableStateResidency::LayerScopedOffloadable,
    )
    .unwrap();
    request.domains[0].executions[0].state_layout = StateMemoryLayout::new(
        LayerSchedule::new(
            1,
            vec![LayerCachePolicy::fixed_only(vec![remainder]).unwrap()],
        )
        .unwrap(),
        vec![0],
        32,
        8,
        EstimationCompleteness::Complete,
    )
    .unwrap();
    let result = estimate_generation_memory(&request).unwrap();
    assert_eq!(result.fit, MemoryFit::LikelyFit);
    let phases = &result.domains[0].phases;
    // The full chunks cross a wrap, then prefill advances 16..=17 and decode 17..=21.
    assert_eq!(phases[0].persistent_state.lower_bytes, 0);
    assert_eq!(phases[0].persistent_state.upper_bytes, Some(28));
    assert_eq!(phases[1].persistent_state.upper_bytes, Some(4));
    assert_eq!(phases[2].persistent_state.upper_bytes, Some(20));

    request.domains[0].executions[0].cache_update = CacheUpdateWorkspace::CopyState;
    let copying = estimate_generation_memory(&request).unwrap();
    let copy = &copying.domains[0].phases[0].workspace;
    let in_place = &phases[0].workspace;
    assert_eq!(copy.lower_bytes, in_place.lower_bytes);
    assert_eq!(
        copy.upper_bytes,
        in_place.upper_bytes.map(|bytes| bytes + 28)
    );
}

#[test]
fn unknown_overhead_preserves_payload_and_never_silently_fits() {
    let mut request = request();
    request.domains[0].backend_overhead = MemoryBytes::unknown("native graph overhead unavailable");
    let result = estimate_generation_memory(&request).unwrap();
    assert_eq!(result.fit, MemoryFit::InsufficientInformation);
    assert!(result.domains[0].generation_peak.lower_bytes > 4096);
    assert_eq!(result.domains[0].generation_peak.upper_bytes, None);
    request.domains[0].budget.application_limit_bytes = Some(4095);
    assert_eq!(
        estimate_generation_memory(&request).unwrap().fit,
        MemoryFit::LikelyShortfall
    );
}

#[test]
fn loading_and_generation_fit_are_distinct() {
    let mut request = request();
    request.domains[0].loading_peak = MemoryBytes::unknown("conversion source overlap unknown");
    let result = estimate_generation_memory(&request).unwrap();
    assert_eq!(result.domains[0].generation_fit, MemoryFit::LikelyFit);
    assert_eq!(result.fit, MemoryFit::InsufficientInformation);
    request.domains[0].loading_peak = MemoryBytes::exact(2_000_000);
    let result = estimate_generation_memory(&request).unwrap();
    assert_eq!(result.domains[0].overall_peak.lower_bytes, 2_000_000);
    assert_eq!(result.fit, MemoryFit::LikelyShortfall);
}

#[test]
fn observed_availability_gives_a_verdict_without_an_application_budget() {
    let mut request = request();
    let mut available = AvailableMemory {
        physical_memory_bytes: Observed::exact(2_000_000, "fixture"),
        available_memory_bytes: Observed::Available {
            value: 1_000_000,
            kind: oi_kit_inference_core::ObservationKind::Estimated,
            source: "point-in-time host observation".into(),
        },
        device: None,
        physical_semantics: oi_kit_inference_core::PhysicalMemorySemantics::Unified,
    };
    request.domains[0].budget = MemoryBudget::from_available_memory(&available, None, 1024);
    assert_eq!(
        estimate_generation_memory(&request).unwrap().fit,
        MemoryFit::LikelyFit
    );
    available.available_memory_bytes = Observed::exact(0, "exhausted host capacity");
    request.domains[0].budget = MemoryBudget::from_available_memory(&available, None, 1024);
    assert_eq!(
        estimate_generation_memory(&request).unwrap().fit,
        MemoryFit::LikelyShortfall
    );
    available.available_memory_bytes = Observed::unavailable("host query failed");
    request.domains[0].budget = MemoryBudget::from_available_memory(&available, None, 1024);
    assert_eq!(
        estimate_generation_memory(&request).unwrap().fit,
        MemoryFit::InsufficientInformation
    );
}

#[test]
fn total_budget_and_incremental_availability_use_different_baselines() {
    let mut request = request();
    let estimate = estimate_generation_memory(&request).unwrap();
    let bounds = &estimate.domains[0].generation_peak;
    let peak = bounds.upper_bytes.unwrap();
    request.domains[0].budget = MemoryBudget {
        application_limit_bytes: Some(peak),
        available_bytes: Some(peak - 4096),
        reserve_bytes: 0,
    };
    assert_eq!(
        estimate_generation_memory(&request).unwrap().fit,
        MemoryFit::LikelyFit
    );
    request.domains[0].budget.reserve_bytes = 513;
    assert_eq!(
        estimate_generation_memory(&request).unwrap().fit,
        MemoryFit::InsufficientInformation
    );
    request.domains[0].budget.reserve_bytes = peak - bounds.lower_bytes + 1;
    assert_eq!(
        estimate_generation_memory(&request).unwrap().fit,
        MemoryFit::LikelyShortfall
    );
}

#[test]
fn a_separate_device_shortfall_cannot_borrow_another_devices_capacity() {
    let mut request = request();
    request.domains[0].domain = MemoryDomain::Device("0".into());
    let mut second = request.domains[0].clone();
    second.domain = MemoryDomain::Device("1".into());
    second.budget.application_limit_bytes = Some(1);
    request.domains.push(second);
    let result = estimate_generation_memory(&request).unwrap();
    assert_eq!(result.domains[0].fit, MemoryFit::LikelyFit);
    assert_eq!(result.domains[1].fit, MemoryFit::LikelyShortfall);
    assert_eq!(result.fit, MemoryFit::LikelyShortfall);
}

#[test]
fn concurrent_replicas_share_a_pool_but_keep_distinct_state() {
    let mut request = request();
    let before = estimate_generation_memory(&request).unwrap();
    let replica = request.domains[0].executions[0].clone();
    request.domains[0].executions.push(replica);
    let after = estimate_generation_memory(&request).unwrap();
    assert_eq!(
        after.domains[0].phases[0].persistent_state.lower_bytes,
        2 * before.domains[0].phases[0].persistent_state.lower_bytes
    );
    assert_eq!(
        after.domains[0].phases[0].parameters,
        before.domains[0].phases[0].parameters
    );
}

#[test]
fn candidate_estimates_recompute_state_workspace_and_final_chunk() {
    let mut request = request();
    request.input = InputTokenCount::text(4097);
    let candidates = estimate_prefill_candidates(&request, &[4097, 512, 64]).unwrap();
    assert!(
        candidates[0].1.domains[0].generation_peak.lower_bytes
            > candidates[1].1.domains[0].generation_peak.lower_bytes
    );
    assert!(
        candidates[1].1.domains[0].generation_peak.lower_bytes
            > candidates[2].1.domains[0].generation_peak.lower_bytes
    );
    assert_eq!(candidates[2].1.domains[0].phases[1].query_positions, 1);
    let small_peak = candidates[1].1.domains[0].overall_peak.upper_bytes.unwrap();
    request.domains[0].budget.application_limit_bytes = Some(small_peak + 1024);
    let decisions = estimate_prefill_candidates(&request, &[4097, 512]).unwrap();
    assert_eq!(decisions[0].1.fit, MemoryFit::LikelyShortfall);
    assert_eq!(decisions[1].1.fit, MemoryFit::LikelyFit);
}

#[test]
fn fused_attention_and_cache_copy_use_selected_mechanism_facts() {
    let mut request = request();
    let baseline = estimate_generation_memory(&request).unwrap();
    request.domains[0].executions[0].attention = AttentionWorkspace::Fused {
        scratch: MemoryBytes::exact(128),
    };
    request.domains[0].executions[0].cache_update = CacheUpdateWorkspace::CopyState;
    let changed = estimate_generation_memory(&request).unwrap();
    let before = &baseline.domains[0].phases[0];
    let after = &changed.domains[0].phases[0];
    assert_eq!(
        after.workspace.lower_bytes,
        before.workspace.lower_bytes - 4 * 8 * 16 * 8 + 128 + 512
    );
}

#[test]
fn conservative_fused_fallback_does_not_claim_score_matrices_are_allocated() {
    let mut request = request();
    request.input = InputTokenCount::text(2048);
    request.prefill_chunk_tokens = 2048;
    request.domains[0].executions[0].attention = AttentionWorkspace::ScoreMatrixUpperBound;
    let estimate = estimate_generation_memory(&request).unwrap();
    let lower = estimate.domains[0].generation_peak.lower_bytes;
    let upper = estimate.domains[0].generation_peak.upper_bytes.unwrap();
    assert!(upper > lower * 10);
    request.domains[0].budget.application_limit_bytes = Some(lower + 1024);
    assert_eq!(
        estimate_generation_memory(&request).unwrap().fit,
        MemoryFit::InsufficientInformation
    );
    assert!(estimate
        .uncertainties
        .iter()
        .any(|detail| detail.contains("score-matrix")));
}

#[test]
fn selected_graph_overlap_scales_linear_intermediates_only() {
    let mut request = request();
    let baseline = estimate_generation_memory(&request).unwrap();
    request.domains[0].executions[0].workspace_overlap = WorkspaceOverlap {
        upper_live_copies: Some(3),
        live_layer_scratch_percent: None,
        detail: "three equivalent layer workspaces from a backend calibration".into(),
    };
    let estimate = estimate_generation_memory(&request).unwrap();
    let before = &baseline.domains[0].phases[0];
    let after = &estimate.domains[0].phases[0];
    assert_eq!(after.workspace.lower_bytes, before.workspace.lower_bytes);
    // Two extra copies of the selected local layer's linear intermediates.
    // Vocabulary rows, score matrices and cache storage are counted separately.
    let extra_linear = 2 * 8 * (4 * 32 + 3 * 64 + 32 + 2 * 8) * 2;
    assert_eq!(
        after.workspace.upper_bytes.unwrap(),
        before.workspace.upper_bytes.unwrap() + extra_linear
    );
    assert_eq!(after.persistent_state, before.persistent_state);
    assert!(estimate
        .uncertainties
        .iter()
        .any(|detail| detail.contains("three equivalent")));
}

#[test]
fn unknown_graph_retention_remains_unknown_and_overlap_math_is_checked() {
    let mut request = request();
    request.domains[0].executions[0].workspace_overlap = WorkspaceOverlap::unknown();
    assert_eq!(
        estimate_generation_memory(&request).unwrap().fit,
        MemoryFit::InsufficientInformation
    );
    request.domains[0].executions[0]
        .workspace_overlap
        .upper_live_copies = Some(0);
    assert!(estimate_generation_memory(&request).is_err());
    request.domains[0].executions[0]
        .workspace_overlap
        .upper_live_copies = Some(u64::MAX);
    assert!(matches!(
        estimate_generation_memory(&request),
        Err(CapabilityError::ArithmeticOverflow { .. })
    ));
}

#[test]
fn loading_includes_explicit_backend_overhead_without_adding_generation_peak() {
    let mut request = request();
    request.domains[0].loading_peak = MemoryBytes::exact(900_000);
    let result = estimate_generation_memory(&request).unwrap();
    assert_eq!(result.domains[0].overall_peak.upper_bytes, Some(900_512));
    let loading = result.domains[0].phases.last().unwrap();
    assert_eq!(loading.total.upper_bytes, Some(900_512));
    assert_eq!(loading.backend_overhead.upper_bytes, Some(512));
}

#[test]
fn a_short_prompt_without_output_has_one_prefill_phase() {
    let mut request = request();
    request.input = InputTokenCount::text(3);
    request.max_output_tokens = Some(0);
    let result = estimate_generation_memory(&request).unwrap();
    assert_eq!(result.domains[0].phases.len(), 2);
    assert_eq!(result.domains[0].phases[0].query_positions, 3);
    assert_eq!(result.domains[0].phases[1].phase, MemoryPhase::Loading);
}

#[test]
fn missing_geometry_and_missing_limits_remain_uncertain() {
    let mut request = request();
    request.domains[0].executions[0].workspace = None;
    assert_eq!(
        estimate_generation_memory(&request).unwrap().fit,
        MemoryFit::InsufficientInformation
    );
    let mut request = super::tests::request();
    request.domains[0].budget = MemoryBudget::default();
    assert_eq!(
        estimate_generation_memory(&request).unwrap().fit,
        MemoryFit::InsufficientInformation
    );
}

#[test]
fn malformed_intervals_duplicate_domains_and_arithmetic_overflow_are_errors() {
    let mut bad = request();
    bad.domains[0].backend_overhead = MemoryBytes::estimated(2, 1, "invalid");
    assert!(estimate_generation_memory(&bad).is_err());
    let mut bad = request();
    bad.domains.push(bad.domains[0].clone());
    assert!(estimate_generation_memory(&bad).is_err());
    let mut bad = request();
    bad.max_output_tokens = Some(u64::MAX);
    assert!(matches!(
        estimate_generation_memory(&bad),
        Err(CapabilityError::ArithmeticOverflow { .. })
    ));
    let mut bad = request();
    bad.domains[0].executions[0]
        .workspace
        .as_mut()
        .unwrap()
        .intermediate_size = u64::MAX;
    assert!(matches!(
        estimate_generation_memory(&bad),
        Err(CapabilityError::ArithmeticOverflow { .. })
    ));
    let mut bad = request();
    bad.domains[0].budget.reserve_bytes = u64::MAX;
    assert!(matches!(
        estimate_generation_memory(&bad),
        Err(CapabilityError::ArithmeticOverflow { .. })
    ));
}

fn static_report(semantics: PhysicalMemorySemantics) -> StaticMemoryReport {
    StaticMemoryReport {
        parameter_conversion_retention:
            oi_kit_inference_core::residency::unreported_parameter_conversion_retention(),
        logical_parameter_bytes: Observed::exact(100, "test"),
        current_host_resident_bytes: Observed::exact(100, "test"),
        current_device_resident_bytes: Observed::exact(100, "test"),
        current_device_parameter_conversion_bytes: Observed::exact(0, "no retained conversions"),
        planned_disk_backed_bytes: Observed::exact(0, "test"),
        backend_active_allocation_bytes: Observed::exact(1000, "global, not extra"),
        backend_allocator_cache_bytes: Observed::exact(1000, "global, not extra"),
        backend_pinned_host_bytes: oi_kit_inference_core::Observed::unavailable(
            "no pinned host counter",
        ),
        backend_device_allocated_bytes: oi_kit_inference_core::Observed::unavailable(
            "device total was not measured",
        ),
        physical_semantics: semantics,
        currently_cached_shards: Observed::exact(0, "test"),
    }
}

#[test]
fn unified_capacity_is_not_assumed_to_mean_shared_backing() {
    let placement = oi_kit_inference_core::capability::ExecutionMemoryPlacement {
        device: oi_kit_inference_core::DevicePlan::new("test", "gpu:2").unwrap(),
        host_execution: false,
        allocator: None,
    };
    let report = static_report(PhysicalMemorySemantics::Unified);
    let unknown = static_parameter_placement(&report, &placement, None)
        .unwrap()
        .1;
    assert_eq!(
        (unknown[0].1.lower_bytes, unknown[0].1.upper_bytes),
        (100, Some(200))
    );
    let views = static_parameter_placement(&report, &placement, Some(100))
        .unwrap()
        .1;
    assert_eq!(
        (views[0].1.lower_bytes, views[0].1.upper_bytes),
        (100, Some(100))
    );
    let copies = static_parameter_placement(&report, &placement, Some(0))
        .unwrap()
        .1;
    assert_eq!(
        (copies[0].1.lower_bytes, copies[0].1.upper_bytes),
        (200, Some(200))
    );
    assert!(static_parameter_placement(&report, &placement, Some(101)).is_err());
    let (execution, separate) = static_parameter_placement(
        &static_report(PhysicalMemorySemantics::SeparateTiers),
        &placement,
        None,
    )
    .unwrap();
    assert_eq!(execution, MemoryDomain::Device("test/gpu:2".into()));
    assert_eq!(separate[1].0, execution);
    assert_eq!(separate.len(), 2);
    assert_eq!(separate[0].1.lower_bytes, 100);
    assert_eq!(separate[1].1.lower_bytes, 100);
}

#[test]
fn tagged_forecast_payloads_preserve_device_identity_and_fused_scratch() {
    use serde_json::json;

    let device = MemoryDomain::Device("CUDA:GPU-α/0".into());
    let device_wire = json!({"kind": "device", "device": "CUDA:GPU-α/0"});
    assert_eq!(serde_json::to_value(&device).unwrap(), device_wire);
    assert_eq!(
        serde_json::from_value::<MemoryDomain>(device_wire).unwrap(),
        device
    );

    let fused = AttentionWorkspace::Fused {
        scratch: MemoryBytes::estimated(0, 64, "fixture"),
    };
    let fused_wire = json!({"kind": "fused", "scratch": {
        "lower_bytes": 0, "upper_bytes": 64, "kind": "estimated", "detail": "fixture"
    }});
    assert_eq!(serde_json::to_value(&fused).unwrap(), fused_wire);
    assert_eq!(
        serde_json::from_value::<AttentionWorkspace>(fused_wire).unwrap(),
        fused
    );
    assert!(serde_json::from_value::<MemoryDomain>(json!({"kind": "device"})).is_err());
    assert!(serde_json::from_value::<AttentionWorkspace>(json!({"kind": "fused"})).is_err());
}

#[test]
fn gated_convolution_workspace_counts_padding_scratch_and_scheduled_overlap() {
    let mut r = request();
    let execution = &mut r.domains[0].executions[0];
    execution.workspace_overlap.upper_live_copies = Some(3); // two layers plus scratch
    execution.workspace.as_mut().unwrap().gated_convolution = Some(GatedConvolutionWorkspace {
        channels: 16,
        kernel_size: 3,
        layers: 1,
    });
    let execution = execution.clone();
    let with = workspace(&execution, &r, 17, 8, 0).unwrap();
    let mut dense = execution.clone();
    dense.workspace.as_mut().unwrap().gated_convolution = None;
    let without = workspace(&dense, &r, 17, 8, 0).unwrap();
    // One conv layer plus one excess scratch set. Half-precision activation
    // storage still permits float32 convolution scratch/promotion.
    let conv = 16 * (6 * 8 + 2 * (8 + 3 - 1) + 8 * 3 + 3) * 4;
    assert_eq!(
        with.upper_bytes.unwrap() - without.upper_bytes.unwrap(),
        conv * 2 + (4 * 32 + 3 * 64 + 32 + 2 * 8) * 8 * 2 * 3
    );
    assert_eq!(with.lower_bytes, without.lower_bytes);
    let mut decode = dense.clone();
    decode.workspace.as_mut().unwrap().gated_convolution = Some(GatedConvolutionWorkspace {
        channels: 16,
        kernel_size: 1,
        layers: 1,
    });
    let small = workspace(&decode, &r, 17, 1, 0).unwrap();
    let plain = workspace(&dense, &r, 17, 1, 0).unwrap();
    assert_eq!(
        small.upper_bytes.unwrap() - plain.upper_bytes.unwrap(),
        16 * (6 + 2 + 1 + 1) * 4 * 2 + (4 * 32 + 3 * 64 + 32 + 2 * 8) * 2 * 3
    );
    decode.workspace_overlap = WorkspaceOverlap::unknown();
    assert!(workspace(&decode, &r, 17, 1, 0)
        .unwrap()
        .upper_bytes
        .is_none());
    decode.workspace_overlap = WorkspaceOverlap::single_layer();
    for (channels, kernel_size, layers) in [
        (0, 3, 1),
        (16, 0, 1),
        (16, 3, 0),
        (16, 3, 3),
        (u64::MAX, 3, 1),
    ] {
        decode.workspace.as_mut().unwrap().gated_convolution = Some(GatedConvolutionWorkspace {
            channels,
            kernel_size,
            layers,
        });
        assert!(workspace(&decode, &r, 17, 8, 0).is_err());
    }
}

#[test]
fn convolution_only_does_not_require_attention_scratch_and_old_wire_records_remain_valid() {
    let mut r = request();
    let execution = &mut r.domains[0].executions[0];
    let g = execution.workspace.as_mut().unwrap();
    let old = serde_json::to_value(&g).unwrap();
    assert!(old.get("gated_convolution").is_none());
    assert!(old.get("input_score_attention").is_none());
    let restored: WorkspaceGeometry = serde_json::from_value(old).unwrap();
    assert_eq!(*g, restored);
    g.query_width = 0;
    g.key_value_width = 0;
    g.query_heads = 0;
    g.gated_convolution = Some(GatedConvolutionWorkspace {
        channels: 32,
        kernel_size: 3,
        layers: 2,
    });
    execution.attention = AttentionWorkspace::Unknown;
    let result = estimate_generation_memory(&r).unwrap();
    assert!(result.domains[0].generation_peak.upper_bytes.is_some());
    let wire = serde_json::to_string(&r).unwrap();
    assert_eq!(
        serde_json::from_str::<GenerationMemoryRequest>(&wire).unwrap(),
        r
    );
}

#[test]
fn explicit_score_attention_retains_tiled_projection_copies_and_unknown_native_facts() {
    let mut r = request();
    r.scalar_bytes = NonZeroU8::new(4).unwrap();
    let mut e = r.domains[0].executions[0].clone();
    e.workspace_overlap.upper_live_copies = Some(3);
    let plain = e.clone();
    let facts = InputScoreAttentionMechanism {
        fused: None,
        score_tile_elements: 16,
        max_query_rows: 4,
        key_value_copies: 4,
        score_bytes: 16,
        full_key_tiles: None,
    };
    e.workspace.as_mut().unwrap().input_score_attention = Some(InputScoreAttentionWorkspace {
        layers: 1,
        mechanism: Some(facts),
    });
    for (positions, query, tiles) in [(8, 1, 1), (8, 2, 1), (8, 3, 2), (8, 5, 3), (32, 5, 5)] {
        let base = workspace(&plain, &r, positions, query, 0).unwrap();
        let projected = workspace(&e, &r, positions, query, 0).unwrap();
        let g = e.workspace.as_ref().unwrap();
        let expanded = g.query_width * positions * 4 * 4 * tiles;
        let scores = g.query_heads * query * positions * 16;
        assert_eq!(
            projected.upper_bytes.unwrap() - base.upper_bytes.unwrap(),
            (expanded + scores) * 2
        );
        assert_eq!(projected.lower_bytes, base.lower_bytes);
    }
    let wire = serde_json::to_string(&e).unwrap();
    assert_eq!(
        serde_json::from_str::<ExecutionMemoryPlan>(&wire).unwrap(),
        e
    );
    e.workspace
        .as_mut()
        .unwrap()
        .input_score_attention
        .as_mut()
        .unwrap()
        .mechanism = None;
    assert!(workspace(&e, &r, 8, 3, 0).unwrap().upper_bytes.is_none());
    let explicit = e
        .workspace
        .as_mut()
        .unwrap()
        .input_score_attention
        .as_mut()
        .unwrap();
    explicit.mechanism = Some(InputScoreAttentionMechanism {
        score_tile_elements: 0,
        ..facts
    });
    assert!(workspace(&e, &r, 8, 3, 0).is_err());
    e.workspace
        .as_mut()
        .unwrap()
        .input_score_attention
        .as_mut()
        .unwrap()
        .mechanism = Some(facts);
    assert!(workspace(&e, &r, u64::MAX, 3, 0).is_err());
}

#[test]
fn full_key_attention_bounds_shared_layouts_live_scores_and_completed_outputs() {
    let mut r = request();
    r.batch_size = 3;
    r.scalar_bytes = NonZeroU8::new(4).unwrap();
    let mut e = r.domains[0].executions[0].clone();
    e.workspace_overlap.upper_live_copies = Some(3);
    let plain = e.clone();
    let full = FullKeyAttentionTiles {
        key_blocks: None,
        max_key_positions: 32,
        wider_score_tile_elements: None,
        selection: None,
        preserves_key_value_heads: false,
        shared_key_value_copies: 4,
        max_live_query_tiles: 3,
        independent_output_above_rows: None,
        retained_output_copies: 2,
        evaluates_input_dependencies: false,
    };
    let facts = InputScoreAttentionMechanism {
        fused: None,
        score_tile_elements: 32,
        max_query_rows: 4,
        key_value_copies: 4,
        score_bytes: 16,
        full_key_tiles: Some(full),
    };
    e.workspace.as_mut().unwrap().input_score_attention = Some(InputScoreAttentionWorkspace {
        layers: 1,
        mechanism: Some(facts),
    });
    // Untiled, exactly one full batch, partial tile in a batch, multiple
    // batches, a short final batch, and either side of the full-key limit.
    for (positions, query, live_rows) in [
        (2, 12, 12),
        (8, 4, 4),
        (8, 11, 11),
        (8, 12, 12),
        (8, 13, 12),
        (8, 25, 12),
        (32, 3, 3),
        (32, 4, 3),
        (33, 4, 4),
    ] {
        let base = workspace(&plain, &r, positions, query, 0).unwrap();
        let projected = workspace(&e, &r, positions, query, 0).unwrap();
        let g = e.workspace.as_ref().unwrap();
        let expected = if positions <= full.max_key_positions {
            let shared = g.query_width * positions * 4 * 4;
            let scores = g.query_heads * live_rows * (positions + 1) * 16;
            let retained = g.query_width * query * 4 * 2;
            shared + scores + retained
        } else {
            // Blockwise and legacy mechanisms retain the old, intentionally
            // conservative allowance; they do not inherit full-key promises.
            g.query_width * positions * 4 * 4 * query + g.query_heads * query * positions * 16
        };
        assert_eq!(
            projected.upper_bytes.unwrap() - base.upper_bytes.unwrap(),
            expected * r.batch_size * 2,
            "positions={positions}, query={query}"
        );
        assert_eq!(projected.lower_bytes, base.lower_bytes);
    }

    let mut wider = e.clone();
    wider
        .workspace
        .as_mut()
        .unwrap()
        .input_score_attention
        .as_mut()
        .unwrap()
        .mechanism = Some(InputScoreAttentionMechanism {
        full_key_tiles: Some(FullKeyAttentionTiles {
            wider_score_tile_elements: Some(64),
            ..full
        }),
        ..facts
    });
    let ordinary = workspace(&e, &r, 32, 7, 0).unwrap();
    let widened = workspace(&wider, &r, 32, 7, 0).unwrap();
    let g = e.workspace.as_ref().unwrap();
    // The wider bound keeps six query rows live instead of three.
    assert_eq!(
        widened.upper_bytes.unwrap() - ordinary.upper_bytes.unwrap(),
        g.query_heads * 3 * 33 * 16 * r.batch_size * 2
    );
    // The full-key allowance cannot change the blockwise fallback.
    assert_eq!(
        workspace(&wider, &r, 33, 7, 0).unwrap(),
        workspace(&e, &r, 33, 7, 0).unwrap()
    );

    // Promotion changes shared K/V and retained outputs, while score scratch
    // already includes conversion widths. Also include promoted projected logits,
    // one parameter cast set and the overlap fixture's extra half-set.
    r.scalar_bytes = NonZeroU8::new(2).unwrap();
    let base = workspace(&e, &r, 8, 13, 0).unwrap();
    e.workspace
        .as_mut()
        .unwrap()
        .mixed_precision_parameter_bytes = Some(1024);
    let projected = workspace(&e, &r, 8, 13, 0).unwrap();
    let g = e.workspace.as_ref().unwrap();
    assert_eq!(
        projected.upper_bytes.unwrap() - base.upper_bytes.unwrap(),
        (g.query_width * 8 * 2 * 4 + g.query_width * 13 * 2 * 2) * r.batch_size * 2
            + g.vocabulary_size * r.batch_size * 2
            + 1024
            + 512
    );

    let wire = serde_json::to_value(facts).unwrap();
    assert_eq!(
        serde_json::from_value::<InputScoreAttentionMechanism>(wire.clone()).unwrap(),
        facts
    );
    let mut old_wire = wire;
    old_wire.as_object_mut().unwrap().remove("full_key_tiles");
    let legacy = serde_json::from_value::<InputScoreAttentionMechanism>(old_wire).unwrap();
    assert!(legacy.full_key_tiles.is_none());
    assert!(serde_json::to_value(legacy)
        .unwrap()
        .get("full_key_tiles")
        .is_none());

    for malformed in [
        FullKeyAttentionTiles {
            max_key_positions: 0,
            ..full
        },
        FullKeyAttentionTiles {
            shared_key_value_copies: 0,
            ..full
        },
        FullKeyAttentionTiles {
            max_live_query_tiles: 0,
            ..full
        },
        FullKeyAttentionTiles {
            retained_output_copies: 0,
            evaluates_input_dependencies: false,
            ..full
        },
    ] {
        e.workspace
            .as_mut()
            .unwrap()
            .input_score_attention
            .as_mut()
            .unwrap()
            .mechanism = Some(InputScoreAttentionMechanism {
            full_key_tiles: Some(malformed),
            ..facts
        });
        assert!(workspace(&e, &r, 8, 13, 0).is_err());
    }
    e.workspace
        .as_mut()
        .unwrap()
        .input_score_attention
        .as_mut()
        .unwrap()
        .mechanism = Some(InputScoreAttentionMechanism {
        full_key_tiles: Some(FullKeyAttentionTiles {
            max_live_query_tiles: u64::MAX,
            ..full
        }),
        ..facts
    });
    assert!(workspace(&e, &r, 8, 13, 0).is_ok());
    assert!(workspace(&e, &r, 8, u64::MAX, 0).is_err());
    e.workspace_overlap = WorkspaceOverlap::unknown();
    assert!(workspace(&e, &r, 8, 13, 0).unwrap().upper_bytes.is_none());
}

#[test]
fn mixed_precision_covers_parameter_casts_and_promoted_state_without_double_charging_weights() {
    let r = request();
    let mut e = r.domains[0].executions[0].clone();
    e.workspace_overlap.upper_live_copies = Some(3);
    let plain = workspace(&e, &r, 8, 3, 100).unwrap();
    e.workspace
        .as_mut()
        .unwrap()
        .mixed_precision_parameter_bytes = Some(1000);
    let promoted = workspace(&e, &r, 8, 3, 100).unwrap();
    assert_eq!(promoted.lower_bytes, plain.lower_bytes);
    // F32 activation payload (368 scalars per row, 3 rows, 3 live copies),
    // F32 projected logits (128 scalars) with the existing F32 sampling copy
    // unchanged, one cast set plus half an excess set, and promoted state.
    let widened_activations_and_logits = 368 * 3 * 3 * 2 + 128 * 2;
    assert_eq!(
        promoted.upper_bytes.unwrap() - plain.upper_bytes.unwrap(),
        widened_activations_and_logits + 1000 + 500 + 200
    );
    // All parameter casts can already be resident without undoing activation,
    // logit or state promotion; Some(0) retains that execution-width evidence.
    e.workspace
        .as_mut()
        .unwrap()
        .mixed_precision_parameter_bytes = Some(0);
    let warm = workspace(&e, &r, 8, 3, 100).unwrap();
    assert_eq!(warm.lower_bytes, plain.lower_bytes);
    assert_eq!(
        warm.upper_bytes.unwrap() - plain.upper_bytes.unwrap(),
        widened_activations_and_logits + 200
    );
    assert_eq!(
        promoted.upper_bytes.unwrap() - warm.upper_bytes.unwrap(),
        1500
    );
    e.workspace_overlap = WorkspaceOverlap::unknown();
    assert!(workspace(&e, &r, 8, 3, 100).unwrap().upper_bytes.is_none());
}

fn generic_topology() -> crate::execution_topology::TextExecutionTopology {
    use crate::execution_topology::*;
    let projection = |name: &str, input, output| ProjectionTopology {
        shared_affine_gather_companions: 0,
        arithmetic: oi_kit_inference_nn::LinearArithmetic::Native,
        input,
        output,
        format: oi_kit_inference_checkpoint::LinearFormat::Dense,
        bias: false,
        parameter: name.into(),
    };
    let layer = TextLayerTopology {
        auxiliary_row_elements: 0,
        auxiliary_projections: Vec::new(),
        input_projections: Vec::new(),
        mixer: TokenMixerTopology::Attention {
            query_heads: 4,
            kv_heads: 1,
            key_width: 8,
            value_width: 8,
            input_scores: false,
            float32_attention: false,
            softcap: false,
            sinks: false,
            projections: vec![
                projection("query", 32, 32),
                projection("key", 32, 8),
                projection("value", 32, 8),
                projection("attention-output", 32, 32),
            ],
            output_gate: false,
            query_key_normalization: false,
            rotary: true,
        },
        feed_forward: FeedForwardTopology::Gated {
            intermediate_size: 64,
            projections: vec![
                projection("gate", 32, 64),
                projection("up", 32, 64),
                projection("down", 64, 32),
            ],
        },
        normalization_count: 2,
    };
    TextExecutionTopology {
        eager_layer_workspace: false,
        bf16_expert_panel: None,
        iterative: None,
        hidden_size: 32,
        vocabulary_size: 128,
        layers: vec![layer.clone(), layer],
        output: projection("output", 32, 128),
        selected_parameter_promotion_bytes: None,
        selected_parameter_promotion_payloads: Default::default(),
        projection_storage: Default::default(),
        token_attention: None,
        projection_input_normalizations: Default::default(),
        f32_rms_normalization_gains: Default::default(),
        output_invocations: 1,
        output_softcap: false,
        missing: vec![],
    }
}

#[test]
fn generic_default_overlap_counts_invocations_including_stateless_layers() {
    let mut r = request();
    let mut topology = generic_topology();
    topology.layers.resize(12, topology.layers[0].clone());
    r.domains[0].executions[0].execution_topology = Some(topology);
    crate::memory_forecast::ForecastCalibration::default()
        .apply(&mut r)
        .unwrap();
    assert_eq!(
        r.domains[0].executions[0]
            .workspace_overlap
            .upper_live_copies,
        Some(15)
    );
}

#[test]
fn generic_target_workspace_does_not_consume_legacy_family_geometry() {
    let mut r = request();
    let execution = &mut r.domains[0].executions[0];
    execution.execution_topology = Some(generic_topology());
    execution.workspace = None;
    let generic = estimate_generation_memory(&r).unwrap();
    assert_eq!(generic.fit, MemoryFit::LikelyFit);
    assert!(generic.domains[0].phases[0].workspace.lower_bytes > 0);
    assert!(!generic
        .uncertainties
        .iter()
        .any(|detail| detail.contains("decoder workspace geometry unavailable")));
    // Contradictory deprecated aggregates cannot alter the selected module path.
    r.domains[0].executions[0].workspace = request().domains[0].executions[0].workspace.clone();
    r.domains[0].executions[0]
        .workspace
        .as_mut()
        .unwrap()
        .hidden_size = u64::MAX;
    assert_eq!(
        estimate_generation_memory(&r).unwrap().domains,
        generic.domains
    );
}

/// Fused facts with 1,000 bytes per partition of 128 keys, so a bound that
/// is charged differs from the 8-byte score allowance for 129 keys.
fn fused_facts() -> InputScoreAttentionMechanism {
    InputScoreAttentionMechanism {
        fused: Some(oi_kit_inference_core::attention::FusedAttentionWorkspace {
            score_bytes: 8,
            keys_per_partition: std::num::NonZeroU32::new(128).unwrap(),
            partition_bytes: 1000,
            value_element_bytes: 4,
        }),
        score_tile_elements: 16,
        max_query_rows: 4,
        key_value_copies: 4,
        score_bytes: 16,
        full_key_tiles: None,
    }
}

/// The decode charge over 129 keys under the score-matrix allowance with
/// `fused_facts` minus the charge without them, and the bound's excess
/// over the allowance for four heads of the given value width.
fn fused_excess(mut execution: ExecutionMemoryPlan, value_width: u64) -> (u64, u64) {
    let r = request();
    execution.attention = AttentionWorkspace::ScoreMatrixUpperBound;
    execution.input_score_attention_mechanism = None;
    let charge = |execution: &ExecutionMemoryPlan| {
        workspace(execution, &r, 129, 1, 0)
            .unwrap()
            .upper_bytes
            .unwrap()
    };
    let without = charge(&execution);
    execution.input_score_attention_mechanism = Some(fused_facts());
    let with = charge(&execution);
    (with - without, 4 * 2 * (1000 + 4 * value_width))
}

#[test]
fn fused_attention_bound_is_charged_for_topology_attention() {
    let mut e = request().domains[0].executions[0].clone();
    e.execution_topology = Some(generic_topology());
    e.workspace = None;
    let (charged, expected) = fused_excess(e.clone(), 8);
    assert_eq!(charged, expected);
    // The facts refine only the score-matrix allowance.
    e.attention = AttentionWorkspace::Unknown;
    e.input_score_attention_mechanism = Some(fused_facts());
    assert_eq!(
        workspace(&e, &request(), 129, 1, 0).unwrap().upper_bytes,
        None
    );
}

#[test]
fn fused_attention_bound_is_charged_for_latent_attention() {
    use crate::execution_topology::TokenMixerTopology;
    for (absorbed, attended) in [(false, 8), (true, 16)] {
        let mut e = request().domains[0].executions[0].clone();
        let mut topology = generic_topology();
        for layer in &mut topology.layers {
            let TokenMixerTopology::Attention { projections, .. } = &layer.mixer else {
                unreachable!()
            };
            layer.mixer = TokenMixerTopology::LatentAttention {
                heads: 4,
                query_rank: None,
                latent: 16,
                non_rotary: 8,
                rotary: 4,
                value: 8,
                input_scores: false,
                absorbed,
                projections: projections.clone(),
            };
        }
        e.execution_topology = Some(topology);
        e.workspace = None;
        let (charged, expected) = fused_excess(e, attended);
        assert_eq!(charged, expected, "absorbed: {absorbed}");
    }
}

#[test]
fn fused_attention_bound_is_charged_for_aggregate_geometry() {
    // Four query heads and eight key/value channels in all, charged as the
    // value width of every head.
    let e = request().domains[0].executions[0].clone();
    assert!(e.execution_topology.is_none());
    let (charged, expected) = fused_excess(e, 8);
    assert_eq!(charged, expected);
}

#[test]
fn uncalibrated_fused_attention_note_is_dropped_only_with_a_bound() {
    let mut r = request();
    let e = &mut r.domains[0].executions[0];
    e.execution_topology = Some(generic_topology());
    e.workspace = None;
    e.attention = AttentionWorkspace::ScoreMatrixUpperBound;
    let uncalibrated = |r: &GenerationMemoryRequest| {
        estimate_generation_memory(r)
            .unwrap()
            .uncertainties
            .iter()
            .any(|detail| detail.contains("uncalibrated fused attention"))
    };
    let mut facts = fused_facts();
    facts.fused = None;
    r.domains[0].executions[0].input_score_attention_mechanism = Some(facts);
    assert!(uncalibrated(&r));
    r.domains[0].executions[0].input_score_attention_mechanism = Some(fused_facts());
    assert!(!uncalibrated(&r));
}

#[test]
fn generic_target_workspace_retention_and_output_contract_are_independent() {
    let mut r = request();
    r.domains[0].executions[0].execution_topology = Some(generic_topology());
    let one = estimate_generation_memory(&r).unwrap().domains[0].phases[0]
        .workspace
        .clone();
    r.domains[0].executions[0]
        .workspace_overlap
        .upper_live_copies = Some(2);
    let two = estimate_generation_memory(&r).unwrap().domains[0].phases[0]
        .workspace
        .clone();
    assert!(two.upper_bytes > one.upper_bytes);
    // No assertion that all native temporaries coexist: the minimum stays one
    // real logical output rather than summing a layer's independent minima.
    assert_eq!(two.lower_bytes, one.lower_bytes);
    r.domains[0].executions[0].logits = LogitsWorkspace::EveryPosition;
    let every = estimate_generation_memory(&r).unwrap().domains[0].phases[0]
        .workspace
        .clone();
    assert!(every.upper_bytes > two.upper_bytes);
    r.domains[0].executions[0]
        .execution_topology
        .as_mut()
        .unwrap()
        .output_softcap = true;
    let capped = estimate_generation_memory(&r).unwrap().domains[0].phases[0]
        .workspace
        .clone();
    assert!(capped.upper_bytes > every.upper_bytes);
    r.domains[0].executions[0]
        .workspace_overlap
        .upper_live_copies = None;
    assert_eq!(
        estimate_generation_memory(&r).unwrap().domains[0].phases[0]
            .workspace
            .upper_bytes,
        None
    );
}

#[test]
fn generic_target_workspace_preserves_unknown_modules_and_checks_geometry() {
    use crate::execution_topology::FeedForwardTopology;
    let mut r = request();
    let mut topology = generic_topology();
    topology.layers[0].feed_forward = FeedForwardTopology::Unknown {
        reason: "custom recurrent update has no mechanism contract".into(),
    };
    r.domains[0].executions[0].execution_topology = Some(topology.clone());
    assert_eq!(
        estimate_generation_memory(&r).unwrap().domains[0].phases[0]
            .workspace
            .upper_bytes,
        None
    );
    topology.layers[0].normalization_count = u64::MAX;
    r.domains[0].executions[0].execution_topology = Some(topology);
    assert!(matches!(
        estimate_generation_memory(&r),
        Err(CapabilityError::ArithmeticOverflow { .. })
    ));
}

#[test]
fn generic_explicit_attention_uses_native_tile_contract_without_score_matrix_fallback() {
    use crate::execution_topology::TokenMixerTopology;
    let mut r = request();
    let mut topology = generic_topology();
    for layer in &mut topology.layers {
        if let TokenMixerTopology::Attention { input_scores, .. } = &mut layer.mixer {
            *input_scores = true;
        }
    }
    r.domains[0].executions[0].execution_topology = Some(topology);
    let unknown = estimate_generation_memory(&r).unwrap();
    assert_eq!(unknown.domains[0].phases[0].workspace.upper_bytes, None);
    r.domains[0].executions[0].input_score_attention_mechanism =
        Some(InputScoreAttentionMechanism {
            fused: None,
            score_tile_elements: 16,
            max_query_rows: 2,
            key_value_copies: 4,
            score_bytes: 20,
            full_key_tiles: Some(FullKeyAttentionTiles {
                key_blocks: None,
                max_key_positions: 128,
                wider_score_tile_elements: None,
                selection: None,
                preserves_key_value_heads: false,
                shared_key_value_copies: 4,
                max_live_query_tiles: 2,
                independent_output_above_rows: None,
                retained_output_copies: 2,
                evaluates_input_dependencies: false,
            }),
        });
    let bounded = estimate_generation_memory(&r).unwrap();
    assert!(bounded.domains[0].phases[0].workspace.upper_bytes.is_some());
    // Fused scratch policy is irrelevant to an explicitly selected input-score kernel.
    r.domains[0].executions[0].attention = AttentionWorkspace::Unknown;
    assert_eq!(
        estimate_generation_memory(&r).unwrap().domains,
        bounded.domains
    );
    let mut grouped = r.clone();
    grouped.domains[0].executions[0]
        .input_score_attention_mechanism
        .as_mut()
        .unwrap()
        .full_key_tiles
        .as_mut()
        .unwrap()
        .preserves_key_value_heads = true;
    let physical = estimate_generation_memory(&grouped).unwrap();
    assert!(
        physical.domains[0].generation_peak.upper_bytes
            < bounded.domains[0].generation_peak.upper_bytes
    );
    assert_eq!(
        physical.domains[0].generation_peak.lower_bytes,
        bounded.domains[0].generation_peak.lower_bytes
    );
    // Softcap selects an explicit full matrix even with Fused arithmetic. It
    // must not inherit InputScores query-tile savings or change the arithmetic.
    for layer in &mut r.domains[0].executions[0]
        .execution_topology
        .as_mut()
        .unwrap()
        .layers
    {
        if let TokenMixerTopology::Attention {
            input_scores,
            softcap,
            ..
        } = &mut layer.mixer
        {
            *input_scores = false;
            *softcap = true;
        }
    }
    let softcap = estimate_generation_memory(&r).unwrap();
    assert!(
        softcap.domains[0].phases[0].workspace.upper_bytes
            > bounded.domains[0].phases[0].workspace.upper_bytes
    );
}

#[test]
fn legacy_serialized_workspace_requests_remain_compatible() {
    let r = request();
    let value = serde_json::to_value(&r).unwrap();
    assert!(value["domains"][0]["executions"][0]
        .get("execution_topology")
        .is_none());
    let restored: GenerationMemoryRequest = serde_json::from_value(value).unwrap();
    assert_eq!(
        estimate_generation_memory(&restored).unwrap(),
        estimate_generation_memory(&r).unwrap()
    );
    let mut r = restored;
    r.domains[0].executions[0].execution_topology = Some(generic_topology());
    let restored: GenerationMemoryRequest =
        serde_json::from_value(serde_json::to_value(&r).unwrap()).unwrap();
    assert_eq!(restored, r);
}

#[test]
fn generic_target_rejects_zero_kernels_and_inconsistent_projection_contracts() {
    use crate::execution_topology::*;
    let mut r = request();
    let mut topology = generic_topology();
    topology.output.output += 1;
    r.domains[0].executions[0].execution_topology = Some(topology);
    assert!(estimate_generation_memory(&r).is_err());
    let mut topology = generic_topology();
    topology.layers[0].mixer = TokenMixerTopology::GatedConvolution {
        dilation: 1,
        channels: 32,
        kernel: 0,
        projections: vec![],
    };
    r.domains[0].executions[0].execution_topology = Some(topology);
    assert!(estimate_generation_memory(&r).is_err());
    let mut topology = generic_topology();
    if let TokenMixerTopology::Attention { query_heads, .. } = &mut topology.layers[0].mixer {
        *query_heads = 0;
    }
    r.domains[0].executions[0].execution_topology = Some(topology);
    assert!(estimate_generation_memory(&r).is_err());
}

#[test]
fn generic_expert_mechanism_bounds_selected_routes_without_a_family_dispatch() {
    use crate::execution_topology::*;
    let projection = |name: &str, input, output| ProjectionTopology {
        shared_affine_gather_companions: 0,
        arithmetic: oi_kit_inference_nn::LinearArithmetic::Native,
        input,
        output,
        parameter: name.into(),
        format: oi_kit_inference_checkpoint::LinearFormat::Dense,
        bias: false,
    };
    let mut r = request();
    let mut topology = generic_topology();
    topology.layers[0].feed_forward = FeedForwardTopology::Routed {
        experts: 8,
        selected: 2,
        intermediate_size: 64,
        router: projection("router", 32, 8),
        projections: vec![
            projection("experts-up", 32, 128),
            projection("experts-down", 64, 32),
        ],
    };
    r.domains[0].executions[0].execution_topology = Some(topology.clone());
    let first = estimate_generation_memory(&r).unwrap();
    assert!(first.domains[0].phases[0].workspace.upper_bytes.is_some());
    if let FeedForwardTopology::Routed { selected, .. } = &mut topology.layers[0].feed_forward {
        *selected = 4;
    }
    r.domains[0].executions[0].execution_topology = Some(topology.clone());
    let more_routes = estimate_generation_memory(&r).unwrap();
    assert!(
        more_routes.domains[0].phases[0].workspace.upper_bytes
            > first.domains[0].phases[0].workspace.upper_bytes
    );
    // Eight selections per bank activate the BF16 packed panels, even with no
    // token dtype proof or indexed final reduction. Gathered inputs coexist.
    use oi_kit_inference_checkpoint::{AffineQuantization, LinearFormat};
    let panel_peak = |rows, panel, format| {
        let mut candidate = r.clone();
        let mut topology = topology.clone();
        topology.selected_parameter_promotion_bytes = Some(0);
        topology.bf16_expert_panel = panel;
        if let FeedForwardTopology::Routed { projections, .. } =
            &mut topology.layers[0].feed_forward
        {
            for p in projections {
                p.format = format;
            }
        }
        candidate.domains[0].executions[0].execution_topology = Some(topology);
        phase(
            &candidate.domains[0],
            &candidate,
            MemoryPhase::Prefill,
            rows,
            rows,
        )
        .unwrap()
        .workspace
        .upper_bytes
        .unwrap()
    };
    let panel = Some(oi_kit_inference_core::admission::Bf16ExpertPanel {
        max_experts: 8,
        min_selections_per_expert: 8,
        max_input_width: 128,
        input_multiple: 32u32.try_into().unwrap(),
        output_multiple: 4u32.try_into().unwrap(),
        block_width: 256u32.try_into().unwrap(),
    });
    assert_eq!(
        panel_peak(15, panel, LinearFormat::Dense),
        panel_peak(15, None, LinearFormat::Dense)
    );
    // Four slots per row, with 32- and 64-element operands padded to 256.
    assert_eq!(
        panel_peak(16, panel, LinearFormat::Dense) - panel_peak(16, None, LinearFormat::Dense),
        16 * 4 * ((256 - 32) + (256 - 64)) * 2
    );
    let packed = LinearFormat::Affine(AffineQuantization::new(32, 4).unwrap());
    assert_eq!(panel_peak(16, panel, packed), panel_peak(16, None, packed));
    // The slot-indexed sum writes token rows. A one-row tail, a missing
    // selection, or decode still requires the general slot layout.
    let prefill_layout = |tokens, indexed: bool, affine: Option<(u64, u8)>, strided_affine_gelu| {
        use oi_kit_inference_checkpoint::{AffineQuantization, LinearFormat};
        use oi_kit_inference_core::checkpoint::TensorDtype;
        let mut candidate = r.clone();
        let mut topology = topology.clone();
        let window = std::num::NonZeroU32::new(8).unwrap();
        topology.token_attention = Some(TokenAttentionFlow {
            private_query_path: false,
            shared_head_visibility: false,
            ordered_token_experts: true,
            embedding: "token-table".into(),
            element: Some(if affine.is_some() {
                TensorDtype::F32
            } else {
                TensorDtype::Bf16
            }),
            indexed_expert_reduction: indexed.then_some(
                oi_kit_inference_core::admission::IndexedExpertReduction {
                    strided_affine_gelu,
                    minimum_window: window,
                    unsplit_tokens: 8,
                    dense_work_bytes: 4096,
                    dense_limit: window,
                },
            ),
        });
        if let FeedForwardTopology::Routed {
            selected,
            projections,
            intermediate_size,
            ..
        } = &mut topology.layers[0].feed_forward
        {
            *selected = 8;
            if let Some((middle, companions)) = affine {
                candidate.scalar_bytes = NonZeroU8::new(4).unwrap();
                *intermediate_size = middle;
                projections[0].output = middle * 2;
                projections[1].input = middle;
                for projection in projections {
                    projection.shared_affine_gather_companions = companions;
                    projection.format =
                        LinearFormat::Affine(AffineQuantization::new(32, 4).unwrap());
                }
            }
        }
        candidate.domains[0].executions[0].execution_topology = Some(topology);
        phase(
            &candidate.domains[0],
            &candidate,
            MemoryPhase::Prefill,
            tokens,
            tokens,
        )
        .unwrap()
        .workspace
        .upper_bytes
        .unwrap()
    };
    let prefill = |tokens, indexed, affine| prefill_layout(tokens, indexed, affine, true);
    // Both halves of a strided affine gate reuse the projected bank output.
    // A window with a singleton tail retains the general layout allowance.
    let affine = Some((64, 0));
    assert!(prefill(16, true, affine) < prefill_layout(16, true, affine, false));
    assert_eq!(
        prefill(17, true, affine),
        prefill_layout(17, true, affine, false)
    );
    assert!(prefill(8, true, None) < prefill(8, false, None));
    assert!(prefill(16, true, None) < prefill(16, false, None));
    assert_eq!(prefill(17, true, None), prefill(17, false, None));
    // Widening a fused affine expert grows its activation once and reuses
    // it for the down projection, even when two windows are pending.
    let growth =
        |indexed| prefill(16, indexed, Some((128, 0))) - prefill(16, indexed, Some((64, 0)));
    assert!(growth(true) < growth(false));
    // Every pending invocation owns one set of companion casts across its
    // windows, including a one-token tail using the general reduction.
    let casts =
        |tokens| prefill(tokens, true, Some((64, 2))) - prefill(tokens, true, Some((64, 0)));
    assert!(casts(8) > 0);
    assert_eq!(casts(8), casts(16));
    assert_eq!(casts(8), casts(17));
    if let FeedForwardTopology::Routed { selected, .. } = &mut topology.layers[0].feed_forward {
        *selected = 9;
    }
    r.domains[0].executions[0].execution_topology = Some(topology);
    assert!(estimate_generation_memory(&r).is_err());
}

#[test]
fn aggregate_request_and_report_round_trip() {
    let wire: serde_json::Value = serde_json::from_str(include_str!(
        "../../tests/fixtures/legacy-generation-memory.json"
    ))
    .unwrap();
    let request: GenerationMemoryRequest = serde_json::from_value(wire["request"].clone()).unwrap();
    let report: GenerationMemoryEstimate = serde_json::from_value(wire["report"].clone()).unwrap();
    assert!(wire["request"]["domains"][0]
        .get("pinned_host_bytes")
        .is_none());
    assert_eq!(request.domains[0].pinned_host_bytes, 0);
    let encoded = serde_json::to_value(&request).unwrap();
    assert_eq!(
        serde_json::from_value::<GenerationMemoryRequest>(encoded).unwrap(),
        request
    );
    assert_eq!(serde_json::to_value(&report).unwrap(), wire["report"]);
}

#[test]
fn archived_aggregate_mechanism_bounds_remain_exact_after_lifetime_lowering() {
    let wire: serde_json::Value = serde_json::from_str(include_str!(
        "../../tests/fixtures/legacy-generation-memory.json"
    ))
    .unwrap();
    let mut r: GenerationMemoryRequest = serde_json::from_value(wire["request"].clone()).unwrap();
    // Values captured from the old evaluator at revision 86a6215e. These exercise
    // prefill, partial-final-chunk and decode, including the old replacement
    // lower bound and simultaneous fused-fallback plus explicit-score allowance.
    let expected = [
        [(10752, Some(10752)), (2048, Some(2048)), (2176, Some(2176))],
        [(11264, Some(11264)), (2816, Some(2816)), (2944, Some(2944))],
        [(11264, Some(52864)), (2816, Some(8800)), (2944, Some(8928))],
        [
            (11264, Some(102016)),
            (2816, Some(19680)),
            (2944, Some(22368)),
        ],
        [
            (11264, Some(76160)),
            (2816, Some(20064)),
            (2944, Some(22752)),
        ],
        [
            (11264, Some(89216)),
            (2816, Some(32352)),
            (2944, Some(37088)),
        ],
        [(11264, None), (2816, None), (2944, None)],
    ];
    for (mode, expected) in expected.into_iter().enumerate() {
        let e = &mut r.domains[0].executions[0];
        match mode {
            1 => e.cache_update = CacheUpdateWorkspace::CopyState,
            2 => {
                e.workspace_overlap.upper_live_copies = Some(3);
                e.workspace.as_mut().unwrap().gated_convolution = Some(GatedConvolutionWorkspace {
                    channels: 16,
                    kernel_size: 3,
                    layers: 1,
                });
            }
            3 => {
                e.workspace.as_mut().unwrap().input_score_attention =
                    Some(InputScoreAttentionWorkspace {
                        layers: 1,
                        mechanism: Some(InputScoreAttentionMechanism {
                            fused: None,
                            score_tile_elements: 32,
                            max_query_rows: 4,
                            key_value_copies: 4,
                            score_bytes: 16,
                            full_key_tiles: None,
                        }),
                    })
            }
            4 => {
                e.workspace
                    .as_mut()
                    .unwrap()
                    .input_score_attention
                    .as_mut()
                    .unwrap()
                    .mechanism
                    .as_mut()
                    .unwrap()
                    .full_key_tiles = Some(FullKeyAttentionTiles {
                    key_blocks: None,
                    max_key_positions: 32,
                    wider_score_tile_elements: None,
                    selection: None,
                    preserves_key_value_heads: false,
                    shared_key_value_copies: 4,
                    max_live_query_tiles: 3,
                    independent_output_above_rows: None,
                    retained_output_copies: 2,
                    evaluates_input_dependencies: false,
                })
            }
            5 => {
                e.workspace
                    .as_mut()
                    .unwrap()
                    .mixed_precision_parameter_bytes = Some(1024)
            }
            6 => e.workspace_overlap = WorkspaceOverlap::unknown(),
            _ => (),
        }
        let report = estimate_generation_memory(&r).unwrap();
        let phases = &report.domains[0].phases;
        assert_eq!(phases.len(), 4);
        for (phase, expected) in phases.iter().zip(expected) {
            assert_eq!(
                (phase.workspace.lower_bytes, phase.workspace.upper_bytes),
                expected,
                "legacy mode {mode}: {:?}",
                phase.phase
            );
        }
        assert_eq!(phases[3].workspace, MemoryBytes::exact(0));
        assert_eq!(report.fit == MemoryFit::InsufficientInformation, mode == 6);
    }
}

#[test]
fn zero_query_workspace_has_no_invocation_for_current_or_archived_records() {
    let r = request();
    // An absent invocation cannot project logits, replace installed cache, or
    // require missing module facts, even for old aggregate-only records.
    for topology in [None, Some(generic_topology())] {
        for aggregate in [None, r.domains[0].executions[0].workspace.clone()] {
            let mut execution = r.domains[0].executions[0].clone();
            execution.execution_topology = topology.clone();
            execution.workspace = aggregate;
            execution.cache_update = CacheUpdateWorkspace::CopyState;
            let description =
                crate::workspace_resources::describe_text_workspace(&execution, &r, 17, 0, 4096)
                    .unwrap();
            let report = crate::resource_lifetimes::compose_resource_peaks(&description).unwrap();
            assert!(report.pools.is_empty());
            assert!(report.missing.is_empty());
            // Estimation still rejects an invalid calibration before attempting
            // to plan an invocation, as it did before retirement of the fallback.
            execution.workspace_overlap.upper_live_copies = Some(0);
            assert!(matches!(
                workspace(&execution, &r, 17, 0, 4096),
                Err(CapabilityError::InvalidConfiguration {
                    field: "workspace_overlap",
                    ..
                })
            ));
        }
    }
}

#[test]
fn native_attention_frontiers_release_only_completed_transient_workspaces() {
    use crate::execution_topology::TokenMixerTopology;
    let mut r = request();
    let mut topology = generic_topology();
    topology.layers.resize(6, topology.layers[0].clone());
    for layer in &mut topology.layers {
        if let TokenMixerTopology::Attention { input_scores, .. } = &mut layer.mixer {
            *input_scores = true;
        }
    }
    let e = &mut r.domains[0].executions[0];
    e.execution_topology = Some(topology);
    e.input_score_attention_mechanism = Some(InputScoreAttentionMechanism {
        fused: None,
        score_tile_elements: 64,
        max_query_rows: 4,
        key_value_copies: 4,
        score_bytes: 32,
        full_key_tiles: Some(FullKeyAttentionTiles {
            key_blocks: None,
            max_key_positions: 64,
            wider_score_tile_elements: None,
            selection: None,
            preserves_key_value_heads: false,
            shared_key_value_copies: 4,
            max_live_query_tiles: 2,
            independent_output_above_rows: None,
            retained_output_copies: 2,
            evaluates_input_dependencies: true,
        }),
    });
    crate::memory_forecast::ForecastCalibration::default()
        .apply(&mut r)
        .unwrap();
    let e = r.domains[0].executions[0].clone();
    // A long prompt must cover every actually submitted full chunk, even when
    // an interior tile width has more outstanding graphs than the last chunk.
    let mut chunked = r.clone();
    chunked.input = InputTokenCount::text(97);
    chunked.prefill_chunk_tokens = 16;
    chunked.max_output_tokens = Some(0);
    let full = chunked.domains[0].executions[0]
        .input_score_attention_mechanism
        .as_mut()
        .unwrap()
        .full_key_tiles
        .as_mut()
        .unwrap();
    full.max_live_query_tiles = 8;
    full.max_key_positions = 256;
    full.wider_score_tile_elements = Some(256);
    full.selection = Some(oi_kit_inference_core::attention::QueryTileSelection {
        bf16_prefill: None,
        ordered_f32_prefill: None,
        wide_bf16_max_keys: 48,
    });
    // The same state width can feed ordered F32 or compatible BF16 scores.
    // At 32 keys BF16 retains all 24 queries while the ordered batch settles.
    let prefill = |request: &GenerationMemoryRequest, dtype, keys, private_query_path| {
        let mut candidate = request.clone();
        let topology = candidate.domains[0].executions[0]
            .execution_topology
            .as_mut()
            .unwrap();
        topology.token_attention = Some(crate::execution_topology::TokenAttentionFlow {
            private_query_path,
            shared_head_visibility: false,
            ordered_token_experts: false,
            indexed_expert_reduction: None,
            embedding: "token-table".into(),
            element: dtype,
        });
        phase(
            &candidate.domains[0],
            &candidate,
            MemoryPhase::Prefill,
            keys,
            24,
        )
        .unwrap()
        .workspace
        .upper_bytes
        .unwrap()
    };
    use oi_kit_inference_core::checkpoint::TensorDtype;
    let prefill_workspace =
        |request: &GenerationMemoryRequest, dtype, keys| prefill(request, dtype, keys, false);
    let bf16 = prefill_workspace(&chunked, Some(TensorDtype::Bf16), 32);
    // The native Q/K/V projections have the selected operand width. A
    // projection with a separate compute policy keeps its wider allowance.
    let mut widened = chunked.clone();
    for layer in &mut widened.domains[0].executions[0]
        .execution_topology
        .as_mut()
        .unwrap()
        .layers
    {
        if let TokenMixerTopology::Attention { projections, .. } = &mut layer.mixer {
            projections[0].arithmetic = oi_kit_inference_nn::LinearArithmetic::Compute(
                oi_kit_inference_nn::TensorElementType::F32,
            );
        }
    }
    assert!(prefill_workspace(&widened, Some(TensorDtype::Bf16), 32) > bf16);
    assert_eq!(
        prefill_workspace(&widened, None, 32),
        prefill_workspace(&chunked, None, 32)
    );
    assert!(prefill_workspace(&chunked, Some(TensorDtype::F32), 32) < bf16);
    assert!(prefill_workspace(&chunked, None, 32) >= bf16);
    // A materializing join releases its tile backings only when a later
    // evaluation consumes it. Exactly one possible tile still permits a view.
    let joined = |limit, private_query_path| {
        let mut candidate = chunked.clone();
        candidate.domains[0].executions[0]
            .input_score_attention_mechanism
            .as_mut()
            .unwrap()
            .full_key_tiles
            .as_mut()
            .unwrap()
            .independent_output_above_rows = std::num::NonZeroU32::new(limit);
        prefill(&candidate, Some(TensorDtype::F32), 32, private_query_path)
    };
    assert!(joined(23, false) < joined(24, false));
    assert_eq!(joined(24, false), joined(0, false));
    assert!(joined(23, true) < joined(23, false));
    assert_eq!(joined(24, true), joined(24, false));
    // Beyond the BF16 tile limit the row schedules agree. The BF16
    // activation payload can still be smaller than the F32 payload.
    assert!(
        prefill_workspace(&chunked, Some(TensorDtype::Bf16), 64)
            < prefill_workspace(&chunked, Some(TensorDtype::F32), 64)
    );
    let mut selected = chunked.clone();
    let rules = selected.domains[0].executions[0]
        .input_score_attention_mechanism
        .as_mut()
        .unwrap()
        .full_key_tiles
        .as_mut()
        .unwrap()
        .selection
        .as_mut()
        .unwrap();
    rules.ordered_f32_prefill = Some(oi_kit_inference_core::attention::PrefillScoreWorkspace {
        key_width_multiple: None,
        min_keys: 25,
        max_keys: 48,
        score_bytes: 0,
        row_bytes: 0,
        tile_bytes: 28,
    });
    rules.bf16_prefill = Some(oi_kit_inference_core::attention::PrefillScoreWorkspace {
        min_keys: 4,
        max_keys: 48,
        key_width_multiple: std::num::NonZeroU64::new(8),
        score_bytes: 8,
        row_bytes: 8,
        tile_bytes: 28,
    });
    // A tile dispatch spans the batch. More sequences grow the matrices
    // while leaving the number of fixed argument sets unchanged.
    let argument_cost = |batch| {
        let mut candidate = selected.clone();
        candidate.batch_size = batch;
        let with = prefill_workspace(&candidate, Some(TensorDtype::Bf16), 32);
        candidate.domains[0].executions[0]
            .input_score_attention_mechanism
            .as_mut()
            .unwrap()
            .full_key_tiles
            .as_mut()
            .unwrap()
            .selection
            .as_mut()
            .unwrap()
            .bf16_prefill
            .as_mut()
            .unwrap()
            .tile_bytes = 0;
        with - prefill_workspace(&candidate, Some(TensorDtype::Bf16), 32)
    };
    assert!(argument_cost(1) > 0);
    assert_eq!(argument_cost(1), argument_cost(2));
    let matched = prefill_workspace(&selected, Some(TensorDtype::Bf16), 32);
    assert!(matched < bf16);
    let ordered = Some(TensorDtype::F32);
    assert!(
        prefill_workspace(&selected, ordered.clone(), 32)
            < prefill_workspace(&chunked, ordered.clone(), 32)
    );
    for keys in [24, 49] {
        assert_eq!(
            prefill_workspace(&selected, ordered.clone(), keys),
            prefill_workspace(&chunked, ordered.clone(), keys)
        );
    }
    assert_eq!(
        prefill_workspace(&selected, None, 32),
        prefill_workspace(&chunked, None, 32)
    );
    for (mut chunked, dtype) in [
        (chunked.clone(), None),
        (selected.clone(), Some(TensorDtype::F32)),
        (selected, Some(TensorDtype::Bf16)),
    ] {
        let topology = chunked.domains[0].executions[0]
            .execution_topology
            .as_mut()
            .unwrap();
        topology.token_attention = Some(crate::execution_topology::TokenAttentionFlow {
            private_query_path: false,
            shared_head_visibility: true,
            ordered_token_experts: false,
            indexed_expert_reduction: None,
            embedding: "token-table".into(),
            element: dtype.clone(),
        });
        let observed = estimate_generation_memory(&chunked).unwrap().domains[0]
            .generation_peak
            .upper_bytes;
        let peak = (16..=96)
            .step_by(16)
            .map(|end| (end, 16))
            .chain([(97, 1)])
            .map(|(end, rows)| {
                phase(
                    &chunked.domains[0],
                    &chunked,
                    MemoryPhase::Prefill,
                    end,
                    rows,
                )
                .unwrap()
                .total
                .upper_bytes
                .unwrap()
            })
            .max();
        if dtype.is_none() {
            let last_full =
                phase(&chunked.domains[0], &chunked, MemoryPhase::Prefill, 96, 16).unwrap();
            assert!(peak > last_full.total.upper_bytes);
        }
        assert_eq!(observed, peak);
    }
    // Extending a refinement horizon must still cover every earlier canvas,
    // including the last one whose query tiles all remain lazy.
    let mut horizon = chunked.clone();
    horizon.input = InputTokenCount::text(8);
    let refinement = crate::memory_forecast::RefinementMemoryPlan {
        shared_score_bytes_per_entry: 0,
        canvas_positions: std::num::NonZeroU32::new(24).unwrap(),
        vocabulary_size: std::num::NonZeroU32::new(128).unwrap(),
        bytes_per_vocabulary_entry: MemoryBytes::exact(4),
        stability_history: 1,
    };
    let mut previous = 0;
    for output in [24, 48, 96, 240] {
        horizon.max_output_tokens = Some(output);
        let estimate =
            crate::memory_forecast::estimate_refinement_memory(&horizon, &refinement).unwrap();
        let upper = estimate.domains[0]
            .phases
            .iter()
            .find(|p| p.phase == MemoryPhase::Refinement)
            .unwrap()
            .total
            .upper_bytes
            .unwrap();
        assert!(upper >= previous);
        previous = upper;
    }
    let mut lazy = e.clone();
    lazy.input_score_attention_mechanism
        .as_mut()
        .unwrap()
        .full_key_tiles
        .as_mut()
        .unwrap()
        .evaluates_input_dependencies = false;
    // Untiled, exactly one batch, and the uncovered key-tiled path have no
    // synchronous boundary even when the backend supplies the new fact.
    for (keys, queries) in [(8, 8), (16, 8), (65, 16), (8193, 16)] {
        assert_eq!(
            workspace(&e, &r, keys, queries, 0).unwrap(),
            workspace(&lazy, &r, keys, queries, 0).unwrap()
        );
    }
    for (keys, queries) in [(16, 9), (32, 16), (64, 64)] {
        let bounded = workspace(&e, &r, keys, queries, 0).unwrap();
        let previous = workspace(&lazy, &r, keys, queries, 0).unwrap();
        assert!(bounded.upper_bytes < previous.upper_bytes);
        assert_eq!(bounded.lower_bytes, previous.lower_bytes);
    }
    // A provider with a bounded key scan keeps the crossed full-key peak
    // and the live query-output backing, without replicating the entire
    // context for each query tile. Old reports still use the fallback.
    let mut blockwise = e.clone();
    let blocks = KeyBlockAttentionTiles {
        borrows_input_heads: false,
        max_live_row_keys: 32,
        retained_output_bytes_per_element: 36,
    };
    blockwise
        .input_score_attention_mechanism
        .as_mut()
        .unwrap()
        .full_key_tiles
        .as_mut()
        .unwrap()
        .key_blocks = Some(blocks);
    let scanned = |borrowed, dtype, keys| {
        let mut candidate = r.clone();
        let mut execution = blockwise.clone();
        execution
            .input_score_attention_mechanism
            .as_mut()
            .unwrap()
            .full_key_tiles
            .as_mut()
            .unwrap()
            .key_blocks
            .as_mut()
            .unwrap()
            .borrows_input_heads = borrowed;
        candidate.domains[0].executions[0] = execution;
        prefill_workspace(&candidate, dtype, keys)
    };
    assert!(scanned(true, Some(TensorDtype::F32), 65) < scanned(false, Some(TensorDtype::F32), 65));
    assert_eq!(scanned(true, None, 65), scanned(false, None, 65));
    assert_eq!(
        scanned(true, Some(TensorDtype::F32), 64),
        scanned(false, Some(TensorDtype::F32), 64)
    );
    let at = workspace(&blockwise, &r, 64, 32, 0)
        .unwrap()
        .upper_bytes
        .unwrap();
    let above = workspace(&blockwise, &r, 65, 32, 0)
        .unwrap()
        .upper_bytes
        .unwrap();
    let fallback = workspace(&e, &r, 65, 32, 0).unwrap().upper_bytes.unwrap();
    assert!(at <= above && above < fallback);
    let mut retained = blockwise.clone();
    retained
        .input_score_attention_mechanism
        .as_mut()
        .unwrap()
        .full_key_tiles
        .as_mut()
        .unwrap()
        .key_blocks
        .as_mut()
        .unwrap()
        .retained_output_bytes_per_element *= 2;
    assert!(
        workspace(&retained, &r, 65, 32, 0)
            .unwrap()
            .upper_bytes
            .unwrap()
            > above
    );

    // Enlarging expert gate/up activations affects every pending bank in a
    // lazy stack, but only pending consumers up to the next evaluated mixer.
    let route_growth = |execution: &ExecutionMemoryPlan| {
        let routed = |middle: u64, companions: u8| {
            let mut execution = execution.clone();
            for layer in &mut execution.execution_topology.as_mut().unwrap().layers {
                let crate::execution_topology::FeedForwardTopology::Gated { projections, .. } =
                    &layer.feed_forward
                else {
                    unreachable!()
                };
                let mut gate = projections[0].clone();
                gate.output = 2 * middle;
                gate.format = oi_kit_inference_checkpoint::LinearFormat::Affine(
                    oi_kit_inference_checkpoint::AffineQuantization::new(32, 4).unwrap(),
                );
                let mut down = projections.last().unwrap().clone();
                down.input = middle;
                let mut router = gate.clone();
                gate.shared_affine_gather_companions = companions;
                router.output = 8;
                layer.feed_forward = crate::execution_topology::FeedForwardTopology::Routed {
                    experts: 8,
                    selected: 4,
                    intermediate_size: middle,
                    router,
                    projections: vec![gate, down],
                };
            }
            workspace(&execution, &r, 32, 16, 0)
                .unwrap()
                .upper_bytes
                .unwrap()
        };
        let base = routed(4096, 0);
        (routed(8192, 0) - base, routed(4096, 2) - base)
    };
    let (lazy_activations, lazy_casts) = route_growth(&lazy);
    let (settled_activations, settled_casts) = route_growth(&e);
    assert!(lazy_activations > 2 * settled_activations);
    assert!(settled_casts > 0 && lazy_casts > 2 * settled_casts);
    // All six layers retain the extra output backing through the frontiers,
    // with the default 25% capacity margin over those live bytes.
    let mut more_outputs = e.clone();
    more_outputs
        .input_score_attention_mechanism
        .as_mut()
        .unwrap()
        .full_key_tiles
        .as_mut()
        .unwrap()
        .retained_output_copies += 1;
    let original = workspace(&e, &r, 32, 16, 0).unwrap().upper_bytes.unwrap();
    let retained = workspace(&more_outputs, &r, 32, 16, 0)
        .unwrap()
        .upper_bytes
        .unwrap();
    assert_eq!(
        retained - original,
        6 * 32 * 16 * u64::from(r.scalar_bytes.get()) * 5 / 4
    );
    // Native completion does not remove conversion or state allowances.
    let bounded = workspace(&e, &r, 32, 16, 1000).unwrap();
    let mut promoted = e.clone();
    promoted
        .execution_topology
        .as_mut()
        .unwrap()
        .selected_parameter_promotion_bytes = Some(100_000);
    assert!(workspace(&promoted, &r, 32, 16, 1000).unwrap().upper_bytes > bounded.upper_bytes);
    let mut unknown = e.clone();
    unknown.workspace_overlap = WorkspaceOverlap::unknown();
    assert!(workspace(&unknown, &r, 32, 16, 0)
        .unwrap()
        .upper_bytes
        .is_none());
    // Fused softcap still uses a full score matrix and cannot establish this
    // InputScores-only evaluation boundary.
    for layer in &mut promoted.execution_topology.as_mut().unwrap().layers {
        if let TokenMixerTopology::Attention {
            input_scores,
            softcap,
            ..
        } = &mut layer.mixer
        {
            *input_scores = false;
            *softcap = true;
        }
    }
    let mut promoted_lazy = promoted.clone();
    promoted_lazy
        .input_score_attention_mechanism
        .as_mut()
        .unwrap()
        .full_key_tiles
        .as_mut()
        .unwrap()
        .evaluates_input_dependencies = false;
    assert_eq!(
        workspace(&promoted, &r, 32, 16, 1000).unwrap(),
        workspace(&promoted_lazy, &r, 32, 16, 1000).unwrap()
    );
    // Force an interior peak: a large first FFN is consumed by the second
    // attention frontier. Request-global conversion and cache allowances must
    // overlap that peak, not just the smaller trailing output projection.
    let mut interior = e.clone();
    let topology = interior.execution_topology.as_mut().unwrap();
    topology.selected_parameter_promotion_bytes = Some(0);
    if let crate::execution_topology::FeedForwardTopology::Gated {
        intermediate_size,
        projections,
    } = &mut topology.layers[0].feed_forward
    {
        *intermediate_size = 16_384;
        projections[0].output = 16_384;
        projections[1].output = 16_384;
        projections[2].input = 16_384;
    }
    let base = workspace(&interior, &r, 32, 16, 0)
        .unwrap()
        .upper_bytes
        .unwrap();
    let with_state = workspace(&interior, &r, 32, 16, 1000)
        .unwrap()
        .upper_bytes
        .unwrap();
    assert_eq!(with_state - base, 3000); // replacement plus promoted state/replacement
    interior
        .execution_topology
        .as_mut()
        .unwrap()
        .selected_parameter_promotion_bytes = Some(120_000);
    let with_parameters = workspace(&interior, &r, 32, 16, 0)
        .unwrap()
        .upper_bytes
        .unwrap();
    assert_eq!(with_parameters - base, 160_000); // six layers, eight calibrated sets

    // Old full-key facts describe local tile retention only, not upstream eval.
    let mut wire = serde_json::to_value(e.input_score_attention_mechanism.unwrap()).unwrap();
    wire["full_key_tiles"]
        .as_object_mut()
        .unwrap()
        .remove("evaluates_input_dependencies");
    let old: InputScoreAttentionMechanism = serde_json::from_value(wire).unwrap();
    assert!(!old.full_key_tiles.unwrap().evaluates_input_dependencies);
}

#[test]
fn recurrent_workspace_retains_known_output_and_unknown_scan_tail() {
    use crate::execution_topology::*;
    let mut r = request();
    let mut topology = generic_topology();
    topology.layers[0].mixer = TokenMixerTopology::GatedDelta {
        scan: None,
        value_heads: 16,
        key_width: 128,
        value_width: 128,
        convolution_channels: 6144,
        kernel: 4,
        projections: vec![
            ProjectionTopology {
                shared_affine_gather_companions: 0,
                arithmetic: oi_kit_inference_nn::LinearArithmetic::Native,
                input: 32,
                output: 6144,
                parameter: "qkv".into(),
                format: oi_kit_inference_checkpoint::LinearFormat::Dense,
                bias: false,
            },
            ProjectionTopology {
                shared_affine_gather_companions: 0,
                input: 2048,
                arithmetic: oi_kit_inference_nn::LinearArithmetic::Native,
                output: 32,
                parameter: "out".into(),
                format: oi_kit_inference_checkpoint::LinearFormat::Dense,
                bias: false,
            },
        ],
    };
    r.domains[0].executions[0].execution_topology = Some(topology);
    let report = estimate_generation_memory(&r).unwrap();
    let workspace = &report.domains[0].phases[0].workspace;
    // Eight prefill rows of FP32 scan output exist even with opaque scratch.
    assert!(workspace.lower_bytes >= 8 * 16 * 128 * 4);
    assert_eq!(workspace.upper_bytes, None);
    assert_ne!(report.domains[0].fit, MemoryFit::LikelyFit);
}

#[test]
fn iterative_forecast_includes_whole_canvas_after_zero_cache_growth() {
    use crate::{
        execution_topology::IterativeWorkspaceTopology,
        memory_forecast::{estimate_continuation_memory, ContinuationMemoryPlan},
    };
    let mut request = request();
    request.input = oi_kit_inference_core::InputTokenCount::text(3);
    request.max_output_tokens = Some(1);
    request.forecast_output_tokens = 1;
    let mut topology = generic_topology();
    topology.iterative = Some(IterativeWorkspaceTopology {
        uses_retained_layer_windows: false,
        context_returns_hidden_states: false,
        query_rows: 16,
        conditioning: Vec::new(),
        intermediate_size: 64,
        score_buffer_copies: 8,
    });
    request.domains[0].executions[0].execution_topology = Some(topology);
    // The same three-token prompt is encoded irrespective of canvas width.
    let forecast = estimate_generation_memory(&request).unwrap();
    let mut wider = request.clone();
    wider.domains[0].executions[0]
        .execution_topology
        .as_mut()
        .unwrap()
        .iterative
        .as_mut()
        .unwrap()
        .query_rows *= 2;
    let wide_forecast = estimate_generation_memory(&wider).unwrap();
    let phases = &forecast.domains[0].phases;
    let wide_phases = &wide_forecast.domains[0].phases;
    for (phase, wider) in phases.iter().zip(wide_phases) {
        match phase.phase {
            MemoryPhase::Prefill => assert_eq!(phase.workspace, wider.workspace),
            MemoryPhase::Decode => {
                assert!(wider.workspace.upper_bytes > phase.workspace.upper_bytes)
            }
            _ => {}
        }
    }
    // Context-only hidden output is independent of the model vocabulary,
    // while generation still reads and processes every canvas score row.
    let mut hidden = request.clone();
    let topology = hidden.domains[0].executions[0]
        .execution_topology
        .as_mut()
        .unwrap();
    topology
        .iterative
        .as_mut()
        .unwrap()
        .context_returns_hidden_states = true;
    let hidden_phases = estimate_generation_memory(&hidden)
        .unwrap()
        .domains
        .remove(0)
        .phases;
    let topology = hidden.domains[0].executions[0]
        .execution_topology
        .as_mut()
        .unwrap();
    topology.vocabulary_size *= 2;
    topology.output.output = topology.vocabulary_size;
    let larger = estimate_generation_memory(&hidden)
        .unwrap()
        .domains
        .remove(0)
        .phases;
    for ((original, hidden), larger) in phases.iter().zip(hidden_phases).zip(larger) {
        match original.phase {
            MemoryPhase::Prefill => {
                assert!(hidden.workspace.upper_bytes < original.workspace.upper_bytes);
                assert_eq!(larger.workspace, hidden.workspace);
            }
            MemoryPhase::Decode => {
                assert_eq!(hidden.workspace, original.workspace);
                assert!(larger.workspace.upper_bytes > hidden.workspace.upper_bytes);
            }
            _ => {}
        }
    }
    // Explicit refinement and the cold decode envelope describe the same
    // attention call from opposite sides of the tentative canvas append.
    let pool = &request.domains[0];
    let cold = phase(pool, &request, MemoryPhase::Decode, 3, 1).unwrap();
    let explicit = phase(pool, &request, MemoryPhase::Refinement, 3 + 16, 16).unwrap();
    assert_eq!(cold.workspace, explicit.workspace);
    // A native score estimate overlaps only the matching iterative owner.
    // The independently retained transition storage remains through commit.
    let refinement_phases = |request, shared, total| {
        let plan = crate::memory_forecast::RefinementMemoryPlan {
            canvas_positions: 16u32.try_into().unwrap(),
            vocabulary_size: 128u32.try_into().unwrap(),
            shared_score_bytes_per_entry: shared,
            bytes_per_vocabulary_entry: total,
            stability_history: 0,
        };
        let report = crate::memory_forecast::estimate_refinement_memory(request, &plan).unwrap();
        let phases = &report.domains[0].phases;
        let upper = |kind| {
            phases
                .iter()
                .find(|p| p.phase == kind)
                .unwrap()
                .total
                .upper_bytes
        };
        (
            upper(MemoryPhase::Refinement),
            upper(MemoryPhase::RefinementCommit),
        )
    };
    for (native, shared) in [(16, 16), (64, 44)] {
        let total = MemoryBytes::exact(native + 64);
        let (sum, commit) = refinement_phases(&request, 0, total.clone());
        let (merged, merged_commit) = refinement_phases(&request, native, total.clone());
        assert_eq!(sum.unwrap() - merged.unwrap(), shared * 16 * 128);
        assert_eq!(commit, merged_commit);
        assert_eq!(
            refinement_phases(&hidden, 0, total.clone()),
            refinement_phases(&hidden, native, total)
        );
    }
    assert_eq!(
        refinement_phases(&request, 64, MemoryBytes::unknown("native scratch")).0,
        None
    );
    let plan = ContinuationMemoryPlan {
        current_positions: 3,
        additional_input_tokens: 0,
        query_tokens: 16,
        current_state: MemoryBytes::estimated(0, 1_000_000, "fixture cache capacity"),
        peak_state: MemoryBytes::estimated(0, 1_000_000, "fixture cache capacity"),
    };
    let forecast = estimate_continuation_memory(&request, &plan).unwrap();
    assert_eq!(forecast.requested_positions, 3);
    let phases = &forecast.domains[0].phases;
    assert_eq!(phases.len(), 2);
    assert_eq!(phases[0].workspace, MemoryBytes::exact(0));
    // A one-token output horizon still retains scores for all sixteen positions.
    assert!(phases[1].workspace.upper_bytes.unwrap() >= 16 * 128 * 4 * 8);
    assert!(phases[1].workspace.lower_bytes >= 16 * 128 * 4);
}
