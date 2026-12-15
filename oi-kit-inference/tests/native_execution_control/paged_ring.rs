//! Two real Ring ranks exercise rank-local cache copying through the controlled facade.
use super::*;
use oi_kit_inference_core::{
    cache::copy_profiling::measure,
    communication::{CommunicationCompletionPolicy, PipelineActivationDtype},
    CompletionCancellationMode, ParallelRankTopology, ParallelTopology,
};
use oi_kit_inference_runtime::{ParallelLoadRequest, PipelineWireContract};
use std::time::Duration;

#[path = "../native_ring/workers.rs"]
mod workers;

use oi_kit_inference_core::decoding::AttentionInvocation;
use oi_kit_inference_runtime::speculative::conformance;

type ScoreTrace = (Vec<Vec<f32>>, Vec<(AttentionInvocation, Vec<f32>)>);

const ARTIFACT: &str = "OI_KIT_INFERENCE_PAGED_RING_ARTIFACT";

#[test]
#[ignore = "opens MLX Ring ranks on loopback"]
fn pipeline_reads_rank_local_attention_during_refinement() {
    let (target, adapter) = speculative::shared_target::artifacts();
    let reference = conformance::record(true, || {
        speculative::shared_target::exercise(
            &target.0,
            &adapter.0,
            &MlxBackendFactory::default(),
            None,
        )
    });
    let path = target.0.join("reference-scores.json");
    std::fs::write(&path, serde_json::to_vec(&reference).unwrap()).unwrap();
    for (tp, pp) in [(1, 2), (2, 1), (2, 2)] {
        workers::run_ranks(
            tp * pp,
            "paged_ring::shared_read_worker",
            Duration::from_secs(90),
            |command, _| {
                command
                    .env(ARTIFACT, &target.0)
                    .env("OI_KIT_SHARED_READ_ADAPTER", &adapter.0)
                    .env("OI_KIT_SHARED_READ_TP", tp.to_string())
                    .env("OI_KIT_SHARED_READ_PP", pp.to_string());
            },
        );
        for rank in 0..tp * pp {
            println!(
                "{}",
                std::fs::read_to_string(target.0.join(format!("scores-{tp}-{pp}-{rank}"))).unwrap()
            );
        }
    }
}

#[test]
fn shared_read_worker() {
    let Some(adapter) = std::env::var_os("OI_KIT_SHARED_READ_ADAPTER") else {
        return;
    };
    let target = std::env::var_os(ARTIFACT).unwrap();
    let rank = std::env::var("MLX_RANK").unwrap().parse().unwrap();
    let tp = std::env::var("OI_KIT_SHARED_READ_TP")
        .unwrap()
        .parse()
        .unwrap();
    let pp = std::env::var("OI_KIT_SHARED_READ_PP")
        .unwrap()
        .parse()
        .unwrap();
    let topology = ParallelTopology::new(tp, pp, 1, 1).unwrap();
    let parallel = parallel_request(topology, rank);
    let factory = MlxBackendFactory::default().with_world_backend("ring".parse().unwrap());
    let (targets, canvases) = conformance::record(false, || {
        speculative::shared_target::exercise(
            Path::new(&target),
            Path::new(&adapter),
            &factory,
            Some(parallel),
        )
    });
    let (reference_targets, reference_canvases): ScoreTrace = serde_json::from_slice(
        &std::fs::read(Path::new(&target).join("reference-scores.json")).unwrap(),
    )
    .unwrap();
    let max_error = |actual: &[f32], expected: &[f32]| {
        assert_eq!(actual.len(), expected.len());
        actual
            .iter()
            .zip(expected)
            .map(|(&a, &b)| {
                assert!(a.is_finite() && b.is_finite());
                (a - b).abs()
            })
            .fold(0., f32::max)
    };
    assert_eq!(targets.len(), 6);
    assert_eq!(targets.len(), reference_targets.len());
    let mut target_error = 0f32;
    for (row, reference) in targets.iter().zip(&reference_targets) {
        assert_eq!(row.len(), 64);
        target_error = target_error.max(max_error(row, reference));
    }
    // Eight paired runs including the stale prefix and its reference, one mode-switch proposal and four refinement canvases.
    let proposals = 8 * 6 + 1;
    assert_eq!(canvases.len(), proposals + 4);
    assert_eq!(canvases.len(), reference_canvases.len());
    let mut proposal_scores = 0;
    let mut proposal_error = 0f32;
    let mut canvas_error = 0f32;
    for ((invocation, scores), (expected_invocation, dense)) in
        canvases.iter().zip(&reference_canvases)
    {
        assert_eq!(invocation, expected_invocation);
        assert_eq!(scores.len(), 3 * 64);
        let error = max_error(scores, dense);
        if *invocation == AttentionInvocation::DRAFT {
            proposal_scores += scores.len();
            proposal_error = proposal_error.max(error);
        }
        canvas_error = canvas_error.max(error);
    }
    assert_eq!(proposal_scores, proposals * 3 * 64);
    let canvas_scores = canvases.len() * 3 * 64;
    let summary = format!(
        "TP{tp}/PP{pp} rank {rank}: 384 target scores max error {target_error}, {proposal_scores} raw draft scores max error {proposal_error}, {canvas_scores} refinement scores max error {canvas_error}"
    );
    assert!(target_error < 2e-5 && canvas_error < 2e-5, "{summary}");
    std::fs::write(
        Path::new(&target).join(format!("scores-{tp}-{pp}-{rank}")),
        summary,
    )
    .unwrap();
}

#[test]
#[ignore = "opens MLX Ring ranks on loopback"]
fn paged_forks_share_each_ranks_sealed_prefix() {
    let source = fixture(false);
    for (tp, pp) in [(2, 1), (1, 2), (2, 2)] {
        let configure = |command: &mut std::process::Command, _: usize| {
            command
                .env(ARTIFACT, &source.0)
                .env("OI_KIT_DRAFT_TP", tp.to_string())
                .env("OI_KIT_DRAFT_PP", pp.to_string());
        };
        let worker = "paged_ring::paged_fork_worker";
        let timeout = Duration::from_secs(90);
        if tp * pp == 2 {
            workers::run(worker, timeout, configure);
        } else {
            workers::run_ranks(tp * pp, worker, timeout, configure);
        }
    }
}

#[test]
fn paged_fork_worker() {
    let Some(path) = std::env::var_os(ARTIFACT) else {
        return;
    };
    let rank: usize = std::env::var("MLX_RANK").unwrap().parse().unwrap();
    let tp = std::env::var("OI_KIT_DRAFT_TP").unwrap().parse().unwrap();
    let pp = std::env::var("OI_KIT_DRAFT_PP").unwrap().parse().unwrap();
    let topology = ParallelTopology::new(tp, pp, 1, 1).unwrap();
    let parallel = parallel_request(topology, rank);
    let plan = ExecutionPlan::fully_resident(
        oi_kit_inference_core::DevicePlan::new("mlx", "cpu:0").unwrap(),
    )
    .with_topology(topology)
    .with_paged_state(oi_kit_inference_core::PagedStatePlan::new(2, 4 << 20, 0).unwrap());
    let factory = MlxBackendFactory::default().with_world_backend("ring".parse().unwrap());
    let (mut model, _) =
        LoadedModel::load_execution_plan(&factory, Path::new(&path), &plan, Some(parallel))
            .unwrap()
            .into_parts();
    let chat = model
        .prepare_chat(ChatTemplateRequest {
            messages: vec![serde_json::json!({"role":"user","content":"left right"})],
            add_generation_prompt: true,
            ..Default::default()
        })
        .unwrap();
    let settings = PreparedChatGenerationSettings {
        overrides: GenerationConfigOverrides {
            max_new_tokens: Some(4),
            temperature: Some(0.),
            ..Default::default()
        },
        ..Default::default()
    };
    let request = || GenerationRequest {
        input: PreparedChatInput::token_ids(&chat, vec![4; 17]),
        settings,
        output_mode: OutputMode::Text,
        caller_stop_sequences: &[],
        cancellation: Default::default(),
        control_handle: None,
        on_event: |_| {},
    };
    let expected = model.session().generate(request()).unwrap();
    let mut draft = model.begin_managed_draft(4.try_into().unwrap());
    let limits = DraftPrefillLimits {
        retained_bytes: 64 << 20,
        chunk: 4.try_into().unwrap(),
        tail: 1.try_into().unwrap(),
    };
    for n in [0, 4] {
        let step = model
            .advance_draft(
                &mut draft,
                request().input,
                settings,
                limits,
                &Default::default(),
            )
            .unwrap();
        assert_eq!((step.reused, step.computed), (n, 4), "{step:?}");
    }
    // Restoring eight positions would make the suffix fit the 32-token wire.
    // All entry points must reject the same full request before sampling.
    let oversized = || GenerationRequest {
        input: PreparedChatInput::token_ids(&chat, vec![4; 33]),
        ..request()
    };
    let ordinary = model.session().generate(oversized()).unwrap_err();
    let sibling = model
        .fork_draft(&draft, limits.retained_bytes)
        .unwrap()
        .unwrap();
    let resumed = model.generate_with_draft(oversized(), sibling).unwrap_err();
    assert_eq!(ordinary.to_string(), resumed.to_string());
    let sibling = model
        .fork_draft(&draft, limits.retained_bytes)
        .unwrap()
        .unwrap();
    assert!(model
        .session()
        .with_controlled_with_draft(oversized(), sibling, Default::default(), |_| panic!(
            "invalid prompt admitted"
        ))
        .is_err());
    let cancel = oi_kit_inference_core::GenerationCancellationToken::new();
    if rank == 0 {
        cancel.cancel();
    }
    let step = model
        .advance_draft(&mut draft, request().input, settings, limits, &cancel)
        .unwrap();
    assert_eq!(step.status, DraftStatus::Cancelled);
    let sibling = model
        .fork_draft(&draft, limits.retained_bytes)
        .unwrap()
        .unwrap();
    let (controlled, child) = model
        .session()
        .with_controlled_retaining_draft(
            request(),
            sibling,
            limits.retained_bytes,
            Default::default(),
            |control| control.run(),
        )
        .unwrap();
    assert_eq!(controlled.stats().draft_prefix_tokens, 8);
    assert_eq!(controlled.token_ids(), expected.token_ids());
    let mut stale = model
        .fork_draft(&draft, limits.retained_bytes)
        .unwrap()
        .unwrap();
    if rank == 0 {
        stale.trim_to(0);
    }
    let miss = model.generate_with_draft(request(), stale).unwrap();
    assert_eq!(miss.stats().draft_prefix_tokens, 0);
    assert_eq!(miss.token_ids(), expected.token_ids());
    let (actual, ordinary) = model
        .generate_retaining_draft(request(), draft, limits.retained_bytes)
        .unwrap();
    let mut ids = vec![4; 17];
    ids.extend_from_slice(expected.token_ids());
    let evaluated = ids.len() - 1;
    ids.extend([1, 2, 4, 1]);
    let follow_up = || GenerationRequest {
        input: PreparedChatInput::token_ids(&chat, ids.clone()),
        ..request()
    };
    let baseline = model.session().generate(follow_up()).unwrap();
    for handoff in [ordinary, child] {
        assert_eq!(handoff.status(), DraftStatus::Ready);
        assert_eq!(handoff.positions(), evaluated);
        let draft = handoff.into_draft();
        let sibling = model
            .fork_draft(&draft, limits.retained_bytes)
            .unwrap()
            .unwrap();
        let mut oversized_ids = ids.clone();
        oversized_ids.resize(33, 4);
        let oversized = || GenerationRequest {
            input: PreparedChatInput::token_ids(&chat, oversized_ids.clone()),
            ..request()
        };
        let rejected = model.session().generate(oversized()).unwrap_err();
        let resumed = model.generate_with_draft(oversized(), sibling).unwrap_err();
        assert_eq!(rejected.to_string(), resumed.to_string());
        let resumed = model.generate_with_draft(follow_up(), draft).unwrap();
        assert_eq!(resumed.stats().draft_prefix_tokens, evaluated);
        assert_eq!(resumed.token_ids(), baseline.token_ids());
    }
    let (_, declined) = model
        .generate_retaining_draft(
            request(),
            model.begin_draft(),
            if rank == 0 { 0 } else { limits.retained_bytes },
        )
        .unwrap();
    assert_eq!(declined.status(), DraftStatus::Budget);
    assert_eq!(declined.positions(), 0);
    assert_eq!(actual.stats().draft_prefix_tokens, 8);
    assert_eq!(actual.token_ids(), expected.token_ids());
    assert_eq!(actual.finish_reason(), expected.finish_reason());
    if pp > 1 {
        return;
    }
    let trace = TraceLimits {
        per_record_bytes: 16384,
        total_bytes: 65536,
    };
    let prepared = model
        .prepare_observed_token_ids(&chat, vec![4; 17], settings, CapturePlan::none(), trace)
        .unwrap();
    let mut run = model
        .start_controlled(
            prepared,
            &[],
            Default::default(),
            |_| ControlFlow::Continue(()),
            OutputMode::Text,
        )
        .unwrap();
    run.enable_snapshots(SnapshotLimits {
        max_snapshots: 1,
        max_branches: 2,
        retained_bytes: 64 << 20,
        cumulative_copy_bytes: 256 << 20,
    })
    .unwrap();
    run.force_next_token(1).unwrap();
    run.step(|_| ControlFlow::Continue(())).unwrap();
    let (saved, snapshot_copies) = measure(|| run.snapshot(|_| ControlFlow::Continue(())).unwrap());
    // Both the sealed pages and the partial tail are shared until mutation.
    assert!(
        snapshot_copies.is_empty(),
        "rank {rank} snapshot {snapshot_copies:?}"
    );
    let mut branches = Vec::new();
    for _ in 0..2 {
        let (branch, copies) = measure(|| {
            run.fork(
                &saved,
                GenerationBranchOptions {
                    trace_limits: trace,
                    capture_limits: None,
                    sampling: None,
                    intervention: None,
                },
                |_| ControlFlow::Continue(()),
            )
            .unwrap()
        });
        assert!(copies.is_empty(), "rank {rank} fork {copies:?}");
        branches.push(branch);
    }
    run.force_next_token(2).unwrap();
    run.step(|_| ControlFlow::Continue(())).unwrap();
    for branch in &mut branches {
        run.exchange(branch, |_| ControlFlow::Continue(())).unwrap();
        run.force_next_token(2).unwrap();
        run.step(|_| ControlFlow::Continue(())).unwrap();
        assert_eq!(run.token_ids(), [1, 2], "rank {rank}");
    }
}

#[test]
#[ignore = "opens MLX Ring ranks on loopback"]
fn tool_history_admission_agrees_across_ranks() {
    let source = tool_fixture();
    workers::run(
        "paged_ring::tool_history_worker",
        Duration::from_secs(90),
        |command, _| {
            command.env(ARTIFACT, &source.0);
        },
    );
}

#[test]
fn tool_history_worker() {
    let Some(path) = std::env::var_os(ARTIFACT) else {
        return;
    };
    let rank = std::env::var("MLX_RANK").unwrap().parse().unwrap();
    let topology = ParallelTopology::new(1, 2, 1, 1).unwrap();
    let parallel = parallel_request_with_limit(topology, rank, 1024);
    let factory = MlxBackendFactory::default().with_world_backend("ring".parse().unwrap());
    check_required_tool_events(Path::new(&path), &factory, Some(parallel));
}

fn parallel_request(topology: ParallelTopology, rank: usize) -> ParallelLoadRequest {
    parallel_request_with_limit(topology, rank, 32)
}

fn parallel_request_with_limit(
    topology: ParallelTopology,
    rank: usize,
    limit: i32,
) -> ParallelLoadRequest {
    ParallelLoadRequest::new(
        ParallelRankTopology::new(topology, rank).unwrap(),
        PipelineWireContract::new(PipelineActivationDtype::Float32),
        1,
        limit,
        CommunicationCompletionPolicy::new(
            Duration::from_secs(20),
            CompletionCancellationMode::QuarantineUntilComplete,
        )
        .unwrap(),
    )
    .unwrap()
}
