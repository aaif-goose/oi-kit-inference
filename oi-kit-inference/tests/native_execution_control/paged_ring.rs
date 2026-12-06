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

const ARTIFACT: &str = "OI_KIT_INFERENCE_PAGED_RING_ARTIFACT";

#[test]
#[ignore = "opens MLX Ring ranks on loopback"]
fn pipeline_reads_rank_local_attention_during_refinement() {
    let (target, adapter) = speculative::shared_target::artifacts();
    let reference = speculative::shared_target::exercise(
        &target.0,
        &adapter.0,
        &MlxBackendFactory::default(),
        None,
    );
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
    let actual = speculative::shared_target::exercise(
        Path::new(&target),
        Path::new(&adapter),
        &factory,
        Some(parallel),
    );
    let reference: Vec<Vec<f32>> = serde_json::from_slice(
        &std::fs::read(Path::new(&target).join("reference-scores.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(actual.len(), reference.len());
    let mut error = 0f32;
    for (row, dense) in actual.iter().zip(&reference) {
        for (&a, &b) in row.iter().zip(dense) {
            assert!(a.is_finite() && b.is_finite());
            error = error.max((a - b).abs());
        }
    }
    assert!(error < 2e-5, "TP{tp}/PP{pp} rank {rank}: {error}");
    std::fs::write(
        Path::new(&target).join(format!("scores-{tp}-{pp}-{rank}")),
        format!(
            "TP{tp}/PP{pp} rank {rank}: {} target scores max error {error}",
            actual.len() * 64
        ),
    )
    .unwrap();
}

#[test]
#[ignore = "opens a two-rank MLX Ring on loopback"]
fn paged_forks_share_each_ranks_sealed_prefix() {
    let source = fixture(false);
    workers::run(
        "paged_ring::paged_fork_worker",
        Duration::from_secs(90),
        |command, _| {
            command.env(ARTIFACT, &source.0);
        },
    );
}

#[test]
fn paged_fork_worker() {
    let Some(path) = std::env::var_os(ARTIFACT) else {
        return;
    };
    let rank: usize = std::env::var("MLX_RANK").unwrap().parse().unwrap();
    let topology = ParallelTopology::new(2, 1, 1, 1).unwrap();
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
    // Each TP shard owns one KV head of four f32 values, in each of two layers.
    assert_eq!(snapshot_copies, [16; 4], "rank {rank} snapshot");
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
        assert_eq!(copies, [16; 4], "rank {rank} fork");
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

fn parallel_request(topology: ParallelTopology, rank: usize) -> ParallelLoadRequest {
    ParallelLoadRequest::new(
        ParallelRankTopology::new(topology, rank).unwrap(),
        PipelineWireContract::new(PipelineActivationDtype::Float32),
        1,
        32,
        CommunicationCompletionPolicy::new(
            Duration::from_secs(20),
            CompletionCancellationMode::QuarantineUntilComplete,
        )
        .unwrap(),
    )
    .unwrap()
}
