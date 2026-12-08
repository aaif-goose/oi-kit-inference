//! A selection failure on the sampling rank reaches the other pipeline rank.
use std::{
    io::Write as _,
    path::Path,
    time::{Duration, Instant},
};

use oi_kit_inference_backend_mlx::{backend::MlxBackend, native::MlxSessionMechanisms};
use oi_kit_inference_core::{
    backend::SampledTokenFailure,
    communication::{CommunicationCompletionPolicy, PipelineActivationDtype},
    BackendFailure, BackendFailureKind, CompletionCancellationMode, GenerationConfigOverrides,
    ModelLoadOptions, ModelRuntime, ParallelRankTopology, ParallelTopology, TextGeneration,
    TextGenerationConfig, TokenFilter, TokenOutput,
};
use oi_kit_inference_runtime::{NormalizedLoadRequest, ParallelLoadRequest, PipelineWireContract};
use safemlx::{
    distributed::{self, Backend},
    Device, DeviceType, Stream,
};

const WORKER: &str = "OI_KIT_INFERENCE_SAMPLING_FAILURE_RING_WORKER";
const VOCABULARY: usize = 64;
const PROMPT: [u32; 3] = [3, 10, 17];
/// Bound of every collective wait. A rank that waited for a token the
/// sampling rank never contributed would fail only after this deadline.
const COMPLETION: Duration = Duration::from_secs(20);

fn write_checkpoint(root: &Path) {
    let config = serde_json::json!({"model_type":"qwen2", "hidden_size":16,
        "num_hidden_layers":2, "intermediate_size":32, "num_attention_heads":4,
        "num_key_value_heads":2, "rms_norm_eps":0.00001, "vocab_size":VOCABULARY,
        "eos_token_id":63, "max_position_embeddings":1024, "tie_word_embeddings":false});
    std::fs::write(
        root.join("config.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    let resolved =
        oi_kit_inference_architectures::configuration::resolve_model_config(&config).unwrap();
    let checkpoint = resolved.architecture.checkpoint();
    let mut data = vec![];
    let mut header = serde_json::Map::new();
    for tensor in checkpoint.common_tensors.iter().chain(
        checkpoint
            .layout_groups
            .iter()
            .filter_map(|group| group.variants.first())
            .flat_map(|variant| &variant.tensors),
    ) {
        let start = data.len();
        for index in 0..tensor.shape.iter().product::<usize>() {
            let value = if tensor.key.contains("norm") {
                1.0f32
            } else {
                (((index * 17 + tensor.key.len() * 7) % 101) as f32 - 50.0) * 0.003
            };
            data.extend_from_slice(&value.to_le_bytes());
        }
        header.insert(
            tensor.key.clone(),
            serde_json::json!({"dtype":"F32", "shape":tensor.shape,
            "data_offsets":[start,data.len()]}),
        );
    }
    let mut header = serde_json::to_vec(&header).unwrap();
    while !header.len().is_multiple_of(8) {
        header.push(b' ');
    }
    let mut weights = std::fs::File::create(root.join("model.safetensors")).unwrap();
    weights
        .write_all(&(header.len() as u64).to_le_bytes())
        .unwrap();
    weights.write_all(&header).unwrap();
    weights.write_all(&data).unwrap();
}

fn greedy(tokens: usize) -> TextGenerationConfig {
    TextGenerationConfig::new(
        oi_kit_inference_core::resolve_generation_config(
            None,
            GenerationConfigOverrides {
                temperature: Some(0.0),
                max_new_tokens: Some(tokens),
                ..Default::default()
            },
        )
        .unwrap(),
    )
}

fn sampled_token_failure(error: &BackendFailure) -> Option<SampledTokenFailure> {
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(current) = source {
        if let Some(failure) = current.downcast_ref::<SampledTokenFailure>() {
            return Some(*failure);
        }
        source = current.source();
    }
    None
}

#[test]
fn sampling_failure_ring_worker() {
    let Some(directory) = std::env::var_os(WORKER) else {
        return;
    };
    let directory = Path::new(&directory);
    let world = distributed::init(true, Backend::Ring).unwrap();
    assert_eq!(world.size(), 2);
    let rank = world.rank();
    let stream = Stream::new_with_device(&Device::new(DeviceType::Cpu, 0));
    let backend =
        oi_kit_inference_backend_mlx::native::distributed_backend(&stream, &stream, &world);
    let topology = ParallelTopology::new(1, 2, 1, 1).unwrap();
    let parallel = ParallelLoadRequest::new(
        ParallelRankTopology::new(topology, rank).unwrap(),
        PipelineWireContract::new(PipelineActivationDtype::Float32),
        1,
        32,
        CommunicationCompletionPolicy::new(
            COMPLETION,
            CompletionCancellationMode::QuarantineUntilComplete,
        )
        .unwrap(),
    )
    .unwrap();
    let options = ModelLoadOptions::new(
        NormalizedLoadRequest::default()
            .with_parallel_execution(parallel)
            .unwrap(),
    )
    .with_placement(
        oi_kit_inference_backend_mlx::backend::DeviceAssignment::new(DeviceType::Cpu, 0),
    );
    let loaded = oi_kit_inference_core::load_model::<
        MlxBackend<'_>,
        _,
        oi_kit_inference_runtime::ModelLoadFacts<_>,
    >(
        &backend,
        directory,
        &oi_kit_inference_architectures::configuration::MODEL_CONFIGURATIONS,
        options,
    )
    .unwrap();
    type Session<'a> = oi_kit_inference_runtime::text_session_driver::PreparedTextDriver<
        MlxBackend<'a>,
        MlxSessionMechanisms,
    >;
    let mut runtime = ModelRuntime::<_, _>::install::<Session<'_>>(backend, loaded).unwrap();

    // The filter is valid on its own but permits only an ID beyond the
    // model's output width, so the sampling rank fails to select a token
    // after its forward, while the other rank only receives.
    let mut beyond_output = vec![false; VOCABULARY + 16];
    beyond_output[VOCABULARY + 8] = true;
    let filter = TokenFilter::allowed(beyond_output).unwrap();
    let started = Instant::now();
    let Some(Err(error)) =
        TextGeneration::with_token_filter(&mut runtime, PROMPT.to_vec(), greedy(4), filter)
            .unwrap()
            .next()
    else {
        panic!("rank {rank}: the first step must report the selection failure");
    };
    let elapsed = started.elapsed();
    assert!(
        elapsed < COMPLETION / 2,
        "rank {rank} terminated after {elapsed:?}, not before the collective deadline: {error}"
    );
    assert_eq!(error.kind(), BackendFailureKind::InvalidInput, "{error}");
    let received = sampled_token_failure(&error);
    let sampling_rank = topology
        .rank_for(oi_kit_inference_core::ParallelCoordinates::new(0, 1, 0, 0))
        .unwrap();
    if rank == sampling_rank {
        assert_eq!(received, None, "{error}");
    } else {
        let received = received.unwrap_or_else(|| panic!("{error}"));
        assert_eq!(received.kind(), BackendFailureKind::InvalidInput);
    }

    // The failure left no collective unfinished: the next request runs.
    runtime.reset().unwrap();
    let tokens = TextGeneration::new(&mut runtime, PROMPT.to_vec(), greedy(4))
        .unwrap()
        .map(|token| token.unwrap().token_id().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(tokens.len(), 4);
    std::fs::write(
        directory.join(format!("tokens-{rank}")),
        serde_json::to_vec(&tokens).unwrap(),
    )
    .unwrap();
}

#[test]
#[ignore = "spawns two local MLX Ring ranks and opens loopback sockets; run explicitly"]
fn native_pipeline_sampling_failure_terminates_both_ranks() {
    let directory = tempfile::tempdir().unwrap();
    write_checkpoint(directory.path());
    super::workers::run(
        "sampling_failure::sampling_failure_ring_worker",
        Duration::from_secs(90),
        |command, _rank| {
            command.env(WORKER, directory.path());
        },
    );
    let tokens = |rank: usize| -> Vec<u32> {
        serde_json::from_slice(
            &std::fs::read(directory.path().join(format!("tokens-{rank}"))).unwrap(),
        )
        .unwrap()
    };
    assert_eq!(tokens(0), tokens(1));
}
