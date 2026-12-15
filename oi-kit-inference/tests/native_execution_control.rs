//! Small native CPU fixture through only the selected public facade.
use oi_kit_inference::{
    api::*,
    runtime::chat::{ChatTemplateRequest, ToolChoice},
};
use oi_kit_inference_backend_mlx::MlxBackendFactory;
use oi_kit_inference_core::{
    capture::*, execution_control::*, ExecutionPlan, GenerationConfigOverrides, SemanticEvent,
    SessionCapabilities,
};
use std::{
    io::Write,
    ops::ControlFlow,
    path::{Path, PathBuf},
};
use tokenizers::{
    decoders::byte_level::ByteLevel, models::wordlevel::WordLevel,
    pre_tokenizers::whitespace::Whitespace, AddedToken, Tokenizer,
};

struct Fixture(PathBuf);
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn fixture(fragments: bool) -> Fixture {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let root = std::env::temp_dir().join(format!(
        "oi-kit-inference-control-native-{}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    std::fs::create_dir(&root).unwrap();
    let fixture = Fixture(root);
    write_weights(&fixture.0);
    let mut vocabulary = (0..64)
        .map(|id| (format!("word{id}"), id))
        .collect::<std::collections::HashMap<_, _>>();
    for (id, token) in [
        (0, "[UNK]"),
        (1, if fragments { "Ã" } else { "left" }),
        (2, if fragments { "©" } else { "right" }),
        (63, "<|im_end|>"),
    ] {
        vocabulary.remove(&format!("word{id}"));
        vocabulary.insert(token.into(), id);
    }
    let words = WordLevel::builder()
        .vocab(vocabulary.into_iter().collect())
        .unk_token("[UNK]".into())
        .build()
        .unwrap();
    let mut tokenizer = Tokenizer::new(words);
    tokenizer.with_pre_tokenizer(Some(Whitespace));
    tokenizer.with_decoder(Some(ByteLevel::default()));
    tokenizer
        .add_special_tokens([AddedToken::from("<|im_end|>", true).normalized(false)])
        .unwrap();
    tokenizer
        .save(fixture.0.join("tokenizer.json"), false)
        .unwrap();
    std::fs::write(
        fixture.0.join("chat_template.jinja"),
        include_str!("fixtures/chat_templates/qwen2.5-7b-instruct-acbd9653.jinja"),
    )
    .unwrap();
    fixture
}
fn write_weights(root: &Path) {
    let config = serde_json::json!({"model_type":"qwen2", "hidden_size":16,
        "num_hidden_layers":2, "intermediate_size":32, "num_attention_heads":4,
        "num_key_value_heads":2, "rms_norm_eps":0.00001, "vocab_size":64,
        "eos_token_id":63, "max_position_embeddings":1024, "tie_word_embeddings":false});
    std::fs::write(
        root.join("config.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    let resolved =
        oi_kit_inference_architectures::configuration::resolve_model_config(&config).unwrap();
    write_tensor_plan(root, resolved.architecture.checkpoint());
}

fn glm_fixture(prediction: bool) -> Fixture {
    let root = fixture(false);
    let config = serde_json::json!({"model_type":"glm4_moe_lite", "hidden_size":64,
        "num_hidden_layers":2, "intermediate_size":128, "moe_intermediate_size":32,
        "num_attention_heads":4, "num_key_value_heads":4, "q_lora_rank":32,
        "kv_lora_rank":32, "qk_nope_head_dim":32, "qk_rope_head_dim":32, "v_head_dim":64,
        "num_nextn_predict_layers":usize::from(prediction), "first_k_dense_replace":1, "n_routed_experts":8, "n_shared_experts":1,
        "num_experts_per_tok":4, "n_group":1, "topk_group":1, "topk_method":"noaux_tc",
        "norm_topk_prob":true, "routed_scaling_factor":1.8, "rms_norm_eps":0.00001,
        "vocab_size":64, "max_position_embeddings":256, "tie_word_embeddings":false});
    std::fs::write(
        root.0.join("config.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    let resolved =
        oi_kit_inference_architectures::configuration::resolve_model_config(&config).unwrap();
    write_tensor_plan(&root.0, resolved.architecture.checkpoint());
    root
}

fn write_tensor_plan(
    root: &Path,
    checkpoint: &oi_kit_inference_checkpoint::schema::SafetensorsCheckpointPlan,
) {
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
            let value = if tensor.key.ends_with(".layer_scalar") {
                1.15f32
            } else if tensor.key.contains("norm") {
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
fn collect(
    records: &mut Vec<ControlledGenerationRecord>,
) -> impl FnMut(ControlledGenerationRecord) -> ControlFlow<()> + '_ {
    |record| {
        records.push(record);
        ControlFlow::Continue(())
    }
}
fn semantics(records: &[ControlledGenerationRecord]) -> Vec<SemanticEvent> {
    records
        .iter()
        .filter_map(|record| match &record.generation.event {
            ObservedGenerationEvent::Semantic { event, .. } => Some(event.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn text_model_selection_fits_two_mib_worker() {
    const FIXTURE_PATH: &str = "OI_KIT_TEST_SELECTION_FIXTURE";
    let Some(path) = std::env::var_os(FIXTURE_PATH) else {
        let root = fixture(false);
        // A stack overflow aborts the process before the worker can be joined.
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "text_model_selection_fits_two_mib_worker",
                "--nocapture",
            ])
            .env(FIXTURE_PATH, &root.0)
            .status()
            .unwrap();
        assert!(status.success(), "selection worker exited with {status}");
        return;
    };

    std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(move || {
            let factory = MlxBackendFactory::default();
            let plan = ExecutionPlan::fully_resident(
                oi_kit_inference_core::DevicePlan::new("mlx", "cpu:0").unwrap(),
            );
            let artifact = inspect_artifact(&ArtifactSource::new(path)).unwrap();
            let prepared = PreparedTextModel::from_artifact(artifact, Default::default()).unwrap();
            let mut selected = prepared
                .select_execution_plan(&factory, &plan, None)
                .unwrap();
            assert!(selected.inspect(Default::default()).is_loadable());
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
#[cfg_attr(
    feature = "metal",
    ignore = "run the CPU fixture with --no-default-features --features mlx; Metal-enabled MLX initialization needs an accessible GPU"
)]
fn native_cpu_facade_restores_and_forks_sampled_partial_text_without_reopening_artifacts() {
    native_facade("cpu:0", false, false);
}

#[test]
#[cfg_attr(
    feature = "metal",
    ignore = "run with --no-default-features --features mlx for CPU-only native initialization"
)]
fn native_cpu_controlled_text_restores_and_forks_without_semantic_support() {
    native_facade("cpu:0", true, false);
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
#[ignore = "requires an accessible Metal device; run explicitly on a GPU worker"]
fn native_metal_facade_restores_and_forks_sampled_partial_text() {
    native_facade("metal:0", false, false);
}

#[test]
#[cfg_attr(feature = "metal", ignore = "requires accessible Metal initialization")]
fn native_paged_facade_restores_and_forks_sampled_partial_text() {
    native_facade(
        if cfg!(feature = "metal") {
            "metal:0"
        } else {
            "cpu:0"
        },
        false,
        true,
    );
}

fn native_facade(device: &str, text: bool, paged: bool) {
    let root = fixture(true);
    if text {
        std::fs::write(
            root.0.join("chat_template.jinja"),
            "{% for m in messages %}{{ m.content }}{% endfor %} reply: ",
        )
        .unwrap();
    }
    let execution = ExecutionPlan::fully_resident(
        oi_kit_inference_core::DevicePlan::new("mlx", device).unwrap(),
    )
    .with_required_session_capabilities(SessionCapabilities::new(true, true, true));
    let execution = if paged {
        execution.with_paged_state(
            oi_kit_inference_core::PagedStatePlan::new(2, 4 << 20, 4 << 20).unwrap(),
        )
    } else {
        execution
    };
    let (mut model, _) =
        LoadedModel::load_execution_plan(&MlxBackendFactory::default(), &root.0, &execution, None)
            .unwrap()
            .into_parts();
    let chat = model
        .prepare_chat(ChatTemplateRequest {
            messages: vec![serde_json::json!({"role":"user", "content":"hello"})],
            tools: if text {
                vec![]
            } else {
                vec![
                    serde_json::json!({"type":"function", "function":{"name":"lookup",
            "parameters":{"type":"object", "properties":{}, "additionalProperties":false}}}),
                ]
            },
            tool_choice: ToolChoice::None,
            add_generation_prompt: true,
            ..Default::default()
        })
        .unwrap();
    let settings = PreparedChatGenerationSettings {
        overrides: GenerationConfigOverrides {
            temperature: Some(0.7),
            max_new_tokens: Some(8),
            ..Default::default()
        },
        // Fixed fixture seed keeps later unconstrained draws in printable tokens;
        // byte-fragment choices above are intentional and checked separately.
        seed: 17,
        ..Default::default()
    };
    let trace = TraceLimits {
        per_record_bytes: 16384,
        total_bytes: 65536,
    };
    let prepared = model.prepare_controlled_chat(&chat, settings).unwrap();
    // Two full-attention layers, each with two KV heads of four f32 values.
    let prompt_positions = prepared.prompt_token_ids().len();
    let check_cache_copies = |copies: Vec<u64>| {
        if paged {
            assert!(prompt_positions > 2);
            let tails = if prompt_positions % 2 == 1 {
                vec![32; 4]
            } else {
                Vec::new()
            };
            assert_eq!(
                copies, tails,
                "native copies from a {prompt_positions}-position boundary"
            );
        }
    };
    // Every subsequent action must use the resident prepared model and tokenizer.
    std::fs::remove_file(root.0.join("model.safetensors")).unwrap();
    std::fs::remove_file(root.0.join("tokenizer.json")).unwrap();
    let mut records = vec![];
    let mut run = if text {
        assert!(matches!(
            chat.semantic_support(),
            oi_kit_inference::runtime::chat::SemanticSupport::Unsupported { .. }
        ));
        model.start_controlled(
            prepared,
            &[],
            Default::default(),
            collect(&mut records),
            oi_kit_inference::api::OutputMode::Text,
        )
    } else {
        model.start_controlled(
            prepared,
            &[],
            Default::default(),
            collect(&mut records),
            oi_kit_inference::api::OutputMode::Semantic,
        )
    }
    .unwrap();
    run.enable_snapshots(SnapshotLimits {
        max_snapshots: 2,
        max_branches: 1,
        retained_bytes: 64 << 20,
        cumulative_copy_bytes: 256 << 20,
    })
    .unwrap();
    run.force_next_token(1).unwrap();
    run.step(collect(&mut records)).unwrap();
    run.force_next_token(2).unwrap();
    let (partial, copies) = oi_kit_inference_core::cache::copy_profiling::measure(|| {
        run.snapshot(collect(&mut records)).unwrap()
    });
    check_cache_copies(copies);
    assert_eq!(partial.metadata().pending_forced_token, Some(2));
    let before = records.len();
    run.run(collect(&mut records)).unwrap();
    let baseline = run.token_ids().to_vec();
    let text = semantics(&records[before..]);
    assert!(text.contains(&SemanticEvent::TextDelta("é".into())));
    let copied_before_restore = run.snapshot_usage().unwrap().cumulative_copy_bytes;
    run.restore(&partial, collect(&mut records)).unwrap();
    assert!(run.snapshot_usage().unwrap().cumulative_copy_bytes > copied_before_restore);
    let before = records.len();
    run.run(collect(&mut records)).unwrap();
    assert_eq!(run.token_ids(), baseline);
    assert_eq!(semantics(&records[before..]), text);
    let (mut branch, copies) = oi_kit_inference_core::cache::copy_profiling::measure(|| {
        run.fork(
            &partial,
            GenerationBranchOptions {
                trace_limits: trace,
                #[cfg(feature = "tensor-capture")]
                capture_limits: None,
                sampling: None,
                #[cfg(feature = "tensor-capture")]
                intervention: None,
            },
            collect(&mut records),
        )
        .unwrap()
    });
    check_cache_copies(copies);
    run.exchange(&mut branch, collect(&mut records)).unwrap();
    let before = records.len();
    run.run(collect(&mut records)).unwrap();
    assert_eq!(run.token_ids(), baseline);
    assert_eq!(semantics(&records[before..]), text);
    run.exchange(&mut branch, collect(&mut records)).unwrap();
    assert_eq!(run.token_ids(), baseline);
    let copied_before_drop = run.snapshot_usage().unwrap().cumulative_copy_bytes;
    drop(branch);
    assert_eq!(run.snapshot_usage().unwrap().branches, 0);
    assert_eq!(
        run.snapshot_usage().unwrap().cumulative_copy_bytes,
        copied_before_drop
    );
}

#[allow(dead_code)]
#[path = "../examples/controlled_generate.rs"]
mod controlled_example;

#[test]
#[cfg_attr(
    feature = "metal",
    ignore = "run with --no-default-features --features mlx for CPU-only native initialization"
)]
fn complete_controlled_example_verifies_native_capture_restore_and_modified_branch() {
    let root = fixture(false);
    controlled_example::run_example(
        &root.0,
        "Explain gravity briefly.",
        oi_kit_inference_core::intervention::InterventionDtype::Float32,
    )
    .unwrap();
}

#[test]
#[cfg_attr(
    feature = "metal",
    ignore = "run with --no-default-features --features mlx for CPU-only native initialization"
)]
fn native_text_matches_ordinary_sampling_with_checkpoint_defaults_and_padded_logits() {
    text_matches_ordinary_sampling();
}

fn text_matches_ordinary_sampling() {
    text_matches_ordinary_sampling_with_policy(
        oi_kit_inference_core::ResidencyPlan::FullyResident,
        oi_kit_inference_core::WeightTransformationPlan::PreserveCheckpoint,
    );
}

fn text_matches_ordinary_sampling_with_policy(
    residency: oi_kit_inference_core::ResidencyPlan,
    transformation: oi_kit_inference_core::WeightTransformationPlan,
) {
    let root = fixture(false);
    // Keep the checkpoint's 64 logits positions but only 32 mapped tokenizer IDs.
    let path = root.0.join("tokenizer.json");
    let mut tokenizer: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    tokenizer["model"]["vocab"]
        .as_object_mut()
        .unwrap()
        .retain(|_, id| id.as_u64().unwrap() < 32);
    tokenizer["added_tokens"] = serde_json::json!([]);
    std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    // No EOS: compare the complete bounded continuation, including repeated draws.
    let path = root.0.join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    config.as_object_mut().unwrap().remove("eos_token_id");
    std::fs::write(path, serde_json::to_vec(&config).unwrap()).unwrap();
    std::fs::write(root.0.join("generation_config.json"), r#"{"do_sample":true,"temperature":1.7,"top_k":12,"top_p":0.9,"repetition_penalty":1.1,"max_new_tokens":12}"#).unwrap();
    std::fs::write(root.0.join("chat_template.jinja"), "{% for m in messages %}{{ m.content }}{% endfor %}{% if add_generation_prompt %} word3 word7{% endif %}").unwrap();
    let execution = ExecutionPlan::fully_resident(
        oi_kit_inference_core::DevicePlan::new("mlx", "cpu:0").unwrap(),
    )
    .with_residency(residency)
    .with_weight_transformation(transformation)
    .with_prepared_checkpoint_cache(
        oi_kit_inference_checkpoint::prepared_cache::PreparedCheckpointCachePolicy {
            directory: root.0.join("prepared"),
            max_bytes: 64 * 1024 * 1024,
        },
    );
    let (mut model, _) =
        LoadedModel::load_execution_plan(&MlxBackendFactory::default(), &root.0, &execution, None)
            .unwrap()
            .into_parts();
    for temperature in [0.0, 1.7] {
        let chat = model
            .prepare_chat(ChatTemplateRequest {
                messages: vec![serde_json::json!({"role":"user", "content":"word4 right"})],
                add_generation_prompt: true,
                ..Default::default()
            })
            .unwrap();
        let settings = PreparedChatGenerationSettings {
            overrides: GenerationConfigOverrides {
                temperature: Some(temperature),
                ..Default::default()
            },
            seed: 827,
            ..Default::default()
        };
        let trace = TraceLimits {
            per_record_bytes: 16384,
            total_bytes: 65536,
        };
        let prepared = model.prepare_controlled_chat(&chat, settings).unwrap();
        let prompt = prepared.prompt_token_ids().to_vec();
        assert_eq!(prompt, [4, 2, 3, 7]);
        let resolved = prepared.generation_config();
        assert_eq!(resolved.temperature, temperature);
        assert_eq!(resolved.top_k, 12);
        assert_eq!(resolved.top_p, 0.9);
        assert_eq!(resolved.repetition_penalty, 1.1);
        assert_eq!(resolved.max_new_tokens, Some(12));
        let baseline: Vec<_> = model
            .generate_tokens(
                prompt.clone(),
                oi_kit_inference_core::TextGenerationConfig::new(resolved).with_seed(settings.seed),
            )
            .unwrap()
            .take(12)
            .map(|token| token.unwrap().token_id().unwrap())
            .collect();
        assert!(baseline.iter().all(|id| *id < 32));
        model.reset().unwrap();
        let mut records = vec![];
        let mut run = model
            .start_controlled(
                prepared,
                &[],
                Default::default(),
                collect(&mut records),
                oi_kit_inference::api::OutputMode::Text,
            )
            .unwrap();
        assert!(run.force_next_token(32).is_err());
        assert!(run.force_next_token(63).is_err());
        run.run(collect(&mut records)).unwrap();
        assert_eq!(run.token_ids(), baseline);
        assert_eq!(
            run.finish_reason(),
            Some(oi_kit_inference_core::FinishReason::MaxTokens)
        );
        drop(run);
        let expected = model.decode(&baseline, true).unwrap();
        let actual: String = semantics(&records)
            .iter()
            .filter_map(|event| match event {
                SemanticEvent::TextDelta(text) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(actual, expected);
        model.reset().unwrap();
    }
}

#[path = "native_execution_control/speculative.rs"]
mod speculative;

#[path = "native_execution_control/candidate_domain.rs"]
mod candidate_domain;

#[test]
#[cfg_attr(
    feature = "metal",
    ignore = "run explicitly with accessible Metal initialization"
)]
fn prompt_cache_stores_share_generation_identity_cancellation_and_budget_contracts() {
    check_prompt_cache_contracts(fixture(false));
}

#[test]
#[cfg_attr(
    feature = "metal",
    ignore = "run explicitly with accessible Metal initialization"
)]
fn glm_compressed_cache_obeys_shared_execution_contracts() {
    check_prompt_cache_contracts(glm_fixture(false));
}

fn check_prompt_cache_contracts(root: Fixture) {
    let resident = ExecutionPlan::fully_resident(
        oi_kit_inference_core::DevicePlan::new("mlx", "cpu:0").unwrap(),
    );
    let paged = resident
        .clone()
        .with_paged_state(oi_kit_inference_core::PagedStatePlan::new(3, 4 << 20, 4 << 20).unwrap());
    let load = |plan| {
        LoadedModel::load_execution_plan(&MlxBackendFactory::default(), &root.0, plan, None)
            .unwrap()
            .into_parts()
            .0
    };
    let mut cold = load(&paged);
    let mut model = load(&paged);
    let chat=model.prepare_chat(ChatTemplateRequest {
        messages:vec![serde_json::json!({"role":"user","content":"left right left right left right left right"})],
        add_generation_prompt:true,..Default::default()
    }).unwrap();
    let tokens = model.encode(chat.rendered_prompt(), false).unwrap();
    let settings = PreparedChatGenerationSettings {
        prefill: PrefillChunkPolicy::Bounded(std::num::NonZeroUsize::new(3).unwrap()),
        overrides: GenerationConfigOverrides {
            temperature: Some(0.0),
            max_new_tokens: Some(4),
            ..Default::default()
        },
        ..Default::default()
    };
    let generate = |model: &mut LoadedModel<_, _>, ids: Vec<u32>, cancellation| {
        model.reset().unwrap();
        model
            .session()
            .generate(GenerationRequest {
                input: PreparedChatInput::token_ids(&chat, ids),
                output_mode: OutputMode::Text,
                settings,
                caller_stop_sequences: &[],
                cancellation,
                control_handle: None,
                on_event: |_| {},
            })
            .unwrap()
    };
    let mut ordinary = load(&resident);
    let error = ordinary
        .set_prompt_cache_store(
            "fixture-checkpoint",
            Box::new(MemoryPromptCacheStore::new(4 << 20)),
        )
        .unwrap_err();
    assert!(matches!(
        error,
        PreparedChatError::PromptCache(PromptCacheStoreError::Cache(
            oi_kit_inference_core::cache::PromptCacheError::PersistenceNotSelected
        ))
    ));
    assert!(ordinary.prompt_cache_store().is_none());
    let uncached = generate(&mut ordinary, tokens.clone(), Default::default());
    assert!(uncached.stats().prompt_cache.is_none());

    let stores: Vec<std::sync::Arc<dyn PromptCacheStore>> = vec![
        std::sync::Arc::new(MemoryPromptCacheStore::multi_entry(4 << 20)),
        std::sync::Arc::new(DirectoryPromptCacheStore::new(
            root.0.join("cache"),
            4 << 20,
        )),
    ];
    for store in stores {
        model
            .set_prompt_cache_store("fixture-checkpoint", Box::new(store.clone()))
            .unwrap();
        let emit = |_| ControlFlow::Continue(());
        let expected = generate(&mut cold, tokens.clone(), Default::default());
        let limits = SnapshotLimits {
            max_snapshots: 2,
            max_branches: 1,
            retained_bytes: 64 << 20,
            cumulative_copy_bytes: 256 << 20,
        };
        let prepared = model.prepare_controlled_chat(&chat, settings).unwrap();
        let mut run = model
            .start_controlled(prepared, &[], Default::default(), emit, OutputMode::Text)
            .unwrap();
        assert_eq!(run.prompt_cache_stats().unwrap().reused_tokens, 0);
        assert_eq!(run.prefill_chunk_tokens(), None);
        assert!(store.open().unwrap().is_none());
        run.enable_snapshots(limits).unwrap();
        let before_prefill = run.snapshot(emit).unwrap();
        run.step(emit).unwrap();
        assert_eq!(run.prefill_chunk_tokens(), Some(3));
        run.cancel(emit).unwrap();
        assert!(store.open().unwrap().is_none());
        drop(run);

        let prepared = model.prepare_controlled_chat(&chat, settings).unwrap();
        let mut run = model
            .start_controlled(prepared, &[], Default::default(), emit, OutputMode::Text)
            .unwrap();
        run.enable_snapshots(limits).unwrap();
        let empty = run.snapshot(emit).unwrap();
        let mut child = run
            .fork(
                &empty,
                GenerationBranchOptions {
                    trace_limits: TraceLimits {
                        per_record_bytes: 16 << 10,
                        total_bytes: 128 << 10,
                    },
                    capture_limits: None,
                    sampling: None,
                    intervention: None,
                },
                emit,
            )
            .unwrap();
        run.exchange(&mut child, emit).unwrap();
        run.resume(emit).unwrap();
        assert_eq!(run.token_ids(), expected.token_ids());
        assert!(store.open().unwrap().is_none());
        run.exchange(&mut child, emit).unwrap();
        drop(child);
        run.step(emit).unwrap();
        run.pause(emit).unwrap();
        run.resume(emit).unwrap();
        assert_eq!(run.token_ids(), expected.token_ids());
        assert!(store.open().unwrap().is_some());
        drop(run);

        let prepared = model.prepare_controlled_chat(&chat, settings).unwrap();
        let mut run = model
            .start_controlled(prepared, &[], Default::default(), emit, OutputMode::Text)
            .unwrap();
        assert!(run.prompt_cache_stats().unwrap().reused_tokens > 0);
        assert_eq!(run.position().execution_step, 0);
        run.enable_snapshots(limits).unwrap();
        let restored_prefix = run.snapshot(emit).unwrap();
        assert!(
            restored_prefix.metadata().retained_bytes > before_prefill.metadata().retained_bytes
        );
        run.run(emit).unwrap();
        assert_eq!(run.token_ids(), expected.token_ids());
        run.restore(&restored_prefix, emit).unwrap();
        run.resume(emit).unwrap();
        assert_eq!(run.token_ids(), expected.token_ids());
        let mut branch = run
            .fork(
                &restored_prefix,
                GenerationBranchOptions {
                    trace_limits: TraceLimits {
                        per_record_bytes: 16 << 10,
                        total_bytes: 128 << 10,
                    },
                    capture_limits: None,
                    sampling: None,
                    intervention: None,
                },
                emit,
            )
            .unwrap();
        run.exchange(&mut branch, emit).unwrap();
        run.resume(emit).unwrap();
        assert_eq!(run.token_ids(), expected.token_ids());
        drop(branch);
        let child = run.into_draft(limits.retained_bytes, None).unwrap();
        let mut follow_up = tokens.clone();
        follow_up.extend_from_slice(expected.token_ids());
        follow_up.push(1);
        let reference = generate(&mut cold, follow_up.clone(), Default::default());
        let resumed = model
            .generate_with_draft(
                GenerationRequest {
                    input: PreparedChatInput::token_ids(&chat, follow_up),
                    output_mode: OutputMode::Text,
                    settings,
                    caller_stop_sequences: &[],
                    cancellation: Default::default(),
                    control_handle: None,
                    on_event: |_| {},
                },
                child.into_draft(),
            )
            .unwrap();
        assert_eq!(
            resumed.stats().draft_prefix_tokens,
            tokens.len() + expected.token_ids().len() - 1
        );
        assert_eq!(resumed.token_ids(), reference.token_ids());

        let prepared = model.prepare_controlled_chat(&chat, settings).unwrap();
        let mut run = model
            .start_controlled(prepared, &[], Default::default(), emit, OutputMode::Text)
            .unwrap();
        run.cancel(emit).unwrap();
        assert!(store.open().unwrap().is_some());
        drop(run);
        store.clear().unwrap();
        let first = generate(&mut model, tokens.clone(), Default::default());
        assert_eq!(
            first.stats().prompt_cache.as_ref().unwrap().reused_tokens,
            0
        );
        assert!(
            model.prompt_cache_store().unwrap().retained_bytes() > 0,
            "stats={:?}, prefill={:?}",
            first.stats(),
            model.prefill_chunking_support()
        );
        let pinned = model.prompt_cache_store().unwrap().open().unwrap().unwrap();
        let saved_manifest = pinned.manifest().clone();
        let warm = generate(&mut model, tokens.clone(), Default::default());
        assert!(warm.stats().prompt_cache.as_ref().unwrap().reused_tokens > 0);
        let reused = warm.stats().prompt_cache.as_ref().unwrap().reused_tokens;
        assert_eq!(
            warm.stats().prefill_chunk_tokens,
            Some((tokens.len() - reused).min(3))
        );
        assert_eq!(warm.token_ids(), first.token_ids());
        assert_eq!(
            warm.token_ids(),
            generate(&mut cold, tokens.clone(), Default::default()).token_ids()
        );

        let mut extended = tokens.clone();
        extended.extend([1, 2, 1, 2]);
        let expected = generate(&mut cold, extended.clone(), Default::default());
        let reserved = PreparedChatGenerationSettings {
            prefill: PrefillChunkPolicy::AutomaticWithReserve {
                reserve_bytes: u64::MAX,
            },
            ..settings
        };
        let output = model
            .session()
            .generate(GenerationRequest {
                input: PreparedChatInput::token_ids(&chat, extended),
                output_mode: OutputMode::Text,
                settings: reserved,
                caller_stop_sequences: &[],
                cancellation: Default::default(),
                control_handle: None,
                on_event: |_| {},
            })
            .unwrap();
        assert_eq!(
            output.stats().prompt_cache.as_ref().unwrap().reused_tokens,
            reused
        );
        assert_eq!(output.stats().prefill_chunk_tokens, Some(1));
        assert_eq!(output.token_ids(), expected.token_ids());
        assert!(
            store
                .open()
                .unwrap()
                .unwrap()
                .manifest()
                .total_prefix_tokens
                > reused
        );
        let trace = TraceLimits {
            per_record_bytes: 16 << 10,
            total_bytes: 128 << 10,
        };
        for (settings, reuse) in [
            (settings, true),
            (
                PreparedChatGenerationSettings {
                    prefill: PrefillChunkPolicy::Unchunked,
                    ..settings
                },
                false,
            ),
        ] {
            model.reset().unwrap();
            let prepared = model
                .prepare_observed_token_ids(
                    &chat,
                    tokens.clone(),
                    settings,
                    CapturePlan::none(),
                    trace,
                )
                .unwrap();
            let observed = model
                .generate_observed(
                    prepared,
                    &[],
                    Default::default(),
                    |_| ControlFlow::Continue(()),
                    OutputMode::Text,
                )
                .unwrap();
            assert_eq!(observed.token_ids(), warm.token_ids());
            assert_eq!(
                observed
                    .stats()
                    .prompt_cache
                    .as_ref()
                    .map(|stats| stats.reused_tokens),
                reuse.then_some(if store.directory().is_none() {
                    reused
                } else {
                    0
                }),
            );
            let original = store
                .open_longest(&mut |manifest| {
                    Ok(manifest.prefix_sha256 == saved_manifest.prefix_sha256)
                })
                .unwrap()
                .unwrap();
            assert_eq!(original.manifest().blocks, saved_manifest.blocks);
        }
        // The existing checkpoint identity permits reuse across model loads.
        cold.set_prompt_cache_store("fixture-checkpoint", Box::new(store.clone()))
            .unwrap();
        let reloaded = generate(&mut cold, tokens.clone(), Default::default());
        assert!(
            reloaded
                .stats()
                .prompt_cache
                .as_ref()
                .unwrap()
                .reused_tokens
                > 0
        );
        assert_eq!(reloaded.token_ids(), warm.token_ids());
        cold.remove_prompt_cache_store();
        // Reject a mismatched digest atomically through both store implementations.
        let validation: Box<dyn PromptCacheStore> = if store.directory().is_some() {
            Box::new(DirectoryPromptCacheStore::new(
                root.0.join("invalid-cache"),
                4 << 20,
            ))
        } else {
            Box::new(MemoryPromptCacheStore::new(4 << 20))
        };
        let mut writer = validation
            .begin(
                1 << 20,
                &oi_kit_inference_core::cache::PromptCacheOptions::new(None, true).unwrap(),
            )
            .unwrap();
        for name in saved_manifest
            .blocks
            .iter()
            .map(|b| &b.shard)
            .chain(saved_manifest.state_tensors.iter().map(|s| &s.shard))
        {
            let mut bytes = Vec::new();
            std::io::Read::read_to_end(&mut pinned.open_shard(name).unwrap(), &mut bytes).unwrap();
            writer.put_shard(name, bytes).unwrap();
        }
        let mut invalid = saved_manifest.clone();
        invalid.blocks[0].payload_sha256 = "0".repeat(64);
        assert!(writer.commit(&invalid).is_err());
        assert!(validation.open().unwrap().is_none());
        assert_eq!(validation.retained_bytes(), 0);
        // A reader admitted before replacement remains usable, even after clear.
        model.prompt_cache_store().unwrap().clear().unwrap();
        if model.prompt_cache_store().unwrap().directory().is_none() {
            assert!(model.prompt_cache_store().unwrap().retained_bytes() > 0);
        }
        for block in &saved_manifest.blocks {
            let source = oi_kit_inference_runtime::RetainedCacheShard::from_reader(
                std::path::Path::new(&block.shard),
                pinned.open_shard(&block.shard).unwrap(),
                block.logical_bytes,
            )
            .unwrap();
            let mut first = vec![
                0;
                source
                    .metadata()
                    .info(&block.first_array)
                    .unwrap()
                    .data_offsets
                    .1
                    - source
                        .metadata()
                        .info(&block.first_array)
                        .unwrap()
                        .data_offsets
                        .0
            ];
            let mut second = vec![
                0;
                source
                    .metadata()
                    .info(&block.second_array)
                    .unwrap()
                    .data_offsets
                    .1
                    - source
                        .metadata()
                        .info(&block.second_array)
                        .unwrap()
                        .data_offsets
                        .0
            ];
            source
                .read_into(
                    &mut [
                        (&block.first_array, &mut first),
                        (&block.second_array, &mut second),
                    ],
                    Some(&block.payload_sha256),
                )
                .unwrap();
        }
        drop(pinned);
        assert_eq!(model.prompt_cache_store().unwrap().retained_bytes(), 0);
        let _ = generate(&mut model, tokens.clone(), Default::default());
        let mut extended = tokens.clone();
        extended.extend([1, 2, 1, 2]);
        let warm = generate(&mut model, extended.clone(), Default::default());
        assert!(warm.stats().prompt_cache.as_ref().unwrap().reused_tokens > 0);
        assert_eq!(
            warm.token_ids(),
            generate(&mut cold, extended.clone(), Default::default()).token_ids()
        );
        extended[0] = if extended[0] == 1 { 2 } else { 1 };
        let mismatch = generate(&mut model, extended.clone(), Default::default());
        assert_eq!(
            mismatch
                .stats()
                .prompt_cache
                .as_ref()
                .unwrap()
                .reused_tokens,
            0
        );
        assert_eq!(
            mismatch.token_ids(),
            generate(&mut cold, extended.clone(), Default::default()).token_ids()
        );
        model
            .set_prompt_cache_store("different-checkpoint", Box::new(store.clone()))
            .unwrap();
        let changed_identity = generate(&mut model, extended.clone(), Default::default());
        assert_eq!(
            changed_identity
                .stats()
                .prompt_cache
                .as_ref()
                .unwrap()
                .reused_tokens,
            0
        );
        assert_eq!(changed_identity.token_ids(), mismatch.token_ids());
        let preserved = store.open().unwrap().unwrap().manifest().clone();
        let cancellation = oi_kit_inference_core::GenerationCancellationToken::default();
        let signal = cancellation.clone();
        let cancelled = model
            .session()
            .generate(GenerationRequest {
                input: PreparedChatInput::token_ids(&chat, extended),
                output_mode: OutputMode::Text,
                settings,
                caller_stop_sequences: &[],
                cancellation,
                control_handle: None,
                on_event: move |event| {
                    if matches!(event, SemanticEvent::TextDelta(_)) {
                        signal.cancel();
                    }
                },
            })
            .unwrap();
        assert_eq!(
            cancelled.finish_reason(),
            oi_kit_inference_core::FinishReason::Cancelled
        );
        assert_eq!(store.open().unwrap().unwrap().manifest(), &preserved);
    }
    let shared = std::sync::Arc::new(MemoryPromptCacheStore::multi_entry(4 << 20));
    for reload in [false, true] {
        let mut loaded = LoadedModel::load_execution_plan_with_prompt_cache(
            &MlxBackendFactory::default(),
            &root.0,
            &resident,
            None,
            shared.clone(),
        )
        .unwrap()
        .into_parts()
        .0;
        let output = generate(&mut loaded, tokens.clone(), Default::default());
        let stats = output.stats().prompt_cache.as_ref().unwrap();
        assert_eq!(stats.reused_tokens > 0, reload);
        assert_eq!(output.token_ids(), uncached.token_ids());
    }
    model
        .set_prompt_cache_store(
            "fixture-checkpoint",
            Box::new(MemoryPromptCacheStore::new(1)),
        )
        .unwrap();
    let denied = generate(&mut model, tokens.clone(), Default::default());
    assert_eq!(model.prompt_cache_store().unwrap().retained_bytes(), 0);
    assert_eq!(
        denied.token_ids(),
        generate(&mut cold, tokens, Default::default()).token_ids()
    );
}

#[cfg(all(unix, feature = "distributed"))]
#[path = "native_execution_control/paged_ring.rs"]
mod paged_ring;

#[test]
#[cfg_attr(feature = "metal", ignore = "requires Metal initialization")]
fn unsent_drafts_share_prefixes_and_isolate_branches() {
    let root = fixture(false);
    let device = oi_kit_inference_core::DevicePlan::new("mlx", "cpu:0").unwrap();
    let plan = ExecutionPlan::fully_resident(device);
    let glm = glm_fixture(false);
    let (mut compressed, _) =
        LoadedModel::load_execution_plan(&MlxBackendFactory::default(), &glm.0, &plan, None)
            .unwrap()
            .into_parts();
    draft_conformance(&mut compressed);
    let persistent = plan
        .clone()
        .with_paged_state(oi_kit_inference_core::PagedStatePlan::new(4, 4 << 20, 4 << 20).unwrap())
        .with_prompt_cache_persistence(true);
    let (mut cached, _) =
        LoadedModel::load_execution_plan(&MlxBackendFactory::default(), &root.0, &persistent, None)
            .unwrap()
            .into_parts();
    cached
        .set_prompt_cache_store("fixture", Box::new(MemoryPromptCacheStore::new(4 << 20)))
        .unwrap();
    let chat = cached
        .prepare_chat(ChatTemplateRequest {
            messages: vec![serde_json::json!({"role":"user","content":"left right"})],
            add_generation_prompt: true,
            ..Default::default()
        })
        .unwrap();
    let mut draft = cached.begin_draft();
    let step = cached
        .advance_draft(
            &mut draft,
            PreparedChatInput::token_ids(&chat, vec![4; 512]),
            PreparedChatGenerationSettings {
                overrides: GenerationConfigOverrides {
                    max_new_tokens: Some(4),
                    ..Default::default()
                },
                ..Default::default()
            },
            DraftPrefillLimits {
                chunk: 4.try_into().unwrap(),
                tail: 1.try_into().unwrap(),
                retained_bytes: 4 << 20,
            },
            &Default::default(),
        )
        .unwrap();
    assert_eq!((step.status, step.computed), (DraftStatus::Pending, 4));
    let request = || GenerationRequest {
        input: PreparedChatInput::token_ids(&chat, vec![4; 5]),
        settings: PreparedChatGenerationSettings {
            overrides: GenerationConfigOverrides {
                temperature: Some(0.),
                max_new_tokens: Some(4),
                ..Default::default()
            },
            ..Default::default()
        },
        output_mode: OutputMode::Text,
        control_handle: None,
        cancellation: Default::default(),
        caller_stop_sequences: &[],
        on_event: |_| {},
    };
    // A longer matching entry exceeds a one-chunk budget. A stale
    // entry fits but has different content. Neither prevents fresh work.
    let longer = || {
        let mut r = request();
        r.input = PreparedChatInput::token_ids(&chat, vec![4; 17]);
        r.settings.prefill = PrefillChunkPolicy::Bounded(16.try_into().unwrap());
        r
    };
    cached.session().generate(longer()).unwrap();
    let hit = cached.session().generate(longer()).unwrap();
    assert_eq!(hit.stats().cached_prompt_tokens(), 16);
    for (id, budget) in [(4, draft.retained_bytes()), (5, 4 << 20)] {
        let mut fresh = cached.begin_draft();
        let step = cached
            .advance_draft(
                &mut fresh,
                PreparedChatInput::token_ids(&chat, vec![id; 512]),
                request().settings,
                DraftPrefillLimits {
                    chunk: 4.try_into().unwrap(),
                    tail: 1.try_into().unwrap(),
                    retained_bytes: budget,
                },
                &Default::default(),
            )
            .unwrap();
        assert_eq!(
            (step.status, step.reused, step.computed),
            (DraftStatus::Pending, 0, 4)
        );
        assert!(fresh.retained_bytes() <= budget);
    }
    let sibling = cached.fork_draft(&draft, 4 << 20).unwrap().unwrap();
    for (branch, controlled) in [(draft, false), (sibling, true)] {
        cached.prompt_cache_store().unwrap().clear().unwrap();
        let submitted = if controlled {
            cached
                .session()
                .with_controlled_with_draft(request(), branch, Default::default(), |c| c.run())
                .unwrap()
        } else {
            cached.generate_with_draft(request(), branch).unwrap()
        };
        let next = cached.session().generate(request()).unwrap();
        assert_eq!(next.stats().cached_prompt_tokens(), 4);
        assert_eq!(submitted.token_ids(), next.token_ids());
    }
    for plan in [
        plan.clone(),
        plan.with_paged_state(
            oi_kit_inference_core::PagedStatePlan::new(4, 4 << 20, 4 << 20).unwrap(),
        ),
    ] {
        let (mut model, _) =
            LoadedModel::load_execution_plan(&MlxBackendFactory::default(), &root.0, &plan, None)
                .unwrap()
                .into_parts();
        draft_conformance(&mut model);
    }
}

#[cfg(feature = "candle")]
#[test]
fn candle_unsent_drafts_share_prefixes_and_isolate_branches() {
    let root = fixture(false);
    for device in [
        "cpu:0",
        #[cfg(feature = "candle-metal")]
        "metal:0",
        #[cfg(feature = "candle-cuda")]
        "cuda:0",
    ] {
        let plan = ExecutionPlan::fully_resident(
            oi_kit_inference_core::DevicePlan::new("candle", device).unwrap(),
        );
        let factory =
            oi_kit_inference_backend_candle::CandleBackendFactory::for_device(plan.device())
                .unwrap();
        let (mut model, _) = LoadedModel::load_execution_plan(&factory, &root.0, &plan, None)
            .unwrap()
            .into_parts();
        draft_conformance(&mut model);
    }
}

fn draft_conformance<B, S>(model: &mut LoadedModel<B, S>)
where
    B: oi_kit_inference_core::TextGenerationBackend,
    S: oi_kit_inference_core::TextExecutionSession<B>
        + NativeTextStateSession<B>
        + oi_kit_inference_core::AutomaticPromptCacheSession<B>,
{
    let chat = model
        .prepare_chat(ChatTemplateRequest {
            messages: vec![serde_json::json!({
                "role": "user", "content": "left right left right left right left right"
            })],
            add_generation_prompt: true,
            ..Default::default()
        })
        .unwrap();
    let left = model.encode(chat.rendered_prompt(), false).unwrap();
    let mut right = left.clone();
    right[4..].fill(7);
    let settings = PreparedChatGenerationSettings {
        overrides: GenerationConfigOverrides {
            temperature: Some(0.0),
            max_new_tokens: Some(4),
            ..Default::default()
        },
        prefill: PrefillChunkPolicy::Bounded(4.try_into().unwrap()),
        ..Default::default()
    };
    let request = |ids| GenerationRequest {
        input: PreparedChatInput::token_ids(&chat, ids),
        settings,
        output_mode: OutputMode::Text,
        caller_stop_sequences: &[],
        cancellation: Default::default(),
        control_handle: None,
        on_event: |_| {},
    };
    let limits = DraftPrefillLimits {
        retained_bytes: 4 << 20,
        chunk: 4.try_into().unwrap(),
        tail: 1.try_into().unwrap(),
    };
    // Progress across successive renders, including a partial interval.
    // Send may race ahead of the next advance after an edit.
    let mut managed = model.begin_managed_draft(4.try_into().unwrap());
    for (length, expected) in [(4, 3), (6, 4), (9, 8)] {
        model
            .advance_draft(
                &mut managed,
                request(left[..length].to_vec()).input,
                settings,
                limits,
                &Default::default(),
            )
            .unwrap();
        assert_eq!(managed.positions(), expected);
        assert!(managed.retained_bytes() <= limits.retained_bytes);
    }
    let mut wider_tail = model
        .fork_draft(&managed, limits.retained_bytes)
        .unwrap()
        .unwrap();
    let step = model
        .advance_draft(
            &mut wider_tail,
            request(left[..9].to_vec()).input,
            settings,
            DraftPrefillLimits {
                tail: 4.try_into().unwrap(),
                ..limits
            },
            &Default::default(),
        )
        .unwrap();
    assert_eq!(
        (
            step.reused,
            step.computed,
            step.discarded,
            wider_tail.positions()
        ),
        (4, 1, 4, 5)
    );
    let step = model
        .advance_draft(
            &mut wider_tail,
            request(left[..1].to_vec()).input,
            settings,
            limits,
            &Default::default(),
        )
        .unwrap();
    assert_eq!((step.discarded, wider_tail.positions()), (5, 0));
    let immediate = model
        .fork_draft(&managed, limits.retained_bytes)
        .unwrap()
        .unwrap();
    let expected = model.session().generate(request(right.clone())).unwrap();
    let actual = model
        .generate_with_draft(request(right.clone()), immediate)
        .unwrap();
    assert_eq!(actual.stats().draft_prefix_tokens, 4);
    assert_eq!(actual.token_ids(), expected.token_ids());

    let deleted = model
        .advance_draft(
            &mut managed,
            request(left[..6].to_vec()).input,
            settings,
            limits,
            &Default::default(),
        )
        .unwrap();
    assert_eq!(
        (deleted.reused, deleted.computed, deleted.discarded),
        (4, 1, 4)
    );
    let revised = model
        .advance_draft(
            &mut managed,
            request(right.clone()).input,
            settings,
            limits,
            &Default::default(),
        )
        .unwrap();
    assert_eq!(
        (revised.reused, revised.computed, revised.discarded),
        (4, 4, 1)
    );
    let mut trimmed = model
        .fork_draft(&managed, limits.retained_bytes)
        .unwrap()
        .unwrap();
    let budget = trimmed.retained_bytes() - 1;
    assert!(trimmed.trim_to(budget) <= budget);
    assert_eq!(trimmed.matching_positions(&left), 0);
    assert_eq!(trimmed.matching_positions(&right), 8);
    assert_eq!(trimmed.trim_to(0), 0);
    let actual = model
        .generate_with_draft(request(right.clone()), managed)
        .unwrap();
    assert_eq!(actual.stats().draft_prefix_tokens, 8);
    assert_eq!(actual.token_ids(), expected.token_ids());

    let mut a = model.begin_draft();
    let step = model
        .advance_draft(
            &mut a,
            request(left.clone()).input,
            settings,
            limits,
            &Default::default(),
        )
        .unwrap();
    assert_eq!(step.computed, 4);
    assert!(model.fork_draft(&a, 0).unwrap().is_none());
    let mut b = model
        .fork_draft(&a, limits.retained_bytes)
        .unwrap()
        .unwrap();
    let cancel = oi_kit_inference_core::GenerationCancellationToken::new();
    cancel.cancel();
    assert_eq!(
        model
            .advance_draft(
                &mut b,
                request(right.clone()).input,
                settings,
                limits,
                &cancel
            )
            .unwrap()
            .status,
        DraftStatus::Cancelled
    );
    for (draft, ids) in [(&mut a, &left), (&mut b, &right)] {
        let step = model
            .advance_draft(
                draft,
                request(ids.clone()).input,
                settings,
                limits,
                &Default::default(),
            )
            .unwrap();
        assert_eq!((step.reused, step.computed), (4, 4));
    }
    // A replacement inside a completed prefix needs a fresh start. Its old
    // sibling remains usable with newly selected Send settings.
    let mut revision = model
        .fork_draft(&b, limits.retained_bytes)
        .unwrap()
        .unwrap();
    let changed = model
        .advance_draft(
            &mut revision,
            request(left.clone()).input,
            settings,
            limits,
            &Default::default(),
        )
        .unwrap();
    assert_eq!(
        (changed.discarded, changed.reused, changed.computed),
        (8, 0, 4)
    );
    let sampled = || {
        let mut r = request(left.clone());
        r.settings.overrides.temperature = Some(0.7);
        r.settings.seed = 13;
        r
    };
    for stop_early in [false, true] {
        let branch = model
            .fork_draft(&revision, limits.retained_bytes)
            .unwrap()
            .unwrap();
        let mut reference = None;
        for branch in [None, Some(branch)] {
            let cancellation = oi_kit_inference_core::GenerationCancellationToken::new();
            let mut events = Vec::new();
            let r = sampled();
            let request = GenerationRequest {
                input: r.input,
                settings: r.settings,
                output_mode: r.output_mode,
                caller_stop_sequences: r.caller_stop_sequences,
                control_handle: None,
                cancellation: cancellation.clone(),
                on_event: |event| {
                    events.push(event);
                    if stop_early {
                        cancellation.cancel();
                    }
                },
            };
            let output = if let Some(branch) = branch {
                model.generate_with_draft(request, branch).unwrap()
            } else {
                model.session().generate(request).unwrap()
            };
            let outcome = (output.token_ids().to_vec(), output.finish_reason(), events);
            if let Some(expected) = &reference {
                assert_eq!(expected, &outcome)
            } else {
                reference = Some(outcome)
            }
        }
    }
    let expected = model.session().generate(sampled()).unwrap();
    let actual = model
        .session()
        .generate_with_draft(sampled(), revision)
        .unwrap();
    assert_eq!(actual.token_ids(), expected.token_ids());
    assert_eq!(actual.finish_reason(), expected.finish_reason());
    let stale = model
        .fork_draft(&b, limits.retained_bytes)
        .unwrap()
        .unwrap();
    let expected = model.session().generate(request(right.clone())).unwrap();
    let actual = model.generate_with_draft(request(right), b).unwrap();
    assert_eq!(actual.stats().draft_prefix_tokens, 8);
    assert_eq!(expected.token_ids(), actual.token_ids());
    let expected = model.session().generate(request(left.clone())).unwrap();
    let fallback = model
        .generate_with_draft(request(left.clone()), stale)
        .unwrap();
    assert_eq!(fallback.stats().draft_prefix_tokens, 0);
    assert_eq!(fallback.token_ids(), expected.token_ids());
    let prepared = model.prepare_controlled_chat(&chat, settings).unwrap();
    let emit = |_| ControlFlow::Continue(());
    let mut run = model
        .start_controlled_with_draft(prepared, &[], Default::default(), emit, OutputMode::Text, a)
        .unwrap();
    assert_eq!(run.draft_prefix_tokens(), 8);
    run.run(emit).unwrap();
    assert_eq!(run.token_ids(), expected.token_ids());
    let controlled = run.into_draft(limits.retained_bytes, None).unwrap();
    let (generated, ordinary) = model
        .generate_retaining_draft(
            request(left.clone()),
            model.begin_managed_draft(limits.chunk),
            limits.retained_bytes,
        )
        .unwrap();
    assert_eq!(generated.token_ids(), expected.token_ids());
    let mut next = left;
    next.extend_from_slice(generated.token_ids());
    let evaluated = next.len() - 1; // The final sample is still pending.
    next.extend([1, 2, 1, 2, 1, 2]);
    let baseline = model.session().generate(request(next.clone())).unwrap();
    for handoff in [controlled, ordinary] {
        assert_eq!(handoff.status(), DraftStatus::Ready);
        assert_eq!(handoff.positions(), evaluated);
        assert!(handoff.retained_bytes() <= limits.retained_bytes);
        let mut draft = handoff.into_draft();
        let progress = model
            .advance_draft(
                &mut draft,
                request(next.clone()).input,
                settings,
                limits,
                &Default::default(),
            )
            .unwrap();
        assert_eq!(progress.reused, evaluated);
        let actual = model
            .generate_with_draft(request(next.clone()), draft)
            .unwrap();
        assert_eq!(
            actual.stats().draft_prefix_tokens,
            evaluated + progress.computed
        );
        assert_eq!(actual.token_ids(), baseline.token_ids());
        assert_eq!(actual.finish_reason(), baseline.finish_reason());
    }
}

#[test]
#[cfg_attr(feature = "metal", ignore = "requires Metal initialization")]
fn unsent_drafts_preserve_required_tool_events() {
    check_required_tool_events(&tool_fixture().0, &MlxBackendFactory::default(), None);
}

fn tool_fixture() -> Fixture {
    let root = fixture(false);
    // Byte-level tokens let the constraint engine complete any legal
    // fragment of the tool grammar, including the envelope and JSON keys.
    let mut alphabet = ByteLevel::alphabet().into_iter().collect::<Vec<_>>();
    alphabet.sort_unstable();
    let vocabulary = alphabet
        .into_iter()
        .enumerate()
        .map(|(id, ch)| (ch.to_string(), id as u32))
        .collect::<tokenizers::models::bpe::Vocab>();
    let mut tokenizer = Tokenizer::new(
        tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocabulary, Vec::new())
            .build()
            .unwrap(),
    );
    tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, false, false)));
    tokenizer.with_decoder(Some(ByteLevel::default()));
    tokenizer
        .add_special_tokens([AddedToken::from("<|im_end|>", true).normalized(false)])
        .unwrap();
    tokenizer
        .save(root.0.join("tokenizer.json"), false)
        .unwrap();
    let path = root.0.join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    config["vocab_size"] = tokenizer.get_vocab_size(true).into();
    config["eos_token_id"] = tokenizer.token_to_id("<|im_end|>").unwrap().into();
    std::fs::write(path, serde_json::to_vec(&config).unwrap()).unwrap();
    let resolved =
        oi_kit_inference_architectures::configuration::resolve_model_config(&config).unwrap();
    write_tensor_plan(&root.0, resolved.architecture.checkpoint());
    root
}

fn check_required_tool_events(
    root: &Path,
    factory: &MlxBackendFactory,
    parallel: Option<oi_kit_inference_runtime::ParallelLoadRequest>,
) {
    let plan = ExecutionPlan::fully_resident(
        oi_kit_inference_core::DevicePlan::new("mlx", "cpu:0").unwrap(),
    );
    let plan = match &parallel {
        Some(request) => plan.with_topology(request.rank().topology()),
        None => plan,
    };
    let rank = parallel
        .as_ref()
        .map(|request| request.rank().global_rank());
    let (mut model, _) = LoadedModel::load_execution_plan(factory, root, &plan, parallel)
        .unwrap()
        .into_parts();
    let chat = model
        .prepare_chat(ChatTemplateRequest {
            messages: vec![serde_json::json!({"role":"user", "content":"Call lookup."})],
            tools: vec![serde_json::json!({
                "type":"function",
                "function":{
                    "name":"lookup",
                    "parameters":{"type":"object","properties":{},"additionalProperties":false}
                }
            })],
            tool_choice: ToolChoice::Required,
            add_generation_prompt: true,
            ..Default::default()
        })
        .unwrap();
    let settings = PreparedChatGenerationSettings {
        overrides: GenerationConfigOverrides {
            temperature: Some(0.7),
            max_new_tokens: Some(128),
            ..Default::default()
        },
        seed: 17,
        ..Default::default()
    };
    let mut draft = model.begin_draft();
    let step = model
        .advance_draft(
            &mut draft,
            PreparedChatInput::rendered_prompt(&chat),
            settings,
            DraftPrefillLimits {
                chunk: 4.try_into().unwrap(),
                tail: 1.try_into().unwrap(),
                retained_bytes: 4 << 20,
            },
            &Default::default(),
        )
        .unwrap();
    assert_eq!(step.computed, 4);
    // Script a valid assistant turn through the actual sampler and parser.
    // The tiny fixture weights alone do not reliably choose a tool trigger.
    let call = model
        .encode(
            "<tool_call>\n{\"name\":\"lookup\",\"arguments\":{}}\n</tool_call>",
            false,
        )
        .unwrap();
    let mut baseline = None;
    for branch in [None, Some(draft)] {
        let prepared = model.prepare_controlled_chat(&chat, settings).unwrap();
        let mut records = Vec::new();
        let mut run = if let Some(branch) = branch {
            let session = model
                .start_controlled_with_draft(
                    prepared,
                    &[],
                    Default::default(),
                    collect(&mut records),
                    OutputMode::Semantic,
                    branch,
                )
                .unwrap();
            assert_eq!(session.draft_prefix_tokens(), 4);
            session
        } else {
            model
                .start_controlled(
                    prepared,
                    &[],
                    Default::default(),
                    collect(&mut records),
                    OutputMode::Semantic,
                )
                .unwrap()
        };
        for (index, &token) in call.iter().enumerate() {
            run.force_next_token(token).unwrap();
            while run.token_ids().len() == index && run.finish_reason().is_none() {
                run.step(collect(&mut records)).unwrap();
            }
        }
        run.run(collect(&mut records)).unwrap();
        let events = semantics(&records);
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, SemanticEvent::ToolCallCompleted { .. }))
                .count(),
            1
        );
        let result = (run.token_ids().to_vec(), run.finish_reason(), events);
        // Only one rank is short on space. First reject the whole transcript,
        // then allow history without a decoder checkpoint on every rank.
        let history_fits = rank.is_none() || baseline.is_some();
        let budget = match rank {
            Some(0) if !history_fits => 0,
            Some(0) => 4096,
            _ => 4 << 20,
        };
        let handoff = run.into_draft(budget, None).unwrap();
        if rank.is_some() {
            assert_eq!(handoff.positions(), 0);
        }
        let turn = handoff.into_tool_turn(Default::default());
        if history_fits {
            assert!(!turn.unwrap().history().messages.is_empty());
        } else {
            assert!(matches!(turn, Err(ToolTurnError::NoCompletedTurn)));
        }
        if let Some(expected) = &baseline {
            assert_eq!(expected, &result)
        } else {
            baseline = Some(result)
        }
    }
}
