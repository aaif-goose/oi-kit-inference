//! Prepared shared-target admission and prospective adapter workspace.
use super::*;
use oi_kit_inference_core::decoding::{DecodingMode, SpeculationOptionsRequest};

#[test]
#[cfg_attr(
    feature = "metal",
    ignore = "run with --no-default-features --features mlx"
)]
fn shared_target_prepared_modes_preserve_output_and_pending_adapter_forecasts() {
    let (root, adapter) = artifacts();
    exercise(&root.0, &adapter.0, &MlxBackendFactory::default(), None);
}

pub(crate) fn artifacts() -> (Fixture, Fixture) {
    let root = fixture(false);
    // Token zero occurs in the greedy output and must be pinnable as a draft seed.
    let config = serde_json::json!({
        "model_type":"nemotron_labs_diffusion", "hidden_size":6, "head_dim":4,
        "num_attention_heads":2, "num_key_value_heads":2, "num_hidden_layers":2,
        "intermediate_size":8, "vocab_size":64, "rms_norm_eps":0.00001,
        "block_size":3, "mask_token_id":63, "hidden_act":"silu", "dlm_paradigm":"bidirectional",
        "tie_word_embeddings":false, "attention_bias":false, "mlp_bias":false,
        "max_position_embeddings":64, "sliding_window":null,
        "rope_parameters":{"rope_type":"yarn","factor":2.0,"rope_theta":10000.0,
            "original_max_position_embeddings":4,"beta_fast":32.0,"beta_slow":1.0,
            "mscale":1.0,"mscale_all_dim":1.0,"llama_4_scaling_beta":0.1}
    });
    std::fs::write(
        root.0.join("config.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    let resolved =
        oi_kit_inference_architectures::configuration::resolve_model_config(&config).unwrap();
    write_tensor_plan(&root.0, resolved.architecture.checkpoint());
    let adapter = fixture(false);
    let mut declaration: serde_json::Value = serde_json::from_str(
        oi_kit_inference_evaluation::nemotron_labs_diffusion::DRAFT_ADAPTER_CONFIG_JSON,
    )
    .unwrap();
    declaration["r"] = 2.into();
    declaration["lora_alpha"] = 4.into();
    let bytes = serde_json::to_vec(&declaration).unwrap();
    std::fs::write(adapter.0.join("adapter_config.json"), &bytes).unwrap();
    let family =
        oi_kit_inference_architectures::nemotron_labs_diffusion::FamilyConfig::from_hf_value(
            &config,
        )
        .unwrap();
    let declaration =
        oi_kit_inference_architectures::nemotron_labs_diffusion::adapter::DraftAdapterConfig::from_json(
            &bytes,
            "nvidia/Nemotron-Labs-Diffusion-3B",
        )
        .unwrap();
    let family = family.with_draft_adapter(declaration).unwrap();
    let mut schema = family
        .draft_parameters()
        .unwrap()
        .safetensors_plan()
        .unwrap();
    for tensor in &mut schema.common_tensors {
        tensor.key = tensor.aliases[0].clone();
    }
    write_tensor_plan(&adapter.0, &schema);
    std::fs::rename(
        adapter.0.join("model.safetensors"),
        adapter.0.join("adapter_model.safetensors"),
    )
    .unwrap();
    (root, adapter)
}

pub(crate) fn exercise(
    root: &Path,
    adapter: &Path,
    factory: &MlxBackendFactory,
    parallel: Option<oi_kit_inference_runtime::ParallelLoadRequest>,
) -> Vec<Vec<f32>> {
    let materialized_reference =
        oi_kit_inference_runtime::speculative::conformance::materialize_history();
    let plan = ExecutionPlan::fully_resident(
        oi_kit_inference_core::DevicePlan::new("mlx", "cpu:0").unwrap(),
    )
    .with_draft_adapter(oi_kit_inference_core::DraftAdapterSource::new(
        adapter,
        "nvidia/Nemotron-Labs-Diffusion-3B",
    ));
    let plan = match &parallel {
        Some(request) => plan
            .with_topology(request.rank().topology())
            .with_paged_state(oi_kit_inference_core::PagedStatePlan::new(2, 4 << 20, 0).unwrap()),
        None => plan,
    };
    let mut loaded = LoadedModel::load_execution_plan(factory, root, &plan, parallel).unwrap();
    let (model, _) = loaded.parts_mut();
    let chat = model
        .prepare_chat(ChatTemplateRequest {
            messages: vec![serde_json::json!({"role":"user","content":"left right"})],
            add_generation_prompt: true,
            tool_choice: ToolChoice::None,
            ..Default::default()
        })
        .unwrap();
    let settings = PreparedChatGenerationSettings {
        overrides: GenerationConfigOverrides {
            max_new_tokens: Some(7),
            temperature: Some(0.0),
            repetition_penalty: Some(1.0),
            ..Default::default()
        },
        ..Default::default()
    };
    let request = |settings| {
        (
            oi_kit_inference_core::SpeculativeDraft::Target,
            GenerationRequest {
                output_mode: oi_kit_inference::api::OutputMode::Semantic,
                control_handle: None,
                input: PreparedChatInput::token_ids(&chat, vec![1, 4, 2]),

                settings,
                caller_stop_sequences: &[],
                cancellation: Default::default(),
                on_event: |_| {},
            },
        )
    };
    let expected = {
        let (drafting, mut request) = request(settings);
        request.output_mode = oi_kit_inference::api::OutputMode::Text;
        model.drafting_session(drafting, None).generate(request)
    }
    .unwrap();
    let speculation = DecodingMode::SelfSpeculation(
        SpeculationOptionsRequest {
            max_draft_tokens: std::num::NonZeroUsize::new(2).unwrap(),
            draft_adapter: true,
            ..Default::default()
        }
        .try_into()
        .unwrap(),
    );
    {
        let settings = PreparedChatGenerationSettings {
            decoding_mode: Some(speculation),
            ..settings
        };
        let mut planned = model.drafting_session(
            oi_kit_inference_core::SpeculativeDraft::SharedBackbone,
            None,
        );
        super::check_paired_draft!(planned, chat, settings);
    }
    let limit = CaptureUsage {
        captures: 128,
        retained_bytes: 8 << 20,
        host_bytes: 8 << 20,
        encoded_bytes: 8 << 20,
    };
    let capture = model
        .prepare_speculative_capture(
            settings,
            CapturePlan {
                schema_version: CAPTURE_SCHEMA_VERSION,
                provenance: CaptureProvenance::ContentExact,
                selections: vec![CaptureSelection {
                    id: "target-scores".into(),
                    path: oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH.into(),
                    schedule: Default::default(),
                    slices: vec![],
                    transform: CaptureTransform::Preview { max_elements: 64 },
                }],
                limits: CaptureLimits {
                    per_step: limit,
                    cumulative: limit,
                    physical_native_bytes: None,
                    on_limit: CaptureLimitPolicy::Fail,
                },
            },
        )
        .unwrap();
    let mut rows = Vec::new();
    let mut returned_to_ar = false;
    let actual = {
        let (drafting, mut request) = request(settings);
        request.output_mode = oi_kit_inference::api::OutputMode::Text;
        model.drafting_session(drafting, None).with_controlled(
            request,
            GenerationControlOptions {
                speculative_capture: Some(capture),
                trace_limits: TraceLimits {
                    per_record_bytes: 1 << 20,
                    total_bytes: 8 << 20,
                },
                ..Default::default()
            },
            |session| {
                let session = session.speculative().expect("speculative executor");
                assert!(session.step()?.is_some());
                assert_eq!(
                    session.decoding_state().unwrap().active,
                    DecodingMode::Autoregressive
                );
                let spent = session.snapshot_usage();
                let initial = session
                    .forecast_remaining_generation(3, &Default::default())
                    .unwrap();
                assert!(initial
                    .speculative
                    .shared_backbone
                    .as_ref()
                    .unwrap()
                    .adapter
                    .is_none());
                session.request_decoding_mode(speculation)?;
                let pending = session
                    .forecast_remaining_generation(3, &Default::default())
                    .unwrap();
                assert_eq!(pending.speculative.max_draft_tokens, 2);
                assert!(pending
                    .speculative
                    .shared_backbone
                    .as_ref()
                    .unwrap()
                    .adapter
                    .is_some());
                assert_eq!(session.snapshot_usage(), spent);
                assert_eq!(session.decoding_state().unwrap().pending, Some(speculation));
                let mut measured_proposal = false;
                loop {
                    let (step, traffic) =
                        oi_kit_inference_core::cache::copy_profiling::measure_traffic(|| {
                            session.step()
                        });
                    let Some(step) = step? else { break };
                    for capture in &step.captures {
                        if capture.role
                            == oi_kit_inference_core::speculative::SpeculativeCaptureRole::Target
                        {
                            for record in &capture.capture.records {
                                let Some(CapturePayload::Tensor(t)) = &record.payload else {
                                    panic!("missing target logits")
                                };
                                let oi_kit_inference_core::TensorObservationData::F32(values) =
                                    t.data()
                                else {
                                    panic!("expected floating scores")
                                };
                                assert_eq!(values.len(), 64);
                                rows.push(values.clone());
                            }
                        }
                    }
                    if step.drafted.is_some()
                        && step.verification.is_none()
                        && step.committed_token_ids.is_empty()
                    {
                        if !materialized_reference {
                            assert!(
                                traffic.packed.is_empty(),
                                "proposal packed cache payload {:?}",
                                traffic.packed
                            );
                        }
                        assert!(
                            traffic.copies.is_empty(),
                            "proposal copied cache payload {:?}",
                            traffic.copies
                        );
                        measured_proposal = true;
                    }
                    let state = session.decoding_state().unwrap();
                    if !returned_to_ar
                        && state.active == speculation
                        && state.pending.is_none()
                        && step.verification.is_some()
                    {
                        session.request_decoding_mode(DecodingMode::Autoregressive)?;
                        returned_to_ar = true;
                    }
                }
                assert!(measured_proposal);
                Ok(())
            },
        )
    }
    .unwrap();
    if !materialized_reference {
        let scratch = actual
            .stats()
            .drafting
            .as_ref()
            .unwrap()
            .attention_read_traffic()
            .peak_scan_scratch_bytes
            .unwrap();
        assert!(scratch > 0);
        println!("shared-backbone proposal session scan scratch {scratch} B");
    }
    assert!(returned_to_ar);
    assert_eq!(actual.token_ids(), expected.token_ids());
    let diffusion = PreparedChatGenerationSettings {
        decoding_mode: Some(DecodingMode::Diffusion { policy: None }),
        overrides: GenerationConfigOverrides {
            max_new_tokens: Some(2),
            ..settings.overrides
        },
        ..settings
    };
    let expected = {
        let (drafting, mut request) = request(diffusion);
        request.output_mode = oi_kit_inference::api::OutputMode::Text;
        model.drafting_session(drafting, None).generate(request)
    }
    .unwrap();
    let actual = {
        let (drafting, mut request) = request(diffusion);
        request.output_mode = oi_kit_inference::api::OutputMode::Text;
        model.drafting_session(drafting, None).with_controlled(
            request,
            Default::default(),
            |session| {
                let session = session.speculative().expect("speculative executor");
                while session.step()?.is_some() {}
                Ok(())
            },
        )
    }
    .unwrap();
    assert_eq!(actual.token_ids(), expected.token_ids());
    if !materialized_reference {
        for run in [&actual, &expected] {
            let scratch = run
                .stats()
                .drafting
                .as_ref()
                .unwrap()
                .attention_read_traffic()
                .peak_scan_scratch_bytes
                .unwrap();
            assert!(scratch > 0);
            println!("shared refinement session scan scratch {scratch} B");
        }
    }
    assert_eq!(actual.token_ids().len(), 2);
    assert!(!rows.is_empty());
    rows
}

fn diffusion_fixture() -> Fixture {
    let root = fixture(false);
    let config = serde_json::json!({"model_type":"diffusion_gemma","canvas_length":3,
        "text_config":{"model_type":"diffusion_gemma_text", "hidden_size":32,
        "num_hidden_layers":2, "intermediate_size":64, "num_attention_heads":4,
        "num_key_value_heads":2, "head_dim":8, "rms_norm_eps":0.00001,
        "vocab_size":64, "max_position_embeddings":128, "sliding_window":5,
        "layer_types":["sliding_attention","full_attention"]}});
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

#[test]
#[cfg_attr(
    feature = "metal",
    ignore = "run explicitly with accessible Metal initialization"
)]
fn refinement_plain_text_prefix_chunks_preserve_committed_tokens() {
    let root = diffusion_fixture();
    let plan = ExecutionPlan::fully_resident(
        oi_kit_inference_core::DevicePlan::new("mlx", "cpu:0").unwrap(),
    );
    let (mut model, _) =
        LoadedModel::load_execution_plan(&MlxBackendFactory::default(), &root.0, &plan, None)
            .unwrap()
            .into_parts();
    let chat = model
        .prepare_chat(ChatTemplateRequest {
            messages: vec![serde_json::json!({"role":"user","content":"hello"})],
            add_generation_prompt: true,
            ..Default::default()
        })
        .unwrap();
    let mut run = |prefill| {
        model.reset().unwrap();
        model
            .session()
            .generate(GenerationRequest {
                input: PreparedChatInput::token_ids(&chat, vec![1, 4, 2, 7, 5, 8, 1, 6, 9]),
                settings: PreparedChatGenerationSettings {
                    prefill,
                    seed: 17,
                    overrides: GenerationConfigOverrides {
                        max_new_tokens: Some(5),
                        ..Default::default()
                    },
                    ..Default::default()
                },
                output_mode: OutputMode::Text,
                control_handle: None,
                caller_stop_sequences: &[],
                cancellation: Default::default(),
                on_event: |_| {},
            })
            .unwrap()
    };
    let expected = run(PrefillChunkPolicy::Unchunked);
    let actual = run(PrefillChunkPolicy::Bounded(
        std::num::NonZeroUsize::new(3).unwrap(),
    ));
    let request = || GenerationRequest {
        input: PreparedChatInput::token_ids(&chat, vec![1, 4, 2, 7, 5, 8, 1, 6, 9]),
        settings: PreparedChatGenerationSettings {
            seed: 17,
            overrides: GenerationConfigOverrides {
                max_new_tokens: Some(5),
                ..Default::default()
            },
            ..Default::default()
        },
        output_mode: OutputMode::Text,
        control_handle: None,
        caller_stop_sequences: &[],
        cancellation: Default::default(),
        on_event: |_| {},
    };
    let mut prefix = model.begin_draft();
    let progress = model
        .advance_draft(
            &mut prefix,
            request().input,
            request().settings,
            DraftPrefillLimits {
                retained_bytes: 8 << 20,
                chunk: 3.try_into().unwrap(),
                tail: 1.try_into().unwrap(),
            },
            &Default::default(),
        )
        .unwrap();
    assert_eq!(progress.computed, 3, "{progress:?}");
    let resumed = model.generate_with_draft(request(), prefix).unwrap();
    assert_eq!(resumed.stats().draft_prefix_tokens, 3);
    assert_eq!(resumed.token_ids(), expected.token_ids());
    assert_eq!(actual.stats().prefill_chunk_tokens, Some(3));
    assert_eq!(actual.token_ids(), expected.token_ids());
}

#[test]
#[cfg_attr(
    feature = "metal",
    ignore = "run explicitly with an accessible Metal device"
)]
fn diffusion_gemma_reads_resident_and_paged_history() {
    let root = diffusion_fixture();
    use oi_kit_inference_runtime::speculative::conformance;
    for (backend, device) in [
        ("mlx", "cpu:0"),
        #[cfg(all(feature = "metal", target_os = "macos"))]
        ("mlx", "metal:0"),
        #[cfg(feature = "candle")]
        ("candle", "cpu:0"),
        #[cfg(all(feature = "candle-metal", target_os = "macos"))]
        ("candle", "metal:0"),
    ] {
        let run = |materialized, paged| {
            let device = oi_kit_inference_core::DevicePlan::new(backend, device).unwrap();
            let mut plan = ExecutionPlan::fully_resident(device);
            if paged {
                plan = plan.with_paged_state(
                    oi_kit_inference_core::PagedStatePlan::new(4, 4 << 20, 4 << 20).unwrap(),
                );
            }
            conformance::record(materialized, || {
                #[cfg(feature = "candle")]
                if backend == "candle" {
                    let factory =
                        oi_kit_inference_backend_candle::CandleBackendFactory::for_device(
                            plan.device(),
                        )
                        .unwrap();
                    let mut loaded =
                        LoadedModel::load_execution_plan(&factory, &root.0, &plan, None).unwrap();
                    return diffusion_generation(loaded.parts_mut().0, paged, materialized);
                }
                let mut loaded = LoadedModel::load_execution_plan(
                    &MlxBackendFactory::default(),
                    &root.0,
                    &plan,
                    None,
                )
                .unwrap();
                diffusion_generation(loaded.parts_mut().0, paged, materialized)
            })
        };
        let (expected, reference) = run(true, false);
        assert!(!reference.is_empty());
        for paged in [false, true] {
            let (ids, actual) = run(false, paged);
            assert_eq!(ids, expected);
            assert_eq!(actual.len(), reference.len());
            let mut maximum = 0f32;
            for ((invocation, row), (expected_invocation, dense)) in actual.iter().zip(&reference) {
                assert_eq!(invocation, expected_invocation);
                assert_eq!(row.len(), 3 * 64);
                assert_eq!(row.len(), dense.len());
                for (&a, &b) in row.iter().zip(dense) {
                    assert!(a.is_finite() && b.is_finite());
                    maximum = maximum.max((a - b).abs());
                }
            }
            println!("DiffusionGemma {backend} {device} paged={paged}: {} scores, maximum error {maximum}", actual.len()*3*64);
            assert!(maximum < 3e-5);
        }
    }
}

fn diffusion_generation<B, I>(
    model: &mut LoadedModel<B, I>,
    paged: bool,
    materialized: bool,
) -> Vec<u32>
where
    B: oi_kit_inference::runtime::speculative::SpeculativeBatchBackend<I>,
    I: oi_kit_inference_core::TextExecutionSession<B>
        + oi_kit_inference_runtime::memory_forecast::SpeculativeForecastSession<B, B::Drafter>,
{
    let chat = model
        .prepare_chat(ChatTemplateRequest {
            messages: vec![serde_json::json!({"role":"user","content":"hello"})],
            add_generation_prompt: true,
            ..Default::default()
        })
        .unwrap();
    let request = || GenerationRequest {
        output_mode: OutputMode::Text,
        control_handle: None,
        input: PreparedChatInput::token_ids(&chat, vec![1, 4, 2, 7, 5, 8, 1, 6, 9]),
        settings: PreparedChatGenerationSettings {
            seed: 17,
            decoding_mode: Some(DecodingMode::Diffusion { policy: None }),
            overrides: GenerationConfigOverrides {
                max_new_tokens: Some(5),
                ..Default::default()
            },
            ..Default::default()
        },
        caller_stop_sequences: &[],
        cancellation: Default::default(),
        on_event: |_| {},
    };
    let mut session = model.drafting_session(oi_kit_inference_core::SpeculativeDraft::Target, None);
    let ordinary = session.generate(request()).unwrap();
    let controlled = model
        .drafting_session(oi_kit_inference_core::SpeculativeDraft::Target, None)
        .with_controlled(request(), Default::default(), |control| {
            let control = control.speculative().expect("shared refinement executor");
            while control.step()?.is_some() {}
            Ok(())
        })
        .unwrap();
    assert_eq!(ordinary.token_ids(), controlled.token_ids());
    assert_eq!(controlled.token_ids().len(), 5);
    if !materialized {
        for run in [&ordinary, &controlled] {
            let peak = run
                .stats()
                .drafting
                .as_ref()
                .unwrap()
                .attention_read_traffic()
                .peak_scan_scratch_bytes
                .unwrap();
            assert!(peak > 0);
            println!("DiffusionGemma paged={paged} session scan scratch {peak} B");
        }
    }
    controlled.token_ids().to_vec()
}
