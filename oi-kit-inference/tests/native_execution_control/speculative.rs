use super::*;
use oi_kit_inference_core::{DraftPlacementPlan, DraftingPlan};

#[path = "speculative/shared_target.rs"]
pub(crate) mod shared_target;

pub(super) fn artifacts() -> (Fixture, Fixture) {
    let target = fixture(false);
    let draft = fixture(false);
    super::candidate_domain::install_vocabulary(&target.0);
    super::candidate_domain::install_vocabulary(&draft.0);
    let text = serde_json::json!({"model_type":"gemma4_text", "hidden_size":32,
        "num_hidden_layers":4, "intermediate_size":64, "num_attention_heads":4,
        "num_key_value_heads":2, "head_dim":8, "rms_norm_eps":0.00001,
        "vocab_size":64, "max_position_embeddings":128, "tie_word_embeddings":false,
        "attention_k_eq_v":false, "num_kv_shared_layers":2, "sliding_window":5,
        "layer_types":["sliding_attention","full_attention","sliding_attention","full_attention"]});
    let config = serde_json::json!({"model_type":"gemma4", "text_config":text});
    std::fs::write(
        target.0.join("config.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    let resolved =
        oi_kit_inference_architectures::configuration::resolve_model_config(&config).unwrap();
    write_tensor_plan(&target.0, resolved.architecture.checkpoint());
    let mut draft_text = text;
    draft_text["num_hidden_layers"] = 2.into();
    draft_text["num_kv_shared_layers"] = 0.into();
    draft_text["layer_types"] = serde_json::json!(["sliding_attention", "full_attention"]);
    let config = serde_json::json!({"model_type":"gemma4_assistant", "backbone_hidden_size":32,
        "use_ordered_embeddings":false, "tie_word_embeddings":false,"block_size":3,
        "text_config":draft_text});
    let json = serde_json::to_vec(&config).unwrap();
    std::fs::write(draft.0.join("config.json"), &json).unwrap();
    let config = oi_kit_inference_architectures::gemma4::AssistantConfig::from_json(&json).unwrap();
    write_tensor_plan(
        &draft.0,
        &oi_kit_inference_architectures::gemma4::assistant_safetensors_plan(
            &oi_kit_inference_architectures::gemma4::AssistantDefinition::new(config.clone())
                .unwrap(),
        )
        .unwrap(),
    );
    (target, draft)
}

#[test]
#[cfg_attr(feature = "metal", ignore = "requires accessible MLX initialization")]
fn external_reads_without_activation_taps() {
    use oi_kit_inference_architectures::gemma4::{
        model::external_assistant_capture_request, AssistantConfig, FamilyConfig,
    };
    use oi_kit_inference_backend_mlx::{
        backend::{nn::shared::MlxNeuralBackend, MlxBackend},
        native::MlxSessionMechanisms,
        MlxTensor,
    };
    use oi_kit_inference_nn::{AttentionArithmetic, NeuralBackend, Tensor};
    use oi_kit_inference_runtime::{
        speculative::ExternalPredictionCaptureRequest,
        text_session_driver::{prepare_plain_text_prompt, PreparedTextDriver, TextPromptView},
        CacheResidencyPolicy, ExpertPass, ModelLoadFacts, NormalizedLoadRequest, PagedCacheOptions,
    };

    let (target, assistant) = artifacts();
    let config =
        FamilyConfig::from_hf_json(&std::fs::read(target.0.join("config.json")).unwrap()).unwrap();
    let assistant =
        AssistantConfig::from_json(&std::fs::read(assistant.0.join("config.json")).unwrap())
            .unwrap();
    let combined = external_assistant_capture_request(&config, &assistant).unwrap();
    let stream =
        safemlx::Stream::new_with_device(&safemlx::Device::new(safemlx::DeviceType::Cpu, 0));
    for storage in [
        CacheResidencyPolicy::Device,
        CacheResidencyPolicy::Paged(
            PagedCacheOptions::new(2, 4 << 20, 4 << 20, 1)
                .unwrap()
                .with_full_attention(true),
        ),
    ] {
        let backend = oi_kit_inference_backend_mlx::native::backend(&stream, &stream);
        let loaded = oi_kit_inference_core::load_model::<MlxBackend<'_>, _, ModelLoadFacts<_>>(
            &backend,
            &target.0,
            &oi_kit_inference_architectures::configuration::MODEL_CONFIGURATIONS,
            oi_kit_inference_core::ModelLoadOptions::new(
                NormalizedLoadRequest::default().with_state_residency(storage),
            ),
        )
        .unwrap();
        let mut runtime = oi_kit_inference_core::ModelRuntime::<_, _>::install::<
            PreparedTextDriver<MlxBackend<'_>, MlxSessionMechanisms>,
        >(backend, loaded)
        .unwrap();
        let mut parts = Vec::new();
        for ids in [vec![2, 11, 3], vec![7, 4, 17, 9]] {
            prepare_plain_text_prompt(runtime.backend(), ids)
                .unwrap()
                .with_borrowed(|p| parts.extend_from_slice(p.parts));
        }
        runtime
            .session_mut()
            .with_model_transaction(|model| {
                let target = model.as_mut().external_prediction_mut().unwrap();
                let mut capture = |request: &ExternalPredictionCaptureRequest| {
                    let mut lane = target.prepare_external_prediction_target_cache().unwrap();
                    target
                        .capture_external_prediction_target(
                            Ok(TextPromptView::new(&parts)),
                            ExpertPass::Prefill,
                            request,
                            &mut lane,
                        )
                        .unwrap()
                        .1
                };
                let control = capture(&combined);
                assert_eq!(control.target_states.len(), 1);
                assert_eq!(control.reads.len(), 2);
                for (source, reference) in &control.reads {
                    let request = ExternalPredictionCaptureRequest {
                        sources: Box::new([source.clone()]),
                        ..Default::default()
                    };
                    let observed = capture(&request);
                    assert!(observed.target_states.is_empty());
                    let [(publisher, read)] = observed.reads.as_slice() else {
                        panic!("expected exactly one publisher")
                    };
                    assert_eq!(publisher, source);
                    assert_eq!(read.positions(), source.positions(7));
                    let q = MlxTensor::from_f32_slice(&[0.25; 32], &[1, 4, 1, 8], &stream).unwrap();
                    let dense = reference.materialize(&stream).unwrap();
                    let (k, v) = dense.operands();
                    let expected = MlxNeuralBackend::attention(
                        q.clone(),
                        k.clone(),
                        v.clone(),
                        1.,
                        None,
                        &stream,
                    )
                    .unwrap()
                    .to_f32_vec(&stream)
                    .unwrap();
                    let actual = read
                        .attend::<MlxNeuralBackend>(
                            q,
                            1.,
                            AttentionArithmetic::Fused,
                            None,
                            &stream,
                        )
                        .unwrap()
                        .to_f32_vec(&stream)
                        .unwrap();
                    assert_eq!(expected.len(), actual.len());
                    assert!(expected
                        .iter()
                        .chain(&actual)
                        .all(|score| score.is_finite()));
                    let error = expected
                        .iter()
                        .zip(actual)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f32::max);
                    println!(
                        "tap-free layer {} {:?}, max attention error {error:.8}",
                        source.layer,
                        read.positions()
                    );
                    assert!(error < 1e-5);
                }
                Ok(())
            })
            .unwrap();
    }
}

fn assert_direct_scan(mut traffic: oi_kit_inference_core::speculative::AttentionReadTraffic) {
    let peak = traffic
        .peak_scan_scratch_bytes
        .take()
        .expect("native scan workspace");
    assert!(peak > 0);
    assert_eq!(
        traffic,
        Default::default(),
        "direct scan realized or transferred K/V"
    );
    println!("session native attention scan peak {peak} bytes");
}

#[test]
#[cfg_attr(
    feature = "metal",
    ignore = "run with --no-default-features --features mlx for CPU-only native initialization"
)]
fn native_controlled_speculation_captures_draft_and_target_and_replays_isolated_snapshots() {
    native_speculative_control(false, false);
}

#[test]
#[cfg_attr(
    feature = "metal",
    ignore = "run with --no-default-features --features mlx for CPU-only initialization"
)]
fn native_speculative_forks_force_tokens_and_apply_independent_target_and_draft_tensor_edits() {
    native_speculative_control(true, false);
}

#[test]
#[cfg_attr(feature = "metal", ignore = "requires accessible Metal initialization")]
fn native_paged_speculation_replays_isolated_draft_and_target() {
    let dense = native_speculative_control(false, false);
    let paged = native_speculative_control(false, true);
    compare_assistant_scores(&dense, &paged);
    assert!(dense
        .rounds
        .iter()
        .any(|round| round.optimistic_discarded > 0));
    assert!(dense
        .rounds
        .iter()
        .any(|round| round.committed_token_ids.len() > round.proposals.token_ids.len()));
    assert!(
        dense
            .rounds
            .iter()
            .any(|round| round.dispositions.first()
                == Some(&SpeculativeProposalDisposition::Rejected))
    );
}

#[test]
#[cfg_attr(feature = "metal", ignore = "CPU fixture")]
fn gemma_greedy_proposals_and_verification_match_materialized_replay() {
    for edit in [
        AssistantEdit::None,
        AssistantEdit::SlidingValues,
        AssistantEdit::BothPublishers,
    ] {
        let (target, draft) = artifacts();
        let (trace, physical_peak) =
            oi_kit_inference_core::cache::copy_profiling::measure_source_workspace(|| {
                speculative_control_artifacts(
                    target,
                    draft,
                    edit,
                    Some(Default::default()),
                    oi_kit_inference_core::ResidencyPlan::FullyResident,
                    true,
                    0.0,
                    ("cpu:0", "cpu:0"),
                    5,
                )
            });
        assert_eq!(trace.traffic.peak_source_workspace_bytes, physical_peak);
        assert!(trace.rounds.len() >= 2);
        if edit == AssistantEdit::SlidingValues {
            // Inclusive distance five retains six rows of two F32 K/V heads.
            let publication = 6 * 2 * 2 * 8 * 4;
            assert!(trace.traffic.materialized_bytes >= publication);
            assert_eq!(trace.traffic.materialized_bytes % publication, 0);
            assert!(physical_peak >= publication);
        } else if edit == AssistantEdit::BothPublishers {
            // The sliding publisher stays live while the full publisher is packed.
            let frontier = (30 + trace.output.len() - 1) as u64;
            let full = frontier * 128;
            let expected = 6 * 128 + full + (frontier - frontier % 2) * 128;
            assert!(
                physical_peak > expected,
                "the previous seed overlaps the new realization"
            );
            println!("observed K/V at {frontier}: pool peak {physical_peak} bytes; isolated new seed {expected}");
        } else {
            assert_direct_scan(trace.traffic);
        }
    }
}

#[test]
#[cfg_attr(feature = "metal", ignore = "requires accessible Metal initialization")]
fn native_paged_independent_causal_pair_restores_controlled_state() {
    for (device, compression) in [
        ("cpu:0", Default::default()),
        ("cpu:0", compressed_kv()),
        #[cfg(feature = "metal")]
        ("metal:0", compressed_kv()),
    ] {
        let target = fixture(false);
        let draft = fixture(false);
        super::candidate_domain::install_vocabulary(&target.0);
        super::candidate_domain::install_vocabulary(&draft.0);
        speculative_control_artifacts(
            target,
            draft,
            AssistantEdit::None,
            Some(compression),
            oi_kit_inference_core::ResidencyPlan::FullyResident,
            false,
            0.8,
            (device, device),
            17,
        );
    }
}

fn compressed_kv() -> oi_kit_inference_core::KvCompression {
    use oi_kit_inference_core::KvEncoding::*;
    oi_kit_inference_core::KvCompression {
        keys: AffineInt8,
        values: Hadamard3,
    }
}

#[derive(Default)]
struct AssistantTrace {
    traffic: oi_kit_inference_core::speculative::AttentionReadTraffic,
    output: Vec<u32>,
    rounds: Vec<oi_kit_inference_runtime::speculative::SpeculativeVerificationRecord>,
    scores: Vec<(u64, Vec<(u32, f32)>)>,
}

#[test]
#[cfg_attr(feature = "metal", ignore = "CPU fixture")]
fn gemma_bounded_target_reads_committed_history() {
    use oi_kit_inference_core::ResidencyPlan;
    // Exercises both immediate rejection and a rejection after an accepted proposal.
    let seed = 0;
    for residency in [
        ResidencyPlan::LayerwiseHost {
            device_layer_window: 1,
            device_budget_bytes: None,
            host_budget_bytes: None,
        },
        ResidencyPlan::DenseDiskStream {
            device_budget_bytes: 4 << 20,
            host_budget_bytes: 4 << 20,
            host_lookahead: 1,
            background_queue: 1,
        },
    ] {
        let (target, draft) = artifacts();
        let reference = speculative_control_artifacts(
            target,
            draft,
            AssistantEdit::None,
            None,
            residency.clone(),
            true,
            0.8,
            ("cpu:0", "cpu:0"),
            seed,
        );
        let (target, draft) = artifacts();
        let trace = speculative_control_artifacts(
            target,
            draft,
            AssistantEdit::None,
            Some(Default::default()),
            residency,
            true,
            0.8,
            ("cpu:0", "cpu:0"),
            seed,
        );
        assert!(trace.rounds.len() > 1);
        assert_direct_scan(trace.traffic);
        assert!(trace.rounds.iter().any(|round| round.dispositions
            == [
                SpeculativeProposalDisposition::Accepted,
                SpeculativeProposalDisposition::Rejected,
            ]));
        // The resident reference uses native fused attention without a block scan.
        assert_eq!(reference.traffic, Default::default());
        compare_assistant_scores(&reference, &trace);
    }
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
#[ignore = "requires an accessible Metal device"]
fn gemma_attention_metal_placements() {
    for devices in [
        ("cpu:0", "metal:0"),
        ("metal:0", "cpu:0"),
        ("metal:0", "metal:0"),
    ] {
        let mut traces = Vec::new();
        for paged in [false, true] {
            let (target, draft) = artifacts();
            let trace = speculative_control_artifacts(
                target,
                draft,
                AssistantEdit::None,
                paged.then(Default::default),
                oi_kit_inference_core::ResidencyPlan::FullyResident,
                true,
                0.8,
                devices,
                17,
            );
            println!(
                "Gemma {devices:?} paged={paged} traffic {:?}",
                trace.traffic
            );
            assert_eq!(trace.traffic.transferred_bytes > 0, devices.0 != devices.1);
            assert_eq!(
                trace.traffic.materialized_bytes,
                if paged {
                    trace.traffic.transferred_bytes
                } else {
                    0
                }
            );
            traces.push(trace);
        }
        compare_assistant_scores(&traces[0], &traces[1]);
    }
}

#[derive(Clone, Default)]
struct BatchProposalScores {
    rows: std::rc::Rc<std::cell::RefCell<Vec<Vec<u32>>>>,
    cancel:
        std::rc::Rc<std::cell::RefCell<Option<oi_kit_inference_core::GenerationCancellationToken>>>,
}
impl oi_kit_inference_runtime::ActivationObserver<safemlx::Array, safemlx::error::Exception>
    for BatchProposalScores
{
    fn observe(
        &mut self,
        _: &str,
        value: &safemlx::Array,
    ) -> Result<(), safemlx::error::Exception> {
        self.rows.borrow_mut().push(
            value
                .evaluated()?
                .as_slice::<f32>()
                .iter()
                .map(|v| v.to_bits())
                .collect(),
        );
        if let Some(signal) = self.cancel.borrow_mut().take() {
            signal.cancel();
        }
        Ok(())
    }
}
impl
    oi_kit_inference_runtime::speculative::BoundAssistantVisitor<
        oi_kit_inference_backend_mlx::native::MlxAssistantBinder,
    > for BatchProposalScores
{
    type Output = ();
    fn visit<A: oi_kit_inference_runtime::speculative::ExternalAssistantConstruction>(
        self,
        assistant: &mut oi_kit_inference_runtime::speculative::InstalledExternalAssistant<
            oi_kit_inference_backend_mlx::native::MlxAssistantBinder,
            A,
        >,
    ) {
        assistant.observers =
            oi_kit_inference_runtime::speculative::ExternalAssistantObservers::new(
                oi_kit_inference_runtime::NoopObserver,
                self,
            );
    }
}
#[test]
#[cfg_attr(feature = "metal", ignore = "CPU fixture")]
fn gemma_batch_reads_are_lane_local() {
    let (target, assistant) = artifacts();
    let device = oi_kit_inference_core::DevicePlan::new("mlx", "cpu:0").unwrap();
    let plan = ExecutionPlan::fully_resident(device)
        .with_paged_state(oi_kit_inference_core::PagedStatePlan::new(4, 4 << 20, 4 << 20).unwrap())
        .with_drafting(DraftingPlan::External {
            residency: oi_kit_inference_core::ResidencyPlan::FullyResident,
            model: assistant.0.display().to_string(),
            placement: DraftPlacementPlan::Target,
            max_draft_tokens: 2,
            lookahead: false,
            adaptive_lookahead: false,
        });
    let mut planned =
        LoadedModel::load_execution_plan(&MlxBackendFactory::default(), &target.0, &plan, None)
            .unwrap();
    let options = planned.drafting_options().unwrap().unwrap();
    let (model, drafting) = planned.parts_mut();
    use oi_kit_inference_core::session_authority::RetainedPayloadOperation;
    use oi_kit_inference_runtime::speculative::{BoundAssistantDispatch, ExternalDraftExecution};
    let scores = BatchProposalScores::default();
    {
        let oi_kit_inference_core::RealizedDrafting::External(installed) = drafting else {
            unreachable!()
        };
        let mut operation = installed.begin_operation().unwrap();
        let ExternalDraftExecution::Assistant(assistant) = operation.payload_mut().execution_mut()
        else {
            unreachable!()
        };
        assistant.dispatch_mut().visit(scores.clone());
        operation.settle(Ok(())).unwrap();
    }
    let chat = model
        .prepare_chat(ChatTemplateRequest {
            messages: vec![serde_json::json!({"role":"user","content":"hello"})],
            add_generation_prompt: true,
            ..Default::default()
        })
        .unwrap();
    let settings = PreparedChatGenerationSettings {
        seed: 17,
        overrides: GenerationConfigOverrides {
            max_new_tokens: Some(7),
            temperature: Some(0.8),
            top_k: Some(8),
            ..Default::default()
        },
        decoding_mode: Some(
            oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(options),
        ),
        ..Default::default()
    };
    let mut run = |prompts: &[Vec<u32>], cancel_first: bool| {
        let lanes = prompts
            .iter()
            .enumerate()
            .map(|(index, ids)| {
                let signal = oi_kit_inference_core::GenerationCancellationToken::new();
                if cancel_first && index == 0 {
                    *scores.cancel.borrow_mut() = Some(signal.clone());
                }
                PreparedChatSpeculativeBatchLane {
                    input: PreparedChatInput::token_ids(&chat, ids.clone()),
                    settings,
                    caller_stop_sequences: &[],
                    cancellation: signal.clone(),
                    control_handle: None,
                    on_event: Box::new(|_| {}),
                }
            })
            .collect();
        model
            .generate_speculative_batch(PreparedChatSpeculativeBatchRequest {
                output_mode: OutputMode::Text,
                drafting: drafting.as_speculative_draft().unwrap(),
                lanes,
            })
            .unwrap()
            .into_requests()
            .into_iter()
            .map(|o| {
                (
                    o.token_ids().to_vec(),
                    o.stats().accept_lens().to_vec(),
                    o.finish_reason(),
                )
            })
            .collect::<Vec<_>>()
    };
    let prompts = [vec![1, 4, 2, 8, 2, 4, 7], vec![1, 6, 6, 7, 5, 3, 7]];
    let mut expected = Vec::new();
    let mut solo = Vec::new();
    for prompt in &prompts {
        expected.extend(run(std::slice::from_ref(prompt), false));
        solo.push(std::mem::take(&mut *scores.rows.borrow_mut()));
    }
    assert_ne!(expected[0], expected[1]);
    assert_ne!(solo[0][0], solo[1][0]);
    let check_scores = |order: [usize; 2]| {
        let rows = std::mem::take(&mut *scores.rows.borrow_mut());
        assert_eq!(rows.first(), solo[order[0]].first());
        let mut positions = [0; 2];
        for row in rows {
            let matches = order.map(|lane| solo[lane].get(positions[lane]) == Some(&row));
            let slot = match matches {
                [true, false] => 0,
                [false, true] => 1,
                _ => panic!("expected exactly one lane's next score row"),
            };
            positions[order[slot]] += 1;
        }
        positions
    };
    let cancelled = run(&prompts, true);
    assert_eq!(
        cancelled[0].2,
        oi_kit_inference_core::FinishReason::Cancelled
    );
    assert!(!cancelled[0].0.is_empty());
    assert_eq!(cancelled[1], expected[1]);
    let positions = check_scores([0, 1]);
    assert!(positions[0] < solo[0].len());
    assert_eq!(positions[1], solo[1].len());
    assert_eq!(run(&prompts, false), expected);
    let complete = [solo[0].len(), solo[1].len()];
    assert_eq!(check_scores([0, 1]), complete);
    let reverse = [prompts[1].clone(), prompts[0].clone()];
    assert_eq!(
        run(&reverse, false),
        [expected[1].clone(), expected[0].clone()]
    );
    assert_eq!(check_scores([1, 0]), complete);
    println!("lane-local score rows {complete:?} in both slot orders, {positions:?} with cancellation after acquisition");
}

fn compare_assistant_scores(dense: &AssistantTrace, paged: &AssistantTrace) {
    assert_eq!(dense.rounds, paged.rounds);
    assert_eq!(dense.output, paged.output);
    assert!(dense.rounds.len() >= 2);
    assert_eq!(dense.scores.len(), paged.scores.len());
    let mut maximum = 0f32;
    for ((position, expected), (actual_position, actual)) in
        dense.scores.iter().zip(paged.scores.iter())
    {
        assert_eq!(position, actual_position);
        assert_eq!(actual.len(), 64);
        for ((token, score), (actual_token, actual_score)) in expected.iter().zip(actual) {
            assert_eq!(token, actual_token);
            assert!(score.is_finite() && actual_score.is_finite());
            maximum = maximum.max((score - actual_score).abs());
        }
    }
    assert!(maximum < 1e-4, "assistant maximum score error {maximum}");
    println!(
        "compared {} draft distributions and {} verification rounds, maximum score error {maximum}",
        dense.scores.len(),
        dense.rounds.len()
    );
}

fn native_speculative_control(experiment: bool, paged: bool) -> AssistantTrace {
    let (target, draft) = artifacts();
    speculative_control_artifacts(
        target,
        draft,
        if experiment {
            AssistantEdit::Logits
        } else {
            AssistantEdit::None
        },
        paged.then(Default::default),
        oi_kit_inference_core::ResidencyPlan::FullyResident,
        !experiment,
        0.8,
        ("cpu:0", "cpu:0"),
        17,
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AssistantEdit {
    None,
    Logits,
    SlidingValues,
    BothPublishers,
}

struct ZeroCommittedValues {
    path: std::sync::Arc<str>,
    additional: Option<std::sync::Arc<str>>,
    queue: safemlx::Stream,
}

impl
    oi_kit_inference_runtime::ActivationObserver<
        oi_kit_inference_backend_mlx::MlxTensor,
        safemlx::error::Exception,
    > for ZeroCommittedValues
{
    fn wants_tensor(&self, path: &str) -> bool {
        path == &*self.path || self.additional.as_deref() == Some(path)
    }
    fn observe(
        &mut self,
        _: &str,
        _: &oi_kit_inference_backend_mlx::MlxTensor,
    ) -> Result<(), safemlx::error::Exception> {
        Ok(())
    }
    fn intervene(
        &mut self,
        path: &str,
        value: &oi_kit_inference_backend_mlx::MlxTensor,
    ) -> Result<Option<oi_kit_inference_backend_mlx::MlxTensor>, safemlx::error::Exception> {
        (path == &*self.path)
            .then(|| safemlx::ops::zeros_like(value, &self.queue).map(Into::into))
            .transpose()
    }
}

impl
    oi_kit_inference_runtime::speculative::BoundAssistantVisitor<
        oi_kit_inference_backend_mlx::native::MlxAssistantBinder,
    > for ZeroCommittedValues
{
    type Output = ();
    fn visit<A: oi_kit_inference_runtime::speculative::ExternalAssistantConstruction>(
        self,
        assistant: &mut oi_kit_inference_runtime::speculative::InstalledExternalAssistant<
            oi_kit_inference_backend_mlx::native::MlxAssistantBinder,
            A,
        >,
    ) {
        assistant.observers =
            oi_kit_inference_runtime::speculative::ExternalAssistantObservers::new(
                self,
                oi_kit_inference_runtime::NoopObserver,
            );
    }
}

fn speculative_control_artifacts(
    target: Fixture,
    draft: Fixture,
    edit: AssistantEdit,
    paged: Option<oi_kit_inference_core::KvCompression>,
    residency: oi_kit_inference_core::ResidencyPlan,
    compare: bool,
    temperature: f32,
    (target_device, draft_device): (&str, &str),
    seed: u64,
) -> AssistantTrace {
    let split = compare
        && matches!(
            residency,
            oi_kit_inference_core::ResidencyPlan::FullyResident
        );
    let plan = ExecutionPlan::fully_resident(
        oi_kit_inference_core::DevicePlan::new("mlx", target_device).unwrap(),
    )
    .with_required_session_capabilities(SessionCapabilities::new(true, true, true))
    .with_residency(residency)
    .with_drafting(DraftingPlan::External {
        residency: oi_kit_inference_core::ResidencyPlan::FullyResident,
        model: draft.0.display().to_string(),
        placement: if split {
            DraftPlacementPlan::Device {
                device: oi_kit_inference_core::DevicePlan::new("mlx", draft_device).unwrap(),
            }
        } else {
            DraftPlacementPlan::Target
        },
        max_draft_tokens: 2,
        lookahead: compare,
        adaptive_lookahead: compare,
    });
    let plan = if let Some(compression) = paged {
        plan.with_paged_state(
            oi_kit_inference_core::PagedStatePlan::new(2, 4 << 20, 4 << 20).unwrap(),
        )
        .with_kv_compression(compression)
    } else {
        plan
    };
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(target.0.join("config.json")).unwrap()).unwrap();
    let plan = if compare && config["num_experts"].as_u64().unwrap_or(0) > 0 {
        plan.with_expert_cache(Some(oi_kit_inference_core::ExpertCachePlan::new(
            Some(1152),
            Some(1152),
            1152,
            1152,
            oi_kit_inference_core::residency::CacheEvictionPolicy::LeastRecentlyUsed,
        )))
    } else {
        plan
    };
    compare_speculative_control(
        target,
        &plan,
        edit,
        compare,
        temperature,
        (target_device, draft_device),
        seed,
    )
}

#[test]
#[cfg_attr(
    feature = "metal",
    ignore = "run explicitly with accessible Metal initialization"
)]
fn glm_embedded_predictor_preserves_shared_speculative_state() {
    let target = glm_fixture(true);
    let plan = ExecutionPlan::fully_resident(
        oi_kit_inference_core::DevicePlan::new("mlx", "cpu:0").unwrap(),
    )
    .with_required_session_capabilities(SessionCapabilities::new(true, true, true))
    .with_drafting(DraftingPlan::Embedded {
        max_draft_tokens: 1,
        lookahead: false,
        adaptive_lookahead: false,
    });
    compare_speculative_control(
        target,
        &plan,
        AssistantEdit::None,
        true,
        0.8,
        ("cpu:0", "cpu:0"),
        17,
    );
}

// Keep the assertion shared across the concrete installed session types.
macro_rules! check_paired_draft {
    ($planned:ident,$chat:ident,$settings:ident) => {{
        let events = std::cell::RefCell::new(Vec::new());
        let request = || GenerationRequest {
            output_mode: OutputMode::Semantic,
            control_handle: None,
            input: PreparedChatInput::token_ids(&$chat, vec![1, 4, 2, 7, 5, 8, 1, 6, 9]),
            settings: $settings,
            caller_stop_sequences: &[],
            cancellation: Default::default(),
            on_event: |event| events.borrow_mut().push(event),
        };
        let reference = $planned.generate(request()).unwrap();
        let reference_events = events.take();
        let mut prefix = $planned.model().begin_managed_draft(4.try_into().unwrap());
        let limits = DraftPrefillLimits {
            retained_bytes: 32 << 20,
            chunk: 4.try_into().unwrap(),
            tail: 1.try_into().unwrap(),
        };
        for offset in [0, 4] {
            let progress = $planned
                .advance_draft(
                    &mut prefix,
                    request().input,
                    $settings,
                    limits,
                    &Default::default(),
                )
                .unwrap();
            assert_eq!(
                (progress.reused, progress.computed, prefix.positions()),
                (offset, 4, offset + 4),
                "{progress:?}"
            );
        }
        let fork = $planned
            .model()
            .fork_draft(&prefix, limits.retained_bytes)
            .unwrap()
            .unwrap();
        let stale = $planned
            .model()
            .fork_draft(&prefix, limits.retained_bytes)
            .unwrap()
            .unwrap();
        let changed = || GenerationRequest {
            input: PreparedChatInput::token_ids(&$chat, vec![7, 4, 2, 7, 5, 8, 1, 6, 9]),
            ..request()
        };
        assert!(events.borrow().is_empty());
        let expected = $planned.generate(changed()).unwrap();
        let expected_events = events.take();
        let miss = $planned.generate_with_draft(changed(), stale).unwrap();
        assert_eq!(events.take(), expected_events);
        assert_eq!(miss.stats().cached_prompt_tokens(), 0);
        assert_eq!(miss.token_ids(), expected.token_ids());
        assert_eq!(miss.finish_reason(), expected.finish_reason());
        let (actual, ordinary) = $planned
            .generate_retaining_draft(request(), prefix, limits.retained_bytes)
            .unwrap();
        assert_eq!(events.take(), reference_events);
        let (controlled, explicit) = $planned
            .with_controlled_retaining_draft(
                request(),
                fork,
                limits.retained_bytes,
                Default::default(),
                |control| {
                    while control.step()?.is_some() {}
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(events.take(), reference_events);
        let mut ids = vec![1, 4, 2, 7, 5, 8, 1, 6, 9];
        ids.extend_from_slice(reference.token_ids());
        let end = ids.len();
        ids.extend([1, 4, 2, 7]);
        let next = || GenerationRequest {
            input: PreparedChatInput::token_ids(&$chat, ids.clone()),
            ..request()
        };
        let baseline = $planned.generate(next()).unwrap();
        let baseline_events = events.take();
        for (output, handoff) in [(actual, ordinary), (controlled, explicit)] {
            let n = handoff.positions();
            assert!(
                (end - 1..=end).contains(&n),
                "{:?} {n} end={end}",
                handoff.status()
            );
            let mut draft = handoff.into_draft();
            let step = $planned
                .advance_draft(
                    &mut draft,
                    next().input,
                    $settings,
                    limits,
                    &Default::default(),
                )
                .unwrap();
            assert_eq!(step.reused, n);
            let resumed = $planned.generate_with_draft(next(), draft).unwrap();
            assert_eq!(events.take(), baseline_events);
            assert_eq!(resumed.stats().draft_prefix_tokens, n + step.computed);
            assert_eq!(resumed.token_ids(), baseline.token_ids());
            assert_eq!(resumed.finish_reason(), baseline.finish_reason());
            assert_eq!(output.stats().draft_prefix_tokens, 8);
            assert_eq!(output.token_ids(), reference.token_ids());
            assert_eq!(output.finish_reason(), reference.finish_reason());
        }
    }};
}

pub(super) use check_paired_draft;

#[cfg(feature = "candle")]
#[test]
fn candle_independent_draft_handoff() {
    let target = fixture(false);
    let source = fixture(false);
    for root in [&target, &source] {
        super::candidate_domain::install_vocabulary(&root.0);
    }
    for device in [
        "cpu:0",
        #[cfg(feature = "candle-metal")]
        "metal:0",
        #[cfg(feature = "candle-cuda")]
        "cuda:0",
    ] {
        let plan = ExecutionPlan::fully_resident(
            oi_kit_inference_core::DevicePlan::new("candle", device).unwrap(),
        )
        .with_drafting(DraftingPlan::External {
            residency: oi_kit_inference_core::ResidencyPlan::FullyResident,
            model: source.0.display().to_string(),
            placement: DraftPlacementPlan::Target,
            max_draft_tokens: 2,
            lookahead: false,
            adaptive_lookahead: false,
        });
        let paged = plan
            .clone()
            .with_paged_state(oi_kit_inference_core::PagedStatePlan::new(32, 4 << 20, 0).unwrap())
            .with_kv_compression(compressed_kv());
        for plan in [plan, paged] {
            let factory =
                oi_kit_inference_backend_candle::CandleBackendFactory::for_device(plan.device())
                    .unwrap();
            let mut planned =
                LoadedModel::load_execution_plan(&factory, &target.0, &plan, None).unwrap();
            let chat = planned
                .model_mut()
                .prepare_chat(ChatTemplateRequest {
                    messages: vec![serde_json::json!({"role":"user","content":"hello"})],
                    add_generation_prompt: true,
                    ..Default::default()
                })
                .unwrap();
            let settings = PreparedChatGenerationSettings {
                overrides: GenerationConfigOverrides {
                    max_new_tokens: Some(7),
                    temperature: Some(0.0),
                    ..Default::default()
                },
                ..Default::default()
            };
            check_paired_draft!(planned, chat, settings);
        }
    }
}

fn compare_speculative_control(
    target: Fixture,
    plan: &ExecutionPlan,
    edit: AssistantEdit,
    compare: bool,
    temperature: f32,
    (target_device, draft_device): (&str, &str),
    seed: u64,
) -> AssistantTrace {
    let experiment = edit == AssistantEdit::Logits;
    let paged = plan.paged_state().is_some();
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(target.0.join("config.json")).unwrap()).unwrap();
    let mut loaded =
        LoadedModel::load_execution_plan(&MlxBackendFactory::default(), &target.0, plan, None)
            .unwrap();
    let selected = match loaded.drafting() {
        oi_kit_inference_core::RealizedDrafting::External(installed) => {
            Some(installed.selected().clone())
        }
        _ => None,
    };
    let generation_options = loaded.drafting_options().unwrap().unwrap();
    let (model, drafting) = loaded.parts_mut();
    if matches!(
        edit,
        AssistantEdit::SlidingValues | AssistantEdit::BothPublishers
    ) {
        use oi_kit_inference_core::session_authority::RetainedPayloadOperation;
        use oi_kit_inference_runtime::speculative::{
            BoundAssistantDispatch, ExternalDraftExecution,
        };
        let oi_kit_inference_core::RealizedDrafting::External(installed) = drafting else {
            unreachable!()
        };
        let selected = selected.as_ref().expect("external assistant edit");
        let publisher = selected
            .requirements()
            .capture()
            .attention_reads()
            .0
            .iter()
            .find(|source| source.policy.window().is_some())
            .unwrap();
        let observer = ZeroCommittedValues {
            path: publisher.value_path.clone(),
            additional: (edit == AssistantEdit::BothPublishers).then(|| {
                selected
                    .requirements()
                    .capture()
                    .attention_reads()
                    .0
                    .iter()
                    .find(|source| source.policy.window().is_none())
                    .unwrap()
                    .value_path
                    .clone()
            }),
            queue: installed.retain_queue(),
        };
        let mut operation = installed.begin_operation().unwrap();
        let ExternalDraftExecution::Assistant(assistant) = operation.payload_mut().execution_mut()
        else {
            unreachable!()
        };
        assistant.dispatch_mut().visit(observer);
        operation.settle(Ok(())).unwrap();
    }
    let chat = model
        .prepare_chat(ChatTemplateRequest {
            messages: vec![serde_json::json!({"role":"user","content":"hello"})],
            add_generation_prompt: true,
            tool_choice: ToolChoice::None,
            tools: vec![serde_json::json!({"type":"function", "function":{"name":"lookup", "parameters":{"type":"object", "properties":{}, "additionalProperties":false}}})],
            ..Default::default()
        })
        .unwrap();
    let settings = PreparedChatGenerationSettings {
        overrides: GenerationConfigOverrides {
            max_new_tokens: Some(7),
            temperature: Some(temperature),
            top_p: Some(1.0),
            min_p: Some(0.0),
            repetition_penalty: Some(1.0),
            top_k: Some(8),
            ..Default::default()
        },
        seed,
        ..Default::default()
    };
    if edit == AssistantEdit::None && target_device == "cpu:0" {
        let mut planned = model.drafting_session(
            drafting.as_speculative_draft().unwrap(),
            Some(generation_options),
        );
        check_paired_draft!(planned, chat, settings);
    }
    let expected = if compare {
        Some(
            model
                .drafting_session(drafting.as_speculative_draft().unwrap(), None)
                .generate(GenerationRequest {
                    output_mode: oi_kit_inference::api::OutputMode::Semantic,
                    control_handle: None,
                    input: PreparedChatInput::rendered_prompt(&chat),

                    settings: oi_kit_inference::api::PreparedChatGenerationSettings {
                        decoding_mode: Some(
                            oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(
                                generation_options,
                            ),
                        ),
                        ..settings
                    },
                    caller_stop_sequences: &[],
                    cancellation: Default::default(),
                    on_event: |_| {},
                })
                .unwrap(),
        )
    } else {
        None
    };
    let usage = CaptureUsage {
        captures: if experiment { 512 } else { 128 },
        retained_bytes: 16 << 20,
        host_bytes: 16 << 20,
        encoded_bytes: 16 << 20,
    };
    let capture = CapturePlan {
        schema_version: CAPTURE_SCHEMA_VERSION,
        provenance: oi_kit_inference_core::capture::CaptureProvenance::ContentExact,
        selections: vec![CaptureSelection {
            id: "logits".into(),
            path: oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH.into(),
            schedule: Default::default(),
            slices: vec![],
            transform: CaptureTransform::TopCandidates { count: 64 },
        }],
        limits: CaptureLimits {
            per_step: usage,
            cumulative: usage,
            physical_native_bytes: None,
            on_limit: CaptureLimitPolicy::Fail,
        },
    };
    let capture = model
        .prepare_speculative_capture(settings, capture)
        .unwrap();
    let edits = if experiment {
        use oi_kit_inference_core::intervention::*;
        let discovery = model.speculative_intervention_discovery().unwrap();
        assert!(discovery
            .points
            .iter()
            .all(|p| p.path == oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH));
        [
            (SpeculativeCaptureRole::Target, 12),
            (SpeculativeCaptureRole::Draft, 11),
        ]
        .into_iter()
        .map(|(role, token)| {
            let mut values = vec![0.0; 64];
            values[token] = 50.0;
            model
                .prepare_speculative_intervention(
                    &capture,
                    role,
                    InterventionPlan {
                        schema_version: INTERVENTION_SCHEMA_VERSION,
                        operations: vec![InterventionOperation {
                            id: format!("prefer-{token}"),
                            target: oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH.into(),
                            schedule: Default::default(),
                            slices: vec![],
                            action: InterventionAction::Replace {
                                tensor: InterventionTensor {
                                    shape: vec![1, 1, 64],
                                    values: InterventionValues::Float32(values),
                                },
                            },
                            evidence: InterventionEvidence::Preview { max_elements: 64 },
                        }],
                    },
                )
                .unwrap()
        })
        .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    // An entire controlled run, including replay, uses retained prepared resources.
    if !compare {
        std::fs::remove_file(target.0.join("model.safetensors")).unwrap();
        if let DraftingPlan::External { model, .. } = plan.drafting() {
            std::fs::remove_file(Path::new(model).join("model.safetensors")).unwrap();
        }
    }
    let prompt_ids = model.encode(chat.rendered_prompt(), false).unwrap();
    let mut oracle_steps = Vec::new();
    let mut sibling_steps = Vec::new();
    let mut trace = AssistantTrace::default();
    let mut replays = Vec::new();
    let mut captures = Vec::new();
    let controlled_input = if paged && compare && config["model_type"] == "gemma4" {
        use oi_kit_inference_core::{
            checkpoint::TensorDtype, InputModality, InputTensorIdentity, PreparedInputPart,
            PreparedInputPayload,
        };
        use oi_kit_inference_runtime::text_session_driver::{PreparedTextPrompt, TextPromptView};
        let parts = prompt_ids
            .chunks(7)
            .map(|ids| {
                let tokens = safemlx::Array::from_slice(ids, &[1, ids.len() as i32]);
                PreparedInputPart::new_with_extents(
                    InputModality::Text,
                    PreparedInputPayload::TokenIds(tokens),
                    [],
                    [],
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let prompt = PreparedTextPrompt::from(TextPromptView::new(&parts))
            .with_semantic_content_fingerprint(
                oi_kit_inference_core::cache::prompt_cache_token_fingerprint(&prompt_ids),
                |t| {
                    InputTensorIdentity::new(
                        TensorDtype::U32,
                        t.shape().iter().map(|&n| n as usize).collect(),
                    )
                },
            )
            .unwrap();
        PreparedChatInput::prepared_input(&chat, prompt)
    } else {
        PreparedChatInput::rendered_prompt(&chat)
    };
    let output = model
        .drafting_session(drafting.as_speculative_draft().unwrap(), None)
        .with_controlled(
            GenerationRequest {
                output_mode: oi_kit_inference::api::OutputMode::Semantic,
                control_handle: None,
                input: controlled_input,

                settings: oi_kit_inference::api::PreparedChatGenerationSettings {
                    decoding_mode: Some(
                        oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(
                            generation_options,
                        ),
                    ),
                    ..settings
                },
                caller_stop_sequences: &[],
                cancellation: Default::default(),
                on_event: |_| {},
            },
            GenerationControlOptions {
                speculative_capture: Some(capture),
                speculative_snapshots: Some(SnapshotLimits {
                    max_snapshots: 3,
                    max_branches: 2,
                    retained_bytes: 64 << 20,
                    cumulative_copy_bytes: 256 << 20,
                }),
                ..Default::default()
            },
            |session| {
                let session = session.speculative().expect("speculative executor");
                if experiment {
                    session.intervene(edits.clone())?;
                }
                let first = session.step()?.unwrap();
                if experiment {
                    assert_eq!(first.committed_token_ids, [12]);
                    session.intervene(Vec::new())?;
                }
                if config["model_type"] == "gemma4" {
                    let forecast = session.forecast_remaining_generation(3, &Default::default()).unwrap();
                    let observed = &forecast.continuation.publication_backing;
                    assert_eq!(observed.len(), 2);
                    let body = &forecast.speculative.conditioned.as_ref().unwrap().topology.body;
                    let positions = forecast.continuation.target.current_positions;
                    let upper = body.publication_backing_bytes(positions, 3, positions, observed).unwrap().unwrap();
                    assert!(upper >= observed.iter().map(|(_, bytes)| bytes).sum::<u64>());
                    println!("Gemma paged={paged} target backing at {positions}: {observed:?}, forecast {upper} B");
                    assert!(matches!(forecast.speculative.conditioned.unwrap().topology.body.context_storage,
                        oi_kit_inference_runtime::memory_forecast::ConditionedContextStorage::PublishedAttention { copies_attention, .. } if copies_attention == (draft_device != target_device)));
                }
                captures.extend(first.captures);
                assert!(
                    session.can_snapshot(),
                    "native seed and cache must have exact storage costs: {:?}",
                    session.snapshot_support()
                );
                let saved = if paged {
                    use oi_kit_inference_core::cache::copy_profiling::measure;
                    let (saved, copies) = measure(|| session.snapshot());
                    let saved = saved?;
                    assert!(copies.is_empty(), "paged snapshot cache copies {copies:?}");
                    let (child, copies) = measure(|| session.fork(&saved));
                    let child = child?;
                    assert!(copies.is_empty(), "paged branch cache copies {copies:?}");
                    session.release_branch(&child)?;
                    saved
                } else {
                    session.snapshot()?
                };
                for epoch in 0..3 {
                    let mut tokens = Vec::new();
                    while let Some(step) = session.step()? {
                        assert_eq!(step.epoch, epoch);
                        if epoch == 0 {
                            trace.rounds.extend(step.verification.iter().cloned());
                            if compare && config["model_type"] == "gemma4" {
                                oracle_steps.push(replay_step(session.token_ids(), &step));
                            }
                        }
                        tokens.extend(step.committed_token_ids);
                        captures.extend(step.captures);
                    }
                    replays.push(tokens);
                    if epoch < 2 {
                        let before = session.snapshot_usage();
                        session.restore(&saved)?;
                        assert!(
                            session.snapshot_usage().cumulative_copy_bytes
                                > before.cumulative_copy_bytes
                        );
                    }
                }
                if compare && paged && seed == 17 && target_device == "cpu:0" && draft_device == "cpu:0" && config["model_type"] == "gemma4" {
                    let mut children = Vec::new();
                    for choice in [3, 5] {
                        let child = session.fork(&saved)?;
                        session.exchange(&child)?;
                        session.request_decoding_mode(oi_kit_inference_core::decoding::DecodingMode::Autoregressive)?;
                        for id in [choice, 7] {
                            session.force_next_token(id)?;
                            loop {
                                let step = session.step()?.expect("forced token");
                                if !step.committed_token_ids.is_empty() {
                                    assert_eq!(step.committed_token_ids, [id]);
                                    break;
                                }
                            }
                        }
                        session.exchange(&child)?;
                        children.push(child);
                    }
                    for child in children {
                        session.exchange(&child)?;
                        session.request_decoding_mode(oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(generation_options))?;
                        assert_eq!(session.token_ids().len(), 3);
                        session.force_next_token(9)?;
                        let step = loop {
                            let step = session.step()?.expect("first proposal after exchange");
                            if step.drafted.is_some() { break step; }
                            if !step.committed_token_ids.is_empty() { assert_eq!(step.committed_token_ids, [9]); }
                        };
                        sibling_steps.push(replay_step(session.token_ids(), &step));
                        while session.step()?.is_some() {}
                        session.exchange(&child)?;
                        session.release_branch(&child)?;
                    }
                }
                if experiment {
                    let original = session.token_ids().to_vec();
                    let original_sampling = session.sampling_state();
                    let child = session.fork(&saved)?;
                    session.exchange(&child)?;
                    session.override_sampling(SamplingOverride {
                        temperature: Some(0.0),
                        reseed: Some(123),
                    })?;
                    session.intervene(edits.clone())?;
                    assert!(session
                        .intervene(vec![edits[0].clone(), edits[0].clone()])
                        .is_err());
                    session.force_next_token(10)?;
                    let changed = session.snapshot()?;
                    let mut child_replays = Vec::new();
                    let mut rejected = false;
                    for pass in 0..2 {
                        let mut tokens = Vec::new();
                        let mut forced = 0;
                        while let Some(step) = session.step()? {
                            forced += usize::from(step.forced_token == Some(10));
                            rejected |= step.verification.as_ref().is_some_and(|v| {
                                v.dispositions
                                    .contains(&SpeculativeProposalDisposition::Rejected)
                            });
                            tokens.extend(step.committed_token_ids);
                            captures.extend(step.captures);
                        }
                        assert_eq!(forced, 1);
                        assert_eq!(tokens[0], 10);
                        assert!(tokens[1..].iter().all(|id| *id == 12));
                        child_replays.push(tokens);
                        if pass == 0 {
                            session.restore(&changed)?;
                        }
                    }
                    assert!(
                        rejected,
                        "independent draft edit must be rejected by the target edit"
                    );
                    assert_eq!(child_replays[0], child_replays[1]);
                    session.exchange(&child)?;
                    assert_eq!(session.run_id(), 0);
                    assert_eq!(session.token_ids(), original);
                    assert_eq!(session.sampling_state(), original_sampling);
                    session.restore(&saved)?;
                    let mut unedited = Vec::new();
                    while let Some(step) = session.step()? {
                        unedited.extend(step.committed_token_ids);
                        assert!(step
                            .captures
                            .iter()
                            .all(|c| c.capture.interventions.is_empty()));
                        captures.extend(step.captures);
                    }
                    assert_eq!(unedited, replays[0]);
                    session.release_snapshot(&changed)?;
                    session.release_branch(&child)?;
                }
                Ok(())
            },
        )
        .unwrap();
    if !oracle_steps.is_empty() {
        let DraftingPlan::External { model, .. } = plan.drafting() else {
            panic!("external materialized oracle")
        };
        check_materialized_replay(
            &target.0,
            Path::new(model),
            &prompt_ids,
            &oracle_steps,
            &sibling_steps,
            temperature,
            seed,
            matches!(
                edit,
                AssistantEdit::SlidingValues | AssistantEdit::BothPublishers
            ),
        );
    }
    if !experiment {
        if let Some(expected) = expected {
            assert_eq!(output.token_ids(), expected.token_ids());
        }
    }
    assert!(output.timing().time_to_first_token().is_some());
    trace.output = output.token_ids().to_vec();
    trace.traffic = output
        .stats()
        .drafting
        .as_ref()
        .unwrap()
        .attention_read_traffic();
    if draft_device != target_device {
        let prompt = model.encode(chat.rendered_prompt(), false).unwrap().len();
        let mut predicted = oi_kit_inference_core::speculative::AttentionReadTraffic::default();
        for round in &trace.rounds {
            if !round.proposals.token_ids.is_empty() && round.proposals.assumed_prefix.is_none() {
                let frontier = (prompt + round.proposals.position - 1) as i32;
                predicted.accumulate(
                    selected
                        .as_ref()
                        .unwrap()
                        .attention_read_bound(frontier)
                        .unwrap(),
                );
            }
        }
        assert_eq!(trace.traffic.transferred_bytes, predicted.transferred_bytes);
        assert_eq!(trace.traffic.transport_bytes, predicted.transport_bytes);
        assert_eq!(
            trace.traffic.peak_copy_workspace_bytes,
            predicted.peak_copy_workspace_bytes
        );
        assert_eq!(
            trace.traffic.peak_host_staging_bytes,
            predicted.peak_host_staging_bytes
        );
        assert_eq!(
            trace.traffic.materialized_bytes,
            predicted.materialized_bytes
        );
        assert!(trace.traffic.peak_source_workspace_bytes <= predicted.peak_source_workspace_bytes);
        assert_eq!(trace.traffic.peak_source_workspace_bytes > 0, paged);
    }
    for capture in &captures {
        for record in &capture.capture.records {
            let Some(CapturePayload::Candidates(candidates)) = &record.payload else {
                panic!()
            };
            if capture.role == SpeculativeCaptureRole::Draft {
                let mut row = candidates
                    .candidates
                    .iter()
                    .map(|candidate| (candidate.token_id, candidate.score))
                    .collect::<Vec<_>>();
                row.sort_by_key(|(id, _)| *id);
                trace.scores.push((capture.position, row));
            }
            let domain = candidates
                .domain
                .expect("speculative sampling exposes the exact domain");
            assert_eq!(domain.vocabulary, 64);
            assert!(domain.allowed_tokens > 1, "capture precedes forced choices");
            if !compare {
                super::candidate_domain::assert_domain(candidates);
            }
        }
    }
    assert_eq!(replays[0], replays[1]);
    assert_eq!(replays[0], replays[2]);
    if replays[0].is_empty() {
        // This greedy fixture terminates at prefill, before any draft block.
        assert!(compare && temperature == 0.0 && output.token_ids().len() == 1);
        return trace;
    }
    assert!(captures
        .iter()
        .any(|c| c.role == SpeculativeCaptureRole::Draft));
    assert!(captures
        .iter()
        .any(|c| c.role == SpeculativeCaptureRole::Target && c.position > 0));
    assert!(captures
        .iter()
        .all(|c| c.capture.records.iter().all(|r| r.payload.is_some())));
    if experiment {
        use oi_kit_inference_core::intervention::InterventionOutcome;
        for role in [
            SpeculativeCaptureRole::Target,
            SpeculativeCaptureRole::Draft,
        ] {
            assert!(captures.iter().any(|capture| capture.role == role
                && capture.capture.interventions.iter().any(|record| matches!(
                    record.outcome,
                    InterventionOutcome::Applied
                ) && !record
                    .evidence
                    .is_empty())));
        }
    }
    assert!(captures
        .windows(2)
        .all(|pair| pair[0].capture.cumulative_usage.captures
            < pair[1].capture.cumulative_usage.captures));
    trace
}

fn replay_step(
    ids: &[u32],
    step: &oi_kit_inference_runtime::speculative::ControlledSpeculativeStep,
) -> serde_json::Value {
    let rows = step
        .captures
        .iter()
        .map(|capture| {
            let Some(CapturePayload::Candidates(candidates)) = &capture.capture.records[0].payload
            else {
                panic!("expected full score row")
            };
            let mut scores = vec![None; 64];
            for candidate in &candidates.candidates {
                scores[candidate.token_id as usize] = Some(candidate.score);
            }
            assert!(scores.iter().all(Option::is_some));
            serde_json::json!({"position":capture.position,"role":capture.role,"scores":scores})
        })
        .collect::<Vec<_>>();
    serde_json::json!({"ids":ids,"drafted":step.drafted,"verification":step.verification,"rows":rows})
}

fn check_materialized_replay(
    target: &Path,
    draft: &Path,
    prompt: &[u32],
    steps: &[serde_json::Value],
    siblings: &[serde_json::Value],
    temperature: f32,
    seed: u64,
    zero_sliding_values: bool,
) {
    // Supply raw PRNG variates only. Filtering, acceptance and residual sampling belong to the scalar reference.
    use safemlx::ops::indexing::TryIndexOp;
    let queue =
        safemlx::Stream::new_with_device(&safemlx::Device::new(safemlx::DeviceType::Cpu, 0));
    let split = |key| safemlx::random::split_n(key, 2, &queue).unwrap();
    let mut key = split(safemlx::random::key(seed).unwrap())
        .try_index_device(1, &queue)
        .unwrap();
    let draws: Vec<_> = (0..if temperature > 0.0 { 24 } else { 0 })
        .map(|_| {
            let children = split(key.clone());
            key = children.try_index_device(0, &queue).unwrap();
            let draw = children.try_index_device(1, &queue).unwrap();
            safemlx::random::uniform::<_, f32>(0.0, 1.0, &[1], &draw, &queue)
                .unwrap()
                .try_item::<f32>(&queue)
                .unwrap()
        })
        .collect();
    let runner = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../oi-kit-inference-evaluation/scripts/gemma4_committed_read_reference.py");
    let mut process = std::process::Command::new("python3")
        .arg(runner)
        .arg(target)
        .arg(draft)
        .stdin(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    serde_json::to_writer(
        process.stdin.take().unwrap(),
        &serde_json::json!({"prompt":prompt, "steps":steps, "siblings":siblings,"greedy":temperature == 0., "temperature":temperature, "draws":draws,"zero_sliding_values":zero_sliding_values}),
    )
    .unwrap();
    assert!(
        process.wait().unwrap().success(),
        "independent Gemma replay"
    );
}
