//! Released Candle acceptance for embedded and conditioned drafting.

use oi_kit_inference::api::{
    inspect_artifact, ArtifactSource, GenerationControlOptions, GenerationRequest, LoadedModel,
    OutputMode, PreparedChatGenerationSettings, PreparedChatInput, PreparedTextModel,
    SpeculativeActivationPhase, SpeculativeActivationPlan, TextModelOptions,
    SPECULATIVE_ACTIVATION_SCHEMA_VERSION,
};
use oi_kit_inference::runtime::chat::ChatTemplateRequest;
use oi_kit_inference_backend_candle::{CandleBackendFactory, CandleContext};
use oi_kit_inference_core::{
    capture::{
        CaptureInvocationBounds, CaptureLimitPolicy, CaptureLimits, CapturePlan, CaptureProvenance,
        CaptureSelection, CaptureTransform, CaptureUsage, CAPTURE_SCHEMA_VERSION,
    },
    decoding::{SpeculationOptions, SpeculationOptionsRequest},
    execution_control::SnapshotLimits,
    intervention::{
        InterventionAction, InterventionDtype, InterventionEvidence, InterventionOperation,
        InterventionOutcome, InterventionPlan, INTERVENTION_SCHEMA_VERSION,
    },
    DevicePlan, DraftPlacementPlan, DraftingPlan, ExecutionPlan, GenerationConfigOverrides,
    ModelLoadOptions, PagedStatePlan, RealizedDrafting, ResidencyPlan,
};
use oi_kit_inference_runtime::ModelLoadFacts;
use oi_kit_inference_runtime::{
    speculative::autoregressive::{LocalCausalDraft, LocalCausalSession},
    NormalizedLoadRequest,
};

type Target = LoadedModel<CandleContext, LocalCausalSession<CandleContext>>;
type Drafting = RealizedDrafting<LocalCausalDraft<CandleContext>>;
type ProbeResult<T> = Result<T, Box<dyn std::error::Error>>;

const TARGET_POINT: &str = "model.layers.3.attention.write";
const PREDICTION_POINT: &str = "mtp.layers.0.prediction.readout.normalized";

fn activation_plan() -> SpeculativeActivationPlan {
    let limit = CaptureUsage {
        captures: 24,
        retained_bytes: 256 << 20,
        host_bytes: 16 << 20,
        encoded_bytes: 1 << 20,
    };
    SpeculativeActivationPlan {
        schema_version: SPECULATIVE_ACTIVATION_SCHEMA_VERSION,
        captures: CapturePlan {
            schema_version: CAPTURE_SCHEMA_VERSION,
            provenance: CaptureProvenance::ContentExact,
            selections: [TARGET_POINT, PREDICTION_POINT]
                .into_iter()
                .map(|path| CaptureSelection {
                    id: path.into(),
                    path: path.into(),
                    schedule: Default::default(),
                    slices: vec![],
                    transform: CaptureTransform::Preview { max_elements: 8 },
                })
                .collect(),
            limits: CaptureLimits {
                per_step: limit,
                cumulative: limit.checked_mul(24).unwrap(),
                physical_native_bytes: None,
                on_limit: CaptureLimitPolicy::Fail,
            },
        },
        interventions: InterventionPlan {
            schema_version: INTERVENTION_SCHEMA_VERSION,
            operations: vec![InterventionOperation {
                id: "scale-prediction".into(),
                target: PREDICTION_POINT.into(),
                schedule: Default::default(),
                slices: vec![],
                action: InterventionAction::Scale {
                    dtype: InterventionDtype::Bfloat16,
                    factor: 0.5,
                },
                evidence: InterventionEvidence::Preview { max_elements: 8 },
            }],
        },
        bounds: CaptureInvocationBounds {
            batch: 1,
            max_sequence: 64,
            max_context: None,
            max_predictions: 6,
        },
    }
}

fn exercise(
    target: &mut Target,
    drafting: &mut Drafting,
    depth: usize,
    handoff: Option<(bool, bool)>,
) -> ProbeResult<()> {
    use SpeculativeActivationPhase as Phase;

    let chat = target.prepare_chat(ChatTemplateRequest {
        messages: vec![serde_json::json!({
            "role":"user",
            "content":"What is the capital of France?"
        })],
        add_generation_prompt: true,
        ..Default::default()
    })?;
    let embedded = !drafting.is_external();
    let options: SpeculationOptions = SpeculationOptionsRequest {
        max_draft_tokens: depth.try_into().unwrap(),
        ..Default::default()
    }
    .try_into()?;
    for do_sample in [false, true] {
        let settings = PreparedChatGenerationSettings {
            seed: 12,
            overrides: GenerationConfigOverrides {
                do_sample: Some(do_sample),
                max_new_tokens: Some(if embedded { 5 } else { 6 }),
                temperature: Some(0.85),
                top_k: Some(32),
                top_p: Some(0.95),
                min_p: Some(0.05),
                repetition_penalty: Some(1.0),
                repeat_last_n: Some(64),
                frequency_penalty: Some(0.0),
                presence_penalty: Some(0.0),
            },
            ..Default::default()
        };
        let request = || GenerationRequest {
            input: PreparedChatInput::RenderedPrompt(&chat),
            output_mode: OutputMode::Text,
            settings,
            caller_stop_sequences: &[],
            cancellation: Default::default(),
            control_handle: None,
            on_event: |_: oi_kit_inference_core::SemanticEvent| {},
        };
        target.reset()?;
        let baseline = target.session().generate(request())?;
        target.reset()?;
        let ordinary = target
            .drafting_session(drafting.as_speculative_draft().unwrap(), Some(options))
            .generate(request())?;
        let instrumented = embedded && !do_sample;
        let activations = instrumented
            .then(|| target.prepare_speculative_activations(activation_plan()))
            .transpose()?;
        target.reset()?;

        let mut applied = 0;
        let mut proposals = 0;
        let controlled = target
            .drafting_session(drafting.as_speculative_draft().unwrap(), Some(options))
            .with_controlled(
                request(),
                GenerationControlOptions {
                    speculative_activations: activations,
                    speculative_snapshots: Some(SnapshotLimits {
                        max_snapshots: 1,
                        max_branches: 1,
                        retained_bytes: 2 << 30,
                        cumulative_copy_bytes: 4 << 30,
                    }),
                    ..Default::default()
                },
                |control| {
                    let session = control.speculative().unwrap();
                    let initial = session.step()?.unwrap();
                    if instrumented {
                        assert!(initial.activations.iter().any(|activation| {
                            activation.phase == Phase::TargetPrefill
                                && activation.captures.records.iter().any(|record| {
                                    record.path == TARGET_POINT && record.payload.is_some()
                                })
                        }));
                    }
                    let saved = session.snapshot()?;
                    let branch = instrumented.then(|| session.fork(&saved)).transpose()?;
                    let branch_position = session.token_ids().len();
                    let mut last_invocation = 0;
                    let mut encoded = 0;
                    let mut finish =
                        |session: &mut dyn oi_kit_inference::api::ControlledSpeculativeSession| {
                            while let Some(step) = session.step()? {
                                for activation in step.activations {
                                    assert!(activation.invocation > last_invocation);
                                    last_invocation = activation.invocation;
                                    assert!(
                                        activation.captures.cumulative_usage.encoded_bytes
                                            >= encoded
                                    );
                                    encoded = activation.captures.cumulative_usage.encoded_bytes;
                                    if activation.phase == (Phase::Proposal { depth: 0 }) {
                                        proposals += 1;
                                    }
                                    for edit in activation.captures.interventions {
                                        if edit.outcome == InterventionOutcome::Applied {
                                            assert!(matches!(
                                                activation.phase,
                                                Phase::Proposal { depth: 0 }
                                                    | Phase::PredictionPrefill
                                                    | Phase::PredictionReplay
                                            ));
                                            assert_eq!(edit.evidence.len(), 2);
                                            assert_ne!(
                                                edit.evidence[0].payload,
                                                edit.evidence[1].payload
                                            );
                                            applied += 1;
                                        }
                                    }
                                }
                            }
                            Ok::<_, oi_kit_inference::api::SpeculativeControlError>(())
                        };
                    finish(session)?;
                    let tokens = session.token_ids().to_vec();
                    let copy_bytes = session.snapshot_usage().cumulative_copy_bytes;
                    session.restore(&saved)?;
                    assert!(session.snapshot_usage().cumulative_copy_bytes > copy_bytes);
                    finish(session)?;
                    assert_eq!(session.token_ids(), tokens);
                    if let Some(branch) = branch {
                        session.exchange(&branch)?;
                        let forced = if tokens[branch_position] == 42 {
                            43
                        } else {
                            42
                        };
                        session.force_next_token(forced)?;
                        finish(session)?;
                        assert_eq!(session.token_ids()[branch_position], forced);
                        session.exchange(&branch)?;
                        assert_eq!(session.token_ids(), tokens);
                    }
                    Ok(())
                },
            )?;
        assert_eq!(controlled.token_ids, ordinary.token_ids);
        let stats = ordinary.stats().drafting.as_ref().unwrap();
        assert!(stats.draft_tokens() > 0);
        if !do_sample {
            assert_eq!(baseline.token_ids, ordinary.token_ids);
            assert!(stats.accepted_tokens() > 0);
        }
        if let Some((copies, paged)) = handoff {
            let traffic = stats.attention_read_traffic();
            assert_eq!(traffic.transferred_bytes > 0, copies);
            assert_eq!(traffic.materialized_bytes > 0, copies && paged);
            println!("conditioned K/V traffic {traffic:?}");
        }
        if instrumented {
            assert!(proposals > 0 && applied > 0);
        }
        println!(
            "embedded={embedded} stochastic={do_sample} accepted={}/{} edits={applied} tokens={:?}",
            stats.accepted_tokens(),
            stats.draft_tokens(),
            ordinary.token_ids,
        );
    }
    Ok(())
}

/// Captures every raw draft score and decision at the same incorporated frontiers on both placements.
fn released_score_trace(
    target: &mut Target,
    drafting: &mut Drafting,
) -> ProbeResult<(
    Vec<Vec<f32>>,
    Vec<oi_kit_inference_runtime::speculative::SpeculativeVerificationRecord>,
    Vec<u32>,
)> {
    use oi_kit_inference_core::capture::CapturePayload;
    use oi_kit_inference_core::speculative::SpeculativeCaptureRole;
    let chat = target.prepare_chat(ChatTemplateRequest {
        messages: vec![
            serde_json::json!({"role":"user","content":"What is the capital of France?"}),
        ],
        add_generation_prompt: true,
        ..Default::default()
    })?;
    let settings = PreparedChatGenerationSettings {
        seed: 12,
        overrides: GenerationConfigOverrides {
            do_sample: Some(false),
            max_new_tokens: Some(6),
            ..Default::default()
        },
        ..Default::default()
    };
    let limit = CaptureUsage {
        captures: 32,
        retained_bytes: 512 << 20,
        host_bytes: 512 << 20,
        encoded_bytes: 512 << 20,
    };
    let capture = target.prepare_speculative_capture(
        settings,
        CapturePlan {
            schema_version: CAPTURE_SCHEMA_VERSION,
            provenance: CaptureProvenance::ContentExact,
            selections: vec![CaptureSelection {
                id: "scores".into(),
                path: oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH.into(),
                schedule: Default::default(),
                slices: vec![],
                transform: CaptureTransform::Preview {
                    max_elements: 262144,
                },
            }],
            limits: CaptureLimits {
                per_step: limit,
                cumulative: CaptureUsage {
                    captures: 128,
                    retained_bytes: 8 << 30,
                    host_bytes: 8 << 30,
                    encoded_bytes: 8 << 30,
                },
                physical_native_bytes: None,
                on_limit: CaptureLimitPolicy::Fail,
            },
        },
    )?;
    let options = SpeculationOptionsRequest {
        max_draft_tokens: 2.try_into().unwrap(),
        scheduler: oi_kit_inference_core::generation::SpeculativeSchedulerOptions::default()
            .with_lookahead(false),
        ..Default::default()
    }
    .try_into()?;
    let (mut rows, mut rounds) = (Vec::new(), Vec::new());
    let output = target
        .drafting_session(drafting.as_speculative_draft().unwrap(), Some(options))
        .with_controlled(
            GenerationRequest {
                input: PreparedChatInput::RenderedPrompt(&chat),
                output_mode: OutputMode::Text,
                settings,
                caller_stop_sequences: &[],
                cancellation: Default::default(),
                control_handle: None,
                on_event: |_| {},
            },
            GenerationControlOptions {
                speculative_capture: Some(capture),
                trace_limits: oi_kit_inference::api::TraceLimits {
                    per_record_bytes: 64 << 20,
                    total_bytes: 512 << 20,
                },
                ..Default::default()
            },
            |control| {
                let session = control.speculative().unwrap();
                let mut measured_backing = false;
                while let Some(step) = session.step()? {
                    if !measured_backing {
                        let forecast = session.forecast_remaining_generation(2, &Default::default()).unwrap();
                        let positions = forecast.continuation.target.current_positions;
                        let backing = &forecast.continuation.publication_backing;
                        let body = &forecast.speculative.conditioned.as_ref().unwrap().topology.body;
                        let upper = body.publication_backing_bytes(positions, 2, positions, backing).unwrap().unwrap();
                        assert!(!backing.is_empty());
                        assert!(upper >= backing.iter().map(|(_, bytes)| bytes).sum::<u64>());
                        println!("released publisher backing at {positions}: {backing:?}, forecast {upper} B");
                        measured_backing = true;
                    }
                    rounds.extend(step.verification);
                    for capture in step
                        .captures
                        .into_iter()
                        .filter(|c| c.role == SpeculativeCaptureRole::Draft)
                    {
                        for record in capture.capture.records {
                            let Some(CapturePayload::Tensor(t)) = record.payload else {
                                panic!("missing draft score row")
                            };
                            let oi_kit_inference_core::TensorObservationData::F32(values) =
                                t.data()
                            else {
                                panic!("expected floating scores")
                            };
                            assert_eq!(values.len(), 262144);
                            rows.push(values.clone());
                        }
                    }
                }
                Ok(())
            },
        )?;
    let traffic = output
        .stats()
        .drafting
        .as_ref()
        .unwrap()
        .attention_read_traffic();
    println!("controlled released assistant traffic {traffic:?}");
    assert!(traffic
        .peak_scan_scratch_bytes
        .is_some_and(|bytes| bytes > 0));
    Ok((rows, rounds, output.token_ids))
}

fn run() -> ProbeResult<()> {
    let mut arguments = std::env::args_os().skip(1);
    let embedded_path = arguments.next().expect("embedded checkpoint directory");
    let target_path = arguments.next().expect("conditioned target artifact");
    let assistant_path = arguments.next().expect("conditioned assistant directory");
    let mut arguments = arguments.peekable();
    let paged = arguments
        .next_if(|argument| argument == "--paged")
        .is_some();
    let placement = arguments.next().unwrap_or_else(|| "cpu:0".into());
    let placement = placement.into_string().expect("device placement is UTF-8");
    let device = DevicePlan::new("candle", placement)?;
    let placement = match arguments.next_if(|arg| arg != "--compare-reads") {
        Some(draft) => DraftPlacementPlan::Device {
            device: DevicePlan::new("candle", draft.into_string().expect("UTF-8 device"))?,
        },
        None => DraftPlacementPlan::Target,
    };

    if embedded_path != "-" {
        let embedded = inspect_artifact(&ArtifactSource::new(embedded_path))?;
        let draft_plan = DraftingPlan::Embedded {
            max_draft_tokens: 1,
            lookahead: false,
            adaptive_lookahead: false,
        };
        let request = NormalizedLoadRequest::default().with_drafting_plan(&draft_plan)?;
        let mut target = PreparedTextModel::from_artifact(embedded, TextModelOptions::default())?
            .load_on::<_, ModelLoadFacts<_>>(
            CandleContext::open(&device)?,
            ModelLoadOptions::new(request),
        )?;
        exercise(&mut target, &mut RealizedDrafting::Embedded, 1, None)?;
        drop(target);
    }

    let compare_reads = arguments
        .next_if(|argument| argument == "--compare-reads")
        .is_some();
    let target = inspect_artifact(&ArtifactSource::new(target_path.clone()))?;
    let copies = matches!(&placement, DraftPlacementPlan::Device { device: draft }
        if draft != &device || device.device().starts_with("metal:"));
    let plan = ExecutionPlan::fully_resident(device).with_drafting(DraftingPlan::External {
        model: assistant_path
            .into_string()
            .expect("assistant path is UTF-8"),
        residency: ResidencyPlan::FullyResident,
        placement,
        max_draft_tokens: 2,
        lookahead: false,
        adaptive_lookahead: false,
    });
    let plan = if paged {
        plan.with_paged_state(PagedStatePlan::new(4, 512 << 20, 512 << 20)?)
    } else {
        plan
    };
    let factory = CandleBackendFactory::for_device(plan.device())?;
    let mut model = PreparedTextModel::from_artifact(target, TextModelOptions::default())?
        .select_execution_plan(&factory, &plan, None)?
        .load()?;
    let (target, draft) = model.parts_mut();
    if compare_reads {
        let (result, copies) =
            oi_kit_inference_runtime::speculative::conformance::with_dense_publications(|| {
                released_score_trace(target, draft)
            });
        let (reference, rounds, ids) = result?;
        assert!(copies >= 2, "reference must copy both declared publishers");
        println!("materialized {copies} independent publisher pairs");
        drop(model);
        let target = inspect_artifact(&ArtifactSource::new(target_path))?;
        let mut model = PreparedTextModel::from_artifact(target, TextModelOptions::default())?
            .select_execution_plan(&factory, &plan, None)?
            .load()?;
        let (target, draft) = model.parts_mut();
        let (actual, actual_rounds, actual_ids) = released_score_trace(target, draft)?;
        assert_eq!(actual_rounds, rounds);
        assert_eq!(actual_ids, ids);
        assert_eq!(actual.len(), reference.len());
        assert!(!actual.is_empty());
        let mut max_error = 0f32;
        for (row, dense) in actual.iter().zip(reference) {
            for (&a, b) in row.iter().zip(dense) {
                if a != b {
                    assert!(a.is_finite() && b.is_finite());
                    max_error = max_error.max((a - b).abs());
                }
            }
        }
        println!("released BF16: {} x 262144 raw draft scores, {} matching rounds, output {ids:?}, maximum absolute difference from reference {max_error}",actual.len(),rounds.len());
        assert!(max_error <= 0.125);
        Ok(())
    } else {
        exercise(target, draft, 2, Some((copies, paged)))
    }
}

fn main() {
    std::thread::Builder::new()
        .stack_size(96 << 20)
        .spawn(|| run().unwrap())
        .unwrap()
        .join()
        .unwrap();
}
