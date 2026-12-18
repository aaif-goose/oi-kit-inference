use super::backend;
use anyhow::{ensure, Context, Result};
use oi_kit_inference::api::{
    inspect_artifact, ArtifactSource, ChatInputRequest, ChatMessage, ChatPart,
    GenerationControlOptions, GenerationRequest, OutputMode, PreparedChatGenerationSettings,
    PreparedChatInput, PreparedTextModel,
};
use oi_kit_inference_core::{
    execution_control::SnapshotLimits, generation::SpeculativeRequestStatus, DraftingPlan,
    ExecutionPlan, FinishReason, GenerationConfigOverrides,
};
use std::{fs, path::Path};

pub(super) fn compare_embedded(path: &Path, max_draft_tokens: usize) -> Result<()> {
    compare(
        path,
        DraftingPlan::Embedded {
            max_draft_tokens,
            lookahead: false,
            adaptive_lookahead: false,
        },
    )
}

pub(super) fn compare_dspark(
    path: &Path,
    proposal: &mut super::deepseek_draft::Proposal,
) -> Result<()> {
    compare_execution(
        path,
        DraftingPlan::Embedded {
            max_draft_tokens: 4,
            lookahead: false,
            adaptive_lookahead: false,
        },
        None,
        None,
        None,
        None,
        Some(proposal),
    )
}

pub(super) fn compare_standalone_mtp(path: &Path, draft: &Path) -> Result<()> {
    use oi_kit_inference_core::{artifact::CompanionSelection, ArtifactCompanionRole};

    let role = ArtifactCompanionRole::Named("deepseek-v4-draft".into());
    for (selection, expected) in [
        (CompanionSelection::Explicit(draft.to_path_buf()), true),
        (CompanionSelection::Disabled, false),
    ] {
        let inspection =
            inspect_artifact(&ArtifactSource::new(path).with_companion(role.clone(), selection))?;
        ensure!(
            inspection
                .architecture_plan()
                .prediction_target_projection()?
                .is_some()
                == expected,
            "unexpected standalone MTP companion selection"
        );
    }
    compare_execution(
        path,
        DraftingPlan::Embedded {
            max_draft_tokens: 1,
            lookahead: false,
            adaptive_lookahead: false,
        },
        None,
        None,
        None,
        Some((path, draft)),
        None,
    )
}

pub(super) fn compare_assistant(path: &Path, assistant: &Path) -> Result<()> {
    compare(path, external_draft(assistant)?)
}

fn external_draft(assistant: &Path) -> Result<DraftingPlan> {
    Ok(DraftingPlan::External {
        model: assistant
            .to_str()
            .context("assistant path is not UTF-8")?
            .to_owned(),
        residency: Default::default(),
        placement: oi_kit_inference_core::DraftPlacementPlan::Target,
        max_draft_tokens: 3,
        lookahead: false,
        adaptive_lookahead: false,
    })
}

pub(super) fn compare_selector_request(
    path: &Path,
    assistant: &Path,
    media: Option<&ChatPart>,
    probe: &str,
) -> Result<()> {
    compare_execution(
        path,
        external_draft(assistant)?,
        None,
        media,
        Some(probe),
        None,
        None,
    )
}

fn compare(path: &Path, drafting: DraftingPlan) -> Result<()> {
    compare_with_prediction_source(path, drafting, None)
}

pub(super) fn compare_prediction_source(
    path: &Path,
    source: &Path,
    max_draft_tokens: usize,
) -> Result<()> {
    compare_with_prediction_source(
        path,
        DraftingPlan::Embedded {
            max_draft_tokens,
            lookahead: false,
            adaptive_lookahead: false,
        },
        Some(source),
    )
}

fn compare_with_prediction_source(
    path: &Path,
    drafting: DraftingPlan,
    source: Option<&Path>,
) -> Result<()> {
    compare_execution(
        path,
        drafting,
        source,
        None,
        None,
        source.map(|draft| (path, draft)),
        None,
    )
}

/// Run the ordinary native MTP implementation on a decoded view while the
/// publisher independently reads the original target and tail from GGUF.
#[cfg(feature = "image")]
pub(super) fn compare_embedded_view(view: &Path, original: &Path) -> Result<()> {
    compare_execution(
        view,
        DraftingPlan::Embedded {
            max_draft_tokens: 1,
            lookahead: false,
            adaptive_lookahead: false,
        },
        None,
        None,
        None,
        Some((original, original)),
        None,
    )
}

fn request<P>(
    settings: PreparedChatGenerationSettings,
    input: PreparedChatInput<'_, P>,
) -> GenerationRequest<'_, P, impl FnMut(oi_kit_inference_core::generation::SemanticEvent)> {
    GenerationRequest {
        input,
        output_mode: OutputMode::Text,
        settings,
        caller_stop_sequences: &[],
        cancellation: Default::default(),
        control_handle: None,
        on_event: |_| {},
    }
}

fn compare_execution(
    path: &Path,
    drafting: DraftingPlan,
    source: Option<&Path>,
    media: Option<&ChatPart>,
    probe: Option<&str>,
    artifacts: Option<(&Path, &Path)>,
    mut proposal: Option<&mut super::deepseek_draft::Proposal>,
) -> Result<()> {
    let check_uninterrupted = probe.is_some();
    let draft_input = probe.unwrap_or("draft");
    let chat_template = if media.is_some() && path.is_file() {
        path.parent().context("missing GGUF directory")?
    } else {
        path
    }
    .join("chat_template.jinja");
    if (path.is_dir() || media.is_some()) && !chat_template.exists() {
        fs::write(chat_template, "{{ messages[0].content }}")?;
    }
    let (device, factory) = backend::selection()?;
    let rank = crate::selected_ring_rank();
    let mut target = ExecutionPlan::fully_resident(device);
    if let Some(rank) = rank {
        target = target.with_topology(rank.topology());
    }
    let (reference_target, companion) = artifacts.unwrap_or((path, path));
    let capacity = drafting
        .max_draft_tokens()
        .context("missing draft capacity")?;
    let assistant = match &drafting {
        DraftingPlan::External { model, .. } => Some(std::path::PathBuf::from(model)),
        _ => Some(companion.to_owned()),
    };
    let mut drafting = target.clone().with_drafting(drafting);
    if let Some(source) = source {
        drafting = drafting.with_prediction_source(source);
    }
    let load = |plan: &ExecutionPlan| -> Result<_> {
        let artifact = inspect_artifact(&ArtifactSource::new(path))?;
        let parallel = rank
            .map(|rank| -> Result<_> {
                use oi_kit_inference_core::communication::{
                    CommunicationCompletionPolicy, PipelineActivationDtype,
                };
                use oi_kit_inference_runtime::{ParallelLoadRequest, PipelineWireContract};
                Ok(ParallelLoadRequest::new(
                    rank,
                    PipelineWireContract::new(PipelineActivationDtype::Float32),
                    1,
                    32,
                    CommunicationCompletionPolicy::new(
                        std::time::Duration::from_secs(30),
                        oi_kit_inference_core::CompletionCancellationMode::QuarantineUntilComplete,
                    )?,
                )?)
            })
            .transpose()?;
        Ok(
            PreparedTextModel::from_artifact(artifact, Default::default())?
                .select_execution_plan(&factory, plan, parallel)?
                .load()?,
        )
    };
    let input = || ChatInputRequest {
        messages: vec![ChatMessage::User(
            std::iter::once(ChatPart::Text("ABCDEFGHIJKLM".into()))
                .chain(media.cloned())
                .collect(),
        )],
        ..Default::default()
    };
    let settings = PreparedChatGenerationSettings {
        overrides: GenerationConfigOverrides {
            max_new_tokens: Some(8),
            temperature: Some(0.0),
            ..Default::default()
        },
        ..Default::default()
    };
    let prefix = || vec![1, 17, 7, 4, 17, 5, 6, 8, 41, 12, 31, 33, 14];
    // Companion-only cases still require target prefill and cached decode
    // scores. A draft can share vocabulary or hidden states with its target.
    let target_input = if draft_input == "draft-accept" {
        "target-accept"
    } else {
        "target"
    };
    if rank.is_none() && media.is_none() {
        super::check("publisher_fp32", target_input, || {
            let inspection = inspect_artifact(&ArtifactSource::new(path))?;
            let family = inspection.configuration().family().to_owned();
            let prepared = PreparedTextModel::from_artifact(inspection, Default::default())?;
            let selected = oi_kit_inference_core::select_execution_plan_target(
                &factory,
                &target,
                prepared.artifact().clone(),
                None,
            )?;
            let mut runtime =
                oi_kit_inference_core::realize_execution_plan_target(&factory, &target, selected)?
                    .install::<super::TextDriver>()?;
            let prompt = prefix()
                .into_iter()
                .map(i32::try_from)
                .collect::<Result<Vec<_>, _>>()?;
            let continuation = [21, 12, 31, 4];
            let scores = super::prefill(&mut runtime, &prompt)?;
            let rows = super::cached_rows(&mut runtime, scores, &continuation)?;
            super::publisher(
                reference_target,
                &family,
                &prompt,
                &continuation,
                &rows,
                target_input,
            )
        });
    }
    let mut baseline = load(&target)?;
    let prepared = baseline.model_mut().prepare_chat_input(input())?;
    if media.is_some() {
        ensure!(
            prepared.count().media_positions > 0,
            "missing media positions"
        );
    }
    let (chat, payload) = prepared.into_parts();
    let expected = baseline.generate(request(
        settings,
        if media.is_some() {
            payload.into_input(baseline.model(), &chat)?
        } else {
            PreparedChatInput::token_ids(&chat, prefix())
        },
    ))?;
    drop(baseline);
    let mut session = load(&drafting)?;
    let (chat, payload) = session
        .model_mut()
        .prepare_chat_input(input())?
        .into_parts();
    #[cfg(not(feature = "tensor-capture"))]
    if assistant.is_some() && rank.is_none() {
        anyhow::bail!("draft reference requires the tensor-capture feature");
    }
    #[cfg(feature = "tensor-capture")]
    if let Some(assistant) = assistant.filter(|_| rank.is_none()) {
        let mut observe = |label: &str| -> Result<()> {
            use oi_kit_inference::api::TraceLimits;
            use oi_kit_inference_core::{
                capture::*, speculative::SpeculativeCaptureRole, TensorObservationData,
            };
            let usage = CaptureUsage {
                captures: 64,
                retained_bytes: 64 << 20,
                host_bytes: 64 << 20,
                encoded_bytes: 128 << 20,
            };
            let capture = session.model().prepare_speculative_capture(
                settings,
                CapturePlan {
                    schema_version: CAPTURE_SCHEMA_VERSION,
                    provenance: Default::default(),
                    selections: vec![CaptureSelection {
                        id: "logits".into(),
                        path: oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH.into(),
                        schedule: Default::default(),
                        slices: vec![],
                        transform: CaptureTransform::FullTensor,
                    }],
                    limits: CaptureLimits {
                        per_step: usage,
                        cumulative: usage,
                        physical_native_bytes: None,
                        on_limit: CaptureLimitPolicy::Fail,
                    },
                },
            )?;
            let mut rows = Vec::new();
            let mut positions = Vec::new();
            let mut proposals = Vec::new();
            let mut verified_positions = Vec::new();
            let mut proposal_activations = Vec::new();
            // Single-token MTP consumes each verified prefix and reuses a
            // prediction cache. Block drafters see one whole tentative block.
            let cached_mtp = capacity == 1;
            let choices = [21, 12, 31, 4];
            let (_, capture_payload) = session
                .model_mut()
                .prepare_chat_input(input())?
                .into_parts();
            let capture_input = if media.is_some() {
                capture_payload.into_input(session.model(), &chat)?
            } else {
                PreparedChatInput::token_ids(&chat, prefix())
            };
            let artifact = inspect_artifact(&ArtifactSource::new(path))?;
            let family = artifact.configuration().family();
            let (prompt, observation) = if let Some(part) = media {
                #[cfg(not(feature = "image"))]
                anyhow::bail!("image feature required for multimodal draft capture");
                #[cfg(feature = "image")]
                {
                    use oi_kit_inference_core::ModelCapabilitySession;
                    let inspection = inspect_artifact(&ArtifactSource::new(path))?;
                    let prepared =
                        PreparedTextModel::from_artifact(inspection, Default::default())?;
                    let selected = oi_kit_inference_core::select_execution_plan_target(
                        &factory,
                        &target,
                        prepared.artifact().clone(),
                        None,
                    )?;
                    let runtime = oi_kit_inference_core::realize_execution_plan_target(
                        &factory, &target, selected,
                    )?
                    .install::<super::TextDriver>()?;
                    let prompt = capture_input
                        .prepared_prompt()
                        .context("missing multimodal draft input")?;
                    let ids = super::TextDriver::prepared_input_token_ids(&runtime, prompt)?;
                    let observation =
                        super::multimodal::observe_media(&runtime, prompt, part, family)?;
                    (ids, Some(observation))
                }
            } else {
                (prefix(), None)
            };
            let activations = proposal
                .as_ref()
                .map(|_| {
                    session
                        .model()
                        .prepare_speculative_activations(super::deepseek_draft::Proposal::plan())
                })
                .transpose()?;
            let output = session.with_controlled(
                request(settings, capture_input),
                GenerationControlOptions {
                    speculative_capture: Some(capture),
                    speculative_activations: activations,
                    trace_limits: TraceLimits {
                        per_record_bytes: 32 << 20,
                        total_bytes: 128 << 20,
                    },
                    ..Default::default()
                },
                |control| {
                    let lane = control.speculative().expect("expected bound assistant");
                    while let Some(step) = lane.step()? {
                        if !cached_mtp && !proposals.is_empty() {
                            continue;
                        }
                        proposal_activations.extend(step.activations);
                        for prediction in step.captures {
                            if prediction.role == SpeculativeCaptureRole::Draft {
                                for record in prediction.capture.records {
                                    if let Some(CapturePayload::Tensor(row)) = record.payload {
                                        if let TensorObservationData::F32(scores) = row.data() {
                                            positions.push(prediction.position);
                                            rows.push(scores.to_vec());
                                        }
                                    }
                                }
                            }
                        }
                        if let Some(verification) = step.verification {
                            let block = verification.proposals;
                            let end = block.position + block.token_ids.len();
                            verified_positions.extend(block.position..end);
                            proposals.extend(block.token_ids);
                        }
                        // Supplement the ordinary run with committed MTP
                        // prefixes that include an accepted token and a bonus.
                        // Force only the choice. Captures retain raw logits.
                        if label == "draft-cache"
                            && lane.status() == SpeculativeRequestStatus::ReadyToDraft
                        {
                            lane.force_next_token(choices[proposals.len() % choices.len()])?;
                        }
                    }
                    Ok(())
                },
            )?;
            ensure!(
                label == "draft-cache" || output.token_ids == expected.token_ids,
                "capture changed speculative output"
            );
            ensure!(
                !proposals.is_empty() && proposals.len() == rows.len(),
                "incomplete speculative observations"
            );
            let positions = positions
                .into_iter()
                .map(usize::try_from)
                .collect::<Result<Vec<_>, _>>()?;
            ensure!(
                positions == verified_positions,
                "draft observations do not cover the verified block"
            );
            ensure!(positions[0] == 1, "expected a single committed anchor");
            if label == "draft-cache" {
                ensure!(
                    positions
                        .iter()
                        .zip(&proposals)
                        .enumerate()
                        .all(|(i, (&index, &token))| token == choices[i % choices.len()]
                            && output.token_ids.get(index) == Some(&token)),
                    "MTP replay omitted a forced commitment"
                );
            }
            let ids = if cached_mtp {
                let end = *positions.last().unwrap();
                // Rejected tokens never enter the teacher-forced cache.
                output
                    .token_ids
                    .get(..end)
                    .context("uncommitted MTP prefix")?
                    .to_vec()
            } else {
                let mut ids = vec![output.token_ids[0]];
                ids.extend(proposals);
                ids
            };
            let request = serde_json::json!({
                "prompt": prompt, "continuation": ids, "companion": assistant,
                "capacity": capacity, "positions": positions,
                "selector_top_k": probe.map(|_| super::flash_next_gguf::SELECTOR_TOP_K),
            });
            if let Some(evidence) = proposal.as_deref_mut() {
                for activation in proposal_activations {
                    evidence.record(activation)?;
                }
                evidence.request = Some(request.clone());
            }
            match observation {
                Some(observation) => super::reference::publisher_media(
                    reference_target,
                    family,
                    label,
                    &rows,
                    request,
                    observation,
                ),
                None => super::publisher_request(reference_target, family, label, &rows, request),
            }
        };
        super::check("publisher_fp32", draft_input, || observe(draft_input));
        if capacity == 1 {
            super::check("publisher_fp32", "draft-cache", || observe("draft-cache"));
        }
    }
    super::conformance("speculative_conformance", draft_input, || {
        let actual = session.with_controlled(
            request(
                settings,
                if media.is_some() {
                    payload.into_input(session.model(), &chat)?
                } else {
                    PreparedChatInput::token_ids(&chat, prefix())
                },
            ),
            Default::default(),
            |advance| {
                advance.step()?;
                advance.run()
            },
        )?;
        let stats = actual
            .stats()
            .drafting
            .as_ref()
            .context("predictor did not run")?;
        ensure!(
            stats.rounds() > 0 && stats.draft_tokens() > 0,
            "expected the target to verify at least one proposal"
        );
        ensure!(
        actual.token_ids == expected.token_ids && actual.finish_reason == expected.finish_reason,
        "greedy target output changed during draft verification. Target {:?} ({:?}), assisted {:?} ({:?}), {} of {} proposals accepted",
        expected.token_ids,
        expected.finish_reason,
        actual.token_ids,
        actual.finish_reason,
        stats.accepted_tokens(),
        stats.draft_tokens()
    );
        if let Some(part) = media {
            use oi_kit_inference::api::DraftPrefillLimits;
            use oi_kit_inference_core::{Media, MultimodalRequest, MultimodalSegment as Segment};
            let item = match part {
                ChatPart::Image(image) => Media::Image(image.clone()),
                ChatPart::Video(video) => Media::Video(video.clone()),
                ChatPart::Audio(audio) => Media::Audio(audio.clone()),
                ChatPart::Text(_) => unreachable!(),
            };
            let prompt = |tail| {
                MultimodalRequest::new(vec![
                    // Keep the full replay, including expanded video, eight
                    // generated tokens and the result, within the 32-row plan.
                    Segment::TokenIds(vec![1]),
                    Segment::Media(item.clone()),
                    Segment::TokenIds(tail),
                ])
            };
            let original = session
                .model()
                .prepare_multimodal_input(&prompt(vec![5])?)?;
            let initial = usize::try_from(
                session
                    .model()
                    .count_prepared_input(&original)?
                    .model_positions,
            )?;
            let (output, handoff) = session.with_controlled_retaining_draft(
                request(settings, PreparedChatInput::prepared_input(&chat, original)),
                session.model().begin_draft(),
                64 << 20,
                Default::default(),
                |advance| advance.run(),
            )?;
            let evaluated = handoff
                .positions()
                .checked_sub(initial)
                .with_context(|| format!("no terminal media pair: {:?}", handoff.status()))?;
            ensure!(
                evaluated <= output.token_ids.len() && evaluated + 1 >= output.token_ids.len(),
                "tentative or missing media positions"
            );
            let mut tail = vec![5];
            tail.extend_from_slice(&output.token_ids);
            tail.extend_from_slice(&[4, 17, 7, 5]);
            let extended = prompt(tail)?;
            let mut saved = handoff.into_draft();
            let full = session.model().prepare_multimodal_input(&extended)?;
            let progress = session.advance_draft(
                &mut saved,
                PreparedChatInput::prepared_input(&chat, full),
                settings,
                DraftPrefillLimits {
                    chunk: 2.try_into()?,
                    tail: 1.try_into()?,
                    retained_bytes: 64 << 20,
                },
                &Default::default(),
            )?;
            ensure!(
                progress.reused == initial + evaluated && progress.computed == 2,
                "paired media suffix did not advance: {progress:?}"
            );
            let reused = saved.positions();
            let full = session.model().prepare_multimodal_input(&extended)?;
            let resumed = session.generate_with_draft(
                request(settings, PreparedChatInput::prepared_input(&chat, full)),
                saved,
            )?;
            let full = session.model().prepare_multimodal_input(&extended)?;
            let fresh = session.generate(request(
                settings,
                PreparedChatInput::prepared_input(&chat, full),
            ))?;
            ensure!(
                resumed.stats().draft_prefix_tokens == reused
                    && resumed.token_ids == fresh.token_ids
                    && resumed.finish_reason == fresh.finish_reason,
                "terminal paired media continuation differs from full prefill"
            );
        }
        if rank.is_none() && media.is_some() {
            let mut draft = session.model().begin_draft();
            let prepared = session.model_mut().prepare_chat_input(input())?;
            let positions = usize::try_from(prepared.count().model_positions)?;
            let (chat, payload) = prepared.into_parts();
            let step = session.prefill_exact_draft(
                &mut draft,
                payload.into_input(session.model(), &chat)?,
                settings,
                positions.try_into()?,
                64 << 20,
                &Default::default(),
            )?;
            ensure!(
                step.computed == positions && draft.positions() == positions,
                "missing paired media prefill {step:?}"
            );
            let sibling = session
                .model()
                .fork_draft(&draft, 64 << 20)?
                .context("missing paired media fork")?;
            for (prefix, controlled) in [(draft, false), (sibling, true)] {
                let (chat, payload) = session
                    .model_mut()
                    .prepare_chat_input(input())?
                    .into_parts();
                let request = GenerationRequest {
                    input: payload.into_input(session.model(), &chat)?,
                    output_mode: OutputMode::Text,
                    settings,
                    caller_stop_sequences: &[],
                    cancellation: Default::default(),
                    control_handle: None,
                    on_event: |_| {},
                };
                let resumed = if controlled {
                    session.with_controlled_with_draft(
                        request,
                        prefix,
                        Default::default(),
                        |control| control.run(),
                    )?
                } else {
                    session.generate_with_draft(request, prefix)?
                };
                ensure!(
                    resumed.stats().draft_prefix_tokens == positions
                        && resumed.token_ids == actual.token_ids
                        && resumed.finish_reason == actual.finish_reason,
                    "paired media handoff mismatch"
                );
            }
        }
        if check_uninterrupted {
            let (chat, payload) = session
                .model_mut()
                .prepare_chat_input(input())?
                .into_parts();
            let uninterrupted = session.generate(request(
                settings,
                if media.is_some() {
                    payload.into_input(session.model(), &chat)?
                } else {
                    PreparedChatInput::token_ids(&chat, prefix())
                },
            ))?;
            let uninterrupted_stats = uninterrupted
                .stats()
                .drafting
                .as_ref()
                .context("uninterrupted predictor did not run")?;
            ensure!(
                uninterrupted.token_ids == actual.token_ids
                    && uninterrupted.finish_reason == actual.finish_reason
                    && uninterrupted_stats.rounds() == stats.rounds()
                    && uninterrupted_stats.draft_tokens() == stats.draft_tokens(),
                "uninterrupted and controlled speculative execution differ"
            );
            if let Some(rank) = rank.filter(|_| media.is_none()) {
                use oi_kit_inference::api::DraftPrefillLimits;
                let (_, handoff) = session.generate_retaining_draft(
                    request(settings, PreparedChatInput::token_ids(&chat, prefix())),
                    session.model().begin_draft(),
                    64 << 20,
                )?;
                let evaluated = handoff.positions();
                ensure!(
                    evaluated >= prefix().len() + actual.token_ids.len() - 1,
                    "missing rank-local paired handoff: {:?}",
                    handoff.status()
                );
                let mut ids = prefix();
                ids.extend_from_slice(&actual.token_ids);
                ids.extend_from_slice(&[4, 17, 7, 5]);
                let follow_up = || PreparedChatInput::token_ids(&chat, ids.clone());
                let mut saved = handoff.into_draft();
                let step = session.advance_draft(
                    &mut saved,
                    follow_up(),
                    settings,
                    DraftPrefillLimits {
                        chunk: 2.try_into()?,
                        tail: 1.try_into()?,
                        retained_bytes: 64 << 20,
                    },
                    &Default::default(),
                )?;
                ensure!(
                    step.reused == evaluated && step.computed == 2,
                    "rank-local paired advance: {step:?}"
                );
                let mut stale = session
                    .model()
                    .fork_draft(&saved, 64 << 20)?
                    .context("paired fork")?;
                if rank.global_rank() == 0 {
                    stale.trim_to(0);
                }
                let miss = session.generate_with_draft(request(settings, follow_up()), stale)?;
                ensure!(
                    miss.stats().draft_prefix_tokens == 0,
                    "uneven collective reuse"
                );
                let resumed = session.with_controlled_with_draft(
                    request(settings, follow_up()),
                    saved,
                    Default::default(),
                    |advance| advance.run(),
                )?;
                ensure!(
                    resumed.stats().draft_prefix_tokens == evaluated + 2
                        && resumed.token_ids == miss.token_ids
                        && resumed.finish_reason == miss.finish_reason,
                    "collective pair differs from full prefill"
                );
            }
            if media.is_none() {
                let options = GenerationControlOptions {
                    speculative_snapshots: Some(SnapshotLimits {
                        max_snapshots: 1,
                        max_branches: 1,
                        retained_bytes: 64 << 20,
                        cumulative_copy_bytes: 256 << 20,
                    }),
                    ..Default::default()
                };
                let replay = session.with_controlled(
                    request(settings, PreparedChatInput::token_ids(&chat, prefix())),
                    options,
                    |advance| {
                        let lane = advance.speculative().expect("expected bound assistant");
                        lane.step()?;
                        let snapshot = lane.snapshot()?;
                        let child = lane.fork(&snapshot)?;
                        while lane.step()?.is_some() {}
                        assert_eq!(lane.token_ids(), actual.token_ids);
                        lane.restore(&snapshot)?;
                        while lane.step()?.is_some() {}
                        assert_eq!(lane.token_ids(), actual.token_ids);
                        lane.exchange(&child)?;
                        while lane.step()?.is_some() {}
                        assert_eq!(lane.token_ids(), actual.token_ids);
                        Ok(())
                    },
                )?;
                ensure!(
                    replay.finish_reason == actual.finish_reason,
                    "draft replay termination differs"
                );

                let mut committed = Vec::new();
                let stopped = session.with_controlled(
                    request(settings, PreparedChatInput::token_ids(&chat, prefix())),
                    Default::default(),
                    |advance| {
                        let lane = advance.speculative().expect("expected bound assistant");
                        while lane.status() != SpeculativeRequestStatus::TargetVerificationInFlight
                        {
                            assert!(
                                lane.step()?.is_some(),
                                "generation ended before verification"
                            );
                        }
                        committed.extend_from_slice(lane.token_ids());
                        lane.cancel()?;
                        assert_eq!(lane.token_ids(), committed);
                        assert_eq!(lane.status(), SpeculativeRequestStatus::Cancelled);
                        Ok(())
                    },
                )?;
                ensure!(
                    stopped.token_ids == committed
                        && stopped.finish_reason == FinishReason::Cancelled,
                    "cancelled draft published beyond the committed prefix"
                );
            }
        }
        println!(
            "compared {} speculative rounds, {} proposals, {} accepted",
            stats.rounds(),
            stats.draft_tokens(),
            stats.accepted_tokens(),
        );
        match probe {
            Some("draft-accept" | "draft-image-accept") => {
                ensure!(
                    stats.accepted_tokens() > 0,
                    "fixture did not commit a draft token"
                )
            }
            Some("draft") => ensure!(
                stats.accepted_tokens() < stats.draft_tokens(),
                "text fixture did not reject a draft token"
            ),
            Some("draft-image") if rank.is_none() => ensure!(
                stats.accepted_tokens() < stats.draft_tokens(),
                "image fixture did not reject a draft token"
            ),
            _ => {}
        }
        Ok(())
    })
}
