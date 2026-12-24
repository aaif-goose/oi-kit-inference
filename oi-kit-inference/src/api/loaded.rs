//! Loaded-model facade and prepared generation entry points.

use crate::runtime::speculative::SpeculativeBatchBackend;
use oi_kit_inference_runtime::speculative::autoregressive::SpeculativeGenerationBackend;
use std::{num::NonZeroUsize, path::Path};

use oi_kit_inference_core::{
    generation::{resolve_generation_config, FinishReason, SemanticEvent},
    SpeculativeCapability, SpeculativeGenerationBatchOutput, SpeculativeGenerationLane,
    SpeculativeGenerationOutput,
};
use oi_kit_inference_text::{
    gguf::GgufTokenizer,
    tokenizer::{
        chat_template_kwargs as inspect_chat_template_kwargs, ChatTemplateIdentity,
        Tokenizer as ChatTokenizer,
    },
};

use super::{
    request::SourceRequest, GenerationOutput, GenerationRequest, LoadedModel,
    LoadedTextModelConfig, PlannedModel, PreparedChatError, PreparedChatGenerationSettings,
    PreparedChatInput, PreparedChatSpeculativeBatchLane, PreparedChatSpeculativeBatchRequest,
    PreparedChatSpeculativeConstraint, TextDecoderError, TextMetadataError, TextModelError,
    TextModelOptions,
};
use crate::runtime::chat::PreparedChat;
use crate::{
    api::{
        metadata::{
            eos_token_ids_from_sidecar_dir, gguf_eos_token_ids, gguf_generation_config,
            merge_eos_token_id_sources, read_checkpoint_generation_config,
        },
        request::{
            prepare_chat_from_parts, BackendGenerationTokenSource, OutputMode,
            PreparedChatSemanticState, PreparedChatSetupError, PreparedChatTokenDecoder,
        },
        tokenizer::{
            gguf_sidecar_dir, load_gguf_tokenizer_from_metadata, load_tokenizer_for_kind,
            load_tokenizer_template_kwargs, resolve_chat_template,
        },
    },
    runtime::{
        chat::{constraints::ConstraintCompiler, ChatTemplateRequest},
        generation::streaming::{
            drive_committed_generation_cancellable, CommittedGenerationError,
            CommittedTokenPipeline, CommittedTokenPipelineError, RawTokenDecoder,
        },
    },
};

/// Failure while assembling a tokenizer-aware model around a selected backend.
#[derive(Debug, thiserror::Error)]
pub enum LoadedModelLoadError {
    /// Core artifact, policy, construction, or mechanism failure.
    #[error(transparent)]
    Load(#[from] oi_kit_inference_core::ModelLoadError),
    /// Portable tokenizer, chat-template, or generation sidecar loading failed.
    #[error(transparent)]
    Metadata(#[from] TextMetadataError),
    /// The execution plan contains a drafting mode unknown to this facade version.
    #[error("execution plan selects an unsupported speculative drafting mode")]
    UnsupportedDraftingPlan,
}

impl From<oi_kit_inference_core::artifact::ArtifactError> for LoadedModelLoadError {
    fn from(error: oi_kit_inference_core::artifact::ArtifactError) -> Self {
        Self::Load(error.into())
    }
}

/// Failure while planning, realizing, or loading a model through a backend factory.
#[derive(Debug, thiserror::Error)]
pub enum PlannedModelLoadError {
    /// Attaching the requested store to the selected session failed.
    #[error(transparent)]
    PromptCache(Box<PreparedChatError>),
    /// Resolving the checkpoint identity for persistent prompt caching failed.
    #[error("could not resolve prompt-cache checkpoint identity: {0}")]
    PromptCacheIdentity(#[source] std::sync::Arc<oi_kit_inference_core::artifact::ArtifactError>),
    /// Encoding the exact execution plan for persistent prompt caching failed.
    #[error("could not encode prompt-cache execution plan: {0}")]
    PromptCachePlan(#[source] serde_json::Error),
    /// Portable planning or backend/device realization failed.
    #[error(transparent)]
    Planning(#[from] oi_kit_inference_core::AutomaticPlanningError),
    /// Artifact, metadata, materialization, or session creation failed.
    #[error(transparent)]
    Loading(#[from] LoadedModelLoadError),
}

pub(super) fn map_speculative_batch_error<
    E: oi_kit_inference_nn::ClassifiedError + std::error::Error + Send + Sync + 'static,
>(
    error: crate::runtime::speculative::SpeculativeBatchExecutionError<E>,
) -> PreparedChatError {
    use crate::runtime::speculative::SpeculativeBatchExecutionError;
    match error {
        SpeculativeBatchExecutionError::Generation(error) => PreparedChatError::Generation(error),
        SpeculativeBatchExecutionError::Backend(error) => {
            PreparedChatError::Backend(oi_kit_inference_core::BackendFailure::classified(error))
        }
    }
}

pub(super) fn map_prepared_chat_setup_error(error: PreparedChatSetupError) -> PreparedChatError {
    match error {
        PreparedChatSetupError::Constraint(error) => PreparedChatError::Constraint(error),
        PreparedChatSetupError::Semantic(error) => PreparedChatError::Semantic(error),
    }
}

pub(super) fn map_controlled_generation_error<E>(
    error: oi_kit_inference_core::ControlledTextGenerationError<E, crate::api::ConstraintError>,
) -> PreparedChatError
where
    E: oi_kit_inference_nn::ClassifiedError + std::error::Error + Send + Sync + 'static,
{
    match error {
        oi_kit_inference_core::ControlledTextGenerationError::Backend(error) => {
            PreparedChatError::Backend(oi_kit_inference_core::BackendFailure::classified(error))
        }
        oi_kit_inference_core::ControlledTextGenerationError::Controller(error) => {
            PreparedChatError::Constraint(error)
        }
        oi_kit_inference_core::ControlledTextGenerationError::Preparation(error) => {
            PreparedChatError::Backend(error)
        }
        oi_kit_inference_core::ControlledTextGenerationError::Operation(error) => {
            PreparedChatError::Operation(error)
        }
    }
}

fn map_committed_generation_error(
    error: CommittedGenerationError<PreparedChatError, TextDecoderError>,
) -> PreparedChatError {
    match error {
        CommittedGenerationError::Source(error) => error,
        CommittedGenerationError::Pipeline(CommittedTokenPipelineError::Decoder(error)) => {
            PreparedChatError::Tokenizer(error)
        }
        CommittedGenerationError::Pipeline(CommittedTokenPipelineError::Semantic(error)) => {
            PreparedChatError::Semantic(error)
        }
        CommittedGenerationError::Lifecycle(error) => PreparedChatError::Generation(error),
        CommittedGenerationError::Delivery(error) => PreparedChatError::Capture(error),
        CommittedGenerationError::MissingTerminalToken => PreparedChatError::MissingTerminalToken,
    }
}

impl<
        B: oi_kit_inference_core::TextGenerationBackend,
        S: oi_kit_inference_core::TextExecutionSession<B>,
    > LoadedModel<B, S>
{
    pub(super) fn validate_refinement_canvas(
        &self,
        canvas: Option<&oi_kit_inference_core::refinement::RefinementCanvas>,
    ) -> Result<(), oi_kit_inference_core::generation::GenerationError> {
        if let Some(canvas) = canvas {
            let length =
                self.runtime.session().refinement_canvas_length().ok_or(
                    oi_kit_inference_core::generation::GenerationError::RefinementUnavailable,
                )?;
            let vocabulary =
                self.runtime.session().refinement_vocabulary_size().ok_or(
                    oi_kit_inference_core::generation::GenerationError::RefinementUnavailable,
                )?;
            canvas.validate(length.get(), vocabulary.get() as usize)?;
            if canvas
                .seed_tokens
                .iter()
                .flatten()
                .any(|id| !self.token_validity.allows(*id))
            {
                return Err(
                    oi_kit_inference_core::refinement::RefinementPolicyError::Canvas.into(),
                );
            }
        }
        Ok(())
    }

    pub(super) fn tokenize_rendered_input<'a>(
        &self,
        input: PreparedChatInput<'a, S::Prompt>,
    ) -> Result<PreparedChatInput<'a, S::Prompt>, PreparedChatError> {
        match input {
            PreparedChatInput::RenderedPrompt(chat) => Ok(PreparedChatInput::token_ids(
                chat,
                self.encode(chat.rendered_prompt(), false)?,
            )),
            input => Ok(input),
        }
    }

    pub(super) fn resolve_text_generation_settings(
        &self,
        settings: PreparedChatGenerationSettings,
        positions: impl FnOnce() -> Result<u64, oi_kit_inference_core::CapabilityError>,
    ) -> Result<
        (oi_kit_inference_core::TextGenerationConfig, NonZeroUsize),
        oi_kit_inference_core::generation::GenerationError,
    > {
        let mode = settings
            .decoding_mode
            .unwrap_or_else(|| self.runtime.session().default_decoding_mode());
        if matches!(
            mode,
            oi_kit_inference_core::decoding::DecodingMode::Diffusion { .. }
        ) && ((!self
            .runtime
            .session()
            .decoding_capabilities()
            .autoregressive
            && settings.overrides.has_sampling_overrides())
            || !matches!(
                settings.strategy,
                oi_kit_inference_core::TextSamplingStrategy::Standard
            ))
        {
            return Err(
                oi_kit_inference_core::generation::GenerationError::RequiresCausalConditionalScores,
            );
        }
        let mut resolved = resolve_generation_config(
            self.checkpoint_generation_config.as_ref(),
            settings.overrides,
        )?;
        let automatic_limit =
            if let Some(context) = self.runtime.session().effective_context_positions() {
                let positions = positions()?;
                if resolved.max_new_tokens.is_none() && positions >= context {
                    return Err(oi_kit_inference_core::GenerationError::NoOutputPositions {
                        positions,
                        context,
                    });
                }
                let remaining = oi_kit_inference_core::capability::context_headroom(
                    context,
                    positions,
                    resolved.max_new_tokens.unwrap_or(0) as u64,
                )?;
                let remaining = usize::try_from(remaining).unwrap_or(usize::MAX);
                match mode {
                    oi_kit_inference_core::decoding::DecodingMode::Diffusion { .. } => {
                        remaining.min(256)
                    }
                    _ => remaining,
                }
            } else {
                256
            };
        let max_tokens = resolved.max_new_tokens.unwrap_or(automatic_limit);
        let max_tokens = NonZeroUsize::new(max_tokens)
            .ok_or(oi_kit_inference_core::GenerationError::ZeroTokenBudget)?;
        resolved.max_new_tokens = Some(max_tokens.get());
        let config = oi_kit_inference_core::TextGenerationConfig::new(resolved)
            .with_seed(settings.seed)
            .with_prefill_chunk_policy(settings.prefill)
            .with_decoding_mode(settings.decoding_mode)
            .with_draft_events(settings.draft_events);
        let config = match settings.strategy {
            oi_kit_inference_core::TextSamplingStrategy::Standard => config,
            oi_kit_inference_core::TextSamplingStrategy::MirostatV2 { tau, eta } => {
                config.with_mirostat_v2(tau, eta)?
            }
        };
        Ok((config, max_tokens))
    }

    pub(super) fn resolve_chat_input_settings(
        &self,
        settings: PreparedChatGenerationSettings,
        input: &PreparedChatInput<'_, S::Prompt>,
    ) -> Result<
        (oi_kit_inference_core::TextGenerationConfig, NonZeroUsize),
        oi_kit_inference_core::GenerationError,
    > {
        self.resolve_text_generation_settings(settings, || match input {
            PreparedChatInput::SessionBound { payload, .. } => Ok(payload.count().model_positions),
            PreparedChatInput::TokenIds { token_ids, .. } => Ok(token_ids.len() as u64),
            PreparedChatInput::PreparedInput { prompt, .. } => self
                .runtime
                .session()
                .prepared_prompt_positions(prompt)
                .ok_or_else(|| {
                    oi_kit_inference_core::CapabilityError::Observation(
                        "prepared prompt position count is unavailable".into(),
                    )
                }),
            PreparedChatInput::RenderedPrompt(chat) => self
                .encode(chat.rendered_prompt(), false)
                .map(|ids| ids.len() as u64)
                .map_err(|error| {
                    oi_kit_inference_core::CapabilityError::Observation(error.to_string())
                }),
        })
    }

    pub(super) fn generate_request<F>(
        &mut self,
        request: GenerationRequest<'_, S::Prompt, F>,
        started: std::time::Instant,
        draft: super::draft_prefill::handoff::DraftIo<'_, B, S>,
    ) -> Result<GenerationOutput, PreparedChatError>
    where
        F: FnMut(SemanticEvent),
    {
        let mode = request.output_mode;
        self.generate_prepared(request, None, started, mode, None, draft)
    }

    pub(super) fn generate_prepared<'a, F>(
        &mut self,
        request: GenerationRequest<'_, S::Prompt, F>,
        delivery: Option<GenerationStepDelivery<'a>>,
        generation_started: std::time::Instant,
        mode: OutputMode,
        canvas: Option<std::sync::Arc<oi_kit_inference_core::refinement::RefinementCanvas>>,
        draft: super::draft_prefill::handoff::DraftIo<'_, B, S>,
    ) -> Result<GenerationOutput, PreparedChatError>
    where
        F: FnMut(SemanticEvent),
    {
        let GenerationRequest {
            output_mode: _,
            input,
            settings,
            caller_stop_sequences,
            cancellation,
            control_handle,
            mut on_event,
        } = request;
        use oi_kit_inference_core::run_preparation::TextPreparationStage as Stage;
        let prepared_chat = input.prepared_chat();
        let local = (|| {
            if cancellation.is_cancelled() {
                return Ok(None);
            }
            input
                .validate_session(&self.session_identity)
                .map_err(PreparedChatError::Backend)?;
            let input = self.tokenize_rendered_input(input)?;
            let (config, max_tokens) = self.resolve_chat_input_settings(settings, &input)?;
            self.validate_refinement_canvas(canvas.as_deref())?;
            let config = config.with_refinement_canvas(canvas);
            let control = mode
                .prepare_control(
                    prepared_chat,
                    caller_stop_sequences,
                    self.token_validity.clone(),
                )
                .map_err(map_prepared_chat_setup_error)?;
            // Tokenization is part of host readiness. Native construction follows
            // only after every rank accepted its local policy and exact prefix.
            let input = input.into_unbound();
            Ok::<_, PreparedChatError>(Some((config, max_tokens, control, input)))
        })();
        let prepared = self.runtime.finish_text_preparation_cancellable(
            Stage::Request,
            local,
            PreparedChatError::Backend,
        )?;
        let Some((mut config, max_tokens, control, input)) = prepared else {
            on_event(SemanticEvent::Finished {
                reason: FinishReason::Cancelled,
            });
            return Ok(GenerationOutput::new(
                Vec::new(),
                FinishReason::Cancelled,
                oi_kit_inference_core::GenerationTiming::default(),
                super::GenerationStats::default(),
            ));
        };
        self.start_independent_request()
            .map_err(PreparedChatError::Backend)?;
        let super::draft_prefill::handoff::DraftIo {
            input: draft,
            output: mut retain,
        } = draft;
        let cache_eligible = control_handle.is_none() || draft.is_some();
        #[cfg(feature = "tensor-capture")]
        let cache_eligible = cache_eligible
            && delivery
                .as_ref()
                .is_none_or(|delivery| delivery.plan.is_empty() && delivery.intervention.is_none());
        if cache_eligible && !cancellation.is_cancelled() {
            if let Some(sink) = &mut retain {
                sink.start(&mut self.runtime, &config, &input)?;
            }
        }
        let (cursor, draft) = match draft {
            Some(d)
                if cache_eligible
                    && d.cursor_eligible(
                        &self.runtime,
                        &self.session_identity,
                        &config,
                        matches!(input, PreparedChatInput::PreparedInput { .. }),
                    ) =>
            {
                (Some(d), None)
            }
            other => (None, other),
        };
        let (prompt_cache, mut draft_prefix_tokens) = match &input {
            PreparedChatInput::TokenIds { token_ids, .. } if cache_eligible && cursor.is_none() => {
                super::draft_prefill::prepare_prefix(
                    &mut self.runtime,
                    &self.session_identity,
                    self.prompt_cache_store
                        .as_ref()
                        .filter(|_| control_handle.is_none()),
                    draft,
                    &mut config,
                    token_ids,
                    &cancellation,
                )?
            }
            _ => (None, 0),
        };
        let reused = draft_prefix_tokens
            + prompt_cache
                .as_ref()
                .map_or(0, |cache| cache.stats.reused_tokens);
        let decoder = PreparedChatTokenDecoder {
            decoder: self.text_decoder(true),
        };
        let raw_decoder =
            RawTokenDecoder::with_structural_tokens(decoder, control.structural_tokens);
        let mut pipeline = CommittedTokenPipeline::new(raw_decoder, control.parser);
        let reset_after = prompt_cache.is_some()
            || draft_prefix_tokens != 0
            || cursor.is_some()
            || (retain.is_some() && !self.runtime.session().collective_draft());
        let result = (|| {
            let prompt = match input {
                PreparedChatInput::TokenIds { mut token_ids, .. } => {
                    token_ids.drain(..reused);
                    S::prepare_text_prompt(self.runtime.backend(), token_ids).map_err(|error| {
                        PreparedChatError::Backend(
                            oi_kit_inference_core::BackendFailure::from_error(error),
                        )
                    })
                }
                PreparedChatInput::PreparedInput { prompt, .. } => Ok(prompt),
                PreparedChatInput::RenderedPrompt(_) => {
                    unreachable!("host preparation tokenized the prompt")
                }
                PreparedChatInput::SessionBound { .. } => {
                    unreachable!("host preparation validated the session")
                }
            };
            let mut prompt = self.runtime.finish_text_preparation(
                Stage::Prompt,
                prompt,
                PreparedChatError::Backend,
            )?;
            if let Some(cursor) = cursor {
                draft_prefix_tokens =
                    cursor.resume_cursor(&mut self.runtime, &self.session_identity, &mut prompt)?;
            }
            let mut generator = oi_kit_inference_core::ControlledTextGeneration::from_prompt(
                &mut self.runtime,
                prompt,
                config,
                control.controller,
            )
            .map_err(map_controlled_generation_error)?;
            generator.set_cancellation_token(cancellation.clone());
            if let Some(handle) = control_handle {
                generator
                    .bind_control_handle(handle)
                    .map_err(oi_kit_inference_core::TextOperationPolicyError::DecodingMode)?;
            }
            #[cfg(feature = "tensor-capture")]
            let instrumented = delivery.is_some();
            let (on_token, delivery_failure) = if let Some(delivery) = delivery {
                #[cfg(feature = "tensor-capture")]
                match delivery.intervention {
                    Some(intervention) => {
                        generator.enable_interventions(delivery.plan, intervention)?
                    }
                    None => generator.enable_capture(delivery.plan)?,
                }
                (Some(delivery.on_step), Some(delivery.failure))
            } else {
                (None, None)
            };
            #[cfg(not(feature = "tensor-capture"))]
            let instrumented = false;
            if !instrumented {
                generator.finish_text_preparation(
                    Stage::Instrumentation,
                    Ok(()),
                    PreparedChatError::Backend,
                )?;
            }
            let ready = generator.finish_text_preparation_cancellable(
                Stage::Delivery,
                Ok(if cancellation.is_cancelled() {
                    None
                } else {
                    Some(())
                }),
                PreparedChatError::Backend,
            )?;
            if ready.is_none() {
                cancellation.cancel();
            }
            let mut source = BackendGenerationTokenSource {
                generator,
                on_token,
                delivery_failure,
                generation_started,
                time_to_first_token: None,
                prompt_cache,
                cancellation: cancellation.clone(),
            };
            let record_tools = pipeline.tool_calls_enabled();
            let (token_ids, finish_reason) = drive_committed_generation_cancellable(
                &mut source,
                &mut pipeline,
                prepared_chat.eos_token_ids(),
                max_tokens,
                &cancellation,
                &mut |event| {
                    if let Some(sink) = retain.as_mut().filter(|_| record_tools) {
                        sink.event(&event);
                    }
                    on_event(event);
                },
            )
            .map_err(map_committed_generation_error)?;
            let prefill_chunk_tokens = source.generator.prefill_chunk_tokens();
            let first = source.time_to_first_token;
            let decoding = source.generator.decoding_state();
            let mut cache = source.prompt_cache.take();
            drop(source);
            if let Some(cache) = &mut cache {
                if let Some(promote) = cache.promotion.take() {
                    promote(&mut self.runtime, cache, &cancellation)?;
                }
            }
            let stats = super::GenerationStats {
                draft_prefix_tokens,
                prompt_cache: cache.map(|cache| cache.stats),
                prefill_chunk_tokens,
                ..Default::default()
            };
            if let Some(sink) = retain {
                if !super::draft_prefill::collective::agree(
                    &self.runtime,
                    finish_reason != FinishReason::Cancelled && !cancellation.is_cancelled(),
                )? {
                    sink.cancel();
                } else {
                    sink.finish(&mut self.runtime, decoding, &token_ids)?;
                }
            }
            Ok(GenerationOutput::new(
                token_ids,
                finish_reason,
                oi_kit_inference_core::GenerationTiming::new(first),
                stats,
            ))
        })();
        if reset_after {
            let reset = self.runtime.reset().map_err(PreparedChatError::Backend);
            if result.is_ok() {
                reset?;
            }
        }
        result
    }

    /// Reports fail-closed speculative support for this backend model session.
    pub fn speculative_capability(&self) -> SpeculativeCapability {
        self.runtime.session().speculative_capability()
    }
}

impl<
        B: oi_kit_inference_core::TextGenerationBackend,
        S: oi_kit_inference_core::TextExecutionSession<B>,
    > LoadedModel<B, S>
{
    pub(super) fn generate_speculative_request<'a, F>(
        &mut self,
        request: SourceRequest<'a, S::Prompt, B::Drafter, F>,
    ) -> Result<SpeculativeGenerationOutput, PreparedChatError>
    where
        B: SpeculativeBatchBackend<S>,
        F: FnMut(SemanticEvent),
    {
        let mode = request.request.output_mode;
        let driver = oi_kit_inference_runtime::RunSpeculativeGeneration::new_at(
            source_request_scheduler(&request),
            request.started,
        )
        .with_speculation_limits(request.limits.map(Into::into))
        .with_terminal(request.prefix_cache.as_ref());
        self.generate_prepared_speculative_with(request, mode, driver)
    }

    pub(super) fn generate_prepared_speculative_with<'a, F, V>(
        &mut self,
        request: SourceRequest<'a, S::Prompt, <B as SpeculativeGenerationBackend<S>>::Drafter, F>,
        mode: OutputMode,
        driver: V,
    ) -> Result<SpeculativeGenerationOutput, PreparedChatError>
    where
        B: SpeculativeBatchBackend<S>,
        F: FnMut(SemanticEvent),
        V: oi_kit_inference_core::SpeculativeGenerationVisitor,
    {
        if self.prompt_cache_store.is_some() {
            return Err(PreparedChatError::Backend(oi_kit_inference_core::BackendFailure::from_error(
                std::io::Error::new(std::io::ErrorKind::Unsupported,
                    "the attached target-only prompt store cannot restore draft state; configure the planned model’s speculative prompt cache instead"))));
        }
        let scheduler = source_request_scheduler(&request);
        let SourceRequest {
            prefix_cache,
            drafting,
            limits,
            started: _,
            request:
                GenerationRequest {
                    output_mode: _,
                    input,
                    settings,
                    caller_stop_sequences,
                    cancellation,
                    control_handle,
                    on_event,
                },
        } = request;
        let lanes = self.prepare_speculative_lanes(
            vec![PreparedChatSpeculativeBatchLane {
                input,
                settings,
                caller_stop_sequences,
                cancellation,
                control_handle,
                on_event: Box::new(on_event),
            }],
            scheduler,
            limits,
            matches!(
                drafting,
                oi_kit_inference_core::SpeculativeDraft::SharedBackbone
            ) || matches!(drafting, oi_kit_inference_core::SpeculativeDraft::Target)
                && self.runtime.session().decoding_capabilities().speculation,
            matches!(drafting, oi_kit_inference_core::SpeculativeDraft::Target),
            Some(mode),
            prefix_cache.as_ref().filter(|_| {
                self.runtime.session().generation_score_kind()
                    == oi_kit_inference_core::refinement::PredictionScoreKind::CausalConditional
            }),
        )?;
        // The prepared lane pins only the winning checkpoint.
        drop(prefix_cache);
        let output = crate::runtime::speculative::execute_speculative_batch(
            &mut self.runtime,
            drafting,
            lanes,
            driver,
        )
        .map_err(map_speculative_batch_error)?;
        let request: Result<[SpeculativeGenerationOutput; 1], _> =
            output.into_requests().try_into();
        match request {
            Ok([request]) => Ok(request),
            Err(requests) => Err(PreparedChatError::OutputCardinality {
                expected: 1,
                actual: requests.len(),
            }),
        }
    }

    /// Runs independent lanes through one fair scheduler with a common output policy.
    pub fn generate_speculative_batch<'a>(
        &mut self,
        request: PreparedChatSpeculativeBatchRequest<
            'a,
            S::Prompt,
            <B as SpeculativeGenerationBackend<S>>::Drafter,
        >,
    ) -> Result<SpeculativeGenerationBatchOutput, PreparedChatError>
    where
        B: SpeculativeBatchBackend<S>,
    {
        let mode = request.output_mode;
        let scheduler = request
            .lanes
            .first()
            .map(|lane| source_scheduler(lane.settings))
            .unwrap_or_default();
        let driver = oi_kit_inference_runtime::RunSpeculativeGeneration::new(scheduler);
        let PreparedChatSpeculativeBatchRequest {
            drafting, lanes, ..
        } = request;
        let shared = matches!(
            drafting,
            oi_kit_inference_core::SpeculativeDraft::SharedBackbone
        ) || matches!(drafting, oi_kit_inference_core::SpeculativeDraft::Target)
            && self.runtime.session().decoding_capabilities().speculation;
        let prepared_lanes = self.prepare_speculative_lanes(
            lanes,
            scheduler,
            None,
            shared,
            matches!(drafting, oi_kit_inference_core::SpeculativeDraft::Target),
            Some(mode),
            None,
        )?;
        crate::runtime::speculative::execute_speculative_batch(
            &mut self.runtime,
            drafting,
            prepared_lanes,
            driver,
        )
        .map_err(map_speculative_batch_error)
    }

    pub(super) fn prepare_speculative_lanes<'a>(
        &mut self,
        lanes: Vec<PreparedChatSpeculativeBatchLane<'a, S::Prompt>>,
        scheduler: oi_kit_inference_core::SpeculativeSchedulerOptions,
        limits: Option<super::SpeculationOptions>,
        shared_backbone: bool,
        target_only: bool,
        mode: Option<OutputMode>,
        prefix_cache: Option<
            &oi_kit_inference_runtime::speculative::prompt_cache::SpeculativePromptCache,
        >,
    ) -> Result<
        Vec<SpeculativeGenerationLane<'a, S::Prompt, PreparedChatSpeculativeConstraint>>,
        PreparedChatError,
    >
    where
        B: SpeculativeBatchBackend<S>,
    {
        use oi_kit_inference_core::run_preparation::TextPreparationStage as Stage;
        // One vote for the entire batch: a failure in a later lane must not leave
        // peers waiting for a per-lane vote or executing an earlier lane.
        let host = (|| {
            if !target_only
                && self.runtime.session().generation_score_kind()
                    != oi_kit_inference_core::refinement::PredictionScoreKind::CausalConditional
            {
                return Err(PreparedChatError::Generation(
                    oi_kit_inference_core::generation::GenerationError::RequiresCausalConditionalScores,
                ));
            }
            scheduler.validate()?;
            lanes
                .into_iter()
                .map(|lane| {
                    let mut settings = lane.settings;
                    let requested = settings.decoding_mode.unwrap_or(oi_kit_inference_core::decoding::DecodingMode::Autoregressive);
                    if target_only && !shared_backbone && matches!(requested, oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(_)) {
                        return Err(oi_kit_inference_core::GenerationError::NoBackendDraftCapacity.into());
                    }
                    if let (Some(limits), oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(options)) = (limits, requested) {
                        oi_kit_inference_core::decoding::SpeculationLimits::from(limits).validate(options)?;
                    }
                    if limits.is_none() && source_scheduler(settings) != scheduler {
                        return Err(oi_kit_inference_core::decoding::DecodingModeError::Unsupported("source-backed lane schedulers disagree").into());
                    }
                    if let oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(options) = requested {
                        if !shared_backbone && (options.request().draft_adapter || options.request().refinement.is_some()) {
                            return Err(oi_kit_inference_core::decoding::DecodingModeError::Unsupported("masked refinement and draft adapters require a shared-backbone source").into());
                        }
                    }
                    settings.decoding_mode = Some(requested);
                    let prepared = self.prepare_speculative_generation(
                        lane.input,
                        settings,
                        lane.caller_stop_sequences,
                        mode,
                    )?;
                    Ok((prepared, lane.cancellation, lane.on_event, lane.control_handle.cloned()))
                })
                .collect::<Result<Vec<_>, PreparedChatError>>()
        })();
        let host = self.runtime.finish_text_preparation(
            Stage::Request,
            host,
            PreparedChatError::Backend,
        )?;
        self.start_independent_request()
            .map_err(PreparedChatError::Backend)?;
        // Every rank participates even after a local trim or source change.
        // Adopt only a private hint chosen at the same evaluated position.
        let partition_cache;
        let prefix_cache = if self.runtime.session().requires_draft_agreement() {
            use super::draft_prefill::{collective::sequence_span, Sequence};
            let media;
            let sequence = match host.as_slice() {
                [((PreparedChatInput::TokenIds { token_ids, .. }, ..), ..)] => {
                    Some(Sequence::text(token_ids))
                }
                [((PreparedChatInput::PreparedInput { prompt, .. }, ..), ..)] => {
                    media = self.runtime.session().draft_media_input(prompt);
                    media.as_ref().map(Sequence::media)
                }
                _ => None,
            };
            // Preserve full-request admission even if a restored suffix would
            // fit the wire. An oversized lane reaches ordinary prefill intact.
            let sequence = sequence.filter(|seq| {
                super::draft_prefill::collective::fits_invocation(&self.runtime, seq.positions())
            });
            let digest = sequence.map_or([0; 32], |seq| {
                let matched =
                    prefix_cache.map_or(0, |cache| cache.private_match(seq.media, seq.ids));
                sequence_span(seq, matched, seq.positions(), 0)
            });
            let agreed = self
                .runtime
                .session()
                .agree_draft_span(digest)
                .map_err(PreparedChatError::Backend)?;
            partition_cache = prefix_cache
                .filter(|_| sequence.is_some())
                .map(|cache| cache.for_partition(agreed));
            partition_cache.as_ref()
        } else {
            prefix_cache
        };
        let prompts = host
            .into_iter()
            .map(
                |(
                    (input, generation, config, constraint, semantic),
                    cancellation,
                    on_event,
                    control_handle,
                )| {
                    let prompt = match input {
                        PreparedChatInput::TokenIds { token_ids, .. } => match prefix_cache {
                            Some(cache) => B::prepare_prefix_prompt(
                                self.runtime.backend(),
                                &self.session_identity,
                                cache,
                                token_ids,
                            ),
                            None => S::prepare_text_prompt(self.runtime.backend(), token_ids),
                        }
                        .map_err(|error| {
                            PreparedChatError::Backend(
                                oi_kit_inference_core::BackendFailure::from_error(error),
                            )
                        })?,
                        PreparedChatInput::PreparedInput { mut prompt, .. } => {
                            if let Some(cache) = prefix_cache {
                                let media = self.runtime.session().draft_media_input(&prompt);
                                B::bind_prepared_prompt(
                                    self.runtime.backend(),
                                    &self.session_identity,
                                    cache,
                                    &mut prompt,
                                    media,
                                )
                                .map_err(|error| {
                                    PreparedChatError::Backend(
                                        oi_kit_inference_core::BackendFailure::from_error(error),
                                    )
                                })?;
                            }
                            prompt
                        }
                        PreparedChatInput::RenderedPrompt(_) => {
                            unreachable!("host preparation tokenized the prompt")
                        }
                        PreparedChatInput::SessionBound { .. } => {
                            unreachable!("host preparation validated the session")
                        }
                    };
                    Ok(SpeculativeGenerationLane::new(
                        prompt,
                        generation,
                        config,
                        constraint,
                        semantic,
                        cancellation,
                        on_event,
                    )
                    .with_control_handle(control_handle))
                },
            )
            .collect::<Result<Vec<_>, PreparedChatError>>();
        self.runtime
            .finish_text_preparation(Stage::Prompt, prompts, PreparedChatError::Backend)
    }

    #[allow(clippy::type_complexity)]
    fn prepare_speculative_generation<'a>(
        &self,
        input: PreparedChatInput<'a, S::Prompt>,
        settings: PreparedChatGenerationSettings,
        caller_stop_sequences: &[String],
        mode: Option<OutputMode>,
    ) -> Result<
        (
            PreparedChatInput<'a, S::Prompt>,
            oi_kit_inference_core::TextGenerationConfig,
            oi_kit_inference_core::generation::GenerationRequestConfig,
            PreparedChatSpeculativeConstraint,
            Box<dyn oi_kit_inference_core::SpeculativeSemanticState>,
        ),
        PreparedChatError,
    > {
        input
            .validate_session(&self.session_identity)
            .map_err(PreparedChatError::Backend)?;
        let input = self.tokenize_rendered_input(input)?;
        let (generation, max_tokens) = self.resolve_chat_input_settings(settings, &input)?;
        let input = input.into_unbound();
        let prepared_chat = input.prepared_chat();
        let control = if let Some(mode) = mode {
            mode.prepare_control(
                prepared_chat,
                caller_stop_sequences,
                self.token_validity.clone(),
            )
            .map_err(|error| match error {
                PreparedChatSetupError::Constraint(error) => PreparedChatError::Constraint(error),
                PreparedChatSetupError::Semantic(error) => PreparedChatError::Semantic(error),
            })?
        } else {
            // Unsent prefill has no response format. Send constructs fresh
            // constraints and the parser requested by the caller.
            super::request::PreparedChatControlRuntime {
                controller: crate::runtime::chat::constraints::ConstraintController::text(
                    self.token_validity.clone(),
                ),
                parser: crate::runtime::generation::streaming::ToolRuntimeParser::text(
                    std::iter::empty::<&str>(),
                ),
                structural_tokens: Default::default(),
            }
        };
        let constraint = PreparedChatSpeculativeConstraint::new(control.controller);
        let semantic = PreparedChatSemanticState::new(
            PreparedChatTokenDecoder {
                decoder: self.text_decoder(true),
            },
            control.parser,
            control.structural_tokens,
        );
        let eos_token_ids = prepared_chat.eos_token_ids().to_vec();
        let temperature = generation.sampling().temperature;
        let decoding_mode = generation.decoding_mode().unwrap_or_default();
        Ok((
            input,
            generation,
            oi_kit_inference_core::generation::GenerationRequestConfig {
                max_tokens: max_tokens.get(),
                decoding_mode,
                temperature,
                eos_token_ids,
            },
            constraint,
            Box::new(semantic),
        ))
    }
}

impl<
        B: oi_kit_inference_core::TextGenerationBackend,
        S: oi_kit_inference_core::TextExecutionSession<B>,
    > LoadedModel<B, S>
{
    /// Returns the stable identity of the template selected for `tools`.
    pub fn selected_chat_template_identity(
        &self,
        tools: Option<&[serde_json::Value]>,
    ) -> Result<Option<ChatTemplateIdentity>, TextModelError> {
        self.chat_template
            .as_ref()
            .map(|templates| {
                templates
                    .select(tools)
                    .map(|selected| selected.identity().clone())
            })
            .transpose()
            .map_err(TextModelError::Template)
    }

    /// Returns likely user-provided kwargs referenced by the chat template.
    pub fn chat_template_kwargs(&self) -> Result<Vec<String>, TextModelError> {
        let Some(template) = &self.chat_template else {
            return Ok(Vec::new());
        };
        let selected = template.select(None)?;
        Ok(
            inspect_chat_template_kwargs(selected.template(), &self.model_id)?
                .into_iter()
                .filter(|name| !self.tokenizer.template_kwargs().contains_key(name))
                .collect(),
        )
    }

    /// Renders and validates one JSON-valued chat for generation.
    ///
    /// Tool declarations and history use application names. Preparation assigns
    /// protocol-valid wire aliases when needed; semantic tool-call events restore
    /// application names. Rendered prompts and literal token/text output retain
    /// the actual wire representation.
    ///
    /// Returns [`TextModelError::MissingChatTemplate`] when no template is
    /// attached. Supply one through [`TextModelOptions`] while loading
    /// or [`Self::set_chat_template`] before preparing a chat.
    pub fn prepare_chat(
        &mut self,
        request: ChatTemplateRequest,
    ) -> Result<PreparedChat, TextModelError> {
        let template = self
            .chat_template
            .clone()
            .ok_or(TextModelError::MissingChatTemplate)?;
        let constraint_compiler = self.constraint_compiler.get_or_insert_with(|| {
            ConstraintCompiler::from_tokenizer(&self.tokenizer, &self.eos_token_ids)
        });
        prepare_chat_from_parts(
            &mut self.tokenizer,
            template,
            &self.model_id,
            &self.eos_token_ids,
            Some(constraint_compiler),
            request,
        )
    }
}

impl<B> LoadedModel<B, B::Installed>
where
    B: oi_kit_inference_core::ModelLoadingBackend + super::TextSessionComposition,
{
    /// Realizes a complete portable execution plan through the selected factory.
    ///
    /// Portable composition selects preparation from the plan and per-rank
    /// options. The factory supplies device and queue construction. The
    /// returned [`PlannedModel`] owns the target and complete drafting mode.
    /// Use [`Self::load_execution_plan_with_text_options`] to override the
    /// checkpoint chat template.
    pub fn load_execution_plan<F>(
        factory: &F,
        artifact: impl AsRef<Path>,
        plan: &oi_kit_inference_core::ExecutionPlan,
        parallel: F::TargetOptions,
    ) -> Result<
        PlannedModel<B, B::Installed, oi_kit_inference_core::RealizedDrafting<F::Drafter>>,
        PlannedModelLoadError,
    >
    where
        F: oi_kit_inference_core::ExecutionPlanBackendFactory<
            oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
            Backend = B,
            SourcePreparation: oi_kit_inference_core::ModelSourcePreparation<
                oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                Prepared: oi_kit_inference_core::BindModelSources<B, Model = B::Model>,
            >,
            DraftFacts: oi_kit_inference_core::ExecutionPlanDraftAdmission<
                oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                F::Backend,
                Inspection = oi_kit_inference_architectures::ExternalDraftPreparation,
            >,
        >,
    {
        Self::load_execution_plan_with_text_options(
            factory,
            artifact,
            plan,
            parallel,
            TextModelOptions::default(),
        )
    }

    /// Selects persistence and attaches a shared store using the admitted source
    /// identity and execution plan. Sessions without source identity reuse only
    /// within this model load.
    pub fn load_execution_plan_with_prompt_cache<F>(
        factory: &F,
        artifact: impl AsRef<Path>,
        plan: &oi_kit_inference_core::ExecutionPlan,
        parallel: F::TargetOptions,
        store: std::sync::Arc<dyn oi_kit_inference_core::cache::PromptCacheStore>,
    ) -> Result<
        PlannedModel<B, B::Installed, oi_kit_inference_core::RealizedDrafting<F::Drafter>>,
        PlannedModelLoadError,
    >
    where
        B::Installed: oi_kit_inference_core::AutomaticPromptCacheSession<B>,
        F: oi_kit_inference_core::ExecutionPlanBackendFactory<
            oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
            Backend = B,
            SourcePreparation: oi_kit_inference_core::ModelSourcePreparation<
                oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                Prepared: oi_kit_inference_core::BindModelSources<B, Model = B::Model>,
            >,
            DraftFacts: oi_kit_inference_core::ExecutionPlanDraftAdmission<
                oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                F::Backend,
                Inspection = oi_kit_inference_architectures::ExternalDraftPreparation,
            >,
        >,
    {
        let inspection = crate::runtime::model_loading::inspect_path(artifact.as_ref())
            .map_err(LoadedModelLoadError::from)?;
        Self::load_inspected_execution_plan_with_prompt_cache(
            factory, inspection, plan, parallel, store,
        )
    }

    /// Attaches a shared store using the exact artifact inspection retained by the planner.
    pub fn load_inspected_execution_plan_with_prompt_cache<F>(
        factory: &F,
        inspection: oi_kit_inference_core::ArtifactInspection<
            oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
        >,
        plan: &oi_kit_inference_core::ExecutionPlan,
        parallel: F::TargetOptions,
        store: std::sync::Arc<dyn oi_kit_inference_core::cache::PromptCacheStore>,
    ) -> Result<
        PlannedModel<B, B::Installed, oi_kit_inference_core::RealizedDrafting<F::Drafter>>,
        PlannedModelLoadError,
    >
    where
        B::Installed: oi_kit_inference_core::AutomaticPromptCacheSession<B>,
        F: oi_kit_inference_core::ExecutionPlanBackendFactory<
            oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
            Backend = B,
            SourcePreparation: oi_kit_inference_core::ModelSourcePreparation<
                oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                Prepared: oi_kit_inference_core::BindModelSources<B, Model = B::Model>,
            >,
            DraftFacts: oi_kit_inference_core::ExecutionPlanDraftAdmission<
                oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                F::Backend,
                Inspection = oi_kit_inference_architectures::ExternalDraftPreparation,
            >,
        >,
    {
        use oi_kit_inference_core::AutomaticPromptCacheSession;
        use sha2::{Digest, Sha256};
        let plan = plan.clone().with_prompt_cache_persistence(true);
        let mut loaded = Self::load_inspected_execution_plan(factory, inspection, &plan, parallel)?;
        let model = loaded.model_mut();
        let checkpoint = match B::Installed::prompt_cache_source_identity(model.runtime()) {
            Some(source) => {
                let identity = source
                    .resolve()
                    .map_err(PlannedModelLoadError::PromptCacheIdentity)?;
                let encoded =
                    serde_json::to_vec(&plan).map_err(PlannedModelLoadError::PromptCachePlan)?;
                let digest: String = Sha256::digest(encoded)
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect();
                format!("source-{identity}-plan-{digest}")
            }
            None => model.session_identity.clone(),
        };
        model
            .set_prompt_cache_store(checkpoint, Box::new(store))
            .map_err(|error| PlannedModelLoadError::PromptCache(Box::new(error)))?;
        Ok(loaded)
    }

    /// Realizes a complete execution plan with facade-owned text overrides.
    ///
    /// The template override is selected before backend realization and is
    /// used by subsequent chat preparation and template inspection.
    pub fn load_execution_plan_with_text_options<F>(
        factory: &F,
        artifact: impl AsRef<Path>,
        plan: &oi_kit_inference_core::ExecutionPlan,
        parallel: F::TargetOptions,
        text_options: TextModelOptions,
    ) -> Result<
        PlannedModel<B, B::Installed, oi_kit_inference_core::RealizedDrafting<F::Drafter>>,
        PlannedModelLoadError,
    >
    where
        F: oi_kit_inference_core::ExecutionPlanBackendFactory<
            oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
            Backend = B,
            SourcePreparation: oi_kit_inference_core::ModelSourcePreparation<
                oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                Prepared: oi_kit_inference_core::BindModelSources<B, Model = B::Model>,
            >,
            DraftFacts: oi_kit_inference_core::ExecutionPlanDraftAdmission<
                oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                F::Backend,
                Inspection = oi_kit_inference_architectures::ExternalDraftPreparation,
            >,
        >,
    {
        let artifact = artifact.as_ref();
        let inspection = crate::runtime::model_loading::inspect_path(artifact)
            .map_err(LoadedModelLoadError::from)?;
        Self::load_inspected_execution_plan_with_text_options(
            factory,
            inspection,
            plan,
            parallel,
            text_options,
        )
    }

    /// Realizes a plan using the exact artifact inspection retained by the planner.
    /// Use [`Self::load_inspected_execution_plan_with_text_options`] to override
    /// the checkpoint chat template.
    pub fn load_inspected_execution_plan<F>(
        factory: &F,
        inspection: oi_kit_inference_core::ArtifactInspection<
            oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
        >,
        plan: &oi_kit_inference_core::ExecutionPlan,
        parallel: F::TargetOptions,
    ) -> Result<
        PlannedModel<B, B::Installed, oi_kit_inference_core::RealizedDrafting<F::Drafter>>,
        PlannedModelLoadError,
    >
    where
        F: oi_kit_inference_core::ExecutionPlanBackendFactory<
            oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
            Backend = B,
            SourcePreparation: oi_kit_inference_core::ModelSourcePreparation<
                oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                Prepared: oi_kit_inference_core::BindModelSources<B, Model = B::Model>,
            >,
            DraftFacts: oi_kit_inference_core::ExecutionPlanDraftAdmission<
                oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                F::Backend,
                Inspection = oi_kit_inference_architectures::ExternalDraftPreparation,
            >,
        >,
    {
        Self::load_inspected_execution_plan_with_text_options(
            factory,
            inspection,
            plan,
            parallel,
            TextModelOptions::default(),
        )
    }

    /// Realizes a retained artifact inspection with facade-owned text overrides.
    pub fn load_inspected_execution_plan_with_text_options<F>(
        factory: &F,
        inspection: oi_kit_inference_core::ArtifactInspection<
            oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
        >,
        plan: &oi_kit_inference_core::ExecutionPlan,
        parallel: F::TargetOptions,
        text_options: TextModelOptions,
    ) -> Result<
        PlannedModel<B, B::Installed, oi_kit_inference_core::RealizedDrafting<F::Drafter>>,
        PlannedModelLoadError,
    >
    where
        F: oi_kit_inference_core::ExecutionPlanBackendFactory<
            oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
            Backend = B,
            SourcePreparation: oi_kit_inference_core::ModelSourcePreparation<
                oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                Prepared: oi_kit_inference_core::BindModelSources<B, Model = B::Model>,
            >,
            DraftFacts: oi_kit_inference_core::ExecutionPlanDraftAdmission<
                oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                F::Backend,
                Inspection = oi_kit_inference_architectures::ExternalDraftPreparation,
            >,
        >,
    {
        super::PreparedTextModel::from_artifact(inspection, text_options)?
            .select_execution_plan(factory, plan, parallel)?
            .load()
    }

    /// Plans and loads one complete model session without exposing backend construction.
    ///
    /// The returned report is the exact portable plan used to realize the
    /// backend and remains suitable for persistence and execution telemetry.
    /// Use [`Self::plan_and_load_with_text_options`] to override the checkpoint
    /// chat template.
    #[allow(clippy::type_complexity)]
    pub fn plan_and_load<F>(
        factory: &F,
        planner: &oi_kit_inference_core::AutomaticPlanner,
        request: &oi_kit_inference_core::AutomaticPlanRequest,
    ) -> Result<
        (
            PlannedModel<B, B::Installed, oi_kit_inference_core::RealizedDrafting<F::Drafter>>,
            oi_kit_inference_core::ExecutionPlanReport,
        ),
        PlannedModelLoadError,
    >
    where
        F: oi_kit_inference_core::ExecutionPlanBackendFactory<
                oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                Backend = B,
                SourcePreparation: oi_kit_inference_core::ModelSourcePreparation<
                    oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                    Prepared: oi_kit_inference_core::BindModelSources<B, Model = B::Model>,
                >,
                DraftFacts: oi_kit_inference_core::ExecutionPlanDraftAdmission<
                    oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                    F::Backend,
                    Inspection = oi_kit_inference_architectures::ExternalDraftPreparation,
                >,
            > + oi_kit_inference_core::AutomaticPlanningBackend<
                oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                Inspection = oi_kit_inference_core::ArtifactInspection<
                    oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                >,
            >,
    {
        Self::plan_and_load_with_text_options(
            factory,
            planner,
            request,
            TextModelOptions::default(),
        )
    }

    /// Plans and loads a complete model session with facade-owned text overrides.
    ///
    /// Text options apply to the loaded target without changing the execution
    /// plan or its retained artifact inspection.
    #[allow(clippy::type_complexity)]
    pub fn plan_and_load_with_text_options<F>(
        factory: &F,
        planner: &oi_kit_inference_core::AutomaticPlanner,
        request: &oi_kit_inference_core::AutomaticPlanRequest,
        text_options: TextModelOptions,
    ) -> Result<
        (
            PlannedModel<B, B::Installed, oi_kit_inference_core::RealizedDrafting<F::Drafter>>,
            oi_kit_inference_core::ExecutionPlanReport,
        ),
        PlannedModelLoadError,
    >
    where
        F: oi_kit_inference_core::ExecutionPlanBackendFactory<
                oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                Backend = B,
                SourcePreparation: oi_kit_inference_core::ModelSourcePreparation<
                    oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                    Prepared: oi_kit_inference_core::BindModelSources<B, Model = B::Model>,
                >,
                DraftFacts: oi_kit_inference_core::ExecutionPlanDraftAdmission<
                    oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                    F::Backend,
                    Inspection = oi_kit_inference_architectures::ExternalDraftPreparation,
                >,
            > + oi_kit_inference_core::AutomaticPlanningBackend<
                oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                Inspection = oi_kit_inference_core::ArtifactInspection<
                    oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                >,
            >,
    {
        let retained = planner.plan_retained(factory, request)?;
        let (report, inspection) = retained.into_parts();
        let model = super::PreparedTextModel::from_artifact(inspection, text_options)?
            .select_execution_plan(factory, &report.plan, F::TargetOptions::default())?
            .load()?;
        Ok((model, report))
    }

    /// Loads one artifact, its tokenizer, and its chat metadata on `backend`.
    ///
    /// The backend already owns device placement, execution queues, transfer
    /// queues, and optional communication. Artifact inspection occurs exactly
    /// once and is shared by portable metadata assembly and backend planning.
    /// Use [`Self::load_with_text_options`] to override the checkpoint chat template.
    pub fn load<A>(
        backend: B,
        artifact: impl AsRef<Path>,
        options: oi_kit_inference_core::ModelLoadOptions<A::Request, B::LoadPlacement>,
    ) -> Result<Self, LoadedModelLoadError>
    where
        A: oi_kit_inference_core::backend::DirectLoadFacts<Mechanisms = B::LoadMechanisms>
            + oi_kit_inference_core::ModelLoadAdmission<
                oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                SourcePreparation: oi_kit_inference_core::ModelSourcePreparation<
                    oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                    Prepared: oi_kit_inference_core::BindModelSources<B, Model = B::Model>,
                >,
            >,
    {
        Self::load_with_text_options::<A>(backend, artifact, options, TextModelOptions::default())
    }

    /// Loads an artifact on an existing backend with facade-owned text overrides.
    pub fn load_with_text_options<A>(
        backend: B,
        artifact: impl AsRef<Path>,
        options: oi_kit_inference_core::ModelLoadOptions<A::Request, B::LoadPlacement>,
        text_options: TextModelOptions,
    ) -> Result<Self, LoadedModelLoadError>
    where
        A: oi_kit_inference_core::backend::DirectLoadFacts<Mechanisms = B::LoadMechanisms>
            + oi_kit_inference_core::ModelLoadAdmission<
                oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                SourcePreparation: oi_kit_inference_core::ModelSourcePreparation<
                    oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                    Prepared: oi_kit_inference_core::BindModelSources<B, Model = B::Model>,
                >,
            >,
    {
        let artifact = artifact.as_ref();
        let inspection = crate::runtime::model_loading::inspect_path(artifact)?;
        super::PreparedTextModel::from_artifact(inspection, text_options)?
            .load_on::<B, A>(backend, options)
    }
}

pub(super) fn source_request_scheduler<P, D, F>(
    request: &SourceRequest<'_, P, D, F>,
) -> oi_kit_inference_core::SpeculativeSchedulerOptions {
    request
        .limits
        .map(|options| options.request().scheduler)
        .unwrap_or_else(|| source_scheduler(request.request.settings))
}

pub(super) fn source_scheduler(
    settings: PreparedChatGenerationSettings,
) -> oi_kit_inference_core::SpeculativeSchedulerOptions {
    match settings.decoding_mode {
        Some(oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(options)) => {
            options.request().scheduler
        }
        _ => oi_kit_inference_core::SpeculativeSchedulerOptions::default(),
    }
}

pub(super) fn loaded_text_artifact(
    inspection: &oi_kit_inference_core::ArtifactInspection<
        oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
    >,
    text_options: TextModelOptions,
) -> Result<(ChatTokenizer, LoadedTextModelConfig), TextMetadataError> {
    let path = inspection.path();
    let configuration = inspection.configuration();
    let kind = inspection.architecture_plan().model_kind();
    if kind.loading_protocol() == oi_kit_inference_core::LoadingProtocol::Realtime {
        return Err(TextMetadataError::UnsupportedArchitecture(
            "Moshi-family models use a realtime speech-to-speech token contract; use the realtime backend contract instead of LoadedModel".into(),
        ));
    }

    let sidecar_dir = match inspection.format() {
        oi_kit_inference_core::ArtifactFormat::SafeTensors => path,
        oi_kit_inference_core::ArtifactFormat::Gguf => gguf_sidecar_dir(path),
        _ => {
            return Err(TextMetadataError::UnsupportedArchitecture(
                "unsupported artifact format for text metadata".into(),
            ));
        }
    };
    let mut checkpoint_generation_config = read_checkpoint_generation_config(sidecar_dir)?;
    let mut sidecar_eos_token_ids = eos_token_ids_from_sidecar_dir(sidecar_dir)?;
    if kind == oi_kit_inference_architectures::ModelKind::Mistral3
        && inspection.format() == oi_kit_inference_core::ArtifactFormat::SafeTensors
        && sidecar_eos_token_ids.is_empty()
    {
        // The native Tekken layout reserves </s> even without generation_config.json.
        sidecar_eos_token_ids.push(2);
    }

    let (mut tokenizer, chat_template, eos_token_ids, model_id) = match inspection.format() {
        oi_kit_inference_core::ArtifactFormat::SafeTensors => {
            let tokenizer = load_tokenizer_for_kind(kind, path)?;
            (
                ChatTokenizer::from_tokenizer(tokenizer),
                resolve_chat_template(path, None, &text_options)?,
                sidecar_eos_token_ids,
                configuration.effective_model_type().to_owned(),
            )
        }
        oi_kit_inference_core::ArtifactFormat::Gguf => {
            let metadata = inspection
                .gguf_checkpoint()
                .expect("GGUF inspection owns a portable checkpoint")
                .metadata()
                .iter()
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect::<std::collections::HashMap<_, _>>();
            if checkpoint_generation_config.is_none() {
                checkpoint_generation_config = gguf_generation_config(&metadata)?;
            }
            let chat_template = resolve_chat_template(sidecar_dir, Some(&metadata), &text_options)?;
            let GgufTokenizer {
                tokenizer,
                template_kwargs,
            } = load_gguf_tokenizer_from_metadata(path, &metadata)?;
            let mut tokenizer = ChatTokenizer::from_tokenizer(tokenizer);
            tokenizer.set_template_kwargs(template_kwargs);
            (
                tokenizer,
                chat_template,
                merge_eos_token_id_sources([
                    sidecar_eos_token_ids,
                    gguf_eos_token_ids(kind, &metadata)?,
                ]),
                path.display().to_string(),
            )
        }
        _ => {
            return Err(TextMetadataError::UnsupportedArchitecture(
                "unsupported artifact format for tokenizer loading".into(),
            ));
        }
    };
    if inspection.format() == oi_kit_inference_core::ArtifactFormat::SafeTensors {
        tokenizer.set_template_kwargs(load_tokenizer_template_kwargs(path)?);
    }

    Ok((
        tokenizer,
        LoadedTextModelConfig {
            model_family: kind,
            effective_model_type: configuration.effective_model_type().to_owned(),
            model_id,
            chat_template,
            eos_token_ids,
            checkpoint_generation_config,
        },
    ))
}

pub(super) struct GenerationStepDelivery<'a> {
    #[cfg(feature = "tensor-capture")]
    pub plan: oi_kit_inference_core::capture::AdmittedCapturePlan,
    #[cfg(feature = "tensor-capture")]
    pub intervention: Option<oi_kit_inference_core::intervention::AdmittedInterventionPlan>,
    pub on_step: &'a mut super::request::GenerationStepCallback<'a>,
    pub failure: &'a dyn Fn() -> Option<oi_kit_inference_core::capture::CaptureError>,
}
