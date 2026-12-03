//! Local text generation using shared host sampling and optional masked refinement.

use oi_kit_inference_core::sampling::{host::HostScores, host_random::HostRandomState};
use std::ops::DerefMut;

mod refinement;
mod shared;
use refinement::LocalRefinementBlock;

use crate::{
    generation::{host_sampling::HostSample, TextSampler},
    speculative::autoregressive::{LocalCausalBackend, LocalCausalSession},
};
use oi_kit_inference_core::{
    backend::{
        CausalTextGeneration, CausalTextSession, NativeTextValues, TextOperationDriver,
        TextSamplingNative,
    },
    capture::CaptureTokenDomain,
    execution_control::ControlSupport,
    BackendFailure, BackendFailureKind, ModelRuntime, Submission, TextGenerationBackend,
    TextGenerationConfig, TextOperationError, TextOperationKind,
};

use super::{
    prepare_plain_text_prompt, PlainTextPrefill, TextDecodeInput, TextExecutable, TextPrefillInput,
    TextPromptFor, TextSessionDriver, TextSessionMechanisms, TextSessionResourcesFor,
};

/// Request state for local host generation on the prepared driver.
pub struct CausalRequest<B: LocalCausalBackend> {
    sampling: HostCausalSamplingState<B>,
    pending: Option<PendingSample>,
    readout: refinement::Readout,
    #[cfg(feature = "tensor-capture")]
    capture: Option<crate::capture::CaptureSession>,
}

/// Exact host sampler and optional iterative state at a completed physical boundary.
pub struct HostCausalSamplingState<B: LocalCausalBackend> {
    next_prediction: u64,
    sampler: TextSampler,
    temperature: f32,
    random: Option<HostRandomState>,
    refinement: Option<LocalRefinementBlock>,
    refinement_drafts: bool,
    shared: Option<shared::LocalSharedState<B>>,
}

impl<B: LocalCausalBackend> CausalRequest<B> {
    /// When the next token is the first largest score among the first
    /// `admitted` scores of the raw row, `Some(admitted)`, so that the
    /// backend may select it where the scores live: temperature zero,
    /// standard sampling whose penalties and truncation cannot change that
    /// choice, a filter that admits exactly a nonempty prefix of the
    /// vocabulary (or everything), and nothing that reads the scores
    /// (capture, refinement, shared drafting).
    fn plain_greedy(&self, filter: &oi_kit_inference_core::TokenFilter) -> Option<usize> {
        #[cfg(feature = "tensor-capture")]
        if self.capture.is_some() {
            return None;
        }
        let sampling = &self.sampling;
        let plain = sampling.temperature == 0.0
            && sampling.refinement.is_none()
            && sampling.shared.is_none()
            && matches!(&sampling.sampler, TextSampler::Standard(sampler) if sampler.keeps_first_maximum());
        if !plain {
            return None;
        }
        crate::generation::admitted_prefix(filter)
    }

    fn require_committed(&self) -> Result<(), TextOperationError<BackendFailure>> {
        if self.pending.is_some() {
            return Err(TextOperationError::Backend(invalid_sample_state(
                "the previous host sample is awaiting commitment",
            )));
        }
        Ok(())
    }
}

impl<B: LocalCausalBackend> Clone for HostCausalSamplingState<B> {
    fn clone(&self) -> Self {
        Self {
            next_prediction: self.next_prediction,
            sampler: self.sampler.clone(),
            temperature: self.temperature,
            random: self.random.clone(),
            refinement: self.refinement.clone(),
            refinement_drafts: self.refinement_drafts,
            shared: self.shared.clone(),
        }
    }
}

/// Token selected for the current step and held until the shared driver commits it.
///
/// The sampling rank owns the sampler history, adaptive state and random stream.
/// A rank that receives the token from that rank commits only its position, so
/// every rank observes the same token at the same step boundary.
#[allow(
    clippy::large_enum_variant,
    reason = "One pending step per request keeps the sampled state inline"
)]
enum PendingSample {
    /// Selected on this rank from its own final score row.
    Sampled {
        sample: HostSample,
        random: Option<HostRandomState>,
    },
    /// Selected by the partition's sampling rank and received through the exchange.
    Received { token: u32 },
}

impl PendingSample {
    /// Exactly one of a local selection and a received token describes the step.
    fn staged(
        selected: Option<HostSample>,
        random: Option<HostRandomState>,
        received: Option<u32>,
    ) -> Result<Self, BackendFailure> {
        match (selected, received) {
            (Some(sample), None) => Ok(Self::Sampled { sample, random }),
            (None, Some(token)) => Ok(Self::Received { token }),
            _ => Err(invalid_sample_state(
                "host sample was neither produced locally nor received from the sampling rank",
            )),
        }
    }

    const fn token(&self) -> u32 {
        match self {
            Self::Sampled { sample, .. } => sample.token,
            Self::Received { token } => *token,
        }
    }

    fn commit(
        self,
        sampler: &mut TextSampler,
        random: &mut Option<HostRandomState>,
    ) -> Result<(), BackendFailure> {
        if let Self::Sampled {
            sample,
            random: advanced,
        } = self
        {
            sample.commit(sampler)?;
            *random = advanced;
        }
        Ok(())
    }
}

type Output<B, N> = oi_kit_inference_core::backend::SessionSubmission<
    B,
    TextSessionDriver<<N as TextSessionMechanisms<B>>::Resources, N, CausalTextGeneration>,
>;

impl<B: LocalCausalBackend> TextOperationDriver<B> for LocalCausalSession<B> {
    type Prompt = TextPromptFor<B>;
    type TextGenerationState = CausalRequest<B>;

    fn adopt_draft_scores(prompt: &mut Self::Prompt, saved: &Self::Prompt) -> bool {
        prompt.scores.clone_from(&saved.scores);
        prompt.scores.is_some()
    }

    fn draft_input_identity(prompt: &Self::Prompt) -> Option<&str> {
        Some(prompt.cache_identity()?.prefix_content_fingerprint())
    }

    fn draft_media_input(
        &self,
        prompt: &Self::Prompt,
    ) -> Option<oi_kit_inference_core::backend::DraftMediaInput> {
        prompt
            .cache_identity()?
            .media_input(self.prompt_positions::<B>(prompt)?)
    }

    fn copy_draft_cursor(
        prompt: &Self::Prompt,
    ) -> Result<Option<oi_kit_inference_core::backend::DraftCursor<Self::Prompt>>, BackendFailure>
    {
        prompt.draft_cursor()
    }

    fn effective_context_positions(&self) -> Option<u64> {
        self.target_capabilities::<B>()
            .effective_max_context
            .value()
            .copied()
    }

    fn prefill_invocation_limit(&self) -> Option<std::num::NonZeroUsize> {
        self.target_capabilities::<B>().prefill_invocation_limit
    }

    fn chunkable_prefill_positions(&self, prompt: &Self::Prompt) -> Option<u64> {
        self.prefill_chunking_support::<B>().ok()?;
        if self.resources().model.as_ref().retains_prefill_cursor() {
            prompt
                .prefill_cursor()
                .map(|cursor| cursor.token_count() as u64)
                .or_else(|| self.prompt_positions::<B>(prompt))
        } else {
            Self::plain_text_prefill_tokens(prompt).map(|tokens| tokens as u64)
        }
    }

    fn prepared_prompt_positions(&self, prompt: &Self::Prompt) -> Option<u64> {
        prompt
            .prefill_cursor()
            .map(|cursor| cursor.token_count() as u64)
            .or_else(|| self.prompt_positions::<B>(prompt))
    }

    fn plain_text_prefill_tokens(prompt: &Self::Prompt) -> Option<usize> {
        prompt.prefill_cursor().map_or_else(
            || PlainTextPrefill::<B>::plain_token_count(prompt),
            |cursor| cursor.token_count().checked_sub(cursor.decoder_position()),
        )
    }

    fn prepare_text_prompt(backend: &B, ids: Vec<u32>) -> Result<Self::Prompt, BackendFailure> {
        prepare_plain_text_prompt(backend, ids)
    }

    fn start_text_generation(
        &self,
        _: &B,
        config: TextGenerationConfig,
    ) -> Result<CausalRequest<B>, BackendFailure> {
        let temperature = config.sampling().temperature;
        if !temperature.is_finite() || temperature < 0.0 {
            return Err(BackendFailure::new(
                BackendFailureKind::InvalidInput,
                std::io::Error::other("sampling temperature must be finite and nonnegative"),
            ));
        }
        let sampler = TextSampler::from_config(&config).map_err(BackendFailure::from_error)?;
        if temperature == 0.0 && sampler.requires_positive_temperature() {
            return Err(BackendFailure::from_error(
                oi_kit_inference_core::GenerationError::InvalidMirostatTemperature(temperature),
            ));
        }
        let refinement = self.start_local_refinement::<B>(&config)?;
        let shared = self.start_local_shared::<B>(&config)?;
        if refinement.is_some() || shared.is_some() {
            self.refuse_unexchanged_selection(UNEXCHANGED_DECODING)?;
        }
        Ok(CausalRequest {
            sampling: HostCausalSamplingState {
                next_prediction: 0,
                sampler,
                temperature,
                random: (temperature > 0.0).then(|| HostRandomState::with_seed(config.seed())),
                refinement,
                refinement_drafts: config.draft_events(),
                shared,
            },
            pending: None,
            readout: Default::default(),
            #[cfg(feature = "tensor-capture")]
            capture: None,
        })
    }

    fn hint_causal_selection(
        &self,
        backend: &B,
        filter: &oi_kit_inference_core::TokenFilter,
        state: &CausalRequest<B>,
    ) {
        <B as TextSamplingNative<B>>::hint_plain_greedy(
            state.plain_greedy(filter),
            <B as oi_kit_inference_core::backend::TextSessionNative<B>>::context(backend),
        );
    }

    fn sample_causal_submission(
        &self,
        backend: &B,
        submission: Output<B, B>,
        filter: &oi_kit_inference_core::TokenFilter,
        state: &mut CausalRequest<B>,
    ) -> Result<
        Submission<<B as TextGenerationBackend>::Token, B::TextCompletion>,
        TextOperationError<BackendFailure>,
    > {
        state.require_committed()?;
        let mut random = state.sampling.random.clone();
        let mut selected = None;
        let mut received = None;
        let greedy = state.plain_greedy(filter);
        let submission = super::causal::sample_or_receive_causal::<B, B>(
            &self.resources().model,
            backend,
            submission,
            greedy,
            |source, _| {
                let sample = match source {
                    super::causal::SampleSource::Row(scores) => HostSample::select(
                        &state.sampling.sampler,
                        HostScores::from_row(scores)?,
                        filter,
                        state.sampling.temperature,
                        random.as_mut(),
                    )?,
                    super::causal::SampleSource::Greedy(outcome) => {
                        HostSample::greedy(outcome.token()?)
                    }
                };
                let token = sample.token;
                selected = Some(sample);
                Ok(token)
            },
            |token| received = Some(*token),
        )
        .map_err(TextOperationError::Backend)?;
        let pending = PendingSample::staged(selected, random, received)
            .map_err(TextOperationError::Backend)?;
        state.pending = Some(pending);
        Ok(submission)
    }

    fn expert_cache_telemetry(
        &self,
    ) -> Result<Option<oi_kit_inference_core::ExpertCacheTelemetry>, BackendFailure> {
        self.text_expert_cache_telemetry()
    }

    fn text_prefill_chunking_support(&self) -> Result<(), &'static str> {
        self.prefill_chunking_support::<B>()
    }

    #[cfg(feature = "tensor-capture")]
    fn validate_split_prefill_capture(
        &self,
        chunk: std::num::NonZeroUsize,
        capture: &oi_kit_inference_core::capture::AdmittedCapturePlan,
    ) -> Result<(), oi_kit_inference_core::capture::CaptureError> {
        // Retained cursors select their physical ranges during preparation.
        if capture.is_empty() || self.resources().model.as_ref().retains_prefill_cursor() {
            return Ok(());
        }
        crate::capture::preflight_plain_prefill_chunks(capture, chunk, B::estimate_local_capture)
    }

    fn prefill_text_prefix(
        runtime: &mut ModelRuntime<B, Self>,
        prompt: &mut Self::Prompt,
        max_tokens: std::num::NonZeroUsize,
        state: &mut CausalRequest<B>,
    ) -> Result<bool, BackendFailure> {
        let retained = runtime
            .session()
            .resources()
            .model
            .as_ref()
            .retains_prefill_cursor();
        if runtime.session().text_prefill_chunking_support().is_err() {
            return Ok(false);
        }
        if state.pending.is_some() {
            return Err(invalid_sample_state(
                "cannot advance prefill with pending commitment",
            ));
        }
        #[cfg(feature = "tensor-capture")]
        if let Some(capture) = state.capture.as_mut() {
            return capture::advance_local_capture_prefix(runtime, prompt, max_tokens, capture);
        }
        if retained {
            let (backend, session) = runtime.parts_mut();
            let step = session.prepare_prefill_prefix(backend, prompt, max_tokens, None)?;
            if let Some(cursor) = prompt.prefill_cursor_mut() {
                let Some(step) = step else { return Ok(false) };
                session.advance_prefill_prefix(backend, cursor, &step, &mut crate::NoopObserver)?;
                return Ok(true);
            }
        }
        if !Self::plain_text_prefill_tokens(prompt).is_some_and(|count| count > max_tokens.get()) {
            return Ok(false);
        }
        let (prefix, suffix) = prompt.split_plain_prompt(runtime.backend(), max_tokens)?;
        runtime.prefill(prefix)?.wait()?;
        *prompt = suffix;
        Ok(true)
    }

    fn commit_text_token(
        runtime: &mut ModelRuntime<B, Self>,
        token: u32,
        _: oi_kit_inference_core::refinement::GenerationPosition,
        state: &mut CausalRequest<B>,
    ) -> Result<(), BackendFailure> {
        if state.sampling.refinement.is_some() {
            super::causal::advance_sample(
                &mut state.sampling.next_prediction,
                #[cfg(feature = "tensor-capture")]
                state.capture.as_mut(),
                #[cfg(not(feature = "tensor-capture"))]
                None,
            )
            .map_err(BackendFailure::from_error)?;
            return Ok(());
        }
        let pending = state
            .pending
            .take()
            .filter(|pending| pending.token() == token)
            .ok_or_else(|| {
                invalid_sample_state("host sample does not match the committed token")
            })?;
        let next = state
            .sampling
            .next_prediction
            .checked_add(1)
            .ok_or_else(|| invalid_sample_state("prediction position overflowed"))?;
        if let Some(shared) = &mut state.sampling.shared {
            Self::commit_local_shared(runtime, shared, token)?;
        }
        pending.commit(&mut state.sampling.sampler, &mut state.sampling.random)?;
        state.sampling.next_prediction = next;
        Ok(())
    }

    fn text_execution_control_support(&self, backend: &B) -> ControlSupport {
        match self
            .native()
            .validate_native_target(&self.resources().retained, backend)
        {
            Ok(()) => ControlSupport::Supported,
            Err(error) => ControlSupport::Unsupported {
                reason: error.to_string(),
            },
        }
    }

    fn refinement_canvas_length(&self) -> Option<std::num::NonZeroU32> {
        self.local_refinement_policy::<B>()
            .map(|policy| policy.geometry.canvas_length)
    }

    fn refinement_vocabulary_size(&self) -> Option<std::num::NonZeroU32> {
        self.local_refinement_policy::<B>()
            .map(|policy| policy.geometry.vocabulary_size)
    }

    fn supports_block_refinement(&self) -> bool {
        self.eligible_refinement_policy().is_some()
    }

    fn decoding_capabilities(&self) -> oi_kit_inference_core::decoding::DecodingCapabilities {
        let policy = self.eligible_refinement_policy();
        let shared = self
            .local_shared_policy::<B>()
            .filter(|_| self.selects_without_exchange());
        oi_kit_inference_core::decoding::DecodingCapabilities {
            speculation: shared.is_some(),
            draft_adapter: shared.is_some_and(|policy| policy.adapter_available()),
            max_draft_tokens: shared.map(|policy| policy.proposal_capacity()),
            autoregressive: self
                .resources()
                .model
                .as_ref()
                .capability_estimate()
                .ordinary_refinement()
                .is_none_or(|policy| policy.causal_sampling),
            diffusion: policy.is_some(),
            entropy_feedback: policy.is_some_and(|retained| {
                matches!(
                    retained.policy,
                    oi_kit_inference_core::refinement::RefinementPolicy::EntropyFeedback(_)
                )
            }),
            masked_unmasking: policy.is_some_and(|retained| {
                matches!(
                    retained.policy,
                    oi_kit_inference_core::refinement::RefinementPolicy::MaskedUnmasking { .. }
                )
            }),
            mask_token_id: policy.and_then(|policy| match policy.policy {
                oi_kit_inference_core::refinement::RefinementPolicy::MaskedUnmasking {
                    mask_token_id,
                    ..
                } => Some(mask_token_id),
                _ => None,
            }),
            ..Default::default()
        }
    }

    fn supports_refinement_policy(
        &self,
        policy: oi_kit_inference_core::refinement::RefinementPolicy,
    ) -> bool {
        self.eligible_refinement_policy()
            .is_some_and(|retained| retained.prepare(Some(policy), 0.0).is_ok())
    }

    fn generation_score_kind(&self) -> oi_kit_inference_core::refinement::PredictionScoreKind {
        use oi_kit_inference_core::refinement::PredictionScoreKind;
        if self.local_shared_policy::<B>().is_none()
            && self
                .local_refinement_policy::<B>()
                .is_some_and(|policy| !policy.causal_sampling)
        {
            PredictionScoreKind::RefinementPosition
        } else {
            PredictionScoreKind::CausalConditional
        }
    }

    fn configure_refinement_readout(
        &self,
        state: &mut CausalRequest<B>,
        selections: Vec<oi_kit_inference_core::refinement::RefinementScoreSelection>,
    ) -> Result<(), oi_kit_inference_core::refinement::RefinementReadoutError> {
        state.readout.configure(
            self.local_refinement_policy::<B>()
                .map(|policy| policy.geometry),
            selections,
        )
    }

    fn take_refinement_readout(
        state: &mut CausalRequest<B>,
    ) -> Option<oi_kit_inference_core::refinement::RefinementScoreRows> {
        state.readout.take()
    }

    fn submit_specialized_text_operation(
        runtime: &mut ModelRuntime<B, Self>,
        input: oi_kit_inference_core::PendingTextInput<
            Self::Prompt,
            <B as TextGenerationBackend>::Token,
        >,
        decision: Option<&oi_kit_inference_core::TokenSamplingDecision<'_>>,
        state: &mut CausalRequest<B>,
        remaining: Option<usize>,
    ) -> Result<
        Submission<
            oi_kit_inference_core::TextOperationOutput<
                Self::Prompt,
                <B as TextGenerationBackend>::Token,
            >,
            B::TextCompletion,
        >,
        TextOperationError<BackendFailure>,
    > {
        runtime
            .session()
            .refuse_unexchanged_selection(UNEXCHANGED_DECODING)
            .map_err(TextOperationError::Backend)?;
        if state.sampling.shared.is_some() {
            state.require_committed()?;
            return Self::advance_local_shared(runtime, input, decision, state, remaining)
                .map_err(TextOperationError::Backend);
        }
        Self::advance_local_refinement(runtime, input, decision, state)
            .map_err(TextOperationError::Backend)
    }

    #[cfg(feature = "tensor-capture")]
    fn text_capture_invocation_bounds(
        &self,
        request: oi_kit_inference_core::capture::CaptureRequestShape,
    ) -> Result<
        Option<oi_kit_inference_core::capture::CaptureInvocationBounds>,
        oi_kit_inference_core::capture::CaptureError,
    > {
        self.text_capture_invocation_bounds(request)
    }

    #[cfg(feature = "tensor-capture")]
    fn intervention_discovery(
        &self,
    ) -> Result<
        oi_kit_inference_core::intervention::InterventionDiscovery,
        oi_kit_inference_core::capture::CaptureError,
    > {
        self.local_intervention_discovery::<B>()
    }

    #[cfg(feature = "tensor-capture")]
    fn validate_text_interventions(
        &self,
        capture: &oi_kit_inference_core::capture::AdmittedCapturePlan,
        plan: &oi_kit_inference_core::intervention::AdmittedInterventionPlan,
    ) -> Result<(), oi_kit_inference_core::capture::CaptureError> {
        self.validate_local_interventions::<B>(capture, plan)
    }

    #[cfg(feature = "tensor-capture")]
    fn configure_text_interventions(
        &self,
        state: &mut CausalRequest<B>,
        capture: oi_kit_inference_core::capture::AdmittedCapturePlan,
        plan: oi_kit_inference_core::intervention::AdmittedInterventionPlan,
    ) -> Result<(), oi_kit_inference_core::capture::CaptureError> {
        self.install_local_capture::<B>(&mut state.capture, capture, Some(plan))
    }

    #[cfg(feature = "tensor-capture")]
    fn capture_declarations(
        &self,
    ) -> Result<
        oi_kit_inference_core::capture::CaptureDeclarations,
        oi_kit_inference_core::capture::CaptureError,
    > {
        self.local_capture_declarations()
    }

    #[cfg(feature = "tensor-capture")]
    fn capture_discovery(
        &self,
    ) -> Result<
        oi_kit_inference_core::capture::CaptureDiscovery,
        oi_kit_inference_core::capture::CaptureError,
    > {
        self.local_capture_discovery()
    }

    #[cfg(feature = "tensor-capture")]
    fn configure_text_capture(
        &self,
        state: &mut CausalRequest<B>,
        plan: oi_kit_inference_core::capture::AdmittedCapturePlan,
    ) -> Result<(), oi_kit_inference_core::capture::CaptureError> {
        self.install_local_capture::<B>(&mut state.capture, plan, None)
    }

    #[cfg(feature = "tensor-capture")]
    fn validate_text_capture(
        &self,
        plan: &oi_kit_inference_core::capture::AdmittedCapturePlan,
    ) -> Result<(), oi_kit_inference_core::capture::CaptureError> {
        self.validate_local_capture::<B>(plan)
    }

    #[cfg(feature = "tensor-capture")]
    fn take_text_capture(
        state: &mut CausalRequest<B>,
    ) -> Option<oi_kit_inference_core::capture::CapturedStep> {
        state
            .capture
            .as_mut()
            .and_then(crate::capture::CaptureSession::take_step)
    }

    fn text_operation_kind(
        _: &ModelRuntime<B, Self>,
        input: &oi_kit_inference_core::PendingTextInput<
            Self::Prompt,
            <B as TextGenerationBackend>::Token,
        >,
        state: &CausalRequest<B>,
    ) -> TextOperationKind {
        if let Some(shared) = &state.sampling.shared {
            return shared.operation_kind(input);
        }
        state.sampling.refinement.as_ref().map_or(
            TextOperationKind::CausalDecision,
            LocalRefinementBlock::operation_kind,
        )
    }
}

const UNEXCHANGED_DECODING: &str =
    "block refinement and shared-backbone drafting select tokens without the partition's token exchange";

impl<B: LocalCausalBackend> LocalCausalSession<B> {
    /// Whether this session may select tokens outside the partition's token
    /// exchange, as block refinement, shared-backbone drafting and the batch
    /// routes do.
    ///
    /// Under a partition only the sampling rank holds the final scores, and
    /// [`TextOperationDriver::sample_causal_submission`] is the only selection
    /// that hands its token to the other ranks. A session without a partition
    /// has no sampling context and is always eligible.
    fn selects_without_exchange(&self) -> bool {
        self.resources()
            .model
            .as_ref()
            .partition_sampling_context()
            .is_none()
    }

    /// The refinement policy this session can run and therefore advertises.
    fn eligible_refinement_policy(
        &self,
    ) -> Option<crate::generation::refinement::architecture::RefinementExecutionPolicy> {
        self.local_refinement_policy::<B>()
            .filter(|_| self.selects_without_exchange())
    }

    /// Refuses a token selection that only this rank would make, as reported
    /// by [`Self::selects_without_exchange`].
    pub(crate) fn refuse_unexchanged_selection(
        &self,
        selection: &'static str,
    ) -> Result<(), BackendFailure> {
        if self.selects_without_exchange() {
            return Ok(());
        }
        Err(BackendFailure::classified(
            oi_kit_inference_core::decoding::DecodingModeError::Unsupported(selection),
        ))
    }
}

fn invalid_sample_state(message: &'static str) -> BackendFailure {
    BackendFailure::new(
        BackendFailureKind::InvalidSession,
        std::io::Error::other(message),
    )
}

impl<B: LocalCausalBackend>
    CausalTextSession<B, TextPromptFor<B>, <B as TextGenerationBackend>::Token, CausalRequest<B>>
    for LocalCausalSession<B>
{
    fn submit_causal_prefill(
        &mut self,
        backend: &B,
        prompt: TextPromptFor<B>,
        domain: Option<CaptureTokenDomain<'_>>,
        state: &mut CausalRequest<B>,
    ) -> Result<Output<B, B>, TextOperationError<BackendFailure>> {
        state.require_committed()?;
        #[cfg(feature = "tensor-capture")]
        if let Some(capture) = state.capture.as_mut() {
            return self
                .submit_local_capture_prefill(backend, prompt, domain, capture, true)
                .map_err(TextOperationError::Backend);
        }
        let _ = domain;
        self.advance_prefill(backend, Ok(prompt))
            .map_err(TextOperationError::Backend)
    }

    fn submit_causal_decode(
        &mut self,
        backend: &B,
        token: <B as TextGenerationBackend>::Token,
        domain: Option<CaptureTokenDomain<'_>>,
        state: &mut CausalRequest<B>,
    ) -> Result<Output<B, B>, TextOperationError<BackendFailure>> {
        state.require_committed()?;
        let input = TextDecodeInput::Sampled(Ok(B::sampled_token_value(token)));
        #[cfg(feature = "tensor-capture")]
        if let Some(capture) = state.capture.as_mut() {
            return self
                .submit_local_capture_decode(
                    backend,
                    input,
                    domain,
                    state.sampling.next_prediction,
                    capture,
                )
                .map_err(TextOperationError::Backend);
        }
        let _ = domain;
        self.advance_decode(backend, input)
            .map_err(TextOperationError::Backend)
    }
}

#[cfg(feature = "tensor-capture")]
mod capture;
mod snapshot;
