//! Generation over a retained target and optional drafting resources.

use super::draft_prefill::handoff::{DraftIo, Transfer};
use super::request::SourceRequest;
use super::{
    GenerationForecast, GenerationForecastError, GenerationForecastOptions,
    GenerationForecastSession, GenerationRequest, LoadedModel, PreparedChatError,
    PreparedChatGenerationSettings, SpeculativeForecastSession,
};
use crate::runtime::speculative::SpeculativeBatchBackend;
use oi_kit_inference_core::decoding::{DecodingMode, SpeculationOptions};
use oi_kit_inference_core::{
    DraftingPlan, GenerationOutput, RealizedDrafting, SemanticEvent, SpeculativeDraft,
    SpeculativeStats,
};
use oi_kit_inference_runtime::speculative::prompt_cache::SpeculativePromptCache;
use std::{
    borrow::{Borrow, BorrowMut},
    marker::PhantomData,
};

/// Diagnostics for the mechanisms used by one generation.
#[derive(Debug, Clone, Default)]
pub struct GenerationStats {
    /// Present when a retained speculative executor ran, including an early cancellation.
    pub drafting: Option<SpeculativeStats>,
    /// Diagnostics from the target-only serialized prompt store.
    pub prompt_cache: Option<super::PromptCacheStats>,
    /// Exact positions adopted from a caller-owned unsent draft.
    pub draft_prefix_tokens: usize,
    /// Largest completed plain-text prefill chunk, if its size is known.
    pub prefill_chunk_tokens: Option<usize>,
}

impl GenerationStats {
    /// Number of exact input tokens restored across either generation path.
    pub fn cached_prompt_tokens(&self) -> usize {
        self.drafting.as_ref().map_or_else(
            || {
                self.draft_prefix_tokens
                    + self
                        .prompt_cache
                        .as_ref()
                        .map_or(0, |cache| cache.reused_tokens)
            },
            |draft| draft.cached_prompt_tokens(),
        )
    }
}

/// A target-only source, requiring no speculative backend implementation.
pub struct NoDrafting;

/// A generation owner retaining its target, source and selected execution policy.
///
/// Factories return an owned session. `LoadedModel::session` and
/// `LoadedModel::drafting_session` lend the same interface for explicitly assembled
/// models. The request never borrows drafting resources.
pub struct PlannedModel<
    B: oi_kit_inference_core::TextGenerationBackend,
    I: oi_kit_inference_core::TextExecutionSession<B>,
    S = NoDrafting,
    M = LoadedModel<B, I>,
> {
    model: M,
    source_identity: String,
    prefix_cache: Option<SpeculativePromptCache>,
    drafting: S,
    drafting_plan: Option<DraftingPlan>,
    options: Option<SpeculationOptions>,
    backend: PhantomData<fn() -> (B, I)>,
}

impl<
        B: oi_kit_inference_core::TextGenerationBackend,
        I: oi_kit_inference_core::TextExecutionSession<B>,
        D,
    > PlannedModel<B, I, RealizedDrafting<D>>
{
    pub(crate) fn new(
        model: LoadedModel<B, I>,
        drafting: RealizedDrafting<D>,
        plan: DraftingPlan,
    ) -> Self {
        Self {
            model,
            drafting,
            drafting_plan: Some(plan),
            options: None,
            source_identity: super::observed::new_identity("draft-source"),
            prefix_cache: None,
            backend: PhantomData,
        }
    }
}

impl<
        B: oi_kit_inference_core::TextGenerationBackend,
        I: oi_kit_inference_core::TextExecutionSession<B>,
        S,
        M: Borrow<LoadedModel<B, I>>,
    > PlannedModel<B, I, S, M>
{
    /// Loaded target and its metadata, capability and preparation operations.
    pub fn model(&self) -> &LoadedModel<B, I> {
        self.model.borrow()
    }
    /// Retained source resources.
    pub fn drafting(&self) -> &S {
        &self.drafting
    }
    /// Load-time plan, absent for an explicitly assembled borrowed session.
    pub fn drafting_plan(&self) -> Option<&DraftingPlan> {
        self.drafting_plan.as_ref()
    }

    /// Default drafting controls retained by this session.
    pub fn drafting_options(
        &self,
    ) -> Result<Option<SpeculationOptions>, oi_kit_inference_core::GenerationError> {
        let Some(plan) = &self.drafting_plan else {
            return Ok(self.options);
        };
        let Some(maximum) = plan.max_draft_tokens() else {
            return Ok(None);
        };
        let maximum = std::num::NonZeroUsize::new(maximum)
            .ok_or(oi_kit_inference_core::GenerationError::ZeroDraftTokens)?;
        let mut scheduler = oi_kit_inference_core::SpeculativeSchedulerOptions::default()
            .with_lookahead(plan.lookahead());
        scheduler.adaptive_lookahead = plan.adaptive_lookahead();
        Ok(Some(
            oi_kit_inference_core::decoding::SpeculationOptionsRequest {
                max_draft_tokens: maximum,
                scheduler,
                ..Default::default()
            }
            .try_into()?,
        ))
    }

    fn resolve_settings(
        &self,
        mut settings: PreparedChatGenerationSettings,
    ) -> Result<PreparedChatGenerationSettings, oi_kit_inference_core::GenerationError> {
        let options = self.drafting_options()?;
        if settings.decoding_mode.is_none() {
            settings.decoding_mode = options.map(DecodingMode::SelfSpeculation);
        }
        if let Some(DecodingMode::SelfSpeculation(requested)) = settings.decoding_mode {
            if let Some(ceiling) = options {
                oi_kit_inference_core::decoding::SpeculationLimits::from(ceiling)
                    .validate(requested)?;
            } else if self.drafting_plan.is_some() {
                return Err(
                    oi_kit_inference_core::decoding::DecodingModeError::Unsupported(
                        "the selected plan has no drafting resources",
                    )
                    .into(),
                );
            }
        }
        Ok(settings)
    }
}

impl<
        B: oi_kit_inference_core::TextGenerationBackend,
        I: oi_kit_inference_core::TextExecutionSession<B>,
        S,
        M: BorrowMut<LoadedModel<B, I>>,
    > PlannedModel<B, I, S, M>
{
    fn handoff_cache(
        &self,
        draft: &mut super::DraftPrefill<I::NativeTextState>,
        limit: u64,
    ) -> Option<SpeculativePromptCache>
    where
        I: oi_kit_inference_core::execution_control::NativeTextStateSession<B>
            + oi_kit_inference_core::AutomaticPromptCacheSession<B>,
    {
        let model = self.model();
        let cache = draft.send_cache(
            &model.session_identity,
            &self.source_identity,
            self.prefix_cache.clone(),
        );
        if !(model.runtime.session().has_prompt_cache_prefix_boundaries()
            || model.runtime.session().has_draft_cursor()
            || model.runtime.session().requires_draft_agreement())
            || model.runtime.session().active_parameter_overlay().is_some()
        {
            return cache;
        }
        Some(
            cache
                .unwrap_or_else(|| SpeculativePromptCache::new(0))
                .retaining(limit),
        )
    }

    /// Mutably borrows the target for preparation and lifecycle operations.
    pub fn model_mut(&mut self) -> &mut LoadedModel<B, I> {
        self.model.borrow_mut()
    }
    /// Sets the byte ceiling for settled native speculative prefix snapshots.
    pub fn set_speculative_prompt_cache_bytes(&mut self, bytes: u64) {
        self.prefix_cache = (bytes > 0).then(|| SpeculativePromptCache::new(bytes));
    }
    /// Borrows target and source for resource inspection.
    pub fn parts_mut(&mut self) -> (&mut LoadedModel<B, I>, &mut S) {
        self.source_identity = super::observed::new_identity("draft-source");
        if let Some(cache) = &self.prefix_cache {
            cache.clear();
        }
        (self.model.borrow_mut(), &mut self.drafting)
    }
    /// Releases drafting resources and keeps a target-only owner. This projection
    /// requires no speculative backend implementation, including for factory loads.
    pub fn into_target_only(self) -> PlannedModel<B, I, NoDrafting, M> {
        PlannedModel {
            model: self.model,
            drafting: NoDrafting,
            drafting_plan: Some(DraftingPlan::Disabled),
            options: None,
            source_identity: super::observed::new_identity("draft-source"),
            prefix_cache: None,
            backend: PhantomData,
        }
    }

    /// Releases the generation owner into its target and source.
    pub fn into_parts(self) -> (M, S) {
        (self.model, self.drafting)
    }
}

// Sources are sealed by visibility. Concrete source types determine which neutral
// backend contracts are required; target-only sessions never require speculation.
#[allow(private_bounds)]
impl<B, I, S, M> PlannedModel<B, I, S, M>
where
    B: oi_kit_inference_core::TextGenerationBackend,
    I: oi_kit_inference_core::TextExecutionSession<B>,
    S: Source<B, I>,
    M: BorrowMut<LoadedModel<B, I>>,
{
    /// Runs an independent request from its complete prompt with the retained drafting source.
    /// A matching cached prefix may supply part of that prompt. Only committed events
    /// enter the callback.
    pub fn generate<F: FnMut(SemanticEvent)>(
        &mut self,
        request: GenerationRequest<'_, I::Prompt, F>,
    ) -> Result<GenerationOutput<GenerationStats>, PreparedChatError> {
        self.generate_inner(
            request,
            DraftIo {
                input: None,
                output: None,
            },
            self.prefix_cache.clone(),
        )
    }

    /// Sends the full request, offering a previously prepared prefix to the
    /// selected source. Paired checkpoints belong to this planning owner.
    pub fn generate_with_draft<F: FnMut(SemanticEvent)>(
        &mut self,
        request: GenerationRequest<'_, I::Prompt, F>,
        mut draft: super::DraftPrefill<I::NativeTextState>,
    ) -> Result<GenerationOutput<GenerationStats>, PreparedChatError>
    where
        I: oi_kit_inference_core::execution_control::NativeTextStateSession<B>,
    {
        let cache = draft.send_cache(
            &self.model().session_identity,
            &self.source_identity,
            self.prefix_cache.clone(),
        );
        self.generate_inner(
            request,
            DraftIo {
                input: Some(&mut draft),
                output: None,
            },
            cache,
        )
    }

    /// Generates with an optional prefix and returns a fresh private boundary
    /// under the supplied logical byte limit. Pass `model.begin_draft()` or a
    /// managed value on the first turn. Unsupported sources still generate.
    pub fn generate_retaining_draft<F: FnMut(SemanticEvent)>(
        &mut self,
        request: GenerationRequest<'_, I::Prompt, F>,
        mut draft: super::DraftPrefill<I::NativeTextState>,
        retained_bytes: u64,
    ) -> Result<
        (
            super::GenerationOutput,
            super::DraftHandoff<I::NativeTextState>,
        ),
        PreparedChatError,
    >
    where
        I: oi_kit_inference_core::execution_control::NativeTextStateSession<B>
            + oi_kit_inference_core::AutomaticPromptCacheSession<B>,
    {
        let session = &self.model().session_identity;
        let cache = self.handoff_cache(&mut draft, retained_bytes);
        let terminal = cache
            .as_ref()
            .and_then(SpeculativePromptCache::terminal_receiver);
        let (chat, stops, mode) = (
            request.input.prepared_chat(),
            request.caller_stop_sequences,
            request.output_mode,
        );
        let mut transfer = Transfer::new(session, &draft, retained_bytes);
        let output = self.generate_inner(
            request,
            DraftIo {
                input: Some(&mut draft),
                output: Some(&mut transfer),
            },
            cache,
        )?;
        transfer.handoff.finish_paired(
            self.model(),
            &self.source_identity,
            terminal.as_ref(),
            retained_bytes,
            &output,
            chat,
            stops,
            mode,
        )?;
        Ok((output, transfer.handoff))
    }

    fn generate_inner<F: FnMut(SemanticEvent)>(
        &mut self,
        mut request: GenerationRequest<'_, I::Prompt, F>,
        draft: DraftIo<'_, B, I>,
        cache: Option<SpeculativePromptCache>,
    ) -> Result<GenerationOutput<GenerationStats>, PreparedChatError> {
        let started = std::time::Instant::now();
        request.link_cancellation();
        request.settings = match self.resolve_settings(request.settings) {
            Ok(settings) => settings,
            Err(error) => {
                return self.model.borrow_mut().runtime.finish_text_preparation(
                    oi_kit_inference_core::run_preparation::TextPreparationStage::Request,
                    Err(PreparedChatError::Generation(error)),
                    PreparedChatError::Backend,
                )
            }
        };
        let limits = self.drafting_options()?;
        let selected = cache.as_ref().map(SpeculativePromptCache::selection);
        let output = self.drafting.generate(
            self.model.borrow_mut(),
            request,
            limits,
            started,
            cache,
            draft,
        )?;
        Ok(attribute_prefix(
            output,
            selected.map(|read| read()).unwrap_or_default(),
        ))
    }
}

#[allow(private_bounds)]
impl<B, I, S, M> PlannedModel<B, I, S, M>
where
    B: oi_kit_inference_core::TextGenerationBackend,
    I: GenerationForecastSession<B> + oi_kit_inference_core::TextExecutionSession<B>,
    S: ForecastSource<B, I>,
    M: BorrowMut<LoadedModel<B, I>>,
{
    /// Forecasts the same resolved source and request as `generate`, without
    /// consuming input, invoking callbacks or advancing execution.
    pub fn forecast_generation<F>(
        &mut self,
        request: &GenerationRequest<'_, I::Prompt, F>,
        options: &GenerationForecastOptions,
    ) -> Result<GenerationForecast, GenerationForecastError> {
        let settings = self.resolve_settings(request.settings)?;
        let limits = self.drafting_options()?;
        self.drafting
            .forecast(self.model.borrow(), request, settings, options, limits)
    }
}

impl<
        B: oi_kit_inference_core::TextGenerationBackend,
        I: oi_kit_inference_core::TextExecutionSession<B>,
    > LoadedModel<B, I>
{
    /// Lends a target-only generation owner with no speculative backend bound.
    pub fn session(&mut self) -> PlannedModel<B, I, NoDrafting, &mut Self> {
        PlannedModel {
            model: self,
            drafting: NoDrafting,
            drafting_plan: None,
            options: None,
            source_identity: super::observed::new_identity("draft-source"),
            prefix_cache: None,
            backend: PhantomData,
        }
    }
    /// Owns a target-only generation session.
    pub fn into_session(self) -> PlannedModel<B, I> {
        PlannedModel {
            model: self,
            drafting: NoDrafting,
            drafting_plan: None,
            options: None,
            source_identity: super::observed::new_identity("draft-source"),
            prefix_cache: None,
            backend: PhantomData,
        }
    }
}

impl<
        B: oi_kit_inference_core::TextGenerationBackend,
        I: oi_kit_inference_core::TextExecutionSession<B>,
    > LoadedModel<B, I>
{
    /// Lends an explicitly paired source and its default speculative policy.
    /// `None` starts the source in causal mode unless the request selects another
    /// mode. Explicit options supply speculative defaults and resource ceilings.
    /// Native pairing validates compatibility.
    /// Each generation request supplies its complete prompt.
    pub fn drafting_session<'a, D>(
        &'a mut self,
        drafting: SpeculativeDraft<'a, D>,
        options: Option<SpeculationOptions>,
    ) -> PlannedModel<B, I, SpeculativeDraft<'a, D>, &'a mut Self> {
        PlannedModel {
            model: self,
            drafting,
            drafting_plan: None,
            options,
            source_identity: super::observed::new_identity("draft-source"),
            prefix_cache: None,
            backend: PhantomData,
        }
    }
}

fn attribute_prefix(
    output: GenerationOutput<GenerationStats>,
    selected: usize,
) -> GenerationOutput<GenerationStats> {
    output.map_stats(|mut stats| {
        if let Some(paired) = stats.drafting.as_ref() {
            if selected == paired.cached_prompt_tokens() {
                stats.draft_prefix_tokens = selected;
            }
        }
        stats
    })
}

fn speculative_output(
    output: oi_kit_inference_core::SpeculativeGenerationOutput,
) -> GenerationOutput<GenerationStats> {
    output.map_stats(|stats| GenerationStats {
        drafting: Some(stats),
        ..GenerationStats::default()
    })
}

fn with_source<'a, P, D, F>(
    request: GenerationRequest<'a, P, F>,
    drafting: SpeculativeDraft<'a, D>,
    limits: Option<SpeculationOptions>,
    started: std::time::Instant,
    prefix_cache: Option<SpeculativePromptCache>,
) -> SourceRequest<'a, P, D, F> {
    SourceRequest {
        prefix_cache,
        request,
        drafting,
        limits,
        started,
    }
}

trait Source<
    B: oi_kit_inference_core::TextGenerationBackend,
    I: oi_kit_inference_core::TextExecutionSession<B>,
>
{
    fn generate<F: FnMut(SemanticEvent)>(
        &mut self,
        model: &mut LoadedModel<B, I>,
        request: GenerationRequest<'_, I::Prompt, F>,
        limits: Option<SpeculationOptions>,
        started: std::time::Instant,
        prefix_cache: Option<SpeculativePromptCache>,
        draft: DraftIo<'_, B, I>,
    ) -> Result<GenerationOutput<GenerationStats>, PreparedChatError>;
}
impl<B, I> Source<B, I> for NoDrafting
where
    B: oi_kit_inference_core::TextGenerationBackend,
    I: oi_kit_inference_core::TextExecutionSession<B>
        + oi_kit_inference_core::AutomaticPromptCacheSession<B>,
{
    fn generate<F: FnMut(SemanticEvent)>(
        &mut self,
        model: &mut LoadedModel<B, I>,
        request: GenerationRequest<'_, I::Prompt, F>,
        _limits: Option<SpeculationOptions>,
        started: std::time::Instant,
        _prefix_cache: Option<SpeculativePromptCache>,
        draft: DraftIo<'_, B, I>,
    ) -> Result<GenerationOutput<GenerationStats>, PreparedChatError> {
        model.generate_request(request, started, draft)
    }
}
impl<B, I> Source<B, I> for SpeculativeDraft<'_, B::Drafter>
where
    B: SpeculativeBatchBackend<I>,
    I: oi_kit_inference_core::TextExecutionSession<B>,
{
    fn generate<F: FnMut(SemanticEvent)>(
        &mut self,
        model: &mut LoadedModel<B, I>,
        request: GenerationRequest<'_, I::Prompt, F>,
        limits: Option<SpeculationOptions>,
        started: std::time::Instant,
        prefix_cache: Option<SpeculativePromptCache>,
        _draft: DraftIo<'_, B, I>,
    ) -> Result<GenerationOutput<GenerationStats>, PreparedChatError> {
        model
            .generate_speculative_request(with_source(
                request,
                self.reborrow(),
                limits,
                started,
                prefix_cache,
            ))
            .map(speculative_output)
    }
}
impl<B, I> Source<B, I> for RealizedDrafting<B::Drafter>
where
    B: SpeculativeBatchBackend<I>,
    I: oi_kit_inference_core::TextExecutionSession<B>
        + oi_kit_inference_core::AutomaticPromptCacheSession<B>,
{
    fn generate<F: FnMut(SemanticEvent)>(
        &mut self,
        model: &mut LoadedModel<B, I>,
        request: GenerationRequest<'_, I::Prompt, F>,
        limits: Option<SpeculationOptions>,
        started: std::time::Instant,
        prefix_cache: Option<SpeculativePromptCache>,
        draft: DraftIo<'_, B, I>,
    ) -> Result<GenerationOutput<GenerationStats>, PreparedChatError> {
        match self.as_speculative_draft() {
            Some(drafting) => model
                .generate_speculative_request(with_source(
                    request,
                    drafting,
                    limits,
                    started,
                    prefix_cache,
                ))
                .map(speculative_output),
            None => model.generate_request(request, started, draft),
        }
    }
}

trait ForecastSource<
    B: oi_kit_inference_core::TextGenerationBackend,
    I: GenerationForecastSession<B> + oi_kit_inference_core::TextExecutionSession<B>,
>
{
    fn forecast<F>(
        &mut self,
        model: &LoadedModel<B, I>,
        request: &GenerationRequest<'_, I::Prompt, F>,
        settings: PreparedChatGenerationSettings,
        options: &GenerationForecastOptions,
        limits: Option<SpeculationOptions>,
    ) -> Result<GenerationForecast, GenerationForecastError>;
}
impl<
        B: oi_kit_inference_core::TextGenerationBackend,
        I: GenerationForecastSession<B> + oi_kit_inference_core::TextExecutionSession<B>,
    > ForecastSource<B, I> for NoDrafting
{
    fn forecast<F>(
        &mut self,
        model: &LoadedModel<B, I>,
        request: &GenerationRequest<'_, I::Prompt, F>,
        settings: PreparedChatGenerationSettings,
        options: &GenerationForecastOptions,
        _limits: Option<SpeculationOptions>,
    ) -> Result<GenerationForecast, GenerationForecastError> {
        model.forecast_input(&request.input, settings, options, false)
    }
}
impl<B, I, D> ForecastSource<B, I> for SpeculativeDraft<'_, D>
where
    B: oi_kit_inference_core::TextGenerationBackend,
    I: SpeculativeForecastSession<B, D> + oi_kit_inference_core::TextExecutionSession<B>,
{
    fn forecast<F>(
        &mut self,
        model: &LoadedModel<B, I>,
        request: &GenerationRequest<'_, I::Prompt, F>,
        settings: PreparedChatGenerationSettings,
        options: &GenerationForecastOptions,
        limits: Option<SpeculationOptions>,
    ) -> Result<GenerationForecast, GenerationForecastError> {
        let (target_settings, mode) = super::forecast::speculative_forecast_settings(settings);
        let mut forecast = model.forecast_input(&request.input, target_settings, options, false)?;
        model.project_speculation(&mut forecast, self, mode, options, limits)?;
        Ok(forecast)
    }
}
impl<B, I, D> ForecastSource<B, I> for RealizedDrafting<D>
where
    B: oi_kit_inference_core::TextGenerationBackend,
    I: SpeculativeForecastSession<B, D> + oi_kit_inference_core::TextExecutionSession<B>,
{
    fn forecast<F>(
        &mut self,
        model: &LoadedModel<B, I>,
        request: &GenerationRequest<'_, I::Prompt, F>,
        settings: PreparedChatGenerationSettings,
        options: &GenerationForecastOptions,
        limits: Option<SpeculationOptions>,
    ) -> Result<GenerationForecast, GenerationForecastError> {
        match self.as_speculative_draft() {
            Some(mut draft) => draft.forecast(model, request, settings, options, limits),
            None => model.forecast_input(&request.input, settings, options, false),
        }
    }
}

/// Bounded inspection controls for either generation mechanism.
#[derive(Debug, Clone)]
pub struct GenerationControlOptions {
    /// Ordinary forward capture, or a plan to admit for speculative prediction rows.
    #[cfg(feature = "tensor-capture")]
    pub capture: oi_kit_inference_core::capture::CapturePlan,
    /// Record transport bounds shared by ordinary and speculative delivery.
    pub trace_limits: super::TraceLimits,
    /// Already admitted target/draft prediction capture, excluding `capture` above.
    #[cfg(feature = "tensor-capture")]
    pub speculative_capture: Option<oi_kit_inference_core::capture::AdmittedCapturePlan>,
    /// Phase-aware internal forward capture and interventions.
    #[cfg(feature = "tensor-capture")]
    pub speculative_activations:
        Option<oi_kit_inference_core::speculative::AdmittedSpeculativeActivations>,
    /// Speculative snapshot retention and copy bounds. Ordinary snapshots use
    /// the typed controller's `enable_snapshots` after startup.
    pub speculative_snapshots: Option<oi_kit_inference_core::execution_control::SnapshotLimits>,
}
impl Default for GenerationControlOptions {
    fn default() -> Self {
        Self {
            #[cfg(feature = "tensor-capture")]
            capture: oi_kit_inference_core::capture::CapturePlan::none(),
            trace_limits: super::TraceLimits {
                per_record_bytes: 1 << 20,
                total_bytes: 64 << 20,
            },
            #[cfg(feature = "tensor-capture")]
            speculative_capture: None,
            #[cfg(feature = "tensor-capture")]
            speculative_activations: None,
            speculative_snapshots: None,
        }
    }
}

/// Generation preparation or explicit advancement failed.
#[derive(Debug, thiserror::Error)]
pub enum SessionControlError {
    /// Shared request admission failed.
    #[error(transparent)]
    Generation(#[from] PreparedChatError),
    /// Ordinary controlled execution or observation failed.
    #[error(transparent)]
    Ordinary(#[from] super::ControlledGenerationError),
    /// Speculative controlled execution or observation failed.
    #[error(transparent)]
    Speculative(#[from] oi_kit_inference_core::speculative::SpeculativeControlError),
}
impl From<oi_kit_inference_core::decoding::DecodingModeError> for SessionControlError {
    fn from(error: oi_kit_inference_core::decoding::DecodingModeError) -> Self {
        Self::Generation(error.into())
    }
}
impl From<super::ControlledSpeculativeGenerationError> for SessionControlError {
    fn from(error: super::ControlledSpeculativeGenerationError) -> Self {
        match error {
            super::ControlledSpeculativeGenerationError::Prepared(error) => Self::Generation(error),
            super::ControlledSpeculativeGenerationError::Control(error) => Self::Speculative(error),
        }
    }
}

/// One bounded physical advancement, retaining its mechanism-specific evidence.
#[derive(Debug)]
pub enum GenerationStep {
    /// Ordinary physical progress and its already charged records.
    Ordinary(Vec<super::ControlledGenerationRecord>),
    /// Proposal, verification or commitment action from the shared scheduler.
    Speculative(super::ControlledSpeculativeStep),
}

/// Scoped advancement over the same drivers used by uninterrupted generation.
/// Common operations do not require selecting an execution mechanism. Inspectors
/// can borrow the typed controller for its specialized snapshots and interventions.
pub enum GenerationControl<
    'a,
    'm,
    B: oi_kit_inference_core::TextGenerationBackend,
    I: oi_kit_inference_core::TextExecutionSession<B>,
> {
    /// Ordinary target driver and synchronous committed-event delivery.
    Ordinary {
        /// Native state stays borrowed for this scope.
        session: &'a mut super::ControlledGenerationSession<'m, B, I>,
        /// Shared request callback, excluding tentative output.
        on_event: &'a mut dyn FnMut(SemanticEvent),
    },
    /// Retained speculative source and its existing scheduler.
    Speculative(&'a mut dyn super::ControlledSpeculativeSession),
}
impl<
        'a,
        'm,
        B: oi_kit_inference_core::TextGenerationBackend,
        I: oi_kit_inference_core::TextExecutionSession<B>,
    > GenerationControl<'a, 'm, B, I>
{
    /// Canonical committed output, excluding draft proposals.
    pub fn token_ids(&self) -> &[u32] {
        match self {
            Self::Ordinary { session, .. } => session.token_ids(),
            Self::Speculative(session) => session.token_ids(),
        }
    }
    /// Timing under the common active-time contract.
    pub fn timing(&self) -> oi_kit_inference_core::GenerationTiming {
        match self {
            Self::Ordinary { session, .. } => session.timing(),
            Self::Speculative(session) => session.timing(),
        }
    }
    /// Performs one physical advancement, publishing canonical events through the request callback.
    pub fn step(&mut self) -> Result<Option<GenerationStep>, SessionControlError> {
        match self {
            Self::Speculative(session) => Ok(session.step()?.map(GenerationStep::Speculative)),
            Self::Ordinary { session, on_event } => {
                if session.finish_reason().is_some() {
                    return Ok(None);
                }
                let mut records = Vec::new();
                session.step(|record| {
                    if let super::ObservedGenerationEvent::Semantic { event, .. } =
                        &record.generation.event
                    {
                        on_event(event.clone());
                    }
                    records.push(record);
                    std::ops::ControlFlow::Continue(())
                })?;
                Ok(Some(GenerationStep::Ordinary(records)))
            }
        }
    }
    /// Advances to termination. A caller pauses by returning to its command loop between steps.
    pub fn run(&mut self) -> Result<(), SessionControlError> {
        loop {
            if let Self::Ordinary { session, .. } = self {
                let control = session.control_handle();
                if control.pause_requested() && !session.cancellation_requested() {
                    break;
                }
            }
            if self.step()?.is_none() {
                break;
            }
        }
        Ok(())
    }
    /// Borrows the ordinary controller for typed snapshots and interventions.
    pub fn ordinary(&mut self) -> Option<&mut super::ControlledGenerationSession<'m, B, I>> {
        match self {
            Self::Ordinary { session, .. } => Some(*session),
            _ => None,
        }
    }
    /// Borrows the proposal-aware inspector when this session retains a speculative executor.
    pub fn speculative(&mut self) -> Option<&mut dyn super::ControlledSpeculativeSession> {
        match self {
            Self::Speculative(session) => Some(*session),
            _ => None,
        }
    }
}

#[allow(private_bounds)]
impl<B, I, S, M> PlannedModel<B, I, S, M>
where
    B: oi_kit_inference_core::TextGenerationBackend,
    I: oi_kit_inference_core::TextExecutionSession<B>,
    S: ControlSource<B, I>,
    M: BorrowMut<LoadedModel<B, I>>,
{
    /// Lends explicit advancement with the same request, defaults and result as `generate`.
    /// Dropping an unfinished scope cancels and settles its existing driver.
    pub fn with_controlled<F, D>(
        &mut self,
        request: GenerationRequest<'_, I::Prompt, F>,
        options: GenerationControlOptions,
        drive: D,
    ) -> Result<GenerationOutput<GenerationStats>, SessionControlError>
    where
        F: FnMut(SemanticEvent),
        D: FnOnce(&mut GenerationControl<'_, '_, B, I>) -> Result<(), SessionControlError>,
    {
        self.control_inner(request, options, drive, None, self.prefix_cache.clone())
    }

    /// Drives a submitted request with a private prefix through ordinary or paired control.
    pub fn with_controlled_with_draft<F, D>(
        &mut self,
        request: GenerationRequest<'_, I::Prompt, F>,
        mut draft: super::DraftPrefill<I::NativeTextState>,
        options: GenerationControlOptions,
        drive: D,
    ) -> Result<GenerationOutput<GenerationStats>, SessionControlError>
    where
        I: oi_kit_inference_core::execution_control::NativeTextStateSession<B>,
        F: FnMut(SemanticEvent),
        D: FnOnce(&mut GenerationControl<'_, '_, B, I>) -> Result<(), SessionControlError>,
    {
        let cache = draft.send_cache(
            &self.model().session_identity,
            &self.source_identity,
            self.prefix_cache.clone(),
        );
        self.control_inner(request, options, drive, Some(&mut draft), cache)
    }

    /// Drives a submitted draft explicitly and retains the terminal causal
    /// prefix. Returning from the scope early cancels without a handoff.
    pub fn with_controlled_retaining_draft<F, D>(
        &mut self,
        request: GenerationRequest<'_, I::Prompt, F>,
        draft: super::DraftPrefill<I::NativeTextState>,
        retained_bytes: u64,
        options: GenerationControlOptions,
        drive: D,
    ) -> Result<
        (
            super::GenerationOutput,
            super::DraftHandoff<I::NativeTextState>,
        ),
        SessionControlError,
    >
    where
        I: oi_kit_inference_core::execution_control::NativeTextStateSession<B>
            + oi_kit_inference_core::AutomaticPromptCacheSession<B>,
        F: FnMut(SemanticEvent),
        D: FnOnce(&mut GenerationControl<'_, '_, B, I>) -> Result<(), SessionControlError>,
    {
        let interval = draft.interval;
        let mut draft = draft;
        let cache = self.handoff_cache(&mut draft, retained_bytes);
        let terminal = cache
            .as_ref()
            .and_then(SpeculativePromptCache::terminal_receiver);
        let (chat, stops, mode) = (
            request.input.prepared_chat(),
            request.caller_stop_sequences,
            request.output_mode,
        );
        let mut handoff = super::DraftHandoff::new(&self.model().session_identity, interval);
        let output = self.control_inner(
            request,
            options,
            |control| {
                drive(control)?;
                if let Some(session) = control.ordinary() {
                    handoff = session.completed_draft(retained_bytes, interval)?;
                }
                Ok(())
            },
            Some(&mut draft),
            cache,
        )?;
        handoff.finish_paired(
            self.model(),
            &self.source_identity,
            terminal.as_ref(),
            retained_bytes,
            &output,
            chat,
            stops,
            mode,
        )?;
        Ok((output, handoff))
    }

    fn control_inner<F, D>(
        &mut self,
        mut request: GenerationRequest<'_, I::Prompt, F>,
        options: GenerationControlOptions,
        drive: D,
        draft: Option<&mut dyn super::draft_prefill::Candidate<B, I>>,
        cache: Option<SpeculativePromptCache>,
    ) -> Result<GenerationOutput<GenerationStats>, SessionControlError>
    where
        F: FnMut(SemanticEvent),
        D: FnOnce(&mut GenerationControl<'_, '_, B, I>) -> Result<(), SessionControlError>,
    {
        let started = std::time::Instant::now();
        request.link_cancellation();
        request.settings = match self.resolve_settings(request.settings) {
            Ok(settings) => settings,
            Err(error) => {
                return self.model.borrow_mut().runtime.finish_text_preparation(
                    self.drafting.admission_stage(),
                    Err(SessionControlError::Generation(error.into())),
                    |error| SessionControlError::Generation(PreparedChatError::Backend(error)),
                )
            }
        };
        let limits = self
            .drafting_options()
            .map_err(PreparedChatError::Generation)?;
        let selected = cache.as_ref().map(SpeculativePromptCache::selection);
        let output = self.drafting.controlled(
            self.model.borrow_mut(),
            request,
            options,
            limits,
            started,
            cache,
            draft,
            drive,
        )?;
        Ok(attribute_prefix(
            output,
            selected.map(|read| read()).unwrap_or_default(),
        ))
    }
    /// Runs explicit advancement continuously, delivering bounded records on demand.
    /// Breaking delivery cancels the same driver and closes further step delivery.
    pub fn generate_observed<F, D>(
        &mut self,
        request: GenerationRequest<'_, I::Prompt, F>,
        options: GenerationControlOptions,
        mut on_step: D,
    ) -> Result<GenerationOutput<GenerationStats>, SessionControlError>
    where
        F: FnMut(SemanticEvent),
        D: FnMut(GenerationStep) -> std::ops::ControlFlow<()>,
    {
        self.with_controlled(request, options, |session| {
            while let Some(step) = session.step()? {
                if on_step(step).is_break() {
                    match session {
                        GenerationControl::Speculative(session) => session.cancel()?,
                        GenerationControl::Ordinary { session, on_event } => {
                            session.cancel(|record| {
                                if let super::ObservedGenerationEvent::Semantic { event, .. } =
                                    record.generation.event
                                {
                                    on_event(event);
                                }
                                std::ops::ControlFlow::Continue(())
                            })?;
                        }
                    }
                    break;
                }
            }
            Ok(())
        })
    }
}

trait ControlSource<
    B: oi_kit_inference_core::TextGenerationBackend,
    I: oi_kit_inference_core::TextExecutionSession<B>,
>
{
    fn admission_stage(&self) -> oi_kit_inference_core::run_preparation::TextPreparationStage {
        oi_kit_inference_core::run_preparation::TextPreparationStage::Instrumentation
    }
    fn controlled<F, D>(
        &mut self,
        model: &mut LoadedModel<B, I>,
        request: GenerationRequest<'_, I::Prompt, F>,
        options: GenerationControlOptions,
        limits: Option<SpeculationOptions>,
        started: std::time::Instant,
        prefix_cache: Option<SpeculativePromptCache>,
        candidate: Option<&mut dyn super::draft_prefill::Candidate<B, I>>,
        drive: D,
    ) -> Result<GenerationOutput<GenerationStats>, SessionControlError>
    where
        F: FnMut(SemanticEvent),
        D: FnOnce(&mut GenerationControl<'_, '_, B, I>) -> Result<(), SessionControlError>;
}
impl<B, I> ControlSource<B, I> for NoDrafting
where
    B: oi_kit_inference_core::TextGenerationBackend,
    I: oi_kit_inference_core::TextExecutionSession<B>
        + oi_kit_inference_core::ModelCapabilitySession<B>,
{
    fn admission_stage(&self) -> oi_kit_inference_core::run_preparation::TextPreparationStage {
        oi_kit_inference_core::run_preparation::TextPreparationStage::Request
    }
    fn controlled<F, D>(
        &mut self,
        model: &mut LoadedModel<B, I>,
        request: GenerationRequest<'_, I::Prompt, F>,
        options: GenerationControlOptions,
        _limits: Option<SpeculationOptions>,
        started: std::time::Instant,
        _prefix_cache: Option<SpeculativePromptCache>,
        candidate: Option<&mut dyn super::draft_prefill::Candidate<B, I>>,
        drive: D,
    ) -> Result<GenerationOutput<GenerationStats>, SessionControlError>
    where
        F: FnMut(SemanticEvent),
        D: FnOnce(&mut GenerationControl<'_, '_, B, I>) -> Result<(), SessionControlError>,
    {
        use super::PreparedChatInput;
        let prepared = (|| -> Result<_, PreparedChatError> {
            if request.cancellation.is_cancelled() {
                return Ok(None);
            }
            #[cfg(feature = "tensor-capture")]
            let speculative_capture =
                options.speculative_capture.is_some() || options.speculative_activations.is_some();
            #[cfg(not(feature = "tensor-capture"))]
            let speculative_capture = false;
            if speculative_capture || options.speculative_snapshots.is_some() {
                return Err(
                    oi_kit_inference_core::decoding::DecodingModeError::Unsupported(
                        "draft-phase inspection requires a speculative executor",
                    )
                    .into(),
                );
            }
            request
                .input
                .validate_session(&model.session_identity)
                .map_err(PreparedChatError::Backend)?;
            let chat = request.input.prepared_chat().clone();
            let input = request.input.into_unbound();
            let prepared = match input {
                PreparedChatInput::RenderedPrompt(_) => {
                    #[cfg(feature = "tensor-capture")]
                    let prepared = model.prepare_observed_chat(
                        &chat,
                        request.settings,
                        options.capture,
                        options.trace_limits,
                    )?;
                    #[cfg(not(feature = "tensor-capture"))]
                    let prepared = {
                        let ids = model.encode(chat.rendered_prompt(), false)?;
                        model.prepare_controlled_token_ids(
                            &chat,
                            ids,
                            request.settings,
                            options.trace_limits,
                        )?
                    };
                    prepared
                }
                PreparedChatInput::TokenIds { token_ids, .. } => {
                    #[cfg(feature = "tensor-capture")]
                    let prepared = model.prepare_observed_token_ids(
                        &chat,
                        token_ids,
                        request.settings,
                        options.capture,
                        options.trace_limits,
                    )?;
                    #[cfg(not(feature = "tensor-capture"))]
                    let prepared = model.prepare_controlled_token_ids(
                        &chat,
                        token_ids,
                        request.settings,
                        options.trace_limits,
                    )?;
                    prepared
                }
                PreparedChatInput::PreparedInput { prompt, .. } => model.prepare_generation_input(
                    &chat,
                    prompt,
                    request.settings,
                    options.trace_limits,
                    #[cfg(feature = "tensor-capture")]
                    options.capture,
                )?,
                PreparedChatInput::SessionBound { .. } => {
                    unreachable!("validated input was unbound")
                }
            };
            Ok(Some(prepared))
        })();
        let prepared = model.runtime.finish_text_preparation_cancellable(
            oi_kit_inference_core::run_preparation::TextPreparationStage::Request,
            prepared,
            PreparedChatError::Backend,
        )?;
        let mut on_event = request.on_event;
        let Some(mut prepared) = prepared else {
            on_event(SemanticEvent::Finished {
                reason: oi_kit_inference_core::FinishReason::Cancelled,
            });
            return Ok(GenerationOutput::new(
                Vec::new(),
                oi_kit_inference_core::FinishReason::Cancelled,
                oi_kit_inference_core::GenerationTiming::default(),
                GenerationStats::default(),
            ));
        };
        let control = request.control_handle.cloned().unwrap_or_else(|| {
            oi_kit_inference_core::execution_control::GenerationControlHandle::new(
                request.cancellation.clone(),
            )
        });
        prepared.control_handle = Some(control.clone());
        prepared.cancellation = Some(request.cancellation.clone());
        let emit = |_: super::ControlledGenerationRecord| std::ops::ControlFlow::Continue(());
        prepared.preparation_elapsed = started.elapsed();
        let mut session = model.start_controlled_inner(
            prepared,
            request.caller_stop_sequences,
            control,
            emit,
            request.output_mode,
            candidate,
        )?;
        drive(&mut GenerationControl::Ordinary {
            session: &mut session,
            on_event: &mut on_event,
        })?;
        if session.finish_reason().is_none() {
            session.cancel(|record| {
                if let super::ObservedGenerationEvent::Semantic { event, .. } =
                    record.generation.event
                {
                    on_event(event);
                }
                std::ops::ControlFlow::Continue(())
            })?;
        }
        Ok(GenerationOutput::new(
            session.token_ids().to_vec(),
            session.finish_reason().expect("settled controlled request"),
            session.timing(),
            GenerationStats {
                draft_prefix_tokens: session.draft_prefix_tokens(),
                prompt_cache: session.prompt_cache_stats().cloned(),
                prefill_chunk_tokens: session.prefill_chunk_tokens(),
                ..GenerationStats::default()
            },
        ))
    }
}
impl<B, I> ControlSource<B, I> for SpeculativeDraft<'_, B::Drafter>
where
    B: SpeculativeBatchBackend<I>,
    I: SpeculativeForecastSession<B, B::Drafter> + oi_kit_inference_core::TextExecutionSession<B>,
{
    fn controlled<F, D>(
        &mut self,
        model: &mut LoadedModel<B, I>,
        request: GenerationRequest<'_, I::Prompt, F>,
        options: GenerationControlOptions,
        limits: Option<SpeculationOptions>,
        started: std::time::Instant,
        prefix_cache: Option<SpeculativePromptCache>,
        candidate: Option<&mut dyn super::draft_prefill::Candidate<B, I>>,
        drive: D,
    ) -> Result<GenerationOutput<GenerationStats>, SessionControlError>
    where
        F: FnMut(SemanticEvent),
        D: FnOnce(&mut GenerationControl<'_, '_, B, I>) -> Result<(), SessionControlError>,
    {
        let _ = candidate;
        let mode = request.output_mode;
        #[cfg(feature = "tensor-capture")]
        let mut options = options;
        #[cfg(feature = "tensor-capture")]
        let admission = (|| -> Result<(), PreparedChatError> {
            if !options.capture.selections.is_empty() {
                if options.speculative_capture.is_some() {
                    return Err(PreparedChatError::Capture(oi_kit_inference_core::capture::CaptureError::Invalid(
                        "capture is supplied both as a plan and as an admitted speculative selection".into())));
                }
                let mut settings = request.settings;
                settings.decoding_mode.get_or_insert_default();
                let (_, maximum) = model.resolve_chat_input_settings(settings, &request.input)?;
                options.speculative_capture =
                    Some(model.admit_speculative_capture(options.capture, maximum)?);
            }
            Ok(())
        })();
        #[cfg(feature = "tensor-capture")]
        if let Err(error) = admission {
            return model.runtime.finish_text_preparation(
                oi_kit_inference_core::run_preparation::TextPreparationStage::Instrumentation,
                Err(SessionControlError::Generation(error)),
                |error| SessionControlError::Generation(PreparedChatError::Backend(error)),
            );
        }
        let mut caller_failure = None;
        let result = model.with_controlled_speculative(
            with_source(request, self.reborrow(), limits, started, prefix_cache),
            oi_kit_inference_runtime::speculative::ControlledSpeculativeOptions {
                trace_limits: options.trace_limits,
                #[cfg(feature = "tensor-capture")]
                capture: options.speculative_capture,
                #[cfg(feature = "tensor-capture")]
                activations: options.speculative_activations,
                snapshots: options.speculative_snapshots,
            },
            |session| match drive(&mut GenerationControl::Speculative(session)) {
                Ok(()) => Ok(()),
                Err(error) => {
                    caller_failure = Some(error);
                    Err(
                        oi_kit_inference_core::speculative::SpeculativeControlError::Unsupported(
                            "generation control callback failed",
                        ),
                    )
                }
            },
            mode,
        );
        if let Some(error) = caller_failure {
            return Err(error);
        }
        Ok(speculative_output(result?))
    }
}
impl<B, I> ControlSource<B, I> for RealizedDrafting<B::Drafter>
where
    B: SpeculativeBatchBackend<I>,
    I: SpeculativeForecastSession<B, B::Drafter> + oi_kit_inference_core::TextExecutionSession<B>,
{
    fn admission_stage(&self) -> oi_kit_inference_core::run_preparation::TextPreparationStage {
        if self.is_enabled() {
            oi_kit_inference_core::run_preparation::TextPreparationStage::Instrumentation
        } else {
            oi_kit_inference_core::run_preparation::TextPreparationStage::Request
        }
    }
    fn controlled<F, D>(
        &mut self,
        model: &mut LoadedModel<B, I>,
        request: GenerationRequest<'_, I::Prompt, F>,
        options: GenerationControlOptions,
        limits: Option<SpeculationOptions>,
        started: std::time::Instant,
        prefix_cache: Option<SpeculativePromptCache>,
        candidate: Option<&mut dyn super::draft_prefill::Candidate<B, I>>,
        drive: D,
    ) -> Result<GenerationOutput<GenerationStats>, SessionControlError>
    where
        F: FnMut(SemanticEvent),
        D: FnOnce(&mut GenerationControl<'_, '_, B, I>) -> Result<(), SessionControlError>,
    {
        match self.as_speculative_draft() {
            Some(mut draft) => draft.controlled(
                model,
                request,
                options,
                limits,
                started,
                prefix_cache,
                candidate,
                drive,
            ),
            None => NoDrafting.controlled(
                model,
                request,
                options,
                limits,
                started,
                prefix_cache,
                candidate,
                drive,
            ),
        }
    }
}

trait PairedSource<D> {
    fn paired(&mut self) -> Option<SpeculativeDraft<'_, D>>;
}
impl<D> PairedSource<D> for NoDrafting {
    fn paired(&mut self) -> Option<SpeculativeDraft<'_, D>> {
        None
    }
}
impl<D> PairedSource<D> for SpeculativeDraft<'_, D> {
    fn paired(&mut self) -> Option<SpeculativeDraft<'_, D>> {
        Some(self.reborrow())
    }
}
impl<D> PairedSource<D> for RealizedDrafting<D> {
    fn paired(&mut self) -> Option<SpeculativeDraft<'_, D>> {
        self.as_speculative_draft()
    }
}

#[allow(private_bounds)]
impl<B, I, S, M> PlannedModel<B, I, S, M>
where
    B: SpeculativeBatchBackend<I>,
    I: oi_kit_inference_core::TextExecutionSession<B>
        + oi_kit_inference_core::AutomaticPromptCacheSession<B>
        + oi_kit_inference_core::execution_control::NativeTextStateSession<B>,
    M: BorrowMut<LoadedModel<B, I>>,
    S: PairedSource<B::Drafter>,
{
    /// Evaluates a complete prepared input, including conditioning or predictor
    /// state for a paired source. The whole invocation must fit the given bound.
    pub fn prefill_exact_draft(
        &mut self,
        draft: &mut super::DraftPrefill<I::NativeTextState>,
        input: super::PreparedChatInput<'_, I::Prompt>,
        settings: PreparedChatGenerationSettings,
        max_positions: std::num::NonZeroUsize,
        retained_bytes: u64,
        cancel: &oi_kit_inference_core::GenerationCancellationToken,
    ) -> Result<super::DraftProgress, PreparedChatError> {
        let settings = self.resolve_settings(settings)?;
        let model = self.model.borrow_mut();
        match self.drafting.paired() {
            None => model.prefill_exact_draft(
                draft,
                input,
                settings,
                max_positions,
                retained_bytes,
                cancel,
            ),
            Some(source) => model.exact_paired(
                &self.source_identity,
                source,
                draft,
                input,
                settings,
                max_positions,
                retained_bytes,
                cancel,
            ),
        }
    }

    /// Advances one worker step of a typed tool revision with this plan's source.
    pub fn advance_tool_revision<C, P>(
        &mut self,
        revision: &mut super::ToolResultRevision<'_, I::NativeTextState, C, P>,
        settings: super::PreparedChatGenerationSettings,
        mut limits: super::DraftPrefillLimits,
        cancel: &oi_kit_inference_core::GenerationCancellationToken,
    ) -> Result<super::DraftProgress, super::ToolTurnError>
    where
        P: super::draft_prefill::tool_turn::RevisionInput<B, I, C>,
    {
        let (input, draft) = match revision.prepare(self.model_mut(), &mut limits, cancel)? {
            std::ops::ControlFlow::Continue(parts) => parts,
            std::ops::ControlFlow::Break(step) => return Ok(step),
        };
        Ok(self.advance_draft(draft, input, settings, limits, cancel)?)
    }

    /// Renders a new result revision and advances its target and source together.
    pub fn advance_tool_turn(
        &mut self,
        turn: &mut super::ToolTurn<I::NativeTextState>,
        results: &[super::ToolResult],
        settings: super::PreparedChatGenerationSettings,
        limits: super::DraftPrefillLimits,
        cancel: &oi_kit_inference_core::GenerationCancellationToken,
    ) -> Result<super::DraftProgress, super::ToolTurnError> {
        self.advance_tool_revision(&mut turn.revision(results), settings, limits, cancel)
    }

    /// Advance the retained source and target together. Create or fork the
    /// value on `model()` and keep this planning owner through Send.
    pub fn advance_draft(
        &mut self,
        draft: &mut super::DraftPrefill<I::NativeTextState>,
        input: super::PreparedChatInput<'_, I::Prompt>,
        settings: PreparedChatGenerationSettings,
        limits: super::DraftPrefillLimits,
        cancel: &oi_kit_inference_core::GenerationCancellationToken,
    ) -> Result<super::DraftProgress, PreparedChatError> {
        let settings = self.resolve_settings(settings)?;
        let model = self.model.borrow_mut();
        match self.drafting.paired() {
            None => model.advance_draft(draft, input, settings, limits, cancel),
            Some(source) => model.advance_paired(
                &self.source_identity,
                self.prefix_cache.as_ref(),
                source,
                draft,
                input,
                settings,
                limits,
                cancel,
            ),
        }
    }
}
