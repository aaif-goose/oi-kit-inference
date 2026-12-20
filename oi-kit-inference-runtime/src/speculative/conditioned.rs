//! Shared execution lifecycle for external assistants conditioned on target features.

use oi_kit_inference_core::{
    execution_control::SnapshotEstimate,
    speculative::{
        GenerationExecutorCacheFactory, SpeculativeCacheFactory,
        SpeculativeContinuationObservation, SpeculativeControlError, SpeculativeProposalStep,
    },
    BackendFailure, BoundedCompletion, SpeculativeCommit, SpeculativeExecutor, SpeculativePrefill,
    Submission,
};

use super::{
    external_assistant_conversion_retention, external_assistant_input_identity,
    trim_external_assistant_conversions, AssistantExecutorTypes, CausalVerification,
    ExternalAssistantCache, ExternalAssistantCacheCheckpoint, ExternalAssistantExecutionMechanisms,
    ExternalAssistantModel, ExternalAssistantPrompt, ExternalAssistantTarget,
    ExternalPredictionCaptureRequest, ExternalPredictionTargetCapture, InstalledAssistantFor,
};

/// Observation path for one assistant proposal distribution before sampling.
pub const EXTERNAL_ASSISTANT_PROPOSAL_LOGITS_OBSERVATION_PATH: &str =
    "external_assistant.proposal_logits";

/// Observation path for the target's complete verification logits before resolution.
pub const EXTERNAL_ASSISTANT_VERIFICATION_LOGITS_OBSERVATION_PATH: &str =
    "external_assistant.verification_logits";

/// Borrowed committed context and any unprojected target captures.
pub struct ConditionedContextObservation<'a, T> {
    /// Backing retained on the publishing placement, by attention policy.
    pub publication_backing: Vec<(oi_kit_inference_core::AttentionPolicy, u64)>,
    /// Committed frontier of this context.
    pub positions: u64,
    /// Context tensors on the assistant placement, including buffered projection inputs.
    pub projected: Vec<&'a T>,
    /// Pending capture tensors still retained on target placement.
    pub pending: Vec<&'a T>,
    /// Retained context metadata.
    pub metadata_bytes: Option<u64>,
}

/// Family equations and state geometry used by the shared conditioned lifecycle.
pub trait ConditionedAssistant<M: ExternalAssistantExecutionMechanisms>:
    ExternalAssistantModel
{
    /// Exact capture consumed by the family.
    type TargetCapture: 'static;
    /// Committed state from which to start the next proposal.
    type TargetState: 'static;
    /// Tentative state private to a proposal round.
    type DraftState: Clone + 'static;

    /// Whether the family can reuse an exact optimistic target verification.
    const EXACT_OPTIMISTIC_PROMOTION: bool = false;

    /// Whether committed conditioning can consume a prefix of a larger capture.
    const PREFIX_CAPTURE: bool = false;

    /// Immutable parameter preparation that can run during local target prefill.
    type PreparedParameters;

    /// Starts optional preparation using already resident parameters.
    fn prepare_proposal_parameters(
        _assistant: &mut InstalledAssistantFor<M, Self>,
        _context: M::Context<'_>,
    ) -> Result<Option<Submission<Self::PreparedParameters, M::Completion>>, M::Error> {
        Ok(None)
    }

    /// Installs the derived parameters after their submission has completed.
    fn install_proposal_parameters(
        _assistant: &mut InstalledAssistantFor<M, Self>,
        _prepared: Self::PreparedParameters,
        _context: M::Context<'_>,
    ) -> Result<(), M::Error> {
        Ok(())
    }

    /// Activation-only targets whose rounding depends on the number of input
    /// rows can require the same projection shapes as cached single-token decode.
    fn verify_one_row_at_a_time(_assistant: &InstalledAssistantFor<M, Self>) -> bool {
        false
    }

    /// The admitted proposal count.
    fn max_proposals(assistant: &InstalledAssistantFor<M, Self>) -> usize;
    /// The family's empty-prompt error.
    fn empty_input() -> M::Error;

    /// Checks capture kind, applies capture observations, and binds the resulting tensors.
    fn capture(
        assistant: &mut InstalledAssistantFor<M, Self>,
        capture: ExternalPredictionTargetCapture<M::Tensor>,
        paths: &[&str],
        context: M::Context<'_>,
    ) -> Result<Self::TargetCapture, M::Error>;

    /// Capture tensors in declared observation order.
    fn capture_tensors(capture: &Self::TargetCapture) -> impl Iterator<Item = &M::Tensor>;

    /// Confirms the sequence axes agree with the requested output width.
    fn validate_output(
        capture: &Self::TargetCapture,
        expected: usize,
        logits: usize,
    ) -> Result<(), M::Error>;

    /// Supplies all verification tensors and their inputs for native completion.
    fn verification_tensors<'a>(
        capture: &'a Self::TargetCapture,
        logits: &'a M::Tensor,
        inputs: &'a M::Tensor,
    ) -> impl Iterator<Item = &'a M::Tensor>;

    /// Checks the accepted extent and any family-specific frontier invariants.
    fn validate_commit(
        draft: &Self::DraftState,
        checkpoint: &ExternalAssistantCacheCheckpoint<M::NativeCacheCheckpoint>,
        accepted: usize,
        available: usize,
    ) -> Result<(), M::Error>;

    /// Derives the next committed state from a prefill or the retained verification prefix.
    ///
    /// Initial prefill supplies a capture. Subsequent prefill spans also supply the
    /// proposal-free state at the preceding frontier. A zero-token commit supplies
    /// only the draft state. The frontier is the restored or advanced cache length.
    fn committed_state(
        assistant: &mut InstalledAssistantFor<M, Self>,
        retained: Option<(&Self::TargetCapture, usize)>,
        draft: Option<Self::DraftState>,
        frontier: i32,
        traffic: &mut oi_kit_inference_core::speculative::AttentionReadTraffic,
        context: M::Context<'_>,
    ) -> Result<Self::TargetState, M::Error>;

    /// Initializes one private proposal round from the committed state.
    fn begin_proposal(
        target: &mut ExternalAssistantTarget<M>,
        assistant: &mut InstalledAssistantFor<M, Self>,
        state: &Self::TargetState,
        anchor: u32,
        capacity: usize,
        placement: crate::SelectedSpeculativePlacement,
        traffic: &mut oi_kit_inference_core::speculative::AttentionReadTraffic,
        context: M::Context<'_>,
    ) -> Result<Self::DraftState, M::Error>;

    /// Scores one slot given the actual predecessor supplied by the sampler.
    fn proposal_logits(
        target: &mut ExternalAssistantTarget<M>,
        assistant: &mut InstalledAssistantFor<M, Self>,
        draft: &mut Self::DraftState,
        predecessor: u32,
        context: M::Context<'_>,
    ) -> Result<M::Logits, M::Error>;

    /// Conservative copy allowance for the family's committed state.
    fn snapshot_bytes(state: &Self::TargetState) -> Option<u64>;
    /// Backing held by reference in addition to the snapshot copy allowance.
    fn snapshot_shared_bytes(_state: &Self::TargetState) -> Option<u64> {
        Some(0)
    }
    /// Copies the committed state on its exact target and draft placements.
    fn snapshot_state(
        state: &Self::TargetState,
        context: M::Context<'_>,
    ) -> Result<Self::TargetState, M::Error>;

    /// Retained assistant context at a settled boundary.
    fn committed_context(
        _state: &Self::TargetState,
    ) -> Option<ConditionedContextObservation<'_, M::Tensor>> {
        None
    }
}

/// Family conditioning coupled to the content identity of its target cache.
pub struct ConditionedSeed<S> {
    state: S,
    publication: super::external_state::InputPublication,
}

/// Retained logits and capture from one ordinary target invocation.
pub struct ConditionedTargetOutput<T, C> {
    logits: T,
    capture: C,
    predecessor: super::external_state::InputPublication,
    publication: super::external_state::InputPublication,
}

/// Executes the shared target and draft lifecycle for conditioned external generation.
pub struct ConditionedAssistantExecutor<'a, M, A>
where
    M: ExternalAssistantExecutionMechanisms,
    A: ConditionedAssistant<M>,
{
    target: &'a mut ExternalAssistantTarget<M>,
    assistant: &'a mut InstalledAssistantFor<M, A>,
    capture: ExternalPredictionCaptureRequest,
    usage: oi_kit_inference_nn::AttentionRealizationUsage,
    traffic: oi_kit_inference_core::speculative::AttentionReadTraffic,
}

impl<'a, M, A> ConditionedAssistantExecutor<'a, M, A>
where
    M: ExternalAssistantExecutionMechanisms,
    A: ConditionedAssistant<M>,
{
    /// Binds the admitted target, installed assistant and capture request.
    pub fn new(
        target: &'a mut ExternalAssistantTarget<M>,
        assistant: &'a mut InstalledAssistantFor<M, A>,
        capture: ExternalPredictionCaptureRequest,
    ) -> Self {
        Self {
            target,
            assistant,
            capture,
            usage: Default::default(),
            traffic: Default::default(),
        }
    }

    fn prefill_lane<'context>(
        &mut self,
        mut input: ExternalAssistantPrompt<M>,
        cache: &mut ExternalAssistantCache<M::NativeCache>,
        context: M::Context<'context>,
        drafting: bool,
    ) -> Result<SpeculativePrefill<ConditionedSeed<A::TargetState>, M::Logits>, M::Error>
    where
        Self: 'context,
    {
        use crate::capture::SpeculativeCaptureMechanisms;
        use oi_kit_inference_core::Completion;
        cache
            .bind_prepared_input_cache_identity(external_assistant_input_identity::<M>(&input)?)
            .map_err(M::error)?;
        let checkpoint = self.checkpoint(cache)?;
        let preparation = if drafting && M::Capture::partition_binding(&context).is_none() {
            A::prepare_proposal_parameters(self.assistant, context)?
        } else {
            None
        };
        let result = (|| {
            let fragments = input.speculative_prefix.take().filter(|span| {
                !self.assistant.observers.has_observers()
                    && (span.coordinated() || M::Capture::partition_binding(&context).is_none())
            });
            let Some(mut fragments) = fragments else {
                return self.prefill_span(input, cache, None, context);
            };
            if let Some((_, positions)) = &fragments.exact {
                if let Some(saved) = fragments.saved.as_ref().and_then(|s| s.upgrade()) {
                    if let Some((native, state, logits)) =
                        saved
                            .downcast_ref::<(M::NativeCacheCheckpoint, A::TargetState, M::Logits)>()
                    {
                        M::control_restore(cache.native_mut(), native, context)?;
                        cache
                            .advance_frontier(M::native_cache_len(cache.native())?)
                            .map_err(M::error)?;
                        let seed = ConditionedSeed {
                            state: A::snapshot_state(state, context)?,
                            publication: cache.publication().clone(),
                        };
                        return Ok(SpeculativePrefill::new(logits.clone(), seed, 0)
                            .with_cached_tokens(*positions));
                    }
                }
                let (logits, seed, count) =
                    self.prefill_span(input, cache, None, context)?.into_parts();
                let estimate = self.control_snapshot_estimate(cache, &seed).and_then(|e| {
                    e.retained_bytes
                        .checked_add(M::control_logits_estimate(&logits)?.retained_bytes)
                });
                fragments.publish(estimate, || {
                    Ok::<_, M::Error>((
                        M::control_checkpoint(cache.native(), context)?,
                        A::snapshot_state(&seed.state, context)?,
                        logits.clone(),
                    ))
                })?;
                return Ok(SpeculativePrefill::new(logits, seed, count));
            }
            let mut prior = None;
            if fragments.saved.is_some() {
                let previous = fragments.previous_token();
                prior = fragments.restore(
                    |(native, state): &(M::NativeCacheCheckpoint, A::TargetState)| {
                        M::control_restore(cache.native_mut(), native, context)?;
                        cache
                            .advance_frontier(M::native_cache_len(cache.native())?)
                            .map_err(M::error)?;
                        A::begin_proposal(
                            self.target,
                            self.assistant,
                            state,
                            previous,
                            0,
                            cache.placement(),
                            &mut self.traffic,
                            context,
                        )
                        .map(Some)
                    },
                    |stage, status| M::agree_text_preparation(stage, status, context),
                    |message| M::error(message.to_owned()),
                )?;
                if prior.is_none() {
                    return self.prefill_span(input, cache, None, context);
                }
            }
            let mut evaluated = 0;
            if let Some(prefix) = fragments.prefix.take() {
                let (logits, seed, count) = self
                    .prefill_span(prefix, cache, prior, context)?
                    .into_parts();
                evaluated += count;
                let estimate = self
                    .control_snapshot_estimate(cache, &seed)
                    .map(|estimate| estimate.retained_bytes);
                fragments.publish(estimate, || {
                    Ok::<_, M::Error>((
                        M::control_checkpoint(cache.native(), context)?,
                        A::snapshot_state(&seed.state, context)?,
                    ))
                })?;
                if fragments.suffix.is_none() {
                    return Ok(SpeculativePrefill::new(logits, seed, count)
                        .with_cached_tokens(fragments.offset));
                }
                prior = Some(self.begin_proposal(
                    cache,
                    &seed,
                    *fragments.tokens.last().unwrap(),
                    0,
                    context,
                )?);
            }
            let (logits, state, count) = self
                .prefill_span(
                    fragments.suffix.expect("submitted suffix"),
                    cache,
                    prior,
                    context,
                )?
                .into_parts();
            Ok(SpeculativePrefill::new(logits, state, evaluated + count)
                .with_cached_tokens(fragments.offset))
        })();
        let result = match preparation {
            Some(submission) => submission
                .completion
                .wait()
                .and_then(|()| {
                    A::install_proposal_parameters(self.assistant, submission.output, context)
                })
                .and(result),
            None => result,
        };
        if result.is_err() {
            self.restore_checkpoint(cache, &checkpoint, context)?;
        }
        result
    }

    fn prefill_span<'context>(
        &mut self,
        input: ExternalAssistantPrompt<M>,
        cache: &mut ExternalAssistantCache<M::NativeCache>,
        prior: Option<A::DraftState>,
        context: M::Context<'context>,
    ) -> Result<SpeculativePrefill<ConditionedSeed<A::TargetState>, M::Logits>, M::Error>
    where
        Self: 'context,
    {
        let predecessor = cache.publication().clone();
        let (logits, capture) = M::prefill_target(
            self.target,
            &self.capture,
            input,
            cache.native_mut(),
            context,
        )?;
        cache
            .advance_frontier(M::native_cache_len(cache.native())?)
            .map_err(M::error)?;
        let output = self.observe_target(
            cache,
            logits,
            capture,
            oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH,
            predecessor,
            context,
        )?;
        let sequence = M::sequence_len(&output.logits)?;
        if sequence == 0 {
            return Err(A::empty_input());
        }
        A::validate_output(&output.capture, sequence, sequence)?;
        let row = sequence - 1;
        let logits = Self::logits_row(&output.logits, row, context)?;
        let state = A::committed_state(
            self.assistant,
            Some((&output.capture, row)),
            prior,
            cache.frontier().map_err(M::error)?,
            &mut self.traffic,
            context,
        )?;
        Ok(SpeculativePrefill::new(
            logits,
            ConditionedSeed {
                state,
                publication: cache.publication().clone(),
            },
            sequence,
        ))
    }

    fn observe_target(
        &mut self,
        cache: &ExternalAssistantCache<M::NativeCache>,
        logits: M::Tensor,
        capture: ExternalPredictionTargetCapture<M::Tensor>,
        path: &str,
        predecessor: super::external_state::InputPublication,
        context: M::Context<'_>,
    ) -> Result<ConditionedTargetOutput<M::Tensor, A::TargetCapture>, M::Error> {
        let mut capture = capture;
        cache.validate_reads(&capture).map_err(M::error)?;
        for (_, read) in &mut capture.reads {
            read.bind_usage(&self.usage);
        }
        let capture = A::capture(self.assistant, capture, &cache.capture_paths(), context)?;
        let logits = self.assistant.observers.observe_tensor(path, &logits)?;
        let shapes = A::capture_tensors(&capture)
            .map(M::tensor_shape)
            .collect::<Result<Vec<_>, _>>()?;
        cache.validate_capture_shapes(&shapes).map_err(M::error)?;
        Ok(ConditionedTargetOutput {
            logits,
            capture,
            predecessor,
            publication: cache.publication().clone(),
        })
    }

    fn verify(
        &mut self,
        inputs: &M::Tensor,
        expected: usize,
        cache: &mut ExternalAssistantCache<M::NativeCache>,
        context: M::Context<'_>,
    ) -> Result<ConditionedTargetOutput<M::Tensor, A::TargetCapture>, M::Error> {
        let predecessor = cache.publication().clone();
        let (logits, capture) = if expected > 1 && A::verify_one_row_at_a_time(self.assistant) {
            use super::ExternalAssistantTensorPlacement::Target;
            use oi_kit_inference_nn::Tensor;

            if !self.capture.sources.is_empty() || M::sequence_len(inputs)? != expected {
                return Err(M::error(
                    "row-wise verification requires matching tokens and activation-only capture"
                        .into(),
                ));
            }
            // Keep the entire tentative block under one checkpoint. Publish
            // and observe it once, including on an accepted-prefix replay.
            let mut rows = Vec::with_capacity(expected);
            let mut taps = vec![Vec::with_capacity(expected); self.capture.taps.len()];
            for index in 0..expected {
                let token = M::sequence_row(inputs, index, true, Target, context)?;
                let (scores, captured) = M::verify_target(
                    self.target,
                    &self.capture,
                    &token,
                    cache.native_mut(),
                    context,
                )?;
                if !captured.reads.is_empty() || captured.target_states.len() != taps.len() {
                    return Err(M::error("inconsistent row-wise target capture".into()));
                }
                rows.push(scores);
                for (tap, state) in taps.iter_mut().zip(captured.target_states) {
                    tap.push(state);
                }
            }
            let join = |values: Vec<M::Tensor>| {
                M::Tensor::concatenate(&values, 1, M::neural_context(context, Target))
                    .map_err(M::neural_error)
            };
            (
                join(rows)?,
                ExternalPredictionTargetCapture {
                    target_states: taps.into_iter().map(join).collect::<Result<_, _>>()?,
                    reads: Vec::new(),
                },
            )
        } else {
            M::verify_target(
                self.target,
                &self.capture,
                inputs,
                cache.native_mut(),
                context,
            )?
        };
        cache
            .advance_frontier(M::native_cache_len(cache.native())?)
            .map_err(M::error)?;
        let output = self.observe_target(
            cache,
            logits,
            capture,
            EXTERNAL_ASSISTANT_VERIFICATION_LOGITS_OBSERVATION_PATH,
            predecessor,
            context,
        )?;
        A::validate_output(&output.capture, expected, M::sequence_len(&output.logits)?)?;
        Ok(output)
    }

    fn logits_row(
        logits: &M::Tensor,
        row: usize,
        context: M::Context<'_>,
    ) -> Result<M::Logits, M::Error> {
        M::sequence_row(
            logits,
            row,
            false,
            super::ExternalAssistantTensorPlacement::Target,
            context,
        )
        .map(M::into_logits)
    }
}

impl<M, A> SpeculativeCacheFactory<crate::SelectedSpeculativeRealization>
    for ConditionedAssistantExecutor<'_, M, A>
where
    M: ExternalAssistantExecutionMechanisms,
    A: ConditionedAssistant<M>,
{
    fn create_cache<'context>(
        &mut self,
        selected: &crate::SelectedSpeculativeRealization,
        _: Self::Context<'context>,
    ) -> Result<Self::Cache, Self::Error>
    where
        Self: 'context,
    {
        Ok(ExternalAssistantCache::new(
            M::new_target_cache(self.target)?,
            selected.clone(),
        ))
    }
}

impl<M, A> GenerationExecutorCacheFactory<AssistantExecutorTypes<M>>
    for ConditionedAssistantExecutor<'_, M, A>
where
    M: ExternalAssistantExecutionMechanisms,
    A: ConditionedAssistant<M>,
{
    fn new_cache<'a>(
        &mut self,
        selected: &crate::SelectedSpeculativeRealization,
        context: Self::Context<'a>,
    ) -> Result<Self::Cache, Self::Error>
    where
        Self: 'a,
    {
        self.create_cache(selected, context)
    }

    fn bind_context<'a>(context: M::Context<'a>) -> Self::Context<'a>
    where
        Self: 'a,
    {
        context
    }
}

impl<M, A> SpeculativeExecutor for ConditionedAssistantExecutor<'_, M, A>
where
    M: ExternalAssistantExecutionMechanisms,
    A: ConditionedAssistant<M>,
{
    type Input = ExternalAssistantPrompt<M>;
    type Cache = ExternalAssistantCache<M::NativeCache>;
    type TargetState = ConditionedSeed<A::TargetState>;
    type DraftState = A::DraftState;
    type CacheCheckpoint = ExternalAssistantCacheCheckpoint<M::NativeCacheCheckpoint>;
    type Verification =
        CausalVerification<ConditionedTargetOutput<M::Tensor, A::TargetCapture>, M::Tensor>;
    type Logits = M::Logits;
    type Context<'a>
        = M::Context<'a>
    where
        Self: 'a;
    type Completion = M::Completion;
    type Telemetry = ();
    type Error = M::Error;
    fn coordinate_speculative_step<'context>(
        &mut self,
        local: Vec<oi_kit_inference_core::SpeculativeScheduleState>,
        context: Self::Context<'context>,
    ) -> Result<
        Vec<oi_kit_inference_core::SpeculativeScheduleState>,
        oi_kit_inference_core::BackendFailure,
    >
    where
        Self: 'context,
    {
        M::coordinate_speculative_step(local, context)
    }

    fn agree_text_preparation<'context>(
        &mut self,
        stage: oi_kit_inference_core::run_preparation::TextPreparationStage,
        status: oi_kit_inference_core::run_preparation::TextPreparationStatus,
        context: Self::Context<'context>,
    ) -> Result<
        oi_kit_inference_core::run_preparation::TextPreparationOutcome,
        oi_kit_inference_core::BackendFailure,
    >
    where
        Self: 'context,
    {
        M::agree_text_preparation(stage, status, context)
    }

    fn coordinate_decoding_control<'context>(
        &mut self,
        local: oi_kit_inference_core::decoding::DecodingCoordination,
        context: Self::Context<'context>,
    ) -> Result<
        oi_kit_inference_core::decoding::DecodingCoordination,
        oi_kit_inference_core::BackendFailure,
    >
    where
        Self: 'context,
    {
        M::coordinate_decoding_control(local, context)
    }

    fn decoding_capabilities(&self) -> oi_kit_inference_core::decoding::DecodingCapabilities {
        oi_kit_inference_core::decoding::DecodingCapabilities::causal_drafting(self.max_proposals())
            .with_completion_support(
                M::Completion::supports_cancellation(
                    oi_kit_inference_core::CompletionCancellationMode::NativeCancel,
                ),
                M::Completion::supports_cancellation(
                    oi_kit_inference_core::CompletionCancellationMode::QuarantineUntilComplete,
                ),
            )
    }

    fn logits_snapshot_estimate(
        &self,
        logits: &Self::Logits,
    ) -> Option<oi_kit_inference_core::execution_control::SnapshotEstimate> {
        M::control_logits_estimate(logits)
    }

    fn trim_parameter_conversions(
        &mut self,
    ) -> Result<
        oi_kit_inference_core::residency::ExecutionConversionRetentionTrimReport,
        oi_kit_inference_core::residency::ParameterConversionTrimError,
    > {
        trim_external_assistant_conversions::<M, A>(self.target, self.assistant)
    }

    fn parameter_conversion_retention(
        &self,
    ) -> Result<
        Option<oi_kit_inference_core::residency::ExecutionConversionRetentionReport>,
        BackendFailure,
    > {
        external_assistant_conversion_retention::<M, A>(self.target, self.assistant)
    }

    fn continuation_memory_observation(
        &self,
        cache: &Self::Cache,
        state: &Self::TargetState,
        additional_positions: u64,
    ) -> Result<Option<SpeculativeContinuationObservation>, BackendFailure> {
        let Some(context) = A::committed_context(&state.state) else {
            return Ok(None);
        };
        let Some(target) =
            M::target_memory_observation(self.target, cache.native(), additional_positions)?
        else {
            return Ok(None);
        };
        let memory = M::placement_memory(self.assistant.execution_queue())?;
        let Some(parameters) = self.assistant.parameter_memory_observation(memory)? else {
            return Ok(None);
        };
        if context.positions != target.current_positions {
            return Err(BackendFailure::from_error(
                oi_kit_inference_nn::Error::backend(
                    "conditioned context and target cache frontiers disagree",
                ),
            ));
        }
        let current_state_bytes = M::tensor_backing_bytes(&context.projected)?
            .and_then(|bytes| bytes.checked_add(context.metadata_bytes?));
        let seed_bytes = if context.pending.is_empty() {
            Some(0)
        } else {
            M::tensor_backing_bytes(&context.pending)?
        };
        Ok(Some(SpeculativeContinuationObservation {
            publication_backing: context.publication_backing,
            target,
            draft: Some(
                oi_kit_inference_core::speculative::SpeculativeModelMemoryObservation {
                    parameter_conversions: parameters.parameter_conversions,
                    current_positions: context.positions,
                    current_state_bytes,
                    peak_state_bytes: (additional_positions == 0)
                        .then_some(current_state_bytes)
                        .flatten(),
                    parameters: parameters.parameters,
                    available: parameters.available,
                    allocator_cache_limit: parameters.allocator_cache_limit,
                },
            ),
            embedded: None,
            parameter_conversions: None,
            seed_bytes,
        }))
    }

    fn export_prefix<'a>(
        &self,
        cache: &Self::Cache,
        state: &Self::TargetState,
        limit: u64,
        context: Self::Context<'a>,
    ) -> Result<oi_kit_inference_core::speculative::SpeculativePrefix, Self::Error>
    where
        Self: 'a,
    {
        use oi_kit_inference_core::speculative::SpeculativePrefix;
        if self.assistant.observers.has_observers() || !cache.publication().same(&state.publication)
        {
            return Ok(SpeculativePrefix::Unavailable);
        }
        let bytes = self
            .control_snapshot_estimate(cache, state)
            .map(|s| s.retained_bytes);
        SpeculativePrefix::capture(bytes, limit, || {
            Ok(Some((
                M::control_checkpoint(cache.native(), context)?,
                A::snapshot_state(&state.state, context)?,
            )))
        })
    }

    fn control_snapshot_estimate(
        &self,
        cache: &Self::Cache,
        state: &Self::TargetState,
    ) -> Option<SnapshotEstimate> {
        let native = M::control_cache_estimate(cache.native())?;
        let metadata = cache.control_metadata_bytes()?;
        let seed = A::snapshot_bytes(&state.state)?;
        Some(SnapshotEstimate {
            retained_bytes: native
                .retained_bytes
                .checked_add(metadata)?
                .checked_add(seed)?
                .checked_add(A::snapshot_shared_bytes(&state.state)?)?,
            copy_bytes: native.copy_bytes.checked_add(metadata)?.checked_add(seed)?,
        })
    }

    fn control_snapshot<'a>(
        &self,
        cache: &Self::Cache,
        state: &Self::TargetState,
        context: Self::Context<'a>,
    ) -> Result<Option<(Self::CacheCheckpoint, Self::TargetState)>, SpeculativeControlError>
    where
        Self: 'a,
    {
        if !cache.publication().same(&state.publication) {
            return Err(SpeculativeControlError::Invalid(
                "conditioning and snapshot cache differ",
            ));
        }
        if self.control_snapshot_estimate(cache, state).is_none() {
            return Ok(None);
        }
        let state = ConditionedSeed {
            state: A::snapshot_state(&state.state, context)
                .map_err(SpeculativeControlError::backend)?,
            publication: state.publication.clone(),
        };
        let native = M::control_checkpoint(cache.native(), context)
            .map_err(SpeculativeControlError::backend)?;
        Ok(Some((cache.checkpoint(native), state)))
    }

    fn restore_control_snapshot<'a>(
        &mut self,
        cache: &mut Self::Cache,
        saved: &Self::CacheCheckpoint,
        state: &Self::TargetState,
        context: Self::Context<'a>,
    ) -> Result<Option<Self::TargetState>, SpeculativeControlError>
    where
        Self: 'a,
    {
        if !cache.owns_checkpoint(saved) || !saved.publication().same(&state.publication) {
            return Err(SpeculativeControlError::Invalid(
                "conditioning and saved publication differ",
            ));
        }
        let state = ConditionedSeed {
            state: A::snapshot_state(&state.state, context)
                .map_err(SpeculativeControlError::backend)?,
            publication: state.publication.clone(),
        };
        M::control_restore(cache.native_mut(), saved.native(), context)
            .map_err(SpeculativeControlError::backend)?;
        cache.restore_semantics(saved);
        Ok(Some(state))
    }

    fn max_proposals(&self) -> usize {
        A::max_proposals(self.assistant)
    }

    fn supports_local_draft_calibration<'a>(&self, context: Self::Context<'a>) -> bool
    where
        Self: 'a,
    {
        use crate::capture::SpeculativeCaptureMechanisms;
        M::Capture::partition_binding(&context).is_none()
    }

    fn supports_exact_optimistic_promotion(&self) -> bool {
        A::EXACT_OPTIMISTIC_PROMOTION
    }

    fn prefill<'context>(
        &mut self,
        input: Self::Input,
        cache: &mut Self::Cache,
        context: Self::Context<'context>,
    ) -> Result<SpeculativePrefill<Self::TargetState, Self::Logits>, Self::Error>
    where
        Self: 'context,
    {
        self.prefill_lane(input, cache, context, false)
    }

    fn prefill_for_drafting<'context>(
        &mut self,
        input: Self::Input,
        cache: &mut Self::Cache,
        context: Self::Context<'context>,
    ) -> Result<SpeculativePrefill<Self::TargetState, Self::Logits>, Self::Error>
    where
        Self: 'context,
    {
        self.prefill_lane(input, cache, context, true)
    }

    fn take_attention_read_traffic(
        &mut self,
    ) -> oi_kit_inference_core::speculative::AttentionReadTraffic {
        std::mem::take(&mut self.traffic)
    }

    fn begin_proposal<'context>(
        &mut self,
        cache: &Self::Cache,
        state: &Self::TargetState,
        last_token: u32,
        proposal_capacity: usize,
        context: Self::Context<'context>,
    ) -> Result<Self::DraftState, Self::Error>
    where
        Self: 'context,
    {
        if !state.publication.same(cache.publication()) {
            return Err(M::error(
                "conditioning belongs to a different target publication".into(),
            ));
        }
        A::begin_proposal(
            self.target,
            self.assistant,
            &state.state,
            last_token,
            proposal_capacity,
            cache.placement(),
            &mut self.traffic,
            context,
        )
    }

    fn proposal_step<'context>(
        &mut self,
        state: &mut Self::DraftState,
        last_token: u32,
        context: Self::Context<'context>,
    ) -> Result<SpeculativeProposalStep<Self::Logits>, Self::Error>
    where
        Self: 'context,
    {
        A::proposal_logits(self.target, self.assistant, state, last_token, context)
            .map(SpeculativeProposalStep::CausalLogits)
    }

    fn checkpoint(&self, cache: &Self::Cache) -> Result<Self::CacheCheckpoint, Self::Error> {
        M::checkpoint_native(cache.native()).map(|native| cache.checkpoint(native))
    }

    fn restore_checkpoint<'a>(
        &mut self,
        cache: &mut Self::Cache,
        checkpoint: &Self::CacheCheckpoint,
        context: Self::Context<'a>,
    ) -> Result<(), Self::Error>
    where
        Self: 'a,
    {
        if !cache.owns_checkpoint(checkpoint) {
            return Err(M::error("checkpoint belongs to another target lane".into()));
        }
        M::restore_checkpoint_native(cache.native_mut(), checkpoint.native(), context)?;
        cache.restore_semantics(checkpoint);
        Ok(())
    }

    fn try_decode_target_only<'a>(
        &mut self,
        tokens: &[u32],
        cache: &mut Self::Cache,
        context: Self::Context<'a>,
    ) -> Result<Option<Submission<Self::Logits, Self::Completion>>, Self::Error>
    where
        Self: 'a,
    {
        if self.assistant.observers.has_observers() {
            return Ok(None);
        }
        let input = M::target_tokens(tokens, context)?;
        let part = M::target_token_part(&input).map_err(M::target_error)?;
        let input = crate::text_session_driver::TextPromptView::new(std::slice::from_ref(&part));
        let logits = self
            .target
            .decode_external_target(input, cache.native_mut())
            .map_err(M::target_error)?;
        cache
            .advance_frontier(M::native_cache_len(cache.native())?)
            .map_err(M::error)?;
        let logits = if M::tensor_shape(&logits)?.len() == 3 {
            M::sequence_row(
                &logits,
                tokens.len() - 1,
                false,
                super::ExternalAssistantTensorPlacement::Target,
                context,
            )?
        } else {
            logits
        };
        let completion = M::submit_completion(std::iter::once(&logits))?;
        Ok(Some(Submission {
            output: M::into_logits(logits),
            completion,
        }))
    }

    fn submit_verification<'context>(
        &mut self,
        input_tokens: &[u32],
        cache: &mut Self::Cache,
        context: Self::Context<'context>,
    ) -> Result<Submission<Self::Verification, Self::Completion>, Self::Error>
    where
        Self: 'context,
    {
        let inputs = M::target_tokens(input_tokens, context)?;
        use crate::capture::SpeculativeCaptureMechanisms;
        if A::PREFIX_CAPTURE && M::Capture::partition_binding(&context).is_none() {
            let observed = self
                .assistant
                .observers
                .observes_tensor(EXTERNAL_ASSISTANT_VERIFICATION_LOGITS_OBSERVATION_PATH)
                || cache
                    .capture_paths()
                    .iter()
                    .any(|path| self.assistant.observers.observes_tensor(path));
            M::record_verification_inputs(cache.native_mut(), !observed && input_tokens.len() > 1)?;
        }
        let output = self.verify(&inputs, input_tokens.len(), cache, context)?;
        let completion = M::submit_completion(A::verification_tensors(
            &output.capture,
            &output.logits,
            &inputs,
        ))?;
        Ok(Submission {
            output: CausalVerification::new(output, inputs),
            completion,
        })
    }

    fn verification_logits<'a>(
        &self,
        output: &Self::Verification,
        index: usize,
        context: Self::Context<'a>,
    ) -> Result<Self::Logits, Self::Error>
    where
        Self: 'a,
    {
        Self::logits_row(&output.output().logits, index, context)
    }

    fn commit_verification<'context>(
        &mut self,
        output: Self::Verification,
        draft_state: Self::DraftState,
        cache: &mut Self::Cache,
        checkpoint: &Self::CacheCheckpoint,
        verified_inputs: usize,
        context: Self::Context<'context>,
    ) -> Result<SpeculativeCommit<Self::TargetState>, Self::Error>
    where
        Self: 'context,
    {
        let (verified, inputs) = output.into_parts();
        if !verified.publication.same(cache.publication())
            || !verified.predecessor.same(checkpoint.publication())
        {
            return Err(M::error(
                "verification belongs to a different target publication".into(),
            ));
        }
        let input_len = M::sequence_len(&inputs)?;
        A::validate_commit(&draft_state, checkpoint, verified_inputs, input_len)?;

        let (retained, replayed) = if verified_inputs == 0 {
            self.restore_checkpoint(cache, checkpoint, context)?;
            (None, 0)
        } else if verified_inputs == input_len {
            if A::PREFIX_CAPTURE {
                M::record_verification_inputs(cache.native_mut(), false)?;
            }
            (Some(verified), 0)
        } else if A::PREFIX_CAPTURE
            && M::retain_verification_prefix(
                cache.native_mut(),
                checkpoint.native(),
                i32::try_from(verified_inputs).map_err(|e| M::error(e.to_string()))?,
                context,
            )?
        {
            cache.restore_semantics(checkpoint);
            cache
                .advance_frontier(M::native_cache_len(cache.native())?)
                .map_err(M::error)?;
            (Some(verified), 0)
        } else {
            self.restore_checkpoint(cache, checkpoint, context)?;
            let prefix = M::token_prefix(&inputs, verified_inputs, context)?;
            (
                Some(self.verify(&prefix, verified_inputs, cache, context)?),
                verified_inputs,
            )
        };
        let state = A::committed_state(
            self.assistant,
            retained
                .as_ref()
                .map(|output| (&output.capture, verified_inputs - 1)),
            Some(draft_state),
            cache.frontier().map_err(M::error)?,
            &mut self.traffic,
            context,
        )?;
        Ok(SpeculativeCommit::new(
            ConditionedSeed {
                state,
                publication: cache.publication().clone(),
            },
            replayed,
        ))
    }
}
