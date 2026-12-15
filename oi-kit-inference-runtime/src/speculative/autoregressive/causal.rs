//! Single-model causal and refinement invocation through the shared transaction.
use super::*;

/// One ordinary model and one canonical cache, without assistant state.
/// Optional target refinement owns separate numerical state and randomness.
/// The common request table uses zero proposals; settled suffix append uses the
/// same checkpoint, exact completion and rollback contract.
pub struct CausalExecutor<'a, M: AutoregressiveMechanisms, R: TargetRefinement<M>> {
    model: &'a mut M::Model,
    refinement: R,
}

/// Numerical continuation for the lane that owns the canonical cache.
#[derive(Clone)]
pub struct CausalSeed<R> {
    refinement: R,
}
impl<R> CausalSeed<R> {
    /// Binds an existing canonical boundary without executing another prompt.
    pub fn new(refinement: R) -> Self {
        Self { refinement }
    }
}
impl<'a, M: AutoregressiveMechanisms, R: TargetRefinement<M>> CausalExecutor<'a, M, R> {
    /// Borrows the retained parameter owner without constructing another model.
    pub fn new(model: &'a mut M::Model, refinement: R) -> Self {
        Self { model, refinement }
    }
}

impl<M: AutoregressiveMechanisms, R: TargetRefinement<M>>
    oi_kit_inference_core::speculative::SpeculativeCacheFactory for CausalExecutor<'_, M, R>
{
    fn create_cache<'context>(
        &mut self,
        _: &(),
        context: Self::Context<'context>,
    ) -> Result<Self::Cache, Self::Error>
    where
        Self: 'context,
    {
        M::empty(self.model, AutoregressivePass::TargetPrefill, context)
    }
}
impl<M: AutoregressiveMechanisms, R: TargetRefinement<M>> SpeculativeExecutor
    for CausalExecutor<'_, M, R>
{
    type Input = AutoregressiveInput<M::Input, R::State>;
    type Cache = M::State;
    type TargetState = CausalSeed<R::State>;
    type DraftState = R::State;
    type CacheCheckpoint = M::Checkpoint;
    type Verification = CausalVerification<M::Output>;
    type Logits = M::Logits;
    type Context<'a>
        = M::Context<'a>
    where
        Self: 'a;
    type Completion = M::Completion;
    type Telemetry = ();
    type Error = M::Error;

    fn decoding_capabilities(&self) -> oi_kit_inference_core::decoding::DecodingCapabilities {
        let mut capabilities = self.refinement.capabilities(self.model);
        capabilities.speculation = false;
        capabilities.max_draft_tokens = None;
        capabilities.mode_changes = capabilities.diffusion;
        capabilities.with_completion_support(
            M::Completion::supports_cancellation(
                oi_kit_inference_core::CompletionCancellationMode::NativeCancel,
            ),
            M::Completion::supports_cancellation(
                oi_kit_inference_core::CompletionCancellationMode::QuarantineUntilComplete,
            ),
        )
    }
    fn refine_block<'a>(
        &mut self,
        cache: &Self::Cache,
        state: &mut Self::TargetState,
        logits: &M::Logits,
        committed: &[u32],
        policy: Option<oi_kit_inference_core::refinement::RefinementPolicy>,
        temperature: f32,
        context: M::Context<'a>,
    ) -> Result<Option<oi_kit_inference_core::speculative::RefinementProgress<M::Logits>>, M::Error>
    where
        Self: 'a,
    {
        self.refinement.advance(
            self.model,
            cache,
            &mut state.refinement,
            logits,
            committed,
            policy,
            temperature,
            context,
        )
    }
    fn max_proposals(&self) -> usize {
        0
    }
    fn logits_snapshot_estimate(&self, logits: &M::Logits) -> Option<SnapshotEstimate> {
        M::logits_snapshot_estimate(logits)
    }
    fn coordinate_speculative_step<'context>(
        &mut self,
        local: Vec<oi_kit_inference_core::SpeculativeScheduleState>,
        context: M::Context<'context>,
    ) -> Result<
        Vec<oi_kit_inference_core::SpeculativeScheduleState>,
        oi_kit_inference_core::BackendFailure,
    >
    where
        Self: 'context,
    {
        M::coordinate_speculative_step(local, context)
    }
    fn coordinate_decoding_control<'context>(
        &mut self,
        local: oi_kit_inference_core::decoding::DecodingCoordination,
        context: M::Context<'context>,
    ) -> Result<
        oi_kit_inference_core::decoding::DecodingCoordination,
        oi_kit_inference_core::BackendFailure,
    >
    where
        Self: 'context,
    {
        M::coordinate_decoding_control(local, context)
    }
    fn agree_text_preparation<'context>(
        &mut self,
        stage: oi_kit_inference_core::run_preparation::TextPreparationStage,
        status: oi_kit_inference_core::run_preparation::TextPreparationStatus,
        context: M::Context<'context>,
    ) -> Result<
        oi_kit_inference_core::run_preparation::TextPreparationOutcome,
        oi_kit_inference_core::BackendFailure,
    >
    where
        Self: 'context,
    {
        M::agree_text_preparation(stage, status, context)
    }
    fn prefill<'context>(
        &mut self,
        input: Self::Input,
        cache: &mut M::State,
        context: M::Context<'context>,
    ) -> Result<SpeculativePrefill<Self::TargetState, M::Logits>, M::Error>
    where
        Self: 'context,
    {
        let mut prompt = input.input;
        let fragments = M::prefix_spans(&mut prompt, context);
        let (logits, count, reused) = crate::speculative::prompt_cache::prefill_causal(
            prompt,
            fragments,
            cache,
            |span, cache| {
                let (output, count) = M::prefill(
                    self.model,
                    span,
                    cache,
                    AutoregressivePass::TargetPrefill,
                    context,
                )?;
                if count == 0 {
                    return Err(M::invalid("causal generation requires a nonempty prompt"));
                }
                Ok((M::logits(&output, count - 1, context)?, count))
            },
            |saved, cache| {
                *cache = M::restore(saved, context)?;
                Ok(())
            },
            |stage, status| M::agree_text_preparation(stage, status, context),
            M::invalid,
            |cache| Some(M::estimate_state(cache)?.retained_bytes),
            |cache| M::checkpoint(cache),
            M::logits_snapshot_estimate,
        )?;
        Ok(SpeculativePrefill::new(
            logits,
            CausalSeed {
                refinement: input.refinement,
            },
            count,
        )
        .with_cached_tokens(reused))
    }
    fn begin_proposal<'context>(
        &mut self,
        _cache: &Self::Cache,
        state: &Self::TargetState,
        _: u32,
        capacity: usize,
        _: M::Context<'context>,
    ) -> Result<Self::DraftState, M::Error>
    where
        Self: 'context,
    {
        if capacity != 0 {
            return Err(M::invalid("causal execution has no retained draft source"));
        }
        Ok(state.refinement.clone())
    }
    fn proposal_step<'context>(
        &mut self,
        _: &mut Self::DraftState,
        _: u32,
        _: M::Context<'context>,
    ) -> Result<oi_kit_inference_core::SpeculativeProposalStep<M::Logits>, M::Error>
    where
        Self: 'context,
    {
        Err(M::invalid("causal execution has no retained draft source"))
    }
    fn checkpoint(&self, cache: &M::State) -> Result<M::Checkpoint, M::Error> {
        M::checkpoint(cache)
    }
    fn restore_checkpoint<'context>(
        &mut self,
        cache: &mut M::State,
        saved: &M::Checkpoint,
        context: M::Context<'context>,
    ) -> Result<(), M::Error>
    where
        Self: 'context,
    {
        *cache = M::restore(saved, context)?;
        Ok(())
    }
    fn submit_verification<'context>(
        &mut self,
        tokens: &[u32],
        cache: &mut M::State,
        context: M::Context<'context>,
    ) -> Result<Submission<Self::Verification, M::Completion>, M::Error>
    where
        Self: 'context,
    {
        causal_verification::submit::<M>(self.model, tokens, cache, context)
    }
    fn verification_logits<'context>(
        &self,
        output: &Self::Verification,
        position: usize,
        context: M::Context<'context>,
    ) -> Result<M::Logits, M::Error>
    where
        Self: 'context,
    {
        causal_verification::logits::<M>(output, position, context)
    }

    fn commit_verification<'context>(
        &mut self,
        output: Self::Verification,
        refinement: Self::DraftState,
        _: &mut M::State,
        _: &M::Checkpoint,
        retained: usize,
        _: M::Context<'context>,
    ) -> Result<SpeculativeCommit<Self::TargetState>, M::Error>
    where
        Self: 'context,
    {
        // Every input in a causal append is already committed. There is no
        // speculative proposal suffix that can be rejected or replayed.
        if retained == 0 || retained != output.inputs.len() {
            return Err(M::invalid(
                "causal append must retain its complete committed suffix",
            ));
        }
        Ok(SpeculativeCommit::new(CausalSeed { refinement }, 0))
    }
    fn trim_parameter_conversions(
        &mut self,
    ) -> Result<
        oi_kit_inference_core::residency::ExecutionConversionRetentionTrimReport,
        oi_kit_inference_core::residency::ParameterConversionTrimError,
    > {
        Ok(
            oi_kit_inference_core::residency::ExecutionConversionRetentionTrimReport {
                target: M::trim_parameter_conversions(self.model)?,
                external_drafter: None,
            },
        )
    }
    fn parameter_conversion_retention(
        &self,
    ) -> Result<
        Option<oi_kit_inference_core::residency::ExecutionConversionRetentionReport>,
        oi_kit_inference_core::BackendFailure,
    > {
        Ok(Some(
            oi_kit_inference_core::residency::ExecutionConversionRetentionReport {
                target: M::parameter_conversion_retention(self.model)?,
                external_drafter: None,
            },
        ))
    }
    fn continuation_memory_observation(
        &self,
        cache: &M::State,
        state: &Self::TargetState,
        additional: u64,
    ) -> Result<
        Option<oi_kit_inference_core::speculative::SpeculativeContinuationObservation>,
        oi_kit_inference_core::BackendFailure,
    > {
        Ok(
            M::memory_observation(self.model, cache, additional)?.map(|target| {
                oi_kit_inference_core::speculative::SpeculativeContinuationObservation {
                    publication_backing: Vec::new(),
                    target,
                    draft: None,
                    embedded: None,
                    parameter_conversions: None,
                    seed_bytes: self
                        .refinement
                        .estimate(&state.refinement)
                        .map(|estimate| estimate.retained_bytes),
                }
            }),
        )
    }
    fn export_prefix<'a>(
        &self,
        cache: &Self::Cache,
        _state: &Self::TargetState,
        limit: u64,
        _context: Self::Context<'a>,
    ) -> Result<oi_kit_inference_core::speculative::SpeculativePrefix, Self::Error>
    where
        Self: 'a,
    {
        use oi_kit_inference_core::speculative::SpeculativePrefix;
        SpeculativePrefix::capture(
            M::estimate_state(cache).map(|s| s.retained_bytes),
            limit,
            || M::checkpoint(cache).map(Some),
        )
    }

    fn control_snapshot_estimate(
        &self,
        cache: &M::State,
        state: &Self::TargetState,
    ) -> Option<SnapshotEstimate> {
        let cache = M::estimate_state(cache)?;
        let numerical = self.refinement.estimate(&state.refinement)?;
        Some(SnapshotEstimate {
            retained_bytes: cache.retained_bytes.checked_add(numerical.retained_bytes)?,
            copy_bytes: cache.copy_bytes.checked_add(numerical.copy_bytes)?,
        })
    }
    fn control_snapshot<'context>(
        &self,
        cache: &M::State,
        state: &Self::TargetState,
        _: M::Context<'context>,
    ) -> Result<
        Option<(M::Checkpoint, Self::TargetState)>,
        oi_kit_inference_core::speculative::SpeculativeControlError,
    >
    where
        Self: 'context,
    {
        Ok(Some((
            M::checkpoint(cache)
                .map_err(oi_kit_inference_core::speculative::SpeculativeControlError::backend)?,
            state.clone(),
        )))
    }
    fn restore_control_snapshot<'context>(
        &mut self,
        cache: &mut M::State,
        saved: &M::Checkpoint,
        state: &Self::TargetState,
        context: M::Context<'context>,
    ) -> Result<
        Option<Self::TargetState>,
        oi_kit_inference_core::speculative::SpeculativeControlError,
    >
    where
        Self: 'context,
    {
        self.restore_checkpoint(cache, saved, context)
            .map_err(oi_kit_inference_core::speculative::SpeculativeControlError::backend)?;
        Ok(Some(state.clone()))
    }
}
