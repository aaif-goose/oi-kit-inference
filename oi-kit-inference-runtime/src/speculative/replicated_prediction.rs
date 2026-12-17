//! Shared orchestration for a typed replicated target and its paired prediction equations.

use std::marker::PhantomData;

use oi_kit_inference_core::speculative::{
    GenerationExecutorTypes, SpeculativeActivationPhase, SpeculativeControlError,
};

use crate::inspection::SpeculativeActivationObserver;

use super::{
    validate_prediction_output, EmbeddedPredictionCache, EmbeddedPredictionCacheError,
    EmbeddedPredictionDraftCache, EmbeddedPredictionObservers, EmbeddedPredictionOutput,
    EmbeddedPredictionStrategy, PredictionTargetLifecycle, ReplicatedPredictionInput,
    ReplicatedPredictionNative, SpeculativeTensorMechanisms,
};

mod observation;

/// Portable embedded strategy over one typed replicated session and paired extension.
pub struct ReplicatedMaterializedPredictionStrategy<'a, A, B, S, SM, D, P, I, N, M>
where
    B: oi_kit_inference_core::SubmissionBackend<
        Executor = <<B as oi_kit_inference_nn::NeuralBackend>::Tensor as oi_kit_inference_nn::Tensor>::Context,
    >,
    SM: crate::ReplicatedTextSessionMechanisms<A, B, State = S>,
    S: crate::RuntimeState<B>,
    A: crate::LayeredArchitecture<B, S>,
    D: crate::ReplicatedTextExecutionStrategy<A, B, S, SM::ResidentPolicy, SM::BoundedPolicy>,
    A::Error: std::error::Error + Send + Sync + 'static,
    SM::PolicyError: std::error::Error + Send + Sync + 'static,
    SM::Error: std::error::Error + Send + Sync + 'static,
    P: super::MaterializedPredictionExecutor<A, B, N>,
    N: super::PredictionExtensionMaterializer<B>,
    B: oi_kit_inference_nn::BlockwiseAttentionBackend
        + oi_kit_inference_nn::DistributedNeuralBackend
        + oi_kit_inference_nn::TensorParallelGroupedNeuralBackend
        + oi_kit_inference_nn::HyperNeuralBackend,
    M: SpeculativeTensorMechanisms<Tensor = B::Tensor>,
{
    session: &'a mut crate::ReplicatedTextSession<A, B, SM, D>,
    extension: &'a mut P,
    selected: &'a crate::SelectedSpeculativeRealization,
    input: I,
    cache_context: &'a <B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    _native: PhantomData<fn() -> (S, N, M)>,
}

impl<'a, A, B, S, SM, D, P, I, N, M>
    ReplicatedMaterializedPredictionStrategy<'a, A, B, S, SM, D, P, I, N, M>
where
    B: oi_kit_inference_core::SubmissionBackend<
            Executor = <<B as oi_kit_inference_nn::NeuralBackend>::Tensor as oi_kit_inference_nn::Tensor>::Context,
        > + oi_kit_inference_nn::BlockwiseAttentionBackend
        + oi_kit_inference_nn::DistributedNeuralBackend
        + oi_kit_inference_nn::TensorParallelGroupedNeuralBackend
        + oi_kit_inference_nn::HyperNeuralBackend,
    SM: crate::ReplicatedTextSessionMechanisms<A, B, State = S>,
    S: crate::RuntimeState<B>,
    A: crate::LayeredArchitecture<B, S>,
    D: crate::ReplicatedTextExecutionStrategy<A, B, S, SM::ResidentPolicy, SM::BoundedPolicy>,
    A::Error: std::error::Error + Send + Sync + 'static,
    SM::PolicyError: std::error::Error + Send + Sync + 'static,
    SM::Error: std::error::Error + Send + Sync + 'static,
    P: super::MaterializedPredictionExecutor<A, B, N>,
    N: super::PredictionExtensionMaterializer<B>,
    M: SpeculativeTensorMechanisms<Tensor = B::Tensor>,
{
    /// Completes the statically checked pairing before any executor erasure.
    pub fn new(
        session: &'a mut crate::ReplicatedTextSession<A, B, SM, D>,
        extension: &'a mut P,
        selected: &'a crate::SelectedSpeculativeRealization,
        input: I,
        cache_context: &'a <B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Self {
        Self {
            session,
            extension,
            selected,
            input,
            cache_context,
            _native: PhantomData,
        }
    }

    /// Keeps one auxiliary invocation in the ordinary session transaction. The
    /// unobserved path retains its existing execution and validation behavior.
    fn prediction_phase<R>(
        session: &mut crate::ReplicatedTextSession<A, B, SM, D>,
        extension: &mut P,
        lane: &mut P::LaneState,
        pass: crate::ExpertPass,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        observer: Option<&mut dyn crate::ActivationObserver<B::Tensor, A::Error>>,
        execute: impl FnOnce(
            &mut P,
            &mut ReplicatedPredictionInvoker<'_, A, B, S, SM, D, N, M>,
            &mut P::LaneState,
            Option<&mut dyn crate::ActivationObserver<B::Tensor, A::Error>>,
        ) -> Result<R, M::Error>,
        complete: impl FnOnce(&P, &mut P::LaneState, &R) -> Result<(), oi_kit_inference_core::BackendFailure>,
    ) -> Result<R, M::Error>
    where
        N: ReplicatedPredictionNative<B, S, M>,
    {
        N::validate(|| {
            let Some(observer) = observer else {
                return execute(
                    extension,
                    &mut ReplicatedPredictionInvoker {
                        session,
                        context,
                        _native: PhantomData,
                    },
                    lane,
                    None,
                );
            };
            session.with_prediction_observation(
                pass,
                context,
                observer,
                &mut (&mut *extension, lane),
                |session, (extension, lane), observer| {
                    execute(
                        extension,
                        &mut ReplicatedPredictionInvoker {
                            session,
                            context,
                            _native: PhantomData,
                        },
                        lane,
                        Some(observer),
                    )
                },
                |_, (extension, lane), output| {
                    complete(extension, lane, output).map_err(N::session_failure)
                },
                N::target_failure,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_prediction_rows(
        session: &mut crate::ReplicatedTextSession<A, B, SM, D>,
        extension: &mut P,
        capture: &B::Tensor,
        hidden: &B::Tensor,
        tokens: &B::Tensor,
        lane: &mut P::LaneState,
        sequence: usize,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        observer: Option<&mut dyn SpeculativeActivationObserver<B::Tensor, M::Error>>,
    ) -> Result<(), M::Error>
    where
        A: crate::LayeredArchitecture<B, S, Error = oi_kit_inference_nn::Error>,
        N: ReplicatedPredictionNative<B, S, M>,
    {
        observation::neural(
            observer,
            SpeculativeActivationPhase::PredictionPrefill,
            sequence,
            N::target_failure,
            |observer| {
                Self::prediction_phase(
                    session,
                    extension,
                    lane,
                    crate::ExpertPass::Prefill,
                    context,
                    observer,
                    |extension, invoker, lane, observer| {
                        extension.prefill_observed::<S, _>(
                            invoker, capture, hidden, tokens, lane, observer,
                        )
                    },
                    |extension, lane, _| extension.complete_state(lane, &[], context),
                )
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_prediction_span(
        &mut self,
        input: I::Input,
        cache: &mut EmbeddedPredictionCache<S, P::LaneState>,
        context: M::Context<'_>,
        observers: &mut EmbeddedPredictionObservers<B::Tensor, M::Logits, M::Error>,
        full_identity: Option<&crate::PreparedInputCacheIdentity>,
        tail: &mut Option<B::Tensor>,
        retain_tail: bool,
    ) -> Result<(EmbeddedPredictionOutput<B::Tensor>, usize), M::Error>
    where
        A: crate::LayeredArchitecture<B, S, Error = oi_kit_inference_nn::Error>,
        N: ReplicatedPredictionNative<B, S, M>,
        I: ReplicatedPredictionInput<A, B, S, M::Error>,
    {
        let tensor_context = N::target_context(context);
        let Self {
            session,
            extension,
            selected,
            input: lowerer,
            ..
        } = self;
        let maximum_chunk_tokens = extension
            .maximum_prefill_chunk_tokens(selected)
            .unwrap_or(usize::MAX);
        let mut last = None;

        let mut total_tokens = 0usize;
        lowerer.with_prefill_chunks(
            input,
            maximum_chunk_tokens,
            tensor_context,
            |prepared, tokens, identity| {
                let sequence = M::sequence_len(&tokens)?;
                cache
                    .bind_prepared_input(full_identity.or(identity))
                    .map_err(N::session_error)?;
                let mut lane = cache.take_target().ok_or_else(|| {
                    N::session_error(EmbeddedPredictionCacheError::TargetStateActive)
                })?;
                let result = session.with_prediction_target_state_using(
                    &mut lane,
                    tensor_context,
                    |session| {
                        observation::neural(
                            observers.internal(),
                            SpeculativeActivationPhase::TargetPrefill,
                            sequence,
                            N::target_failure,
                            |observer| {
                                N::validate(|| {
                                    let (logits, capture, forward) = match observer {
                                        Some(observer) => session
                                            .prefill_input_prediction_target_observed(
                                                prepared,
                                                tensor_context,
                                                observer,
                                            ),
                                        None => session.prefill_input_prediction_target(
                                            prepared,
                                            tensor_context,
                                        ),
                                    }
                                    .map_err(N::target_failure)?;
                                    Ok((
                                        EmbeddedPredictionOutput::new(logits, capture, tokens),
                                        forward,
                                    ))
                                })
                            },
                        )
                    },
                    N::target_failure,
                    N::session_failure,
                );
                cache.restore_target(lane);
                let (mut output, forward) = result?;
                let lane = cache
                    .lane_identity(selected, N::TargetState::position)
                    .map_err(N::session_error)?;
                extension
                    .validate_capture(selected, &lane, N::shape(output.capture()))
                    .map_err(N::session_error)?;
                cache
                    .retain_capture_generation(N::TargetState::position)
                    .map_err(N::session_error)?;
                output.capture = observers.target_capture(output.capture())?;
                extension
                    .validate_capture(selected, &lane, N::shape(output.capture()))
                    .map_err(N::session_error)?;
                validate_prediction_output::<M>(&output, Some(sequence))?;
                if sequence == 0 {
                    return Err(M::empty_prediction_input());
                }
                // Sequential prediction pairs hidden[t] with original token[t + 1].
                // Keep only the previous chunk's final row to bridge that shifted pair.
                if let Some(previous) = tail.take() {
                    let first = M::token_range(output.tokens(), 0, 1, context)?;
                    Self::prefill_prediction_rows(
                        session,
                        extension,
                        &previous,
                        &previous,
                        &first,
                        cache.prediction_mut(),
                        1,
                        tensor_context,
                        observers.internal(),
                    )?;
                }
                let prediction_sequence = extension.prefill_sequence_len(sequence);
                if prediction_sequence != 0 {
                    let hidden = M::tensor_prefix(output.capture(), sequence - 1, context)?;
                    let next = M::token_range(output.tokens(), 1, sequence, context)?;
                    Self::prefill_prediction_rows(
                        session,
                        extension,
                        output.capture(),
                        &hidden,
                        &next,
                        cache.prediction_mut(),
                        prediction_sequence,
                        tensor_context,
                        observers.internal(),
                    )?;
                }
                if (maximum_chunk_tokens != usize::MAX || retain_tail)
                    && extension.prefill_sequence_len(sequence) < sequence
                {
                    *tail = Some(M::tensor_row(output.capture(), sequence - 1, context)?);
                }
                total_tokens = total_tokens
                    .checked_add(sequence)
                    .ok_or_else(|| N::session_error("prediction prefill token count overflow"))?;
                last = Some(output);
                Ok(forward)
            },
        )?;
        Ok((last.ok_or_else(M::empty_prediction_input)?, total_tokens))
    }

    /// Realizes one typed target/prediction lane before final executor erasure.
    pub fn new_cache(&mut self) -> Result<EmbeddedPredictionCache<S, P::LaneState>, M::Error>
    where
        N: ReplicatedPredictionNative<B, S, M>,
    {
        let state = self
            .session
            .prepare_prediction_target_state(self.cache_context)
            .map_err(N::target_failure)?;
        Ok(EmbeddedPredictionCache::new(
            state,
            self.extension.new_state(),
        ))
    }
}

struct ReplicatedPredictionInvoker<'a, A, B, S, SM, D, N, M>
where
    B: oi_kit_inference_core::SubmissionBackend<
        Executor = <<B as oi_kit_inference_nn::NeuralBackend>::Tensor as oi_kit_inference_nn::Tensor>::Context,
    >,
    SM: crate::ReplicatedTextSessionMechanisms<A, B, State = S>,
    S: crate::RuntimeState<B>,
    A: crate::LayeredArchitecture<B, S>,
    D: crate::ReplicatedTextExecutionStrategy<A, B, S, SM::ResidentPolicy, SM::BoundedPolicy>,
    A::Error: std::error::Error + Send + Sync + 'static,
    SM::PolicyError: std::error::Error + Send + Sync + 'static,
    SM::Error: std::error::Error + Send + Sync + 'static,
    M: SpeculativeTensorMechanisms<Tensor = B::Tensor>,
{
    session: &'a mut crate::ReplicatedTextSession<A, B, SM, D>,
    context: &'a <B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    _native: PhantomData<fn() -> (N, M)>,
}

impl<A, B, S, SM, D, N, M> super::PredictionOperationInvoker<A, B, S>
    for ReplicatedPredictionInvoker<'_, A, B, S, SM, D, N, M>
where
    B: oi_kit_inference_core::SubmissionBackend<
            Executor = <<B as oi_kit_inference_nn::NeuralBackend>::Tensor as oi_kit_inference_nn::Tensor>::Context,
        > + oi_kit_inference_nn::BlockwiseAttentionBackend
        + oi_kit_inference_nn::DistributedNeuralBackend
        + oi_kit_inference_nn::TensorParallelGroupedNeuralBackend
        + oi_kit_inference_nn::HyperNeuralBackend,
    SM: crate::ReplicatedTextSessionMechanisms<A, B, State = S>,
    S: crate::RuntimeState<B>,
    A: crate::LayeredArchitecture<B, S>,
    D: crate::ReplicatedTextExecutionStrategy<A, B, S, SM::ResidentPolicy, SM::BoundedPolicy>,
    A::Error: std::error::Error + Send + Sync + 'static,
    SM::PolicyError: std::error::Error + Send + Sync + 'static,
    SM::Error: std::error::Error + Send + Sync + 'static,
    M: SpeculativeTensorMechanisms<Tensor = B::Tensor>,
    N: ReplicatedPredictionNative<B, S, M>,
{
    type Error = M::Error;

    fn invoke<O>(&mut self, operation: O) -> Result<O::Output, Self::Error>
    where
        O: crate::PredictionTargetOperation<A, B, S>,
    {
        self.session
            .apply_prediction_target_operation(operation, self.context)
            .map_err(N::target_failure)
    }

    fn invalid(message: String) -> Self::Error {
        N::session_error(message)
    }
}

impl<A, B, S, SM, D, P, I, N, M> EmbeddedPredictionStrategy<M>
    for ReplicatedMaterializedPredictionStrategy<'_, A, B, S, SM, D, P, I, N, M>
where
    B: oi_kit_inference_core::SubmissionBackend<
            Executor = <<B as oi_kit_inference_nn::NeuralBackend>::Tensor as oi_kit_inference_nn::Tensor>::Context,
        > + oi_kit_inference_nn::BlockwiseAttentionBackend
        + oi_kit_inference_nn::DistributedNeuralBackend
        + oi_kit_inference_nn::TensorParallelGroupedNeuralBackend
        + oi_kit_inference_nn::HyperNeuralBackend,
    SM: crate::ReplicatedTextSessionMechanisms<A, B, State = S>,
    S: crate::RuntimeState<B> + 'static,
    A: crate::LayeredArchitecture<B, S, Error = oi_kit_inference_nn::Error>,
    D: crate::ReplicatedTextExecutionStrategy<A, B, S, SM::ResidentPolicy, SM::BoundedPolicy>,
    A::Error: std::error::Error + Send + Sync + 'static,
    SM::PolicyError: std::error::Error + Send + Sync + 'static,
    SM::Error: std::error::Error + Send + Sync + 'static,
    P: super::MaterializedPredictionExecutor<A, B, N>,
    N: super::PredictionExtensionMaterializer<B> + ReplicatedPredictionNative<B, S, M>,
    I: ReplicatedPredictionInput<A, B, S, M::Error>,
    M: SpeculativeTensorMechanisms<Tensor = B::Tensor>,
{
    type Input = I::Input;
    type TargetCache = EmbeddedPredictionCache<S, P::LaneState>;
    type PredictionCache = EmbeddedPredictionDraftCache<P::LaneState>;

    /// Releases optional conversions; caller must establish a settled boundary.
    fn trim_parameter_conversions(
        &mut self,
    ) -> Result<
        oi_kit_inference_core::residency::ExecutionConversionRetentionTrimReport,
        oi_kit_inference_core::residency::ParameterConversionTrimError,
    > {
        self.session.trim_parameter_conversions().map(|target| {
            oi_kit_inference_core::residency::ExecutionConversionRetentionTrimReport {
                target,
                external_drafter: None,
            }
        })
    }

    fn parameter_conversion_retention(
        &self,
    ) -> Result<
        Option<oi_kit_inference_core::residency::ExecutionConversionRetentionReport>,
        oi_kit_inference_core::BackendFailure,
    > {
        self.session
            .parameter_conversion_retention()
            .map(|target| {
                Some(oi_kit_inference_core::residency::ExecutionConversionRetentionReport {
                    target,
                    external_drafter: None,
                })
            })
            .map_err(oi_kit_inference_core::BackendFailure::from)
    }

    fn continuation_memory_observation(
        &self,
        cache: &Self::TargetCache,
        additional: u64,
    ) -> Result<
        Option<oi_kit_inference_core::speculative::SpeculativeContinuationObservation>,
        oi_kit_inference_core::BackendFailure,
    > {
        let Some(target) = cache.target() else {
            return Ok(None);
        };
        let Some(parameters) = self
            .session
            .parameter_memory_observation()
            .map_err(oi_kit_inference_core::BackendFailure::from)?
        else {
            return Ok(None);
        };
        let Some(prediction) = self
            .extension
            .memory_observation(cache.prediction(), additional)
        else {
            return Ok(None);
        };
        let (current_state_bytes, peak_state_bytes) =
            N::TargetState::memory_bounds(target, additional);
        Ok(Some(
            oi_kit_inference_core::speculative::SpeculativeContinuationObservation {
                publication_backing: Vec::new(),
                target: oi_kit_inference_core::speculative::SpeculativeModelMemoryObservation {
                    parameter_conversions: parameters.parameter_conversions.clone(),
                    current_positions: N::TargetState::position(target)?,
                    current_state_bytes,
                    peak_state_bytes,
                    parameters: parameters.parameters,
                    available: parameters.available,
                    allocator_cache_limit: parameters.allocator_cache_limit,
                },
                draft: None,
                embedded: Some(oi_kit_inference_core::speculative::EmbeddedContinuationObservation {
                    prediction,
                    retained_feature_bytes: None,
                }),
                parameter_conversions: parameters.parameter_conversions,
                seed_bytes: None,
            },
        ))
    }

    fn control_target_estimate(
        &self,
        cache: &Self::TargetCache,
    ) -> Option<oi_kit_inference_core::execution_control::SnapshotEstimate> {
        cache.snapshot_estimate(
            N::TargetState::estimate(cache.target()?),
            self.extension.snapshot_estimate(cache.prediction()),
        )
    }

    fn control_prediction_estimate(
        &self,
        cache: &Self::PredictionCache,
    ) -> Option<oi_kit_inference_core::execution_control::SnapshotEstimate> {
        cache.snapshot_estimate(self.extension.snapshot_estimate(cache.prediction()))
    }

    fn export_prefix<'a>(
        &self,
        cache: &Self::TargetCache,
        capture: &M::Tensor,
        limit: u64,
        context: M::Context<'a>,
    ) -> Result<oi_kit_inference_core::speculative::SpeculativePrefix, M::Error> {
        use oi_kit_inference_core::speculative::SpeculativePrefix;
        if !I::supports_prefix_restore() {
            return Ok(SpeculativePrefix::Unavailable);
        }
        // Only shifted prediction needs the last target row to bridge the suffix.
        let tail = (self.extension.prefill_sequence_len(1) == 0).then_some(capture);
        let bytes = self.control_target_estimate(cache).and_then(|estimate| {
            let row = match tail {
                Some(tensor) => M::control_tensor_estimate(tensor)?.retained_bytes,
                None => 0,
            };
            estimate.retained_bytes.checked_add(row)
        });
        SpeculativePrefix::capture(bytes, limit, || {
            let Some(copy) = self.control_target_snapshot(cache, context).map_err(N::session_error)?
            else {
                return Ok(None);
            };
            let row = if let Some(tensor) = tail {
                let Some(row) = M::control_tensor_snapshot(tensor, context).map_err(N::session_error)?
                else {
                    return Ok(None);
                };
                Some(row)
            } else {
                None
            };
            Ok(Some((copy, row)))
        })
    }

    fn control_target_snapshot<'a>(
        &self,
        cache: &Self::TargetCache,
        context: M::Context<'a>,
    ) -> Result<Option<Self::TargetCache>, SpeculativeControlError> {
        let Some(target) = cache.target() else {
            return Ok(None);
        };
        let context = N::target_context(context);
        let Some(target) =
            N::TargetState::snapshot(target, context).map_err(SpeculativeControlError::backend)?
        else {
            return Ok(None);
        };
        let Some(prediction) = self
            .extension
            .snapshot(cache.prediction(), context)
            .map_err(SpeculativeControlError::Backend)?
        else {
            return Ok(None);
        };
        Ok(Some(cache.with_snapshot_storage(target, prediction)))
    }

    fn control_prediction_snapshot<'a>(
        &self,
        cache: &Self::PredictionCache,
        context: M::Context<'a>,
    ) -> Result<Option<Self::PredictionCache>, SpeculativeControlError> {
        let Some(prediction) = self
            .extension
            .snapshot(cache.prediction(), N::target_context(context))
            .map_err(SpeculativeControlError::Backend)?
        else {
            return Ok(None);
        };
        Ok(Some(cache.with_snapshot_storage(prediction)))
    }

    fn supports_internal_observations(&self) -> bool {
        self.extension.activation_execution(self.selected).is_some()
    }

    fn proposal_capacity(&self) -> usize {
        self.selected
            .requirements()
            .strategy()
            .proposal_capacity()
            .get()
    }

    fn checkpoint_target(cache: &Self::TargetCache) -> Result<Self::TargetCache, M::Error> {
        cache
            .checkpoint(N::TargetState::checkpoint)
            .map_err(|error| N::session_failure(oi_kit_inference_core::BackendFailure::from_error(error)))
    }

    fn prefill_with_prediction<'a>(
        &mut self,
        input: Self::Input,
        cache: &mut Self::TargetCache,
        context: M::Context<'a>,
        observers: &mut EmbeddedPredictionObservers<B::Tensor, M::Logits, M::Error>,
    ) -> Result<(EmbeddedPredictionOutput<B::Tensor>, usize), M::Error> {
        self.prefill_prediction_span(input, cache, context, observers, None, &mut None, false)
    }

    fn prefill_with_prefix<'a>(
        &mut self,
        mut input: Self::Input,
        cache: &mut Self::TargetCache,
        context: M::Context<'a>,
        observers: &mut EmbeddedPredictionObservers<B::Tensor, M::Logits, M::Error>,
    ) -> Result<(EmbeddedPredictionOutput<B::Tensor>, usize, usize), M::Error> {
        use crate::capture::SpeculativeCaptureMechanisms;
        let spans = (!observers.is_observed())
            .then(|| I::prefix_spans(&mut input))
            .flatten()
            .filter(|(span, _)| span.coordinated() || M::Capture::partition_binding(&context).is_none());
        let mut tail = None;
        let Some((mut spans, identity)) = spans else {
            let (output, count) = self.prefill_prediction_span(
                input, cache, context, observers, None, &mut tail, false,
            )?;
            return Ok((output, count, 0));
        };
        cache
            .bind_prepared_input(Some(&identity))
            .map_err(N::session_error)?;
        if let Some((_, positions)) = &spans.exact {
            if let Some(saved) = spans.saved.as_ref().and_then(|s| s.upgrade()) {
                if let Some((snapshot, output)) =
                    saved.downcast_ref::<(Self::TargetCache, EmbeddedPredictionOutput<B::Tensor>)>()
                {
                    if let Some(copy) = self
                        .control_target_snapshot(snapshot, context)
                        .map_err(N::session_error)?
                    {
                        cache.restore_prefix(copy);
                        return Ok((output.clone(), 0, *positions));
                    }
                }
            }
            let (output, count) = self.prefill_prediction_span(
                input,
                cache,
                context,
                observers,
                Some(&identity),
                &mut tail,
                false,
            )?;
            // Prediction has already consumed the prompt. Only its final row
            // seeds the first proposal. Copy views to release the full backing.
            let sequence = validate_prediction_output::<M>(&output, None)?;
            let row = sequence
                .checked_sub(1)
                .ok_or_else(M::empty_prediction_input)?;
            let last = [
                M::tensor_row(output.logits(), row, context)?,
                M::tensor_row(output.capture(), row, context)?,
                M::token_range(output.tokens(), row, sequence, context)?,
            ];
            let estimate = self.control_target_estimate(cache).and_then(|e| {
                last.iter().try_fold(e.retained_bytes, |bytes, t| {
                    bytes.checked_add(M::control_tensor_estimate(t)?.retained_bytes)
                })
            });
            spans.publish_optional(estimate, || {
                let Some(snapshot) = self
                    .control_target_snapshot(cache, context)
                    .map_err(N::session_error)?
                else {
                    return Ok(None);
                };
                let copy =
                    |tensor| M::control_tensor_snapshot(tensor, context).map_err(N::session_error);
                let Some(logits) = copy(&last[0])? else {
                    return Ok(None);
                };
                let Some(capture) = copy(&last[1])? else {
                    return Ok(None);
                };
                let Some(tokens) = copy(&last[2])? else {
                    return Ok(None);
                };
                Ok::<_, M::Error>(Some((
                    snapshot,
                    EmbeddedPredictionOutput::new(logits, capture, tokens),
                )))
            })?;
            return Ok((output, count, 0));
        }
        if spans.saved.is_some() {
            let copy = spans.restore(
                |(snapshot, previous): &(Self::TargetCache, Option<B::Tensor>)| {
                    Ok(self.control_target_snapshot(snapshot, context)
                        .map_err(N::session_error)?
                        .map(|copy| (copy, previous.clone())))
                },
                |stage, status| M::agree_text_preparation(stage, status, context),
                M::observation_error,
            )?;
            let Some((copy, previous)) = copy else {
                let (output, count) = self.prefill_prediction_span(
                    input, cache, context, observers, None, &mut tail, false,
                )?;
                return Ok((output, count, 0));
            };
            cache.restore_prefix(copy);
            tail = previous;
        }
        let mut evaluated = 0;
        if let Some(prefix) = spans.prefix.take() {
            let (output,count) = self
                .prefill_prediction_span(
                    prefix,
                    cache,
                    context,
                    observers,
                    Some(&identity),
                    &mut tail,
                    true,
                )?;
            evaluated = count;
            let estimate = self.control_target_estimate(cache).and_then(|e| {
                e.retained_bytes.checked_add(match &tail {
                    Some(tensor) => M::control_tensor_estimate(tensor)?.retained_bytes,
                    None => 0,
                })
            });
            spans.publish_optional(estimate, || {
                let Some(snapshot) = self
                    .control_target_snapshot(cache, context)
                    .map_err(N::session_error)?
                else {
                    return Ok(None);
                };
                let previous = if let Some(tensor) = &tail {
                    let Some(copy) =
                        M::control_tensor_snapshot(tensor, context).map_err(N::session_error)?
                    else {
                        return Ok(None);
                    };
                    Some(copy)
                } else {
                    None
                };
                Ok::<_, M::Error>(Some((snapshot, previous)))
            })?;
            if spans.suffix.is_none() { return Ok((output, count, spans.offset)); }
        }
        let (output, count) = self.prefill_prediction_span(
            spans.suffix.expect("submitted suffix"),
            cache,
            context,
            observers,
            Some(&identity),
            &mut tail,
            false,
        )?;
        Ok((output, evaluated + count, spans.offset))
    }

    fn verify_target<'a>(
        &mut self,
        tokens: &B::Tensor,
        cache: &mut Self::TargetCache,
        context: M::Context<'a>,
        observer: Option<&mut dyn SpeculativeActivationObserver<B::Tensor, M::Error>>,
        phase: SpeculativeActivationPhase,
    ) -> Result<EmbeddedPredictionOutput<B::Tensor>, M::Error> {
        let sequence = M::sequence_len(tokens)?;
        let tensor_context = N::target_context(context);
        let retained = tokens.clone();
        let Self {
            session,
            extension,
            selected,
            input: lowerer,
            ..
        } = self;
        lowerer.with_decode(tokens, tensor_context, |prepared| {
            let mut lane = cache
                .take_target()
                .ok_or_else(|| N::session_error(EmbeddedPredictionCacheError::TargetStateActive))?;
            let result = session.with_prediction_target_state_using(
                &mut lane,
                tensor_context,
                |session| {
                    observation::neural(observer, phase, sequence, N::target_failure, |observer| {
                        N::validate(|| {
                            let (logits, capture) = match observer {
                                Some(observer) => session.decode_input_prediction_target_observed(
                                    prepared, tensor_context, observer,
                                ),
                                None => session.decode_input_prediction_target(prepared, tensor_context),
                            }.map_err(N::target_failure)?;
                            Ok(EmbeddedPredictionOutput::new(logits, capture, retained))
                        })
                    })
                },
                N::target_failure,
                N::session_failure,
            );
            cache.restore_target(lane);
            let output = result?;
            let lane = cache
                .lane_identity(selected, N::TargetState::position)
                .map_err(N::session_error)?;
            extension
                .validate_capture(selected, &lane, N::shape(output.capture()))
                .map_err(N::session_error)?;
            cache
                .retain_capture_generation(N::TargetState::position)
                .map_err(N::session_error)?;
            Ok(output)
        })
    }

    fn prediction_cache(&self, cache: &Self::TargetCache) -> Self::PredictionCache {
        cache.prediction_fork()
    }

    fn commit_prediction_cache(
        &self,
        cache: &mut Self::TargetCache,
        prediction: &Self::PredictionCache,
    ) -> Result<(), M::Error> {
        cache.commit_prediction(prediction);
        Ok(())
    }

    fn restore_target_checkpoint<'a>(
        cache: &mut Self::TargetCache,
        checkpoint: &Self::TargetCache,
        context: M::Context<'a>,
    ) -> Result<(), M::Error> {
        cache
            .restore(checkpoint, |state, previous| {
                N::TargetState::restore(state, previous, N::target_context(context))
                    .map_err(N::session_failure)
            })
            .map_err(N::session_error)
    }

    fn sequential_logits<'a>(
        &mut self,
        capture: &B::Tensor,
        last_token: u32,
        depth: usize,
        cache: &mut Self::PredictionCache,
        context: M::Context<'a>,
        observer: Option<&mut dyn SpeculativeActivationObserver<B::Tensor, M::Error>>,
    ) -> Result<(M::Logits, B::Tensor), M::Error> {
        let tensor_context = N::target_context(context);
        let token = N::token(last_token, tensor_context)?;
        observation::neural(
            observer,
            SpeculativeActivationPhase::Proposal {
                depth: self.extension.proposal_unit(depth),
            },
            1,
            N::target_failure,
            |observer| {
                Self::prediction_phase(
                    self.session,
                    self.extension,
                    cache.prediction_mut(),
                    crate::ExpertPass::Decode,
                    tensor_context,
                    observer,
                    |extension, invoker, lane, observer| {
                        let observed = observer.is_some();
                        let (logits, hidden) = extension.logits_observed::<S, _>(
                            invoker, capture, &token, depth, lane, observer,
                        )?;
                        let row = M::logits_row(&logits, 0, context)?;
                        Ok((row, hidden, observed.then_some(logits)))
                    },
                    |extension, lane, (_, hidden, logits)| {
                        let logits = logits.as_ref().expect("observed output retains its logits");
                        extension.complete_state(lane, &[logits, hidden], tensor_context)
                    },
                )
                .map(|(row, hidden, _)| (row, hidden))
            },
        )
    }

    fn fused_logits<'a>(
        &mut self,
        capture: &B::Tensor,
        last_token: u32,
        capacity: usize,
        cache: &mut Self::PredictionCache,
        context: M::Context<'a>,
        observer: Option<&mut dyn SpeculativeActivationObserver<B::Tensor, M::Error>>,
    ) -> Result<Option<B::Tensor>, M::Error> {
        let lane = cache
            .lane_identity(self.selected)
            .map_err(N::session_error)?;
        self.extension
            .validate_capture(self.selected, &lane, N::shape(capture))
            .map_err(N::session_error)?;
        if self.selected.requirements().strategy().class()
            == crate::SpeculativeStrategyClass::EmbeddedSequential
        {
            // Sequential proposals still validate the retained lane and capture
            // above; no fused invocation exists to instrument for this strategy.
            return Ok(None);
        }
        let tensor_context = N::target_context(context);
        let token = N::token(last_token, tensor_context)?;
        if observer.is_some() {
            // Retain all temporary proposal cache members through the same
            // completion/commit protocol as sequential prediction phases. The
            // persistent accepted-context lane is never modified by proposals.
            let mut proposal = cache.prediction().clone();
            return observation::neural(
                observer,
                SpeculativeActivationPhase::FusedProposal,
                capacity,
                N::target_failure,
                |observer| {
                    Self::prediction_phase(
                        self.session,
                        self.extension,
                        &mut proposal,
                        crate::ExpertPass::Decode,
                        tensor_context,
                        observer,
                        |extension, invoker, lane, observer| {
                            extension.fused_logits_observed::<S, _>(
                                invoker, &token, capacity, lane, observer,
                            )
                        },
                        |extension, lane, logits| match logits {
                            Some(logits) => {
                                extension.complete_state(lane, &[logits], tensor_context)
                            }
                            None => extension.complete_state(lane, &[], tensor_context),
                        },
                    )
                },
            );
        }
        N::validate(|| {
            self.extension.fused_logits::<S, _>(
                &mut ReplicatedPredictionInvoker::<A, B, S, SM, D, N, M> {
                    session: self.session,
                    context: tensor_context,
                    _native: PhantomData,
                },
                &token,
                capacity,
                cache.prediction(),
            )
        })
    }

    fn fused_proposal_row<'a>(
        &mut self,
        scores: &B::Tensor,
        row: usize,
        last_token: u32,
        cache: &mut Self::PredictionCache,
        context: M::Context<'a>,
        observer: Option<&mut dyn SpeculativeActivationObserver<B::Tensor, M::Error>>,
    ) -> Result<M::Logits, M::Error> {
        let tensor_context = N::target_context(context);
        let token = N::token(last_token, tensor_context)?;
        let raw = M::tensor_row(scores, row, context)?;
        let conditioned = observation::neural(
            observer,
            SpeculativeActivationPhase::FusedReadout { row },
            1,
            N::target_failure,
            |observer| {
                Self::prediction_phase(
                    self.session,
                    self.extension,
                    cache.prediction_mut(),
                    crate::ExpertPass::Decode,
                    tensor_context,
                    observer,
                    |extension, _, _, observer| {
                        extension.condition_fused_row(raw, &token, tensor_context, observer)
                            .map_err(N::target_failure)
                    },
                    |extension, lane, logits| extension.complete_state(lane, &[logits], tensor_context),
                )
            },
        )?;
        M::fused_logits_row(&conditioned, 0, context)
    }

    fn advance_prediction_cache<'a>(
        &mut self,
        captures: &B::Tensor,
        tokens: &B::Tensor,
        cache: &mut Self::PredictionCache,
        context: M::Context<'a>,
        observer: Option<&mut dyn SpeculativeActivationObserver<B::Tensor, M::Error>>,
    ) -> Result<(), M::Error> {
        let lane = cache
            .lane_identity(self.selected)
            .map_err(N::session_error)?;
        self.extension
            .validate_capture(self.selected, &lane, N::shape(captures))
            .map_err(N::session_error)?;
        let tensor_context = N::target_context(context);
        observation::neural(
            observer,
            SpeculativeActivationPhase::PredictionReplay,
            M::sequence_len(tokens)?,
            N::target_failure,
            |observer| {
                Self::prediction_phase(
                    self.session,
                    self.extension,
                    cache.prediction_mut(),
                    crate::ExpertPass::Decode,
                    tensor_context,
                    observer,
                    |extension, invoker, lane, observer| {
                        extension
                            .advance_observed::<S, _>(invoker, captures, tokens, lane, observer)
                    },
                    |extension, lane, _| extension.complete_state(lane, &[], tensor_context),
                )
            },
        )
    }
}

impl<A, B, S, SM, D, P, I, N, M>
    crate::speculative::EmbeddedPredictionCacheFactory<N::ExecutorTypes, M>
    for ReplicatedMaterializedPredictionStrategy<'_, A, B, S, SM, D, P, I, N, M>
where
    B: oi_kit_inference_core::SubmissionBackend<
            Executor = <<B as oi_kit_inference_nn::NeuralBackend>::Tensor as oi_kit_inference_nn::Tensor>::Context,
        > + oi_kit_inference_nn::BlockwiseAttentionBackend
        + oi_kit_inference_nn::DistributedNeuralBackend
        + oi_kit_inference_nn::TensorParallelGroupedNeuralBackend
        + oi_kit_inference_nn::HyperNeuralBackend,
    SM: crate::ReplicatedTextSessionMechanisms<A, B, State = S>,
    S: crate::RuntimeState<B> + 'static,
    A: crate::LayeredArchitecture<B, S, Error = oi_kit_inference_nn::Error>,
    D: crate::ReplicatedTextExecutionStrategy<A, B, S, SM::ResidentPolicy, SM::BoundedPolicy>,
    SM::PolicyError: std::error::Error + Send + Sync + 'static,
    SM::Error: std::error::Error + Send + Sync + 'static,
    P: super::MaterializedPredictionExecutor<A, B, N>,
    N: super::PredictionExtensionMaterializer<B> + ReplicatedPredictionNative<B, S, M>,
    I: ReplicatedPredictionInput<A, B, S, M::Error>,
    M: SpeculativeTensorMechanisms<Tensor = B::Tensor>,
{
    fn new_cache<'a>(&mut self, _context: M::Context<'a>) -> Result<Self::TargetCache, M::Error>
    where
        Self: 'a,
    {
        ReplicatedMaterializedPredictionStrategy::new_cache(self)
    }

    fn bind_context<'a>(
        context: <N::ExecutorTypes as GenerationExecutorTypes>::Context<'a>,
    ) -> M::Context<'a>
    where
        Self: 'a,
    {
        context
    }
}
