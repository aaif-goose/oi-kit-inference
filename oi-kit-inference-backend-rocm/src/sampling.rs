//! Readout preparation and completion hand-off for sampling.
//!
//! The submission owns the greedy result. The stream orders the reduction,
//! pinned copy and validation before the scope's completion point. An
//! abandoned word stays pinned until its copy is releasable. Host samplers
//! select and widen one row to F32 on device before reading it.

use std::convert::Infallible;

use oi_kit_inference_core::{
    backend::{SampleInput, TextReadout, TextSamplingNative},
    sampling::host::GreedyOutcome,
    BackendFailure, CompletionCancellationMode, Submission,
};
use oi_kit_inference_nn::{Index, Tensor};

use saferocm::array::{
    GreedyKernel, StatusObservation, GREEDY_DTYPES, GREEDY_EMPTY, GREEDY_MAX_ROW, GREEDY_NON_FINITE,
};

use crate::{performance::Profile, RocmContext, RocmSessionCompletion, RocmTensor, RocmToken};

impl TextSamplingNative<RocmContext> for RocmContext {
    type SamplingCompletion = RocmSessionCompletion;
    type ScoreRow = Vec<f32>;
    type Sample = u32;
    type SamplingScope = Profile;
    type Token = RocmToken;

    /// Enqueued device work cannot be cancelled; an abandoned submission
    /// keeps its resources until it completed.
    fn completion_cancellation_mode() -> Option<CompletionCancellationMode> {
        Some(CompletionCancellationMode::QuarantineUntilComplete)
    }

    fn begin_sampling(_: &RocmSessionCompletion) -> Result<Profile, BackendFailure> {
        Ok(Profile::in_phase(
            oi_kit_inference_core::performance::Phase::Sampling,
        ))
    }

    fn sample_input(
        output: Self::Output,
        context: &Self,
    ) -> Result<Option<SampleInput<Vec<f32>, u32>>, BackendFailure> {
        match output {
            TextReadout::Absent => Ok(None),
            TextReadout::Scores(scores) => {
                oi_kit_inference_core::performance::implementation("rocm.score_row");
                score_row(&scores, -1, context).map(|row| Some(SampleInput::Row(row)))
            }
            TextReadout::Greedy(word) => {
                let outcome = read_word(word, context)?;
                Ok(Some(SampleInput::Greedy(outcome.token()?)))
            }
        }
    }

    fn sampling_group_coordinates(group: &Infallible) -> (usize, usize) {
        match *group {}
    }

    fn exchange_sampled_token(
        _: oi_kit_inference_core::backend::SampledTokenContribution<u32>,
        _: usize,
        group: &Infallible,
        _: &oi_kit_inference_core::communication::CommunicationAuthority,
        _: &RocmContext,
    ) -> Result<u32, BackendFailure> {
        match *group {}
    }

    fn finish_sampling(
        _profile: Profile,
        completion: RocmSessionCompletion,
        token: Result<u32, BackendFailure>,
        _: &RocmContext,
    ) -> Result<Submission<RocmToken, RocmSessionCompletion>, BackendFailure> {
        Ok(Submission {
            output: RocmToken(token?),
            completion,
        })
    }

    /// Host-only progress comes from speculation and block refinement,
    /// which ROCm does not offer.
    fn complete_host_progress(
        _: oi_kit_inference_core::SubmissionLease,
    ) -> Result<RocmSessionCompletion, BackendFailure> {
        Err(BackendFailure::unsupported("host-only progress on ROCm"))
    }

    fn sampled_token_value(token: RocmToken) -> u32 {
        token.0
    }
}

impl oi_kit_inference_core::backend::local_text::HostCausalVerification for RocmContext {
    type Values = crate::RocmTextValues;
    type Queues = Self;
    type Assistant = crate::prediction::RocmAssistantOperators;
    type Embedded = crate::prediction::RocmPredictionOperators;
    type ContextBinding = Self::Values;

    fn execution_device(&self) -> Result<oi_kit_inference_core::DevicePlan, BackendFailure> {
        Ok(self.placement().device_plan())
    }

    fn verification_memory(
        context: &Self,
    ) -> Result<oi_kit_inference_core::capability::ParameterMemoryFacts, BackendFailure> {
        Ok(context.parameter_memory())
    }

    type InputTransfer = crate::RocmPromptTransfer;

    fn verification_input_transfer(source: &Self) -> crate::RocmPromptTransfer {
        crate::RocmPromptTransfer::new(source)
    }

    fn verification_tokens(tokens: &[u32], context: &Self) -> Result<RocmTensor, BackendFailure> {
        crate::upload_token_ids(tokens, context)
    }

    /// Waits for the scores and the state the verification updated.
    fn settle_verification(
        scores: &RocmTensor,
        state_roots: &[&RocmTensor],
        context: &Self,
    ) -> Result<(), BackendFailure> {
        let roots = std::iter::once(scores).chain(state_roots.iter().copied());
        let completion = context.submit(roots)?;
        oi_kit_inference_core::Completion::wait(&completion).map_err(crate::into_failure)
    }

    /// Reads one verification row (waits for the scores).
    fn verification_score(
        scores: &RocmTensor,
        position: usize,
        context: &Self,
    ) -> Result<Vec<f32>, BackendFailure> {
        let position = i32::try_from(position).map_err(BackendFailure::from_error)?;
        score_row(scores, position, context)
    }

    fn verification_storage(scores: &RocmTensor) -> Option<u64> {
        let payload = (scores.array().element_count() as u64)
            .checked_mul(scores.array().dtype().size() as u64)?;
        payload.checked_add(4096)
    }
}

/// Reads row `position` (`-1` for the last) of `[1, vocabulary]` or
/// `[1, positions, vocabulary]` scores as F32. The row is selected and cast
/// on the device; only its values are copied to the host.
pub(crate) fn score_row(
    scores: &RocmTensor,
    position: i32,
    context: &RocmContext,
) -> Result<Vec<f32>, BackendFailure> {
    let axes = match scores.shape() {
        [1, _] if matches!(position, 0 | -1) => &[Index::At(0), Index::Full][..],
        [1, _, _] => &[Index::At(0), Index::At(position), Index::Full][..],
        _ => {
            return Err(BackendFailure::invalid_input(
                "invalid vocabulary score row",
            ))
        }
    };
    scores
        .index(axes, context)
        .and_then(|row| row.to_f32_vec(context))
        .map_err(crate::into_failure)
}

/// Select over the admitted prefix of the last row of [1, vocabulary] or
/// [1, positions, vocabulary]. Only the output word crosses to the host.
/// Decline layouts outside the native kernel's class before enqueueing.
pub(crate) fn enqueue_greedy(
    scores: &RocmTensor,
    admitted: usize,
    context: &RocmContext,
) -> Result<Option<StatusObservation>, BackendFailure> {
    let array = scores.array();
    if scores.is_packed()
        || !GREEDY_DTYPES.contains(&array.dtype())
        || !GreedyKernel::supported(context.device())
    {
        return Ok(None);
    }
    let (positions, width) = match *array.shape() {
        [1, width] => (1, width),
        [1, positions, width] => (positions, width),
        _ => return Ok(None),
    };
    let vocabulary = width.min(admitted);
    if positions == 0 || vocabulary == 0 || width > GREEDY_MAX_ROW {
        return Ok(None);
    }
    let _profile = Profile::in_phase(oi_kit_inference_core::performance::Phase::Sampling);
    let stream = context.stream();
    let rows = if array.rank() == 3 {
        array.squeeze(0)
    } else {
        Ok(array.clone())
    };
    let pending = rows
        .and_then(|rows| rows.narrow(0, positions - 1, 1))
        .and_then(|row| row.narrow(1, 0, vocabulary))
        .and_then(|row| row.greedy_rows(stream))
        .and_then(|word| context.words().observe(stream, &word))
        .map_err(|error| context.failure(error, "enqueue ROCm greedy selection"))?;
    oi_kit_inference_core::performance::implementation("rocm.greedy_word");
    Ok(Some(pending))
}

/// Report unscoped faults at the same host observation point as a tensor
/// read. The invocation's own index faults belong to its completion.
fn read_word(
    word: StatusObservation,
    context: &RocmContext,
) -> Result<GreedyOutcome, BackendFailure> {
    context.check_healthy()?;
    let fail = |error| context.failure(error, "read ROCm greedy selection");
    let probe = context
        .validation()
        .read_probe(context.stream())
        .map_err(fail)?;
    let value = word.flags().map_err(fail)?;
    let flags = probe.flags().map_err(fail)?;
    if flags != 0 {
        return Err(crate::into_failure(crate::completion::index_failure(flags)));
    }
    oi_kit_inference_core::performance::record(|c| {
        oi_kit_inference_core::performance::add(&mut c.readbacks, 1);
        oi_kit_inference_core::performance::add(&mut c.readback_bytes, 4);
    });
    Ok(match value {
        GREEDY_NON_FINITE => GreedyOutcome::NonFinite,
        GREEDY_EMPTY => GreedyOutcome::Empty,
        token => GreedyOutcome::Token(token),
    })
}
