//! Score read-back and completion hand-off for host sampling.
//!
//! host path: tokens are sampled on the host from one vocabulary row read
//! back per token. The row is selected and widened to F32 on the device,
//! so exactly one row crosses to the host, and the read is the only wait of
//! a generated token: it waits for the forward that produced the scores.

use std::convert::Infallible;

use oi_kit_inference_core::{
    backend::TextSamplingNative, BackendFailure, CompletionCancellationMode, Submission,
};
use oi_kit_inference_nn::{Index, Tensor};

use crate::{RocmContext, RocmSessionCompletion, RocmTensor, RocmToken};

impl TextSamplingNative<RocmContext> for RocmContext {
    type SamplingCompletion = RocmSessionCompletion;
    type ScoreRow = Vec<f32>;
    type Sample = u32;
    type SamplingScope = ();
    type Token = RocmToken;

    /// Enqueued device work cannot be cancelled; an abandoned submission
    /// keeps its resources until it completed.
    fn completion_cancellation_mode() -> Option<CompletionCancellationMode> {
        Some(CompletionCancellationMode::QuarantineUntilComplete)
    }

    fn begin_sampling(_: &RocmSessionCompletion) -> Result<(), BackendFailure> {
        Ok(())
    }

    /// Reads the final score row (waits for the scores).
    fn last_score_row(
        output: &Option<RocmTensor>,
        context: &RocmContext,
    ) -> Result<Option<Vec<f32>>, BackendFailure> {
        output
            .as_ref()
            .map(|scores| score_row(scores, -1, context))
            .transpose()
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
        _: (),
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
