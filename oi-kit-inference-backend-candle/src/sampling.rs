//! Native token reduction, score readback and completion handoff.

use std::convert::Infallible;

use candle_core::{CpuStorage, DType, Storage};

use oi_kit_inference_core::{
    backend::{SampleInput, TextReadout, TextSamplingNative},
    eager_completion::EagerCompletion,
    performance,
    sampling::host::GreedyOutcome,
    BackendFailure, Submission, SubmissionLease,
};
use oi_kit_inference_nn::{Index, Tensor};

use crate::{CandleContext, CandleTensor, CandleToken};

impl TextSamplingNative<CandleContext> for CandleContext {
    type SamplingCompletion = EagerCompletion<BackendFailure, SubmissionLease>;
    type ScoreRow = Vec<f32>;
    type Sample = u32;
    type SamplingScope = ();
    type Token = CandleToken;

    fn completion_cancellation_mode() -> Option<oi_kit_inference_core::CompletionCancellationMode> {
        None
    }
    fn begin_sampling(_: &Self::SamplingCompletion) -> Result<(), BackendFailure> {
        Ok(())
    }
    fn sample_input(
        output: Self::Output,
        context: &Self,
    ) -> Result<Option<SampleInput<Self::ScoreRow, Self::Sample>>, BackendFailure> {
        Ok(match output {
            TextReadout::Scores(scores) => Some(SampleInput::Row(score_row(&scores, -1, context)?)),
            TextReadout::Greedy(outcome) => Some(SampleInput::Greedy(outcome.token()?)),
            TextReadout::Absent => None,
        })
    }
    fn sampling_group_coordinates(group: &Infallible) -> (usize, usize) {
        match *group {}
    }
    fn exchange_sampled_token(
        _: oi_kit_inference_core::backend::SampledTokenContribution<u32>,
        _: usize,
        group: &Infallible,
        _: &oi_kit_inference_core::communication::CommunicationAuthority,
        _: &Self,
    ) -> Result<u32, BackendFailure> {
        match *group {}
    }
    fn finish_sampling(
        _: (),
        completion: Self::SamplingCompletion,
        token: Result<u32, BackendFailure>,
        _: &Self,
    ) -> Result<Submission<CandleToken, Self::SamplingCompletion>, BackendFailure> {
        Ok(Submission {
            output: CandleToken(token?),
            completion,
        })
    }
    fn complete_host_progress(
        lease: SubmissionLease,
    ) -> Result<Self::SamplingCompletion, BackendFailure> {
        Ok(EagerCompletion::completed_with_lease(lease))
    }

    fn complete_host_token(
        token: u32,
        lease: SubmissionLease,
    ) -> Result<Submission<CandleToken, Self::SamplingCompletion>, BackendFailure> {
        Ok(Submission {
            output: CandleToken(token),
            completion: Self::complete_host_progress(lease)?,
        })
    }

    fn sampled_token_value(token: CandleToken) -> u32 {
        token.0
    }
}

impl oi_kit_inference_core::backend::local_text::HostCausalVerification for CandleContext {
    type Values = crate::text_native::CandleTextValues;
    type Queues = Self;
    type Assistant = crate::prediction::CandleAssistantOperators;
    type Embedded = crate::prediction::CandlePredictionOperators;
    type ContextBinding = Self::Values;

    fn execution_device(&self) -> Result<oi_kit_inference_core::DevicePlan, BackendFailure> {
        Ok(self.placement().device_plan())
    }

    fn verification_memory(
        context: &Self,
    ) -> Result<oi_kit_inference_core::capability::ParameterMemoryFacts, BackendFailure> {
        oi_kit_inference_core::capability::NativePlacementMemory::placement_memory(context)
    }

    type InputTransfer = crate::input_transfer::CandlePromptTransfer;

    fn verification_input_transfer(source: &Self) -> Self::InputTransfer {
        Self::InputTransfer::new(source)
    }

    fn verification_tokens(tokens: &[u32], context: &Self) -> Result<CandleTensor, BackendFailure> {
        oi_kit_inference_core::input::PlainTextTokens::materialize_tokens(context, tokens)
    }

    fn settle_verification(
        scores: &CandleTensor,
        state_roots: &[&CandleTensor],
        context: &Self,
    ) -> Result<(), BackendFailure> {
        use oi_kit_inference_core::checkpoint_mechanisms::NativeTextWeights;
        Self::Values::complete_text_output(scores, state_roots, context)
    }

    fn verification_score(
        scores: &CandleTensor,
        position: usize,
        context: &Self,
    ) -> Result<Vec<f32>, BackendFailure> {
        let position = i32::try_from(position).map_err(BackendFailure::from_error)?;
        score_row(scores, position, context)
    }

    fn verification_storage(scores: &CandleTensor) -> Option<u64> {
        let payload = u64::try_from(scores.value.elem_count())
            .ok()?
            .checked_mul(scores.value.dtype().size_in_bytes() as u64)?;
        payload.checked_add(4096)
    }
}

/// Read only the chosen row. A narrowed Candle view can retain a much
/// larger backing store, and to_vec1 copies the complete store on a GPU.
fn score_row(
    scores: &CandleTensor,
    position: i32,
    context: &CandleContext,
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
    let row = scores
        .index(axes, context)
        .map_err(BackendFailure::from_error)?;
    let row = if !row.value.device().is_cpu()
        && row.value.dtype() == DType::F32
        && row.value.elem_count() < scores.value.elem_count()
    {
        row.independent_copy().map_err(BackendFailure::from_error)?
    } else {
        row
    };
    performance::implementation("candle.score_row");
    row.to_f32_vec(context).map_err(BackendFailure::from_error)
}

/// Only a final row is reduced. Clamp before widening so padding, including
/// NaNs, never participates. The caller retains the forward's lease and
/// state root through readback and the subsequent queue error check.
pub(crate) fn greedy(
    scores: &CandleTensor,
    admitted: usize,
    context: &CandleContext,
) -> Result<Option<GreedyOutcome>, BackendFailure> {
    let (row, width) = match *scores.value.dims() {
        [1, width] => (0, width),
        [1, rows, width] if rows > 0 => (rows - 1, width),
        _ => return Ok(None),
    };
    let width = width.min(admitted);
    if width == 0 || !matches!(scores.value.dtype(), DType::F32 | DType::F16 | DType::BF16) {
        return Ok(None);
    }
    context.validate_tensor_device(scores)?;
    let values = (|| {
        let row = match scores.value.rank() {
            2 => scores.value.as_ref().clone(),
            _ => scores.value.narrow(1, row, 1)?.squeeze(1)?,
        };
        row.narrow(1, 0, width)
    })()
    .map_err(BackendFailure::from_error)?;
    if values.device().is_cpu() {
        let (storage, layout) = values.storage_and_layout();
        let Some((start, end)) = layout.contiguous_offsets() else {
            return Ok(None);
        };
        performance::implementation("candle.cpu.greedy_borrowed");
        return Ok(Some(match &*storage {
            Storage::Cpu(CpuStorage::F32(v)) => {
                GreedyOutcome::from_scores(v[start..end].iter().copied())
            }
            Storage::Cpu(CpuStorage::BF16(v)) => {
                GreedyOutcome::from_scores(v[start..end].iter().map(|x| x.to_f32()))
            }
            Storage::Cpu(CpuStorage::F16(v)) => {
                GreedyOutcome::from_scores(v[start..end].iter().map(|x| x.to_f32()))
            }
            _ => return Ok(None),
        }));
    }
    #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
    {
        let word = values
            .to_dtype(DType::F32)
            .and_then(|row| crate::row_kernels::greedy(&row, context))
            .map_err(BackendFailure::from_error)?;
        performance::implementation("candle.greedy_row");
        Ok(Some(match word {
            u32::MAX => GreedyOutcome::Empty,
            0xffff_fffe => GreedyOutcome::NonFinite,
            id => GreedyOutcome::Token(id),
        }))
    }
    #[cfg(not(any(feature = "cuda", all(feature = "metal", target_os = "macos"))))]
    Ok(None)
}
