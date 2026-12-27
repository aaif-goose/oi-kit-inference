//! MLX score and token operations under the existing model completion.

use super::*;
use oi_kit_inference_core::backend::{
    read_sampled_token_exchange, sampled_token_exchange_row, SampledTokenContribution, TextReadout,
    UndeliveredSamplingFailure,
};
use oi_kit_inference_core::communication::{
    CommunicationAuthority, CommunicationOperation, SumReductionBackend,
};
use oi_kit_inference_core::BackendFailure;

use oi_kit_inference_core::performance;

pub(super) fn last_row(scores: &Array, stream: &Stream) -> Result<Array, Exception> {
    match scores.shape() {
        [_, sequence, _] if *sequence > 0 => scores.try_index_device((.., -1, ..), stream),
        _ => Ok(scores.clone()),
    }
}

/// Builds only lazy operations here. Both the winning index and invalid-row
/// status travel in the same word. Prefix slicing precedes every reduction.
pub(super) fn prepare_greedy(
    scores: &Array,
    admitted: usize,
    stream: &Stream,
) -> Result<Option<TextReadout<MlxTensor, MlxTensor>>, Error> {
    let row = last_row(scores, stream)?;
    let [1, width] = *row.shape() else {
        return Ok(None);
    };
    if width <= 0
        || !matches!(
            row.dtype(),
            Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16
        )
    {
        return Ok(None);
    }
    let row = if admitted < width as usize {
        row.try_index_device((.., ..admitted as i32), stream)?
    } else {
        row
    };
    let token = reduce(&row, stream)?;
    Ok(Some(TextReadout::Greedy(MlxTensor::from_array(token))))
}

fn reduce(row: &Array, stream: &Stream) -> Result<Array, Exception> {
    #[cfg(feature = "metal")]
    if stream.get_device()?.get_type()? == safemlx::DeviceType::Gpu {
        use safemlx::fast::{CustomKernelConfig, MetalKernel};
        use std::cell::RefCell;
        thread_local! {
            static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        }
        performance::implementation("mlx.metal.greedy");
        let config = CustomKernelConfig::new()
            .with_grid([512, 1, 1])
            .with_thread_group([512, 1, 1])
            .with_output_arg([1], Dtype::Uint32);
        return KERNEL.with(|cell| {
            if cell.borrow().is_none() {
                *cell.borrow_mut() = Some(MetalKernel::new(
                    "greedy_prefix",
                    ["row"],
                    ["token"],
                    include_str!("greedy.metal"),
                    "",
                    false,
                    false,
                )?);
            }
            cell.borrow()
                .as_ref()
                .expect("initialized greedy kernel")
                .apply_one_device([row], &config, stream)
        });
    }
    performance::implementation("mlx.greedy");
    let best = safemlx::argmax_axis!(row, -1, stream = stream)?;
    let invalid = row
        .is_nan(stream)?
        .logical_or(&row.is_pos_inf(stream)?, stream)?
        .any(false, stream)?;
    let empty = row.is_neg_inf(stream)?.all(false, stream)?;
    let word = |x: u32| Array::from_slice(&[x], &[1]);
    let valid = safemlx::ops::r#where(empty, word(u32::MAX), best, stream)?;
    safemlx::ops::r#where(invalid, word(u32::MAX - 1), valid, stream)
}

pub(super) fn exchange_sampled_token(
    contribution: SampledTokenContribution<MlxTensor>,
    rank: usize,
    group: &crate::backend::runtime::distributed::Group,
    authority: &CommunicationAuthority,
    stream: &Stream,
) -> Result<MlxTensor, Error> {
    let size = group.size();
    let row = |contribution| {
        let words = sampled_token_exchange_row(size, group.rank(), contribution);
        Array::from_slice(&words, &[1, words.len() as i32])
    };
    // A token that cannot be read for the exchange is sent as this member's
    // failure, so no member waits for it; its error is returned once the
    // exchange completed.
    let (local, unsent) = match contribution {
        SampledTokenContribution::Sampled(token) => {
            match token.into_array().try_item::<u32>(stream) {
                Ok(token) => (row(SampledTokenContribution::Sampled(token)), None),
                Err(error) => {
                    let error = Error::from(error);
                    let kind = oi_kit_inference_nn::ClassifiedError::failure_kind(&error);
                    (row(SampledTokenContribution::Failed(kind)), Some(error))
                }
            }
        }
        SampledTokenContribution::Failed(kind) => {
            (row(SampledTokenContribution::Failed(kind)), None)
        }
        SampledTokenContribution::Receive => (row(SampledTokenContribution::Receive), None),
    };
    let operation = CommunicationOperation::AllReduceSum;
    let exchanged =
        <crate::backend::nn::shared::MlxNeuralBackend as SumReductionBackend>::all_reduce_sum(
            MlxTensor::from_array(local),
            group,
            stream,
        )
        .map_err(|error| authority.submission_failure(error, operation, None))
        .and_then(|submission| authority.wait(submission, operation, None))
        .map_err(BackendFailure::classified);
    let (value, unsent) = match (exchanged, unsent) {
        (Ok(value), unsent) => (value.into_array(), unsent),
        (Err(communication), None) => return Err(communication.into()),
        // This member's failure reached no other member: the exchange's
        // failure classifies and fences, the original cause stays beside it.
        (Err(communication), Some(own)) => {
            return Err(BackendFailure::classified(UndeliveredSamplingFailure::new(
                own,
                communication,
            ))
            .into())
        }
    };
    // The completed exchange is already evaluated; reading its words waits
    // for nothing further.
    let outcome = read_sampled_token_exchange(value.evaluated()?.as_slice::<i32>(), rank);
    if let Some(own) = unsent {
        // Every member received this member's failure, so its scope settles
        // as theirs do, with the original cause.
        return Err(BackendFailure::classified(own)
            .with_model_state_preserved(true)
            .into());
    }
    match outcome {
        Ok(Some(token)) => Ok(MlxTensor::from_array(Array::from_slice(&[token], &[1]))),
        Ok(None) => Err(BackendFailure::invalid_input(format!(
            "sampling rank {rank} contributed no token to the exchange"
        ))
        .into()),
        // The exchange completed and delivered the failure to every member:
        // no token is published and the token operation changed no model
        // state, so its scope may settle without fencing the session.
        Err(failure) => Err(BackendFailure::classified(failure)
            .with_model_state_preserved(true)
            .into()),
    }
}

pub(super) fn finish_sampling(
    scope: super::recovery::ResourceOperation,
    model: MlxSessionCompletion,
    token: Result<MlxTensor, Error>,
    stream: &Stream,
) -> Result<Submission<MlxTextToken, MlxTextCompletion>, Error> {
    let submitted = token.and_then(|token| {
        MlxCompletion::submission_retaining(token.into_array(), model.validation_roots().cloned())
    });
    let (sampled, recovery) = scope.finish(submitted, true)?;
    Ok(Submission {
        output: MlxTextToken {
            observed: Default::default(),
            value: sampled.output,
            stream: stream.clone(),
            owner: std::rc::Rc::clone(model.owner()),
        },
        completion: MlxTextCompletion::submitted(sampled.completion, model, Some(recovery)),
    })
}
