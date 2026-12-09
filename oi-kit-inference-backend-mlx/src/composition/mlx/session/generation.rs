//! MLX score and token operations under the existing model completion.

use super::*;
use oi_kit_inference_core::backend::{
    read_sampled_token_exchange, sampled_token_exchange_row, SampledTokenContribution,
    UndeliveredSamplingFailure,
};
use oi_kit_inference_core::communication::{
    CommunicationAuthority, CommunicationOperation, SumReductionBackend,
};
use oi_kit_inference_core::BackendFailure;

pub(super) fn last_score_row(
    output: &MlxModelOutput,
    stream: &Stream,
) -> Result<Option<MlxTensor>, Error> {
    output
        .logits()
        .map(|logits| {
            let array = logits.as_array();
            match array.shape() {
                [_, sequence, _] if *sequence > 0 => array
                    .try_index_device((.., -1, ..), stream)
                    .map(MlxTensor::from_array)
                    .map_err(Into::into),
                _ => Ok(logits.clone()),
            }
        })
        .transpose()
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
    let submitted = token.and_then(|token| MlxCompletion::submission(token.into_array()));
    let (sampled, recovery) = scope.finish(submitted, true)?;
    Ok(Submission {
        output: MlxTextToken {
            value: sampled.output,
            stream: stream.clone(),
            owner: std::rc::Rc::clone(model.owner()),
        },
        completion: MlxTextCompletion::submitted(sampled.completion, model, Some(recovery)),
    })
}
