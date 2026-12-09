//! MLX score and token operations under the existing model completion.

use super::*;
use oi_kit_inference_core::backend::{
    sampled_token_exchange_width, SampledTokenContribution, SampledTokenFailure,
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

/// Layout of the exchanged value, summed over the members as the sum
/// reduction that partition planning admits for it: word `m` of the first
/// `size` words is zero, or one plus the failure kind code of member `m`;
/// the next word is one when the sampling rank selected a token, and the
/// last word is that token.
const EXCHANGED_TOKEN: f32 = 1.0;

pub(super) fn exchange_sampled_token(
    contribution: SampledTokenContribution<MlxTensor>,
    rank: usize,
    group: &crate::backend::runtime::distributed::Group,
    authority: &CommunicationAuthority,
    stream: &Stream,
) -> Result<MlxTensor, Error> {
    let size = group.size();
    let width = sampled_token_exchange_width(size);
    let failure_words = |kind| {
        let mut words = vec![0.0; width];
        words[group.rank()] = 1.0 + SampledTokenFailure::kind_code(kind) as f32;
        Array::from_slice(&words, &[1, width as i32])
    };
    // A token that cannot be prepared for the exchange is sent as this
    // member's failure, so no member waits for it; its error is returned
    // once the exchange completed.
    let (local, unsent) = match contribution {
        SampledTokenContribution::Sampled(token) => {
            let mut words = vec![0.0; size + 1];
            words[size] = EXCHANGED_TOKEN;
            match token
                .into_array()
                .reshape(&[1, 1], stream)
                .and_then(|token| token.as_dtype(Dtype::Float32, stream))
                .and_then(|token| {
                    safemlx::ops::concatenate_axis(
                        &[Array::from_slice(&words, &[1, words.len() as i32]), token],
                        1,
                        stream,
                    )
                }) {
                Ok(local) => (local, None),
                Err(error) => {
                    let error = Error::from(error);
                    (
                        failure_words(oi_kit_inference_nn::ClassifiedError::failure_kind(&error)),
                        Some(error),
                    )
                }
            }
        }
        SampledTokenContribution::Failed(kind) => (failure_words(kind), None),
        SampledTokenContribution::Receive => (
            Array::from_slice(&vec![0.0f32; width], &[1, width as i32]),
            None,
        ),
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
    let (failure, selected) = {
        let evaluated = value.evaluated()?;
        let words = evaluated.as_slice::<f32>();
        let failure = std::iter::once(rank)
            .chain(0..size)
            .find(|&member| words[member] != 0.0)
            .map(|member| (member, (words[member] as u32).saturating_sub(1)));
        (failure, words[size] == EXCHANGED_TOKEN)
    };
    if let Some(own) = unsent {
        // Every member received this member's failure, so its scope settles
        // as theirs do, with the original cause.
        return Err(BackendFailure::classified(own)
            .with_model_state_preserved(true)
            .into());
    }
    if let Some((member, code)) = failure {
        // The exchange completed and delivered the failure to every member:
        // no token is published and the token operation changed no model
        // state, so its scope may settle without fencing the session.
        return Err(
            BackendFailure::classified(SampledTokenFailure::from_kind_code(member, code))
                .with_model_state_preserved(true)
                .into(),
        );
    }
    if !selected {
        return Err(BackendFailure::invalid_input(format!(
            "sampling rank {rank} contributed no token to the exchange"
        ))
        .into());
    }
    Ok(MlxTensor::from_array(
        value
            .as_dtype(Dtype::Uint32, stream)?
            .try_index_device((.., size as i32 + 1), stream)?,
    ))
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
