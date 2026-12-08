//! MLX score and token operations under the existing model completion.

use super::*;
use oi_kit_inference_core::backend::{SampledTokenContribution, SampledTokenFailure};
use oi_kit_inference_core::communication::{
    BroadcastBackend, CommunicationAuthority, CommunicationOperation,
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

/// Status word of the exchanged `[status, payload]` value: the payload is
/// the selected token or the kind code of the sampling rank's failure.
const EXCHANGED_TOKEN: f32 = 1.0;
const EXCHANGED_FAILURE: f32 = 2.0;

pub(super) fn exchange_sampled_token(
    contribution: SampledTokenContribution<MlxTensor>,
    rank: usize,
    group: &crate::backend::runtime::distributed::Group,
    authority: &CommunicationAuthority,
    stream: &Stream,
) -> Result<MlxTensor, Error> {
    let local = match contribution {
        SampledTokenContribution::Sampled(token) => safemlx::ops::concatenate_axis(
            &[
                Array::from_slice(&[EXCHANGED_TOKEN], &[1, 1]),
                token
                    .into_array()
                    .reshape(&[1, 1], stream)?
                    .as_dtype(Dtype::Float32, stream)?,
            ],
            1,
            stream,
        )?,
        SampledTokenContribution::Failed(kind) => Array::from_slice(
            &[
                EXCHANGED_FAILURE,
                SampledTokenFailure::kind_code(kind) as f32,
            ],
            &[1, 2],
        ),
        SampledTokenContribution::Receive => safemlx::ops::zeros::<f32>(&[1, 2], stream)?,
    };
    let operation = CommunicationOperation::Broadcast;
    let submission = <crate::backend::nn::shared::MlxNeuralBackend as BroadcastBackend>::broadcast(
        MlxTensor::from_array(local),
        rank,
        group,
        stream,
    )
    .map_err(|error| authority.submission_failure(error, operation, None))
    .map_err(BackendFailure::classified)?;
    let value = authority
        .wait(submission, operation, None)
        .map_err(BackendFailure::classified)?
        .into_array();
    // The completed broadcast is already evaluated; reading its status
    // waits for nothing further.
    let (status, payload) = {
        let evaluated = value.evaluated()?;
        let words = evaluated.as_slice::<f32>();
        (words[0], words[1])
    };
    if status == EXCHANGED_FAILURE {
        // The exchange completed and delivered the failure to every member:
        // no token was produced and the token operation changed no model
        // state, so its scope may settle without fencing the session.
        return Err(
            BackendFailure::classified(SampledTokenFailure::from_kind_code(rank, payload as u32))
                .with_model_state_preserved(true)
                .into(),
        );
    }
    if status != EXCHANGED_TOKEN {
        return Err(BackendFailure::invalid_input(format!(
            "sampling rank {rank} contributed no token to the exchange"
        ))
        .into());
    }
    Ok(MlxTensor::from_array(
        value
            .as_dtype(Dtype::Uint32, stream)?
            .try_index_device((.., 1), stream)?,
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
