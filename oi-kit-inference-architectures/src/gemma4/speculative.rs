//! Gemma family bindings for the shared external-assistant executor.

use oi_kit_inference_runtime::speculative::{
    ConditionedAssistant, ExternalAssistantCacheCheckpoint, ExternalAssistantExecutionMechanisms,
    ExternalAssistantTarget, ExternalAssistantTensorPlacement, ExternalAssistantTransfer,
    ExternalPredictionTargetCapture, InstalledAssistantFor,
    EXTERNAL_ASSISTANT_PROPOSAL_LOGITS_OBSERVATION_PATH,
};

use super::AssistantState;
use crate::external_assistant::Gemma4AssistantArchitecture;
use oi_kit_inference_core::AttentionPolicy;
use oi_kit_inference_nn::{RetainedAttention, Tensor};
use std::collections::HashMap;

impl<M: ExternalAssistantExecutionMechanisms> ConditionedAssistant<M>
    for Gemma4AssistantArchitecture
{
    type PreparedParameters = ();
    type TargetCapture = GemmaTargetCapture<M::Tensor>;
    type TargetState = ExternalTargetState<M::Tensor>;
    type DraftState = AssistantState<M::Tensor>;

    const EXACT_OPTIMISTIC_PROMOTION: bool = true;

    fn max_proposals(assistant: &InstalledAssistantFor<M, Gemma4AssistantArchitecture>) -> usize {
        assistant.config.block_size.saturating_sub(1)
    }

    fn empty_input() -> M::Error {
        M::error("Gemma 4 speculative input must contain at least one token".into())
    }

    fn capture(
        assistant: &mut InstalledAssistantFor<M, Self>,
        capture: ExternalPredictionTargetCapture<M::Tensor>,
        paths: &[&str],
        _context: M::Context<'_>,
    ) -> Result<Self::TargetCapture, M::Error> {
        let reads = capture.reads;
        let [hidden] = capture.target_states.as_slice() else {
            return Err(M::error("expected final target hidden state".into()));
        };
        let [path] = paths else {
            return Err(M::error("expected one final hidden observation".into()));
        };
        let hidden = assistant.observers.observe_tensor(path, hidden)?;
        Ok(GemmaTargetCapture { hidden, reads })
    }

    fn capture_tensors(capture: &Self::TargetCapture) -> impl Iterator<Item = &M::Tensor> {
        std::iter::once(&capture.hidden)
    }

    fn validate_output(
        capture: &Self::TargetCapture,
        expected: usize,
        logits: usize,
    ) -> Result<(), M::Error> {
        let hidden = M::sequence_len(&capture.hidden)?;
        if logits != expected || hidden != expected {
            return Err(M::error(format!(
                "Gemma target output lengths disagree: expected={expected}, logits={logits}, hidden={hidden}"
            )));
        }
        Ok(())
    }

    fn verification_tensors<'a>(
        capture: &'a Self::TargetCapture,
        logits: &'a M::Tensor,
        inputs: &'a M::Tensor,
    ) -> impl Iterator<Item = &'a M::Tensor> {
        [logits, &capture.hidden, inputs].into_iter()
    }

    fn validate_commit(
        _draft: &Self::DraftState,
        _checkpoint: &ExternalAssistantCacheCheckpoint<M::NativeCacheCheckpoint>,
        verified: usize,
        available: usize,
    ) -> Result<(), M::Error> {
        if verified == 0 || verified > available {
            return Err(M::error(format!(
                "cannot commit {verified} verified Gemma inputs from a block of {available}"
            )));
        }
        Ok(())
    }

    fn committed_state(
        assistant: &mut InstalledAssistantFor<M, Self>,
        retained: Option<(&Self::TargetCapture, usize)>,
        _draft: Option<Self::DraftState>,
        cache_len: i32,
        traffic: &mut oi_kit_inference_core::speculative::AttentionReadTraffic,
        context: M::Context<'_>,
    ) -> Result<Self::TargetState, M::Error> {
        let (output, row) = retained
            .ok_or_else(|| M::error("Gemma committed state requires target capture".into()))?;
        let hidden = hidden_row::<M>(&output.hidden, row, context)?;
        let mut reads = HashMap::new();
        for (source, published) in &output.reads {
            if published.positions().end != cache_len {
                return Err(M::error(
                    "assistant read differs from committed input frontier".into(),
                ));
            }
            // Observers run only after reconciliation. Replacements belong to the
            // assistant's seed, so the canonical target retains its original state.
            let read = if assistant.observers.observes_tensor(&source.key_path)
                || assistant.observers.observes_tensor(&source.value_path)
            {
                let queue = M::neural_context(context, ExternalAssistantTensorPlacement::Target);
                let dense = published.materialize(queue).map_err(M::neural_error)?;
                let (keys, values) = dense.operands();
                traffic.peak_source_workspace_bytes = traffic
                    .peak_source_workspace_bytes
                    .max(dense.realization_peak_bytes());
                if published.requires_materialization() {
                    traffic.materialized_bytes = traffic
                        .materialized_bytes
                        .saturating_add(dense.realized_result_bytes());
                }
                let mut observe = |path: &str, tensor: &M::Tensor| {
                    if !assistant.observers.observes_tensor(path) {
                        return Ok(tensor.clone());
                    }
                    let replacement = assistant.observers.observe_tensor(path, tensor)?;
                    if M::tensor_shape(&replacement)? != M::tensor_shape(tensor)?
                        || replacement.element_type() != tensor.element_type()
                    {
                        return Err(M::error(
                            "assistant attention intervention changed publisher representation"
                                .into(),
                        ));
                    }
                    Ok(replacement)
                };
                let keys = observe(&source.key_path, keys)?;
                let values = observe(&source.value_path, values)?;
                RetainedAttention::from_dense_operands(dense.with_operands(keys, values), cache_len)
                    .map_err(M::neural_error)?
            } else {
                published.clone()
            };
            reads.insert(source.policy, read);
        }
        Ok(ExternalTargetState {
            hidden,
            reads,
            cache_len,
        })
    }

    fn begin_proposal(
        _target: &mut ExternalAssistantTarget<M>,
        _assistant: &mut InstalledAssistantFor<M, Self>,
        state: &Self::TargetState,
        _anchor: u32,
        capacity: usize,
        placement: oi_kit_inference_runtime::SelectedSpeculativePlacement,
        traffic: &mut oi_kit_inference_core::speculative::AttentionReadTraffic,
        context: M::Context<'_>,
    ) -> Result<Self::DraftState, M::Error> {
        if capacity == 0 {
            return Ok(AssistantState {
                hidden: state.hidden.clone(),
                reads: HashMap::new(),
                kv_offset: state.cache_len,
            });
        }
        let hidden = target_to_draft::<M>(&state.hidden, context)?;
        let pool = placement
            .proposal_transfer_pool()
            .map_err(|error| M::error(error.to_string()))?;
        let reads = state
            .reads
            .iter()
            .map(|(policy, read)| {
                Ok((
                    *policy,
                    M::place_attention(read, placement, pool.as_ref(), traffic, context)?,
                ))
            })
            .collect::<Result<_, M::Error>>()?;
        Ok(AssistantState {
            hidden,
            reads,
            kv_offset: state.cache_len,
        })
    }

    fn proposal_logits(
        target: &mut ExternalAssistantTarget<M>,
        assistant: &mut InstalledAssistantFor<M, Self>,
        draft: &mut Self::DraftState,
        predecessor: u32,
        context: M::Context<'_>,
    ) -> Result<M::Logits, M::Error> {
        let embedding = proposal_embedding::<M>(target, predecessor, context)?;
        draft_step::<M>(assistant, &embedding, draft, context)
    }

    fn committed_context(
        state: &Self::TargetState,
    ) -> Option<oi_kit_inference_runtime::speculative::ConditionedContextObservation<'_, M::Tensor>>
    {
        let mut publication_backing = state
            .reads
            .iter()
            .map(|(policy, read)| Some((*policy, read.retained_bytes(M::control_tensor_bytes)?)))
            .collect::<Option<Vec<_>>>()?;
        publication_backing.sort_unstable_by_key(|(policy, _)| *policy);
        Some(
            oi_kit_inference_runtime::speculative::ConditionedContextObservation {
                publication_backing,
                positions: state.cache_len.try_into().ok()?,
                projected: Vec::new(),
                pending: vec![&state.hidden],
                metadata_bytes: Some(std::mem::size_of::<Self::TargetState>() as u64),
            },
        )
    }

    fn snapshot_bytes(state: &Self::TargetState) -> Option<u64> {
        (std::mem::size_of::<Self::TargetState>() as u64)
            .checked_add(M::control_tensor_bytes(&state.hidden)?)?
            .checked_add((state.reads.len() as u64).checked_mul(256)?)
    }
    fn snapshot_shared_bytes(state: &Self::TargetState) -> Option<u64> {
        state.reads.values().try_fold(0u64, |sum, read| {
            sum.checked_add(read.retained_bytes(M::control_tensor_bytes)?)
        })
    }

    fn snapshot_state(
        state: &Self::TargetState,
        context: M::Context<'_>,
    ) -> Result<Self::TargetState, M::Error> {
        Ok(ExternalTargetState {
            hidden: M::control_copy_tensor(
                &state.hidden,
                ExternalAssistantTensorPlacement::Target,
                context,
            )?,
            ..state.clone()
        })
    }
}

/// Hidden activation and immutable publisher operations for a candidate invocation.
pub struct GemmaTargetCapture<T> {
    hidden: T,
    reads: Vec<(
        oi_kit_inference_runtime::speculative::CommittedAttentionSource,
        RetainedAttention<T>,
    )>,
}

/// Committed hidden row and the exact history from the same accepted invocation.
#[derive(Debug, Clone)]
pub struct ExternalTargetState<T> {
    hidden: T,
    reads: HashMap<AttentionPolicy, RetainedAttention<T>>,
    cache_len: i32,
}

fn hidden_row<'a, M: ExternalAssistantExecutionMechanisms>(
    value: &M::Tensor,
    row: usize,
    context: M::Context<'a>,
) -> Result<M::Tensor, M::Error> {
    M::sequence_row(
        value,
        row,
        true,
        ExternalAssistantTensorPlacement::Target,
        context,
    )
}

fn target_to_draft<'a, M: ExternalAssistantExecutionMechanisms>(
    value: &M::Tensor,
    context: M::Context<'a>,
) -> Result<M::Tensor, M::Error> {
    M::transfer(value, ExternalAssistantTransfer::TargetToDraft, context)
}

fn proposal_embedding<'a, M: ExternalAssistantExecutionMechanisms>(
    target: &mut ExternalAssistantTarget<M>,
    token: u32,
    context: M::Context<'a>,
) -> Result<M::Tensor, M::Error> {
    let ids = M::target_tokens(&[token], context)?;
    let embedding = M::target_operation(
        target,
        crate::composite_execution::ExternalPredictionTargetOperation::TokenEmbeddings(&ids),
        context,
    )?;
    M::transfer(
        &embedding,
        ExternalAssistantTransfer::TargetToDraft,
        context,
    )
}

fn draft_step<'a, M: ExternalAssistantExecutionMechanisms>(
    assistant: &mut InstalledAssistantFor<M, Gemma4AssistantArchitecture>,
    embedding: &M::Tensor,
    state: &mut AssistantState<M::Tensor>,
    context: M::Context<'a>,
) -> Result<M::Logits, M::Error> {
    let module = &mut assistant.module;
    let logits = module
        .draft_step::<M::AttentionCache>(
            embedding,
            state,
            M::neural_context(context, ExternalAssistantTensorPlacement::Draft),
        )
        .map(M::into_logits)
        .map_err(M::neural_error)?;
    assistant
        .observers
        .observe_logits(EXTERNAL_ASSISTANT_PROPOSAL_LOGITS_OBSERVATION_PATH, &logits)
}
