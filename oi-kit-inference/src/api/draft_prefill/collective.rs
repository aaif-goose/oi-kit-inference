//! All participants enter the same draft operation. Local trimming and forks
//! are independent, so each transition votes before touching model state.
use super::*;
use oi_kit_inference_core::run_preparation::TextPreparationStage::Request;
use sha2::{Digest, Sha256};

pub(super) fn span(tokens: &[u32], start: usize, end: usize, goal: usize) -> [u8; 32] {
    let mut digest = Sha256::new();
    for n in [start, end, goal] {
        digest.update((n as u64).to_le_bytes());
    }
    for id in tokens {
        digest.update(id.to_le_bytes());
    }
    digest.finalize().into()
}

pub(super) fn eligible<B: TextGenerationBackend, S: TextExecutionSession<B>>(
    runtime: &ModelRuntime<B, S>,
    config: &TextGenerationConfig,
    positions: usize,
) -> bool {
    // A partitioned decoder admits the complete request as one invocation.
    // Leave oversized submissions intact for the ordinary driver to reject.
    runtime
        .session()
        .prefill_invocation_limit()
        .is_none_or(|n| positions <= n.get())
        && config.sampling().max_new_tokens != Some(0)
        && config.refinement_canvas().is_none()
        && config.prefill_chunk_policy() != PrefillChunkPolicy::Unchunked
        && runtime.session().active_parameter_overlay().is_none()
}

impl<
        B: TextGenerationBackend,
        S: TextExecutionSession<B> + NativeTextStateSession<B> + AutomaticPromptCacheSession<B>,
    > LoadedModel<B, S>
{
    pub(super) fn advance_collective(
        &mut self,
        draft: &mut DraftPrefill<S::NativeTextState>,
        input: PreparedChatInput<'_, S::Prompt>,
        settings: PreparedChatGenerationSettings,
        limits: DraftPrefillLimits,
        cancel: &GenerationCancellationToken,
    ) -> Result<DraftProgress, PreparedChatError> {
        use DraftStatus::*;
        let mut step = DraftProgress {
            status: Cancelled,
            reused: 0,
            computed: 0,
            discarded: 0,
        };
        let vote = |ok: bool| {
            self.runtime.finish_text_preparation_cancellable(
                Request,
                Ok(ok.then_some(())),
                PreparedChatError::Backend,
            )
        };
        if vote(!cancel.is_cancelled())?.is_none() {
            return Ok(step);
        }
        step.status = Unavailable;
        let local = (|| {
            input
                .validate_session(&self.session_identity)
                .map_err(PreparedChatError::Backend)?;
            let input = self.tokenize_rendered_input(input)?.into_unbound();
            let (config, _) = self.resolve_chat_input_settings(settings, &input)?;
            let PreparedChatInput::TokenIds { token_ids, .. } = input else {
                return Ok(None);
            };
            if !eligible(&self.runtime, &config, token_ids.len())
                || !matches!(
                    S::native_text_state_support(&self.runtime),
                    ControlSupport::Supported
                )
            {
                return Ok(None);
            }
            let limit = match config.prefill_chunk_policy() {
                PrefillChunkPolicy::Bounded(n) => n.min(limits.chunk),
                _ => limits.chunk,
            };
            Ok(Some((token_ids, limit)))
        })();
        let Some((ids, limit)) = self.runtime.finish_text_preparation_cancellable(
            Request,
            local,
            PreparedChatError::Backend,
        )?
        else {
            return Ok(step);
        };
        let goal = ids.len().saturating_sub(limits.tail.get());
        let previous = draft.positions();
        let matched = if draft.session == self.session_identity && draft.paired_owner().is_none() {
            draft.matching_positions(&ids)
        } else {
            0
        };
        draft.rewind(matched);
        draft.trim_to(limits.retained_bytes);
        let start = draft.positions();
        let (chunk, checkpoint) = draft.next_chunk(start, limit);
        let end = goal.min(start.saturating_add(chunk.get()));
        if !self
            .runtime
            .session()
            .agree_draft_span(span(&ids, start, end, goal))
            .map_err(PreparedChatError::Backend)?
        {
            draft.trim_to(0);
            step.discarded = previous;
            return Ok(step);
        }
        step.reused = start;
        step.discarded = previous - start;
        if start >= goal {
            step.status = Ready;
            return Ok(step);
        }
        self.start_independent_request()
            .map_err(PreparedChatError::Backend)?;
        let local = S::collective_draft_input(self.runtime.backend(), ids[start..end].to_vec())
            .map_err(PreparedChatError::Backend);
        let Some(input) = self.runtime.finish_text_preparation_cancellable(
            Request,
            local,
            PreparedChatError::Backend,
        )?
        else {
            return Ok(step);
        };
        let result = (|| {
            let local = match draft.current.as_ref().map(|b| &b.state) {
                Some(Payload::Native(slot)) => S::copy_native_text_state(&mut self.runtime, slot),
                _ => S::capture_native_text_state(&mut self.runtime),
            };
            let mut slot = self.runtime.finish_text_preparation(
                Request,
                local.map_err(backend),
                PreparedChatError::Backend,
            )?;
            let local =
                S::estimate_native_text_state(&self.runtime, Some(&slot)).and_then(|base| {
                    let growth =
                        S::estimate_native_text_growth(&self.runtime, &slot, (end - start) as u64)?;
                    Ok(base
                        .zip(growth)
                        .and_then(|(base, growth)| base.retained_bytes.checked_add(growth))
                        .and_then(|n| n.checked_add((end as u64).checked_mul(4)?))
                        .filter(|n| *n <= limits.retained_bytes))
                });
            if self
                .runtime
                .finish_text_preparation_cancellable(
                    Request,
                    local.map_err(backend),
                    PreparedChatError::Backend,
                )?
                .is_none()
            {
                step.status = Budget;
                return Ok(step);
            }
            if self
                .runtime
                .finish_text_preparation_cancellable(
                    Request,
                    Ok((!cancel.is_cancelled()).then_some(())),
                    PreparedChatError::Backend,
                )?
                .is_none()
            {
                step.status = Cancelled;
                return Ok(step);
            }
            if start > 0 {
                S::exchange_native_text_state(&mut self.runtime, &mut slot).map_err(backend)?;
            }
            let local = self
                .runtime
                .prefill(input)
                .and_then(|submission| submission.wait())
                .map(|_| ());
            self.runtime.finish_text_preparation(
                Request,
                local.map_err(backend),
                PreparedChatError::Backend,
            )?;
            step.computed = end - start;
            let local = S::estimate_native_text_state(&self.runtime, None).map(|estimate| {
                estimate
                    .and_then(|n| n.retained_bytes.checked_add((end as u64).checked_mul(4)?))
                    .filter(|n| *n <= limits.retained_bytes)
            });
            let Some(bytes) = self.runtime.finish_text_preparation_cancellable(
                Request,
                local.map_err(backend),
                PreparedChatError::Backend,
            )?
            else {
                step.status = Budget;
                return Ok(step);
            };
            S::exchange_native_text_state(&mut self.runtime, &mut slot).map_err(backend)?;
            if checkpoint {
                draft
                    .history
                    .push_back(draft.current.take().expect("checkpoint"));
            }
            draft.reserve_history(limits.retained_bytes - bytes);
            draft.session.clone_from(&self.session_identity);
            draft.current = Some(Boundary {
                prefix: Rc::from(&ids[..end]),
                state: Payload::Native(Rc::new(slot)),
                bytes,
            });
            step.status = if end == goal { Ready } else { Pending };
            Ok(step)
        })();
        self.start_independent_request()
            .map_err(PreparedChatError::Backend)?;
        result
    }
}
