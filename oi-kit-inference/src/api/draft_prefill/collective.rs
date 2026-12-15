//! All participants enter the same draft operation. Local trimming and forks
//! are independent, so each transition votes before touching model state.
use super::*;
use oi_kit_inference_core::run_preparation::TextPreparationStage::Request;
use sha2::{Digest, Sha256};

pub(in crate::api) fn agree<B: TextGenerationBackend, S: TextExecutionSession<B>>(
    runtime: &ModelRuntime<B, S>,
    ready: bool,
) -> Result<bool, PreparedChatError> {
    if !runtime.session().requires_draft_agreement() {
        return Ok(ready);
    }
    Ok(runtime
        .finish_text_preparation_cancellable(
            Request,
            Ok(ready.then_some(())),
            PreparedChatError::Backend,
        )?
        .is_some())
}

pub(super) fn span(tokens: &[u32], start: usize, end: usize, goal: usize) -> [u8; 32] {
    sequence_span(Sequence::text(tokens), start, end, goal)
}

pub(in crate::api) fn sequence_span(
    sequence: Sequence<'_>,
    start: usize,
    end: usize,
    goal: usize,
) -> [u8; 32] {
    let mut digest = Sha256::new();
    if let Some(media) = sequence.media {
        digest.update(b"media");
        digest.update(media.digest);
        digest.update((media.positions as u64).to_le_bytes());
    }
    for n in [start, end, goal] {
        digest.update((n as u64).to_le_bytes());
    }
    for id in sequence.ids {
        digest.update(id.to_le_bytes());
    }
    digest.finalize().into()
}

pub(in crate::api) fn fits_invocation<B: TextGenerationBackend, S: TextExecutionSession<B>>(
    runtime: &ModelRuntime<B, S>,
    positions: usize,
) -> bool {
    // A partitioned decoder admits the complete request as one invocation.
    // Leave oversized submissions intact for the ordinary driver to reject.
    runtime
        .session()
        .prefill_invocation_limit()
        .is_none_or(|n| positions <= n.get())
}

pub(super) fn eligible<B: TextGenerationBackend, S: TextExecutionSession<B>>(
    runtime: &ModelRuntime<B, S>,
    config: &TextGenerationConfig,
    positions: usize,
) -> bool {
    fits_invocation(runtime, positions) && eligible_config(runtime, config)
}

pub(super) fn eligible_config<B: TextGenerationBackend, S: TextExecutionSession<B>>(
    runtime: &ModelRuntime<B, S>,
    config: &TextGenerationConfig,
) -> bool {
    config.sampling().max_new_tokens != Some(0)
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
        if !agree(&self.runtime, !cancel.is_cancelled())? {
            return Ok(step);
        }
        step.status = Unavailable;
        let local = (|| {
            input
                .validate_session(&self.session_identity)
                .map_err(PreparedChatError::Backend)?;
            let input = self.tokenize_rendered_input(input)?.into_unbound();
            let (config, _) = self.resolve_chat_input_settings(settings, &input)?;
            let (ids, media) = match input {
                PreparedChatInput::TokenIds { token_ids, .. } => (token_ids, None),
                PreparedChatInput::PreparedInput { prompt, .. } => {
                    let Some(input) = self.runtime.session().draft_media_input(&prompt) else {
                        return Ok(None);
                    };
                    (input.tokens.to_vec(), Some(input.prefix))
                }
                _ => return Ok(None),
            };
            let positions = media.map_or(0, |m| m.positions) + ids.len();
            if !eligible(&self.runtime, &config, positions)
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
            Ok(Some((ids, media, limit)))
        })();
        let Some((ids, media, limit)) = self.runtime.finish_text_preparation_cancellable(
            Request,
            local,
            PreparedChatError::Backend,
        )?
        else {
            return Ok(step);
        };
        self.advance_span(draft, Sequence { ids: &ids, media }, limit, limits, cancel)
    }

    // One exact invocation on a settled state. Local media continuations
    // and partitioned text use the same path without entering a sampler.
    pub(super) fn advance_span(
        &mut self,
        draft: &mut DraftPrefill<S::NativeTextState>,
        sequence: Sequence<'_>,
        limit: NonZeroUsize,
        limits: DraftPrefillLimits,
        cancel: &GenerationCancellationToken,
    ) -> Result<DraftProgress, PreparedChatError> {
        use DraftStatus::*;
        let mut step = DraftProgress {
            status: Unavailable,
            reused: 0,
            computed: 0,
            discarded: 0,
        };
        let previous = draft.positions();
        let DraftSpan {
            start,
            goal,
            discarded,
        } = draft.plan(&self.session_identity, None, sequence, limits, false);
        let (chunk, checkpoint) = draft.next_chunk(start, limit);
        let end = goal.min(start.saturating_add(chunk.get()));
        if self.runtime.session().collective_draft()
            && !self
                .runtime
                .session()
                .agree_draft_span(sequence_span(sequence, start, end, goal))
                .map_err(PreparedChatError::Backend)?
        {
            draft.trim_to(0);
            step.discarded = previous;
            return Ok(step);
        }
        step.reused = start;
        step.discarded = discarded;
        if start < sequence.base() {
            // The immutable media positions cannot be reconstructed from text.
            return Ok(step);
        }
        if start >= goal {
            step.status = Ready;
            return Ok(step);
        }
        self.start_independent_request()
            .map_err(PreparedChatError::Backend)?;
        let local = S::collective_draft_input(
            self.runtime.backend(),
            sequence.ids[start - sequence.base()..end - sequence.base()].to_vec(),
        )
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
            // The original slot remains available on every rank until
            // the measured post-step retention vote succeeds.
            let local = S::estimate_native_text_state(&self.runtime, Some(&slot)).map(|base| {
                base.and_then(|base| base.retained_bytes.checked_add(sequence.bytes(end)))
                    .filter(|n| *n <= limits.retained_bytes)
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
                    .and_then(|n| n.retained_bytes.checked_add(sequence.bytes(end)))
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
            draft.install(
                &self.session_identity,
                sequence.ids,
                start,
                Boundary {
                    media: sequence.media,
                    position: end,
                    state: Payload::Native(Rc::new(slot)),
                    bytes,
                },
                checkpoint,
                limits.retained_bytes,
            );
            step.status = if end == goal { Ready } else { Pending };
            Ok(step)
        })();
        self.start_independent_request()
            .map_err(PreparedChatError::Backend)?;
        result
    }
}
