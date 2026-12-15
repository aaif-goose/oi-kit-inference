//! Exact prepared-input reuse across ingress and scoring boundaries.
use super::*;

impl<
        B: TextGenerationBackend,
        S: TextExecutionSession<B> + NativeTextStateSession<B> + AutomaticPromptCacheSession<B>,
    > LoadedModel<B, S>
{
    pub(super) fn advance_cursor(
        &mut self,
        draft: &mut DraftPrefill<S::NativeTextState>,
        mut prompt: S::Prompt,
        config: TextGenerationConfig,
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
        let Some(key) = S::draft_input_identity(&prompt).map(str::to_owned) else {
            return Ok(step);
        };
        let Some(total) = self
            .runtime
            .session()
            .chunkable_prefill_positions(&prompt)
            .and_then(|n| usize::try_from(n).ok())
        else {
            return Ok(step);
        };
        let goal = total.saturating_sub(limits.tail.get());
        if goal == 0 || draft.positions() > goal {
            step.discarded = draft.positions();
            draft.trim_to(0);
        }
        if goal == 0 {
            step.status = Ready;
            return Ok(step);
        }
        let prior = draft.cursor.as_ref().filter(|c| {
            c.chunk.is_some() && c.key == key && draft.session == self.session_identity
        });
        let mut chunk = limits.chunk.min(self.runtime.effective_prefill_chunk(
            config.prefill_chunk_policy(),
            Some(total),
            0,
        ));
        if let Some(c) = prior {
            if c.bytes > limits.retained_bytes {
                step.status = Budget;
                return Ok(step);
            }
            let Some(pending) = c.pending.downcast_ref::<S::Prompt>() else {
                return Ok(step);
            };
            let Some(saved) = S::copy_draft_cursor(pending).map_err(PreparedChatError::Backend)?
            else {
                return Ok(step);
            };
            step.reused = c.position;
            if saved.next.is_none_or(|length| {
                length > chunk.get() || length > goal.saturating_sub(c.position)
            }) {
                step.status = Ready;
                return Ok(step);
            }
            prompt = saved.pending;
        } else {
            step.discarded += draft.positions();
            if let Some(n) = NonZeroUsize::new(goal) {
                chunk = chunk.min(n);
            }
        }
        self.start_independent_request()
            .map_err(PreparedChatError::Backend)?;
        let Some(estimate) = S::estimate_native_text_state(&self.runtime, None).map_err(backend)?
        else {
            return Ok(step);
        };
        if estimate.retained_bytes > limits.retained_bytes {
            step.status = Budget;
            return Ok(step);
        }
        if cancel.is_cancelled() {
            step.status = Cancelled;
            return Ok(step);
        }
        let mut empty = S::capture_native_text_state(&mut self.runtime).map_err(backend)?;
        let result: Result<_, PreparedChatError> = (|| {
            if let Some(prior) = prior {
                let mut slot =
                    S::copy_native_text_state(&mut self.runtime, &prior.slot).map_err(backend)?;
                S::exchange_native_text_state(&mut self.runtime, &mut slot).map_err(backend)?;
            }
            let mut driver = ControlledTextGeneration::from_prompt(
                &mut self.runtime,
                prompt,
                config.with_prefill_chunk_policy(PrefillChunkPolicy::Bounded(chunk)),
                ConstraintController::text(self.token_validity.clone()),
            )
            .map_err(map_controlled_generation_error)?;
            driver.set_cancellation_token(cancel.clone());
            if !driver
                .advance_prefill()
                .map_err(map_controlled_generation_error)?
            {
                step.status = if cancel.is_cancelled() {
                    Cancelled
                } else {
                    Ready
                };
                return Ok(None);
            }
            let Some(cursor) = driver.draft_cursor().map_err(PreparedChatError::Backend)? else {
                return Ok(None);
            };
            drop(driver);
            step.computed =
                cursor
                    .position
                    .checked_sub(step.reused)
                    .ok_or(PreparedChatError::Alignment {
                        actual: cursor.position,
                        expected: step.reused as u64,
                    })?;
            let Some(bytes) = S::estimate_native_text_state(&self.runtime, None)
                .map_err(backend)?
                .and_then(|n| n.retained_bytes.checked_add(cursor.bytes))
                .and_then(|n| n.checked_add(key.len() as u64))
                .filter(|&n| n <= limits.retained_bytes)
            else {
                step.status = Budget;
                return Ok(None);
            };
            S::exchange_native_text_state(&mut self.runtime, &mut empty).map_err(backend)?;
            step.status = if cancel.is_cancelled() {
                Cancelled
            } else if cursor
                .next
                .is_some_and(|n| n <= goal.saturating_sub(cursor.position))
            {
                Pending
            } else {
                Ready
            };
            Ok(Some(SavedCursor {
                chunk: Some(prior.and_then(|c| c.chunk).unwrap_or(chunk)),
                key,
                position: cursor.position,
                bytes,
                slot: Rc::new(empty),
                pending: Rc::new(cursor.pending),
            }))
        })();
        self.runtime.reset().map_err(PreparedChatError::Backend)?;
        if let Some(cursor) = result? {
            draft.current = None;
            draft.history.clear();
            draft.session.clone_from(&self.session_identity);
            draft.cursor = Some(cursor);
        }
        Ok(step)
    }

    /// Evaluates a complete, indivisible prepared causal input without sampling.
    /// Use for media when the executable has no incremental cursor. The caller
    /// explicitly admits the entire invocation and its final score tensor.
    /// Only an identical submitted input can reuse this result.
    pub fn prefill_exact_draft(
        &mut self,
        draft: &mut DraftPrefill<S::NativeTextState>,
        input: PreparedChatInput<'_, S::Prompt>,
        settings: PreparedChatGenerationSettings,
        max_positions: NonZeroUsize,
        retained_bytes: u64,
        cancel: &GenerationCancellationToken,
    ) -> Result<DraftProgress, PreparedChatError> {
        use DraftStatus::*;
        let mut step = DraftProgress {
            status: Unavailable,
            reused: 0,
            computed: 0,
            discarded: 0,
        };
        if cancel.is_cancelled() {
            step.status = Cancelled;
            return Ok(step);
        }
        if !self.runtime.session().has_prompt_cache_prefix_boundaries()
            || !matches!(
                S::native_text_state_support(&self.runtime),
                ControlSupport::Supported
            )
        {
            return Ok(step);
        }
        input
            .validate_session(&self.session_identity)
            .map_err(PreparedChatError::Backend)?;
        let (config, _) = self.resolve_chat_input_settings(settings, &input)?;
        if !score_eligible(&self.runtime, &config) {
            return Ok(step);
        }
        let PreparedChatInput::PreparedInput { prompt, .. } = input.into_unbound() else {
            return Ok(step);
        };
        if self
            .runtime
            .session()
            .chunkable_prefill_positions(&prompt)
            .is_some()
        {
            return Ok(step);
        }
        let Some(key) = S::draft_input_identity(&prompt).map(str::to_owned) else {
            return Ok(step);
        };
        let Some(position) = self
            .runtime
            .session()
            .prepared_prompt_positions(&prompt)
            .and_then(|n| usize::try_from(n).ok())
        else {
            return Ok(step);
        };
        if position > max_positions.get() || retained_bytes == 0 {
            step.status = Budget;
            return Ok(step);
        }
        if draft.session == self.session_identity
            && draft
                .cursor
                .as_ref()
                .is_some_and(|c| c.chunk.is_none() && c.key == key && c.bytes <= retained_bytes)
        {
            step.status = Ready;
            step.reused = position;
            return Ok(step);
        }
        self.start_independent_request()
            .map_err(PreparedChatError::Backend)?;
        let Some(estimate) = S::estimate_native_text_state(&self.runtime, None).map_err(backend)?
        else {
            return Ok(step);
        };
        if estimate.retained_bytes > retained_bytes {
            step.status = Budget;
            return Ok(step);
        }
        let mut slot = S::capture_native_text_state(&mut self.runtime).map_err(backend)?;
        if cancel.is_cancelled() {
            step.status = Cancelled;
            return Ok(step);
        }
        let result = (|| {
            let Some((pending, score_bytes)) =
                S::score_draft(&mut self.runtime, prompt).map_err(backend)?
            else {
                return Ok(None);
            };
            step.computed = position;
            let Some(bytes) = S::estimate_native_text_state(&self.runtime, None)
                .map_err(backend)?
                .and_then(|n| n.retained_bytes.checked_add(score_bytes))
                .and_then(|n| n.checked_add(key.len() as u64))
                .filter(|&n| n <= retained_bytes)
            else {
                step.status = Budget;
                return Ok(None);
            };
            S::exchange_native_text_state(&mut self.runtime, &mut slot).map_err(backend)?;
            Ok::<_, PreparedChatError>(Some(SavedCursor {
                chunk: None,
                key,
                position,
                bytes,
                slot: Rc::new(slot),
                pending: Rc::new(pending),
            }))
        })();
        self.runtime.reset().map_err(PreparedChatError::Backend)?;
        if let Some(cursor) = result? {
            step.discarded = draft.positions();
            draft.trim_to(0);
            draft.session.clone_from(&self.session_identity);
            draft.cursor = Some(cursor);
            step.status = if cancel.is_cancelled() {
                Cancelled
            } else {
                Ready
            };
        }
        Ok(step)
    }
}
