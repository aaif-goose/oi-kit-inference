//! Private target and assistant frontiers scoped to a planning owner.
use super::*;

impl<B, S> LoadedModel<B, S>
where
    B: crate::runtime::speculative::SpeculativeBatchBackend<S>,
    S: TextExecutionSession<B> + NativeTextStateSession<B> + AutomaticPromptCacheSession<B>,
{
    fn run_paired_prefill(
        &mut self,
        source: oi_kit_inference_core::SpeculativeDraft<'_, B::Drafter>,
        input: PreparedChatInput<'_, S::Prompt>,
        settings: PreparedChatGenerationSettings,
        cancel: &GenerationCancellationToken,
        cache: &SpeculativePromptCache,
    ) -> Result<oi_kit_inference_runtime::speculative::PrefillOnly, PreparedChatError> {
        use oi_kit_inference_core::SpeculativeDraft;
        let mut driver = oi_kit_inference_runtime::speculative::PrefillOnly::default();
        let target = matches!(source, SpeculativeDraft::Target);
        let shared = matches!(source, SpeculativeDraft::SharedBackbone)
            || target && self.runtime.session().decoding_capabilities().speculation;
        let lanes = self.prepare_speculative_lanes(
            vec![crate::api::PreparedChatSpeculativeBatchLane {
                input,
                settings,
                caller_stop_sequences: &[],
                cancellation: cancel.clone(),
                control_handle: None,
                on_event: Box::new(|_| {}),
            }],
            crate::api::loaded::source_scheduler(settings),
            None,
            shared,
            target,
            None,
            Some(cache),
        )?;
        let result = crate::runtime::speculative::execute_speculative_batch(
            &mut self.runtime,
            source,
            lanes,
            &mut driver,
        );
        self.start_independent_request()
            .map_err(PreparedChatError::Backend)?;
        result.map_err(crate::api::loaded::map_speculative_batch_error)?;
        Ok(driver)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::api) fn exact_paired(
        &mut self,
        owner: &str,
        source: oi_kit_inference_core::SpeculativeDraft<'_, B::Drafter>,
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
        if !(self.runtime.session().has_prompt_cache_prefix_boundaries()
            || self.runtime.session().has_draft_cursor())
            || self.prompt_cache_store.is_some()
            || self.runtime.session().active_parameter_overlay().is_some()
            || self.runtime.session().generation_score_kind()
                != oi_kit_inference_core::refinement::PredictionScoreKind::CausalConditional
        {
            return Ok(step);
        }
        input
            .validate_session(&self.session_identity)
            .map_err(PreparedChatError::Backend)?;
        self.resolve_chat_input_settings(settings, &input)?;
        let input = input.into_unbound();
        let PreparedChatInput::PreparedInput { prompt, .. } = &input else {
            return Ok(step);
        };
        let Some(key) = S::draft_input_identity(prompt) else {
            return Ok(step);
        };
        let Some(n) = self
            .runtime
            .session()
            .prepared_prompt_positions(prompt)
            .and_then(|n| usize::try_from(n).ok())
        else {
            return Ok(step);
        };
        if n > max_positions.get() || retained_bytes == 0 {
            step.status = Budget;
            return Ok(step);
        }
        if draft.session == self.session_identity
            && draft.retained_bytes() <= retained_bytes
            && matches!(draft.current.as_ref().map(|b|&b.state),Some(Payload::Paired{owner:source,cache}) if source==owner && cache.exact_input()==Some((key,n)))
        {
            step.status = Ready;
            step.reused = n;
            return Ok(step);
        }
        let mut cache = SpeculativePromptCache::private_exact(retained_bytes, key.to_owned(), n);
        let driver = self.run_paired_prefill(source, input, settings, cancel, &cache)?;
        if let Some((computed, _)) = driver.progress {
            step.computed = computed;
            if cache.over_budget() {
                step.status = Budget;
            }
            if let Some((saved, bytes)) = cache.finish_prefix() {
                if saved != n || computed != n {
                    return Err(PreparedChatError::Alignment {
                        actual: computed,
                        expected: n as u64,
                    });
                }
                step.discarded = draft.positions();
                draft.trim_to(0);
                draft.session.clone_from(&self.session_identity);
                draft.current = Some(Boundary {
                    media: None,
                    position: 0,
                    state: Payload::Paired {
                        owner: owner.to_owned(),
                        cache,
                    },
                    bytes,
                });
                step.status = Ready;
            }
        }
        if cancel.is_cancelled() {
            step.status = Cancelled;
        }
        Ok(step)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::api) fn advance_paired(
        &mut self,
        owner: &str,
        store: Option<&SpeculativePromptCache>,
        source: oi_kit_inference_core::SpeculativeDraft<'_, B::Drafter>,
        draft: &mut DraftPrefill<S::NativeTextState>,
        input: PreparedChatInput<'_, S::Prompt>,
        settings: PreparedChatGenerationSettings,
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
        use oi_kit_inference_core::run_preparation::TextPreparationStage::Request;
        let partitioned = self.runtime.session().requires_draft_agreement();
        if !collective::agree(&self.runtime, !cancel.is_cancelled())? {
            step.status = Cancelled;
            return Ok(step);
        }
        let local = (|| {
            if !(self.runtime.session().has_prompt_cache_prefix_boundaries()
                || self.runtime.session().has_draft_cursor()
                || partitioned)
                || self.runtime.session().active_parameter_overlay().is_some()
                || self.runtime.session().generation_score_kind()
                    != oi_kit_inference_core::refinement::PredictionScoreKind::CausalConditional
                || self.prompt_cache_store.is_some()
            {
                return Ok(None);
            }
            input
                .validate_session(&self.session_identity)
                .map_err(PreparedChatError::Backend)?;
            let input = self.tokenize_rendered_input(input)?.into_unbound();
            self.resolve_chat_input_settings(settings, &input)?;
            let (media, positions) = match &input {
                PreparedChatInput::TokenIds { token_ids, .. } => (None, token_ids.len()),
                PreparedChatInput::PreparedInput { prompt, .. } => {
                    let Some(media) = self.runtime.session().draft_media_input(prompt) else {
                        return Ok(None);
                    };
                    let positions = Sequence::media(&media).positions();
                    (Some(media), positions)
                }
                _ => return Ok(None),
            };
            if partitioned && !collective::fits_invocation(&self.runtime, positions) {
                return Ok(None);
            }
            Ok(Some((input, media)))
        })();
        let Some((input, media)) = self.runtime.finish_text_preparation_cancellable(
            Request,
            local,
            PreparedChatError::Backend,
        )?
        else {
            return Ok(step);
        };
        let sequence = match (&input, &media) {
            (_, Some(media)) => Sequence::media(media),
            (PreparedChatInput::TokenIds { token_ids, .. }, _) => Sequence::text(token_ids),
            _ => unreachable!("admitted draft input"),
        };
        let span = draft.plan(&self.session_identity, Some(owner), sequence, limits, false);
        if partitioned {
            let (chunk, _) = draft.next_chunk(span.start, limits.chunk);
            let end = span.goal.min(span.start.saturating_add(chunk.get()));
            if !self
                .runtime
                .session()
                .agree_draft_span(collective::sequence_span(
                    sequence, span.start, end, span.goal,
                ))
                .map_err(PreparedChatError::Backend)?
            {
                step.discarded = span.discarded + draft.positions();
                draft.trim_to(0);
                return Ok(step);
            }
        }
        if span.start < sequence.base() {
            step.discarded = span.discarded;
            return Ok(step);
        }
        let base = sequence.base();
        let token_ids = sequence.ids;
        let store = store.filter(|_| !partitioned && sequence.media.is_none());
        step.discarded = span.discarded;
        let goal = span.goal;
        if let Some((cache, n, bytes)) = store.and_then(|cache| {
            cache.borrow_prefix(
                &self.session_identity,
                &token_ids[..goal],
                draft.positions(),
                limits.retained_bytes,
            )
        }) {
            draft.install(
                &self.session_identity,
                token_ids,
                0,
                Boundary {
                    media: None,
                    position: n,
                    state: Payload::Paired {
                        owner: owner.to_owned(),
                        cache,
                    },
                    bytes,
                },
                draft.interval.is_some(),
                limits.retained_bytes,
            );
        }
        let matched = draft.positions();
        if matched >= goal {
            step.status = Ready;
            step.reused = matched;
            return Ok(step);
        }
        let (chunk, checkpoint) = draft.next_chunk(matched, limits.chunk);
        let end = goal.min(matched.saturating_add(chunk.get()));
        let prior = draft.current.as_ref().and_then(|b| match &b.state {
            Payload::Paired { cache, .. } => Some(cache),
            _ => None,
        });
        let index_bytes = sequence.bytes(end);
        let budget = limits.retained_bytes.checked_sub(index_bytes);
        if !collective::agree(&self.runtime, budget.is_some())? {
            step.status = Budget;
            return Ok(step);
        };
        let budget = budget.expect("admitted");
        let mut cache = match prior {
            Some(previous) => {
                let Some(extension) = SpeculativePromptCache::private_extension(budget, previous)
                else {
                    return Ok(step);
                };
                extension
            }
            None => SpeculativePromptCache::private_prefix(budget, None),
        };
        let driver = self.run_paired_prefill(
            source,
            PreparedChatInput::token_ids(
                input.prepared_chat(),
                token_ids[matched - base..end - base].to_vec(),
            ),
            settings,
            cancel,
            &cache,
        )?;
        if let Some((computed, reused)) = driver.progress {
            step.computed = computed;
            step.reused = reused;
            let published = cache.finish_prefix();
            if !collective::agree(&self.runtime, !cache.over_budget())? {
                step.status = Budget;
            } else if collective::agree(&self.runtime, published.is_some())? {
                let (saved, bytes) = published.expect("agreed publication");
                if saved != end || reused != matched || computed != end - matched {
                    return Err(PreparedChatError::Alignment {
                        actual: computed,
                        expected: (end - matched) as u64,
                    });
                }
                let bytes = bytes + index_bytes;
                draft.install(
                    &self.session_identity,
                    token_ids,
                    matched,
                    Boundary {
                        media: sequence.media,
                        position: end,
                        bytes,
                        state: Payload::Paired {
                            owner: owner.to_owned(),
                            cache,
                        },
                    },
                    checkpoint,
                    limits.retained_bytes,
                );
                step.status = if end == goal { Ready } else { Pending };
            }
        }
        if !collective::agree(&self.runtime, !cancel.is_cancelled())? {
            step.status = Cancelled;
        }
        Ok(step)
    }
}
