//! A terminal causal run can supply a private prefix for a new request.
use super::*;
use crate::api::{DecodingMode, DecodingState};
use oi_kit_inference_core::{refinement::PredictionScoreKind, FinishReason};

// Keep the request data needed after the speculative driver delivers its final event.
pub(in crate::api) struct PairedHandoff<'a> {
    chat: &'a crate::runtime::chat::PreparedChat,
    stops: &'a [String],
    mode: crate::api::OutputMode,
    cancellation: GenerationCancellationToken,
    control: Option<&'a oi_kit_inference_core::execution_control::GenerationControlHandle>,
    cache: Option<SpeculativePromptCache>,
    limit: u64,
}

impl<'a> PairedHandoff<'a> {
    pub(in crate::api) fn new<P, F>(
        request: &GenerationRequest<'a, P, F>,
        cache: Option<&SpeculativePromptCache>,
        limit: u64,
    ) -> Self {
        Self {
            chat: request.input.prepared_chat(),
            stops: request.caller_stop_sequences,
            mode: request.output_mode,
            cancellation: request.cancellation.clone(),
            control: request.control_handle,
            cache: cache.and_then(SpeculativePromptCache::terminal_receiver),
            limit,
        }
    }
}

/// Outcome of an opt-in transfer from generation to private prefill. Only
/// decoder state and its evaluated input IDs pass into the next generation.
/// A completed semantic tool turn can also supply typed assistant history.
pub struct DraftHandoff<T> {
    pub(super) draft: DraftPrefill<T>,
    status: DraftStatus,
    pub(in crate::api) assistant: super::tool_turn::Assistant,
}

impl<T> DraftHandoff<T> {
    /// Ready means a reusable boundary was saved. Budget, Unavailable and
    /// Cancelled leave an empty draft. Generation itself has its ordinary outcome.
    pub fn status(&self) -> DraftStatus {
        self.status
    }

    /// The actual number of evaluated positions, including any restored prefix.
    pub fn positions(&self) -> usize {
        self.draft.positions()
    }

    /// Logical decoder, token ID and retained assistant history charge.
    pub fn retained_bytes(&self) -> u64 {
        self.draft.retained_bytes() + self.assistant.bytes
    }

    /// Use the prefix directly, discarding any collected tool history.
    pub fn into_draft(self) -> DraftPrefill<T> {
        self.draft
    }

    pub(in crate::api) fn new(session: &str, interval: Option<NonZeroUsize>) -> Self {
        Self {
            draft: DraftPrefill::empty(session, interval),
            status: DraftStatus::Unavailable,
            assistant: Default::default(),
        }
    }

    // A turn is useful only when every rank can construct its next revision.
    // A decoder budget decline alone can still leave the transcript available.
    pub(in crate::api) fn settle_assistant<B: TextGenerationBackend, S: TextExecutionSession<B>>(
        &mut self,
        runtime: &ModelRuntime<B, S>,
    ) -> Result<(), PreparedChatError> {
        if !collective::agree(runtime, self.assistant.complete())? {
            self.assistant = Default::default();
        }
        Ok(())
    }

    pub(in crate::api) fn finish_paired<B, S>(
        &mut self,
        model: &LoadedModel<B, S>,
        owner: &str,
        output: &GenerationOutput,
        terminal: PairedHandoff<'_>,
    ) -> Result<(), PreparedChatError>
    where
        B: TextGenerationBackend,
        S: TextExecutionSession<B>,
    {
        self.complete(output.finish_reason());
        if output.stats().drafting.is_none() {
            return Ok(());
        }
        let PairedHandoff {
            chat,
            stops,
            mode,
            cancellation,
            control,
            cache,
            limit,
        } = terminal;
        let active = self.status != DraftStatus::Cancelled
            && !cancellation.is_cancelled()
            && !control.is_some_and(|handle| handle.cancellation().is_cancelled());
        if !collective::agree(&model.runtime, active)? {
            self.complete(FinishReason::Cancelled);
            return Ok(());
        }
        let cache = cache.as_ref();
        // Controlled speculation may have exchanged or restored a branch.
        // Parse just the final canonical IDs without callback delivery or model work.
        let assistant = if mode == crate::api::OutputMode::Semantic && limit > 0 {
            super::tool_turn::Assistant::from_output(model, chat, stops, output, limit)
        } else {
            Ok(Default::default())
        };
        self.assistant = model.runtime.finish_text_preparation(
            oi_kit_inference_core::run_preparation::TextPreparationStage::Delivery,
            assistant,
            PreparedChatError::Backend,
        )?;
        self.settle_assistant(&model.runtime)?;
        let saved = cache.and_then(SpeculativePromptCache::take_terminal);
        let budget = !cache.is_some_and(SpeculativePromptCache::terminal_over_budget)
            && saved
                .as_ref()
                .is_none_or(|(_, _, _, bytes)| *bytes <= limit - self.assistant.bytes);
        if !collective::agree(&model.runtime, budget)? {
            self.status = DraftStatus::Budget;
            return Ok(());
        }
        if !collective::agree(&model.runtime, saved.is_some())? {
            return Ok(());
        }
        let (saved, media, prefix, bytes) = saved.expect("agreed export");
        let sequence = Sequence {
            media,
            ids: &prefix,
        };
        if model.runtime.session().requires_draft_agreement()
            && !model
                .runtime
                .session()
                .agree_draft_span(collective::sequence_span(
                    sequence,
                    sequence.base(),
                    prefix.len(),
                    0,
                ))
                .map_err(PreparedChatError::Backend)?
        {
            return Ok(());
        }
        self.draft.tokens = prefix;
        self.draft.current = Some(Boundary {
            media,
            position: media.map_or(0, |m| m.positions) + self.draft.tokens.len(),
            bytes,
            state: Payload::Paired {
                owner: owner.to_owned(),
                cache: saved,
            },
        });
        self.status = DraftStatus::Ready;
        Ok(())
    }

    pub(in crate::api) fn complete(&mut self, reason: FinishReason) {
        if reason == FinishReason::Cancelled {
            self.status = DraftStatus::Cancelled;
            self.draft.trim_to(0);
        }
        if self.status == DraftStatus::Cancelled || !self.assistant.complete() {
            self.assistant = Default::default();
        }
    }
}

// Input and output have separate owners. A store hit can supersede the
// input without preventing the newly completed run from being retained.
pub(in crate::api) struct DraftIo<'a, B: TextGenerationBackend, S: TextExecutionSession<B>> {
    pub input: Option<&'a mut dyn Candidate<B, S>>,
    pub output: Option<&'a mut dyn Retain<B, S>>,
}

pub(in crate::api) trait Retain<B: TextGenerationBackend, S: TextExecutionSession<B>> {
    fn event(&mut self, event: &SemanticEvent);
    fn cancel(&mut self);
    fn start(
        &mut self,
        runtime: &mut ModelRuntime<B, S>,
        config: &TextGenerationConfig,
        input: &PreparedChatInput<'_, S::Prompt>,
    ) -> Result<(), PreparedChatError>;
    fn finish(
        &mut self,
        runtime: &mut ModelRuntime<B, S>,
        decoding: DecodingState,
        generated: &[u32],
    ) -> Result<(), PreparedChatError>;
}

pub(in crate::api) struct Transfer<T> {
    pub handoff: DraftHandoff<T>,
    limit: u64,
    empty: Option<T>,
    prompt: Vec<u32>,
    media: Option<DraftMediaPrefix>,
    started: bool,
    staging_bytes: u64,
}

impl<T> Transfer<T> {
    pub(in crate::api) fn new(session: &str, draft: &DraftPrefill<T>, limit: u64) -> Self {
        Self {
            handoff: DraftHandoff::new(session, draft.interval),
            limit,
            empty: None,
            prompt: Vec::new(),
            media: None,
            started: false,
            staging_bytes: 0,
        }
    }
}

pub(in crate::api) fn eligible<B: TextGenerationBackend, S: TextExecutionSession<B>>(
    runtime: &ModelRuntime<B, S>,
    config: &TextGenerationConfig,
    media: bool,
) -> bool {
    runtime.session().generation_score_kind() == PredictionScoreKind::CausalConditional
        && if media {
            score_eligible(runtime, config) && collective::eligible_config(runtime, config)
        } else if runtime.session().collective_draft() {
            collective::eligible_config(runtime, config)
        } else {
            AttachedPromptCache::eligible(runtime, config)
        }
}

fn supported<B, S>(runtime: &ModelRuntime<B, S>, media: bool) -> bool
where
    B: TextGenerationBackend,
    S: TextExecutionSession<B> + NativeTextStateSession<B> + AutomaticPromptCacheSession<B>,
{
    (runtime.session().collective_draft()
        || runtime.session().has_prompt_cache_prefix_boundaries()
        || media && runtime.session().has_draft_cursor())
        && matches!(
            S::native_text_state_support(runtime),
            ControlSupport::Supported
        )
}

impl<B, S> Retain<B, S> for Transfer<S::NativeTextState>
where
    B: TextGenerationBackend,
    S: TextExecutionSession<B> + NativeTextStateSession<B> + AutomaticPromptCacheSession<B>,
{
    fn cancel(&mut self) {
        self.handoff.complete(FinishReason::Cancelled);
    }

    fn event(&mut self, event: &SemanticEvent) {
        self.handoff.assistant.record(event, self.limit);
        // Keep a usable transcript when the state and the assistant message
        // cannot both fit. Explicit control makes the same choice at completion.
        if self.handoff.assistant.bytes > self.limit - self.staging_bytes {
            self.handoff.status = DraftStatus::Budget;
            self.empty = None;
            self.prompt = Vec::new();
            self.staging_bytes = 0;
        }
    }

    fn start(
        &mut self,
        runtime: &mut ModelRuntime<B, S>,
        config: &TextGenerationConfig,
        input: &PreparedChatInput<'_, S::Prompt>,
    ) -> Result<(), PreparedChatError> {
        let media;
        let ids = match input {
            PreparedChatInput::TokenIds { token_ids, .. } => token_ids.as_slice(),
            PreparedChatInput::PreparedInput { prompt, .. } => {
                let Some(input) = runtime.session().draft_media_input(prompt) else {
                    return Ok(());
                };
                self.media = Some(input.prefix);
                media = input.tokens;
                &media
            }
            _ => return Ok(()),
        };
        if !eligible(runtime, config, self.media.is_some())
            || !supported(runtime, self.media.is_some())
        {
            return Ok(());
        }
        self.started = true;
        // A collective copy is admitted by all ranks at completion. Never
        // change the order of collectives on a local budget decline.
        if runtime.session().collective_draft() {
            if fits(0, ids.len(), self.limit) {
                self.prompt = ids.to_vec();
                self.staging_bytes = ids.len() as u64 * 4;
            } else {
                self.handoff.status = DraftStatus::Budget;
            }
            return Ok(());
        }
        // Capture the empty slot before importing a store or draft hit. At
        // completion the live tensors can move into it without a second copy.
        let Some(cost) = S::estimate_native_text_state(runtime, None).map_err(backend)? else {
            return Ok(());
        };
        if !fits(cost.retained_bytes, ids.len(), self.limit) {
            self.handoff.status = DraftStatus::Budget;
            return Ok(());
        }
        self.staging_bytes = cost.retained_bytes + ids.len() as u64 * 4;
        self.empty = Some(S::capture_native_text_state(runtime).map_err(backend)?);
        self.prompt = ids.to_vec();
        Ok(())
    }

    fn finish(
        &mut self,
        runtime: &mut ModelRuntime<B, S>,
        decoding: DecodingState,
        generated: &[u32],
    ) -> Result<(), PreparedChatError> {
        self.handoff.settle_assistant(runtime)?;
        if self.empty.is_some()
            || runtime.session().collective_draft() && collective::agree(runtime, self.started)?
        {
            retain(
                runtime,
                &mut self.handoff,
                self.limit,
                Sequence {
                    media: self.media,
                    ids: &self.prompt,
                },
                generated,
                decoding,
                self.empty.take(),
            )?;
        }
        Ok(())
    }
}

fn fits(bytes: u64, positions: usize, limit: u64) -> bool {
    limit
        .checked_sub(bytes)
        .is_some_and(|remaining| positions as u64 <= remaining / 4)
}

pub(in crate::api) fn retain<B, S>(
    runtime: &mut ModelRuntime<B, S>,
    result: &mut DraftHandoff<S::NativeTextState>,
    limit: u64,
    prompt: Sequence<'_>,
    generated: &[u32],
    decoding: DecodingState,
    empty: Option<S::NativeTextState>,
) -> Result<(), PreparedChatError>
where
    B: TextGenerationBackend,
    S: TextExecutionSession<B> + NativeTextStateSession<B> + AutomaticPromptCacheSession<B>,
{
    use oi_kit_inference_core::run_preparation::TextPreparationStage::Request;
    let collective = runtime.session().collective_draft();
    // A terminal causal prediction leaves its final sample pending.
    let Some((_, evaluated)) = generated.split_last() else {
        return Ok(());
    };
    let available = decoding.active == DecodingMode::Autoregressive
        && decoding.acknowledgement.is_none()
        && supported(runtime, prompt.media.is_some());
    let n = prompt.base() + prompt.ids.len() + evaluated.len();
    let local = if available {
        S::estimate_native_text_state(runtime, None).map_err(backend)
    } else {
        Ok(None)
    };
    let estimate = if collective {
        runtime.finish_text_preparation_cancellable(Request, local, PreparedChatError::Backend)?
    } else {
        local?
    };
    let Some(cost) = estimate else { return Ok(()) };
    let bytes = cost.retained_bytes.checked_add(prompt.bytes(n));
    let admitted = result.status != DraftStatus::Budget
        && bytes.is_some_and(|n| n <= limit - result.assistant.bytes);
    if !collective::agree(runtime, admitted)? {
        result.status = DraftStatus::Budget;
        return Ok(());
    }
    let prefix = [prompt.ids, evaluated].concat();
    if collective
        && !runtime
            .session()
            .agree_draft_span(collective::sequence_span(
                Sequence {
                    media: prompt.media,
                    ids: &prefix,
                },
                prompt.base() + prompt.ids.len(),
                n,
                n,
            ))
            .map_err(PreparedChatError::Backend)?
    {
        return Ok(());
    }
    let state = match empty {
        Some(mut slot) => {
            S::exchange_native_text_state(runtime, &mut slot).map_err(backend)?;
            slot
        }
        // Explicit control can request retention for the first time at
        // completion, when there is no pre-reserved empty slot.
        None => {
            let copy = S::capture_native_text_state(runtime).map_err(backend);
            if collective {
                let slot =
                    runtime.finish_text_preparation(Request, copy, PreparedChatError::Backend)?;
                let reset = runtime.reset().map_err(PreparedChatError::Backend);
                runtime.finish_text_preparation(Request, reset, PreparedChatError::Backend)?;
                slot
            } else {
                let slot = copy?;
                runtime.reset().map_err(PreparedChatError::Backend)?;
                slot
            }
        }
    };
    result.draft.tokens = Rc::new(prefix);
    result.draft.current = Some(Boundary {
        media: prompt.media,
        position: n,
        bytes: bytes.expect("admitted"),
        state: Payload::Native(Rc::new(state)),
    });
    result.status = DraftStatus::Ready;
    Ok(())
}
