//! A terminal causal run can supply a private prefix for a new request.
use super::*;
use crate::api::{DecodingMode, DecodingState};
use oi_kit_inference_core::{refinement::PredictionScoreKind, FinishReason};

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
        ids: &[u32],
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
    staging_bytes: u64,
}

impl<T> Transfer<T> {
    pub(in crate::api) fn new(session: &str, draft: &DraftPrefill<T>, limit: u64) -> Self {
        Self {
            handoff: DraftHandoff::new(session, draft.interval),
            limit,
            empty: None,
            prompt: Vec::new(),
            staging_bytes: 0,
        }
    }
}

pub(in crate::api) fn eligible<B: TextGenerationBackend, S: TextExecutionSession<B>>(
    runtime: &ModelRuntime<B, S>,
    config: &TextGenerationConfig,
) -> bool {
    AttachedPromptCache::eligible(runtime, config)
        && !runtime.session().collective_draft()
        && runtime.session().generation_score_kind() == PredictionScoreKind::CausalConditional
}

fn supported<B, S>(runtime: &ModelRuntime<B, S>) -> bool
where
    B: TextGenerationBackend,
    S: TextExecutionSession<B> + NativeTextStateSession<B> + AutomaticPromptCacheSession<B>,
{
    runtime.session().has_prompt_cache_prefix_boundaries()
        && !runtime.session().has_draft_cursor()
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
        ids: &[u32],
    ) -> Result<(), PreparedChatError> {
        if !eligible(runtime, config) || !supported(runtime) {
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
        if !self.handoff.assistant.complete() {
            self.handoff.assistant = Default::default();
        }
        if let Some(empty) = self.empty.take() {
            retain(
                runtime,
                &mut self.handoff,
                self.limit,
                &self.prompt,
                generated,
                decoding,
                Some(empty),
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
    prompt: &[u32],
    generated: &[u32],
    decoding: DecodingState,
    empty: Option<S::NativeTextState>,
) -> Result<(), PreparedChatError>
where
    B: TextGenerationBackend,
    S: TextExecutionSession<B> + NativeTextStateSession<B> + AutomaticPromptCacheSession<B>,
{
    // One causal prediction consumes the prompt, each later prediction
    // consumes its predecessor. The terminal choice (even EOS) remains pending.
    let Some((_, evaluated)) = generated.split_last() else {
        return Ok(());
    };
    if decoding.active != DecodingMode::Autoregressive
        || decoding.acknowledgement.is_some()
        || !supported(runtime)
    {
        return Ok(());
    }
    let Some(cost) = S::estimate_native_text_state(runtime, None).map_err(backend)? else {
        return Ok(());
    };
    let n = prompt.len() + evaluated.len();
    if !fits(cost.retained_bytes, n, limit - result.assistant.bytes) {
        result.status = DraftStatus::Budget;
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
            let slot = S::capture_native_text_state(runtime).map_err(backend)?;
            runtime.reset().map_err(PreparedChatError::Backend)?;
            slot
        }
    };
    result.draft.tokens = Rc::new([prompt, evaluated].concat());
    result.draft.current = Some(Boundary {
        position: n,
        bytes: cost.retained_bytes + n as u64 * 4,
        state: Payload::Native(Rc::new(state)),
    });
    result.status = DraftStatus::Ready;
    Ok(())
}
