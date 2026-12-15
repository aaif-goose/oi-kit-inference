//! Caller-owned, in-process prompt prefixes. Only Send may enter the token driver.
pub(super) mod collective;
pub(super) mod handoff;
mod paired;
mod prepared;
pub(super) mod tool_turn;
use super::{
    loaded::map_controlled_generation_error,
    prompt_cache::{AttachedPromptCache, PromptCacheRun},
    GenerationOutput, GenerationRequest, LoadedModel, PreparedChatError,
    PreparedChatGenerationSettings, PreparedChatInput, PromptCacheStats,
};
use crate::runtime::chat::constraints::ConstraintController;
pub use handoff::DraftHandoff;
use oi_kit_inference_core::{
    backend::{DraftMediaInput, DraftMediaPrefix},
    execution_control::{ControlSupport, NativeTextStateSession},
    AutomaticPromptCacheSession, BackendFailure, ControlledTextGeneration,
    GenerationCancellationToken, ModelRuntime, PrefillChunkPolicy, SemanticEvent,
    TextExecutionSession, TextGenerationBackend, TextGenerationConfig,
};
use oi_kit_inference_runtime::speculative::prompt_cache::SpeculativePromptCache;
use std::{collections::VecDeque, num::NonZeroUsize, rc::Rc, time::Instant};
pub use tool_turn::{
    MultimodalToolRevision, ToolResult, ToolResultRevision, ToolTurn, ToolTurnError,
};

fn supports_native_draft<B, S>(runtime: &ModelRuntime<B, S>) -> bool
where
    B: TextGenerationBackend,
    S: TextExecutionSession<B> + NativeTextStateSession<B> + AutomaticPromptCacheSession<B>,
{
    (runtime.session().collective_draft()
        || runtime.session().has_prompt_cache_prefix_boundaries()
        || runtime.session().has_draft_cursor())
        && matches!(
            S::native_text_state_support(runtime),
            ControlSupport::Supported
        )
}

/// Caller-owned prefix bound to one loaded execution. Drop to release its state.
/// Fork explicitly through the model so that the session can admit the copy.
pub struct DraftPrefill<T> {
    session: String,
    // Every checkpoint lies on the same prefix. Forks share this index until
    // an edit or append diverges, independently of native slot ownership.
    tokens: Rc<Vec<u32>>,
    current: Option<Boundary<T>>,
    cursor: Option<SavedCursor<T>>,
    pub(super) interval: Option<NonZeroUsize>,
    // All boundaries belong to one lineage, ordered by increasing length.
    history: VecDeque<Boundary<T>>,
}

// Cursor snapshots include ingress and the request-local decoder schedule.
// Never use token-only matches to restore them.
struct SavedCursor<T> {
    // A whole-input score handoff has no pending chunk schedule.
    chunk: Option<NonZeroUsize>,
    key: String,
    position: usize,
    bytes: u64,
    slot: Rc<T>,
    pending: Rc<dyn std::any::Any>,
}

impl<T> Clone for SavedCursor<T> {
    fn clone(&self) -> Self {
        Self {
            chunk: self.chunk,
            key: self.key.clone(),
            position: self.position,
            bytes: self.bytes,
            slot: self.slot.clone(),
            pending: self.pending.clone(),
        }
    }
}

enum Payload<T> {
    Native(Rc<T>),
    Paired {
        owner: String,
        cache: SpeculativePromptCache,
    },
}

/// Text positions start after any immutable processor input. Only the
/// literal tail is compared as tokens or sent to a text invocation.
#[derive(Clone, Copy)]
pub(super) struct Sequence<'a> {
    pub(super) media: Option<DraftMediaPrefix>,
    pub(super) ids: &'a [u32],
}

impl<'a> Sequence<'a> {
    pub(super) fn text(ids: &'a [u32]) -> Self {
        Self { media: None, ids }
    }

    pub(super) fn media(input: &'a DraftMediaInput) -> Self {
        Self {
            media: Some(input.prefix),
            ids: &input.tokens,
        }
    }

    fn base(self) -> usize {
        self.media.map_or(0, |m| m.positions)
    }

    pub(super) fn positions(self) -> usize {
        self.base() + self.ids.len()
    }

    fn bytes(self, end: usize) -> u64 {
        let metadata = self
            .media
            .map_or(0, |_| std::mem::size_of::<DraftMediaPrefix>() as u64);
        metadata + (end - self.base()) as u64 * 4
    }
}

struct Boundary<T> {
    media: Option<DraftMediaPrefix>,
    position: usize,
    state: Payload<T>,
    bytes: u64,
}

impl<T> Boundary<T> {
    fn text_len(&self) -> usize {
        self.position - self.media.map_or(0, |m| m.positions)
    }

    // The active boundary pays for the shared index. History only pays for state.
    fn state_bytes(&self) -> u64 {
        self.bytes - (self.text_len() as u64) * 4
    }
}

impl<T> Clone for Boundary<T> {
    fn clone(&self) -> Self {
        Self {
            media: self.media,
            position: self.position,
            state: match &self.state {
                Payload::Native(slot) => Payload::Native(slot.clone()),
                Payload::Paired { owner, cache } => Payload::Paired {
                    owner: owner.clone(),
                    cache: cache.clone(),
                },
            },
            bytes: self.bytes,
        }
    }
}

// Every incremental route matches the submitted render before scheduling work.
// Local single-slot execution can defer eviction until growth is admitted.
struct DraftSpan {
    start: usize,
    goal: usize,
    discarded: usize,
}

impl<T> DraftPrefill<T> {
    fn plan(
        &mut self,
        session: &str,
        owner: Option<&str>,
        sequence: Sequence<'_>,
        limits: DraftPrefillLimits,
        defer_eviction: bool,
    ) -> DraftSpan {
        let previous = self.positions();
        let goal = sequence.positions().saturating_sub(limits.tail.get());
        let matched = if self.session == session && self.paired_owner() == owner {
            self.matching_up_to(sequence, goal)
        } else {
            0
        };
        if !defer_eviction || self.interval.is_some() || goal == 0 || self.cursor.is_some() {
            self.rewind(matched);
            self.trim_to(limits.retained_bytes);
        }
        DraftSpan {
            start: matched.min(self.positions()),
            goal,
            discarded: previous - self.positions(),
        }
    }

    fn install(
        &mut self,
        session: &str,
        ids: &[u32],
        matched: usize,
        boundary: Boundary<T>,
        checkpoint: bool,
        limit: u64,
    ) {
        if checkpoint {
            if let Some(prior) = self.current.take() {
                self.history.push_back(prior);
            }
        }
        self.reserve_history(limit - boundary.bytes);
        self.session = session.to_owned();
        self.cursor = None;
        self.update_index(ids, matched, boundary);
    }

    fn empty(session: &str, interval: Option<NonZeroUsize>) -> Self {
        Self {
            session: session.to_owned(),
            tokens: Rc::default(),
            current: None,
            cursor: None,
            interval,
            history: VecDeque::new(),
        }
    }

    /// Completed decoder positions including any ordinary store hit.
    pub fn positions(&self) -> usize {
        if let Some(cursor) = &self.cursor {
            return cursor.position;
        }
        self.current.as_ref().map_or(0, |b| match &b.state {
            Payload::Paired { cache, .. } => cache.exact_input().map_or(b.position, |(_, n)| n),
            _ => b.position,
        })
    }
    /// Logical state and prefix bytes across all retained boundaries.
    /// Includes shared payloads, excludes allocator overhead.
    pub fn retained_bytes(&self) -> u64 {
        if let Some(cursor) = &self.cursor {
            return cursor.bytes;
        }
        self.current.as_ref().map_or(0, |b| b.bytes)
            + self.history.iter().map(Boundary::state_bytes).sum::<u64>()
    }
    /// Longest usable complete boundary in this value for the submitted IDs.
    pub fn matching_positions(&self, tokens: &[u32]) -> usize {
        self.matching_sequence(Sequence::text(tokens))
    }

    fn matching_sequence(&self, sequence: Sequence<'_>) -> usize {
        self.matching_up_to(sequence, sequence.positions().saturating_sub(1))
    }

    fn matching_up_to(&self, sequence: Sequence<'_>, goal: usize) -> usize {
        if goal < sequence.base() || self.current.as_ref().and_then(|b| b.media) != sequence.media {
            return 0;
        }
        let common = self
            .tokens
            .iter()
            .zip(sequence.ids)
            .take(goal - sequence.base())
            .take_while(|(a, b)| a == b)
            .count();
        self.current
            .iter()
            .chain(self.history.iter().rev())
            .find(|b| b.position <= sequence.base() + common)
            .map_or(0, |b| b.position)
    }

    /// Evict oldest checkpoints first, then the active prefix if necessary.
    /// Returns the remaining logical charge. Zero clears all state.
    pub fn trim_to(&mut self, limit: u64) -> u64 {
        let mut bytes = self.retained_bytes();
        while bytes > limit {
            if let Some(old) = self.history.pop_front() {
                bytes -= old.state_bytes();
            } else {
                self.current = None;
                self.tokens = Rc::default();
                self.cursor = None;
                return 0;
            }
        }
        bytes
    }

    fn next_chunk(&self, matched: usize, limit: NonZeroUsize) -> (NonZeroUsize, bool) {
        let mut chunk_limit = limit;
        let mut checkpoint = false;
        if let Some(interval) = self.interval {
            let last = self.history.back().map_or(0, |b| b.position);
            let distance = matched - last;
            checkpoint = distance >= interval.get();
            let until_next = if checkpoint {
                interval
            } else {
                NonZeroUsize::new(interval.get() - distance).expect("positive distance")
            };
            chunk_limit = chunk_limit.min(until_next);
        }
        (chunk_limit, checkpoint)
    }

    fn paired_owner(&self) -> Option<&str> {
        match &self.current.as_ref()?.state {
            Payload::Paired { owner, .. } => Some(owner),
            _ => None,
        }
    }

    pub(super) fn send_cache(
        &mut self,
        session: &str,
        owner: &str,
        store: Option<SpeculativePromptCache>,
    ) -> Option<SpeculativePromptCache> {
        let Some(paired) = self.paired_owner() else {
            return store;
        };
        if self.session != session || paired != owner {
            self.trim_to(0);
            return store;
        }
        let cache = Some(
            store
                .unwrap_or_else(|| SpeculativePromptCache::new(0))
                .with_prefixes(self.current.iter().chain(&self.history).filter_map(|b| {
                    match &b.state {
                        Payload::Paired { cache, .. } => Some(cache),
                        _ => None,
                    }
                }))
                .with_lineage(self.tokens.clone()),
        );
        self.trim_to(0);
        cache
    }

    fn rewind(&mut self, matched: usize) {
        self.cursor = None;
        while self.positions() > matched {
            self.current = self.history.pop_back();
        }
        self.truncate_index();
    }

    fn truncate_index(&mut self) {
        let n = self.current.as_ref().map_or(0, Boundary::text_len);
        if n == 0 {
            self.tokens = Rc::default();
        } else if n < self.tokens.len() {
            if let Some(tokens) = Rc::get_mut(&mut self.tokens) {
                tokens.truncate(n);
            } else {
                self.tokens = Rc::new(self.tokens[..n].to_vec());
            }
        }
    }

    fn update_index(&mut self, tokens: &[u32], matched: usize, boundary: Boundary<T>) {
        if matched == 0 {
            self.tokens = Rc::new(tokens[..boundary.text_len()].to_vec());
        } else if boundary.position > matched {
            let index = Rc::make_mut(&mut self.tokens);
            index.extend_from_slice(&tokens[index.len()..boundary.text_len()]);
        }
        self.current = Some(boundary);
    }

    // Reserve room for the new active slot before detaching its predecessor.
    fn reserve_history(&mut self, allowance: u64) {
        let mut bytes: u64 = self.history.iter().map(Boundary::state_bytes).sum();
        while bytes > allowance {
            bytes -= self
                .history
                .pop_front()
                .expect("nonempty history")
                .state_bytes();
        }
    }
}

/// Per-value admission and scheduling policy. Clients own lifetime and aggregate budgets.
#[derive(Clone, Copy, Debug)]
pub struct DraftPrefillLimits {
    /// Maximum logical retained bytes, including all managed checkpoints.
    pub retained_bytes: u64,
    /// Maximum decoder positions advanced per call.
    pub chunk: NonZeroUsize,
    /// Leave at least this many tokens for edits and final scoring.
    pub tail: NonZeroUsize,
}

/// Result of a single cooperative prefill operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftStatus {
    /// More work is available for this render.
    Pending,
    /// Only the reserved suffix remains.
    Ready,
    /// No independently reusable boundary for this input and execution.
    Unavailable,
    /// The caller cancelled this revision.
    Cancelled,
    /// State does not fit the caller's retention limit.
    Budget,
}

/// Work attributable to one advance. A cache restore is not new prefill work.
#[derive(Clone, Copy, Debug)]
pub struct DraftProgress {
    /// Whether another call can make progress.
    pub status: DraftStatus,
    /// Positions from the prior value or store.
    pub reused: usize,
    /// Actual completed decoder positions in this operation.
    pub computed: usize,
    /// Prior positions invalidated by an edit.
    pub discarded: usize,
}

fn backend<E: oi_kit_inference_nn::ClassifiedError + std::error::Error + Send + Sync + 'static>(
    error: E,
) -> PreparedChatError {
    PreparedChatError::Backend(BackendFailure::classified(error))
}

// A draft is local to the model worker. A sole owner can move the saved
// slot straight into execution. On divergence the runtime forks catalogs and
// isolates writes while retaining immutable tensor roots.
fn writable_slot<
    B: TextGenerationBackend,
    S: NativeTextStateSession<B> + TextExecutionSession<B>,
>(
    runtime: &mut ModelRuntime<B, S>,
    slot: Rc<S::NativeTextState>,
) -> Result<S::NativeTextState, PreparedChatError> {
    if runtime.session().collective_draft() {
        return S::copy_native_text_state(runtime, &slot).map_err(backend);
    }
    match Rc::try_unwrap(slot) {
        Ok(slot) => Ok(slot),
        Err(shared) => S::copy_native_text_state(runtime, &shared).map_err(backend),
    }
}

pub(super) trait Candidate<B: TextGenerationBackend, S: TextExecutionSession<B>> {
    fn cursor_eligible(
        &self,
        runtime: &ModelRuntime<B, S>,
        session: &str,
        config: &TextGenerationConfig,
        prepared: bool,
    ) -> bool;
    fn resume_cursor(
        &mut self,
        runtime: &mut ModelRuntime<B, S>,
        session: &str,
        prompt: &mut S::Prompt,
    ) -> Result<usize, PreparedChatError>;
    fn promotion<'a>(&self) -> Option<super::prompt_cache::Promotion<'a, B, S>>
    where
        B: 'a,
        S: 'a;
    fn matched(&mut self, session: &str, tokens: &[u32]) -> usize;
    fn consume(
        &mut self,
        runtime: &mut ModelRuntime<B, S>,
        install: bool,
    ) -> Result<(), PreparedChatError>;
}

impl<B: TextGenerationBackend, S: TextExecutionSession<B> + NativeTextStateSession<B>>
    Candidate<B, S> for DraftPrefill<S::NativeTextState>
{
    fn cursor_eligible(
        &self,
        runtime: &ModelRuntime<B, S>,
        session: &str,
        config: &TextGenerationConfig,
        prepared: bool,
    ) -> bool {
        if runtime.session().collective_draft()
            || self.current.as_ref().is_some_and(|b| b.media.is_some())
        {
            return prepared && handoff::eligible(runtime, config, true);
        }
        let Some(saved) = self.cursor.as_ref().filter(|_| self.session == session) else {
            return false;
        };
        let Some(chunk) = saved.chunk else {
            return score_eligible(runtime, config);
        };
        AttachedPromptCache::live_eligible(runtime, config)
            && !matches!(config.prefill_chunk_policy(),PrefillChunkPolicy::Bounded(limit) if limit<chunk)
    }

    fn resume_cursor(
        &mut self,
        runtime: &mut ModelRuntime<B, S>,
        session: &str,
        prompt: &mut S::Prompt,
    ) -> Result<usize, PreparedChatError> {
        if self.current.as_ref().is_some_and(|b| b.media.is_some())
            || runtime.session().collective_draft()
        {
            let media = runtime.session().draft_media_input(prompt).filter(|input| {
                runtime
                    .session()
                    .chunkable_prefill_positions(prompt)
                    .is_some()
                    || collective::fits_invocation(runtime, Sequence::media(input).positions())
            });
            if !collective::agree(runtime, media.is_some())? {
                return Ok(0);
            }
            let media = media.expect("admitted media");
            let sequence = Sequence::media(&media);
            let matched = if session == self.session && self.paired_owner().is_none() {
                self.matching_sequence(sequence)
            } else {
                0
            };
            if runtime.session().collective_draft()
                && !runtime
                    .session()
                    .agree_draft_span(collective::sequence_span(
                        sequence,
                        matched,
                        sequence.positions(),
                        0,
                    ))
                    .map_err(PreparedChatError::Backend)?
            {
                return Ok(0);
            }
            if matched == 0 {
                return Ok(0);
            }
            let suffix = S::prepare_text_prompt(
                runtime.backend(),
                sequence.ids[matched - sequence.base()..].to_vec(),
            )
            .map_err(backend);
            *prompt = runtime.finish_text_preparation(
                oi_kit_inference_core::run_preparation::TextPreparationStage::Prompt,
                suffix,
                PreparedChatError::Backend,
            )?;
            self.rewind(matched);
            self.consume(runtime, true)?;
            return Ok(matched);
        }
        let Some(saved) = self.cursor.take() else {
            return Ok(0);
        };
        if session != self.session || S::draft_input_identity(prompt) != Some(&saved.key) {
            return Ok(0);
        }
        let Some(pending) = saved.pending.downcast_ref::<S::Prompt>() else {
            return Ok(0);
        };
        if saved.chunk.is_none() {
            if !S::adopt_draft_scores(prompt, pending) {
                return Ok(0);
            }
            let mut slot = writable_slot(runtime, saved.slot)?;
            S::exchange_native_text_state(runtime, &mut slot).map_err(backend)?;
            return Ok(saved.position);
        }
        let Some(cursor) = S::copy_draft_cursor(pending).map_err(PreparedChatError::Backend)?
        else {
            return Ok(0);
        };
        let mut slot = writable_slot(runtime, saved.slot)?;
        S::exchange_native_text_state(runtime, &mut slot).map_err(backend)?;
        *prompt = cursor.pending;
        Ok(cursor.position)
    }
    fn promotion<'a>(&self) -> Option<super::prompt_cache::Promotion<'a, B, S>>
    where
        B: 'a,
        S: 'a,
    {
        let boundary = self.current.as_ref()?;
        let Payload::Native(slot) = &boundary.state else {
            return None;
        };
        let retained = slot.clone();
        let prefix = self.tokens.clone();
        Some(Box::new(move |runtime, cache, cancel| {
            if cancel.is_cancelled() {
                return Ok(());
            }
            let mut slot = writable_slot(runtime, retained)?;
            S::exchange_native_text_state(runtime, &mut slot).map_err(backend)?;
            let result = cache.publish_prefix(runtime, cancel, prefix.to_vec());
            S::exchange_native_text_state(runtime, &mut slot).map_err(backend)?;
            result
        }))
    }

    fn matched(&mut self, session: &str, tokens: &[u32]) -> usize {
        let n = if self.session == session && self.paired_owner().is_none() {
            self.matching_positions(tokens)
        } else {
            0
        };
        self.rewind(n);
        self.history.clear();
        n
    }
    fn consume(
        &mut self,
        runtime: &mut ModelRuntime<B, S>,
        install: bool,
    ) -> Result<(), PreparedChatError> {
        // Release a stale hint before allocating the ordinary suffix. On a hit
        // the exchanged slot contains the freshly reset state.
        if let Some(slot) = self.current.take() {
            if install {
                let Payload::Native(slot) = slot.state else {
                    unreachable!("matched native draft")
                };
                let mut slot = writable_slot(runtime, slot)?;
                S::exchange_native_text_state(runtime, &mut slot).map_err(backend)?;
            }
        }
        Ok(())
    }
}

/// Shared startup for both generation drivers. Only import a serialized entry
/// when it improves on the in-process prefix. Publication is always Send-only.
pub(super) fn prepare_prefix<'a, B: TextGenerationBackend, S: TextExecutionSession<B>>(
    runtime: &mut ModelRuntime<B, S>,
    session: &str,
    store: Option<&'a AttachedPromptCache<B, S>>,
    draft: Option<&mut dyn Candidate<B, S>>,
    config: &mut TextGenerationConfig,
    tokens: &[u32],
    cancel: &GenerationCancellationToken,
) -> Result<(Option<PromptCacheRun<'a, B, S>>, usize), PreparedChatError> {
    if runtime.session().collective_draft() {
        let Some(draft) = draft else {
            return Ok((None, 0));
        };
        let live = if !cancel.is_cancelled() && collective::eligible(runtime, config, tokens.len())
        {
            draft.matched(session, tokens)
        } else {
            0
        };
        let digest = collective::span(tokens, live, tokens.len(), tokens.len());
        let agreed = runtime
            .session()
            .agree_draft_span(digest)
            .map_err(PreparedChatError::Backend)?;
        let live = if agreed { live } else { 0 };
        draft.consume(runtime, live > 0)?;
        return Ok((None, live));
    }
    if cancel.is_cancelled()
        || (store.is_none() && draft.is_none())
        || !AttachedPromptCache::live_eligible(runtime, config)
    {
        return Ok((None, 0));
    }
    let started = Instant::now();
    let mut stats = PromptCacheStats::default();
    let mut draft = draft;
    let mut live = draft.as_mut().map_or(0, |d| d.matched(session, tokens));
    let active =
        if let Some(cache) = store.filter(|_| AttachedPromptCache::eligible(runtime, config)) {
            if let Some(n) = cache.lookup(runtime, tokens, live, None, &mut stats)? {
                if n > 0 {
                    live = 0;
                    stats.reused_tokens = n;
                }
                Some(cache)
            } else {
                None
            }
        } else {
            None
        };
    let promotion = if let Some(draft) = draft {
        let saved = if live > 0 && active.is_some() {
            draft.promotion()
        } else {
            None
        };
        draft.consume(runtime, live > 0)?;
        saved
    } else {
        None
    };
    stats.prefill_time = started.elapsed();
    let reused = live + stats.reused_tokens;
    let mut run =
        active.map(|cache| cache.plan_publication(runtime, config, tokens, reused, stats));
    if let Some(cache) = run.as_mut().filter(|c| c.needs_promotion()) {
        cache.promotion = promotion;
    }
    if run.is_none() && live > 0 {
        let limit = runtime.effective_prefill_chunk(
            config.prefill_chunk_policy(),
            Some(tokens.len() - live),
            live,
        );
        *config = config
            .clone()
            .with_prefill_chunk_policy(PrefillChunkPolicy::Bounded(limit));
    }
    Ok((run, live))
}

impl<
        B: TextGenerationBackend,
        S: TextExecutionSession<B> + NativeTextStateSession<B> + AutomaticPromptCacheSession<B>,
    > LoadedModel<B, S>
{
    /// Creates an empty draft without allocating native storage or borrowing the model.
    pub fn begin_draft(&self) -> DraftPrefill<S::NativeTextState> {
        DraftPrefill::empty(&self.session_identity, None)
    }

    /// Automatically retain earlier boundaries for edits and Send. The interval
    /// is in decoder positions. Each advance uses the supplied logical byte
    /// limit for the active prefix and all checkpoints together.
    pub fn begin_managed_draft(&self, interval: NonZeroUsize) -> DraftPrefill<S::NativeTextState> {
        DraftPrefill::empty(&self.session_identity, Some(interval))
    }

    /// Share a completed boundary until either value needs a writable slot.
    /// Returns None for stale values or insufficient logical retention allowance.
    pub fn fork_draft(
        &self,
        draft: &DraftPrefill<S::NativeTextState>,
        retained_bytes: u64,
    ) -> Result<Option<DraftPrefill<S::NativeTextState>>, PreparedChatError> {
        if draft.session != self.session_identity || draft.retained_bytes() > retained_bytes {
            return Ok(None);
        }
        Ok(Some(DraftPrefill {
            session: draft.session.clone(),
            tokens: draft.tokens.clone(),
            current: draft.current.clone(),
            cursor: draft.cursor.clone(),
            interval: draft.interval,
            history: draft.history.clone(),
        }))
    }

    /// Advances at most one nonfinal chunk of the complete current render. Pass
    /// the complete input again after any edit. No output events are delivered.
    pub fn advance_draft(
        &mut self,
        draft: &mut DraftPrefill<S::NativeTextState>,
        input: PreparedChatInput<'_, S::Prompt>,
        settings: PreparedChatGenerationSettings,
        limits: DraftPrefillLimits,
        cancel: &GenerationCancellationToken,
    ) -> Result<DraftProgress, PreparedChatError> {
        use DraftStatus::*;

        if self.runtime.session().collective_draft() {
            return self.advance_collective(draft, input, settings, limits, cancel);
        }
        let mut progress = DraftProgress {
            status: Unavailable,
            reused: 0,
            computed: 0,
            discarded: 0,
        };
        if cancel.is_cancelled() {
            progress.status = Cancelled;
            return Ok(progress);
        }

        if !supports_native_draft(&self.runtime) {
            return Ok(progress);
        }
        input
            .validate_session(&self.session_identity)
            .map_err(PreparedChatError::Backend)?;
        let input = self.tokenize_rendered_input(input)?.into_unbound();
        let (config, _) = self.resolve_chat_input_settings(settings, &input)?;
        if let PreparedChatInput::PreparedInput { prompt, .. } = &input {
            if let Some(media) = self.runtime.session().draft_media_input(prompt) {
                let sequence = Sequence::media(&media);
                if handoff::eligible(&self.runtime, &config, true)
                    && self.session_identity == draft.session
                    && draft.paired_owner().is_none()
                    && draft.matching_sequence(sequence) > 0
                {
                    let chunk = limits.chunk.min(self.runtime.effective_prefill_chunk(
                        config.prefill_chunk_policy(),
                        Some(sequence.ids.len()),
                        draft.positions(),
                    ));
                    return self.advance_span(draft, sequence, chunk, limits, cancel);
                }
            }
        }
        if !AttachedPromptCache::live_eligible(&self.runtime, &config) {
            return Ok(progress);
        }
        let token_ids = match input {
            PreparedChatInput::TokenIds { ref token_ids, .. } => token_ids,
            PreparedChatInput::PreparedInput { prompt, .. }
                if self.runtime.session().has_draft_cursor() =>
            {
                return self.advance_cursor(draft, prompt, config, limits, cancel);
            }
            _ => return Ok(progress),
        };
        if cancel.is_cancelled() {
            progress.status = Cancelled;
            return Ok(progress);
        }
        let span = draft.plan(
            &self.session_identity,
            None,
            Sequence::text(token_ids),
            limits,
            true,
        );
        let (matched, goal) = (span.start, span.goal);
        progress.discarded = span.discarded;
        if matched > 0 && draft.retained_bytes() > limits.retained_bytes {
            progress.status = Budget;
            return Ok(progress);
        }
        if matched >= goal && matched == draft.positions() {
            progress.status = Ready;
            progress.reused = matched;
            return Ok(progress);
        }
        if cancel.is_cancelled() {
            progress.status = Cancelled;
            return Ok(progress);
        }
        self.start_independent_request()
            .map_err(PreparedChatError::Backend)?;
        let store = self
            .prompt_cache_store
            .as_ref()
            .filter(|_| AttachedPromptCache::eligible(&self.runtime, &config));
        let previous = draft.positions();
        let (chunk_limit, checkpoint) = draft.next_chunk(matched, limits.chunk);
        let additional = chunk_limit.get().min(goal.saturating_sub(matched));
        let (source, base) = if matched > 0 {
            let current = draft.current.as_ref().expect("matched draft");
            let Payload::Native(state) = &current.state else {
                unreachable!("matched native draft")
            };
            (state.clone(), current.bytes)
        } else {
            let Some(estimate) =
                S::estimate_native_text_state(&self.runtime, None).map_err(backend)?
            else {
                return Ok(progress);
            };
            if estimate.retained_bytes > limits.retained_bytes {
                progress.status = Budget;
                return Ok(progress);
            }
            let empty = S::capture_native_text_state(&mut self.runtime).map_err(backend)?;
            (Rc::new(empty), estimate.retained_bytes)
        };
        let growth = S::estimate_native_text_growth(&self.runtime, &source, additional as u64)
            .map_err(backend)?;
        let required = growth
            .and_then(|n| base.checked_add(n))
            .and_then(|n| n.checked_add((additional as u64).checked_mul(4)?));
        // Growth estimates include temporary copy buffers and the full future
        // payload. They determine whether we can move the sole slot safely.
        // Otherwise preserve a rollback point and charge the settled result.
        if (matched + additional) as u64 > limits.retained_bytes / 4 {
            progress.status = Budget;
            return Ok(progress);
        }
        if cancel.is_cancelled() {
            progress.status = Cancelled;
            return Ok(progress);
        }
        if matched == 0 || (!checkpoint && required.is_some_and(|n| n <= limits.retained_bytes)) {
            draft.current = None;
        }
        draft.session.clone_from(&self.session_identity);
        let result = (|| {
            let mut slot = writable_slot(&mut self.runtime, source)?;
            if matched > 0 {
                S::exchange_native_text_state(&mut self.runtime, &mut slot).map_err(backend)?;
                progress.reused = matched;
            } else {
                progress.discarded += previous;
                if let Some(cache) = store {
                    progress.reused = cache
                        .lookup(
                            &mut self.runtime,
                            &token_ids[..goal.saturating_add(1).min(token_ids.len())],
                            0,
                            Some(limits.retained_bytes),
                            &mut PromptCacheStats::default(),
                        )?
                        .unwrap_or(0);
                    if progress.reused > 0 {
                        let restored = S::estimate_native_text_state(&self.runtime, None)
                            .map_err(backend)?
                            .and_then(|e| {
                                e.retained_bytes
                                    .checked_add((progress.reused as u64).checked_mul(4)?)
                            });
                        if restored.is_none_or(|n| n > limits.retained_bytes) {
                            self.runtime.reset().map_err(PreparedChatError::Backend)?;
                            progress.reused = 0;
                        }
                    }
                }
            }
            if cancel.is_cancelled() {
                progress.status = Cancelled;
            } else if let Some(left) = NonZeroUsize::new(goal.saturating_sub(progress.reused)) {
                let pending = &token_ids[progress.reused..];
                let chunk = left
                    .min(chunk_limit)
                    .min(self.runtime.effective_prefill_chunk(
                        config.prefill_chunk_policy(),
                        Some(pending.len()),
                        progress.reused,
                    ));
                let advanced = if let Some(input) =
                    S::plain_draft_input(self.runtime.backend(), &pending[..chunk.get()])
                        .map_err(PreparedChatError::Backend)?
                {
                    if cancel.is_cancelled() {
                        false
                    } else {
                        self.runtime
                            .prefill(input)
                            .and_then(|submission| submission.wait())
                            .map_err(backend)?;
                        true
                    }
                } else {
                    // A nonfinal controlled step needs one additional token.
                    let config =
                        config.with_prefill_chunk_policy(PrefillChunkPolicy::Bounded(chunk));
                    let controller = ConstraintController::text(self.token_validity.clone());
                    let mut driver = ControlledTextGeneration::new(
                        &mut self.runtime,
                        pending[..=chunk.get()].to_vec(),
                        config,
                        controller,
                    )
                    .map_err(map_controlled_generation_error)?;
                    driver.set_cancellation_token(cancel.clone());
                    if driver
                        .advance_prefill()
                        .map_err(map_controlled_generation_error)?
                    {
                        driver.settle_step().map_err(backend)?;
                        let remaining = driver.pending_prefill_tokens().ok_or_else(|| {
                            oi_kit_inference_core::CapabilityError::Observation(
                                "missing plain text suffix".into(),
                            )
                        })?;
                        if remaining != 1 {
                            return Err(PreparedChatError::Alignment {
                                actual: remaining,
                                expected: 1,
                            });
                        }
                        true
                    } else {
                        false
                    }
                };
                if advanced {
                    progress.computed = chunk.get();
                    progress.status = if progress.reused + progress.computed == goal {
                        Ready
                    } else {
                        Pending
                    };
                }
                if cancel.is_cancelled() {
                    progress.status = Cancelled;
                }
            } else {
                progress.status = Ready;
            }
            let n = progress.reused + progress.computed;
            if n > 0 {
                let Some(bytes) = S::estimate_native_text_state(&self.runtime, None)
                    .map_err(backend)?
                    .and_then(|e| e.retained_bytes.checked_add((n as u64).checked_mul(4)?))
                    .filter(|&bytes| bytes <= limits.retained_bytes)
                else {
                    progress.status = Budget;
                    return Ok(progress);
                };
                S::exchange_native_text_state(&mut self.runtime, &mut slot).map_err(backend)?;
                draft.install(
                    &self.session_identity,
                    token_ids,
                    matched,
                    Boundary {
                        media: None,
                        state: Payload::Native(Rc::new(slot)),
                        position: n,
                        bytes,
                    },
                    checkpoint && n > matched,
                    limits.retained_bytes,
                );
            }
            Ok(progress)
        })();
        if let Err(error) = self.runtime.reset() {
            draft.current = None;
            draft.tokens = Rc::default();
            draft.history.clear();
            return Err(PreparedChatError::Backend(error));
        }
        if draft.current.is_none() {
            draft.current = draft.history.pop_back();
            draft.truncate_index();
        }
        result
    }

    /// Sends a complete request with a private prefix and keeps the settled
    /// causal state for the next turn. Pass a new draft for the first turn.
    pub fn generate_retaining_draft<F: FnMut(SemanticEvent)>(
        &mut self,
        request: GenerationRequest<'_, S::Prompt, F>,
        draft: DraftPrefill<S::NativeTextState>,
        retained_bytes: u64,
    ) -> Result<(GenerationOutput, DraftHandoff<S::NativeTextState>), PreparedChatError> {
        self.session()
            .generate_retaining_draft(request, draft, retained_bytes)
    }

    /// Consumes an optional acceleration hint. Full ordinary Send admission,
    /// decoding, termination and delivery apply even on an exact prefix hit.
    pub fn generate_with_draft<F: FnMut(SemanticEvent)>(
        &mut self,
        request: GenerationRequest<'_, S::Prompt, F>,
        draft: DraftPrefill<S::NativeTextState>,
    ) -> Result<GenerationOutput, PreparedChatError> {
        self.session().generate_with_draft(request, draft)
    }
}

pub(super) fn score_eligible<B: TextGenerationBackend, S: TextExecutionSession<B>>(
    runtime: &ModelRuntime<B, S>,
    config: &TextGenerationConfig,
) -> bool {
    config.sampling().max_new_tokens != Some(0)
        && runtime.session().active_parameter_overlay().is_none()
        && !runtime.session().supports_block_refinement()
        && config.refinement_canvas().is_none()
        && matches!(
            config
                .decoding_mode()
                .unwrap_or_else(|| runtime.session().default_decoding_mode()),
            oi_kit_inference_core::decoding::DecodingMode::Autoregressive
        )
}
