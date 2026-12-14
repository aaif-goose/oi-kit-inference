//! Caller-owned, in-process prompt prefixes. Only Send may enter the token driver.
use super::{
    loaded::map_controlled_generation_error,
    prompt_cache::{AttachedPromptCache, PromptCacheRun},
    GenerationOutput, GenerationRequest, LoadedModel, PreparedChatError,
    PreparedChatGenerationSettings, PreparedChatInput, PromptCacheStats,
};
use crate::runtime::chat::constraints::ConstraintController;
use oi_kit_inference_core::{
    execution_control::{ControlSupport, NativeTextStateSession},
    AutomaticPromptCacheSession, BackendFailure, ControlledTextGeneration,
    GenerationCancellationToken, ModelRuntime, PrefillChunkPolicy, SemanticEvent,
    TextExecutionSession, TextGenerationBackend, TextGenerationConfig,
};
use std::{collections::VecDeque, num::NonZeroUsize, rc::Rc, time::Instant};

/// Caller-owned prefix bound to one loaded execution. Drop to release its state.
/// Fork explicitly through the model so that the session can admit the copy.
pub struct DraftPrefill<T> {
    session: String,
    current: Option<Boundary<T>>,
    interval: Option<NonZeroUsize>,
    // All boundaries belong to one lineage, ordered by increasing length.
    history: VecDeque<Boundary<T>>,
}

struct Boundary<T> {
    prefix: Rc<[u32]>,
    state: Rc<T>,
    bytes: u64,
}

impl<T> Clone for Boundary<T> {
    fn clone(&self) -> Self {
        Self {
            prefix: self.prefix.clone(),
            state: self.state.clone(),
            bytes: self.bytes,
        }
    }
}

impl<T> DraftPrefill<T> {
    /// Completed decoder positions including any ordinary store hit.
    pub fn positions(&self) -> usize {
        self.current.as_ref().map_or(0, |b| b.prefix.len())
    }
    /// Logical state and prefix bytes across all retained boundaries.
    /// Includes shared payloads, excludes allocator overhead.
    pub fn retained_bytes(&self) -> u64 {
        self.current
            .iter()
            .chain(&self.history)
            .map(|b| b.bytes)
            .sum()
    }
    /// Longest usable complete boundary in this value for the submitted IDs.
    pub fn matching_positions(&self, tokens: &[u32]) -> usize {
        self.current
            .iter()
            .chain(self.history.iter().rev())
            .find(|b| b.prefix.len() < tokens.len() && tokens.starts_with(&b.prefix))
            .map_or(0, |b| b.prefix.len())
    }

    /// Evict oldest checkpoints first, then the active prefix if necessary.
    /// Returns the remaining logical charge. Zero clears all state.
    pub fn trim_to(&mut self, limit: u64) -> u64 {
        let mut bytes = self.retained_bytes();
        while bytes > limit {
            if let Some(old) = self.history.pop_front() {
                bytes -= old.bytes;
            } else {
                self.current = None;
                return 0;
            }
        }
        bytes
    }

    fn rewind(&mut self, matched: usize) {
        while self.positions() > matched {
            self.current = self.history.pop_back();
        }
    }

    // Reserve room for the new active slot before detaching its predecessor.
    fn reserve_history(&mut self, allowance: u64) {
        let mut bytes: u64 = self.history.iter().map(|b| b.bytes).sum();
        while bytes > allowance {
            bytes -= self.history.pop_front().expect("nonempty history").bytes;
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
    match Rc::try_unwrap(slot) {
        Ok(slot) => Ok(slot),
        Err(shared) => S::copy_native_text_state(runtime, &shared).map_err(backend),
    }
}

pub(super) trait Candidate<B: TextGenerationBackend, S: TextExecutionSession<B>> {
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
    fn matched(&mut self, session: &str, tokens: &[u32]) -> usize {
        let n = if self.session == session {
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
                let mut slot = writable_slot(runtime, slot.state)?;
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
    if cancel.is_cancelled()
        || (store.is_none() && draft.is_none())
        || !AttachedPromptCache::eligible(runtime, config)
    {
        return Ok((None, 0));
    }
    let started = Instant::now();
    let mut stats = PromptCacheStats::default();
    let mut draft = draft;
    let mut live = draft.as_mut().map_or(0, |d| d.matched(session, tokens));
    let active = if let Some(cache) = store {
        if let Some(n) = cache.lookup(runtime, tokens, live, &mut stats)? {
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
    if let Some(draft) = draft {
        draft.consume(runtime, live > 0)?;
    }
    stats.prefill_time = started.elapsed();
    let reused = live + stats.reused_tokens;
    let run = active.map(|cache| cache.plan_publication(runtime, config, tokens, reused, stats));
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
        DraftPrefill {
            session: self.session_identity.clone(),
            current: None,
            interval: None,
            history: VecDeque::new(),
        }
    }

    /// Automatically retain earlier boundaries for edits and Send. The interval
    /// is in decoder positions. Each advance uses the supplied logical byte
    /// limit for the active prefix and all checkpoints together.
    pub fn begin_managed_draft(&self, interval: NonZeroUsize) -> DraftPrefill<S::NativeTextState> {
        DraftPrefill {
            interval: Some(interval),
            ..self.begin_draft()
        }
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
            current: draft.current.clone(),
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
        if !self.runtime.session().has_prompt_cache_prefix_boundaries()
            || !matches!(
                S::native_text_state_support(&self.runtime),
                ControlSupport::Supported
            )
        {
            return Ok(progress);
        }
        input
            .validate_session(&self.session_identity)
            .map_err(PreparedChatError::Backend)?;
        let input = self.tokenize_rendered_input(input)?.into_unbound();
        let PreparedChatInput::TokenIds { ref token_ids, .. } = input else {
            return Ok(progress);
        };
        let (config, _) = self.resolve_chat_input_settings(settings, &input)?;
        if !AttachedPromptCache::eligible(&self.runtime, &config) {
            return Ok(progress);
        }
        let goal = token_ids.len().saturating_sub(limits.tail.get());
        let matched = if draft.session == self.session_identity {
            draft.matching_positions(token_ids)
        } else {
            0
        };
        if cancel.is_cancelled() {
            progress.status = Cancelled;
            return Ok(progress);
        }
        if draft.interval.is_some() {
            progress.discarded = draft.positions() - matched;
            draft.rewind(matched);
            draft.trim_to(limits.retained_bytes);
        }
        let matched = matched.min(draft.positions());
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
        let previous = draft.positions();
        let mut chunk_limit = limits.chunk;
        let mut checkpoint = false;
        if let Some(interval) = draft.interval {
            let last = draft.history.back().map_or(0, |b| b.prefix.len());
            let distance = matched - last;
            checkpoint = distance >= interval.get();
            let until_next = if checkpoint {
                interval
            } else {
                NonZeroUsize::new(interval.get() - distance).expect("positive distance")
            };
            chunk_limit = chunk_limit.min(until_next);
        }
        // A store hit can advance directly to the goal. Admit that worst
        // case before importing anything. Without a lookup only one chunk can grow.
        let additional = if matched == 0 && self.prompt_cache_store.is_some() {
            goal
        } else {
            chunk_limit.get().min(goal.saturating_sub(matched))
        };
        let (source, base) = if matched > 0 {
            let current = draft.current.as_ref().expect("matched draft");
            (current.state.clone(), current.bytes)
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
        let Some(allowance) = required.and_then(|n| limits.retained_bytes.checked_sub(n)) else {
            progress.status = Budget;
            return Ok(progress);
        };
        if cancel.is_cancelled() {
            progress.status = Cancelled;
            return Ok(progress);
        }
        if checkpoint && base <= allowance {
            draft.reserve_history(allowance - base);
            draft
                .history
                .push_back(draft.current.take().expect("matched draft"));
        } else {
            draft.reserve_history(allowance);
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
                if let Some(cache) = &self.prompt_cache_store {
                    progress.reused = cache
                        .lookup(
                            &mut self.runtime,
                            &token_ids[..goal.saturating_add(1).min(token_ids.len())],
                            0,
                            &mut PromptCacheStats::default(),
                        )?
                        .unwrap_or(0);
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
                let config = config.with_prefill_chunk_policy(PrefillChunkPolicy::Bounded(chunk));
                let controller = ConstraintController::text(self.token_validity.clone());
                let mut driver = ControlledTextGeneration::new(
                    &mut self.runtime,
                    pending.to_vec(),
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
                    if remaining != pending.len() - chunk.get() {
                        return Err(PreparedChatError::Alignment {
                            actual: remaining,
                            expected: (pending.len() - chunk.get()) as u64,
                        });
                    }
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
                draft.reserve_history(limits.retained_bytes - bytes);
                draft.current = Some(Boundary {
                    state: Rc::new(slot),
                    prefix: Rc::from(&token_ids[..n]),
                    bytes,
                });
            }
            Ok(progress)
        })();
        if let Err(error) = self.runtime.reset() {
            draft.current = None;
            draft.history.clear();
            return Err(PreparedChatError::Backend(error));
        }
        // No progress (including a cancellation race) must not duplicate a
        // checkpoint or strand earlier boundaries without an active prefix.
        if draft
            .history
            .back()
            .is_some_and(|b| b.prefix.len() >= draft.positions())
        {
            draft.current = draft.history.pop_back();
        }
        result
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
