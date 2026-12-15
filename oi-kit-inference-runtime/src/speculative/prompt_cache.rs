//! Request-independent, byte-bounded snapshots scoped to one target and draft pair.

use oi_kit_inference_core::backend::{DraftMediaInput, DraftMediaPrefix};
use oi_kit_inference_core::cache::{prompt_cache_token_fingerprint, PromptCacheTokenDigest};
use oi_kit_inference_core::run_preparation::{
    finish_preparation, TextPreparationOutcome, TextPreparationStage, TextPreparationStatus,
};
use oi_kit_inference_core::BackendFailure;
use std::{
    any::Any,
    cell::RefCell,
    collections::VecDeque,
    rc::{Rc, Weak},
};

// Submitted entries own their IDs. A managed draft already owns one exact
// token index for all its boundaries, so private snapshots only keep a
// fixed-size content check to guard against a misbound index.
#[derive(Clone)]
enum PrefixKey {
    Submitted(Rc<[u32]>),
    Private {
        digest: PromptCacheTokenDigest,
        last: Option<u32>,
    },
}

impl PrefixKey {
    fn len(&self) -> usize {
        match self {
            Self::Submitted(ids) => ids.len(),
            Self::Private { digest, .. } => digest.token_count(),
        }
    }

    fn last(&self) -> Option<u32> {
        match self {
            Self::Submitted(ids) => ids.last().copied(),
            Self::Private { last, .. } => *last,
        }
    }

    fn extend(previous: Option<&Self>, ids: &[u32]) -> Self {
        let mut digest = match previous {
            Some(Self::Private { digest, .. }) => digest.clone(),
            Some(Self::Submitted(tokens)) => {
                let mut digest = PromptCacheTokenDigest::default();
                digest.append(tokens);
                digest
            }
            None => PromptCacheTokenDigest::default(),
        };
        digest.append(ids);
        Self::Private {
            digest,
            last: ids.last().copied(),
        }
    }

    fn matches(&self, ids: &[u32]) -> bool {
        match self {
            Self::Submitted(prefix) => ids.starts_with(prefix),
            Self::Private { digest, .. } => ids
                .get(..digest.token_count())
                .is_some_and(|span| prompt_cache_token_fingerprint(span) == digest.fingerprint()),
        }
    }
}

#[derive(Clone)]
struct Entry {
    media: Option<DraftMediaPrefix>,
    exact: Option<(String, usize)>,
    tokens: PrefixKey,
    state: Rc<dyn Any>,
    bytes: u64,
}

struct Entries {
    session: String,
    generation: Rc<()>,
    budget: u64,
    retained: u64,
    declined: bool,
    entries: VecDeque<Entry>,
}

impl Entries {
    fn clear(&mut self) {
        self.entries.clear();
        self.retained = 0;
        self.declined = false;
        self.generation = Rc::new(());
    }
}

/// Retains settled native target and assistant state for a single generation owner.
#[derive(Clone)]
pub struct SpeculativePromptCache {
    store: Rc<RefCell<Entries>>,
    // Private snapshots are borrowed by one operation. Only the destination
    // store receives publications, so typing cannot displace submitted history.
    hints: Vec<Entry>,
    lineage: Option<Rc<Vec<u32>>>,
    stop_at_prefix: bool,
    extension: bool,
    coordinated: bool,
    exact: Option<(String, usize)>,
    selected: Rc<std::cell::Cell<usize>>,
    pub(super) terminal: Option<TerminalPrefix>,
}

/// One opt-in export. The submitted store never owns generated tokens.
#[derive(Clone)]
pub(super) struct TerminalPrefix {
    limit: u64,
    prompt: Rc<RefCell<Option<(Option<DraftMediaPrefix>, Vec<u32>)>>>,
    destination: Rc<RefCell<Entries>>,
}

impl TerminalPrefix {
    fn start(&self, media: Option<DraftMediaPrefix>, ids: &[u32]) {
        if std::mem::size_of_val(ids) as u64 <= self.limit {
            self.prompt.replace(Some((media, ids.to_vec())));
        } else {
            self.destination.borrow_mut().declined = true;
        }
    }

    pub(super) fn save<E>(
        &self,
        evaluated: &[u32],
        capture: impl FnOnce(u64) -> Result<oi_kit_inference_core::speculative::SpeculativePrefix, E>,
    ) -> Result<(), E> {
        use oi_kit_inference_core::speculative::SpeculativePrefix;
        let Some((media, mut ids)) = self.prompt.take() else {
            return Ok(());
        };
        // A conditioned assistant needs the last evaluated text token to
        // bridge the saved predictor state to the next prefill.
        if ids.is_empty() && evaluated.is_empty() {
            return Ok(());
        }
        let mut store = self.destination.borrow_mut();
        let overhead = (std::mem::size_of::<Entry>() as u64)
            .saturating_add(((ids.len() + evaluated.len()) as u64).saturating_mul(4));
        let Some(available) = self.limit.checked_sub(overhead) else {
            store.declined = true;
            return Ok(());
        };
        match capture(available)? {
            SpeculativePrefix::Saved { state, bytes } if bytes <= available => {
                ids.extend_from_slice(evaluated);
                let bytes = bytes + overhead;
                store.retained = bytes;
                store.entries.push_back(Entry {
                    media,
                    exact: None,
                    tokens: PrefixKey::extend(None, &ids),
                    state,
                    bytes,
                });
                self.prompt.replace(Some((media, ids)));
            }
            SpeculativePrefix::Unavailable => {}
            _ => store.declined = true,
        }
        Ok(())
    }
}

impl SpeculativePromptCache {
    /// Attaches one private terminal destination to a single submitted lane.
    pub fn retaining(mut self, limit: u64) -> Self {
        self.terminal = Some(TerminalPrefix {
            limit,
            prompt: Default::default(),
            destination: Self::new(limit).store,
        });
        self
    }

    /// Observes terminal export without pinning a prior draft's checkpoints.
    pub fn terminal_receiver(&self) -> Option<Self> {
        let mut receiver = Self::new(0);
        receiver.terminal = Some(self.terminal.clone()?);
        Some(receiver)
    }

    /// Consumes the single private export, leaving the submitted cache unchanged.
    pub fn take_terminal(&self) -> Option<(Self, Option<DraftMediaPrefix>, Rc<Vec<u32>>, u64)> {
        let pending = self.terminal.as_ref()?;
        let cache = Self::new(pending.limit);
        let mut store = pending.destination.borrow_mut();
        let entry = store.entries.pop_back()?;
        let (media, tokens) = pending.prompt.take()?;
        let bytes = entry.bytes;
        store.retained = 0;
        cache.store.borrow_mut().retained = bytes;
        cache.store.borrow_mut().entries.push_back(entry);
        Some((cache, media, Rc::new(tokens), bytes))
    }

    /// Whether terminal export was declined because of the retention budget.
    pub fn terminal_over_budget(&self) -> bool {
        self.terminal
            .as_ref()
            .is_some_and(|t| t.destination.borrow().declined)
    }

    /// Creates an empty cache with a hard retained-byte ceiling.
    pub fn new(budget: u64) -> Self {
        Self {
            store: Rc::new(RefCell::new(Entries {
                session: String::new(),
                generation: Rc::new(()),
                budget,
                retained: 0,
                declined: false,
                entries: VecDeque::new(),
            })),
            hints: vec![],
            lineage: None,
            exact: None,
            stop_at_prefix: false,
            extension: false,
            coordinated: false,
            selected: Default::default(),
            terminal: None,
        }
    }

    /// Borrows one settled submitted checkpoint without changing publication
    /// order. The returned private owner also charges its own token index.
    pub fn borrow_prefix(
        &self,
        session: &str,
        ids: &[u32],
        minimum: usize,
        budget: u64,
    ) -> Option<(Self, usize, u64)> {
        let store = self.store.borrow();
        if store.session != session {
            return None;
        }
        let (entry, charge) = store
            .entries
            .iter()
            .filter(|e| e.media.is_none() && e.tokens.len() > minimum && e.tokens.matches(ids))
            .filter_map(|e| {
                Some((
                    e,
                    e.bytes
                        .checked_add((e.tokens.len() as u64).checked_mul(4)?)?,
                ))
            })
            .filter(|(_, bytes)| *bytes <= budget)
            .max_by_key(|(e, _)| e.tokens.len())?;
        let private = Self::new(entry.bytes);
        {
            let mut retained = private.store.borrow_mut();
            retained.session.clone_from(&store.session);
            retained.retained = entry.bytes;
            retained.entries.push_back(entry.clone());
        }
        Some((private, entry.tokens.len(), charge))
    }

    /// Whether the private destination declined publication on size grounds.
    pub fn over_budget(&self) -> bool {
        self.store.borrow().declined
    }

    /// One unpublished prefill destination. The caller binds the predecessor
    /// to the same target, assistant, and parameter generation.
    pub fn private_prefix(budget: u64, previous: Option<&Self>) -> Self {
        let mut result = Self::new(budget);
        result.stop_at_prefix = true;
        if let Some(previous) = previous {
            result
                .hints
                .extend(previous.store.borrow().entries.iter().cloned());
        }
        result
    }

    /// Continues one validated private checkpoint using only new token IDs.
    /// The caller verifies the exact preceding IDs against its shared index.
    /// A submitted request always supplies the complete input instead.
    pub fn private_extension(budget: u64, previous: &Self) -> Option<Self> {
        let mut result = Self::private_prefix(budget, Some(previous));
        let [entry] = result.hints.as_slice() else {
            return None;
        };
        if entry.exact.is_some() || entry.tokens.last().is_none() {
            return None;
        }
        result.extension = true;
        Some(result)
    }

    /// Admits a single whole prepared input. This store is private to the draft.
    pub fn private_exact(budget: u64, key: String, positions: usize) -> Self {
        let mut cache = Self::private_prefix(budget, None);
        cache.exact = Some((key, positions));
        cache
    }

    /// Complete inputs use a semantic digest instead of a token-only boundary.
    pub fn exact_input(&self) -> Option<(&str, usize)> {
        self.exact.as_ref().map(|(key, n)| (key.as_str(), *n))
    }

    /// Keeps the intact prompt as the fallback. A matching private media
    /// checkpoint supplies a separate literal text invocation on a hit.
    pub fn bind_prepared<T, E>(
        &self,
        session: &str,
        prompt: &mut crate::text_session_driver::PreparedTextPrompt<T>,
        media: Option<DraftMediaInput>,
        prepare: impl FnMut(Vec<u32>) -> Result<crate::text_session_driver::PreparedTextPrompt<T>, E>,
    ) -> Result<(), E> {
        self.bind_exact(prompt);
        if let Some(media) = media {
            if let Some(terminal) = &self.terminal {
                terminal.start(Some(media.prefix), &media.tokens);
            }
            if prompt.speculative_prefix.is_none() && !self.hints.is_empty() {
                prompt.speculative_prefix = self
                    .prepare(session, Some(media.prefix), &media.tokens, prepare)?
                    .map(Box::new);
            }
        }
        Ok(())
    }

    /// Binds a private whole-request save or restore to this exact prepared prompt.
    pub fn bind_exact<T>(&self, prompt: &mut crate::text_session_driver::PreparedTextPrompt<T>) {
        let Some(identity) = prompt.cache_identity() else {
            return;
        };
        let key = identity.prefix_content_fingerprint();
        let hit = self
            .hints
            .iter()
            .find(|e| e.exact.as_ref().is_some_and(|(k, _)| k == key));
        let Some(exact) = hit
            .and_then(|e| e.exact.as_ref())
            .or_else(|| self.exact.as_ref().filter(|(k, _)| k == key))
        else {
            return;
        };
        if hit.is_some() {
            self.selected.set(exact.1);
        }
        prompt.speculative_prefix = Some(Box::new(PrefixPrefill {
            cache: self.for_span(hit),
            generation: Rc::downgrade(&self.store.borrow().generation),
            media: None,
            saved: hit.map(|e| Rc::downgrade(&e.state)),
            offset: 0,
            tokens: Rc::from([]),
            prefix: None,
            suffix: None,
            exact: Some(exact.clone()),
        }));
    }

    /// Finalizes a private checkpoint and releases its predecessor.
    pub fn finish_prefix(&mut self) -> Option<(usize, u64)> {
        self.hints.clear();
        self.extension = false;
        let store = self.store.borrow();
        let entry = store.entries.back()?;
        Some((
            entry.exact.as_ref().map_or(
                entry.media.map_or(0, |m| m.positions) + entry.tokens.len(),
                |(_, n)| *n,
            ),
            store.retained,
        ))
    }

    /// Adds read-only draft candidates to a single submitted request.
    pub fn with_prefixes<'a>(&self, prefixes: impl Iterator<Item = &'a Self>) -> Self {
        let mut result = Self {
            store: self.store.clone(),
            hints: vec![],
            lineage: None,
            exact: None,
            stop_at_prefix: false,
            extension: false,
            coordinated: false,
            selected: Default::default(),
            terminal: None,
        };
        for prefix in prefixes {
            result
                .hints
                .extend(prefix.store.borrow().entries.iter().cloned());
        }
        result
    }

    /// Candidate selected for a collective vote. Partitioned generation
    /// uses only private state, never an independently populated local store.
    pub fn private_match(&self, media: Option<DraftMediaPrefix>, ids: &[u32]) -> usize {
        if self.extension {
            return self.hints[0].tokens.len() + self.hints[0].media.map_or(0, |m| m.positions);
        }
        self.hint(media, ids)
            .map_or(0, |e| media.map_or(0, |m| m.positions) + e.tokens.len())
    }

    fn hint(&self, media: Option<DraftMediaPrefix>, ids: &[u32]) -> Option<&Entry> {
        let last = ids.len().checked_sub(1)?;
        let common = self.lineage.as_ref().map_or(last, |prefix| {
            prefix
                .iter()
                .zip(ids)
                .take(last)
                .take_while(|(a, b)| a == b)
                .count()
        });
        let candidates = self
            .hints
            .iter()
            .filter(|e| e.media == media && e.exact.is_none() && e.tokens.len() <= common);
        if self.lineage.is_some() {
            candidates
                .max_by_key(|e| e.tokens.len())
                .filter(|e| e.tokens.matches(ids))
        } else {
            candidates
                .filter(|e| e.tokens.matches(ids))
                .max_by_key(|e| e.tokens.len())
        }
    }

    /// Uses the result of the retained transport's span agreement for this
    /// one operation. An ordinary Send never publishes rank-local checkpoints.
    pub fn for_partition(&self, agreed: bool) -> Self {
        let mut scoped = self.clone();
        scoped.coordinated = agreed;
        if !self.stop_at_prefix {
            scoped.store = Self::new(0).store;
        }
        if !agreed {
            scoped.hints.clear();
        }
        scoped
    }

    /// Length selected from private state, subject to executor restoration.
    pub fn selected_prefix(&self) -> usize {
        self.selected.get()
    }

    /// Discards snapshots when the caller can replace the paired source.
    pub fn clear(&self) {
        self.store.borrow_mut().clear();
    }

    /// Limits private candidates to the common prefix of a single exact
    /// token lineage. Each selected entry also verifies its own content.
    pub fn with_lineage(mut self, ids: Rc<Vec<u32>>) -> Self {
        self.lineage = Some(ids);
        self
    }

    /// Tracks attribution without pinning any candidate model state.
    pub fn selection(&self) -> impl Fn() -> usize + use<> {
        let selected = self.selected.clone();
        move || selected.get()
    }

    fn for_span(&self, selected: Option<&Entry>) -> Self {
        Self {
            store: self.store.clone(),
            hints: selected.into_iter().cloned().collect(),
            lineage: None,
            stop_at_prefix: self.stop_at_prefix,
            extension: self.extension,
            coordinated: self.coordinated,
            exact: self.exact.clone(),
            selected: self.selected.clone(),
            terminal: None,
        }
    }

    /// Materializes an intact prompt and the plain token spans eligible for native prefix reuse.
    pub fn prepare_text_prompt<T, E>(
        &self,
        session: &str,
        ids: Vec<u32>,
        mut prepare: impl FnMut(
            Vec<u32>,
        ) -> Result<crate::text_session_driver::PreparedTextPrompt<T>, E>,
    ) -> Result<crate::text_session_driver::PreparedTextPrompt<T>, E> {
        if let Some(terminal) = &self.terminal {
            terminal.start(None, &ids);
            // Export alone must not change prompt chunking.
            if self.hints.is_empty() && self.store.borrow().budget == 0 {
                return prepare(ids);
            }
        }
        let spans = self.prepare(session, None, &ids, &mut prepare)?;
        let mut prompt = prepare(ids)?;
        prompt.speculative_prefix = spans.map(Box::new);
        Ok(prompt)
    }

    /// Prepares exact plain token spans for resume, extending the cached prefix when possible.
    fn prepare<P, E>(
        &self,
        session: &str,
        media: Option<DraftMediaPrefix>,
        ids: &[u32],
        mut prepare: impl FnMut(Vec<u32>) -> Result<P, E>,
    ) -> Result<Option<PrefixPrefill<P>>, E> {
        if self.extension {
            let Some(previous) = self.hints.first() else {
                return Ok(None);
            };
            let mut store = self.store.borrow_mut();
            store.session = session.to_owned();
            let generation = Rc::downgrade(&store.generation);
            drop(store);
            return Ok(Some(PrefixPrefill {
                exact: None,
                media: previous.media,
                cache: self.for_span(Some(previous)),
                generation,
                saved: Some(Rc::downgrade(&previous.state)),
                offset: previous.media.map_or(0, |m| m.positions) + previous.tokens.len(),
                tokens: ids.into(),
                prefix: Some(prepare(ids.to_vec())?),
                suffix: None,
            }));
        }
        let Some(last) = ids
            .len()
            .checked_sub(1)
            .filter(|n| self.stop_at_prefix || *n > 0)
        else {
            return Ok(None);
        };
        // Leave a fresh scoring row and tolerate changes to the previous chat trailer.
        let mut boundary = if self.stop_at_prefix {
            ids.len()
        } else if last >= 64 {
            last / 64 * 64
        } else {
            last.div_ceil(2)
        };
        let mut store = self.store.borrow_mut();
        if store.session != session {
            store.clear();
            store.session = session.to_owned();
        }
        let hint = self.hint(media, ids);
        let base = media.map_or(0, |m| m.positions);
        if let Some(e) = hint {
            boundary = if (media.is_some() || self.coordinated) && !self.stop_at_prefix {
                e.tokens.len()
            } else {
                boundary.max(e.tokens.len())
            };
        } else if media.is_some() || self.coordinated && !self.stop_at_prefix {
            return Ok(None);
        }
        let hit = store
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                e.media == media
                    && e.exact.is_none()
                    && e.tokens.len() <= last
                    && e.tokens.matches(ids)
            })
            .max_by_key(|(_, e)| e.tokens.len())
            .map(|(i, _)| i);
        let selected =
            hint.filter(|e| hit.is_none_or(|i| store.entries[i].tokens.len() <= e.tokens.len()));
        let (offset, saved) = if let Some(e) = selected {
            self.selected.set(base + e.tokens.len());
            (e.tokens.len(), Some(Rc::downgrade(&e.state)))
        } else if let Some(i) = hit {
            let e = store.entries.remove(i).unwrap();
            let found = (e.tokens.len(), Some(Rc::downgrade(&e.state)));
            store.entries.push_back(e);
            found
        } else {
            (0, None)
        };
        // A private hint without a publication destination needs only the
        // restored state and one suffix. A miss runs the intact submission.
        if !self.stop_at_prefix && store.budget == 0 {
            if offset == 0 {
                return Ok(None);
            }
            boundary = offset;
        } else {
            boundary = boundary.max(offset);
        }
        let generation = Rc::downgrade(&store.generation);
        drop(store);
        Ok(Some(PrefixPrefill {
            exact: None,
            cache: self.for_span(selected),
            generation,
            saved,
            media,
            offset: base + offset,
            tokens: ids[..boundary].into(),
            prefix: if offset < boundary {
                Some(prepare(ids[offset..boundary].to_vec())?)
            } else {
                None
            },
            suffix: (!self.stop_at_prefix)
                .then(|| prepare(ids[boundary..].to_vec()))
                .transpose()?,
        }))
    }
}

/// Prepared spans and a settled checkpoint for a single plain-text prefill.
#[derive(Clone)]
pub struct PrefixPrefill<P> {
    pub(crate) media: Option<DraftMediaPrefix>,
    pub(crate) exact: Option<(String, usize)>,
    cache: SpeculativePromptCache,
    generation: Weak<()>,
    pub(crate) saved: Option<Weak<dyn Any>>,
    pub(crate) offset: usize,
    pub(crate) tokens: Rc<[u32]>,
    pub(crate) prefix: Option<P>,
    pub(crate) suffix: Option<P>,
}

impl<P> PrefixPrefill<P> {
    pub(crate) fn previous_token(&self) -> u32 {
        if self.cache.extension {
            self.cache.hints[0]
                .tokens
                .last()
                .expect("nonempty extension base")
        } else {
            self.tokens[self.offset - self.media.map_or(0, |m| m.positions) - 1]
        }
    }

    pub(crate) fn coordinated(&self) -> bool {
        self.cache.coordinated
    }

    // A restore can fail after modifying one rank. Settle that outcome
    // everywhere before any rank enters the next collective forward.
    pub(super) fn restore<S: 'static, R, E>(
        &mut self,
        copy: impl FnOnce(&S) -> Result<Option<R>, E>,
        agree: impl FnOnce(
            TextPreparationStage,
            TextPreparationStatus,
        ) -> Result<TextPreparationOutcome, BackendFailure>,
        failure: impl Fn(&'static str) -> E,
    ) -> Result<Option<R>, E> {
        let saved = self.saved.take().and_then(|s| s.upgrade());
        let local = match saved.as_deref().and_then(|s| s.downcast_ref::<S>()) {
            Some(snapshot) => copy(snapshot),
            None => Ok(None),
        };
        if !self.coordinated() {
            return local;
        }
        let stage = TextPreparationStage::Prompt;
        finish_preparation(
            stage,
            local.and_then(|v| v.ok_or_else(|| failure("missing agreed speculative prefix"))),
            |status| agree(stage, status),
            |_| failure("speculative prefix restore agreement failed"),
        )
        .map(Some)
    }

    pub(crate) fn publish<S: 'static, E>(
        &self,
        estimate: Option<u64>,
        snapshot: impl FnOnce() -> Result<S, E>,
    ) -> Result<(), E> {
        self.publish_optional(estimate, || snapshot().map(Some))
    }

    pub(crate) fn publish_optional<S: 'static, E>(
        &self,
        estimate: Option<u64>,
        snapshot: impl FnOnce() -> Result<Option<S>, E>,
    ) -> Result<(), E> {
        if (self.exact.is_some() || self.media.is_some()) && !self.cache.stop_at_prefix {
            return Ok(());
        }
        let Some(bytes) = estimate
            .and_then(|n| n.checked_add(self.exact.as_ref().map_or(0, |(key, _)| key.len() as u64)))
            .and_then(|n| {
                if self.cache.stop_at_prefix {
                    Some(n)
                } else {
                    n.checked_add(std::mem::size_of_val(&*self.tokens) as u64)
                }
            })
            .and_then(|n| n.checked_add(std::mem::size_of::<Entry>() as u64))
        else {
            return Ok(());
        };
        let mut store = self.cache.store.borrow_mut();
        if self.generation.strong_count() == 0 {
            return Ok(());
        }
        if bytes > store.budget {
            store.declined = true;
            return Ok(());
        }
        while store.retained > store.budget - bytes {
            let oldest = store.entries.pop_front().unwrap();
            store.retained -= oldest.bytes;
        }
        let Some(snapshot) = snapshot()? else {
            return Ok(());
        };
        let state = Rc::new(snapshot);
        store.entries.push_back(Entry {
            media: self.media,
            exact: self.exact.clone(),
            tokens: if self.cache.stop_at_prefix {
                let previous = self.cache.extension.then(|| &self.cache.hints[0].tokens);
                PrefixKey::extend(previous, &self.tokens)
            } else {
                PrefixKey::Submitted(self.tokens.clone())
            },
            state,
            bytes,
        });
        store.retained += bytes;
        Ok(())
    }
}

/// Evaluates the uncached spans of a causal prompt. The route defines the
/// complete mutable model state at the boundary, independently of sampling.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prefill_causal<P, C, S: 'static, O: Clone + 'static, E>(
    full: P,
    fragments: Option<Box<PrefixPrefill<P>>>,
    cache: &mut C,
    mut evaluate: impl FnMut(&P, &mut C) -> Result<(O, usize), E>,
    restore: impl FnOnce(&S, &mut C) -> Result<(), E>,
    agree: impl FnOnce(
        TextPreparationStage,
        TextPreparationStatus,
    ) -> Result<TextPreparationOutcome, BackendFailure>,
    failure: impl Fn(&'static str) -> E,
    estimate: impl FnOnce(&C) -> Option<u64>,
    save: impl FnOnce(&C) -> Result<S, E>,
    score_bytes: impl FnOnce(&O) -> Option<oi_kit_inference_core::execution_control::SnapshotEstimate>,
) -> Result<(O, usize, usize), E> {
    if let Some(mut spans) = fragments {
        if let Some((_, positions)) = &spans.exact {
            if let Some(saved) = spans.saved.as_ref().and_then(|s| s.upgrade()) {
                if let Some((snapshot, output)) = saved.downcast_ref::<(S, O)>() {
                    restore(snapshot, cache)?;
                    return Ok((output.clone(), 0, *positions));
                }
            }
            let (output, count) = evaluate(&full, cache)?;
            let bytes =
                estimate(cache).and_then(|n| n.checked_add(score_bytes(&output)?.retained_bytes));
            spans.publish(bytes, || save(cache).map(|state| (state, output.clone())))?;
            return Ok((output, count, 0));
        }
        if spans.saved.is_some()
            && spans
                .restore(|state| restore(state, cache).map(Some), agree, failure)?
                .is_none()
        {
            let (output, count) = evaluate(&full, cache)?;
            return Ok((output, count, 0));
        }
        let mut evaluated = 0;
        if let Some(prefix) = spans.prefix.take() {
            let (output, count) = evaluate(&prefix, cache)?;
            evaluated = count;
            spans.publish(estimate(cache), || save(cache))?;
            if spans.suffix.is_none() {
                return Ok((output, count, spans.offset));
            }
        }
        let (output, count) = evaluate(spans.suffix.as_ref().expect("submitted suffix"), cache)?;
        Ok((output, evaluated + count, spans.offset))
    } else {
        let (output, count) = evaluate(&full, cache)?;
        Ok((output, count, 0))
    }
}
