//! Request-independent, byte-bounded snapshots scoped to one target and draft pair.

use std::{
    any::Any,
    cell::RefCell,
    collections::VecDeque,
    rc::{Rc, Weak},
};

struct Entry {
    tokens: Rc<[u32]>,
    state: Rc<dyn Any>,
    bytes: u64,
}

struct Entries {
    session: String,
    generation: Rc<()>,
    budget: u64,
    retained: u64,
    entries: VecDeque<Entry>,
}

impl Entries {
    fn clear(&mut self) {
        self.entries.clear();
        self.retained = 0;
        self.generation = Rc::new(());
    }
}

/// Retains settled native target and assistant state for a single generation owner.
#[derive(Clone)]
pub struct SpeculativePromptCache(Rc<RefCell<Entries>>);

impl SpeculativePromptCache {
    /// Creates an empty cache with a hard retained-byte ceiling.
    pub fn new(budget: u64) -> Self {
        Self(Rc::new(RefCell::new(Entries {
            session: String::new(),
            generation: Rc::new(()),
            budget,
            retained: 0,
            entries: VecDeque::new(),
        })))
    }

    /// Discards snapshots when the caller can replace the paired source.
    pub fn clear(&self) {
        self.0.borrow_mut().clear();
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
        let spans = self.prepare(session, &ids, &mut prepare)?;
        let mut prompt = prepare(ids)?;
        prompt.speculative_prefix = spans.map(Box::new);
        Ok(prompt)
    }

    /// Prepares exact plain token spans for resume, extending the cached prefix when possible.
    fn prepare<P, E>(
        &self,
        session: &str,
        ids: &[u32],
        mut prepare: impl FnMut(Vec<u32>) -> Result<P, E>,
    ) -> Result<Option<PrefixPrefill<P>>, E> {
        let Some(last) = ids.len().checked_sub(1).filter(|n| *n > 0) else {
            return Ok(None);
        };
        // Leave a fresh scoring row and tolerate changes to the previous chat trailer.
        let boundary = if last >= 64 {
            last / 64 * 64
        } else {
            last.div_ceil(2)
        };
        let mut store = self.0.borrow_mut();
        if store.session != session {
            store.clear();
            store.session = session.to_owned();
        }
        let hit = store
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.tokens.len() <= boundary && ids.starts_with(&e.tokens))
            .max_by_key(|(_, e)| e.tokens.len())
            .map(|(i, _)| i);
        let (offset, saved) = if let Some(i) = hit {
            let e = store.entries.remove(i).unwrap();
            let found = (e.tokens.len(), Some(Rc::downgrade(&e.state)));
            store.entries.push_back(e);
            found
        } else {
            (0, None)
        };
        let generation = Rc::downgrade(&store.generation);
        drop(store);
        Ok(Some(PrefixPrefill {
            cache: self.clone(),
            generation,
            saved,
            offset,
            tokens: ids[..boundary].into(),
            prefix: if offset < boundary {
                Some(prepare(ids[offset..boundary].to_vec())?)
            } else {
                None
            },
            suffix: prepare(ids[boundary..].to_vec())?,
        }))
    }
}

/// Prepared spans and a settled checkpoint for a single plain-text prefill.
#[derive(Clone)]
pub struct PrefixPrefill<P> {
    cache: SpeculativePromptCache,
    generation: Weak<()>,
    pub(crate) saved: Option<Weak<dyn Any>>,
    pub(crate) offset: usize,
    pub(crate) tokens: Rc<[u32]>,
    pub(crate) prefix: Option<P>,
    pub(crate) suffix: P,
}

impl<P> PrefixPrefill<P> {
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
        let Some(bytes) = estimate
            .and_then(|n| n.checked_add(std::mem::size_of_val(&*self.tokens) as u64))
            .and_then(|n| n.checked_add(std::mem::size_of::<Entry>() as u64))
        else {
            return Ok(());
        };
        let mut store = self.cache.0.borrow_mut();
        if self.generation.strong_count() == 0 || bytes > store.budget {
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
            tokens: self.tokens.clone(),
            state,
            bytes,
        });
        store.retained += bytes;
        Ok(())
    }
}

/// Evaluates the uncached spans of a causal prompt. The route defines the
/// complete mutable model state at the boundary, independently of sampling.
pub(crate) fn prefill_causal<P, C, S: 'static, O, E>(
    full: P,
    fragments: Option<Box<PrefixPrefill<P>>>,
    cache: &mut C,
    mut evaluate: impl FnMut(&P, &mut C) -> Result<(O, usize), E>,
    restore: impl FnOnce(&S, &mut C) -> Result<(), E>,
    estimate: impl FnOnce(&C) -> Option<u64>,
    save: impl FnOnce(&C) -> Result<S, E>,
) -> Result<(O, usize, usize), E> {
    if let Some(mut spans) = fragments {
        if let Some(saved) = spans.saved.take() {
            if let Some(snapshot) = saved.upgrade().and_then(|state| state.downcast::<S>().ok()) {
                restore(&snapshot, cache)?;
            } else {
                let (output, count) = evaluate(&full, cache)?;
                return Ok((output, count, 0));
            }
        }
        let mut evaluated = 0;
        if let Some(prefix) = spans.prefix.take() {
            evaluated = evaluate(&prefix, cache)?.1;
            spans.publish(estimate(cache), || save(cache))?;
        }
        let (output, count) = evaluate(&spans.suffix, cache)?;
        Ok((output, evaluated + count, spans.offset))
    } else {
        let (output, count) = evaluate(&full, cache)?;
        Ok((output, count, 0))
    }
}
