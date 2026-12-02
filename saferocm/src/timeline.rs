//! Host-side bookkeeping of stream timelines, independent of HIP.
//!
//! A stream numbers its submissions with a monotonic sequence number that is
//! assigned under the stream's submission lock together with the enqueue, so
//! sequence order equals execution order on the stream. Completion markers
//! (pooled HIP events) are recorded only at sequence points that something
//! depends on. [`Watermark`] keeps the recorded markers in order and advances
//! the stream's completed watermark by polling them. [`UseSet`] remembers the
//! highest sequence number per stream at which a resource was used; a
//! resource keeps one for all uses and one for writes, so that a submission
//! can be ordered after conflicting work of other streams.
//! [`DeferredQueue`] holds values until their completion becomes releasable,
//! and quarantines them when it fails.
//!
//! This module depends only on `std`, so the bookkeeping can be exercised
//! with fake markers.

use std::collections::VecDeque;
use std::sync::Arc;

/// Observation of one completion marker or completion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Status {
    Pending,
    Complete,
    Failed(String),
}

impl Status {
    /// Combines two observations: any failure wins, then any pending.
    pub(crate) fn and(self, other: Status) -> Status {
        match (self, other) {
            (Status::Failed(reason), _) | (_, Status::Failed(reason)) => Status::Failed(reason),
            (Status::Pending, _) | (_, Status::Pending) => Status::Pending,
            _ => Status::Complete,
        }
    }
}

/// A recorded completion marker.
pub(crate) trait Marker {
    fn query(&self) -> Status;
}

/// How to cover a sequence number with a marker.
pub(crate) enum RecordPlan<M> {
    /// Already covered by a recorded marker or the completed watermark.
    Covered,
    /// Re-record this unshared newest marker at the new tail; nothing else
    /// observes it, so moving it later only delays its completion.
    Reuse(Arc<M>),
    /// Record a fresh marker at the tail and push it.
    Fresh,
}

/// The recorded markers of one stream and its completed watermark.
pub(crate) struct Watermark<M> {
    pending: VecDeque<(u64, Arc<M>)>,
    recorded: u64,
    completed: u64,
    failure: Option<(u64, String)>,
}

impl<M: Marker> Default for Watermark<M> {
    fn default() -> Self {
        Self {
            pending: VecDeque::new(),
            recorded: 0,
            completed: 0,
            failure: None,
        }
    }
}

impl<M: Marker> Watermark<M> {
    /// Highest sequence number known complete.
    pub(crate) fn completed(&self) -> u64 {
        self.completed
    }

    pub(crate) fn pending_markers(&self) -> usize {
        self.pending.len()
    }

    pub(crate) fn failure(&self) -> Option<&(u64, String)> {
        self.failure.as_ref()
    }

    /// Decides how `seq` gets covered. A failed `seq` needs no marker. With
    /// `cap` markers in flight, the newest one is re-recorded when nothing
    /// else holds it.
    pub(crate) fn plan(&self, seq: u64, cap: usize) -> RecordPlan<M> {
        let failed = matches!(&self.failure, Some((from, _)) if seq >= *from);
        if failed || seq <= self.recorded || seq <= self.completed {
            return RecordPlan::Covered;
        }
        match self.pending.back() {
            Some((_, marker)) if self.pending.len() >= cap && Arc::strong_count(marker) == 1 => {
                RecordPlan::Reuse(Arc::clone(marker))
            }
            _ => RecordPlan::Fresh,
        }
    }

    /// Registers a marker recorded after submission `tail`. A reused marker
    /// is the current newest one and moves to `tail`.
    pub(crate) fn recorded_at(&mut self, tail: u64, marker: Arc<M>) {
        debug_assert!(tail >= self.recorded);
        match self.pending.back_mut() {
            Some(back) if Arc::ptr_eq(&back.1, &marker) => back.0 = tail,
            _ => self.pending.push_back((tail, marker)),
        }
        self.recorded = tail;
    }

    /// Records that `seq` could not be covered or observed: the stream
    /// fails from there on. An earlier failure point is kept.
    pub(crate) fn fail(&mut self, seq: u64, reason: String) {
        let from = seq.max(self.completed + 1);
        match &self.failure {
            Some((existing, _)) if *existing <= from => {}
            _ => self.failure = Some((from, reason)),
        }
    }

    /// Polls markers in order, advancing the watermark up to the first
    /// failed sequence number. A completed marker recorded at or after the
    /// failure point shows that everything before that point ran, so it
    /// completes the submissions below the failure point. Returns the
    /// markers that completed so the caller can release them outside its
    /// lock, and the failure reason if a marker failed during this poll.
    pub(crate) fn advance(&mut self) -> (Vec<Arc<M>>, Option<String>) {
        let mut released = Vec::new();
        let mut failed = None;
        while let Some((seq, marker)) = self.pending.front() {
            match marker.query() {
                Status::Complete => {
                    self.completed = match &self.failure {
                        Some((from, _)) if *seq >= *from => self.completed.max(*from - 1),
                        _ => *seq,
                    };
                    let (_, marker) = self.pending.pop_front().expect("front exists");
                    released.push(marker);
                }
                Status::Pending => break,
                Status::Failed(reason) => {
                    let from = self.completed + 1;
                    if !matches!(&self.failure, Some((existing, _)) if *existing <= from) {
                        self.failure = Some((from, reason.clone()));
                        failed = Some(reason);
                    }
                    break;
                }
            }
        }
        (released, failed)
    }

    /// The status of `seq` from what is known, without polling. Failure is
    /// sticky: a sequence number at or after the failure never completes.
    pub(crate) fn status(&self, seq: u64) -> Status {
        match &self.failure {
            Some((from, reason)) if seq >= *from => Status::Failed(reason.clone()),
            _ if seq <= self.completed => Status::Complete,
            _ => Status::Pending,
        }
    }

    /// The oldest recorded marker that covers `seq`, if `seq` is not complete.
    pub(crate) fn covering(&self, seq: u64) -> Option<Arc<M>> {
        if seq <= self.completed {
            return None;
        }
        self.pending
            .iter()
            .find(|(covered, _)| *covered >= seq)
            .map(|(_, marker)| Arc::clone(marker))
    }

    /// Removes every marker, for teardown.
    pub(crate) fn drain(&mut self) -> Vec<Arc<M>> {
        self.pending.drain(..).map(|(_, marker)| marker).collect()
    }
}

/// A list that keeps one element inline and moves to the heap only for a
/// second one, so the common single-stream case allocates nothing.
#[derive(Default)]
pub(crate) enum SmallList<T> {
    #[default]
    Empty,
    One(T),
    Many(Vec<T>),
}

impl<T: Clone> Clone for SmallList<T> {
    fn clone(&self) -> Self {
        match self {
            Self::Empty => Self::Empty,
            Self::One(item) => Self::One(item.clone()),
            Self::Many(items) => Self::Many(items.clone()),
        }
    }
}

impl<T> SmallList<T> {
    pub(crate) fn as_slice(&self) -> &[T] {
        match self {
            Self::Empty => &[],
            Self::One(item) => std::slice::from_ref(item),
            Self::Many(items) => items,
        }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Empty => &mut [],
            Self::One(item) => std::slice::from_mut(item),
            Self::Many(items) => items,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.as_slice().len()
    }

    pub(crate) fn push(&mut self, item: T) {
        match std::mem::take(self) {
            Self::Empty => *self = Self::One(item),
            Self::One(first) => *self = Self::Many(vec![first, item]),
            Self::Many(mut items) => {
                items.push(item);
                *self = Self::Many(items);
            }
        }
    }

    pub(crate) fn retain(&mut self, mut keep: impl FnMut(&T) -> bool) {
        match self {
            Self::Empty => {}
            Self::One(item) => {
                if !keep(item) {
                    *self = Self::Empty;
                }
            }
            Self::Many(items) => items.retain(keep),
        }
    }

    /// Removes the first element, if any.
    pub(crate) fn remove_first(&mut self) {
        match self {
            Self::Empty => {}
            Self::One(_) => *self = Self::Empty,
            Self::Many(items) => {
                items.remove(0);
            }
        }
    }
}

impl<T> IntoIterator for SmallList<T> {
    type Item = T;
    type IntoIter = std::iter::Chain<std::option::IntoIter<T>, std::vec::IntoIter<T>>;

    fn into_iter(self) -> Self::IntoIter {
        match self {
            Self::Empty => None.into_iter().chain(Vec::new()),
            Self::One(item) => Some(item).into_iter().chain(Vec::new()),
            Self::Many(items) => None.into_iter().chain(items),
        }
    }
}

/// A stream as seen by use tracking.
pub(crate) trait Timeline {
    fn id(&self) -> u64;
    /// Highest sequence number known complete, without polling.
    fn completed(&self) -> u64;
}

/// How a submission uses a resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Access {
    Read,
    /// Written, and possibly read.
    Write,
}

/// The last use of a resource on each stream: the maximum sequence number.
pub(crate) struct UseSet<K> {
    entries: SmallList<(K, u64)>,
}

impl<K> Default for UseSet<K> {
    fn default() -> Self {
        Self {
            entries: SmallList::Empty,
        }
    }
}

impl<K: Timeline> UseSet<K> {
    /// Records a use at `seq` on `stream`, keeping the maximum per stream so
    /// that a late-arriving older use never hides a newer one. Entries whose
    /// stream already completed past their use are dropped.
    pub(crate) fn record(&mut self, stream: &K, seq: u64)
    where
        K: Clone,
    {
        self.entries
            .retain(|(other, used)| *used > other.completed());
        match self
            .entries
            .as_mut_slice()
            .iter_mut()
            .find(|(other, _)| other.id() == stream.id())
        {
            Some(slot) => slot.1 = slot.1.max(seq),
            None => {
                if seq > stream.completed() {
                    self.entries.push((stream.clone(), seq));
                }
            }
        }
    }

    /// Calls `found` for every use on a stream other than `stream` that is
    /// not known to be complete.
    pub(crate) fn others(&self, stream: u64, mut found: impl FnMut(&K, u64)) {
        for (other, used) in self.entries.as_slice() {
            if other.id() != stream && *used > other.completed() {
                found(other, *used);
            }
        }
    }

    pub(crate) fn take(&mut self) -> SmallList<(K, u64)> {
        std::mem::take(&mut self.entries)
    }

    pub(crate) fn snapshot(&self) -> SmallList<(K, u64)>
    where
        K: Clone,
    {
        self.entries.clone()
    }

    /// Forgets uses at or below the given per-stream sequence numbers.
    pub(crate) fn forget(&mut self, done: &[(K, u64)]) {
        self.entries.retain(|(stream, used)| {
            !done
                .iter()
                .any(|(other, seq)| other.id() == stream.id() && *seq >= *used)
        });
    }
}

/// Something whose releasability can be observed.
pub(crate) trait Releasable {
    fn release_status(&self) -> Status;
}

/// Values held until a completion is releasable. Values whose completion
/// failed are quarantined: kept forever and never handed back.
pub(crate) struct DeferredQueue<C, P> {
    /// Entries with their insertion number, in no particular order.
    pending: Vec<(C, P, u64)>,
    quarantined: Vec<(P, String)>,
    pushed: u64,
}

impl<C, P> Default for DeferredQueue<C, P> {
    fn default() -> Self {
        Self {
            pending: Vec::new(),
            quarantined: Vec::new(),
            pushed: 0,
        }
    }
}

impl<C: Releasable, P> DeferredQueue<C, P> {
    pub(crate) fn push(&mut self, completion: C, payload: P) {
        self.pushed += 1;
        self.pending.push((completion, payload, self.pushed));
    }

    /// The completion of the oldest pending entry whose payload matches.
    pub(crate) fn oldest(&self, matches: impl Fn(&P) -> bool) -> Option<&C> {
        self.pending
            .iter()
            .filter(|(_, payload, _)| matches(payload))
            .min_by_key(|(_, _, order)| *order)
            .map(|(completion, _, _)| completion)
    }

    /// Hands back every payload whose completion is releasable, judged by
    /// `status`, and moves failed ones to quarantine. `quarantine` is called
    /// for each newly quarantined payload.
    ///
    /// Only entries from position `from` on are judged; entries are pushed
    /// at the end and a poll moves only judged entries, so positions below
    /// the length after a poll hold entries that poll found pending.
    pub(crate) fn poll(
        &mut self,
        from: usize,
        status: impl Fn(&C) -> Status,
        mut quarantine: impl FnMut(&P, &str),
    ) -> Vec<P> {
        let mut released = Vec::new();
        let mut index = from;
        while index < self.pending.len() {
            match status(&self.pending[index].0) {
                Status::Pending => index += 1,
                Status::Complete => released.push(self.pending.swap_remove(index).1),
                Status::Failed(reason) => {
                    let (_, payload, _) = self.pending.swap_remove(index);
                    quarantine(&payload, &reason);
                    self.quarantined.push((payload, reason));
                }
            }
        }
        released
    }

    /// Removes the last pending entry in storage order for which `matches`
    /// holds and returns it with its former position. Recently pushed
    /// entries sit near the end, so the search usually stops early. Entries
    /// after that position move down by one; their relative order is kept.
    pub(crate) fn take_last(&mut self, matches: impl Fn(&C, &P) -> bool) -> Option<(C, P, usize)> {
        let index = self
            .pending
            .iter()
            .rposition(|(completion, payload, _)| matches(completion, payload))?;
        let (completion, payload, _) = self.pending.remove(index);
        Some((completion, payload, index))
    }

    pub(crate) fn len(&self) -> usize {
        self.pending.len()
    }

    pub(crate) fn pending(&self) -> impl Iterator<Item = (&C, &P)> {
        self.pending
            .iter()
            .map(|(completion, payload, _)| (completion, payload))
    }
}
