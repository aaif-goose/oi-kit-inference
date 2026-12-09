//! Completions of submitted work and composition of their consumers.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::error::{Error, Result};
use crate::stream::StreamInner;
use crate::timeline::{Releasable, SmallList, Status};

struct CompletionInner {
    /// At most one sequence point per stream.
    points: SmallList<(Arc<StreamInner>, u64)>,
}

/// The completion of submitted work: a set of `(stream, sequence number)`
/// points, at most one per stream.
///
/// Failure is sticky. A point whose stream failed at or before it reports
/// the failure forever, and a completion with a failed point never becomes
/// releasable: values retained until it are quarantined instead.
///
/// Creating a completion records nothing. An event is recorded at a point
/// only when the completion is observed, waited for, ordered after, or used
/// for retention, and one event covers every earlier point on its stream.
#[derive(Clone)]
pub struct Completion {
    inner: Arc<CompletionInner>,
}

impl std::fmt::Debug for Completion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let points: Vec<(u64, u64)> = self
            .inner
            .points
            .as_slice()
            .iter()
            .map(|(stream, seq)| (stream.id(), *seq))
            .collect();
        f.debug_struct("Completion")
            .field("points", &points)
            .finish_non_exhaustive()
    }
}

impl Completion {
    pub(crate) fn point(stream: Arc<StreamInner>, seq: u64) -> Self {
        let points = if seq == 0 {
            SmallList::Empty
        } else {
            SmallList::One((stream, seq))
        };
        Self::from_points(points)
    }

    /// Builds a completion from per-stream points, which must name each
    /// stream at most once.
    pub(crate) fn from_points(points: SmallList<(Arc<StreamInner>, u64)>) -> Self {
        Self {
            inner: Arc::new(CompletionInner { points }),
        }
    }

    /// A completion that is already complete.
    pub fn ready() -> Self {
        Self::from_points(SmallList::Empty)
    }

    /// The completion of all of `completions`: the latest point per stream.
    pub fn join<'a>(completions: impl IntoIterator<Item = &'a Completion>) -> Self {
        let mut points: SmallList<(Arc<StreamInner>, u64)> = SmallList::Empty;
        for completion in completions {
            for (stream, seq) in completion.inner.points.as_slice() {
                match points
                    .as_mut_slice()
                    .iter_mut()
                    .find(|(other, _)| other.id() == stream.id())
                {
                    Some(slot) => slot.1 = slot.1.max(*seq),
                    None => points.push((Arc::clone(stream), *seq)),
                }
            }
        }
        Self::from_points(points)
    }

    pub(crate) fn points(&self) -> &[(Arc<StreamInner>, u64)] {
        self.inner.points.as_slice()
    }

    /// Records events covering every point, so that the completion can be
    /// observed later.
    pub(crate) fn ensure_recorded(&self) {
        for (stream, seq) in self.inner.points.as_slice() {
            stream.ensure_recorded(*seq);
        }
    }

    /// Calls `found` with every point of this completion.
    pub(crate) fn visit_points(&self, found: &mut impl FnMut(&Arc<StreamInner>, u64)) {
        for (stream, seq) in self.inner.points.as_slice() {
            found(stream, *seq);
        }
    }

    /// Whether the work is known to be releasable, from the streams'
    /// watermarks only: never records or queries events.
    pub(crate) fn known_release_status(&self) -> Status {
        self.inner
            .points
            .as_slice()
            .iter()
            .fold(Status::Complete, |status, (stream, seq)| {
                status.and(stream.known_status(*seq))
            })
    }

    pub(crate) fn status(&self) -> Status {
        self.inner
            .points
            .as_slice()
            .iter()
            .fold(Status::Complete, |status, (stream, seq)| {
                status.and(stream.status(*seq))
            })
    }

    /// Whether the submitted work has completed, without blocking. A failed
    /// submission returns its sticky error.
    pub fn is_complete(&self) -> Result<bool> {
        match self.status() {
            Status::Complete => Ok(true),
            Status::Pending => Ok(false),
            Status::Failed(reason) => Err(Error::ExecutionFailed(reason)),
        }
    }

    /// Blocks until the submitted work completes.
    pub fn wait(&self) -> Result<()> {
        for (stream, seq) in self.inner.points.as_slice() {
            stream.wait(*seq)?;
        }
        Ok(())
    }

    /// Blocks until the submitted work completes or `timeout` passes:
    /// `Ok(true)` once it completed, `Ok(false)` while it is still pending
    /// at the deadline, the sticky error if it failed. Unlike [`Self::wait`],
    /// this polls instead of blocking in the runtime, so it returns at the
    /// deadline even when the work never completes.
    pub fn wait_timeout(&self, timeout: Duration) -> Result<bool> {
        let Some(deadline) = Instant::now().checked_add(timeout) else {
            return self.wait().map(|()| true);
        };
        for (stream, seq) in self.inner.points.as_slice() {
            if !stream.wait_until(*seq, deadline)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Whether the work completed without failure, so retained resources
    /// may be released. Never blocks.
    pub fn resources_releasable(&self) -> bool {
        self.release_status() == Status::Complete
    }
}

impl Releasable for Completion {
    fn release_status(&self) -> Status {
        self.status()
    }
}
