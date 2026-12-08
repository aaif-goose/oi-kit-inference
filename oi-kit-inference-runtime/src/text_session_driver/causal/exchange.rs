//! One member's part in a partition's exchange of a sampled token.

use oi_kit_inference_core::backend::{
    SampledTokenContribution as Contribution, SampledTokenFailure,
};
use oi_kit_inference_nn::ClassifiedError;

/// Failure of one member's sampling step.
#[derive(Debug)]
pub(super) enum StepFailure<E> {
    /// The error this member reports.
    Report(E),
    /// This member failed before the exchange, and the exchange that was
    /// to carry its failure to the other members failed as well.
    Undelivered {
        /// This member's own failure.
        own: E,
        /// The exchange's failure, as the sampling completion returned it.
        communication: E,
    },
}

/// Runs one member's sampling step on a partition: the sampling member
/// selects, every member enters `exchange`, and the outcome goes to
/// `finish` together with the member's sampling scope.
///
/// `samples` tells whether this member is the sampling rank. A receiving
/// member passes the token it received to `received` before `finish`.
///
/// A member whose setup failed has no scope, but still enters the
/// exchange with its failure, so no member waits for it, and every member
/// fails in the same step. A member that failed reports its own failure
/// when the exchange delivered it, and [`StepFailure::Undelivered`] when
/// the exchange itself failed, so a fenced communication authority is
/// never hidden behind it.
pub(super) fn sample_and_exchange<S, E, Scope, T>(
    setup: Result<Scope, E>,
    samples: bool,
    sample: impl FnOnce() -> Result<S, E>,
    exchange: impl FnOnce(Contribution<S>) -> Result<S, E>,
    received: impl FnOnce(&S),
    finish: impl FnOnce(Scope, Result<S, E>) -> Result<T, E>,
) -> Result<T, StepFailure<E>>
where
    E: ClassifiedError + std::error::Error + 'static,
{
    let scope = match setup {
        Ok(scope) => scope,
        Err(own) => {
            return Err(match exchange(Contribution::Failed(own.failure_kind())) {
                Err(communication) if !delivered(&communication) => {
                    StepFailure::Undelivered { own, communication }
                }
                _ => StepFailure::Report(own),
            });
        }
    };
    let (contribution, failure) = match samples.then(sample) {
        None => (Contribution::Receive, None),
        Some(Ok(token)) => (Contribution::Sampled(token), None),
        Some(Err(error)) => (Contribution::Failed(error.failure_kind()), Some(error)),
    };
    let exchanged = exchange(contribution);
    let token = match (failure, exchanged) {
        (Some(own), Err(communication)) if !delivered(&communication) => {
            return Err(match finish(scope, Err(communication)) {
                Err(communication) => StepFailure::Undelivered { own, communication },
                Ok(_) => StepFailure::Report(own),
            });
        }
        (Some(own), Err(delivered)) => {
            // The completion settles the failure as every member received
            // it; the caller is told this member's own failure.
            return Err(StepFailure::Report(match finish(scope, Err(delivered)) {
                Err(error) if !self::delivered(&error) => error,
                _ => own,
            }));
        }
        (Some(own), Ok(_)) => Err(own),
        (None, exchanged) => exchanged.inspect(|token| {
            if !samples {
                received(token);
            }
        }),
    };
    finish(scope, token).map_err(StepFailure::Report)
}

/// Whether an exchange's failure is a member's failure that the exchange
/// delivered, rather than a failure of the exchange itself.
fn delivered(error: &(dyn std::error::Error + 'static)) -> bool {
    let mut source = Some(error);
    while let Some(current) = source {
        if current.is::<SampledTokenFailure>() {
            return true;
        }
        source = current.source();
    }
    false
}

#[cfg(test)]
mod tests {
    //! Two members run their sampling steps on two threads against an
    //! in-memory exchange that, like a collective, completes only once
    //! every member contributed, and fails after a deadline otherwise.

    use super::*;
    use oi_kit_inference_core::{
        backend::SampledTokenFailure, BackendFailure, BackendFailureKind as Kind,
    };
    use std::{
        sync::{Arc, Condvar, Mutex},
        time::{Duration, Instant},
    };

    const SAMPLING: usize = 1;
    const DEADLINE: Duration = Duration::from_secs(2);

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Part {
        Sampled(u32),
        Failed(Kind),
        Receive,
    }

    #[derive(Default)]
    struct FakeExchange {
        parts: Mutex<[Option<Part>; 2]>,
        arrived: Condvar,
    }

    impl FakeExchange {
        fn exchange(
            &self,
            member: usize,
            contribution: Contribution<u32>,
        ) -> Result<u32, BackendFailure> {
            let part = match contribution {
                Contribution::Sampled(token) => Part::Sampled(token),
                Contribution::Failed(kind) => Part::Failed(kind),
                Contribution::Receive => Part::Receive,
            };
            let mut parts = self.parts.lock().unwrap();
            parts[member] = Some(part);
            self.arrived.notify_all();
            let (parts, timeout) = self
                .arrived
                .wait_timeout_while(parts, DEADLINE, |parts| parts.iter().any(Option::is_none))
                .unwrap();
            if timeout.timed_out() {
                return Err(BackendFailure::new(
                    Kind::InvalidSession,
                    std::io::Error::other("a member did not contribute before the deadline"),
                ));
            }
            // The sampling member's failure first, then the lowest member's.
            let failed = std::iter::once(SAMPLING)
                .chain(0..parts.len())
                .find_map(|member| match parts[member] {
                    Some(Part::Failed(kind)) => Some(SampledTokenFailure::new(member, kind)),
                    _ => None,
                });
            match (failed, parts[SAMPLING]) {
                (Some(failure), _) => Err(BackendFailure::classified(failure)),
                (None, Some(Part::Sampled(token))) => Ok(token),
                _ => Err(BackendFailure::invalid_input("no token was contributed")),
            }
        }
    }

    /// What one member's step does locally.
    #[derive(Clone, Copy)]
    struct Member {
        setup: Option<Kind>,
        selection: Result<u32, Kind>,
    }

    const RECEIVER: Member = Member {
        setup: None,
        selection: Ok(0),
    };

    fn failure(kind: Kind, message: &'static str) -> BackendFailure {
        BackendFailure::new(kind, std::io::Error::other(message))
    }

    /// Outcome of one member's step, the outcome its `finish` was handed,
    /// the token it received and how long the step took.
    struct Outcome {
        result: Result<u32, StepFailure<BackendFailure>>,
        finished: Option<Result<u32, (String, Option<SampledTokenFailure>)>>,
        received: Option<u32>,
        elapsed: Duration,
    }

    fn run_member(
        exchange: &FakeExchange,
        index: usize,
        member: Member,
        exchange_with: impl FnOnce(
            &FakeExchange,
            usize,
            Contribution<u32>,
        ) -> Result<u32, BackendFailure>,
    ) -> Outcome {
        let started = Instant::now();
        let mut finished = None;
        let mut received = None;
        let setup = match member.setup {
            Some(kind) => Err(failure(kind, "setup failed")),
            None => Ok(()),
        };
        let result = sample_and_exchange(
            setup,
            index == SAMPLING,
            || {
                member
                    .selection
                    .map_err(|kind| failure(kind, "selection failed"))
            },
            |contribution| exchange_with(exchange, index, contribution),
            |token| received = Some(*token),
            |(), token: Result<u32, BackendFailure>| {
                finished = Some(
                    token
                        .as_ref()
                        .copied()
                        .map_err(|error| (format!("{error}"), sampled_token_failure(error))),
                );
                token
            },
        );
        Outcome {
            result,
            finished,
            received,
            elapsed: started.elapsed(),
        }
    }

    fn run_pair(members: [Member; 2]) -> [Outcome; 2] {
        let exchange = Arc::new(FakeExchange::default());
        let [first, second] = [0, 1].map(|index| {
            let exchange = Arc::clone(&exchange);
            let member = members[index];
            std::thread::spawn(move || {
                run_member(&exchange, index, member, |exchange, index, contribution| {
                    exchange.exchange(index, contribution)
                })
            })
        });
        [first.join().unwrap(), second.join().unwrap()]
    }

    fn reported(outcome: &Outcome) -> &BackendFailure {
        match &outcome.result {
            Err(StepFailure::Report(error)) => error,
            other => panic!(
                "expected a reported failure, got {:?}",
                other.as_ref().map(|_| ())
            ),
        }
    }

    fn sampled_token_failure(error: &BackendFailure) -> Option<SampledTokenFailure> {
        let mut source: Option<&(dyn std::error::Error + 'static)> = Some(error);
        while let Some(current) = source {
            if let Some(failure) = current.downcast_ref::<SampledTokenFailure>() {
                return Some(*failure);
            }
            source = current.source();
        }
        None
    }

    fn assert_prompt(outcomes: &[Outcome; 2]) {
        for (index, outcome) in outcomes.iter().enumerate() {
            assert!(
                outcome.elapsed < DEADLINE / 2,
                "member {index} returned after {:?}, not before the exchange deadline",
                outcome.elapsed
            );
        }
    }

    #[test]
    fn token_reaches_every_member() {
        let sampling = Member {
            setup: None,
            selection: Ok(42),
        };
        let outcomes = run_pair([RECEIVER, sampling]);
        assert_prompt(&outcomes);
        for outcome in &outcomes {
            assert_eq!(outcome.result.as_ref().ok(), Some(&42));
            assert_eq!(outcome.finished, Some(Ok(42)));
        }
        assert_eq!(outcomes[0].received, Some(42));
        assert_eq!(outcomes[1].received, None);
    }

    #[test]
    fn selection_failure_reaches_every_member() {
        let sampling = Member {
            setup: None,
            selection: Err(Kind::InvalidInput),
        };
        let outcomes = run_pair([RECEIVER, sampling]);
        assert_prompt(&outcomes);
        let receiver = reported(&outcomes[0]);
        assert_eq!(receiver.kind(), Kind::InvalidInput);
        assert_eq!(
            sampled_token_failure(receiver),
            Some(SampledTokenFailure::new(SAMPLING, Kind::InvalidInput))
        );
        let sampler = reported(&outcomes[1]);
        assert_eq!(sampler.kind(), Kind::InvalidInput);
        assert_eq!(sampled_token_failure(sampler), None, "{sampler}");
        assert_eq!(outcomes[0].received, None);
    }

    #[test]
    fn undelivered_selection_failure_surfaces_the_communication_error() {
        let sampling = Member {
            setup: None,
            selection: Err(Kind::InvalidInput),
        };
        let outcome = run_member(&FakeExchange::default(), SAMPLING, sampling, |_, _, _| {
            Err(failure(Kind::InvalidSession, "broadcast timed out"))
        });
        let Err(StepFailure::Undelivered { own, communication }) = &outcome.result else {
            panic!(
                "expected the communication failure, got {:?}",
                outcome.result.as_ref().map(|_| ())
            );
        };
        assert_eq!(own.kind(), Kind::InvalidInput, "{own}");
        assert_eq!(
            communication.kind(),
            Kind::InvalidSession,
            "{communication}"
        );
        // The completion sees the failed exchange, not a settled selection
        // failure, so a backend keeps its unresolved work fenced.
        let finished = outcome.finished.expect("the scope is finished");
        assert!(
            finished
                .as_ref()
                .is_err_and(|(error, _)| error.contains("broadcast timed out")),
            "{finished:?}"
        );
    }

    #[test]
    fn delivered_selection_failure_settles_as_delivered() {
        let sampling = Member {
            setup: None,
            selection: Err(Kind::InvalidInput),
        };
        let outcomes = run_pair([RECEIVER, sampling]);
        assert_prompt(&outcomes);
        // Both completions are handed the failure as the exchange delivered
        // it, which tells a backend that the step's communication settled.
        for (index, outcome) in outcomes.iter().enumerate() {
            let finished = outcome.finished.as_ref().expect("the scope is finished");
            assert_eq!(
                finished
                    .as_ref()
                    .err()
                    .and_then(|(_, delivered)| *delivered),
                Some(SampledTokenFailure::new(SAMPLING, Kind::InvalidInput)),
                "member {index}: {finished:?}"
            );
        }
        // The sampling rank still reports its own selection failure.
        let sampler = reported(&outcomes[1]);
        assert_eq!(sampler.kind(), Kind::InvalidInput);
        assert!(
            sampler.to_string().contains("selection failed"),
            "{sampler}"
        );
    }

    #[test]
    fn sampling_setup_failure_reaches_every_member() {
        let sampling = Member {
            setup: Some(Kind::Io),
            selection: Ok(42),
        };
        let outcomes = run_pair([RECEIVER, sampling]);
        assert_prompt(&outcomes);
        let receiver = reported(&outcomes[0]);
        assert_eq!(
            sampled_token_failure(receiver),
            Some(SampledTokenFailure::new(SAMPLING, Kind::Io)),
            "{receiver}"
        );
        assert_eq!(outcomes[0].received, None);
        let sampler = reported(&outcomes[1]);
        assert_eq!(sampler.kind(), Kind::Io);
        assert!(sampler.to_string().contains("setup failed"), "{sampler}");
        // Without a scope there is nothing to finish.
        assert!(outcomes[1].finished.is_none());
    }

    #[test]
    fn receiving_setup_failure_reaches_every_member() {
        let receiver = Member {
            setup: Some(Kind::ResourceExhausted),
            selection: Ok(0),
        };
        let sampling = Member {
            setup: None,
            selection: Ok(42),
        };
        let outcomes = run_pair([receiver, sampling]);
        assert_prompt(&outcomes);
        let failure = SampledTokenFailure::new(0, Kind::ResourceExhausted);
        // The selected token is not published: the sampling rank's step
        // fails with the receiving rank's failure, as delivered.
        let sampler = reported(&outcomes[1]);
        assert_eq!(sampler.kind(), Kind::ResourceExhausted, "{sampler}");
        assert_eq!(sampled_token_failure(sampler), Some(failure), "{sampler}");
        let finished = outcomes[1]
            .finished
            .as_ref()
            .expect("the scope is finished");
        assert_eq!(
            finished
                .as_ref()
                .err()
                .and_then(|(_, delivered)| *delivered),
            Some(failure)
        );
        let receiver = reported(&outcomes[0]);
        assert_eq!(receiver.kind(), Kind::ResourceExhausted);
        assert!(receiver.to_string().contains("setup failed"), "{receiver}");
        assert!(outcomes[0].finished.is_none());
        assert_eq!(outcomes[0].received, None);
    }

    #[test]
    fn undelivered_setup_failure_surfaces_the_communication_error() {
        let sampling = Member {
            setup: Some(Kind::Io),
            selection: Ok(42),
        };
        let outcome = run_member(&FakeExchange::default(), SAMPLING, sampling, |_, _, _| {
            Err(failure(Kind::InvalidSession, "broadcast timed out"))
        });
        let Err(StepFailure::Undelivered { own, communication }) = &outcome.result else {
            panic!(
                "expected the communication failure, got {:?}",
                outcome.result.as_ref().map(|_| ())
            );
        };
        assert_eq!(own.kind(), Kind::Io, "{own}");
        assert_eq!(
            communication.kind(),
            Kind::InvalidSession,
            "{communication}"
        );
        assert!(outcome.finished.is_none());
    }
}
