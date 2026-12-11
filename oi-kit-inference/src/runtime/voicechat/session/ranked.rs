//! Ranked orchestration through the ordinary transactional VoiceChat scheduler.

use oi_kit_inference_core::{
    consensus::{
        agree_submission_status_bounded, validate_ranked_identity_bounded,
        BoundedConsensusTransport,
    },
    scheduler::{RequestStatus, SchedulerError, SemanticStateTransaction, WorkId},
    BoundedCompletionWait, ParallelRankTopology,
};
use std::time::{Duration, Instant};

use super::{
    capture, TrackedOutput, VoiceChatAdvance, VoiceChatExecutionError, VoiceChatPreparation,
    VoiceChatPublicationBranch, VoiceChatPublicationState, VoiceChatSession,
    VoiceChatSessionConfig, VoiceChatSessionError, VoiceChatSessionProgress,
    VoiceChatSessionStatus, VoiceChatSubmittedWork, VoiceChatWork,
};

/// Exact rank and coordination authority retained by an admitted PCM session.
#[derive(Clone, Copy)]
pub struct VoiceChatRankControl {
    rank: ParallelRankTopology,
    identity: [u32; 8],
    protocol: u64,
    wait: BoundedCompletionWait,
}

impl VoiceChatRankControl {
    /// Exact selected rank used for checkpoint and state materialization.
    pub fn rank(self) -> ParallelRankTopology {
        self.rank
    }

    /// Retains the rank, common selection identity, protocol and completion bound.
    pub fn new(
        rank: ParallelRankTopology,
        identity: [u32; 8],
        protocol: u64,
        wait: BoundedCompletionWait,
    ) -> Result<Self, VoiceChatSessionError> {
        if rank.tensor_parallel_size() < 2 || rank.world_size() != rank.tensor_parallel_size() {
            return Err(VoiceChatSessionError::Coordination(
                "tensor-parallel topology",
            ));
        }
        Ok(Self {
            rank,
            identity,
            protocol,
            wait,
        })
    }

    pub(in crate::runtime::voicechat) fn validate<T: BoundedConsensusTransport>(
        &self,
        transport: &T,
    ) -> Result<(), SchedulerError>
    where
        <T::Completion as oi_kit_inference_core::Completion>::Error: std::fmt::Display,
    {
        if transport.participant_count() != self.rank.topology().world_size() {
            return Err(SchedulerError::Consensus(
                "VoiceChat transport differs from the selected world size".into(),
            ));
        }
        validate_ranked_identity_bounded(
            transport,
            self.protocol,
            &self.identity,
            self.rank.global_rank(),
            self.wait,
        )
        .map_err(|error| SchedulerError::Consensus(error.to_string()))
    }

    pub(in crate::runtime::voicechat) fn agree_startup<T: BoundedConsensusTransport>(
        &self,
        transport: &T,
        ready: bool,
    ) -> Result<bool, SchedulerError>
    where
        <T::Completion as oi_kit_inference_core::Completion>::Error: std::fmt::Display,
    {
        agree_submission_status_bounded(
            transport,
            self.protocol,
            0,
            1,
            usize::from(ready),
            ready,
            self.wait,
        )
        .map_err(|error| SchedulerError::Consensus(error.to_string()))
    }
}

#[repr(u32)]
enum RankedOperation {
    Advance = 1,
    Poll = 2,
    Cancel = 3,
}

impl<S, D> VoiceChatSession<S, D>
where
    S: SemanticStateTransaction,
    S::Error: Send + Sync + 'static,
{
    /// Registers the ordinary state and startup work with an exact ranked authority.
    /// The caller drives each selected participant using the same recorded inputs.
    pub fn start_ranked(
        state: VoiceChatPublicationState<S, D>,
        config: VoiceChatSessionConfig,
        control: VoiceChatRankControl,
    ) -> Result<Self, VoiceChatSessionError> {
        let mut session = Self::start(state, config)?;
        session.ranked = Some(control);
        Ok(session)
    }

    fn ranked_time<T: BoundedConsensusTransport>(
        &mut self,
        operation: RankedOperation,
        at: Duration,
        transport: &T,
    ) -> Result<(VoiceChatRankControl, Instant), VoiceChatSessionError>
    where
        <T::Completion as oi_kit_inference_core::Completion>::Error: std::fmt::Display,
    {
        let control = self
            .ranked
            .ok_or(VoiceChatSessionError::Coordination("local"))?;
        if self.scheduler.poison_reason().is_some() {
            return self.timestamp(at).map(|now| (control, now));
        }
        let now = self.timestamp_candidate(at);
        let request = self.request.value();
        let seconds = at.as_secs();
        let operation = [
            request as u32,
            (request >> 32) as u32,
            seconds as u32,
            (seconds >> 32) as u32,
            at.subsec_nanos(),
            operation as u32,
            u32::from(now.is_ok()),
            0,
        ];
        let agreement = validate_ranked_identity_bounded(
            transport,
            control.protocol,
            &operation,
            control.rank.global_rank(),
            control.wait,
        );
        let now = now?;
        agreement
            .map_err(|error| self.scheduler_error(SchedulerError::Consensus(error.to_string())))?;
        self.last_time = at;
        Ok((control, now))
    }

    /// Advances one ranked invocation with collective branch and publication agreement.
    pub fn advance_ranked<T: BoundedConsensusTransport>(
        &mut self,
        advance: VoiceChatAdvance,
        transport: &T,
        mut execute: impl FnMut(
            WorkId,
            &VoiceChatWork<D>,
            &mut VoiceChatPublicationBranch<S::Branch, D>,
        ) -> Result<VoiceChatSubmittedWork, VoiceChatExecutionError>,
    ) -> Result<VoiceChatSessionProgress, VoiceChatSessionError>
    where
        <T::Completion as oi_kit_inference_core::Completion>::Error: std::fmt::Display,
    {
        let (control, now) = self.ranked_time(RankedOperation::Advance, advance.at, transport)?;
        let request = self.request;
        let capacity = self.config.publication_capacity;
        let failure = self.failure.clone();
        let mut blocked = None;
        let progress = self
            .scheduler
            .run_distributed_turn_with_preparation(
                control.protocol,
                transport,
                control.wait,
                now,
                |scheduler, retired| {
                    if !retired.committed.is_empty()
                        || !retired.failed.is_empty()
                        || scheduler.report().current_in_flight_work != 0
                        || scheduler.request_status(request) != Some(RequestStatus::Active)
                        || scheduler.queued_for_request(request) != 0
                    {
                        return Ok(());
                    }
                    let state = scheduler.request_state_mut(request)?;
                    match state
                        .inner
                        .prepare_next(advance, capacity)
                        .map_err(|error| {
                            SchedulerError::State(capture(&failure, error).to_string())
                        })? {
                        VoiceChatPreparation::Ready(work) => {
                            scheduler.enqueue(request, work)?;
                        }
                        VoiceChatPreparation::Blocked(reason) => blocked = Some(reason),
                    }
                    Ok(())
                },
                |work_id, work, branch| {
                    execute(work_id, work, &mut branch.inner)
                        .map(|inner| TrackedOutput {
                            inner,
                            failure: failure.clone(),
                        })
                        .map_err(|error| capture(&failure, error))
                },
            )
            .map_err(|error| self.scheduler_error(error))?;
        let mut progress = self.observe(progress)?;
        if let Some(reason) = blocked {
            progress.status = VoiceChatSessionStatus::Blocked(reason);
        }
        Ok(progress)
    }

    /// Retires ranked work without submitting another invocation.
    pub fn poll_ranked<T: BoundedConsensusTransport>(
        &mut self,
        at: Duration,
        transport: &T,
    ) -> Result<VoiceChatSessionProgress, VoiceChatSessionError>
    where
        <T::Completion as oi_kit_inference_core::Completion>::Error: std::fmt::Display,
    {
        let (control, now) = self.ranked_time(RankedOperation::Poll, at, transport)?;
        let progress = self
            .scheduler
            .poll_distributed_completions(control.protocol, transport, control.wait, now)
            .map_err(|error| self.scheduler_error(error))?;
        self.observe(progress)
    }

    /// Cancels with collective agreement and retains submitted native work until retirement.
    pub fn cancel_ranked<T: BoundedConsensusTransport>(
        &mut self,
        at: Duration,
        transport: &T,
    ) -> Result<VoiceChatSessionStatus, VoiceChatSessionError>
    where
        <T::Completion as oi_kit_inference_core::Completion>::Error: std::fmt::Display,
    {
        let (control, now) = self.ranked_time(RankedOperation::Cancel, at, transport)?;
        if self.scheduler.request_status(self.request) == Some(RequestStatus::Active) {
            self.scheduler
                .cancel_distributed(control.protocol, self.request, transport, control.wait, now)
                .map_err(|error| self.scheduler_error(error))?;
        }
        Ok(self.status())
    }
}
