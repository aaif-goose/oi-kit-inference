//! Tensor-rank submission using the same coupled graph and publication driver.

use std::{cell::RefCell, rc::Rc, time::Duration};

use oi_kit_inference_architectures::{
    nemotron_h,
    voicechat::{channels::ChannelError, execution::ExecutionCoordination},
};
use oi_kit_inference_core::{
    consensus::BoundedConsensusTransport, scheduler::WorkId, BackendFailure,
};
use oi_kit_inference_nn::{DistributedNeuralBackend, NeuralBackend, Tensor};
use oi_kit_inference_runtime::{
    replicated_execution::ReplicatedCoordinator, state::HybridState, LocalComponentMechanisms,
    ParallelLayeredInvocation,
};

use super::*;
use crate::api::realtime::PreparedRankedSpeechSelection;
use crate::runtime::voicechat::{
    VoiceChatAdvance, VoiceChatSession, VoiceChatSessionError, VoiceChatSessionProgress,
    VoiceChatSessionStatus,
};

type TensorContext<M> = <NativeTensor<M> as Tensor>::Context;
type Neural<M> = <M as SpeechRealtimeNative>::Neural;
type ParallelContext<M> = <Neural<M> as NeuralBackend>::ParallelContext;
type BackboneState<M> = HybridState<<M as SpeechRealtimeNative>::CacheBackend>;
type Backbone<M> = <<M as SpeechRealtimeNative>::Components as LocalComponentMechanisms<
    Neural<M>,
    BackboneState<M>,
>>::Local<nemotron_h::LayeredModel<Neural<M>>>;
type RankedSession<M> = VoiceChatSession<SpeechGeneration<M>, RealtimeDecisionDiagnostics>;
type RankedBranch<M> = VoiceChatPublicationBranch<SpeechBranch<M>, RealtimeDecisionDiagnostics>;

struct RankedSpeechExecutor<M: SpeechRealtimeMechanisms, R, T>
where
    ParallelContext<M>: Sized,
{
    speech: SpeechExecutor<M>,
    rank: Rc<RankExecution<ParallelContext<M>, R, T>>,
}

struct RankExecution<P, R, T> {
    parallel: P,
    coordinator: RefCell<R>,
    transport: T,
}

impl<M: SpeechRealtimeMechanisms, R, T> ShareSpeechExecution for RankedSpeechExecutor<M, R, T>
where
    ParallelContext<M>: Sized,
{
    fn share_for_fork(&self) -> Self {
        Self {
            speech: self.speech.share_for_fork(),
            rank: Rc::clone(&self.rank),
        }
    }
}

struct Coordinator<'a, R>(&'a RefCell<R>);

impl<T, C: ?Sized, R: ReplicatedCoordinator<T, C>> ReplicatedCoordinator<T, C>
    for Coordinator<'_, R>
{
    fn is_owner(&self) -> bool {
        self.0.borrow().is_owner()
    }

    fn agree(
        &mut self,
        descriptor: [u64; 8],
        success: bool,
        context: &C,
    ) -> Result<bool, BackendFailure> {
        self.0.borrow_mut().agree(descriptor, success, context)
    }

    fn publish(&mut self, value: T, context: &C) -> Result<T, BackendFailure> {
        self.0.borrow_mut().publish(value, context)
    }
}

impl<M, R, T> VoiceChatExecutor<SpeechGeneration<M>, RealtimeDecisionDiagnostics>
    for RankedSpeechExecutor<M, R, T>
where
    M: SpeechRealtimeMechanisms,
    ParallelContext<M>: Sized,
    Backbone<M>: ParallelLayeredInvocation<Neural<M>, BackboneState<M>>,
    R: ReplicatedCoordinator<NativeTensor<M>, TensorContext<M>>,
    T: BoundedConsensusTransport,
    <T::Completion as oi_kit_inference_core::Completion>::Error: std::fmt::Display,
{
    fn submit(
        &mut self,
        _: &VoiceChatWork<RealtimeDecisionDiagnostics>,
        _: &mut RankedBranch<M>,
    ) -> Result<VoiceChatSubmittedWork, VoiceChatExecutionError> {
        Err(VoiceChatExecutionError::Backend(
            BackendFailure::from_error(VoiceChatSessionError::Coordination(
                "tensor-parallel advancement",
            )),
        ))
    }

    fn advance_session(
        &mut self,
        session: &mut RankedSession<M>,
        advance: VoiceChatAdvance,
    ) -> Result<VoiceChatSessionProgress, VoiceChatSessionError> {
        session.advance_ranked(advance, &self.rank.transport, |id, work, branch| {
            self.submit_ranked(id, work, branch)
        })
    }

    fn poll_session(
        &mut self,
        session: &mut RankedSession<M>,
        at: Duration,
    ) -> Result<VoiceChatSessionProgress, VoiceChatSessionError> {
        session.poll_ranked(at, &self.rank.transport)
    }

    fn cancel_session(
        &mut self,
        session: &mut RankedSession<M>,
        at: Duration,
    ) -> Result<VoiceChatSessionStatus, VoiceChatSessionError> {
        session.cancel_ranked(at, &self.rank.transport)
    }
}

impl<M, R, T> RankedSpeechExecutor<M, R, T>
where
    M: SpeechRealtimeMechanisms,
    ParallelContext<M>: Sized,
    Backbone<M>: ParallelLayeredInvocation<Neural<M>, BackboneState<M>>,
    R: ReplicatedCoordinator<NativeTensor<M>, TensorContext<M>>,
{
    fn submit_ranked(
        &self,
        id: WorkId,
        work: &VoiceChatWork<RealtimeDecisionDiagnostics>,
        branch: &mut RankedBranch<M>,
    ) -> Result<VoiceChatSubmittedWork, VoiceChatExecutionError> {
        let inputs = self.speech.execution_inputs();
        let rank = &self.rank;
        let mut coordinator = Coordinator(&rank.coordinator);
        let mut coordination =
            ExecutionCoordination::new(&mut coordinator, [id.request().value(), id.sequence(), 0]);
        let mut ingress = Coordinator(&rank.coordinator);
        let mut agree_ingress = |descriptor, ready, context: &TensorContext<M>| {
            ingress
                .agree(descriptor, ready, context)
                .map_err(ChannelError::Backend)
        };
        work.submit_ranked(branch, &inputs, |branch, invocation| {
            self.speech.submit_invocation(
                branch,
                invocation,
                |components, branch, context, begin| {
                    components.invoke_tensor_parallel::<HostTensorSampling<NativeTensor<M>>, _, _>(
                        invocation,
                        branch,
                        self.speech.inputs.input_limits,
                        self.speech.inputs.max_character_cells,
                        &rank.parallel,
                        &mut agree_ingress,
                        &mut coordination,
                        context,
                        begin,
                    )
                },
            )
        })
    }
}

/// Binds retained rank-local weights and caches to one selected tensor group.
/// All participants call the same session operations with identical host inputs.
/// The coordinator supplies bounded component agreement and owner broadcasts, and
/// the transport supplies scheduler agreement at submission and publication.
pub fn bind_ranked_speech<M, R, T>(
    selected: PreparedRankedSpeechSelection<'_>,
    mechanisms: &M,
    parallel: ParallelContext<M>,
    coordinator: R,
    transport: T,
) -> Result<Box<dyn SpeechRealtimeSession>, VoiceChatStartError>
where
    M: SpeechRealtimeMechanisms,
    ParallelContext<M>: Sized + 'static,
    Backbone<M>: ParallelLayeredInvocation<Neural<M>, BackboneState<M>>,
    R: ReplicatedCoordinator<NativeTensor<M>, TensorContext<M>> + 'static,
    T: BoundedConsensusTransport + 'static,
    <T::Completion as oi_kit_inference_core::Completion>::Error: std::fmt::Display,
{
    let (selected, control) = selected.into_binding();
    let rank = control.rank();
    control
        .validate(&transport)
        .map_err(BackendFailure::from_error)
        .map_err(VoiceChatStartError::Backend)?;
    let group_matches = M::Neural::parallel_size(&parallel) == rank.tensor_parallel_size()
        && M::Neural::parallel_rank(&parallel) == rank.tensor_parallel_rank();
    if !control
        .agree_startup(&transport, group_matches)
        .map_err(BackendFailure::from_error)
        .map_err(VoiceChatStartError::Backend)?
    {
        return Err(VoiceChatSessionError::Coordination("selected tensor group").into());
    }
    let rank_execution = Rc::new(RankExecution {
        parallel,
        coordinator: RefCell::new(coordinator),
        transport,
    });
    let (prepared, resources) = selected.into_startup();
    let binder = mechanisms.components();
    let session = prepared.start_selected(
        resources.parameters(),
        resources.startup(),
        mechanisms,
        |construction, frontend, residency| {
            let (components, input) =
                construction.materialize_tensor_parallel(frontend, residency, &binder, rank)?;
            Ok((
                SharedRealtimeExecution::new(components, mechanisms.speech_queue()),
                input,
            ))
        },
        |execution, inputs| RankedSpeechExecutor::<M, _, _> {
            speech: SpeechExecutor {
                execution,
                inputs: Arc::new(inputs),
            },
            rank: Rc::clone(&rank_execution),
        },
        Some(control),
    );
    let agreement = control.agree_startup(&rank_execution.transport, session.is_ok());
    let session = session?;
    if !agreement
        .map_err(BackendFailure::from_error)
        .map_err(VoiceChatStartError::Backend)?
    {
        return Err(VoiceChatSessionError::Coordination("rank startup").into());
    }
    Ok(Box::new(session))
}
