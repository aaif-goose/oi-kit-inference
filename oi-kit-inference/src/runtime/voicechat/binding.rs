//! Architecture-owned speech startup and invocation over native mechanisms.

use oi_kit_inference_core::{
    realtime_mechanisms::{RealtimeQueue, SpeechRealtimeNative},
    sampling::{host_random::HostRandomState, host_tensor::HostTensorSampling},
};
use std::sync::Arc;

use oi_kit_inference_architectures::voicechat::{
    components::{BoundVoiceChatComponents, LocalInvocationBranch},
    execution::{ExecutionOutput, Invocation},
    observation::VoiceChatHostObserver,
    preparation::Generation,
};
use oi_kit_inference_core::{BackendFailure, RealtimeDecisionDiagnostics};
use oi_kit_inference_nn::Tensor;
use oi_kit_inference_runtime::{
    BeginRealtimeSubmission, PrepublicationRealtimeFrame, RealtimeChannelObserver,
    SharedRealtimeExecution, SpeechRealtimeMechanisms,
};

use super::{
    VoiceChatExecutionError, VoiceChatExecutionInputs, VoiceChatExecutor,
    VoiceChatPublicationBranch, VoiceChatStartError, VoiceChatStartupInputs,
    VoiceChatSubmittedWork, VoiceChatWork,
};
use crate::api::realtime::{PreparedSpeechSelection, ShareSpeechExecution, SpeechRealtimeSession};

mod ranked;
pub use ranked::bind_ranked_speech;

type NativeTensor<M> =
    <<M as SpeechRealtimeNative>::Neural as oi_kit_inference_nn::NeuralBackend>::Tensor;

type Completion<M> = <<M as SpeechRealtimeNative>::Queue as RealtimeQueue>::Completion;
type Components<M> = BoundVoiceChatComponents<
    <M as SpeechRealtimeNative>::Neural,
    oi_kit_inference_runtime::state::HybridState<<M as SpeechRealtimeNative>::CacheBackend>,
    <M as SpeechRealtimeNative>::Components,
    std::convert::Infallible,
>;
type SpeechGeneration<M> = Generation<
    NativeTensor<M>,
    oi_kit_inference_runtime::SpeechRealtimeState<M>,
    HostRandomState,
    Completion<M>,
>;
type SpeechBranch<M> = LocalInvocationBranch<
    NativeTensor<M>,
    oi_kit_inference_runtime::SpeechRealtimeStateBranch<M>,
    HostRandomState,
    Completion<M>,
>;
type Observer<M> = VoiceChatHostObserver<
    RealtimeChannelObserver<<<M as SpeechRealtimeNative>::Queue as RealtimeQueue>::Readback>,
>;

struct SpeechExecutor<M: SpeechRealtimeMechanisms> {
    execution: SharedRealtimeExecution<Components<M>, M::Queue>,
    inputs: Arc<VoiceChatStartupInputs<NativeTensor<M>>>,
}

impl<M: SpeechRealtimeMechanisms> ShareSpeechExecution for SpeechExecutor<M> {
    fn share_for_fork(&self) -> Self {
        Self {
            execution: self.execution.share(),
            inputs: Arc::clone(&self.inputs),
        }
    }
}

impl<M: SpeechRealtimeMechanisms>
    VoiceChatExecutor<SpeechGeneration<M>, RealtimeDecisionDiagnostics> for SpeechExecutor<M>
{
    fn is_busy(&self) -> bool {
        self.execution.is_busy()
    }

    fn submit(
        &mut self,
        work: &VoiceChatWork<RealtimeDecisionDiagnostics>,
        branch: &mut VoiceChatPublicationBranch<SpeechBranch<M>, RealtimeDecisionDiagnostics>,
    ) -> Result<VoiceChatSubmittedWork, VoiceChatExecutionError> {
        work.submit(branch, &self.execution_inputs(), |branch, invocation| {
            self.submit_invocation(branch, invocation, |components, branch, context, begin| {
                components.invoke_local::<HostTensorSampling<NativeTensor<M>>, _, _>(
                    invocation,
                    branch,
                    self.inputs.input_limits,
                    self.inputs.max_character_cells,
                    context,
                    begin,
                )
            })
        })
    }
}

impl<M: SpeechRealtimeMechanisms> SpeechExecutor<M> {
    fn execution_inputs(&self) -> VoiceChatExecutionInputs<'_, NativeTensor<M>> {
        VoiceChatExecutionInputs {
            prompt: Some(&self.inputs.prompt),
            speaker_codes: self.inputs.speaker.codes(),
            speaker_layout: self.inputs.speaker.layout(),
            speaker_conditioning: None,
            silence: Some(&self.inputs.silence),
            speech: self.inputs.speech,
        }
    }

    fn submit_invocation(
        &self,
        branch: &mut SpeechBranch<M>,
        invocation: &Invocation<'_, NativeTensor<M>>,
        invoke: impl FnOnce(
            &mut Components<M>,
            &mut SpeechBranch<M>,
            &<NativeTensor<M> as Tensor>::Context,
            &mut BeginRealtimeSubmission<'_, SpeechBranch<M>>,
        ) -> Result<ExecutionOutput<NativeTensor<M>>, BackendFailure>,
    ) -> Result<
        PrepublicationRealtimeFrame<ExecutionOutput<NativeTensor<M>>, Completion<M>, Observer<M>>,
        BackendFailure,
    > {
        oi_kit_inference_runtime::submit_speech_realtime_frame::<M, _, _, _, _, _, _, _, _>(
            &self.execution,
            branch,
            invocation,
            |state| &state.neural,
            |state, visit| state.visit_component_tensors(visit),
            VoiceChatHostObserver::new(RealtimeChannelObserver::new(
                self.execution.queue().readback(),
            )),
            invoke,
        )
        .map_err(|error| error.with_operation("speech invocation submission"))
    }
}

pub(crate) fn bind_speech<M: SpeechRealtimeMechanisms>(
    selected: PreparedSpeechSelection<'_>,
    mechanisms: &M,
) -> Result<Box<dyn SpeechRealtimeSession>, VoiceChatStartError> {
    let (prepared, resources) = selected.into_startup();
    let binder = mechanisms.components();
    let session = prepared.start(
        resources.parameters(),
        resources.startup(),
        mechanisms,
        |construction, frontend, residency| {
            let (components, input) = construction
                    .materialize::<M::Neural, oi_kit_inference_runtime::state::HybridState<
                    M::CacheBackend,
                >, _, std::convert::Infallible>(
                    frontend, residency, &binder
                )?;
            Ok((
                SharedRealtimeExecution::new(components, mechanisms.speech_queue()),
                input,
            ))
        },
        |execution, inputs| SpeechExecutor::<M> {
            execution,
            inputs: Arc::new(inputs),
        },
    )?;
    Ok(Box::new(session))
}
