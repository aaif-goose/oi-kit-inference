//! Native binding and rank-local resources for prepared components, and the
//! local-only communication facts of the backend.

use std::convert::Infallible;

use oi_kit_inference_core::{
    automatic::ColdPlanPlacement,
    backend::{
        local::{NoPipeline, NoRank},
        local_text::NoTextTransport,
    },
    checkpoint::TensorDtype,
    communication::{
        pipeline::NativeComponentRank, CommunicationBackend, CommunicationTensorMetadata,
        WorldCommunicationBinding,
    },
    decision::{DecisionBinding, DecisionBindingFactory},
    eager_completion::EagerCompletion,
    BackendFailure, Completion, DevicePlan, Submission, SubmissionBackend,
};
use oi_kit_inference_nn::{Error, Tensor};

use crate::{RocmBackendFactory, RocmContext, RocmNeuralBackend, RocmTensor, RocmUnitScope};

/// The bound bytes of the bindings, which is what a host copy of every
/// parameter the backend loads holds: GGUF block formats that would be
/// decoded to wider values are refused while loading.
impl oi_kit_inference_core::decision::DecisionPlanningFactory for RocmBackendFactory {
    fn decision_unit_host_capacity(
        &self,
        bindings: &[oi_kit_inference_core::residency::parameter_binding::WeightBinding],
    ) -> Result<u64, BackendFailure> {
        oi_kit_inference_core::residency::parameter_binding::physical_binding_bytes(bindings)
            .map_err(BackendFailure::from_error)
    }
}

impl DecisionBindingFactory for RocmBackendFactory {
    type Binding = RocmContext;

    fn decision_binding(&self, device: &DevicePlan) -> Result<RocmContext, BackendFailure> {
        self.plan_placement(device, None)
            .map_err(BackendFailure::from_error)?;
        self.open()
    }
}

impl DecisionBinding for RocmContext {
    type Backend = RocmNeuralBackend;
    type Parallel = Infallible;
    #[cfg(feature = "image")]
    type InputLowering = media::RocmMediaLowering;
    #[cfg(not(feature = "image"))]
    type InputLowering = ();

    fn context(&self) -> &Self {
        self
    }

    fn input_lowering(&self) -> Self::InputLowering {
        #[cfg(feature = "image")]
        return media::RocmMediaLowering::new(self);
        #[cfg(not(feature = "image"))]
        ()
    }

    /// Waits for everything enqueued on this context, including checkpoint
    /// uploads.
    fn synchronize(&self) -> Result<(), BackendFailure> {
        let completion = self.submit(std::iter::empty())?;
        completion.wait().map_err(crate::into_failure)
    }
}

/// Media inputs on a ROCm context. ROCm has no media processors: the
/// backend reports no media features, and a processor or lowering that is
/// opened anyway fails with `Unsupported` before anything is allocated.
#[cfg(any(feature = "image", feature = "audio"))]
mod media {
    use std::convert::Infallible;

    #[cfg(feature = "image")]
    use oi_kit_inference_core::input::MediaInputLowering;
    use oi_kit_inference_core::{
        backend::TextMediaNative,
        input::{PreparedInputInspector, ProcessorMechanisms, ProcessorPreparationScope},
        BackendFailure,
    };

    #[cfg(feature = "image")]
    use crate::RocmInputInspector;
    use crate::{RocmContext, RocmTensor};

    fn unsupported() -> BackendFailure {
        BackendFailure::unsupported("ROCm does not process image, video or audio inputs")
            .with_operation("prepare media input")
            .with_model_state_preserved(true)
    }

    /// Processor scope of a ROCm context; never constructed.
    #[doc(hidden)]
    pub struct RocmNoProcessor(Infallible);

    impl ProcessorMechanisms for RocmNoProcessor {
        type Tensor = RocmTensor;
        type Error = BackendFailure;

        fn inspector(&self) -> &dyn PreparedInputInspector<RocmTensor> {
            match self.0 {}
        }

        fn tensor_u32(&mut self, _: &[u32], _: &[usize]) -> Result<RocmTensor, BackendFailure> {
            match self.0 {}
        }

        fn tensor_f32(&mut self, _: Vec<f32>, _: &[usize]) -> Result<RocmTensor, BackendFailure> {
            match self.0 {}
        }

        fn tensor_i32(&mut self, _: &[i32], _: &[usize]) -> Result<RocmTensor, BackendFailure> {
            match self.0 {}
        }
    }

    impl ProcessorPreparationScope for RocmNoProcessor {
        fn finish(self) -> Result<(), BackendFailure> {
            match self.0 {}
        }
    }

    impl TextMediaNative<RocmContext> for RocmContext {
        type ProcessorScope = RocmNoProcessor;

        fn begin_processor(&self) -> Result<RocmNoProcessor, BackendFailure> {
            Err(unsupported())
        }
    }

    #[cfg(feature = "image")]
    #[doc(hidden)]
    pub struct RocmMediaLowering(RocmInputInspector);

    #[cfg(feature = "image")]
    impl RocmMediaLowering {
        pub(super) fn new(context: &RocmContext) -> Self {
            Self(RocmInputInspector::new(context))
        }
    }

    #[cfg(feature = "image")]
    impl MediaInputLowering<RocmTensor> for RocmMediaLowering {
        type ProcessorTensor = RocmTensor;
        type ProcessorError = BackendFailure;
        type Scope = RocmNoProcessor;

        fn begin(&self) -> Result<RocmNoProcessor, BackendFailure> {
            Err(unsupported())
        }

        fn inspector(&self) -> &impl PreparedInputInspector<RocmTensor> {
            &self.0
        }

        fn convert_tensor(&self, tensor: &RocmTensor) -> RocmTensor {
            tensor.clone()
        }
    }
}

/// Uninhabited pipeline rank: ROCm executes locally.
pub(crate) type NoRocmRank = NoRank<RocmNeuralBackend, RocmCommunicationMetadata>;
type NoRocmPipeline = NoPipeline<RocmNeuralBackend, RocmUnitScope>;

impl NativeComponentRank<RocmNeuralBackend, Infallible> for RocmContext {
    type PipelineRank = NoRocmRank;
    type PipelineSetupError = BackendFailure;
    type PipelineSetup<'a> = NoTextTransport;
    type PipelineAllocator = NoRocmPipeline;
    type PipelineExecution = NoRocmPipeline;

    fn supports_independent_agreement(&self, _: usize, _: &[usize]) -> bool {
        false
    }

    fn pipeline_context(&self) -> &Self {
        self
    }

    fn open_pipeline_setup(&self, communication: &Infallible) -> Option<NoTextTransport> {
        match *communication {}
    }

    fn realize_pipeline_rank(
        &self,
        communication: &Infallible,
        _: Option<WorldCommunicationBinding<NoTextTransport>>,
    ) -> Result<NoRocmRank, BackendFailure> {
        match *communication {}
    }

    fn pipeline_mechanisms(
        &self,
        _: Vec<Infallible>,
    ) -> Result<(NoRocmPipeline, NoRocmPipeline), BackendFailure> {
        Err(BackendFailure::unsupported(
            "ROCm component binding requires local execution",
        ))
    }
}

/// ROCm has no communication groups or routes; local dependencies are
/// settled before the completion is returned.
impl CommunicationBackend for RocmNeuralBackend {
    type CommunicationGroup = Infallible;
    type CommunicationRoute = Infallible;
    type CommunicationCompletion = EagerCompletion<Error>;
    type CommunicationError = Error;

    fn submit_local_dependencies<'a, I>(
        values: I,
        executor: &RocmContext,
    ) -> Result<Submission<(), EagerCompletion<Error>>, Error>
    where
        I: IntoIterator<Item = &'a RocmTensor>,
    {
        Self::submit(executor, values)?.wait()?;
        Ok(Submission {
            output: (),
            completion: EagerCompletion::completed(),
        })
    }
}

/// Portable dtype and shape of ROCm tensors for communication contracts.
#[doc(hidden)]
pub struct RocmCommunicationMetadata;

impl CommunicationTensorMetadata<RocmNeuralBackend> for RocmCommunicationMetadata {
    fn dtype(&self, value: &RocmTensor) -> TensorDtype {
        crate::capture::portable_dtype(value.dtype())
    }

    fn shape(&self, value: &RocmTensor) -> Vec<usize> {
        value
            .shape()
            .iter()
            .map(|&dimension| usize::try_from(dimension).expect("non-negative dimension"))
            .collect()
    }
}
