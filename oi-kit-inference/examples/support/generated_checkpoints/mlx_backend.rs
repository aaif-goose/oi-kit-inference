use anyhow::Result;
use oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan;
use oi_kit_inference_backend_mlx::backend::runtime::checkpoint::store::MlxParameterMaterializationContext;
use oi_kit_inference_backend_mlx::native::MlxSessionMechanisms;
use oi_kit_inference_checkpoint::{
    recipe::DerivedWeightRecipe,
    store::{CheckpointLease, CheckpointSource},
};
use oi_kit_inference_core::{
    backend::TextSessionNative, checkpoint_mechanisms::CheckpointParameterBackend,
    realtime_mechanisms::RealtimeContextFactory, DevicePlan, ExecutionPlanBackendFactory,
    ModelRuntime,
};
use oi_kit_inference_nn::{ScalarProjectionScope, Tensor};
use oi_kit_inference_runtime::text_session_driver::PreparedTextDriver;

pub(super) use oi_kit_inference_backend_mlx::{
    backend::{nn::shared::MlxNeuralBackend as Neural, runtime::cache::MlxCacheBackend as Cache},
    MlxBackendFactory as Factory, MlxTensor as NativeTensor,
};
pub(super) use safemlx::Stream as Context;

pub(super) type TextBackend =
    <Factory as ExecutionPlanBackendFactory<ArtifactArchitecturePlan>>::Backend;
pub(super) type DeviceTensor = safemlx::Array;
pub(super) type TextDriver = PreparedTextDriver<TextBackend, MlxSessionMechanisms>;
pub(super) type Runtime = ModelRuntime<TextBackend, TextDriver>;

pub(super) fn selection() -> Result<(DevicePlan, Factory)> {
    let factory = Factory::default();
    #[cfg(feature = "distributed")]
    let factory = if super::selected_ring_rank().is_some() {
        factory.with_world_backend(safemlx::distributed::Backend::Ring)
    } else {
        factory
    };
    Ok((super::selected_device()?.clone(), factory))
}

pub(super) fn open_context() -> Result<Context> {
    let (device, factory) = selection()?;
    let execution = factory.open_realtime_execution(&device)?;
    Ok(execution.stream().clone())
}

pub(super) fn context(runtime: &Runtime) -> &Context {
    <MlxSessionMechanisms as TextSessionNative<TextBackend>>::context(runtime.backend())
}

pub(super) fn tokens(runtime: &Runtime, ids: &[i32]) -> Result<DeviceTensor> {
    Ok(
        NativeTensor::from_i32_slice(ids, &[1, ids.len().try_into()?], context(runtime))?
            .into_array(),
    )
}

pub(super) fn scores(runtime: &Runtime, scores: NativeTensor) -> Result<Vec<f32>> {
    Ok(scores.to_f32_vec(context(runtime))?)
}

pub(super) fn uses_checked_gguf_representation(
    tensor: &oi_kit_inference_gguf::CatalogTensor,
) -> bool {
    tensor.is_encoded() || tensor.is_mxfp4() || tensor.is_decoded_f32() || tensor.affine().is_some()
}

pub(super) fn scope_scalar_projections(
    runtime: &Runtime,
    rows: i32,
) -> Option<ScalarProjectionScope> {
    NativeTensor::scope_scalar_projections(context(runtime), rows)
}

pub(super) fn scope_thread_projections(_rows: i32) -> Option<ScalarProjectionScope> {
    // MLX scopes are bound to a specific stream owned by the loaded session.
    None
}

pub(super) fn materialize(lease: CheckpointLease, context: &Context) -> Result<NativeTensor> {
    let weight_context = Factory::default().open_realtime_host()?;
    let materialization = MlxParameterMaterializationContext::new(weight_context.stream(), context);
    Ok(Neural::finish_materialization(Neural::materialize(
        lease,
        &materialization,
    )?)?)
}

pub(super) fn materialize_recipe(
    recipe: &DerivedWeightRecipe,
    source: &dyn CheckpointSource,
    context: &Context,
) -> Result<NativeTensor> {
    let weight_context = Factory::default().open_realtime_host()?;
    let materialization = MlxParameterMaterializationContext::new(weight_context.stream(), context);
    Ok(Neural::finish_materialization(Neural::materialize_recipe(
        recipe,
        source,
        &materialization,
    )?)?)
}

pub(super) fn logits(
    output: <MlxSessionMechanisms as TextSessionNative<TextBackend>>::Output,
) -> Option<NativeTensor> {
    output.into_scores()
}

pub(super) type DirectModel = oi_kit_inference::api::LoadedModel<TextBackend, TextDriver>;

/// MLX sessions are created through execution plans only.
pub(super) fn direct_runtime(
    _: oi_kit_inference::api::ArtifactInspection,
    _: oi_kit_inference_runtime::NormalizedLoadRequest,
) -> Result<Option<Runtime>> {
    Ok(None)
}

/// MLX sessions are created through execution plans only.
pub(super) fn direct_model(
    _: oi_kit_inference::api::PreparedTextModel,
    _: oi_kit_inference_runtime::NormalizedLoadRequest,
) -> Result<Option<DirectModel>> {
    Ok(None)
}

#[cfg(feature = "distributed")]
pub(super) fn bind_ranked_voicechat(
    artifact: &oi_kit_inference::api::realtime::PreparedRealtimeArtifact,
    options: &oi_kit_inference::api::realtime::SpeechSessionOptions,
    rank: oi_kit_inference_core::ParallelRankTopology,
) -> Result<Box<dyn oi_kit_inference::api::realtime::SpeechRealtimeSession>> {
    use oi_kit_inference::api::realtime::{
        bind_ranked_speech, prepare_ranked_speech_selection, VoiceChatRankControl,
    };
    use oi_kit_inference_backend_mlx::native::{
        MlxRealtimeConsensusTransport, MlxRealtimeExecutionContext, MlxRealtimeSupport,
    };
    use oi_kit_inference_core::{
        checkpoint::TensorDtype,
        communication::{
            CommunicationCompletionPolicy, CommunicationGroupRequirements,
            CommunicationOperation as Op, CommunicationOperationRequirement as Requirement,
            CommunicationTensorLimits,
        },
        realtime_mechanisms::{RealtimeBindingMechanisms, RealtimeBindingTarget},
        CompletionCancellationMode,
    };
    use oi_kit_inference_runtime::{
        communication::{
            prepare_world_communication, project_communication_manifest, TopologyCommunicationPlan,
        },
        replicated_execution::OpaqueReplicatedCoordinator,
    };
    use std::time::Duration;

    let completion = CommunicationCompletionPolicy::new(
        Duration::from_secs(30),
        CompletionCancellationMode::QuarantineUntilComplete,
    )?;
    let control = VoiceChatRankControl::new(
        rank,
        [0x564f4943, 0x45434841, 1, 0, 0, 0, 0, 0],
        0x564f4943_45434801,
        completion.bounded_wait(),
    )?;
    let selected = prepare_ranked_speech_selection(
        artifact,
        options,
        &MlxRealtimeSupport::new(true),
        control,
    )?;

    let (device, factory) = selection()?;
    let context = factory.open_realtime_execution(&device)?;
    let weights = factory.open_realtime_host()?;
    let world = safemlx::distributed::init(true, safemlx::distributed::Backend::Ring)?;
    let mechanisms = MlxRealtimeExecutionContext::new(context.stream(), weights.stream())
        .with_native_world(&world);
    let binding = mechanisms.open_binding(None)?;

    // The full-size generated fixtures have at most 66 prefill positions
    // and gathers two readout rows over the distributed vocabulary.
    let limits = CommunicationTensorLimits::new(1, 4, 66 * 131_072, None)?
        .with_output_tensor_elements(66 * 131_072)?;
    let activation_dtypes = || [TensorDtype::F32, TensorDtype::F16, TensorDtype::Bf16];
    let requirements = CommunicationGroupRequirements::new([
        Requirement::failure_agreement(true),
        Requirement::tensors(Op::AllReduceSum, activation_dtypes(), limits, true)?,
        Requirement::tensors(Op::AllGatherEven, activation_dtypes(), limits, true)?,
        Requirement::tensors(Op::AllGatherUneven, activation_dtypes(), limits, true)?,
        Requirement::tensors(
            Op::Broadcast,
            [TensorDtype::I32, TensorDtype::F32],
            limits,
            true,
        )?,
    ])?;
    let plan = TopologyCommunicationPlan::new()
        .with_session_group(requirements)
        .with_completion_policy(completion);
    let group = plan.session_group_id().expect("selected session group");
    let manifest = project_communication_manifest(rank.topology(), rank, &plan)?;
    let native_rank = binding.realize_rank(prepare_world_communication(
        binding.open_communication_setup()?,
        &manifest,
    )?)?;
    let coordinator = OpaqueReplicatedCoordinator::bind(native_rank, manifest, group, 0)?;
    let parallel = coordinator.parallel_context().clone();
    let transport = MlxRealtimeConsensusTransport::new(&world, context.stream());
    Ok(bind_ranked_speech(
        selected,
        &mechanisms,
        parallel,
        coordinator,
        transport,
    )?)
}

#[cfg(feature = "audio")]
pub(super) fn component_binder(
    context: &Context,
) -> Result<oi_kit_inference_backend_mlx::native::MlxComponentBinder> {
    let (_, factory) = selection()?;
    let weights = factory.open_realtime_host()?;
    Ok(oi_kit_inference_backend_mlx::native::MlxComponentBinder::new(weights.stream(), context))
}
