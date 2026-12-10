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

type TextBackend = <Factory as ExecutionPlanBackendFactory<ArtifactArchitecturePlan>>::Backend;
pub(super) type DeviceTensor = safemlx::Array;
pub(super) type TextDriver = PreparedTextDriver<TextBackend, MlxSessionMechanisms>;
pub(super) type Runtime = ModelRuntime<TextBackend, TextDriver>;

pub(super) fn selection() -> Result<(DevicePlan, Factory)> {
    Ok((super::selected_device()?.clone(), Factory::default()))
}

pub(super) fn open_context() -> Result<Context> {
    let (device, factory) = selection()?;
    let execution = factory.open_realtime_execution(&device)?;
    Ok(execution.stream().clone())
}

fn context(runtime: &Runtime) -> &Context {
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
    output: oi_kit_inference_backend_mlx::native::MlxModelOutput,
) -> Option<NativeTensor> {
    output.into_logits()
}
