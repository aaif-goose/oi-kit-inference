use anyhow::Result;
use oi_kit_inference_checkpoint::{
    recipe::DerivedWeightRecipe,
    store::{CheckpointLease, CheckpointSource},
};
use oi_kit_inference_core::{
    checkpoint_mechanisms::CheckpointParameterBackend, DevicePlan, ModelRuntime,
};
use oi_kit_inference_nn::{ScalarProjectionScope, Tensor};
use oi_kit_inference_runtime::text_session_driver::PreparedTextDriver;

pub(super) use oi_kit_inference_backend_candle::{
    CandleBackendFactory as Factory, CandleCacheStorage as Cache, CandleContext as Context,
    CandleNeuralBackend as Neural, CandleTensor as NativeTensor,
};

pub(super) type TextBackend = Context;
pub(super) type DeviceTensor = NativeTensor;
pub(super) type TextDriver = PreparedTextDriver<Context, Context>;
pub(super) type Runtime = ModelRuntime<Context, TextDriver>;

pub(super) fn selection() -> Result<(DevicePlan, Factory)> {
    let device = super::selected_device()?;
    Ok((device.clone(), Factory::for_device(device)?))
}

pub(super) fn open_context() -> Result<Context> {
    Ok(Context::open(super::selected_device()?)?)
}

pub(super) fn context(runtime: &Runtime) -> &Context {
    runtime.backend()
}

pub(super) fn tokens(runtime: &Runtime, ids: &[i32]) -> Result<DeviceTensor> {
    Ok(NativeTensor::from_i32_slice(
        ids,
        &[1, ids.len().try_into()?],
        runtime.backend(),
    )?)
}

pub(super) fn scores(runtime: &Runtime, scores: NativeTensor) -> Result<Vec<f32>> {
    Ok(scores.to_f32_vec(runtime.backend())?)
}

pub(super) fn uses_checked_gguf_representation(
    tensor: &oi_kit_inference_gguf::CatalogTensor,
) -> bool {
    tensor.is_encoded() || tensor.is_mxfp4()
}

pub(super) fn scope_scalar_projections(
    runtime: &Runtime,
    rows: i32,
) -> Option<ScalarProjectionScope> {
    NativeTensor::scope_scalar_projections(runtime.backend(), rows)
}

pub(super) fn scope_thread_projections(rows: i32) -> Option<ScalarProjectionScope> {
    // Candle selects per-row kernels on the calling thread, including for
    // Metal submissions. No handle to the model's device is needed.
    NativeTensor::scope_scalar_projections(&Context::cpu(), rows)
}

pub(super) fn materialize(lease: CheckpointLease, context: &Context) -> Result<NativeTensor> {
    Ok(Neural::finish_materialization(Neural::materialize(
        lease, context,
    )?)?)
}

pub(super) fn materialize_recipe(
    recipe: &DerivedWeightRecipe,
    source: &dyn CheckpointSource,
    context: &Context,
) -> Result<NativeTensor> {
    Ok(Neural::finish_materialization(Neural::materialize_recipe(
        recipe, source, context,
    )?)?)
}

pub(super) fn logits(output: Option<NativeTensor>) -> Option<NativeTensor> {
    output
}

#[cfg(feature = "audio")]
pub(super) fn component_binder(context: &Context) -> Result<Context> {
    Ok(context.clone())
}
