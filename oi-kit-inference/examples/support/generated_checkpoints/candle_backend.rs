pub(super) use oi_kit_inference_backend_candle::{
    CandleBackendFactory as Factory, CandleCacheStorage as Cache, CandleContext as Context,
    CandleNeuralBackend as Neural, CandleTensor as NativeTensor,
};

include!("context_backend.rs");

pub(super) fn uses_checked_gguf_representation(
    tensor: &oi_kit_inference_gguf::CatalogTensor,
) -> bool {
    tensor.is_encoded() || tensor.is_mxfp4()
}

pub(super) fn scope_thread_projections(rows: i32) -> Option<ScalarProjectionScope> {
    // Candle selects per-row kernels on the calling thread, including for
    // Metal submissions. No handle to the model's device is needed.
    NativeTensor::scope_scalar_projections(&Context::cpu(), rows)
}
