pub(super) use oi_kit_inference_backend_candle::{
    CandleBackendFactory as Factory, CandleCacheStorage as Cache, CandleContext as Context,
    CandleNeuralBackend as Neural, CandleTensor as NativeTensor,
};

include!("eager_backend.rs");

pub(super) fn scope_thread_projections(rows: i32) -> Option<ScalarProjectionScope> {
    // Candle selects per-row kernels on the calling thread, including for
    // Metal submissions. No handle to the model's device is needed.
    NativeTensor::scope_scalar_projections(&Context::cpu(), rows)
}
