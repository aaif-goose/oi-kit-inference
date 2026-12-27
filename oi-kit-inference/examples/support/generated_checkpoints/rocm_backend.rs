pub(super) use oi_kit_inference_backend_rocm::{
    RocmBackendFactory as Factory, RocmCacheStorage as Cache, RocmContext as Context,
    RocmNeuralBackend as Neural, RocmTensor as NativeTensor,
};

include!("eager_backend.rs");

pub(super) fn scope_thread_projections(_rows: i32) -> Option<ScalarProjectionScope> {
    None
}
