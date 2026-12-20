//! Projection and cache rounding for Glimmer serving profiles.
use oi_kit_inference_nn::{ActivationGrid, DistributedNeuralBackend, Error, Tensor};

/// Combine row-parallel peaks before choosing the per-token scale.
pub(super) fn int8<B: DistributedNeuralBackend>(
    x: &B::Tensor,
    parallel: Option<&B::ParallelContext>,
    ctx: &<B::Tensor as Tensor>::Context,
) -> Result<B::Tensor, Error> {
    let peaks = parallel
        .map(|group| B::gather_parallel_features(x.row_abs_max(ctx), 1, group, ctx))
        .transpose()?;
    x.round_activation(
        ActivationGrid::SymmetricInt8 {
            peaks: peaks.as_ref(),
        },
        ctx,
    )
}

pub(super) fn global_kv<T: Tensor>(x: &T, ctx: &T::Context) -> Result<T, Error> {
    x.round_activation(ActivationGrid::Fractional4, ctx)
}

pub(super) fn nvfp4<T: Tensor>(x: &T, global: &T, ctx: &T::Context) -> Result<T, Error> {
    x.round_activation(ActivationGrid::NvFp4(global), ctx)
}
