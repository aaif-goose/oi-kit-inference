//! Glimmer serving arithmetic. The cache and projections consume the rounded
//! values in the activation dtype. Cache capacity is charged at that dtype.
use half::f16;
use oi_kit_inference_nn::{DistributedNeuralBackend, Error, Tensor, TensorElementType};

fn restore<T: Tensor>(x: &T, values: &[f32], ctx: &T::Context) -> Result<T, Error> {
    let dtype = x
        .element_type()
        .ok_or_else(|| Error::backend("Glimmer activation dtype unavailable"))?;
    T::from_f32_slice(values, x.shape(), ctx)?.cast_float(dtype, ctx)
}

fn maximum(row: &[f32]) -> f32 {
    row.iter().fold(0f32, |a, x| a.max(x.abs()))
}
fn scale16(x: f32) -> f32 {
    f16::from_f32(x.max(f16::from_bits(1).to_f32())).to_f32()
}

/// Dynamic per-token activation grid. Row-parallel projections exchange one
/// maximum per token and rank so every shard uses the same FP16 scale.
pub(super) fn int8<B: DistributedNeuralBackend>(
    x: &B::Tensor,
    parallel: Option<&B::ParallelContext>,
    ctx: &<B::Tensor as Tensor>::Context,
) -> Result<B::Tensor, Error> {
    let mut shape = x.shape().to_vec();
    let last = shape
        .last_mut()
        .ok_or_else(|| Error::backend("missing activation axis"))?;
    let width = usize::try_from(*last)
        .ok()
        .filter(|v| *v > 0)
        .ok_or_else(|| Error::backend("empty activation axis"))?;
    *last = 1;
    let local = x
        .cast_float(TensorElementType::F32, ctx)
        .and_then(|v| v.to_f32_vec(ctx));
    let maxima = |v: &[f32]| v.chunks_exact(width).map(maximum).collect::<Vec<_>>();
    let (peaks, ranks) = if let Some(group) = parallel {
        let input = local
            .as_ref()
            .map_err(|e| Error::backend(e.to_string()))
            .and_then(|v| B::Tensor::from_f32_slice(&maxima(v), &shape, ctx));
        (
            B::gather_parallel_features(input, 1, group, ctx)?.to_f32_vec(ctx)?,
            B::parallel_size(group),
        )
    } else {
        (
            maxima(local.as_ref().map_err(|e| Error::backend(e.to_string()))?),
            1,
        )
    };
    let mut values = local?;
    if ranks == 0 || peaks.len() / ranks != values.len() / width {
        return Err(Error::backend("wrong Glimmer activation scale count"));
    }
    for (row, peak) in values
        .chunks_exact_mut(width)
        .zip(peaks.chunks_exact(ranks))
    {
        let scale = scale16(maximum(peak) / 127.);
        for v in row {
            *v = (*v / scale).round_ties_even().clamp(-127., 127.) * scale;
        }
    }
    restore(x, &values, ctx)
}

fn groups<T: Tensor>(
    x: &T,
    width: usize,
    ctx: &T::Context,
    mut round: impl FnMut(&mut [f32]),
) -> Result<T, Error> {
    if !x
        .shape()
        .last()
        .is_some_and(|&n| n > 0 && (n as usize).is_multiple_of(width))
    {
        return Err(Error::backend("partial Glimmer activation group"));
    }
    let mut values = x.cast_float(TensorElementType::F32, ctx)?.to_f32_vec(ctx)?;
    for group in values.chunks_exact_mut(width) {
        round(group);
    }
    restore(x, &values, ctx)
}

pub(super) fn global_kv<T: Tensor>(x: &T, ctx: &T::Context) -> Result<T, Error> {
    groups(x, 32, ctx, |row| {
        let lo = row.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let span = if hi > lo { hi - lo } else { hi.abs() };
        let scale = scale16(span / 15.);
        let offset = f16::from_f32(lo / scale).to_f32();
        for v in row {
            *v = ((*v / scale - offset).round_ties_even().clamp(0., 15.) + offset) * scale;
        }
    })
}

pub(super) fn nvfp4<T: Tensor>(x: &T, global: &T, ctx: &T::Context) -> Result<T, Error> {
    let scales = global.to_f32_vec(ctx)?;
    let &[global] = scales.as_slice() else {
        return Err(Error::backend("expected scalar ModelOpt input scale"));
    };
    if !global.is_finite() || global <= 0. {
        return Err(Error::backend("invalid ModelOpt input scale"));
    }
    groups(x, 16, ctx, |row| {
        let raw = (maximum(row) / (6. * global)).min(448.);
        // E4M3FN has three fraction bits and a minimum subnormal of 2^-9.
        let step = 2f32.powi(((raw.to_bits() >> 23) as i32 - 127 - 3).max(-9));
        let scale = (raw / step).round_ties_even() * step * global;
        if scale == 0. {
            row.fill(0.);
            return;
        }
        for v in row {
            let a = (*v / scale).abs();
            let step = if a < 2. {
                0.5
            } else if a < 4. {
                1.
            } else {
                2.
            };
            *v = ((a / step).round_ties_even() * step).min(6.).copysign(*v) * scale;
        }
    })
}
