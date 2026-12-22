//! Lazy activation rounding. Reductions, scale conversions and code selection
//! stay on the supplied stream. Only the scalar calibration needs admission.
use super::MlxTensor;
use oi_kit_inference_nn::ActivationGrid;
use safemlx::{
    error::Result,
    ops::{maximum, minimum, r#where},
    Array, Dtype, Stream,
};

pub(super) fn peaks(input: &Array, s: &Stream) -> Result<Array> {
    input
        .as_dtype(Dtype::Float32, s)?
        .abs(s)?
        .max_axis(-1, true, s)
}

fn fp16(x: Array, s: &Stream) -> Result<Array> {
    x.as_dtype(Dtype::Float16, s)?.as_dtype(Dtype::Float32, s)
}

fn scale16(span: &Array, divisor: f32, s: &Stream) -> Result<Array> {
    fp16(
        maximum(
            span.divide(Array::from_f32(divisor), s)?,
            Array::from_f32(2f32.powi(-24)),
            s,
        )?,
        s,
    )
}

pub(super) fn round(
    input: &Array,
    grid: ActivationGrid<'_, MlxTensor>,
    width: i32,
    s: &Stream,
) -> Result<Array> {
    let scalar = Array::from_f32;
    let x = input
        .as_dtype(Dtype::Float32, s)?
        .reshape(&[-1, width], s)?;
    let y = match grid {
        ActivationGrid::SymmetricInt8 { peaks: ranks } => {
            let peak = match ranks {
                Some(ranks) => peaks(ranks.as_array(), s)?.reshape(&[-1, 1], s)?,
                None => peaks(&x, s)?,
            };
            let scale = scale16(&peak, 127., s)?;
            let codes = x.divide(&scale, s)?.round(0, s)?;
            minimum(maximum(codes, scalar(-127.), s)?, scalar(127.), s)?.multiply(scale, s)?
        }
        ActivationGrid::Fractional4 => {
            let (codes, scale, offset) = fractional(&x, s)?;
            codes.add(offset, s)?.multiply(scale, s)?
        }
        ActivationGrid::NvFp4(global) => {
            let global = global
                .as_array()
                .as_dtype(Dtype::Float32, s)?
                .reshape(&[], s)?;
            let valid = global
                .gt(scalar(0.), s)?
                .logical_and(global.is_finite(s)?, s)?;
            crate::backend::nn::tensor::register_device_validation(
                valid.logical_not(s)?,
                "invalid activation scale",
            )?;
            let raw = peaks(&x, s)?.divide(global.multiply(scalar(6.), s)?, s)?;
            let scale = raw
                .to_fp8(s)?
                .from_fp8(Dtype::Float32, s)?
                .multiply(global, s)?;
            // A zero block scale reconstructs zeros. Avoid a transient 0/0.
            let divisor = r#where(scale.gt(scalar(0.), s)?, &scale, scalar(1.), s)?;
            let normalized = x.divide(divisor, s)?;
            let magnitude = normalized.abs(s)?;
            let step = r#where(
                magnitude.lt(scalar(2.), s)?,
                scalar(0.5),
                r#where(magnitude.lt(scalar(4.), s)?, scalar(1.), scalar(2.), s)?,
                s,
            )?;
            let codes = normalized
                .divide(&step, s)?
                .round(0, s)?
                .multiply(step, s)?;
            minimum(maximum(codes, scalar(-6.), s)?, scalar(6.), s)?.multiply(scale, s)?
        }
    };
    y.reshape(input.shape(), s)?.as_dtype(input.dtype(), s)
}

fn fractional(x: &Array, s: &Stream) -> Result<(Array, Array, Array)> {
    let scalar = Array::from_f32;
    let lo = x.min_axis(-1, true, s)?;
    let hi = x.max_axis(-1, true, s)?;
    let span = r#where(hi.gt(&lo, s)?, hi.subtract(&lo, s)?, hi.abs(s)?, s)?;
    let scale = scale16(&span, 15., s)?;
    let offset = fp16(lo.divide(&scale, s)?, s)?;
    let codes = x.divide(&scale, s)?.subtract(&offset, s)?.round(0, s)?;
    Ok((
        minimum(maximum(codes, scalar(0.), s)?, scalar(15.), s)?,
        scale,
        offset,
    ))
}

pub(super) fn pack(input: &Array, s: &Stream) -> Result<Array> {
    use safemlx::ops::{concatenate_axis, indexing::TryIndexOp};
    let x = input.as_dtype(Dtype::Float32, s)?.reshape(&[-1, 32], s)?;
    let (codes, scale, offset) = fractional(&x, s)?;
    // Channels j and j + 16 share a byte, low nibble first.
    let low = codes.try_index_device((.., ..16), s)?;
    let high = codes.try_index_device((.., 16..), s)?;
    let bytes = high
        .multiply(Array::from_f32(16.), s)?
        .add(low, s)?
        .as_dtype(Dtype::Uint8, s)?;
    let metadata = concatenate_axis(&[scale, offset], -1, s)?
        .as_dtype(Dtype::Float16, s)?
        .view_dtype(Dtype::Uint8, s)?;
    let mut shape = input.shape().to_vec();
    *shape.last_mut().unwrap() = input.dim(-1) / 32 * 20;
    concatenate_axis(&[bytes, metadata], -1, s)?.reshape(&shape, s)
}

pub(super) fn unpack(input: &Array, dtype: Dtype, s: &Stream) -> Result<Array> {
    use safemlx::ops::{concatenate_axis, indexing::TryIndexOp};
    if input.dtype() != Dtype::Uint8
        || input.ndim() == 0
        || input.dim(-1) <= 0
        || input.dim(-1) % 20 != 0
    {
        return Err(safemlx::error::Exception::custom(
            "invalid fractional row storage",
        ));
    }
    let rows = input.reshape(&[-1, 20], s)?;
    let codes = rows
        .try_index_device((.., ..16), s)?
        .as_dtype(Dtype::Float32, s)?;
    let high = codes.multiply(Array::from_f32(0.0625), s)?.floor(s)?;
    let low = codes.subtract(high.multiply(Array::from_f32(16.), s)?, s)?;
    let metadata = rows
        .try_index_device((.., 16..), s)?
        .view_dtype(Dtype::Float16, s)?
        .as_dtype(Dtype::Float32, s)?;
    let scale = metadata.try_index_device((.., ..1), s)?;
    let offset = metadata.try_index_device((.., 1..), s)?;
    let mut shape = input.shape().to_vec();
    *shape.last_mut().unwrap() = (input.dim(-1) / 20)
        .checked_mul(32)
        .ok_or_else(|| safemlx::error::Exception::custom("fractional width overflow"))?;
    concatenate_axis(&[low, high], -1, s)?
        .add(offset, s)?
        .multiply(scale, s)?
        .reshape(&shape, s)?
        .as_dtype(dtype, s)
}
