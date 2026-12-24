//! Static tensor-scale projections and dynamic block-FP8 activation rounding.

use oi_kit_inference_checkpoint::fp8::decode_e4m3;

/// Rounds a finite E4M3 value to the nearest code, ties to even, with saturation.
pub(crate) fn encode_e4m3_saturating(value: f32) -> u8 {
    static POSITIVE: std::sync::OnceLock<[f32; 127]> = std::sync::OnceLock::new();
    let table = POSITIVE.get_or_init(|| std::array::from_fn(|i| decode_e4m3(i as u8)));
    let magnitude = value.abs();
    let right = table.partition_point(|&decoded| decoded < magnitude);
    let code = match right {
        0 => 0,
        127 => 126,
        right => {
            let left_gap = magnitude - table[right - 1];
            let right_gap = table[right] - magnitude;
            if left_gap < right_gap || (left_gap == right_gap && right % 2 == 1) {
                right - 1
            } else {
                right
            }
        }
    };
    (code as u8) | if value.is_sign_negative() { 128 } else { 0 }
}

/// Computes a dense FP32 projection in contiguous groups of 128 features.
/// Each group contributes one FP32 product matrix to the ordered sum.
/// Inputs have already been quantized. Apply tensor scales after reduction.
pub fn project_blocks<T: crate::Tensor>(
    input: &T,
    weight: &T,
    context: &T::Context,
) -> Result<T, crate::Error> {
    use crate::{Error, Index, TensorElementType};
    let &[columns, width] = weight.shape() else {
        return Err(Error::backend("expected matrix for blocked projection"));
    };
    if width <= 0
        || columns <= 0
        || input.shape().last() != Some(&width)
        || input.element_type() != Some(TensorElementType::F32)
        || weight.element_type() != Some(TensorElementType::F32)
    {
        return Err(Error::backend("invalid FP32 blocked projection operands"));
    }
    let mut result = None::<T>;
    let mut slice = vec![Index::Full; input.shape().len()];
    for start in (0..width).step_by(128) {
        let span = Index::Range(start, start.saturating_add(128).min(width));
        *slice.last_mut().expect("checked feature axis") = span;
        let x = input.index(&slice, context)?;
        let w = weight.index(&[Index::Full, span], context)?;
        let partial = T::matmul(&x, &w.swap_axes(0, 1, context)?, context)?;
        result = Some(match result {
            Some(acc) => acc.add(&partial, context)?,
            None => partial,
        });
    }
    Ok(result.expect("positive projection width"))
}

/// Quantizes to unscaled E4M3 codes with saturation, represented as FP32.
/// Only the calibration value needs to be read when rounding on device.
pub fn static_activation<T: crate::Tensor>(
    input: &T,
    scale: &T,
    context: &T::Context,
) -> Result<T, crate::Error> {
    let scale = scale.to_f32_vec(context)?;
    let [scale] = scale.as_slice() else {
        return Err(crate::Error::backend("expected scalar activation scale"));
    };
    input.quantize_static_fp8(*scale, context)
}

pub(crate) fn round_static_on_host<T: crate::Tensor>(
    input: &T,
    scale: f32,
    context: &T::Context,
) -> Result<T, crate::Error> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(crate::Error::backend("invalid FP8 activation scale"));
    }
    let mut values = input.to_f32_vec(context)?;
    for v in &mut values {
        if !v.is_finite() {
            return Err(crate::Error::backend("nonfinite FP8 input"));
        }
        *v = decode_e4m3(encode_e4m3_saturating(*v / scale));
    }
    T::from_f32_slice(&values, input.shape(), context)
}

/// Simulates dynamic E4M3 activation quantization followed by FP32 dequantization.
/// Each row has independent scales for consecutive blocks, including a tail.
pub fn round_activation_rows(
    values: &mut [f32],
    row_width: usize,
    block: usize,
) -> Result<(), crate::Error> {
    if row_width == 0 || block == 0 || !values.len().is_multiple_of(row_width) {
        return Err(crate::Error::backend(
            "invalid block-FP8 activation geometry",
        ));
    }
    for row in values.chunks_exact_mut(row_width) {
        for block in row.chunks_mut(block) {
            if block.iter().any(|value| !value.is_finite()) {
                return Err(crate::Error::backend("block-FP8 activation must be finite"));
            }
            let max_abs = block.iter().fold(1e-4f32, |max, x| max.max(x.abs()));
            let scale = max_abs / 448.;
            for value in block {
                *value = decode_e4m3(encode_e4m3_saturating(*value / scale)) * scale;
            }
        }
    }
    Ok(())
}
