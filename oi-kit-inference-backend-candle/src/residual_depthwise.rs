//! Metal implementation of the validated causal residual filter and its FP32 state.
use crate::{
    metal::{size, Launch},
    tensor::CandleTensor,
};
use candle_core::{DType, Result, Shape, Tensor};
use oi_kit_inference_nn::arithmetic::{ResidualDepthwiseFilter, ResidualScale, TapModulation};

// Check every device buffer extent even for direct calls to the optional hook.
pub(crate) fn supports(
    input: &CandleTensor,
    history: Option<&CandleTensor>,
    filter: &ResidualDepthwiseFilter<'_, CandleTensor>,
) -> bool {
    let ([batch, rows, channels], [outputs, taps]) =
        (input.value.dims(), filter.weights.value.dims())
    else {
        return false;
    };
    let supported =
        |t: &CandleTensor| matches!(t.value.dtype(), DType::F32 | DType::BF16 | DType::F16);
    input.value.device().is_metal()
        && supported(input)
        && supported(filter.weights)
        && *batch > 0 && *rows > 0 && *channels > 0 && channels == outputs && *taps > 1
        && input.value.elem_count() <= u32::MAX as usize
        && history.is_none_or(|h| h.value.dims() == [*batch, taps - 1, *channels] && h.value.dtype() == DType::F32)
        && filter.modulation.is_none_or(|(t, _)| supported(t) &&
            matches!(t.value.dims(), [b, r, groups, k] if b == batch && r == rows && *groups > 0 && channels % groups == 0 && k == taps))
}

pub(crate) fn apply(
    input: &CandleTensor,
    history: Option<&CandleTensor>,
    filter: &ResidualDepthwiseFilter<'_, CandleTensor>,
) -> Result<(Tensor, Tensor)> {
    let (batch, rows, channels) = input.value.dims3()?;
    let (_, taps) = filter.weights.value.dims2()?;
    let dtype = input.value.dtype();
    let prepare = |t: &CandleTensor| t.value.to_dtype(DType::F32)?.contiguous();
    let signal = prepare(input)?;
    let weights = prepare(filter.weights)?;
    let previous = history.map(prepare).transpose()?;
    let (offsets, groups, mode) = match filter.modulation {
        None => (None, 1, 0),
        Some((offsets, mode)) => (
            Some(prepare(offsets)?),
            offsets.value.dims4()?.2,
            match mode {
                TapModulation::AddToWeight => 1,
                TapModulation::AddProducts => 2,
            },
        ),
    };
    let (scale, divide) = match filter.scale {
        ResidualScale::Multiply(x) => (x, 0),
        ResidualScale::Divide(x) => (x, 1),
    };

    // Absent operands use a valid unused binding without allocating padding.
    let (output, next) = Launch {
        kernel: "residual_depthwise",
        shape: signal.shape(),
        dtype: DType::F32,
        grid: size(signal.elem_count()),
        group: 128,
    }
    .pair(
        &[
            &signal,
            &weights,
            previous.as_ref().unwrap_or(&signal),
            offsets.as_ref().unwrap_or(&signal),
        ],
        Shape::from((batch, taps - 1, channels)),
        [
            rows.try_into()?,
            channels.try_into()?,
            taps.try_into()?,
            groups.try_into()?,
            mode,
            previous.is_some().into(),
            scale.to_bits(),
            divide,
        ],
    )?;
    Ok((output.to_dtype(dtype)?, next))
}
