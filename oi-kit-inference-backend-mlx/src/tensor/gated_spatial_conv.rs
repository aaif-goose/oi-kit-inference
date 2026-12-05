//! Depthwise convolution directly on projected, tile-major patch rows.
use safemlx::{
    error::Exception,
    fast::{CustomKernelConfig, MetalKernel},
    Array, DeviceType, Dtype, Stream,
};
use std::cell::RefCell;

pub(super) fn apply(
    projected: &Array,
    weight: &Array,
    frames: &[(i32, i32)],
    tile: i32,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    let ([rows, projected_width], [channels, 3, 3, 1], Some(&(height, width))) =
        (projected.shape(), weight.shape(), frames.first())
    else {
        return Ok(None);
    };
    let dtype = projected.dtype();
    if !matches!(dtype, Dtype::Bfloat16 | Dtype::Float32)
        || weight.dtype() != dtype
        || *channels < 128
        || channels % 16 != 0
        || channels.checked_mul(3) != Some(*projected_width)
        || tile <= 0
        || height <= 0
        || width <= 0
        || height % tile != 0
        || width % tile != 0
        || frames.iter().any(|&shape| shape != (height, width))
        || i32::try_from(frames.len())
            .ok()
            .and_then(|n| n.checked_mul(height)?.checked_mul(width))
            != Some(*rows)
        || stream.get_device()?.get_type()? != DeviceType::Gpu
    {
        return Ok(None);
    }

    let geometry = Array::from_slice(&[width, height], &[2]);
    let config = CustomKernelConfig::new()
        .with_template_arg_dtype("T", dtype)
        .with_template_arg_int("TILE", tile)
        .with_grid([*channels, *rows, 1])
        .with_thread_group([128, 1, 1])
        .with_output_arg([*rows, *channels], dtype);
    thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
    KERNEL.with_borrow_mut(|kernel| {
        if kernel.is_none() {
            *kernel = Some(MetalKernel::new(
                "gated_spatial_depthwise_conv2d",
                ["projected", "weight", "geometry"],
                ["output"],
                include_str!("gated_spatial_conv.metal"),
                "",
                false,
                false,
            )?);
        }
        kernel
            .as_ref()
            .expect("initialized spatial convolution kernel")
            .apply_one_device([projected, weight, &geometry], &config, stream)
            .map(Some)
    })
}
