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
    let ([rows, projected_width], [channels, 3, 3, 1]) = (projected.shape(), weight.shape()) else {
        return Ok(None);
    };
    let dtype = projected.dtype();
    if !matches!(dtype, Dtype::Bfloat16 | Dtype::Float32)
        || weight.dtype() != dtype
        || *channels < 128
        || channels % 16 != 0
        || channels.checked_mul(3) != Some(*projected_width)
        || stream.get_device()?.get_type()? != DeviceType::Gpu
    {
        return Ok(None);
    }

    let Some((geometry, uniform)) = frame_geometry(frames, tile, *rows) else {
        return Ok(None);
    };
    let config = CustomKernelConfig::new()
        .with_template_arg_dtype("T", dtype)
        .with_template_arg_int("TILE", tile)
        .with_template_arg_bool("UNIFORM", uniform)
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

fn frame_geometry(frames: &[(i32, i32)], tile: i32, rows: i32) -> Option<(Array, bool)> {
    let &(height, width) = frames.first()?;
    let count = i32::try_from(frames.len()).ok()?;
    if tile <= 0
        || frames
            .iter()
            .any(|&(h, w)| h <= 0 || w <= 0 || h % tile != 0 || w % tile != 0)
    {
        return None;
    }
    if frames.iter().all(|&shape| shape == (height, width)) {
        return (height.checked_mul(width)?.checked_mul(count)? == rows)
            .then(|| (Array::from_slice(&[width, height], &[2]), true));
    }

    // Each descriptor locates a frame in the original packed activation.
    let mut geometry = Vec::with_capacity(frames.len() * 3);
    let mut start = 0i32;
    for &(height, width) in frames {
        geometry.extend_from_slice(&[width, height, start]);
        start = start.checked_add(height.checked_mul(width)?)?;
    }
    (start == rows).then(|| (Array::from_slice(&geometry, &[count, 3]), false))
}
