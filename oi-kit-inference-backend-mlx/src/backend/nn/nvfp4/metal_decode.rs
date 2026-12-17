//! Bounded native weight tiles for ordinary FP32 scale factors.
use safemlx::{
    error::Exception,
    fast::{CustomKernelConfig, MetalKernel},
    Array, DeviceType, Dtype, Stream,
};
use std::cell::RefCell;

pub(super) fn decode(
    packed: &Array,
    scales: &Array,
    global: &Array,
    outer_last: bool,
    dtype: Dtype,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    // For small tails the extra kernel dispatch can cost more than decoding on the host.
    // 4096 packed words expand to 128 KiB of F32 weights.
    if packed.size() <= 4096
        || !matches!(dtype, Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16)
        || stream.get_device()?.get_type()? != DeviceType::Gpu
    {
        return Ok(None);
    }
    let global_data = global.evaluated()?;
    let factor = global_data.try_as_cow::<f32>().map_err(super::error)?[0];
    if !ordinary_factor(factor) {
        return Ok(None);
    }
    if scales
        .evaluated()?
        .try_as_cow::<u8>()
        .map_err(super::error)?
        .iter()
        .any(|&v| v >= 127)
    {
        return Ok(None);
    }
    let rows = packed.dim(0);
    let words = packed.dim(1);
    let columns = words
        .checked_mul(8)
        .ok_or_else(|| Exception::custom("NVFP4 row width overflows"))?;
    let config = CustomKernelConfig::new()
        .with_template_arg_dtype("Output", dtype)
        .with_template_arg_bool("OUTER_LAST", outer_last)
        .with_grid([words, rows, 1])
        .with_thread_group([128, 1, 1])
        .with_output_arg([rows, columns], dtype);
    let factor = global.reshape(&[1], stream)?;
    thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
    KERNEL.with_borrow_mut(|slot| {
        if slot.is_none() {
            *slot = Some(MetalKernel::new(
                "nvfp4_decode_tile",
                ["packed", "scales", "factor"],
                ["decoded"],
                include_str!("decode_tile.metal"),
                "",
                false,
                false,
            )?);
        }
        slot.as_ref()
            .expect("NVFP4 tile kernel initialized")
            .apply_one_device([packed, scales, &factor], &config, stream)
            .map(Some)
    })
}

/// Compute a dot per selected row directly from packed outer-factor banks.
/// Block scales are checked by the packed source. The FP32 multiply by the
/// outer factor happens after E2M1 × E4M3, before accumulation.
pub(in super::super) fn grouped_f32(
    input: &Array,
    packed: &Array,
    scales: &Array,
    factors: &Array,
    ids: &Array,
    partition_rows: i32,
    stream: &Stream,
) -> Result<Array, Exception> {
    let width = input.dim(1);
    let outputs = packed.dim(1);
    // Match the native GEMV split for a converted ROW_TILE, including the
    // serial fold of the eight partials on wide projections.
    let (bm, bn, sn) = if width <= 64 {
        (1, 1, 4)
    } else if width >= 16 * super::ROW_TILE as i32 {
        (4, 8, 32)
    } else {
        (4, 1, 32)
    };
    let threads = 32 * bm;
    let grid = (outputs / (4 * bm * (32 / sn)))
        .checked_mul(threads)
        .ok_or_else(|| Exception::custom("NVFP4 projection grid overflow"))?;
    let config = CustomKernelConfig::new()
        .with_template_arg_bool("SHARED_INPUT", input.dim(0) == 1)
        .with_template_arg_int("SN", sn)
        .with_template_arg_int("BM", bm)
        .with_template_arg_int("BN", bn)
        .with_template_arg_int("WIDTH", width)
        .with_template_arg_int("OUTPUTS", outputs)
        .with_template_arg_int("PART_ROWS", partition_rows)
        .with_grid([grid, ids.dim(0), 1])
        .with_thread_group([threads, 1, 1])
        .with_output_arg([ids.dim(0), outputs], Dtype::Float32);
    thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
    KERNEL.with_borrow_mut(|slot| {
        if slot.is_none() {
            *slot = Some(MetalKernel::new(
                "nvfp4_grouped_f32",
                ["input", "packed", "scales", "factors", "ids"],
                ["output"],
                include_str!("grouped_f32.metal"),
                "",
                true,
                false,
            )?);
        }
        slot.as_ref()
            .expect("NVFP4 grouped kernel initialized")
            .apply_one_device([input, packed, scales, factors, ids], &config, stream)
    })
}

pub(super) fn ordinary_factor(factor: f32) -> bool {
    // The smallest nonzero product of an E2M1 code and E4M3 scale is
    // 1/1024, and the largest is 6 * 448. Within these conservative bounds
    // every nonzero intermediate is normal and every FP32 result finite.
    // Other factors and reserved/negative scale codes use the checked decoder.
    (f32::MIN_POSITIVE * 1024.0..=f32::MAX / 4096.0).contains(&factor)
}
