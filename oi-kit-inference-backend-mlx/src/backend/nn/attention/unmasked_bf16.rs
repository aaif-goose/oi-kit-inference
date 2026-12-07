//! Full-key BF16 attention with threadgroup-local scores and probabilities.
use safemlx::{
    error::Exception,
    fast::{CustomKernelConfig, MetalKernel},
    Array, DeviceType, Dtype, Stream,
};
use std::cell::RefCell;

use super::{INPUT_SCORE_LIVE_TILE_BATCH, INPUT_SCORE_WORKSPACE};
use crate::backend::nn::arithmetic::metal_arithmetic_header;

pub(crate) fn eligible(rows: u64, positions: u64, width: u64, value_width: u64) -> bool {
    if rows < 4
        || !(16..=1024).contains(&positions)
        || !matches!(width, 32 | 64 | 96 | 128)
        || width != value_width
    {
        return false;
    }
    // A single dispatch can replace the full set of tiles up to the point
    // where the bounded path must evaluate and release its input dependencies.
    let rows_per_tile = (INPUT_SCORE_WORKSPACE.query_tile_score_bound(positions) / positions)
        .clamp(1, INPUT_SCORE_WORKSPACE.max_query_rows);
    rows.div_ceil(rows_per_tile) <= INPUT_SCORE_LIVE_TILE_BATCH as u64
}

pub(super) fn apply(
    queries: &Array,
    keys: &Array,
    values: &Array,
    scale: f32,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    let width = queries.dim(3);
    let rows = queries.dim(2);
    let positions = keys.dim(2);
    if !eligible(
        rows as u64,
        positions as u64,
        width as u64,
        values.dim(3) as u64,
    ) || queries.size() == 0
        || values.dim(1) != keys.dim(1)
        || [queries, keys, values]
            .iter()
            .any(|a| a.dtype() != Dtype::Bfloat16)
        || stream.get_device()?.get_type()? != DeviceType::Gpu
    {
        return Ok(None);
    }
    let banks = queries
        .dim(0)
        .checked_mul(queries.dim(1))
        .ok_or_else(|| Exception::custom("attention head count overflows"))?;
    const TILE: i32 = 4;
    const THREADS: i32 = 128;
    let config = CustomKernelConfig::new()
        .with_template_arg_int("QUERY_TILE", TILE)
        .with_template_arg_int("WIDTH", width)
        .with_template_arg_int("THREADS", THREADS)
        .with_template_arg_int("CAPACITY", (positions as u32).next_power_of_two() as i32)
        .with_template_arg_bool("PUBLISH_PROBABILITIES", false)
        .with_grid([THREADS, (rows - 1) / TILE + 1, banks])
        .with_thread_group([THREADS, 1, 1])
        .with_output_arg(queries.shape(), Dtype::Bfloat16);
    thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
    KERNEL.with_borrow_mut(|kernel| {
        if kernel.is_none() {
            *kernel = Some(MetalKernel::new(
                "bf16_unmasked_attention",
                ["q", "k", "v", "scale"],
                ["output"],
                concat!(
                    "#define UNMASKED\n",
                    include_str!("../bf16_vector_attention.metal")
                ),
                metal_arithmetic_header(),
                false,
                false,
            )?);
        }
        kernel
            .as_ref()
            .expect("unmasked BF16 attention kernel initialized")
            .apply_one_device(
                [queries, keys, values, &Array::from_slice(&[scale], &[1])],
                &config,
                stream,
            )
            .map(Some)
    })
}
