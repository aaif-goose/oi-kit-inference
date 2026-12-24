//! FP32 grouped products with explicit contraction order and four-lane softmax.
use safemlx::fast::{CustomKernelConfig, MetalKernel};
use safemlx::{error::Exception, Array, DeviceType, Dtype, Stream};
use std::cell::RefCell;

fn product(
    x: &Array,
    y: &Array,
    values: bool,
    decode: bool,
    stream: &Stream,
) -> Result<Array, Exception> {
    let shape = [
        x.dim(0),
        x.dim(1),
        x.dim(2),
        y.dim(if values { 3 } else { 2 }),
    ];
    let count = shape
        .into_iter()
        .try_fold(1i32, i32::checked_mul)
        .ok_or_else(|| Exception::custom("attention product grid overflow"))?;
    let config = CustomKernelConfig::new()
        .with_template_arg_bool("VALUES", values)
        .with_template_arg_bool("DECODE", decode)
        .with_grid([count, 1, 1])
        .with_thread_group([256, 1, 1])
        .with_output_arg(shape, Dtype::Float32);
    thread_local! { static DOT: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
    DOT.with_borrow_mut(|slot| {
        if slot.is_none() {
            *slot = Some(MetalKernel::new(
                "eager_f32_product",
                ["x", "y"],
                ["out"],
                include_str!("eager_f32.metal"),
                "",
                false,
                false,
            )?);
        }
        slot.as_ref()
            .expect("product kernel initialized")
            .apply_one_device([x, y], &config, stream)
    })
}

/// Batched FP32 query tiles, with no expansion of shared K/V heads.
/// Each output row is independent. A single grid can cover the entire
/// live batch, but must never cross a synchronous tile completion boundary.
pub(super) fn apply(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    mask: Option<&Array>,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    if [q, k, v]
        .iter()
        .any(|a| a.ndim() != 4 || a.dtype() != Dtype::Float32 || a.size() == 0)
        || k.shape() != v.shape()
        || q.dim(3) != k.dim(3)
        || q.dim(0) != k.dim(0)
        || q.dim(1) % k.dim(1) != 0
        || !matches!(q.dim(3), 64 | 104 | 128)
        || !(super::score_softmax::MIN_KEYS..=256).contains(&k.dim(2))
        || stream.get_device()?.get_type()? != DeviceType::Gpu
    {
        return Ok(None);
    }
    let keys = k.dim(2) as u64;
    let (rows, live) = super::METAL_QUERY_TILES.mode(keys, true, false).geometry(
        super::INPUT_SCORE_WORKSPACE,
        keys,
        super::INPUT_SCORE_LIVE_TILE_BATCH as u64,
    );
    if (q.dim(2) as u64).div_ceil(rows) > live {
        return Ok(None);
    }
    let scores = product(q, k, false, q.dim(2) == 1, stream)?;
    let Some(probabilities) = super::score_softmax::apply(&scores, scale, mask, stream)? else {
        return Ok(None);
    };
    product(&probabilities, v, true, false, stream).map(Some)
}
