//! Shared attention inputs, projection transforms, cache updates, and kernels.

use oi_kit_inference_nn::AttentionArithmetic;
use safemlx::{
    error::Exception,
    fast::ScaledDotProductAttentionMask,
    ops::{
        broadcast_to, concatenate_axis,
        indexing::{take_axis, TryIndexOp},
    },
    Array, DeviceType, Dtype, Stream,
};

use crate::backend::nn::tensor::create_causal_mask;

#[cfg(all(feature = "metal", not(feature = "cuda")))]
mod eager_f32;
mod indexed;
#[cfg(all(feature = "metal", not(feature = "cuda")))]
use super::rope::table;
#[cfg(all(feature = "metal", not(feature = "cuda")))]
mod score_softmax;
#[cfg(all(feature = "metal", not(feature = "cuda")))]
pub(super) mod unmasked_bf16;
pub use indexed::indexed_sparse_attention;
pub(crate) use indexed::{
    attend_indexed_row, positions as indexed_positions, MAX_METAL_PREFILL_SLOTS,
};

/// Selected ordinary attention lowering; shared by execution and memory facts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AttentionMemoryPath {
    Fused,
    Explicit,
    QueryTiles,
    KeyTiles,
}

pub(crate) fn attention_arithmetic(
    arithmetic: AttentionArithmetic,
    sinks: bool,
    device: Option<DeviceType>,
    narrow: bool,
    widths: [u64; 2],
) -> AttentionArithmetic {
    let [key, value] = widths;
    let cudnn_prefill = narrow
        && widths
            .into_iter()
            .all(|width| width > 0 && width <= 128 && width.is_multiple_of(8));
    let vector_decode = key == value && matches!(key, 64 | 96 | 128);
    // Use one F32 accumulator contract when cuDNN can execute prefill but
    // MLX would round scores and probabilities in the narrow decode fallback.
    // Explicit tiled scores also support sink logits independently of cuDNN.
    if cfg!(feature = "cuda")
        && arithmetic == AttentionArithmetic::Fused
        && device == Some(DeviceType::Gpu)
        && (sinks || (cudnn_prefill && !vector_decode))
    {
        AttentionArithmetic::Float32
    } else {
        arithmetic
    }
}

fn stream_attention_arithmetic(
    arithmetic: AttentionArithmetic,
    sinks: bool,
    queries: &Array,
    values: &Array,
    stream: &Stream,
) -> Result<AttentionArithmetic, Exception> {
    if cfg!(feature = "cuda") && arithmetic == AttentionArithmetic::Fused {
        let width = |tensor: &Array| tensor.shape().last().copied().unwrap_or_default() as u64;
        Ok(attention_arithmetic(
            arithmetic,
            sinks,
            Some(stream.get_device()?.get_type()?),
            matches!(queries.dtype(), Dtype::Float16 | Dtype::Bfloat16),
            [width(queries), width(values)],
        ))
    } else {
        Ok(arithmetic)
    }
}

pub(crate) fn memory_path(
    queries: u64,
    keys: u64,
    arithmetic: oi_kit_inference_nn::AttentionArithmetic,
    softcap: bool,
) -> AttentionMemoryPath {
    if !softcap && arithmetic == oi_kit_inference_nn::AttentionArithmetic::Fused {
        return AttentionMemoryPath::Fused;
    }
    if matches!(
        arithmetic,
        oi_kit_inference_nn::AttentionArithmetic::InputScores
            | oi_kit_inference_nn::AttentionArithmetic::Float32
            | AttentionArithmetic::BatchedFloat32
    ) && queries.saturating_mul(keys) > INPUT_SCORE_WORKSPACE.score_tile_elements
    {
        if keys > INPUT_SCORE_WORKSPACE.score_tile_elements {
            AttentionMemoryPath::KeyTiles
        } else {
            AttentionMemoryPath::QueryTiles
        }
    } else {
        AttentionMemoryPath::Explicit
    }
}

pub(crate) fn memory_tile_geometry(
    queries: u64,
    keys: u64,
    path: AttentionMemoryPath,
) -> (u64, u64) {
    match path {
        AttentionMemoryPath::QueryTiles => (
            (INPUT_SCORE_WORKSPACE.query_tile_score_bound(keys) / keys)
                .clamp(1, INPUT_SCORE_WORKSPACE.max_query_rows)
                .min(queries),
            keys,
        ),
        AttentionMemoryPath::KeyTiles => (1, keys.min(INPUT_SCORE_KEY_TILE_POSITIONS as u64)),
        _ => (queries, keys),
    }
}

/// Applies explicit rotary values to a declared prefix of `[batch,heads,tokens,width]`.
/// Rank-two shared, rank-three batched and rank-four singleton-head values use
/// the same input-dtype product boundaries as generated elementwise rotary values.
pub fn apply_rotary_embeddings(
    value: &Array,
    cos: &Array,
    sin: &Array,
    dimensions: i32,
    traditional: bool,
    stream: &Stream,
) -> Result<Array, Exception> {
    apply_rotary_embeddings_with_arithmetic(
        value,
        cos,
        sin,
        dimensions,
        traditional,
        oi_kit_inference_nn::RotaryArithmetic::InputProducts,
        stream,
    )
}

/// Applies explicit rotary tables with the declared product-rounding boundary.
#[allow(clippy::too_many_arguments)]
pub fn apply_rotary_embeddings_with_arithmetic(
    value: &Array,
    cos: &Array,
    sin: &Array,
    dimensions: i32,
    traditional: bool,
    arithmetic: oi_kit_inference_nn::RotaryArithmetic,
    stream: &Stream,
) -> Result<Array, Exception> {
    if value.shape().len() != 4
        || dimensions <= 0
        || dimensions % 2 != 0
        || dimensions > value.dim(-1)
        || cos.shape() != sin.shape()
    {
        return Err(Exception::custom("invalid explicit rotary geometry"));
    }
    let half = dimensions / 2;
    let canonical = |embedding: &Array| -> Result<Array, Exception> {
        match embedding.shape() {
            [tokens, width]
                if *tokens == value.dim(2) && (*width == dimensions || *width == half) =>
            {
                embedding.reshape(&[1, 1, *tokens, *width], stream)?
            }
            [batch, tokens, width]
                if (*batch == 1 || *batch == value.dim(0))
                    && *tokens == value.dim(2)
                    && (*width == dimensions || *width == half) =>
            {
                embedding.expand_dims(1, stream)?
            }
            [batch, 1, tokens, width]
                if (*batch == 1 || *batch == value.dim(0))
                    && *tokens == value.dim(2)
                    && (*width == dimensions || *width == half) =>
            {
                embedding.clone()
            }
            _ => {
                return Err(Exception::custom(
                    "explicit rotary embedding shape mismatch",
                ))
            }
        }
        .as_dtype(
            if arithmetic == oi_kit_inference_nn::RotaryArithmetic::Float32Products {
                Dtype::Float32
            } else {
                value.dtype()
            },
            stream,
        )
    };
    let cos = canonical(cos)?;
    let sin = canonical(sin)?;
    let work_type = if matches!(
        arithmetic,
        oi_kit_inference_nn::RotaryArithmetic::InputTableFloat32Products
            | oi_kit_inference_nn::RotaryArithmetic::Float32Products
    ) {
        Dtype::Float32
    } else {
        value.dtype()
    };
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    if let Some(output) = table::apply(
        value,
        &cos,
        &sin,
        dimensions,
        traditional,
        table::Products::Rounded(work_type),
        stream,
    )? {
        return Ok(output);
    }
    let expand = |embedding: Array| -> Result<Array, Exception> {
        if embedding.dim(-1) == dimensions {
            return Ok(embedding);
        }
        if traditional {
            concatenate_axis(
                &[
                    embedding.expand_dims(-1, stream)?,
                    embedding.expand_dims(-1, stream)?,
                ],
                -1,
                stream,
            )?
            .reshape(&[embedding.dim(0), 1, value.dim(2), dimensions], stream)
        } else {
            concatenate_axis(&[embedding.clone(), embedding], -1, stream)
        }
    };
    let cos = expand(cos)?.as_dtype(work_type, stream)?;
    let sin = expand(sin)?.as_dtype(work_type, stream)?;
    let prefix = value
        .try_index_device((.., .., .., ..dimensions), stream)?
        .as_dtype(work_type, stream)?;
    let rotated = if traditional {
        let pairs = prefix.reshape(&[value.dim(0), value.dim(1), value.dim(2), half, 2], stream)?;
        let first = pairs.try_index_device((.., .., .., .., 0), stream)?;
        let second = pairs.try_index_device((.., .., .., .., 1), stream)?;
        concatenate_axis(
            &[
                second.negative(stream)?.expand_dims(-1, stream)?,
                first.expand_dims(-1, stream)?,
            ],
            -1,
            stream,
        )?
        .reshape(prefix.shape(), stream)?
    } else {
        let first = prefix.try_index_device((.., .., .., ..half), stream)?;
        let second = prefix.try_index_device((.., .., .., half..), stream)?;
        concatenate_axis(&[second.negative(stream)?, first], -1, stream)?
    };
    let output = prefix
        .multiply(&cos, stream)?
        .add(rotated.multiply(&sin, stream)?, stream)?
        .as_dtype(value.dtype(), stream)?;
    if dimensions == value.dim(-1) {
        Ok(output)
    } else {
        concatenate_axis(
            &[
                output,
                value.try_index_device((.., .., .., dimensions..), stream)?,
            ],
            -1,
            stream,
        )
    }
}

#[allow(clippy::too_many_arguments)]
/// Computes causal sliding-window attention without a prompt-sized square mask.
pub fn sliding_window_prefill_attention(
    queries: Array,
    keys: Array,
    values: Array,
    scale: f32,
    window_size: i32,
    query_position_offset: i32,
    batch: i32,
    seq_len: i32,
    sinks: Option<&Array>,
    stream: &Stream,
) -> Result<Array, Exception> {
    sliding_window_prefill_attention_with_softcap(
        queries,
        keys,
        values,
        scale,
        window_size,
        query_position_offset,
        batch,
        seq_len,
        sinks,
        None,
        oi_kit_inference_nn::AttentionArithmetic::Fused,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
/// Runs bounded sliding attention with an optional pre-mask score cap.
pub fn sliding_window_prefill_attention_with_softcap(
    queries: Array,
    keys: Array,
    values: Array,
    scale: f32,
    window_size: i32,
    query_position_offset: i32,
    batch: i32,
    seq_len: i32,
    sinks: Option<&Array>,
    softcap: Option<f32>,
    arithmetic: oi_kit_inference_nn::AttentionArithmetic,
    stream: &Stream,
) -> Result<Array, Exception> {
    if window_size <= 0 {
        return Err(Exception::custom(
            "sliding attention window must be positive",
        ));
    }
    let q_shape = queries.shape();
    let k_shape = keys.shape();
    if q_shape.len() != 4 || k_shape.len() != 4 || values.shape().len() != 4 {
        return Err(Exception::custom(
            "sliding prefill attention expects rank-4 Q/K/V",
        ));
    }
    let key_len = k_shape[2];
    if q_shape[2] != seq_len || values.shape()[2] != key_len {
        return Err(Exception::custom(
            "sliding prefill attention received inconsistent sequence lengths",
        ));
    }
    let key_position_offset = query_position_offset + seq_len - key_len;
    if key_position_offset < 0 {
        return Err(Exception::custom(
            "sliding prefill attention key origin precedes position zero",
        ));
    }

    let arithmetic =
        stream_attention_arithmetic(arithmetic, sinks.is_some(), &queries, &values, stream)?;
    if arithmetic == oi_kit_inference_nn::AttentionArithmetic::Fused
        && softcap.is_none()
        && query_position_offset == 0
        && seq_len <= window_size
        && !super::native_quantization::cuda_scalar_projections(stream)?
    {
        return fused_attention(
            &queries,
            &keys,
            &values,
            scale,
            Some(ScaledDotProductAttentionMask::Causal),
            sinks,
            stream,
        )?
        .transpose_axes(&[0, 2, 1, 3], stream)?
        .reshape(&[batch, seq_len, -1], stream);
    }

    let max_past = window_size - 1;
    let chunk_size = 256;
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < seq_len {
        let end = (start + chunk_size).min(seq_len);
        let query_abs_start = query_position_offset + start;
        let wanted_key_start = (query_abs_start - max_past).max(key_position_offset);
        let key_start = wanted_key_start - key_position_offset;
        let key_end = query_position_offset + end - key_position_offset;
        let relative_offset = query_abs_start - wanted_key_start;
        let query_chunk = queries.try_index_device((.., .., start..end, ..), stream)?;
        let key_chunk = keys.try_index_device((.., .., key_start..key_end, ..), stream)?;
        let value_chunk = values.try_index_device((.., .., key_start..key_end, ..), stream)?;
        let mask = create_causal_mask(
            end - start,
            Some(relative_offset),
            Some(max_past),
            None,
            stream,
        )?;
        let attended = attention_with_softcap(
            &query_chunk,
            &key_chunk,
            &value_chunk,
            scale,
            Some(&mask),
            sinks,
            softcap,
            arithmetic,
            stream,
        )?;
        // Join in token-major order so flattening the heads is a view.
        chunks.push(attended.transpose_axes(&[0, 2, 1, 3], stream)?);
        start = end;
    }

    concatenate_axis(&chunks, 1, stream)?.reshape(&[batch, seq_len, -1], stream)
}

const INPUT_SCORE_TILE_ELEMENTS: u64 = 8192;
const WIDE_SCORE_TILE_ELEMENTS: u64 = 32768;

/// Conservative native live-buffer facts shared with cold memory selection.
pub(crate) const INPUT_SCORE_WORKSPACE:
    oi_kit_inference_core::attention::InputScoreAttentionMechanism =
    oi_kit_inference_core::attention::InputScoreAttentionMechanism {
        fused: None,
        score_tile_elements: INPUT_SCORE_TILE_ELEMENTS,
        max_query_rows: 32,
        key_value_copies: 4,
        // Calibrated with masks, sink logits, softcap and BF16/FP32 conversions.
        score_bytes: 32,
        full_key_tiles: Some(oi_kit_inference_core::attention::FullKeyAttentionTiles {
            // The CUDA scalar path can compact visibility before selecting attention.
            key_blocks: if cfg!(feature = "cuda") {
                None
            } else {
                Some(oi_kit_inference_core::attention::KeyBlockAttentionTiles {
                    borrows_input_heads: cfg!(feature = "metal"),
                    // A 64-row FP32 tile keeps one block. Shorter tails can group
                    // blocks up to the ordinary score budget, decode up to 16 blocks.
                    max_live_row_keys: INPUT_SCORE_BATCHED_KEY_QUERY_ROWS
                        * INPUT_SCORE_KEY_TILE_POSITIONS as u64,
                    // Ordered BF16 finish can keep four FP32 lanes and three
                    // addition results alive through the cast and concatenation.
                    retained_output_bytes_per_element: (4 + 3 + 2) * 4,
                })
            },
            max_key_positions: INPUT_SCORE_TILE_ELEMENTS,
            wider_score_tile_elements: if cfg!(all(feature = "metal", not(feature = "cuda"))) {
                Some(WIDE_SCORE_TILE_ELEMENTS)
            } else {
                None
            },
            selection: None,
            preserves_key_value_heads: !cfg!(feature = "cuda"),
            shared_key_value_copies: 4,
            max_live_query_tiles: INPUT_SCORE_LIVE_TILE_BATCH as u64,
            // Full-key tiles have at most 32 rows, batched key-block tiles at
            // most 64. Metal concatenates two or more into a fresh buffer.
            independent_output_above_rows: if cfg!(all(feature = "metal", not(feature = "cuda"))) {
                std::num::NonZeroU32::new(INPUT_SCORE_BATCHED_KEY_QUERY_ROWS as u32)
            } else {
                None
            },
            retained_output_copies: 2,
            evaluates_input_dependencies: true,
        }),
    };

// Keep only this many full-key tile graphs live at once. Completed outputs and
// invocation-local K/V layouts survive each synchronous evaluation; score,
// softmax and projection temporaries do not. Small invocations stay lazy.
/// Attach operand-dependent rules only for a positively identified Metal GPU.
pub(crate) fn input_score_workspace(
    metal: bool,
) -> oi_kit_inference_core::attention::InputScoreAttentionMechanism {
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    if metal {
        let mut facts = INPUT_SCORE_WORKSPACE;
        facts
            .full_key_tiles
            .as_mut()
            .expect("full-key geometry")
            .selection = Some(METAL_QUERY_TILES);
        return facts;
    }
    #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
    let _ = metal;
    INPUT_SCORE_WORKSPACE
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
const METAL_QUERY_TILES: oi_kit_inference_core::attention::QueryTileSelection =
    oi_kit_inference_core::attention::QueryTileSelection {
        ordered_f32_prefill: Some(oi_kit_inference_core::attention::PrefillScoreWorkspace {
            min_keys: super::ordered_f32::PREFILL_MIN_POSITIONS as u64,
            max_keys: super::ordered_f32::INLINE_ATTENTION_MAX_POSITIONS as u64,
            key_width_multiple: None,
            // Inline scores and probabilities live in threadgroup memory. Each
            // dispatch binds six I32 dimensions and one F32 scale.
            score_bytes: 0,
            row_bytes: 0,
            tile_bytes: 7 * 4,
        }),
        bf16_prefill: Some(oi_kit_inference_core::attention::PrefillScoreWorkspace {
            min_keys: score_softmax::MIN_KEYS as u64,
            max_keys: score_softmax::MAX_KEYS as u64,
            // Aligned key widths always admit a prepared score product.
            key_width_multiple: std::num::NonZeroU64::new(32),
            // Masked softmax reads the score strides and writes a row-major
            // probability matrix directly usable by the value product.
            score_bytes: 2 * 2,
            // Each product may bind a group index per output row. Its optional
            // bias placeholder and the softmax dimensions and scale are per tile.
            row_bytes: 2 * 4,
            tile_bytes: (5 + 2) * 4,
        }),
        wide_bf16_max_keys: score_softmax::MAX_KEYS as u64,
    };

const INPUT_SCORE_LIVE_TILE_BATCH: usize = 32;
const INPUT_SCORE_KEY_TILE_POSITIONS: usize = 256;
const INPUT_SCORE_BATCHED_KEY_QUERY_ROWS: u64 = 64;
// Keep a decode group's score positions within the ordinary score workspace.
const INPUT_SCORE_DECODE_KEY_TILE_BATCH: usize = 16;

pub(crate) fn input_score_key_query_tile(
    batch: u64,
    queries: u64,
    float32: bool,
    device: Option<safemlx::DeviceType>,
) -> usize {
    if batch == 1
        && queries > 1
        && float32
        && device == Some(safemlx::DeviceType::Gpu)
        && cfg!(all(feature = "metal", not(feature = "cuda")))
    {
        queries.min(INPUT_SCORE_BATCHED_KEY_QUERY_ROWS) as usize
    } else {
        1
    }
}

pub(crate) fn input_score_batched_key_tile_group(rows: usize) -> usize {
    (INPUT_SCORE_TILE_ELEMENTS as usize / (rows * INPUT_SCORE_KEY_TILE_POSITIONS)).max(1)
}

pub(crate) fn input_score_key_tile_batch(
    queries: u64,
    float32: bool,
    device: Option<safemlx::DeviceType>,
) -> usize {
    if queries == 1
        && float32
        && device == Some(safemlx::DeviceType::Gpu)
        && cfg!(all(feature = "metal", not(feature = "cuda")))
    {
        INPUT_SCORE_DECODE_KEY_TILE_BATCH
    } else {
        1
    }
}

fn compact_boolean_key_rows(
    mask: &Array,
    rows: i32,
    keys: i32,
) -> Result<Option<Vec<Vec<i32>>>, Exception> {
    // Only shared visibility can use the same compact key set for every
    // batch item and head. Keep readback bounded for long contexts.
    if mask.dtype() != Dtype::Bool
        || mask.shape().last() != Some(&keys)
        || mask.size() != rows as usize * keys as usize
        || mask.size() > 64 * 1024
        || keys <= 0
    {
        return Ok(None);
    }
    let visible = mask
        .evaluated()?
        .try_to_vec::<bool>()
        .map_err(Exception::from_source)?;
    Ok(Some(
        visible
            .chunks_exact(keys as usize)
            .map(|row| {
                row.iter()
                    .zip(0..keys)
                    .filter_map(|(&visible, index)| visible.then_some(index))
                    .collect()
            })
            .collect(),
    ))
}

// Keep the query group axis in the batch dimensions. Folding groups
// into the row dimension changes the CPU dot-product reduction.
fn batched_f32_attention(
    queries: &Array,
    keys: &Array,
    values: &Array,
    scale: f32,
    mask: Option<&Array>,
    stream: &Stream,
) -> Result<Array, Exception> {
    let (b, h, q, d) = (
        queries.dim(0),
        queries.dim(1),
        queries.dim(2),
        queries.dim(3),
    );
    let (kv, k) = (keys.dim(1), keys.dim(2));
    let product = |a: &Array, rhs: &Array| {
        let a = a.reshape(&[b, kv, h / kv, q, a.dim(-1)], stream)?;
        let rhs = rhs.expand_dims(2, stream)?;
        safemlx::ops::matmul(&a, &rhs, stream)?.reshape(&[b, h, q, rhs.dim(-1)], stream)
    };
    if keys.shape() != [b, kv, k, d] || values.shape()[..3] != [b, kv, k] {
        return Err(Exception::custom("incompatible batched attention geometry"));
    }
    let mut scores = product(queries, &keys.swap_axes(-1, -2, stream)?)?
        .multiply(Array::from_f32(scale), stream)?;
    if let Some(mask) = mask {
        scores = if mask.dtype() == Dtype::Bool {
            safemlx::ops::r#where(mask, &scores, Array::from_f32(f32::NEG_INFINITY), stream)?
        } else {
            scores.add(mask.as_dtype(Dtype::Float32, stream)?, stream)?
        };
    }
    let evaluated = scores.contiguous(false, stream)?.into_evaluated()?;
    let mut data = evaluated.as_slice::<f32>().to_vec();
    for row in data.chunks_exact_mut(k as usize) {
        oi_kit_inference_nn::arithmetic::four_lane_f32_softmax_row(row);
    }
    product(&Array::from_slice(&data, &[b, h, q, k]), values)
}

/// Scaled attention with an optional score transform, before masks and sink logits.
#[allow(clippy::too_many_arguments)]
pub fn attention_with_softcap(
    queries: &Array,
    keys: &Array,
    values: &Array,
    scale: f32,
    mask: Option<&Array>,
    sinks: Option<&Array>,
    softcap: Option<f32>,
    arithmetic: oi_kit_inference_nn::AttentionArithmetic,
    stream: &Stream,
) -> Result<Array, Exception> {
    if queries.ndim() == 4
        && keys.ndim() == 4
        && values.ndim() == 4
        && queries.dim(2) > 1
        && super::native_quantization::cuda_scalar_projections(stream)?
    {
        let tokens = queries.dim(2);
        let query_mask = mask
            .filter(|mask| (2..=4).contains(&mask.ndim()) && mask.dim(-2) == tokens)
            .map(|mask| {
                let mut shape = [1; 4];
                shape[4 - mask.ndim()..].copy_from_slice(mask.shape());
                mask.reshape(&shape, stream)
            })
            .transpose()?;
        let visible = query_mask
            .as_ref()
            .map(|mask| compact_boolean_key_rows(mask, tokens, keys.dim(2)))
            .transpose()?
            .flatten();
        let mut rows = Vec::with_capacity(tokens as usize);
        for row in 0..tokens {
            let query = queries.try_index_device((.., .., row..row + 1, ..), stream)?;
            // Match the native decode reduction over visible keys. Padding a
            // short row with masked columns can select a different kernel.
            if let Some(indices) = visible.as_ref().map(|all| &all[row as usize]) {
                if let (Some(&first), Some(&last)) = (indices.first(), indices.last()) {
                    let compact = |input: &Array| {
                        if last - first + 1 == indices.len() as i32 {
                            input.try_index_device((.., .., first..last + 1, ..), stream)
                        } else {
                            take_axis(
                                input,
                                Array::from_slice(indices, &[indices.len() as i32]),
                                2,
                                stream,
                            )
                        }
                    };
                    rows.push(attention_with_softcap(
                        &query,
                        &compact(keys)?,
                        &compact(values)?,
                        scale,
                        None,
                        sinks,
                        softcap,
                        arithmetic,
                        stream,
                    )?);
                    continue;
                }
            }
            let row_mask = query_mask
                .as_ref()
                .map(|mask| mask.try_index_device((.., .., row..row + 1, ..), stream))
                .transpose()?;
            rows.push(attention_with_softcap(
                &query,
                keys,
                values,
                scale,
                row_mask.as_ref().or(mask),
                sinks,
                softcap,
                arithmetic,
                stream,
            )?);
        }
        return concatenate_axis(&rows, 2, stream);
    }
    let arithmetic =
        stream_attention_arithmetic(arithmetic, sinks.is_some(), queries, values, stream)?;
    if arithmetic == AttentionArithmetic::BatchedFloat32 {
        if queries.ndim() == 4
            && keys.ndim() == 4
            && values.ndim() == 4
            && [queries, keys, values]
                .iter()
                .all(|a| a.dtype() == Dtype::Float32)
            && sinks.is_none()
            && softcap.is_none()
            && keys.dim(1) > 0
            && queries.dim(1) % keys.dim(1) == 0
            && keys.dim(2) > 0
            && queries.dim(2) > 0
            && memory_path(
                queries.dim(2) as u64,
                keys.dim(2) as u64,
                AttentionArithmetic::Float32,
                false,
            ) == AttentionMemoryPath::Explicit
            && stream.get_device()?.get_type()? == DeviceType::Cpu
        {
            return batched_f32_attention(queries, keys, values, scale, mask, stream);
        }
        return attention_with_softcap(
            queries,
            keys,
            values,
            scale,
            mask,
            sinks,
            softcap,
            AttentionArithmetic::Float32,
            stream,
        );
    }
    if arithmetic == oi_kit_inference_nn::AttentionArithmetic::Float32 {
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        if sinks.is_none() && softcap.is_none() {
            if let Some(output) = eager_f32::apply(queries, keys, values, scale, mask, stream)? {
                return Ok(output);
            }
        }
        let output_type = Dtype::from_promoting_types(
            Dtype::from_promoting_types(queries.dtype(), keys.dtype()),
            values.dtype(),
        );
        let sinks = sinks
            .map(|value| value.as_dtype(Dtype::Float32, stream))
            .transpose()?;
        return attention_with_softcap(
            &queries.as_dtype(Dtype::Float32, stream)?,
            &keys.as_dtype(Dtype::Float32, stream)?,
            &values.as_dtype(Dtype::Float32, stream)?,
            scale,
            mask,
            sinks.as_ref(),
            softcap,
            // Native SDPA may scale Q before its product. The explicit score
            // mechanism preserves post-product scaling and bounds large QK
            // matrices through its ordinary query/key tiles. F32 inputs make
            // InputScores' intermediate stores F32 throughout.
            oi_kit_inference_nn::AttentionArithmetic::InputScores,
            stream,
        )?
        .as_dtype(output_type, stream);
    }
    if memory_path(0, 0, arithmetic, softcap.is_some()) == AttentionMemoryPath::Fused {
        return fused_attention(
            queries,
            keys,
            values,
            scale,
            mask.map(ScaledDotProductAttentionMask::Array),
            sinks,
            stream,
        );
    }
    if softcap.is_some_and(|cap| !cap.is_finite() || cap <= 0.0) {
        return Err(Exception::custom(
            "attention score cap must be positive and finite",
        ));
    }
    if queries.ndim() != 4
        || keys.ndim() != 4
        || values.ndim() != 4
        || keys.dim(1) <= 0
        || queries.dim(1) <= 0
        || queries.dim(1) % keys.dim(1) != 0
        || queries.dim(0) != keys.dim(0)
        || queries.dim(0) != values.dim(0)
        || keys.dim(1) != values.dim(1)
        || keys.dim(2) != values.dim(2)
        || queries.dim(3) != keys.dim(3)
    {
        return Err(Exception::custom(
            "incompatible soft-capped attention geometry",
        ));
    }
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    if arithmetic == oi_kit_inference_nn::AttentionArithmetic::InputScores
        && mask.is_none()
        && sinks.is_none()
        && softcap.is_none()
    {
        if let Some(output) = unmasked_bf16::apply(queries, keys, values, scale, stream)? {
            return Ok(output);
        }
    }
    if matches!(
        memory_path(
            queries.dim(2) as u64,
            keys.dim(2) as u64,
            arithmetic,
            softcap.is_some()
        ),
        AttentionMemoryPath::QueryTiles | AttentionMemoryPath::KeyTiles
    ) {
        return bounded_input_score_attention(
            queries, keys, values, scale, mask, sinks, softcap, stream,
        );
    }
    let prepared =
        PreparedAttentionKeyValues::new(queries, keys, values, arithmetic, false, stream)?;
    attention_with_prepared_key_values(queries, &prepared, scale, mask, sinks, softcap, stream)
}

fn fused_attention(
    queries: &Array,
    keys: &Array,
    values: &Array,
    scale: f32,
    mask: Option<ScaledDotProductAttentionMask<'_>>,
    sinks: Option<&Array>,
    stream: &Stream,
) -> Result<Array, Exception> {
    let output_dtype = Dtype::from_promoting_types(
        Dtype::from_promoting_types(queries.dtype(), keys.dtype()),
        values.dtype(),
    );
    // Native SDPA requires sink logits to fit the compute dtype. Widen the
    // computation when necessary and preserve the Q/K/V output contract.
    let compute_dtype = sinks.map_or(output_dtype, |sinks| {
        Dtype::from_promoting_types(output_dtype, sinks.dtype())
    });
    // Additive visibility masks do not select attention precision.
    let converted_mask;
    let mask = match mask {
        Some(ScaledDotProductAttentionMask::Array(mask)) if mask.dtype() != Dtype::Bool => {
            converted_mask = mask.as_dtype(compute_dtype, stream)?;
            Some(ScaledDotProductAttentionMask::Array(&converted_mask))
        }
        mask => mask,
    };
    if compute_dtype == output_dtype {
        return safemlx::fast::scaled_dot_product_attention(
            queries, keys, values, scale, mask, sinks, stream,
        );
    }
    safemlx::fast::scaled_dot_product_attention(
        queries.as_dtype(compute_dtype, stream)?,
        keys.as_dtype(compute_dtype, stream)?,
        values.as_dtype(compute_dtype, stream)?,
        scale,
        mask,
        sinks,
        stream,
    )?
    .as_dtype(output_dtype, stream)
}

/// Invocation-local layouts shared by every full-key query tile. Native
/// products that need contiguous rows prepare them once for the invocation.
struct PreparedAttentionKeyValues {
    keys: Array,
    values: Array,
    key_product: Option<super::matrix::PreparedBf16BatchedProduct>,
    value_product: Option<super::matrix::PreparedBf16BatchedProduct>,
    ordered: Option<OrderedAttentionKeyValues>,
    score_dtype: Dtype,
    query_rows: u64,
    score_reduction: super::matrix::BatchedDotReduction,
    value_reduction: super::matrix::BatchedDotReduction,
}

struct OrderedAttentionKeyValues {
    keys: Array,
    transposed_values: Array,
}

impl PreparedAttentionKeyValues {
    fn new(
        queries: &Array,
        keys: &Array,
        values: &Array,
        arithmetic: oi_kit_inference_nn::AttentionArithmetic,
        share_ordered_layouts: bool,
        stream: &Stream,
    ) -> Result<Self, Exception> {
        let score_dtype = if arithmetic == oi_kit_inference_nn::AttentionArithmetic::InputScores {
            queries.dtype()
        } else {
            Dtype::Float32
        };
        // Retain the physical K/V head axis. Native products can consume batch
        // strides directly; collapsing a broadcast head axis would replicate
        // K/V, and an unconditional contiguous conversion copies cache views.
        let keys = keys
            .as_dtype(score_dtype, stream)?
            .swap_axes(-1, -2, stream)?;
        let values = values.clone();
        let ordered = if score_dtype == Dtype::Float32
            && queries.dtype() == Dtype::Float32
            && values.dtype() == Dtype::Float32
            && super::ordered_f32::supported(stream)?
        {
            let mut ordered = OrderedAttentionKeyValues {
                keys: keys.swap_axes(-1, -2, stream)?,
                transposed_values: values.swap_axes(-1, -2, stream)?,
            };
            if share_ordered_layouts && queries.dim(2) > 1 {
                ordered.keys = ordered.keys.contiguous(false, stream)?;
                ordered.transposed_values = ordered.transposed_values.contiguous(false, stream)?;
            }
            Some(ordered)
        } else {
            None
        };
        use super::matrix::BatchedDotReduction;
        use oi_kit_inference_nn::arithmetic::Bf16DotGeometry;

        let score_reduction = BatchedDotReduction::for_scores(Bf16DotGeometry {
            rows: queries.dim(2) as u64,
            width: queries.dim(3) as u64,
            columns: values.dim(2) as u64,
        });
        let value_reduction = BatchedDotReduction::for_native_values(Bf16DotGeometry {
            rows: queries.dim(2) as u64,
            width: values.dim(2) as u64,
            columns: values.dim(3) as u64,
        });
        let key_product = super::matrix::PreparedBf16BatchedProduct::new(
            &keys,
            false,
            score_reduction,
            queries.dim(2),
            stream,
        )?;
        let value_product = super::matrix::PreparedBf16BatchedProduct::new(
            &values,
            true,
            value_reduction,
            queries.dim(2),
            stream,
        )?;
        Ok(Self {
            keys,
            values,
            key_product,
            value_product,
            ordered,
            score_dtype,
            query_rows: queries.dim(2) as u64,
            score_reduction,
            value_reduction,
        })
    }
}

/// Broadcasts each physical RHS head over its contiguous group of query heads
/// without flattening or materializing the broadcast K/V axis.
pub(crate) fn grouped_head_product(
    lhs: &Array,
    rhs: &Array,
    stream: &Stream,
) -> Result<Array, Exception> {
    let heads = lhs.dim(1);
    let kv_heads = rhs.dim(1);
    // A one-position slice can inherit an arbitrary stride along its singleton
    // axis. Expose it as a vector view before matmul checks vector contiguity.
    let vector;
    let rhs = if rhs.dim(3) == 1 || rhs.dim(2) == 1 {
        vector = rhs
            .reshape(&[rhs.dim(0), kv_heads, rhs.dim(2) * rhs.dim(3)], stream)?
            .reshape(rhs.shape(), stream)?;
        &vector
    } else {
        rhs
    };
    if heads == kv_heads {
        return safemlx::ops::matmul(lhs, rhs, stream);
    }
    // Each K/V head is shared by adjacent query heads. Fold those queries
    // into the matrix rows so native matmul never expands the K/V batch.
    let rows = (heads / kv_heads)
        .checked_mul(lhs.dim(2))
        .ok_or_else(|| Exception::custom("grouped attention row count overflows"))?;
    let grouped = lhs.reshape(&[lhs.dim(0), kv_heads, rows, lhs.dim(3)], stream)?;
    safemlx::ops::matmul(&grouped, rhs, stream)?
        .reshape(&[lhs.dim(0), heads, lhs.dim(2), rhs.dim(3)], stream)
}

/// Executes a score product with the same reduction for contiguous and paged keys.
pub(crate) fn input_score_product(
    queries: &Array,
    transposed_keys: &Array,
    prepared: Option<&super::matrix::PreparedBf16BatchedProduct>,
    reduction: super::matrix::BatchedDotReduction,
    stream: &Stream,
) -> Result<Array, Exception> {
    if let Some(product) = prepared {
        if let Some(scores) = product.apply(queries, stream)? {
            return Ok(scores);
        }
    }
    match super::matrix::ordered_bf16_batched_product(queries, transposed_keys, reduction, stream)?
    {
        Some(scores) => Ok(scores),
        None => grouped_head_product(queries, transposed_keys, stream),
    }
}

#[allow(clippy::too_many_arguments)]
fn attention_with_prepared_key_values(
    queries: &Array,
    prepared: &PreparedAttentionKeyValues,
    scale: f32,
    mask: Option<&Array>,
    sinks: Option<&Array>,
    softcap: Option<f32>,
    stream: &Stream,
) -> Result<Array, Exception> {
    let tokens = prepared.values.dim(2);
    let score_dtype = prepared.score_dtype;
    let query = queries.as_dtype(score_dtype, stream)?;
    let scores = if let Some(ordered) = &prepared.ordered {
        if sinks.is_none() && softcap.is_none() {
            if let Some(output) = super::ordered_f32::fused_attention(
                &query,
                &ordered.keys,
                &ordered.transposed_values,
                mask,
                scale,
                prepared.query_rows,
                stream,
            )? {
                return Ok(output);
            }
        }
        super::ordered_f32::attention_product(&query, &ordered.keys, false, 16, stream)?
    } else {
        input_score_product(
            &query,
            &prepared.keys,
            prepared.key_product.as_ref(),
            prepared.score_reduction,
            stream,
        )?
    };
    let probabilities = explicit_probabilities(
        scores,
        score_dtype,
        queries.dtype(),
        tokens,
        scale,
        mask,
        sinks,
        softcap,
        prepared.ordered.is_some(),
        stream,
    )?;
    if let Some(ordered) = &prepared.ordered {
        return super::ordered_f32::attention_product(
            &probabilities,
            &ordered.transposed_values,
            true,
            oi_kit_inference_nn::arithmetic::ordered_f32::attention_value_lanes(prepared.query_rows)
                as i32,
            stream,
        );
    }
    match prepared
        .value_product
        .as_ref()
        .map(|product| product.apply(&probabilities, stream))
        .transpose()?
        .flatten()
    {
        Some(output) => Ok(output),
        None => {
            let ordered = if score_dtype == Dtype::Bfloat16 {
                super::matrix::ordered_bf16_batched_product(
                    &probabilities,
                    &prepared.values,
                    prepared.value_reduction,
                    stream,
                )?
            } else {
                None
            };
            match ordered {
                Some(output) => Ok(output),
                None => grouped_head_product(&probabilities, &prepared.values, stream),
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn explicit_probabilities(
    mut scores: Array,
    score_dtype: Dtype,
    output_dtype: Dtype,
    tokens: i32,
    scale: f32,
    mask: Option<&Array>,
    sinks: Option<&Array>,
    softcap: Option<f32>,
    ordered_f32: bool,
    stream: &Stream,
) -> Result<Array, Exception> {
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    if score_dtype == Dtype::Bfloat16
        && output_dtype == Dtype::Bfloat16
        && sinks.is_none()
        && softcap.is_none()
    {
        if let Some(probabilities) = score_softmax::apply(&scores, scale, mask, stream)? {
            return Ok(probabilities);
        }
    }

    let batch = scores.dim(0);
    let heads = scores.dim(1);
    let queries = scores.dim(2);
    scores = scores
        .as_dtype(Dtype::Float32, stream)?
        .multiply(Array::from_f32(scale), stream)?
        .as_dtype(score_dtype, stream)?;
    if let Some(cap) = softcap {
        scores = safemlx::ops::tanh(
            &scores.multiply(Array::from_f32(cap.recip()), stream)?,
            stream,
        )?
        .multiply(Array::from_f32(cap), stream)?
        .as_dtype(score_dtype, stream)?;
    }
    if let Some(mask) = mask {
        scores = if mask.dtype() == safemlx::Dtype::Bool {
            safemlx::ops::r#where(mask, &scores, Array::from_f32(f32::NEG_INFINITY), stream)?
        } else {
            scores
                .add(mask.as_dtype(score_dtype, stream)?, stream)?
                .as_dtype(score_dtype, stream)?
        };
    }
    if let Some(sinks) = sinks {
        let sinks = safemlx::ops::broadcast_to(
            &sinks
                .as_dtype(score_dtype, stream)?
                .reshape(&[1, heads, 1, 1], stream)?,
            &[batch, heads, queries, 1],
            stream,
        )?;
        scores = concatenate_axis(&[&scores, &sinks], -1, stream)?;
    }
    let scores = scores.as_dtype(Dtype::Float32, stream)?;
    let probabilities = if ordered_f32 {
        super::ordered_f32::softmax(&scores, stream)?
    } else {
        match super::arithmetic::softmax_last(&scores, score_dtype == Dtype::Bfloat16, stream)? {
            Some(value) => value,
            None => safemlx::ops::softmax_axis(&scores, -1, true, stream)?,
        }
    };
    probabilities
        .try_index_device((.., .., .., ..tokens), stream)?
        .as_dtype(output_dtype, stream)
}

/// Explicit rounding need not materialize the complete Q-by-K score matrix.
/// Complete key rows use the ordinary softmax and product reduction when they
/// fit the score budget. Larger rows use the same bounded sweeps as paged
/// storage, with bounded views and caller-provided (possibly noncausal) masks.
#[allow(clippy::too_many_arguments)]
fn bounded_input_score_attention(
    queries: &Array,
    keys: &Array,
    values: &Array,
    scale: f32,
    mask: Option<&Array>,
    sinks: Option<&Array>,
    softcap: Option<f32>,
    stream: &Stream,
) -> Result<Array, Exception> {
    input_score_attention_with_tile_batches(
        queries,
        keys,
        values,
        scale,
        mask,
        sinks,
        softcap,
        INPUT_SCORE_LIVE_TILE_BATCH,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
fn input_score_attention_with_tile_batches(
    queries: &Array,
    keys: &Array,
    values: &Array,
    scale: f32,
    mask: Option<&Array>,
    sinks: Option<&Array>,
    softcap: Option<f32>,
    live_tile_batch: usize,
    stream: &Stream,
) -> Result<Array, Exception> {
    debug_assert!(live_tile_batch > 0);
    let mask = mask
        .map(|mask| {
            broadcast_to(
                mask,
                &[queries.dim(0), queries.dim(1), queries.dim(2), keys.dim(2)],
                stream,
            )
        })
        .transpose()?;
    if keys.dim(2) as u64 > INPUT_SCORE_TILE_ELEMENTS {
        return key_tiled_input_score_attention(
            queries,
            keys,
            values,
            scale,
            mask.as_ref(),
            sinks,
            softcap,
            stream,
        );
    }
    let prepared = PreparedAttentionKeyValues::new(
        queries,
        keys,
        values,
        oi_kit_inference_nn::AttentionArithmetic::InputScores,
        true,
        stream,
    )?;
    let mut outputs = Vec::new();
    use oi_kit_inference_core::attention::QueryTileMode;
    let positions = keys.dim(2) as u64;
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    let mode = if stream.get_device()?.get_type()? == safemlx::DeviceType::Gpu {
        let compatible_bf16 = sinks.is_none()
            && softcap.is_none()
            && mask.as_ref().is_none_or(|value| {
                matches!(
                    value.dtype(),
                    Dtype::Bool | Dtype::Bfloat16 | Dtype::Float32
                )
            })
            && [queries, keys, values]
                .iter()
                .all(|value| value.dtype() == Dtype::Bfloat16);
        METAL_QUERY_TILES.mode(positions, prepared.ordered.is_some(), compatible_bf16)
    } else {
        QueryTileMode::Ordinary
    };
    #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
    let mode = QueryTileMode::Ordinary;
    let (query_step, live_tile_batch) =
        mode.geometry(INPUT_SCORE_WORKSPACE, positions, live_tile_batch as u64);
    let query_step = query_step as i32;
    let live_tile_batch = live_tile_batch as usize;
    let tile_count = (queries.dim(2) as usize).div_ceil(query_step as usize);
    let evaluate_batches = tile_count > live_tile_batch;
    let mut completed_tiles = 0;
    for start in (0..queries.dim(2)).step_by(query_step as usize) {
        let end = (start + query_step).min(queries.dim(2));
        let query = queries.try_index_device((.., .., start..end, ..), stream)?;
        let mask = mask
            .as_ref()
            .map(|mask| mask.try_index_device((.., .., start..end, ..), stream))
            .transpose()?;
        outputs.push(attention_with_prepared_key_values(
            &query,
            &prepared,
            scale,
            mask.as_ref(),
            sinks,
            softcap,
            stream,
        )?);
        if evaluate_batches
            && (outputs.len() - completed_tiles == live_tile_batch || end == queries.dim(2))
        {
            // Complete and detach tile-local temporaries before constructing
            // the next group. Keep finished outputs for concatenation.
            safemlx::transforms::eval(&outputs[completed_tiles..])?;
            completed_tiles = outputs.len();
        }
    }
    concatenate_axis(&outputs, 2, stream)
}

#[allow(clippy::too_many_arguments)]
fn key_tiled_input_score_attention(
    queries: &Array,
    keys: &Array,
    values: &Array,
    scale: f32,
    mask: Option<&Array>,
    sinks: Option<&Array>,
    softcap: Option<f32>,
    stream: &Stream,
) -> Result<Array, Exception> {
    use crate::backend::runtime::cache::kv::{
        BlockwiseAttentionAccumulator, KeyValueAttentionBlock,
    };
    let device = Some(stream.get_device()?.get_type()?);
    let float32 = queries.dtype() == Dtype::Float32;
    let query_tile = input_score_key_query_tile(
        queries.dim(0) as u64,
        queries.dim(2) as u64,
        float32,
        device,
    );
    let decode_key_tiles = input_score_key_tile_batch(queries.dim(2) as u64, float32, device);
    let positions = keys.dim(2);
    let mut outputs = Vec::new();
    for start in (0..queries.dim(2)).step_by(query_tile) {
        let end = start.saturating_add(query_tile as i32).min(queries.dim(2));
        let rows = end - start;
        let mut query = queries.try_index_device((.., .., start..end, ..), stream)?;
        let mut mask = mask
            .map(|mask| mask.try_index_device((.., .., start..end, ..), stream))
            .transpose()?;
        if rows > 1 {
            // The batch axis lets both products retain their single matrix
            // row and its reduction, while sharing broadcast K/V views.
            query = query.swap_axes(0, 2, stream)?;
            mask = mask.map(|mask| mask.swap_axes(0, 2, stream)).transpose()?;
        }
        let key_tiles = if query_tile > 1 {
            input_score_batched_key_tile_group(rows as usize)
        } else {
            decode_key_tiles
        };
        let key_group_positions = (INPUT_SCORE_KEY_TILE_POSITIONS * key_tiles) as i32;
        let mut accumulator = BlockwiseAttentionAccumulator::new(
            &query,
            scale,
            mask.as_ref(),
            0,
            None,
            0,
            sinks,
            i64::from(positions),
            stream,
        )?;
        accumulator.set_arithmetic(
            oi_kit_inference_nn::AttentionArithmetic::InputScores,
            stream,
        )?;
        accumulator.set_softcap(softcap)?;
        accumulator.use_explicit_mask_only()?;
        for pass in 0..accumulator.scan().passes() {
            if pass > 0 {
                accumulator.begin_pass(pass, stream)?;
            }
            for key_start in (0..positions).step_by(INPUT_SCORE_KEY_TILE_POSITIONS) {
                let key_end = key_start
                    .saturating_add(INPUT_SCORE_KEY_TILE_POSITIONS as i32)
                    .min(positions);
                let extent = key_end - key_start;
                let mut keys = keys.try_index_device((.., .., key_start..key_end, ..), stream)?;
                let mut values =
                    values.try_index_device((.., .., key_start..key_end, ..), stream)?;
                if rows > 1 {
                    keys = broadcast_to(&keys, &[rows, keys.dim(1), extent, keys.dim(3)], stream)?;
                    values = broadcast_to(
                        &values,
                        &[rows, values.dim(1), extent, values.dim(3)],
                        stream,
                    )?;
                }
                let block = KeyValueAttentionBlock::unleased(
                    i64::from(key_start),
                    i64::from(key_end),
                    keys,
                    values,
                );
                let complete_group = key_end % key_group_positions == 0 || key_end == positions;
                accumulator.accumulate_contiguous(&block, complete_group, stream)?;
            }
        }
        let output = accumulator.finish(stream)?;
        outputs.push(if rows > 1 {
            output.swap_axes(0, 2, stream)?
        } else {
            output
        });
    }
    concatenate_axis(&outputs, 2, stream)
}
