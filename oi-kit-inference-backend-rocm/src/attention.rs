//! Scaled dot-product attention and causal masks on the device.
//!
//! For queries `[b, h, s, d]` and keys and values `[b, hk, t, d]` the query
//! rows of each key/value head's group are viewed as one `[h / hk * s, d]`
//! matrix (copied first when the query layout cannot express that view), so
//! grouped-query keys and values are never expanded and each product is one
//! strided batch. Launches per call: the score product (scale folded into
//! the GEMM), the softmax and the value product; a mask, sinks, softcap or
//! dtype conversion add their own. Masks are skipped for single-row causal
//! attention, whose row sees every key.
//!
//! One query position per sequence (decode) of F32, F16 or BF16 runs as
//! one or three launches of `saferocm`'s decode attention, reading the keys
//! and values through their strides, with the same rounding points as the
//! composed path in the work dtype (see `Array::decode_attention`): the
//! scores, softcap, mask and probabilities are rounded where the composed
//! path rounds them, and only the summation orders differ, so the results
//! are in the same accumulating class. A sliding window becomes the first
//! visible key; masks of other dtypes and sinks of other dtypes or shapes
//! take the composed path.
//!
//! Several causal query rows of F16 or BF16 (a causal mask, a mask built by
//! [`causal_mask`] for exactly these rows and keys, or a sliding window
//! without a mask) run as one launch of `saferocm`'s prompt attention,
//! which gives every row the decode kernel's result over the keys that row
//! sees, so a position's attention has the same bits in a prompt of any
//! length and as a one-token step. F32 and other masks take the composed
//! path.
//!
//! Arithmetic: `Float32` widens queries, keys and values to F32 and rounds
//! only the result. `Fused` and `InputScores` keep the input dtype: for F16
//! and BF16 the products accumulate in F32 and round scores and
//! probabilities to the input dtype once (softmax in F32), which the fused
//! policy permits and which avoids widening the key/value history per call.

use oi_kit_inference_nn::{
    operation_geometry::CausalMaskGeometry, AttentionArithmetic, AttentionMask, Error, Index,
    Tensor,
};
use saferocm::{
    array::{DecodeAttentionParams, PromptAttentionParams, ReduceOrder},
    Array, BinaryOp, DType, Scalar,
};

use crate::{
    error::invalid,
    tensor::{native, wrap},
    RocmContext, RocmTensor,
};

/// Live-buffer bounds of [`attention_with_window`] for memory forecasts, in
/// the portable input-score model; queries are never tiled. Per score
/// element: the composed path holds at most six score-sized F32 arrays at
/// once (the softcap chain) and four bytes of Bool visibility. Per call, in
/// units of queries or keys widened to F32 across all query heads: the
/// composed path's F32 keys, values and queries, the grouped query copy and
/// the F32 value product. The fused kernels, which use none of these
/// copies, keep their F32 scratch within the same total. Attention over
/// paged caches (the gathered decode context and blockwise scans) is a
/// separate mechanism these bounds do not describe.
pub(crate) const INPUT_SCORE_WORKSPACE:
    oi_kit_inference_core::attention::InputScoreAttentionMechanism =
    oi_kit_inference_core::attention::InputScoreAttentionMechanism {
        // Prompt tiles pad at most one axis: when heads are tiled each
        // tile has one position, otherwise all heads fit. Two F32 slots
        // per score cover that padding. Decode has one score per key plus
        // one partial vector per chunk. Split (more than one chunk) also
        // uses a maximum per >=32-key tile, a sum per chunk, two statistics
        // per row and one counter per KV head. The second score slot and
        // two partition slots together bound those scalars.
        // Forecasts charge this bound for `Fused` arithmetic without a
        // softcap also where F32 rows take the composed path. There, at
        // most two score-sized F32 arrays are live at once: the scores and
        // the masked scores (a causal mask is written in place), which the
        // probabilities then replace in place; with sinks, the masked and
        // the joined scores, the joined scores then replaced by their
        // probabilities.
        fused: Some(oi_kit_inference_core::attention::FusedAttentionWorkspace {
            score_bytes: 8,
            keys_per_partition: std::num::NonZeroU32::new(saferocm::array::KEY_CHUNK as u32)
                .unwrap(),
            partition_bytes: 8,
            value_element_bytes: 4,
        }),
        score_tile_elements: u64::MAX,
        max_query_rows: u64::MAX,
        key_value_copies: 5,
        score_bytes: 28,
        full_key_tiles: None,
    };

/// Score modifications applied in order: softcap, mask, extra visibility,
/// sinks.
pub(crate) struct ScoreAdjustments<'a> {
    pub mask: AttentionMask<'a, RocmTensor>,
    pub sinks: Option<&'a RocmTensor>,
    pub softcap: Option<f32>,
}

/// A Bool `[sequence, keys]` mask: query row `i` at absolute position
/// `offset + i` sees key `j` when `j <= offset + i` and, with a window, when
/// `offset + i - j <= window`.
pub(crate) fn causal_visibility(
    geometry: CausalMaskGeometry,
    window: Option<i32>,
    context: &RocmContext,
) -> Result<Array, Error> {
    let stream = context.stream();
    let fail = native(context, "causal mask");
    let rows = geometry.sequence() as usize;
    let keys = geometry.keys() as usize;
    let query = Array::arange(stream, DType::I32, i64::from(geometry.offset()), 1, rows)
        .and_then(|query| query.reshape(&[rows, 1]))
        .map_err(&fail)?;
    let key = Array::arange(stream, DType::I32, 0, 1, keys)
        .and_then(|key| key.reshape(&[1, keys]))
        .map_err(&fail)?;
    let visible = query.binary(stream, BinaryOp::Ge, &key).map_err(&fail)?;
    match window {
        Some(distance) => query
            .binary_scalar(stream, BinaryOp::Sub, Scalar::I64(i64::from(distance)))
            .and_then(|earliest| key.binary(stream, BinaryOp::Ge, &earliest))
            .and_then(|recent| visible.binary(stream, BinaryOp::And, &recent))
            .map_err(&fail),
        None => Ok(visible),
    }
}

/// The geometry a mask built by [`causal_mask`] holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CausalTag {
    pub sequence: i32,
    pub offset: i32,
    /// Inclusive backward distance, as `causal_mask`'s `window`.
    pub max_past: Option<i32>,
}

pub(crate) fn causal_mask(
    sequence: i32,
    offset: i32,
    window: Option<i32>,
    context: &RocmContext,
) -> Result<RocmTensor, Error> {
    let geometry = CausalMaskGeometry::new(sequence, offset, window)?;
    let mask = RocmTensor::from_array(causal_visibility(geometry, window, context)?)?;
    Ok(mask.with_causal(CausalTag {
        sequence,
        offset,
        max_past: window,
    }))
}

/// `scores` where `visible`, `-inf` elsewhere.
fn hide(scores: &Array, visible: &Array, context: &RocmContext) -> Result<Array, Error> {
    let stream = context.stream();
    let fail = native(context, "attention mask");
    let hidden =
        Array::full(stream, scores.dtype(), &[], Scalar::from(f64::NEG_INFINITY)).map_err(&fail)?;
    visible
        .broadcast_to(scores.shape())
        .and_then(|visible| visible.where_select(stream, scores, &hidden))
        .map_err(&fail)
}

/// [`hide`] for causal `[b, h, s, t]` scores, whose row `i` sees key `j` when
/// `j <= t - s + i`, written in place: only the last `s` columns can be
/// hidden from a row, so `-inf` is written into that block where the `[s, s]`
/// `diagonal` visibility is false and every other element keeps its bits.
fn hide_causal(scores: &mut Array, diagonal: &Array, context: &RocmContext) -> Result<(), Error> {
    let stream = context.stream();
    let fail = native(context, "attention mask");
    let (rows, keys) = (scores.shape()[2], scores.shape()[3]);
    let hidden =
        Array::full(stream, scores.dtype(), &[], Scalar::from(f64::NEG_INFINITY)).map_err(&fail)?;
    let kept = scores.narrow(3, keys - rows, rows).map_err(&fail)?;
    let mut block = kept.clone();
    diagonal
        .where_into(stream, &kept, &hidden, &mut block)
        .map_err(&fail)?;
    Ok(())
}

/// The softmax of `scores` over the key axis, written over `scores`: the
/// launches of [`Array::softmax`] with the output in place, where the element
/// pass reads and writes each element in one thread.
fn normalized(scores: Array, stream: &saferocm::Stream) -> saferocm::Result<Array> {
    let mut probabilities = scores.clone();
    scores.softmax_into(stream, 3, false, ReduceOrder::Auto, &mut probabilities)?;
    Ok(probabilities)
}

/// The decode attention kernel's mask and sinks for this call, if it is in
/// the kernel's class: one query row, F32, F16 or BF16, a Bool, U8 or
/// F32/F16/BF16 mask and F32/F16/BF16 sinks matching the heads.
#[allow(clippy::type_complexity)]
fn decode_class<'a>(
    query_len: i32,
    heads: i32,
    dtype: DType,
    adjustments: &ScoreAdjustments<'a>,
) -> Option<(Option<&'a Array>, Option<&'a Array>)> {
    let float = |dtype: DType| matches!(dtype, DType::F32 | DType::F16 | DType::BF16);
    if query_len != 1 || !float(dtype) {
        return None;
    }
    let mask = match adjustments.mask {
        AttentionMask::None | AttentionMask::Causal => None,
        AttentionMask::Tensor(mask) => {
            let dtype = mask.dtype();
            if !(float(dtype) || matches!(dtype, DType::Bool | DType::U8)) {
                return None;
            }
            Some(mask.array())
        }
    };
    let sinks = match adjustments.sinks {
        None => None,
        Some(sinks) => {
            if !float(sinks.dtype()) || sinks.shape() != [heads] {
                return None;
            }
            Some(sinks.array())
        }
    };
    Some((mask, sinks))
}

/// The prompt attention kernel's window and sinks for this call, if it is
/// in the kernel's class: several F16 or BF16 query rows that see every key
/// up to their own position (a causal mask, or a mask built by
/// `causal_mask` for exactly these rows and keys, or no mask with a
/// sliding window) and F32/F16/BF16 sinks matching the heads. F32 keeps
/// the composed path.
fn prompt_class<'a>(
    (query_len, key_len, heads): (i32, i32, i32),
    dtype: DType,
    adjustments: &ScoreAdjustments<'a>,
    window: Option<i32>,
) -> Option<(Option<usize>, Option<&'a Array>)> {
    if query_len <= 1 || query_len > key_len || !matches!(dtype, DType::F16 | DType::BF16) {
        return None;
    }
    let causal = match adjustments.mask {
        AttentionMask::Causal => true,
        AttentionMask::None => window.is_some(),
        AttentionMask::Tensor(mask) => mask.causal().is_some_and(|tag| {
            tag == CausalTag {
                sequence: query_len,
                offset: key_len - query_len,
                max_past: None,
            }
        }),
    };
    if !causal || window.is_some_and(|window| window <= 0) {
        return None;
    }
    let sinks = match adjustments.sinks {
        None => None,
        Some(sinks) => {
            if !matches!(sinks.dtype(), DType::F32 | DType::F16 | DType::BF16)
                || sinks.shape() != [heads]
            {
                return None;
            }
            Some(sinks.array())
        }
    };
    Some((window.map(|window| window as usize), sinks))
}

/// Attention over `[b, h, s, d]` queries, returning `[b, h, s, dv]` in the
/// query dtype. A `window` hides keys more than `window - 1` positions
/// before each query row's own position (`key_len - query_len + i`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_with_window(
    queries: &RocmTensor,
    keys: &RocmTensor,
    values: &RocmTensor,
    scale: f32,
    adjustments: ScoreAdjustments<'_>,
    window: Option<i32>,
    arithmetic: AttentionArithmetic,
    context: &RocmContext,
) -> Result<RocmTensor, Error> {
    let (&[batch, heads, query_len, width], &[key_batch, key_heads, key_len, key_width]) =
        (queries.shape(), keys.shape())
    else {
        return Err(invalid("attention requires rank-four queries and keys"));
    };
    let &[value_batch, value_heads, value_len, value_width] = values.shape() else {
        return Err(invalid("attention requires rank-four values"));
    };
    if batch != key_batch
        || batch != value_batch
        || key_heads != value_heads
        || key_len != value_len
        || width != key_width
        || key_len == 0
        || key_heads <= 0
        || heads % key_heads != 0
        || !scale.is_finite()
    {
        return Err(invalid(
            "invalid scaled dot-product attention geometry or scale",
        ));
    }
    let dtype = queries.dtype();
    if !dtype.is_float() || keys.dtype() != dtype || values.dtype() != dtype {
        return Err(invalid(
            "attention requires matching floating tensor dtypes",
        ));
    }
    let work = if arithmetic.uses_float32() {
        DType::F32
    } else {
        dtype
    };
    let stream = context.stream();
    let fail = native(context, "attention");
    if let Some((mask, sinks)) = decode_class(query_len, heads, dtype, &adjustments) {
        let first_visible = window.map_or(0, |window| (key_len - window).max(0) as usize);
        let (output, form) = queries
            .array()
            .decode_attention(
                stream,
                keys.array(),
                values.array(),
                &DecodeAttentionParams {
                    scale,
                    softcap: adjustments.softcap,
                    mask,
                    first_visible,
                    sinks,
                    work,
                },
            )
            .map_err(&fail)?;
        record_decode_form(form);
        return RocmTensor::from_array(output);
    }
    if let Some((window, sinks)) =
        prompt_class((query_len, key_len, heads), dtype, &adjustments, window)
    {
        let output = queries
            .array()
            .prompt_attention(
                stream,
                keys.array(),
                values.array(),
                &PromptAttentionParams {
                    scale,
                    softcap: adjustments.softcap,
                    window,
                    sinks,
                    work,
                },
            )
            .map_err(&fail)?;
        oi_kit_inference_core::performance::implementation("rocm.prompt_attention");
        return RocmTensor::from_array(output);
    }
    oi_kit_inference_core::performance::implementation("rocm.composed_attention");
    let visibility = window
        .map(|window| {
            causal_visibility(
                CausalMaskGeometry::new(query_len, key_len - query_len, Some(window - 1))?,
                Some(window - 1),
                context,
            )
        })
        .transpose()?;
    let group = heads / key_heads;
    let dims = |values: &[i32]| -> Vec<usize> { values.iter().map(|&v| v as usize).collect() };
    // The query rows of one key/value head form one matrix, so each
    // product is a single strided batch over `b * hk`.
    let q = queries
        .cast_dtype(work, context)?
        .reshape(&[batch, key_heads, group * query_len, width], context)?;
    let k = keys.cast_dtype(work, context)?;
    let v = values.cast_dtype(work, context)?;
    let key_t = k.array().transpose(2, 3).map_err(&fail)?;
    let score_shape = dims(&[batch, key_heads, group * query_len, key_len]);
    let flat = dims(&[batch, heads, query_len, key_len]);
    // Only the reshaped view may own the product: a second handle would keep
    // the unmasked scores alive beside the masked scores and the
    // probabilities, one score-sized buffer more than the bound allows.
    let mut scores = {
        let mut product = Array::empty_on(context.stream(), work, &score_shape).map_err(&fail)?;
        context
            .gemm()
            .array_matmul_into(stream, q.array(), &key_t, &mut product, scale, 0.0)
            .map_err(&fail)?;
        product.reshape(&flat).map_err(&fail)?
    };
    if let Some(cap) = adjustments.softcap {
        let wide = RocmTensor::from_array(scores.clone())?.cast_dtype(DType::F32, context)?;
        let capped =
            oi_kit_inference_nn::arithmetic::softcap_attention_scores(&wide, cap, context)?;
        scores = capped.cast_dtype(work, context)?.array().clone();
    }
    let causal_tag = CausalTag {
        sequence: query_len,
        offset: key_len - query_len,
        max_past: None,
    };
    match adjustments.mask {
        AttentionMask::None => {}
        AttentionMask::Tensor(mask) if query_len > 1 && mask.causal() == Some(causal_tag) => {
            let array = mask.array();
            let axis = array.shape().len() - 1;
            let diagonal = array
                .narrow(axis, causal_tag.offset as usize, query_len as usize)
                .map_err(&fail)?;
            hide_causal(&mut scores, &diagonal, context)?;
        }
        AttentionMask::Tensor(mask) if matches!(mask.dtype(), DType::Bool | DType::U8) => {
            let visible = match mask.dtype() {
                DType::Bool => mask.array().clone(),
                _ => mask
                    .array()
                    .binary_scalar(stream, BinaryOp::Ne, Scalar::I64(0))
                    .map_err(&fail)?,
            };
            scores = hide(&scores, &visible, context)?;
        }
        AttentionMask::Tensor(mask) => {
            let additive = mask.cast_dtype(work, context)?;
            scores = additive
                .array()
                .broadcast_to(&flat)
                .and_then(|mask| scores.binary(stream, BinaryOp::Add, &mask))
                .map_err(&fail)?;
        }
        AttentionMask::Causal => {
            if query_len > key_len {
                return Err(invalid("causal attention has more queries than keys"));
            }
            if query_len > 1 {
                let geometry = CausalMaskGeometry::new(query_len, 0, None)?;
                let diagonal = causal_visibility(geometry, None, context)?;
                hide_causal(&mut scores, &diagonal, context)?;
            }
        }
    }
    if let Some(visible) = &visibility {
        scores = hide(&scores, visible, context)?;
    }
    let probabilities = match adjustments.sinks {
        Some(sinks) => {
            if sinks.shape() != [heads] {
                return Err(invalid("attention sinks must match heads"));
            }
            let sink = sinks
                .cast_dtype(work, context)?
                .array()
                .reshape(&[1, heads as usize, 1, 1])
                .and_then(|sink| sink.broadcast_to(&dims(&[batch, heads, query_len, 1])))
                .map_err(&fail)?;
            let joined = Array::concatenate(stream, &[&scores, &sink], 3).map_err(&fail)?;
            // The joined scores replace the masked scores, which would
            // otherwise stay live beside the joined scores and their
            // probabilities.
            drop(scores);
            normalized(joined, stream)
                .and_then(|probabilities| probabilities.narrow(3, 0, key_len as usize))
                .map_err(&fail)?
        }
        None => normalized(scores, stream).map_err(&fail)?,
    };
    let probabilities = probabilities
        .reshape(&score_shape)
        .or_else(|_| {
            probabilities
                .contiguous(stream)
                .and_then(|p| p.reshape(&score_shape))
        })
        .map_err(&fail)?;
    let output = wrap(
        context
            .gemm()
            .array_matmul(stream, &probabilities, v.array())
            .map(|(product, _)| product),
        context,
        "attention",
    )?
    .reshape(&[batch, heads, query_len, value_width], context)?;
    output.cast_dtype(dtype, context)
}

pub(crate) fn attention(
    queries: &RocmTensor,
    keys: &RocmTensor,
    values: &RocmTensor,
    scale: f32,
    adjustments: ScoreAdjustments<'_>,
    arithmetic: AttentionArithmetic,
    context: &RocmContext,
) -> Result<RocmTensor, Error> {
    attention_with_window(
        queries,
        keys,
        values,
        scale,
        adjustments,
        None,
        arithmetic,
        context,
    )
}

/// Causal sliding-window attention for a prefill: query row `i` sees the
/// `window` most recent keys up to its own position, `t - s + i`. Returns
/// `[b, s, h * dv]`.
pub(crate) fn sliding_window(
    request: oi_kit_inference_nn::AttentionRequest<'_, RocmTensor>,
    window: i32,
    position_offset: i32,
    context: &RocmContext,
) -> Result<RocmTensor, Error> {
    request.validate()?;
    let oi_kit_inference_nn::AttentionRequest {
        queries,
        keys,
        values,
        scale,
        mask,
        sinks,
        softcap,
        arithmetic,
    } = request;
    let [batch, _, query_len, _] = *queries.shape() else {
        return Err(invalid("sliding attention requires rank-four queries"));
    };
    let key_len = keys.dim(2);
    let geometry = CausalMaskGeometry::new(query_len, position_offset, window.checked_sub(1))?;
    if window <= 0 || key_len < query_len || geometry.keys() < key_len {
        return Err(invalid("invalid sliding attention geometry"));
    }
    let output = attention_with_window(
        &queries,
        &keys,
        &values,
        scale,
        ScoreAdjustments {
            mask: mask.map_or(AttentionMask::None, AttentionMask::Tensor),
            sinks,
            softcap,
        },
        Some(window),
        arithmetic,
        context,
    )?;
    output
        .transpose_axes(&[0, 2, 1, 3], context)?
        .reshape(&[batch, query_len, -1], context)
}

/// Unmasked attention over contiguous segments of `[tokens, heads, d]`
/// inputs.
pub(crate) fn segmented(
    input: oi_kit_inference_nn::SegmentedAttentionInput<'_, RocmTensor>,
    context: &RocmContext,
) -> Result<RocmTensor, Error> {
    input.validate()?;
    let mut offset = 0;
    let mut outputs = Vec::with_capacity(input.segment_lengths.len());
    for &length in input.segment_lengths {
        let segment = |tensor: &RocmTensor| -> Result<RocmTensor, Error> {
            tensor
                .index(&[Index::Range(offset, offset + length)], context)?
                .swap_axes(0, 1, context)?
                .expand_dims(0, context)
        };
        let result = attention(
            &segment(input.queries)?,
            &segment(input.keys)?,
            &segment(input.values)?,
            input.scale,
            ScoreAdjustments {
                mask: AttentionMask::None,
                sinks: None,
                softcap: None,
            },
            AttentionArithmetic::Fused,
            context,
        )?;
        outputs.push(
            result
                .squeeze_axes(&[0], context)?
                .swap_axes(0, 1, context)?,
        );
        offset += length;
    }
    RocmTensor::concatenate(&outputs, 0, context)
}

pub(crate) fn record_decode_form(form: saferocm::array::AttentionForm) {
    use saferocm::array::AttentionForm;
    oi_kit_inference_core::performance::implementation(match form {
        AttentionForm::Rows => "rocm.decode_rows",
        AttentionForm::Split => "rocm.decode_split",
    });
}
