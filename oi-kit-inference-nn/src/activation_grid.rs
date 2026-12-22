//! Round floating activations on a reduced precision grid, retaining the input dtype.
use crate::{Error, Tensor, TensorElementType};
use half::f16;

/// Grouping and scale inputs for quantize/dequantize operations.
/// All arithmetic is F32 except for the explicit scale and offset conversions.
/// Integer and floating codes round to nearest with ties to even.
#[derive(Debug, Clone, Copy)]
pub enum ActivationGrid<'a, T> {
    /// Signed [-127,127] with one FP16 scale per row. Optional peaks are
    /// absolute maxima from all feature ranks, shaped [..., ranks].
    SymmetricInt8 {
        /// All-gathered peaks, or None for a complete row.
        peaks: Option<&'a T>,
    },
    /// Four-bit unsigned codes with FP16 scale and fractional offset in
    /// groups of 32. Reconstruct as (code + offset) * scale.
    Fractional4,
    /// Blocks of 16 E2M1 values with E4M3FN block scales and a calibrated
    /// positive scalar multiplier shared across the tensor.
    NvFp4(&'a T),
}

impl<T: Tensor> ActivationGrid<'_, T> {
    /// Check geometry and report the group width along the final axis.
    pub fn group_width(&self, x: &T) -> Result<i32, Error> {
        let (&width, prefix) = x
            .shape()
            .split_last()
            .ok_or_else(|| Error::backend("missing activation axis"))?;
        let group = match self {
            Self::SymmetricInt8 { peaks } => {
                if let Some(peaks) = peaks {
                    if !matches!(peaks.shape().split_last(), Some((&n, shape)) if n > 0 && shape == prefix)
                    {
                        return Err(Error::backend("invalid rank-local activation peaks"));
                    }
                }
                width
            }
            Self::Fractional4 => 32,
            Self::NvFp4(global) => {
                if !matches!(global.shape(), [] | [1]) {
                    return Err(Error::backend("expected scalar activation scale"));
                }
                16
            }
        };
        if width <= 0 || width % group != 0 {
            return Err(Error::backend("partial activation group"));
        }
        Ok(group)
    }
}

fn maximum(row: &[f32]) -> f32 {
    row.iter().fold(0f32, |a, x| a.max(x.abs()))
}
fn scale16(x: f32) -> f32 {
    f16::from_f32(x.max(f16::from_bits(1).to_f32())).to_f32()
}

fn fractional_parameters(row: &[f32]) -> (f32, f32) {
    let lo = row.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let span = if hi > lo { hi - lo } else { hi.abs() };
    let scale = scale16(span / 15.);
    let offset = f16::from_f32(lo / scale).to_f32();
    (scale, offset)
}

/// Packs a host group into the fractional cache layout. Byte j stores
/// channels j and j + 16 in its low and high nibbles, followed by the
/// little-endian binary16 scale and offset for the whole group.
pub fn pack_fractional4_group(row: &[f32; 32]) -> [u8; 20] {
    let (scale, offset) = fractional_parameters(row);
    let code = |x: f32| (x / scale - offset).round_ties_even().clamp(0., 15.) as u8;
    let mut group = [0; 20];
    for j in 0..16 {
        group[j] = code(row[j]) | (code(row[j + 16]) << 4);
    }
    group[16..18].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
    group[18..].copy_from_slice(&f16::from_f32(offset).to_le_bytes());
    group
}

/// Decodes one stored fractional cache group in channel order.
pub fn unpack_fractional4_group(group: &[u8; 20]) -> [f32; 32] {
    let scale = f16::from_le_bytes([group[16], group[17]]).to_f32();
    let offset = f16::from_le_bytes([group[18], group[19]]).to_f32();
    std::array::from_fn(|j| {
        let code = (group[j % 16] >> (4 * (j / 16))) & 15;
        (f32::from(code) + offset) * scale
    })
}

pub(crate) fn peaks<T: Tensor>(x: &T, ctx: &T::Context) -> Result<T, Error> {
    let width = ActivationGrid::SymmetricInt8 { peaks: None }.group_width(x)?;
    let mut shape = x.shape().to_vec();
    *shape.last_mut().expect("checked final axis") = 1;
    let values = x.cast_float(TensorElementType::F32, ctx)?.to_f32_vec(ctx)?;
    let peaks = values
        .chunks_exact(width as usize)
        .map(maximum)
        .collect::<Vec<_>>();
    T::from_f32_slice(&peaks, &shape, ctx)
}

pub(crate) fn round<T: Tensor>(
    x: &T,
    grid: ActivationGrid<'_, T>,
    ctx: &T::Context,
) -> Result<T, Error> {
    let dtype = x
        .element_type()
        .ok_or_else(|| Error::backend("missing activation dtype"))?;
    let width = grid.group_width(x)? as usize;
    let mut values = x.cast_float(TensorElementType::F32, ctx)?.to_f32_vec(ctx)?;
    let groups = values.chunks_exact_mut(width);
    match grid {
        ActivationGrid::SymmetricInt8 { peaks } => {
            let peaks = peaks
                .map(|p| {
                    let n = *p.shape().last().expect("checked peak axis") as usize;
                    Ok::<_, Error>((p.to_f32_vec(ctx)?, n))
                })
                .transpose()?;
            for (i, row) in groups.enumerate() {
                let peak = match &peaks {
                    Some((p, n)) => maximum(&p[i * n..(i + 1) * n]),
                    None => maximum(row),
                };
                let scale = scale16(peak / 127.);
                for v in row {
                    *v = (*v / scale).round_ties_even().clamp(-127., 127.) * scale;
                }
            }
        }
        ActivationGrid::Fractional4 => {
            for row in groups {
                let (scale, offset) = fractional_parameters(row);
                for v in row {
                    *v = ((*v / scale - offset).round_ties_even().clamp(0., 15.) + offset) * scale;
                }
            }
        }
        ActivationGrid::NvFp4(global) => {
            let global = global.to_f32_vec(ctx)?[0];
            if !global.is_finite() || global <= 0. {
                return Err(Error::backend("invalid activation scale"));
            }
            for row in groups {
                let raw = maximum(row) / (6. * global);
                let scale = oi_kit_inference_checkpoint::fp8::decode_e4m3(
                    crate::block_fp8::encode_e4m3_saturating(raw),
                ) * global;
                if scale == 0. {
                    row.fill(0.);
                    continue;
                }
                for v in row {
                    let a = (*v / scale).abs();
                    let step = if a < 2. {
                        0.5
                    } else if a < 4. {
                        1.
                    } else {
                        2.
                    };
                    *v = ((a / step).round_ties_even() * step).min(6.).copysign(*v) * scale;
                }
            }
        }
    }
    T::from_f32_slice(&values, x.shape(), ctx)?.cast_float(dtype, ctx)
}

/// Check causal FP32 queries against packed grouped-query K/V history.
/// Returns batch, query heads, query length, head width, KV heads, cache
/// length and encoded head bytes in logical axis order.
pub fn fractional_geometry<T: Tensor>(
    queries: &T,
    keys: &T,
    values: &T,
    scale: f32,
) -> Result<[i32; 7], Error> {
    let bad = || Error::backend("invalid fractional attention geometry");
    let [batch, heads, tokens, width] = *queries.shape() else {
        return Err(bad());
    };
    let [b, kv_heads, length, packed] = *keys.shape() else {
        return Err(bad());
    };
    if keys.shape() != values.shape()
        || b != batch
        || b <= 0
        || kv_heads <= 0
        || heads <= 0
        || heads % kv_heads != 0
        || tokens <= 0
        || tokens > length
        || width <= 0
        || width % 32 != 0
        || packed != width / 32 * 20
        || !scale.is_finite()
        || scale <= 0.
        || queries.element_type() != Some(TensorElementType::F32)
        || keys.element_type() != Some(TensorElementType::U8)
        || values.element_type() != Some(TensorElementType::U8)
    {
        return Err(bad());
    }
    Ok([batch, heads, tokens, width, kv_heads, length, packed])
}

/// Causal grouped-query attention for FP32 queries and fractional KV.
/// Reuse each decoded group across a small panel of queries. Scratch
/// contains at most eight score rows, independent of heads and channels.
pub fn fractional_causal<T: Tensor>(
    queries: &T,
    keys: &T,
    values: &T,
    scale: f32,
    context: &T::Context,
) -> Result<T, Error> {
    let bad = || Error::backend("invalid fractional attention geometry");
    let [batch, heads, tokens, width, kv_heads, length, packed] =
        fractional_geometry(queries, keys, values, scale)?.map(|n| n as usize);
    let extent = |dims: [usize; 4]| {
        dims.into_iter()
            .try_fold(1usize, usize::checked_mul)
            .ok_or_else(bad)
    };
    let q_len = extent([batch, heads, tokens, width])?;
    let kv_len = extent([batch, kv_heads, length, packed])?;
    let mut output = vec![0.; q_len];
    const PANEL: usize = 8;
    let mut scores = vec![0.; length.checked_mul(tokens.min(PANEL)).ok_or_else(bad)?];
    let past = length - tokens;
    queries.with_f32_values(context, |q| {
        keys.with_packed_bytes(context, |k| {
            values.with_packed_bytes(context, |v| {
                if q.len() != q_len || k.len() != kv_len || v.len() != kv_len {
                    return Err(bad());
                }
                for (head, (queries, dest)) in q
                    .chunks_exact(tokens * width)
                    .zip(output.chunks_exact_mut(tokens * width))
                    .enumerate()
                {
                    let start = (head / (heads / kv_heads)) * length * packed;
                    for first in (0..tokens).step_by(PANEL) {
                        let count = PANEL.min(tokens - first);
                        let prefix = past + first;
                        let end = start + (prefix + count) * packed;
                        let queries = &queries[first * width..];
                        let dest = &mut dest[first * width..];
                        for (pos, key) in k[start..end].chunks_exact(packed).enumerate() {
                            let mut dots = [0f32; PANEL];
                            let begin = pos.saturating_sub(prefix);
                            for (group, bytes) in key.as_chunks::<20>().0.iter().enumerate() {
                                let key = unpack_fractional4_group(bytes);
                                for row in begin..count {
                                    let offset = row * width + group * 32;
                                    let mut dot = dots[row];
                                    for (&x, &y) in queries[offset..offset + 32].iter().zip(&key) {
                                        dot = x.mul_add(y, dot);
                                    }
                                    dots[row] = dot;
                                }
                            }
                            for row in begin..count {
                                scores[row * length + pos] = dots[row] * scale;
                            }
                        }
                        for (row, score) in scores.chunks_exact_mut(length).take(count).enumerate()
                        {
                            crate::arithmetic::four_lane_f32_softmax_row(
                                &mut score[..prefix + row + 1],
                            );
                        }
                        for (pos, value) in v[start..end].chunks_exact(packed).enumerate() {
                            let begin = pos.saturating_sub(prefix);
                            for (group, bytes) in value.as_chunks::<20>().0.iter().enumerate() {
                                let value = unpack_fractional4_group(bytes);
                                for row in begin..count {
                                    let prob = scores[row * length + pos];
                                    let offset = row * width + group * 32;
                                    for (dst, &y) in
                                        dest[offset..offset + 32].iter_mut().zip(&value)
                                    {
                                        *dst = prob.mul_add(y, *dst);
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(())
            })
        })
    })?;
    T::from_f32_slice(&output, queries.shape(), context)
}
