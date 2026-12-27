//! CPU floating-point arithmetic with explicit accumulation and rounding order.

use candle_core::{CpuStorage, DType, Result, Storage, Tensor};
use rayon::prelude::*;

use crate::matmul::scalar_projections;

mod bf16_projection;
pub(crate) use bf16_projection::project_bf16_weights;

/// Match the ARM kernels compiled into the reference CPU target.
pub(crate) const ARM_I8MM: bool = cfg!(all(target_arch = "aarch64", target_feature = "i8mm"));

pub(crate) fn avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub(crate) fn applies(input: &Tensor) -> bool {
    cfg!(target_arch = "aarch64") && input.dtype() == DType::F32 && input.device().is_cpu()
}

/// CPU placements with explicit GGML F32 normalization, rotary and attention arithmetic.
pub(crate) fn ordered_f32(input: &Tensor) -> bool {
    (cfg!(target_arch = "aarch64") || avx2_fma())
        && input.dtype() == DType::F32
        && input.device().is_cpu()
}

use oi_kit_inference_nn::arithmetic::ordered_f32::{
    attention_value_lanes, dot, sum4, unpacked_dot,
};

fn silu_row(row: &mut [f32]) {
    if avx2_fma() {
        let (groups, tail) = row.as_chunks_mut::<8>();
        for x in groups.iter_mut().flatten() {
            *x /= 1.0 + oi_kit_inference_nn::arithmetic::ordered_f32::exp(-*x);
        }
        for x in tail {
            *x /= 1.0 + (-*x).exp();
        }
    } else {
        oi_kit_inference_nn::arithmetic::ordered_f32::silu(row);
    }
}

pub(crate) fn silu(input: &Tensor) -> Result<Tensor> {
    map_rows(input, silu_row)
}

/// Overwrite each activated row in its final output allocation.
pub(crate) fn swiglu(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    let width = gate.dims().last().copied().unwrap_or(1);
    let mut output = crate::quantized::read_tile::<f32>(gate)?;
    let (storage, layout) = up.storage_and_layout();
    let (Storage::Cpu(CpuStorage::F32(up)), Some((start, end))) =
        (&*storage, layout.contiguous_offsets())
    else {
        candle_core::bail!("SwiGLU requires contiguous FP32 CPU projections");
    };
    output
        .par_chunks_mut(width)
        .zip(up[start..end].par_chunks(width))
        .for_each(|(row, up)| {
            silu_row(row);
            for (x, y) in row.iter_mut().zip(up) {
                *x *= y;
            }
        });
    Tensor::from_vec(output, gate.shape(), gate.device())
}

pub(crate) fn sum_avx8([a, b, c, d, e, f, g, h]: [f32; 8]) -> f32 {
    ((a + e) + (c + g)) + ((b + f) + (d + h))
}

pub(crate) fn softmax(input: &Tensor) -> Result<Tensor> {
    if avx2_fma() {
        return map_rows(input, |row| {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut mass = 0.0f64;
            // Cache padding supplies masked positions in the final AVX vector.
            for chunk in row.chunks_mut(8) {
                let mut lanes = [0.0; 8];
                for (lane, x) in lanes.iter_mut().zip(chunk) {
                    *x = oi_kit_inference_nn::arithmetic::ordered_f32::exp(*x - max);
                    *lane = *x;
                }
                mass += f64::from(sum_avx8(lanes));
            }
            let inverse = mass.recip() as f32;
            for x in row {
                *x *= inverse;
            }
        });
    }
    map_rows(input, oi_kit_inference_nn::arithmetic::ordered_f32::softmax)
}

pub(crate) fn binary16_projection(input: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let (rows, width) = input.dims2()?;
    let (outputs, weight_width) = weight.dims2()?;
    if width == 0 || width != weight_width {
        candle_core::bail!("invalid FP16 projection feature width");
    }
    let values = |tensor: &Tensor| {
        crate::quantized::read_tile::<f32>(&tensor.to_dtype(DType::F16)?.to_dtype(DType::F32)?)
    };
    let x = values(input)?;
    let project = |weight: &Tensor| -> Result<Tensor> {
        let outputs = weight.dim(0)?;
        let y = values(weight)?;
        let length = rows.checked_mul(outputs).ok_or_else(|| {
            candle_core::Error::Msg("FP16 projection output geometry overflows".into())
        })?;
        let mut projected = vec![0.; length];
        projected
            .par_iter_mut()
            .enumerate()
            .for_each(|(index, output)| {
                let row = index / outputs;
                let column = index % outputs;
                let left = &x[row * width..(row + 1) * width];
                let right = &y[column * width..(column + 1) * width];
                let mut lanes = [0.; 8];
                for (left, right) in left.chunks(8).zip(right.chunks(8)) {
                    for ((sum, &x), &y) in lanes.iter_mut().zip(left).zip(right) {
                        *sum = oi_kit_inference_nn::arithmetic::binary16_mul_add(x, y, *sum);
                    }
                }
                *output = sum4(std::array::from_fn(|i| lanes[i] + lanes[i + 4]));
            });
        Tensor::from_vec(projected, (rows, outputs), input.device())
    };
    if input.device().is_cpu() {
        return project(weight);
    }
    crate::quantized::project_row_tiles(input, outputs, width, |_, range| {
        project(&weight.narrow(0, range.start, range.len())?)
    })
}

/// Reduces a short FP32 row in four lanes before consuming the scalar tail.
pub(crate) fn sum_row(row: &[f32]) -> f32 {
    let (groups, tail) = row.as_chunks::<4>();
    let mut lanes = [0.; 4];
    for group in groups {
        for (sum, value) in lanes.iter_mut().zip(group) {
            *sum += value;
        }
    }
    tail.iter().fold(sum4(lanes), |sum, value| sum + value)
}

pub(crate) fn map_rows(input: &Tensor, op: impl Fn(&mut [f32]) + Sync + Send) -> Result<Tensor> {
    let width = input.dims().last().copied().unwrap_or(1);
    let mut data = crate::quantized::read_tile::<f32>(input)?;
    if width != 0 {
        data.par_chunks_mut(width).for_each(op);
    }
    Tensor::from_vec(data, input.shape(), input.device())
}

pub(crate) fn layer_norm(input: &Tensor, epsilon: f32) -> Result<Tensor> {
    map_rows(input, |row| {
        oi_kit_inference_nn::arithmetic::normalize_blocked_f32(row, epsilon)
    })
}

pub(crate) fn rotary(
    input: &Tensor,
    adjacent: bool,
    base: f32,
    scale: f32,
    offset: i32,
) -> Result<Tensor> {
    let (_, _, sequence, width) = input.dims4()?;
    let tables: Vec<_> = oi_kit_inference_nn::arithmetic::recurrent_rotary_pairs_with(
        sequence,
        width,
        base,
        scale,
        offset,
        avx2_fma().then_some(|angle: f32| (angle.sin(), angle.cos())),
    )
    .collect();
    let mut data = crate::quantized::read_tile::<f32>(input)?;
    data.par_chunks_mut(width)
        .enumerate()
        .for_each(|(row, data)| {
            for (pair, &(sin, cos)) in tables[row % sequence * (width / 2)..][..width / 2]
                .iter()
                .enumerate()
            {
                let (a, b) = if adjacent {
                    (2 * pair, 2 * pair + 1)
                } else {
                    (pair, pair + width / 2)
                };
                let (x, y) = (data[a], data[b]);
                data[a] = x.mul_add(cos, -(y * sin));
                data[b] = x.mul_add(sin, y * cos);
            }
        });
    Tensor::from_vec(data, input.shape(), input.device())
}

/// Uses the same F32 angle progression as the contiguous CPU rotary kernel.
pub(crate) fn round_robin_rotary_tables(
    positions: &[i32],
    spec: &oi_kit_inference_nn::multimodal::MultiAxisRotarySpec,
    width: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let axes = spec.axes.len();
    let step = spec.base.powf(-2. / width as f32);
    if positions.is_empty() {
        candle_core::bail!("multi-axis rotary requires positions");
    }
    let mut cosine = Vec::with_capacity(positions.len() / axes * width);
    let mut sine = Vec::with_capacity(cosine.capacity());
    let mut angles = vec![0.0; axes];
    for row in positions.chunks_exact(axes) {
        for ((angle, &position), axis) in angles.iter_mut().zip(row).zip(&spec.axes) {
            *angle = position
                .saturating_add(axis.position_offset)
                .max(spec.minimum_position) as f32;
        }
        let begin = cosine.len();
        for frequency in 0..width / 2 {
            let angle = spec
                .round_robin_axis(frequency)
                .map_or(0.0, |axis| angles[axis]);
            let (sin, cos) = angle.sin_cos();
            cosine.push(cos);
            sine.push(sin);
            for angle in &mut angles {
                *angle *= step;
            }
        }
        cosine.extend_from_within(begin..);
        sine.extend_from_within(begin..);
    }
    Ok((cosine, sine))
}

pub(crate) fn split_rotary_tables(
    positions: &[i32],
    spec: &oi_kit_inference_nn::multimodal::MultiAxisRotarySpec,
    width: usize,
) -> (Vec<f32>, Vec<f32>) {
    let axes = spec.axes.len();
    let mut cosine = Vec::with_capacity(positions.len() / axes * width);
    let mut sine = Vec::with_capacity(cosine.capacity());
    for row in positions.chunks_exact(axes) {
        let begin = cosine.len();
        for (axis, &position) in spec.axes.iter().zip(row) {
            let mut angle = position
                .saturating_add(axis.position_offset)
                .max(spec.minimum_position) as f32;
            let step = spec.base.powf(-2. / axis.dimensions as f32);
            for _ in 0..axis.dimensions / 2 {
                let (sin, cos) = angle.sin_cos();
                cosine.push(cos);
                sine.push(sin);
                angle *= step;
            }
        }
        cosine.extend_from_within(begin..);
        sine.extend_from_within(begin..);
    }
    (cosine, sine)
}

pub(crate) fn resize_bilinear_f32(
    input: &Tensor,
    vertical: &[(usize, Vec<f32>)],
    horizontal: &[(usize, Vec<f32>)],
    channels: usize,
) -> Result<Tensor> {
    let (_, source_width, _) = input.dims3()?;
    let input_values = input.flatten_all()?.to_vec1::<f32>()?;
    let elements = vertical
        .len()
        .checked_mul(horizontal.len())
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or_else(|| candle_core::Error::Msg("resampled tensor size overflows".into()))?;
    if channels == 0 {
        candle_core::bail!("resampling requires at least one channel");
    }
    let mut result = vec![0.; elements];
    result
        .par_chunks_mut(channels)
        .enumerate()
        .for_each(|(index, pixel)| {
            let (top, vertical) = &vertical[index / horizontal.len()];
            let (left, horizontal) = &horizontal[index % horizontal.len()];
            let mut total = 0.0f32;
            for (dy, wy) in vertical.iter().copied().enumerate() {
                for (dx, wx) in horizontal.iter().copied().enumerate() {
                    let weight = wy * wx;
                    if weight > 0.0 {
                        let source = ((top + dy) * source_width + left + dx) * channels;
                        for (out, &value) in pixel.iter_mut().zip(&input_values[source..]) {
                            *out = value.mul_add(weight, *out);
                        }
                        total += weight;
                    }
                }
            }
            if total > 0.0 {
                for out in pixel {
                    *out /= total;
                }
            }
        });
    Tensor::from_vec(
        result,
        (vertical.len(), horizontal.len(), channels),
        input.device(),
    )
}

// Key scores reduce aligned groups first, then accumulate the scalar tail.
// Value products include the final partial group in its original lanes.
fn strided_attention_dot<const N: usize, const PAD: bool>(
    weights: &[f32],
    values: &[f32],
    strides: [usize; 2],
    width: usize,
) -> f32 {
    if N != 8 && !PAD && strides == [1, 1] {
        return dot::<N>(&weights[..width], &values[..width], false);
    }
    let aligned = if PAD { width } else { width / N * N };
    let mut lanes = [0.; N];
    for position in 0..aligned {
        let lane = &mut lanes[position % N];
        *lane = weights[position * strides[0]].mul_add(values[position * strides[1]], *lane);
    }
    let mut sum = if N == 8 {
        sum_avx8(lanes.as_slice().try_into().expect("eight AVX lanes"))
    } else {
        oi_kit_inference_nn::arithmetic::ordered_f32::reduce_dot_lanes(&mut lanes)
    };
    for position in aligned..width {
        sum = weights[position * strides[0]].mul_add(values[position * strides[1]], sum);
    }
    sum
}

pub(crate) fn avx_batched_values(rows: usize, columns: usize, scalar: bool) -> bool {
    !scalar && rows >= 2 && columns.is_multiple_of(4)
}

pub(crate) fn attention_product(lhs: &Tensor, rhs: &Tensor, rhs_rows: bool) -> Result<Tensor> {
    let (batch, heads, rows, width) = lhs.dims4()?;
    let rhs = if rhs_rows { rhs.clone() } else { rhs.t()? };
    let (rhs_batch, rhs_heads, columns, rhs_width) = rhs.dims4()?;
    if (rhs_batch, rhs_heads, rhs_width) != (batch, heads, width) {
        candle_core::bail!("attention product has incompatible batch or feature dimensions");
    }
    let (left_storage, left_layout) = lhs.storage_and_layout();
    let (right_storage, right_layout) = rhs.storage_and_layout();
    let (Storage::Cpu(CpuStorage::F32(left)), Storage::Cpu(CpuStorage::F32(right))) =
        (&*left_storage, &*right_storage)
    else {
        candle_core::bail!("attention product requires FP32 CPU storage");
    };
    let left = &left[left_layout.start_offset()..];
    let right = &right[right_layout.start_offset()..];
    let count = [batch, heads, rows, columns]
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .ok_or_else(|| candle_core::Error::Msg("attention product size overflows".into()))?;
    let mut result = vec![0.; count];
    // Query-key scores use a 16-lane dot. The batched value product uses
    // four lanes on DotProd and sixteen on i8mm. Small query batches use
    // sixteen lanes on both targets. Missing value positions contribute zero.
    let dot: fn(&[f32], &[f32], [usize; 2], usize) -> f32 = match (
        rhs_rows,
        !ARM_I8MM && !scalar_projections() && attention_value_lanes(rows as u64) == 4,
    ) {
        (true, _) => strided_attention_dot::<16, false>,
        (false, true) => strided_attention_dot::<4, true>,
        (false, false) => strided_attention_dot::<16, true>,
    };
    // The AVX2 vector dot has four accumulators of eight lanes. The batched
    // value matrix product has a single eight-lane accumulator.
    let dot = if avx2_fma() {
        if rhs_rows {
            strided_attention_dot::<32, false>
        } else if avx_batched_values(rows, columns, scalar_projections()) {
            strided_attention_dot::<8, true>
        } else {
            strided_attention_dot::<32, true>
        }
    } else {
        dot
    };
    let left_strides = left_layout.stride();
    let right_strides = right_layout.stride();
    if width == 0 {
        return Tensor::from_vec(result, (batch, heads, rows, columns), lhs.device());
    }
    result
        .par_iter_mut()
        .with_min_len(256)
        .enumerate()
        .for_each(|(i, out)| {
            let row = i / columns;
            let group = row / rows;
            let batch = group / heads;
            let head = group % heads;
            let left_start =
                batch * left_strides[0] + head * left_strides[1] + row % rows * left_strides[2];
            let right_start =
                batch * right_strides[0] + head * right_strides[1] + i % columns * right_strides[2];
            *out = dot(
                &left[left_start..],
                &right[right_start..],
                [left_strides[3], right_strides[3]],
                width,
            );
        });
    Tensor::from_vec(result, (batch, heads, rows, columns), lhs.device())
}

fn four_lane_projection(rows: usize) -> bool {
    !ARM_I8MM && rows >= 4 && !scalar_projections()
}

pub(crate) fn dense_projection(input: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let (rows, width) = input.dims2()?;
    let (columns, weight_width) = weight.dims2()?;
    if width != weight_width {
        candle_core::bail!("projection input and weight widths differ");
    }
    let input_rows = input.flatten_all()?.to_vec1::<f32>()?;
    let weight_rows = weight.flatten_all()?.to_vec1::<f32>()?;
    let length = rows
        .checked_mul(columns)
        .ok_or_else(|| candle_core::Error::Msg("projection output geometry overflows".into()))?;
    let mut output = vec![0.; length];
    let four_lanes = four_lane_projection(rows);
    output
        .par_iter_mut()
        .with_min_len(64)
        .enumerate()
        .for_each(|(index, result)| {
            let row = index / columns;
            let column = index % columns;
            let left = &input_rows[row * width..][..width];
            let right = &weight_rows[column * width..][..width];
            // The i8mm reference disables the four-lane llamafile SGEMM.
            *result = if four_lanes {
                dot::<4>(left, right, false)
            } else {
                unpacked_dot(left, right)
            };
        });
    Tensor::from_vec(output, (rows, columns), input.device())
}

pub(crate) fn explicit_rotary(
    input: &Tensor,
    cosine: &Tensor,
    sine: &Tensor,
    dimensions: usize,
    adjacent: bool,
    arithmetic: oi_kit_inference_nn::RotaryArithmetic,
) -> Result<Tensor> {
    let (batch, heads, tokens, width) = input.dims4()?;
    if dimensions == 0 || !dimensions.is_multiple_of(2) || dimensions > width {
        candle_core::bail!("invalid explicit rotary width");
    }
    let broadcast = |tensor: &Tensor| {
        crate::tensor::broadcast_rotary_table(tensor, batch, tokens, dimensions)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()
    };
    let round: fn(f32) -> f32 = match input.dtype() {
        DType::F16 => |value| half::f16::from_f32(value).to_f32(),
        DType::BF16 => |value| half::bf16::from_f32(value).to_f32(),
        _ => |value| value,
    };
    let product = |x: f32, rx: f32, cosine: f32, sine: f32| match arithmetic {
        oi_kit_inference_nn::RotaryArithmetic::InputProducts
        | oi_kit_inference_nn::RotaryArithmetic::VectorInputProducts => {
            round(x * round(cosine)) + round(rx * round(sine))
        }
        oi_kit_inference_nn::RotaryArithmetic::InputTableFloat32Products => {
            x * round(cosine) + rx * round(sine)
        }
        oi_kit_inference_nn::RotaryArithmetic::Float32Products => x * cosine + rx * sine,
        _ => x.mul_add(cosine, rx * sine),
    };
    let cosine = broadcast(cosine)?;
    let sine = broadcast(sine)?;
    let mut values = input
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    values
        .par_chunks_mut(width)
        .enumerate()
        .for_each(|(row, data)| {
            let begin = (row / (heads * tokens) * tokens + row % tokens) * dimensions;
            for pair in 0..dimensions / 2 {
                let (a, b) = if adjacent {
                    (pair * 2, pair * 2 + 1)
                } else {
                    (pair, pair + dimensions / 2)
                };
                let (x, y) = (data[a], data[b]);
                data[a] = product(x, -y, cosine[begin + a], sine[begin + a]);
                data[b] = if arithmetic != oi_kit_inference_nn::RotaryArithmetic::Native {
                    product(y, x, cosine[begin + b], sine[begin + b])
                } else {
                    x.mul_add(sine[begin + b], y * cosine[begin + b])
                };
            }
        });
    Tensor::from_vec(values, input.shape(), input.device())?.to_dtype(input.dtype())
}

/// Each worker decodes one output row at a time and reuses it across
/// input tokens. Keep the same ordered FMAs as the BF16 row projection.
pub(crate) fn project_block_rows(input: &Tensor, weight: &Tensor) -> Result<Tensor> {
    use oi_kit_inference_checkpoint::recipe::BlockEncoding;
    let Some([outputs, width]) = BlockEncoding::projection_shape(weight.dims()) else {
        candle_core::bail!("invalid packed projection shape")
    };
    let mut shape = input.dims().to_vec();
    if shape.last() != Some(&width) || input.elem_count() == 0 {
        candle_core::bail!("invalid packed projection input");
    }
    *shape.last_mut().expect("checked final axis") = outputs;
    let input = input.to_dtype(DType::F32)?.contiguous()?;
    let (xs, xl) = input.storage_and_layout();
    let (ws, wl) = weight.storage_and_layout();
    let (Storage::Cpu(CpuStorage::F32(x)), Storage::Cpu(CpuStorage::U8(w))) = (&*xs, &*ws) else {
        candle_core::bail!("packed row projection requires CPU storage");
    };
    let x = &x[xl.start_offset()..xl.start_offset() + input.elem_count()];
    let Some((start, end)) = wl.contiguous_offsets() else {
        candle_core::bail!("expected contiguous packed matrix");
    };
    let w = &w[start..end];
    let tokens = x.len() / width;
    let mut result =
        vec![
            0f32;
            tokens
                .checked_mul(outputs)
                .ok_or_else(|| candle_core::Error::Msg("projection size overflow".into()))?
        ];
    let group_bytes = weight.dims()[2];
    let stride = w.len() / outputs;
    result
        .par_chunks_mut(tokens)
        .zip(w.par_chunks_exact(stride))
        .try_for_each_init(
            || vec![0f32; width],
            |row, (out, codes)| -> Result<()> {
                BlockEncoding::projection_tile(group_bytes, codes, row)
                    .map_err(candle_core::Error::wrap)?;
                for (dest, features) in out.iter_mut().zip(x.chunks_exact(width)) {
                    *dest = features
                        .iter()
                        .zip(row.iter())
                        .fold(0., |acc, (&v, &w)| v.mul_add(w, acc));
                }
                Ok(())
            },
        )?;
    Tensor::from_vec(result, (outputs, tokens), input.device())?
        .t()?
        .contiguous()?
        .reshape(shape)
}
