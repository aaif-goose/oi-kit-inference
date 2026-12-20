//! Mixed FP32/BF16 projection for the ordered ARM CPU path.
use candle_core::{CpuStorage, Result, Storage, Tensor};
use half::bf16;
use oi_kit_inference_nn::arithmetic::ordered_f32::{reduce_dot_lanes, sum4};
use rayon::prelude::*;

// Widen only the coefficients being multiplied. Preserve the FP32 lane
// assignment, pairwise reduction and final scalar tail of dense_projection.
#[inline]
fn dot<const N: usize>(input: &[f32], weights: &[bf16]) -> f32 {
    let (x, x_tail) = input.as_chunks::<N>();
    let (w, w_tail) = weights.as_chunks::<N>();
    let mut acc = [0.; N];
    for (x, w) in x.iter().zip(w) {
        for lane in 0..N {
            acc[lane] = x[lane].mul_add(w[lane].to_f32(), acc[lane]);
        }
    }
    let mut sum = reduce_dot_lanes(&mut acc);
    for (&x, &w) in x_tail.iter().zip(w_tail) {
        sum = x.mul_add(w.to_f32(), sum);
    }
    sum
}

const TOKENS: usize = 16;
const MAX_INPUTS: usize = 32_768;
const MAX_OUTPUTS: usize = 8_192;

// Keep short projections on the calling thread. Splitting them costs
// more than the dot products, particularly for narrow decoder heads.
// Count multiplies per output, including the independent token lanes.
fn minimum_chunk(outputs: usize, products: usize, parallel_min: usize) -> usize {
    if outputs.saturating_mul(products) <= 128 * 1024 {
        outputs.max(1)
    } else {
        parallel_min
    }
}

// Transpose up to sixteen independent tokens, leaving each score's
// four-lane accumulation in feature order. Only populated lanes are read
// back. The two workspaces are bounded by 2 MiB and 512 KiB respectively.
fn project_batch(
    input: &[f32],
    weights: &[bf16],
    output: &mut [f32],
    columns: usize,
    width: usize,
) {
    let mut features = vec![[0.; TOKENS]; width];
    let mut scores = vec![[0.; TOKENS]; columns.min(MAX_OUTPUTS)];
    for (src, dst) in input
        .chunks(width * TOKENS)
        .zip(output.chunks_mut(columns * TOKENS))
    {
        for (token, row) in src.chunks_exact(width).enumerate() {
            for (feature, &value) in features.iter_mut().zip(row) {
                feature[token] = value;
            }
        }
        let groups = features.as_chunks::<4>().0;
        for (panel_index, panel) in weights.chunks(width * scores.len()).enumerate() {
            let start = panel_index * scores.len();
            let results = &mut scores[..panel.len() / width];
            let chunk = minimum_chunk(results.len(), width * TOKENS, 8);
            results
                .par_iter_mut()
                .with_min_len(chunk)
                .zip(panel.par_chunks_exact(width))
                .for_each(|(dest, weights)| {
                    let mut sums = [[0f32; TOKENS]; 4];
                    for (x, w) in groups.iter().zip(weights.as_chunks::<4>().0) {
                        for lane in 0..4 {
                            let weight = w[lane].to_f32();
                            for token in 0..TOKENS {
                                sums[lane][token] =
                                    x[lane][token].mul_add(weight, sums[lane][token]);
                            }
                        }
                    }
                    for (token, value) in dest.iter_mut().enumerate() {
                        *value = sum4([
                            sums[0][token],
                            sums[1][token],
                            sums[2][token],
                            sums[3][token],
                        ]);
                    }
                });
            for (token, row) in dst.chunks_exact_mut(columns).enumerate() {
                for (dest, scores) in row[start..].iter_mut().zip(results.iter()) {
                    *dest = scores[token];
                }
            }
        }
    }
}

pub(crate) fn project_bf16_weights(
    input: &Tensor,
    weight: &Tensor,
    row_major: bool,
) -> Result<Tensor> {
    let (rows, width) = input.dims2()?;
    let (columns, weight_width) = weight.dims2()?;
    if width == 0 || width != weight_width {
        candle_core::bail!("projection input and weight widths differ");
    }
    let input = input.contiguous()?;
    let (inputs, input_layout) = input.storage_and_layout();
    let (weights, weight_layout) = weight.storage_and_layout();
    let (Storage::Cpu(CpuStorage::F32(x)), Storage::Cpu(CpuStorage::BF16(w)), Some((start, end))) =
        (&*inputs, &*weights, weight_layout.contiguous_offsets())
    else {
        candle_core::bail!(
            "mixed projection requires FP32 CPU input and contiguous BF16 CPU weights"
        );
    };
    let x = &x[input_layout.start_offset()..][..input.elem_count()];
    let w = &w[start..end];
    let length = rows
        .checked_mul(columns)
        .ok_or_else(|| candle_core::Error::Msg("projection output geometry overflows".into()))?;
    let mut output = vec![0.; length];
    let four = !row_major && super::four_lane_projection(rows);
    if four && rows >= 8 && columns >= TOKENS && width.is_multiple_of(4) && width <= MAX_INPUTS {
        project_batch(x, w, &mut output, columns, width);
    } else {
        output
            .par_iter_mut()
            .with_min_len(minimum_chunk(length, width, 32))
            .enumerate()
            .for_each(|(index, out)| {
                let row = &x[(index / columns) * width..][..width];
                let column = &w[(index % columns) * width..][..width];
                *out = if row_major {
                    // Accumulate in feature order without rounding the FP32
                    // activation or materializing an FP32 weight matrix.
                    row.iter()
                        .zip(column)
                        .fold(0.0, |acc, (&x, &w)| x.mul_add(w.to_f32(), acc))
                } else if four {
                    dot::<4>(row, column)
                } else {
                    dot::<16>(row, column)
                };
            });
    }
    Tensor::from_vec(output, (rows, columns), input.device())
}
