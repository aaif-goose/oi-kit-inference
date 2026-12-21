//! CPU projection with unquantized FP32 activations. Independent outputs
//! may run together, but each follows one FMA chain in column order.

use oi_kit_inference_gguf::{BlockDecoder, PackedRows, Result};
use rayon::prelude::*;

const LANES: usize = 16;
const MAX_GROUPS: usize = 4;
const STAGING_BYTES: usize = 4 * 1024 * 1024;
type Group = [f32; LANES];

pub(super) fn project(
    weights: &PackedRows<'_>,
    first: usize,
    rows: usize,
    columns: usize,
    inputs: &[f32],
    bias: Option<&[f32]>,
    outputs: &mut [f32],
) -> Result<()> {
    let tokens = inputs.len() / columns;
    // Transpose only a bounded tile of activations and results. Very wide
    // matrices and short batches can go directly to the destination.
    let groups = tokens
        .div_ceil(LANES)
        .min(MAX_GROUPS)
        .min(STAGING_BYTES / size_of::<Group>() / (columns + rows));
    // Avoid padded lanes when each FMA is a library call.
    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
    let groups = if pulp::x86::V3::try_new().is_some() {
        groups
    } else {
        0
    };
    if tokens < 4 || groups == 0 {
        for (x, y) in inputs
            .chunks_exact(columns)
            .zip(outputs.chunks_exact_mut(rows))
        {
            project_one(weights, first, x, bias, y)?;
        }
        return Ok(());
    }

    let mut x = vec![[0.0; LANES]; columns * groups];
    let mut y = vec![[0.0; LANES]; rows * groups];
    for (input, output) in inputs
        .chunks(columns * groups * LANES)
        .zip(outputs.chunks_mut(rows * groups * LANES))
    {
        let count = (input.len() / columns).div_ceil(LANES);
        for (token, values) in input.chunks_exact(columns).enumerate() {
            for (lane, &value) in x[token / LANES * columns..].iter_mut().zip(values) {
                lane[token % LANES] = value;
            }
        }
        y[..rows * count]
            .par_chunks_exact_mut(count)
            .with_min_len(8)
            .enumerate()
            .try_for_each_init(
                || [0.0; BlockDecoder::MAX_BLOCK_VALUES],
                |scratch, (row, sums)| {
                    sums.fill([bias.map_or(0.0, |b| b[row]); LANES]);
                    weights.visit_row_blocks(first + row, scratch, |column, block| {
                        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
                        if let Some(simd) = pulp::x86::V3::try_new() {
                            return simd
                                .vectorize(|| add_to_batch(sums, &x, columns, column, block));
                        }
                        add_to_batch(sums, &x, columns, column, block);
                    })
                },
            )?;
        // Padded lanes are independent and are never copied to the result.
        for (token, dest) in output.chunks_exact_mut(rows).enumerate() {
            for (value, groups) in dest.iter_mut().zip(y.chunks_exact(count)) {
                *value = groups[token / LANES][token % LANES];
            }
        }
    }
    Ok(())
}

fn project_one(
    weights: &PackedRows<'_>,
    first: usize,
    input: &[f32],
    bias: Option<&[f32]>,
    output: &mut [f32],
) -> Result<()> {
    // Accumulating four adjacent outputs together exposes independent FMAs
    // without splitting any individual dot. Each worker uses at most 4 KiB
    // of decoded weights, independent of the width and the encoded format.
    output
        .par_chunks_mut(4)
        .with_min_len(8)
        .enumerate()
        .try_for_each_init(
            || [[0.0; BlockDecoder::MAX_BLOCK_VALUES]; 4],
            |scratch, (group, dest)| {
                let row = first + group * 4;
                if dest.len() < 4 {
                    for (offset, value) in dest.iter_mut().enumerate() {
                        *value = bias.map_or(0.0, |b| b[group * 4 + offset]);
                        weights.visit_row_blocks(
                            row + offset,
                            &mut scratch[0],
                            |column, block| {
                                add_to_row(std::array::from_mut(value), &input[column..], [block])
                            },
                        )?;
                    }
                    return Ok(());
                }
                let mut sums =
                    std::array::from_fn::<_, 4, _>(|i| bias.map_or(0.0, |b| b[group * 4 + i]));
                weights.visit_row_group(
                    row,
                    scratch.each_mut().map(|w| w.as_mut_slice()),
                    |column, blocks| {
                        add_to_row(&mut sums, &input[column..], blocks);
                    },
                )?;
                dest.copy_from_slice(&sums);
                Ok(())
            },
        )
}

// Keep the arithmetic inline at the dispatch site. Generic x86 binaries
// otherwise call fmaf for each product even on CPUs with hardware FMA.
#[inline(always)]
fn add_to_batch(sums: &mut [Group], x: &[Group], columns: usize, column: usize, block: &[f32]) {
    for (sum, tile) in sums.iter_mut().zip(x.chunks_exact(columns)) {
        let mut acc = *sum;
        for (&w, values) in block.iter().zip(&tile[column..]) {
            for lane in 0..LANES {
                acc[lane] = values[lane].mul_add(w, acc[lane]);
            }
        }
        *sum = acc;
    }
}

#[inline]
fn add_to_row<const N: usize>(sums: &mut [f32; N], input: &[f32], blocks: [&[f32]; N]) {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
    if let Some(simd) = pulp::x86::V3::try_new() {
        return simd.vectorize(|| accumulate_rows(sums, input, blocks));
    }
    accumulate_rows(sums, input, blocks);
}

#[inline(always)]
fn accumulate_rows<const N: usize>(sums: &mut [f32; N], input: &[f32], blocks: [&[f32]; N]) {
    let width = blocks[0].len();
    let lanes = blocks.map(|w| &w[..width]);
    for (i, &x) in input[..width].iter().enumerate() {
        for lane in 0..N {
            sums[lane] = x.mul_add(lanes[lane][i], sums[lane]);
        }
    }
}
