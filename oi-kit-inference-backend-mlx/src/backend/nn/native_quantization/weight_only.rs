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
    outputs: &mut [f32],
) -> Result<()> {
    let tokens = inputs.len() / columns;
    // Transpose only a bounded tile of activations and results. Very wide
    // matrices and short batches can go directly to the destination.
    let groups = tokens
        .div_ceil(LANES)
        .min(MAX_GROUPS)
        .min(STAGING_BYTES / size_of::<Group>() / (columns + rows));
    if tokens < 4 || groups == 0 {
        for (x, y) in inputs
            .chunks_exact(columns)
            .zip(outputs.chunks_exact_mut(rows))
        {
            project_one(weights, first, x, y)?;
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
                    sums.fill([0.0; LANES]);
                    weights.visit_row_blocks(first + row, scratch, |column, block| {
                        for (sum, tile) in sums.iter_mut().zip(x.chunks_exact(columns)) {
                            let mut acc = *sum;
                            for (&w, values) in block.iter().zip(&tile[column..]) {
                                for lane in 0..LANES {
                                    acc[lane] = values[lane].mul_add(w, acc[lane]);
                                }
                            }
                            *sum = acc;
                        }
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
                        *value = weights.dot_row(row + offset, input, &mut scratch[0])?;
                    }
                    return Ok(());
                }
                let mut sums = [0.0; 4];
                weights.visit_row_group(
                    row,
                    scratch.each_mut().map(|w| w.as_mut_slice()),
                    |column, blocks| {
                        let width = blocks[0].len();
                        let lanes = blocks.map(|w| &w[..width]);
                        for (i, &x) in input[column..column + width].iter().enumerate() {
                            for lane in 0..4 {
                                sums[lane] = x.mul_add(lanes[lane][i], sums[lane]);
                            }
                        }
                    },
                )?;
                dest.copy_from_slice(&sums);
                Ok(())
            },
        )
}
