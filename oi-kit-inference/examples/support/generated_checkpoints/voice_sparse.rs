//! Small active subspaces at the released VoiceChat dimensions. File holes
//! represent the remaining zero weights, including zero affine scales.

use anyhow::{ensure, Result};
use half::{bf16, f16};
use std::io::{Seek, SeekFrom, Write};

fn sample(seed: u64, row: usize, column: usize) -> f32 {
    let n = seed ^ (row as u64 * 23209 + column as u64 * 45007);
    let z = (n ^ (n >> 17)).wrapping_mul(0x9e3779b97f4a7c15);
    ((z ^ (z >> 32)) % 15) as f32 - 7.
}

pub(super) fn write(
    file: &mut std::fs::File,
    offset: u64,
    name: &str,
    shape: &[usize],
    storage: &str,
    bits: Option<u32>,
    split_offset: bool,
) -> Result<()> {
    let seed = name
        .bytes()
        .fold(0u64, |s, c| s.wrapping_mul(31).wrapping_add(c as u64));
    let width = match storage {
        "F16" | "BF16" => 2,
        "F32" | "U32" => 4,
        "Q4_0" => 18,
        _ => anyhow::bail!("unexpected VoiceChat storage {storage} for {name}"),
    };
    let rows = shape.first().copied().unwrap_or(1);
    let stride: usize = shape.get(1..).unwrap_or_default().iter().product();
    let block = if storage == "Q4_0" { 32 } else { 1 };
    ensure!(stride % block == 0);
    let vector = shape.len() <= 1;
    let active = if vector
        || name.ends_with("featurizer.fb")
        || name.ends_with("rvq_embs")
        || name.contains("mus_list.")
        || name.contains("embed_tokens") && rows < 512
    {
        rows
    } else {
        rows.min(32)
    };
    let mut starts = vec![0];
    // Mamba2 separates gate, x, B, C and dt. Populate all five;
    // convolution and GLU banks also have distinct channel intervals.
    if !vector && rows == 22656 {
        starts.extend([10240, 20480, 21504, 22528]);
    } else if !vector && rows == 12288 {
        starts.extend([10240, 11264]);
    } else if !vector && (name.contains("pointwise_conv1") || name.contains("prediction.dec_rnn")) {
        starts.push(rows / 2);
        if name.contains("dec_rnn") {
            starts.extend([rows / 4, 3 * rows / 4]);
        }
    }
    let columns = if name.ends_with("rvq_embs")
        || name.ends_with("low_mat")
        || name.ends_with(".Aria")
        || name.ends_with("featurizer.fb")
    {
        stride
    } else if name.ends_with(".scales") || name.ends_with(".biases") {
        1
    } else if storage == "U32" {
        64 * bits.unwrap() as usize / 32
    } else {
        stride.min(128)
    };
    let scalar = |row: usize, col: usize| {
        if name.ends_with("featurizer.fb") {
            let bin = col % 257;
            let peak = 1 + (col / 257) * 2;
            return (3. - peak.abs_diff(bin) as f32).max(0.) / 256.;
        }
        if name.ends_with("featurizer.window") {
            return (std::f32::consts::PI * row as f32 / (rows - 1) as f32)
                .sin()
                .powi(2);
        }
        if split_offset {
            return 1. + sample(seed, row, col) / 128.;
        }
        let noise = sample(seed, row, col);
        if name.ends_with("variance") || name.ends_with("running_var") {
            return 1. + noise / 128.;
        }
        if name.ends_with(".scales") {
            return 1. / 256.;
        }
        if name.ends_with(".biases") {
            return -((1u32 << (bits.unwrap() - 1)) as f32) / 256.;
        }
        if vector && name.ends_with(".weight") && name.contains("norm") {
            return if name.contains(".backbone.") {
                noise / 128.
            } else {
                1. + noise / 128.
            };
        }
        if name.ends_with("residual_scale") {
            return 0.5;
        }
        if name.ends_with("rvq_embs") || name.contains("mus_list.") || name.ends_with(".Aria") {
            return if col % 512 < 32 { noise / 128. } else { 0. };
        }
        if name.contains("embed_tokens") || name.contains("embedding") || name.ends_with("_emb") {
            return noise / 32.;
        }
        noise / 128.
    };
    for start in starts {
        ensure!(
            start + active <= rows && columns <= stride,
            "{name} {shape:?} {storage} at {start}, {active} rows and {columns} columns"
        );
        let mut bytes = Vec::with_capacity(columns / block * width);
        for row in start..start + active {
            for col in (0..columns).step_by(block) {
                let x = scalar(row, col);
                match storage {
                    "F16" => bytes.extend(f16::from_f32(x).to_le_bytes()),
                    "BF16" => bytes.extend(bf16::from_f32(x).to_le_bytes()),
                    "F32" => bytes.extend(x.to_le_bytes()),
                    "U32" => {
                        let bits = bits.unwrap();
                        let mut packed = 0u32;
                        for lane in 0..32 / bits {
                            let value =
                                sample(seed, row, col * (32 / bits) as usize + lane as usize)
                                    as i32;
                            packed |= ((value + (1 << (bits - 1))) as u32) << (lane * bits);
                        }
                        bytes.extend(packed.to_le_bytes());
                    }
                    "Q4_0" => {
                        bytes.extend(f16::from_f32(1. / 128.).to_le_bytes());
                        let nibble = |k| (sample(seed, row, k) + 8.) as u8;
                        for j in 0..16 {
                            bytes.push(nibble(col + j) | (nibble(col + j + 16) << 4));
                        }
                    }
                    _ => unreachable!(),
                }
            }
            if columns != stride || row + 1 == start + active {
                let first = if columns == stride { start } else { row };
                file.seek(SeekFrom::Start(
                    offset + (first * stride / block * width) as u64,
                ))?;
                file.write_all(&bytes)?;
                bytes.clear();
            }
        }
    }
    Ok(())
}
