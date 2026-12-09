//! Scalar reference dots between GGUF weight rows and quantized activations.

use crate::{
    activation::{
        quantize_k_activation, quantize_q8_activation, KActivationBlock,
        Q8ActivationBlock as ActivationBlock,
    },
    Error, GgmlType, Result,
};
use half::f16;

const Q8_BYTES: usize = 34;
const IQ4_NL_BYTES: usize = 18;
const Q5_BYTES: usize = 22;
const Q4K_BYTES: usize = 144;
const Q5K_BYTES: usize = 176;
const Q6K_BYTES: usize = 210;

/// FP32 reduction order for the eight-output ARM Q4_K and Q5_K kernels.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ArmKQuantReduction {
    /// DotProd kernel with four-byte interleaving.
    DotProd8x4,
    /// Integer matrix multiply kernel with eight-byte interleaving.
    I8mm8x8,
}

/// Reduction order of native GGML K-quant projection kernels.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum KQuantReduction {
    /// Eight-output ARM packed projections.
    Arm(ArmKQuantReduction),
    /// Repacked AVX2 Q4_K and compact eight-lane Q6_K projections.
    Avx2,
}

/// Quantized activation rows for the GGML integer-dot arithmetic profile.
/// The caller owns weight storage, output layout, and projection scheduling.
pub struct PackedDotActivations {
    rows: ActivationRows,
    row_count: usize,
    blocks_per_row: usize,
    bytes_per_row: usize,
    encoding: GgmlType,
    q8_block_pairs: bool,
    k_reduction: KQuantReduction,
}

enum ActivationRows {
    Q8(Vec<ActivationBlock>),
    K(Vec<KActivationBlock>),
}

impl PackedDotActivations {
    /// Quantizes complete floating-point rows once for reuse across weight rows.
    pub fn new(encoding: GgmlType, width: usize, values: &[f32]) -> Result<Self> {
        let (activation_values, _) = activation_block_geometry(encoding)
            .ok_or(Error::UnsupportedTensorType(encoding.code()))?;
        let (block, bytes) = encoding.block_and_bytes()?;
        let block = block as usize;
        if width == 0 || !width.is_multiple_of(block) || !values.len().is_multiple_of(width) {
            return Err(Error::tensor(
                "<dot>",
                "activation rows require whole blocks",
            ));
        }
        let rows = if activation_values == 32 {
            ActivationRows::Q8(
                values
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .map(quantize_q8_activation)
                    .collect(),
            )
        } else {
            ActivationRows::K(
                values
                    .as_chunks::<256>()
                    .0
                    .iter()
                    .map(quantize_k_activation)
                    .collect(),
            )
        };
        let blocks_per_row = width / block;
        let bytes_per_row = blocks_per_row
            .checked_mul(bytes as usize)
            .ok_or(Error::Overflow("packed dot row bytes"))?;
        Ok(Self {
            rows,
            row_count: values.len() / width,
            blocks_per_row,
            bytes_per_row,
            encoding,
            q8_block_pairs: false,
            k_reduction: KQuantReduction::Arm(ArmKQuantReduction::DotProd8x4),
        })
    }

    /// Selects independent four-lane accumulators for even and odd Q8_0 blocks.
    pub fn with_q8_block_pairs(mut self, enabled: bool) -> Self {
        self.q8_block_pairs = enabled;
        self
    }

    /// Selects the reduction for packed Q4_K and Q5_K weight matrices.
    pub fn with_arm_k_quant_reduction(self, reduction: ArmKQuantReduction) -> Self {
        self.with_k_quant_reduction(KQuantReduction::Arm(reduction))
    }

    /// Selects the native K-quant reduction order for the projected rows.
    pub fn with_k_quant_reduction(mut self, reduction: KQuantReduction) -> Self {
        self.k_reduction = reduction;
        self
    }

    /// Contracts a quantized activation row with one equally wide packed weight
    /// row. Select `matrix_tile` for rows processed together by four-row GEMM.
    pub fn dot(&self, row: usize, weights: &[u8], matrix_tile: bool) -> Result<f32> {
        if weights.len() != self.bytes_per_row {
            return Err(Error::tensor(
                "<dot>",
                "packed row differs from activation width",
            ));
        }
        if row >= self.row_count {
            return Err(Error::tensor("<dot>", "activation row is out of bounds"));
        }
        let count = if self.encoding == GgmlType::NvFp4 {
            self.blocks_per_row * 2
        } else {
            self.blocks_per_row
        };
        let offset = row * count;
        let extent = offset + count;
        match &self.rows {
            ActivationRows::Q8(rows) => {
                let rows = &rows[offset..extent];
                Ok(match self.encoding {
                    GgmlType::Q8_0 if self.q8_block_pairs => paired_dot(rows, weights, q8_lanes),
                    GgmlType::Q8_0 => q8_dot(rows, weights),
                    GgmlType::IQ4NL => iq4_nl_dot(rows, weights),
                    GgmlType::Q5_0 => paired_dot(rows, weights, q5_lanes),
                    GgmlType::NvFp4 => return nvfp4_dot(rows, weights),
                    _ => unreachable!("checked 32-value activation encoding"),
                })
            }
            ActivationRows::K(rows) => {
                let rows = &rows[offset..extent];
                Ok(match self.encoding {
                    GgmlType::Q3K | GgmlType::IQ3S => {
                        integer_3bit_dot(self.encoding, rows, weights)
                    }
                    GgmlType::Q4K => {
                        q_min_k_dot::<Q4K_BYTES>(rows, weights, self.k_reduction, matrix_tile)
                    }
                    GgmlType::Q5K => {
                        q_min_k_dot::<Q5K_BYTES>(rows, weights, self.k_reduction, matrix_tile)
                    }
                    GgmlType::Q6K if self.k_reduction == KQuantReduction::Avx2 => {
                        q6k_dot::<8>(rows, weights, matrix_tile)
                    }
                    GgmlType::Q6K => q6k_dot::<1>(rows, weights, matrix_tile),
                    _ => unreachable!("checked 256-value activation encoding"),
                })
            }
        }
    }
}

/// Whether the scalar little-endian GGML integer-dot arithmetic is available.
pub const fn supports_packed_dot(encoding: GgmlType) -> bool {
    activation_block_geometry(encoding).is_some()
}

/// Number of input values and host payload bytes per packed activation block.
pub const fn activation_block_geometry(encoding: GgmlType) -> Option<(usize, usize)> {
    match encoding {
        GgmlType::Q5_0 | GgmlType::Q8_0 | GgmlType::IQ4NL | GgmlType::NvFp4 => {
            Some((32, std::mem::size_of::<ActivationBlock>()))
        }
        GgmlType::IQ3S | GgmlType::Q3K | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K => {
            Some((256, std::mem::size_of::<KActivationBlock>()))
        }
        _ => None,
    }
}

// Q3_K and IQ3_S each store 256 signed, group-scaled codes and one FP16 scale
// in 110 bytes. Only the integer unpacking and the scale offset differ.
fn integer_3bit_dot(encoding: GgmlType, input: &[KActivationBlock], weights: &[u8]) -> f32 {
    let mut output = 0.0;
    for (act, weight) in input.iter().zip(weights.as_chunks::<110>().0) {
        let mut dot = 0i32;
        let mut accumulate = |index: usize, code: i32| dot += i32::from(act.values[index]) * code;
        let scale = match encoding {
            GgmlType::Q3K => {
                crate::block_decode::q3k_codes(weight, |index, group_scale, code| {
                    accumulate(index, group_scale * code);
                });
                half_at(weight, 108)
            }
            GgmlType::IQ3S => {
                crate::iquant::iq3_s_codes(weight, accumulate);
                half_at(weight, 0)
            }
            _ => unreachable!("checked 3-bit encoding"),
        };
        output = (dot as f32).mul_add(act.scale * scale, output);
    }
    output
}

fn iq4_nl_dot(input: &[ActivationBlock], weight: &[u8]) -> f32 {
    use crate::iquant_tables::KVALUES_IQ4NL;
    let (blocks, _) = weight.as_chunks::<IQ4_NL_BYTES>();
    input
        .iter()
        .zip(blocks)
        .fold(0.0f32, |accumulator, (input, block)| {
            let mut dot = 0i32;
            for (position, &codes) in block[2..].iter().enumerate() {
                dot += i32::from(input.values[position])
                    * i32::from(KVALUES_IQ4NL[usize::from(codes & 0xf)]);
                dot += i32::from(input.values[position + 16])
                    * i32::from(KVALUES_IQ4NL[usize::from(codes >> 4)]);
            }
            // Accumulate the complete integer block before applying the two scales.
            (dot as f32).mul_add(half_at(block, 0) * input.scale, accumulator)
        })
}

fn nvfp4_dot(input: &[ActivationBlock], weight: &[u8]) -> Result<f32> {
    use crate::{block_decode::nvfp4_half_scale, packed_words::FP4_CODES};
    let mut accum = [0f32; 4];
    for (block, values) in weight.chunks_exact(36).zip(input.chunks_exact(2)) {
        for (group, (acc, &scale)) in accum.iter_mut().zip(&block[..4]).enumerate() {
            if scale >= 0x7f {
                return Err(Error::tensor("<dot>", "invalid NVFP4 UE4M3 scale"));
            }
            let x = &values[group / 2];
            let x = &x.values[group % 2 * 16..][..16];
            let packed = &block[4 + group * 8..][..8];
            let dot: i32 = packed
                .iter()
                .enumerate()
                .map(|(i, &byte)| {
                    i32::from(x[i]) * i32::from(FP4_CODES[usize::from(byte & 15)])
                        + i32::from(x[i + 8]) * i32::from(FP4_CODES[usize::from(byte >> 4)])
                })
                .sum();
            let scale = nvfp4_half_scale(scale) * values[group / 2].scale;
            *acc = (dot as f32).mul_add(scale, *acc);
        }
    }
    Ok((accum[0] + accum[1]) + (accum[2] + accum[3]))
}

fn q8_dot(input: &[ActivationBlock], weight: &[u8]) -> f32 {
    let (weight, _) = weight.as_chunks::<Q8_BYTES>();
    input.iter().zip(weight).fold(0.0, |sum, (input, weight)| {
        let scale = f16::from_le_bytes([weight[0], weight[1]]).to_f32();
        let values = &weight[2..];
        let integer_dot: i32 = input
            .values
            .iter()
            .zip(values)
            .map(|(&a, &w)| i32::from(a) * i32::from(w as i8))
            .sum();
        // Accumulate a whole integer block before multiplying its two scales.
        (integer_dot as f32).mul_add(input.scale * scale, sum)
    })
}

fn paired_dot<const BYTES: usize>(
    input: &[ActivationBlock],
    weight: &[u8],
    integer_lanes: impl Fn(&ActivationBlock, &[u8; BYTES]) -> [i32; 4],
) -> f32 {
    let (weight, _) = weight.as_chunks::<BYTES>();
    let (pairs, tail) = weight.as_chunks::<2>();
    let (input_pairs, input_tail) = input.as_chunks::<2>();
    // ARM reduces four lanes for the even and odd blocks independently.
    let mut lanes = [[0f32; 4]; 2];
    for (weights, inputs) in pairs.iter().zip(input_pairs) {
        for ((lanes, weight), input) in lanes.iter_mut().zip(weights).zip(inputs) {
            let scale = half_at(weight, 0) * input.scale;
            for (lane, dot) in lanes.iter_mut().zip(integer_lanes(input, weight)) {
                *lane = (dot as f32).mul_add(scale, *lane);
            }
        }
    }
    let [[a, b, c, d], [e, f, g, h]] = lanes;
    let sum = ((a + b) + (c + d)) + ((e + f) + (g + h));
    if let ([weight], [input]) = (tail, input_tail) {
        let dot = integer_lanes(input, weight).into_iter().sum::<i32>();
        (dot as f32).mul_add(half_at(weight, 0) * input.scale, sum)
    } else {
        sum
    }
}

fn q8_lanes(input: &ActivationBlock, weight: &[u8; Q8_BYTES]) -> [i32; 4] {
    let mut dots = [0; 4];
    for (position, (&input, &weight)) in input.values.iter().zip(&weight[2..]).enumerate() {
        dots[position % 16 / 4] += i32::from(input) * i32::from(weight as i8);
    }
    dots
}

fn q5_lanes(input: &ActivationBlock, weight: &[u8; Q5_BYTES]) -> [i32; 4] {
    let high = u32::from_le_bytes([weight[2], weight[3], weight[4], weight[5]]);
    let mut dots = [0i32; 4];
    for (j, &byte) in weight[6..].iter().enumerate() {
        let lo = i32::from((byte & 15) | (((high >> j) as u8 & 1) << 4)) - 16;
        let hi = i32::from((byte >> 4) | (((high >> (j + 16)) as u8 & 1) << 4)) - 16;
        dots[j / 4] += lo * i32::from(input.values[j]) + hi * i32::from(input.values[j + 16]);
    }
    dots
}

fn half_at(data: &[u8], i: usize) -> f32 {
    f16::from_le_bytes([data[i], data[i + 1]]).to_f32()
}

fn q_min_k_dot<const BYTES: usize>(
    input: &[KActivationBlock],
    weight: &[u8],
    reduction: KQuantReduction,
    matrix_tile: bool,
) -> f32 {
    let (weight, _) = weight.as_chunks::<BYTES>();
    let fifth_bit = BYTES == Q5K_BYTES;
    let quants_start = if fifth_bit { 48 } else { 16 };
    let mut sum = 0.0;
    let mut minimum = 0.0;
    for (input, weight) in input.iter().zip(weight) {
        let scale = half_at(weight, 0) * input.scale;
        let min_scale = half_at(weight, 2) * input.scale;
        let scales =
            crate::unpack_k_scale_min(weight[4..16].try_into().expect("K-block scale table"));
        let mut dots = [0; 8];
        let mut minima = [0; 8];
        for (pair, packed) in weight[quants_start..]
            .as_chunks::<32>()
            .0
            .iter()
            .enumerate()
        {
            for nibble in 0..2 {
                let group = pair * 2 + nibble;
                let (s, m) = scales[group];
                let values = &input.values[group * 32..][..32];
                let dot: i32 = packed
                    .iter()
                    .zip(values)
                    .enumerate()
                    .map(|(index, (&q, &a))| {
                        let low = (q >> (4 * nibble)) & 15;
                        let high = if fifth_bit {
                            ((weight[16 + index] >> group) & 1) << 4
                        } else {
                            0
                        };
                        i32::from(low | high) * i32::from(a)
                    })
                    .sum();
                dots[group] = i32::from(s) * dot;
                minima[group] = i32::from(m) * input.sums[group];
            }
        }
        // Each kernel places FP32 rounding boundaries around different integer partials.
        match (reduction, matrix_tile) {
            (KQuantReduction::Avx2, true) => {
                // GEMM accumulates each pair of 32-value subblocks separately.
                for (d, m) in dots
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(minima.as_chunks::<2>().0)
                {
                    sum = ((d[0] + d[1]) as f32).mul_add(scale, sum);
                    minimum = ((m[0] + m[1]) as f32).mul_add(min_scale, minimum);
                }
            }
            (KQuantReduction::Avx2, false) => {
                // GEMV makes one integer dot and one minimum per superblock.
                sum = (dots.iter().sum::<i32>() as f32).mul_add(scale, sum);
                minimum = (minima.iter().sum::<i32>() as f32).mul_add(min_scale, minimum);
            }
            (KQuantReduction::Arm(ArmKQuantReduction::DotProd8x4), _) => {
                for [lo, hi] in dots.as_chunks::<2>().0 {
                    sum = ((lo + hi) as f32).mul_add(scale, sum);
                }
                sum = (-(minima.iter().sum::<i32>() as f32)).mul_add(min_scale, sum);
            }
            (KQuantReduction::Arm(ArmKQuantReduction::I8mm8x8), true) => {
                sum = (-(minima.iter().sum::<i32>() as f32)).mul_add(min_scale, sum);
                sum = (dots.iter().sum::<i32>() as f32).mul_add(scale, sum);
            }
            (KQuantReduction::Arm(ArmKQuantReduction::I8mm8x8), false) => {
                for (pair, [lo, hi]) in dots.as_chunks::<2>().0.iter().enumerate() {
                    sum = (*lo as f32).mul_add(scale, sum);
                    sum = (*hi as f32).mul_add(scale, sum);
                    if fifth_bit {
                        let min = minima[2 * pair] + minima[2 * pair + 1];
                        sum = (-min as f32).mul_add(min_scale, sum);
                    }
                }
                if !fifth_bit {
                    sum = (-(minima.iter().sum::<i32>() as f32)).mul_add(min_scale, sum);
                }
            }
        }
    }
    sum - minimum
}

fn q6k_dot<const LANES: usize>(input: &[KActivationBlock], weight: &[u8], batched: bool) -> f32 {
    let (weight, _) = weight.as_chunks::<Q6K_BYTES>();
    let mut sums = [0.0; LANES];
    for (input, weight) in input.iter().zip(weight) {
        let scale = half_at(weight, 208) * input.scale;
        let mut dots = [0; LANES];
        for (group, &local_scale) in weight[192..208].iter().enumerate() {
            let section = group / 8;
            let part = group % 8 / 2;
            let half = group % 2;
            for lane in half * 4..(half + 1) * 4 {
                let mut group_dot = 0;
                for i in lane * 4..(lane + 1) * 4 {
                    let low = weight[section * 64 + (part % 2) * 32 + i];
                    let high = weight[128 + section * 32 + i];
                    let code = ((low >> (4 * (part / 2))) & 15) | (((high >> (part * 2)) & 3) << 4);
                    group_dot += (i32::from(code) - 32)
                        * i32::from(input.values[section * 128 + part * 32 + i]);
                }
                dots[lane % LANES] += group_dot * i32::from(local_scale as i8);
            }
        }
        // AVX2 fuses each lane separately. The single-lane ARM GEMV
        // rounds the product before it adds it to the row sum.
        for (sum, dot) in sums.iter_mut().zip(dots) {
            if LANES == 8 || batched {
                *sum = (dot as f32).mul_add(scale, *sum);
            } else {
                *sum += dot as f32 * scale;
            }
        }
    }
    match sums.as_slice() {
        [a, b, c, d, e, f, g, h] => ((a + e) + (c + g)) + ((b + f) + (d + h)),
        [sum] => *sum,
        _ => unreachable!("Q6_K has one or eight reduction lanes"),
    }
}
