//! Bounded, allocation-free scalar decoding of packed GGML blocks.
//! Equations: ggml-quants.c at 2145525a4081d66ff1a87cf43ef809f95a85ac0c.
use std::ops::Range;

use crate::{packed_words::FP4_CODES, Endian, Error, GgmlType, Result};

/// A checked block decoder writing into caller-owned F32 storage. It never expands
/// a table, allocates conversion companions or rounds scales/biases through F16.
#[derive(Debug, Clone, Copy)]
pub struct BlockDecoder {
    encoding: GgmlType,
    endian: Endian,
    values: usize,
    bytes: usize,
}
impl BlockDecoder {
    /// Maximum number of decoded scalars in one supported GGML block.
    pub const MAX_BLOCK_VALUES: usize = 256;

    /// Selects the scalar decoder for an encoding and byte order.
    pub fn new(encoding: GgmlType, endian: Endian) -> Result<Self> {
        if !matches!(
            encoding,
            GgmlType::Q2_0
                | GgmlType::Q4_0
                | GgmlType::Q4_1
                | GgmlType::Q5_0
                | GgmlType::Q5_1
                | GgmlType::Q4K
                | GgmlType::Q5K
                | GgmlType::Q6K
                | GgmlType::Q8_0
                | GgmlType::Q2K
                | GgmlType::Q3K
                | GgmlType::MxFp4
                | GgmlType::NvFp4
        ) && !encoding.is_iq()
        {
            return Err(Error::UnsupportedTensorType(encoding.code()));
        }
        let (values, bytes) = encoding.block_and_bytes()?;
        Ok(Self {
            encoding,
            endian,
            values: values as usize,
            bytes: bytes as usize,
        })
    }

    /// Exact output length. Truncated blocks and integer overflow reject before
    /// allocation or output mutation.
    pub fn output_len(self, encoded_bytes: usize) -> Result<usize> {
        if !encoded_bytes.is_multiple_of(self.bytes) {
            return Err(Error::tensor("<blocks>", "partial encoded block"));
        }
        (encoded_bytes / self.bytes)
            .checked_mul(self.values)
            .ok_or(Error::Overflow("block decoder output"))
    }

    /// Decodes only the supplied complete blocks. Scratch contains scalar locals;
    /// all decoded storage belongs to the caller and is checked before writes.
    pub fn decode_into(self, encoded: &[u8], output: &mut [f32]) -> Result<()> {
        self.decode_as(encoded, output, std::convert::identity)
    }

    fn decode_as<T>(
        self,
        encoded: &[u8],
        output: &mut [T],
        encode: impl Fn(f32) -> T,
    ) -> Result<()> {
        if self.output_len(encoded.len())? != output.len() {
            return Err(Error::tensor(
                "<blocks>",
                "decoded output length differs from encoded blocks",
            ));
        }
        if self.encoding.is_iq() {
            return crate::iquant::decode_into(self.encoding, encoded, self.endian, output, encode);
        }
        if self.encoding == GgmlType::Q8_0 {
            let (blocks, _) = encoded.as_chunks::<34>();
            let (rows, _) = output.as_chunks_mut::<32>();
            for (block, values) in blocks.iter().zip(rows) {
                let scale = self.half(block);
                for (value, &code) in values.iter_mut().zip(&block[2..]) {
                    *value = encode(scale * f32::from(code as i8));
                }
            }
            return Ok(());
        }
        if self.encoding == GgmlType::NvFp4
            && encoded
                .chunks_exact(self.bytes)
                .any(|block| block[..4].iter().any(|&scale| scale >= 0x7f))
        {
            return Err(Error::tensor("<blocks>", "invalid NVFP4 UE4M3 scale"));
        }
        for (block, output) in encoded
            .chunks_exact(self.bytes)
            .zip(output.chunks_exact_mut(self.values))
        {
            self.block(block, output, &encode);
        }
        Ok(())
    }

    /// Decodes complete blocks into packed F32 bytes in the requested output byte order.
    /// The destination can be unaligned and must hold exactly the decoded extent.
    pub fn decode_bytes_into(
        self,
        encoded: &[u8],
        output: &mut [u8],
        endian: Endian,
    ) -> Result<()> {
        let (words, tail) = output.as_chunks_mut::<4>();
        if !tail.is_empty() {
            return Err(Error::tensor(
                "<blocks>",
                "decoded byte length differs from encoded blocks",
            ));
        }
        match endian {
            Endian::Little => self.decode_as(encoded, words, f32::to_le_bytes),
            Endian::Big => self.decode_as(encoded, words, f32::to_be_bytes),
        }
    }

    /// Borrows packed storage as a flat sequence of physical rows. Each row
    /// contains whole blocks and the supplied extent must match the bytes exactly.
    pub fn packed_rows(
        self,
        encoded: &[u8],
        physical_rows: usize,
        columns: usize,
    ) -> Result<PackedRows<'_>> {
        if columns == 0 || !columns.is_multiple_of(self.values) {
            return Err(Error::tensor(
                "<blocks>",
                "packed row requires whole blocks",
            ));
        }
        let row_bytes = (columns / self.values)
            .checked_mul(self.bytes)
            .ok_or(Error::Overflow("packed row bytes"))?;
        let expected = physical_rows
            .checked_mul(row_bytes)
            .ok_or(Error::Overflow("packed storage bytes"))?;
        if encoded.len() != expected {
            return Err(Error::tensor(
                "<blocks>",
                "packed storage differs from row geometry",
            ));
        }
        Ok(PackedRows {
            decoder: self,
            encoded,
            physical_rows,
            row_bytes,
        })
    }

    fn half(self, bytes: &[u8]) -> f32 {
        half::f16::from_bits(self.endian.u16([bytes[0], bytes[1]])).to_f32()
    }
    fn block<T>(self, b: &[u8], y: &mut [T], encode: &impl Fn(f32) -> T) {
        match self.encoding {
            GgmlType::Q2_0 => {
                let scale = self.half(b);
                for (value, code) in y.as_chunks_mut::<4>().0.iter_mut().zip(&b[2..]) {
                    for (shift, output) in value.iter_mut().enumerate() {
                        let code = (code >> (shift * 2)) & 3;
                        *output = encode(scale * (f32::from(code) - 1.0));
                    }
                }
            }
            GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 => {
                let d = self.half(b);
                let asymmetric = matches!(self.encoding, GgmlType::Q4_1 | GgmlType::Q5_1);
                let q5 = matches!(self.encoding, GgmlType::Q5_0 | GgmlType::Q5_1);
                let high_offset = if asymmetric { 4 } else { 2 };
                let offset = high_offset + if q5 { 4 } else { 0 };
                let high = if q5 {
                    self.endian.u32(
                        b[high_offset..high_offset + 4]
                            .try_into()
                            .expect("block length"),
                    )
                } else {
                    0
                };
                let bias = if asymmetric { self.half(&b[2..]) } else { 0. };
                let codes = &b[offset..][..16];
                let y = &mut y[..32];
                let decode = |index: usize, nibble: u8| {
                    let code = i32::from(nibble) | (((high >> index) & 1) as i32 * 16);
                    encode(if asymmetric {
                        d * code as f32 + bias
                    } else {
                        d * (code - if q5 { 16 } else { 8 }) as f32
                    })
                };
                for (i, &byte) in codes.iter().enumerate() {
                    y[i] = decode(i, byte & 15);
                    y[i + 16] = decode(i + 16, byte >> 4);
                }
            }
            GgmlType::Q4K | GgmlType::Q5K => {
                let q5 = self.encoding == GgmlType::Q5K;
                let d = self.half(b);
                let dm = self.half(&b[2..]);
                let scales = unpack_k_scale_min(b[4..16].try_into().expect("K-block scale table"));
                // Q5_K stores one high bit per group in each of these 32 bytes.
                let high = &b[16..48];
                let qs = &b[if q5 { 48 } else { 16 }..];
                for (g, (sc, min)) in scales.into_iter().enumerate() {
                    let scale = d * sc as f32;
                    let minimum = dm * min as f32;
                    let group = &qs[(g / 2) * 32..][..32];
                    let values = &mut y[g * 32..][..32];
                    for i in 0..32 {
                        let low = (group[i] >> (g % 2 * 4)) & 15;
                        let code = if q5 {
                            low | (((high[i] >> g) & 1) << 4)
                        } else {
                            low
                        };
                        values[i] = encode(scale * code as f32 - minimum);
                    }
                }
            }
            GgmlType::Q6K => {
                let b = &b[..210];
                let y = &mut y[..256];
                let d = self.half(&b[208..]);
                for section in 0..2 {
                    for part in 0..4 {
                        for i in 0..32 {
                            let low = b[section * 64 + (part % 2) * 32 + i];
                            let code = (if part < 2 { low & 15 } else { low >> 4 })
                                | (((b[128 + section * 32 + i] >> (part * 2)) & 3) << 4);
                            let sc = b[192 + section * 8 + part * 2 + i / 16] as i8;
                            y[section * 128 + part * 32 + i] =
                                encode(d * sc as f32 * (i32::from(code) - 32) as f32);
                        }
                    }
                }
            }
            GgmlType::Q2K => {
                let d = self.half(&b[80..]);
                let dm = self.half(&b[82..]);
                for group in 0..16 {
                    let scale = d * f32::from(b[group] & 15);
                    let minimum = dm * f32::from(b[group] >> 4);
                    let offset = 16 + (group / 8) * 32 + (group % 2) * 16;
                    let shift = ((group % 8) / 2) * 2;
                    for i in 0..16 {
                        let code = (b[offset + i] >> shift) & 3;
                        y[group * 16 + i] = encode(scale * f32::from(code) - minimum);
                    }
                }
            }
            GgmlType::Q3K => {
                let scale = self.half(&b[108..]);
                q3k_codes(b, |index, group_scale, code| {
                    // Scaling the group first preserves the sign of decoded zeros.
                    y[index] = encode((scale * group_scale as f32) * code as f32);
                });
            }
            GgmlType::MxFp4 => {
                // Pinned GGML uses doubled FP4 integers and a halved E8M0
                // scale, including exponents 0/1/255. Byte order is irrelevant.
                for i in 0..16 {
                    y[i] = encode(crate::packed_words::mxfp4_value(b[i + 1] & 15, b[0]));
                    y[i + 16] = encode(crate::packed_words::mxfp4_value(b[i + 1] >> 4, b[0]));
                }
            }
            GgmlType::NvFp4 => {
                // Each 16-value group has its own unsigned E4M3 scale.
                // FP4_CODES doubles the code values, so halve the scale.
                for (group, &scale) in b[..4].iter().enumerate() {
                    let d = nvfp4_half_scale(scale);
                    for (i, &codes) in b[4 + group * 8..][..8].iter().enumerate() {
                        y[group * 16 + i] =
                            encode(d * f32::from(FP4_CODES[usize::from(codes & 15)]));
                        y[group * 16 + i + 8] =
                            encode(d * f32::from(FP4_CODES[usize::from(codes >> 4)]));
                    }
                }
            }
            _ => unreachable!("checked decoder encoding"),
        }
    }
}

/// Visits each weight's index, signed six-bit group scale and signed three-bit code.
pub(crate) fn q3k_codes(block: &[u8], mut emit: impl FnMut(usize, i32, i32)) {
    for group in 0..16 {
        let low_scale = (block[96 + group % 8] >> (4 * (group / 8))) & 15;
        let high_scale = (block[104 + group % 4] >> (2 * (group / 4))) & 3;
        let scale = i32::from(low_scale | high_scale << 4) - 32;
        let offset = 32 + (group / 8) * 32 + (group % 2) * 16;
        let shift = ((group % 8) / 2) * 2;
        for i in 0..16 {
            let low = (block[offset + i] >> shift) & 3;
            let high = block[(group % 2) * 16 + i] & (1 << (group / 2));
            let code = i32::from(low) - if high == 0 { 4 } else { 0 };
            emit(group * 16 + i, scale, code);
        }
    }
}

/// Checked borrowed storage for bounded packed row decoding.
pub struct PackedRows<'a> {
    decoder: BlockDecoder,
    encoded: &'a [u8],
    physical_rows: usize,
    row_bytes: usize,
}

impl PackedRows<'_> {
    /// Contracts one original weight row with an FP32 activation row in column order.
    /// Products accumulate with fused multiply-add. The only decoded
    /// storage is the caller's workspace.
    pub fn dot_row(&self, row: usize, input: &[f32], workspace: &mut [f32]) -> Result<f32> {
        let columns = self.row_bytes / self.decoder.bytes * self.decoder.values;
        if input.len() != columns {
            return Err(Error::tensor(
                "<blocks>",
                "packed dot input width differs from row",
            ));
        }
        let mut sum = 0.0;
        self.visit_row_blocks(row, workspace, |column, weights| {
            for (&activation, &weight) in input[column..].iter().zip(weights) {
                sum = activation.mul_add(weight, sum);
            }
        })?;
        Ok(sum)
    }

    /// Calls the consumer in column order with one decoded block at a time.
    /// Requires caller-owned workspace for one block, independent of matrix dimensions.
    pub fn visit_row_blocks(
        &self,
        row: usize,
        workspace: &mut [f32],
        mut consume: impl FnMut(usize, &[f32]),
    ) -> Result<()> {
        self.visit_row_group(row, [workspace], |column, [block]| consume(column, block))
    }

    /// Visits the same block of several adjacent rows together, in column order.
    /// The caller supplies one workspace per row, each holding at least one
    /// block. A larger workspace permits batching Q8_0 conversions within
    /// [`BlockDecoder::MAX_BLOCK_VALUES`]. The consumer still sees exactly
    /// one original block per row, preserving block reduction boundaries.
    pub fn visit_row_group<const ROWS: usize>(
        &self,
        first: usize,
        mut workspaces: [&mut [f32]; ROWS],
        mut consume: impl FnMut(usize, [&[f32]; ROWS]),
    ) -> Result<()> {
        if ROWS == 0 || first > self.physical_rows || ROWS > self.physical_rows - first {
            return Err(Error::tensor(
                "<blocks>",
                "packed row group is empty or exceeds storage",
            ));
        }
        let available = workspaces.iter().map(|w| w.len()).min().unwrap_or_default();
        let block = self.decoder.values;
        if available < block {
            return Err(Error::tensor(
                "<blocks>",
                format!(
                    "one {:?} block requires {} F32 values, workspace has {available}",
                    self.decoder.encoding, block
                ),
            ));
        }
        let batch = if self.decoder.encoding == GgmlType::Q8_0 {
            available.min(BlockDecoder::MAX_BLOCK_VALUES) / block
        } else {
            1
        };
        let rows = &self.encoded[first * self.row_bytes..(first + ROWS) * self.row_bytes];
        let mut column = 0;
        for start in (0..self.row_bytes).step_by(self.decoder.bytes * batch) {
            let bytes = (self.row_bytes - start).min(self.decoder.bytes * batch);
            let values = bytes / self.decoder.bytes * block;
            for (row, scratch) in rows.chunks_exact(self.row_bytes).zip(&mut workspaces) {
                self.decoder
                    .decode_into(&row[start..start + bytes], &mut scratch[..values])?;
            }
            for at in (0..values).step_by(block) {
                consume(column, workspaces.each_ref().map(|w| &w[at..at + block]));
                column += block;
            }
        }
        Ok(())
    }

    /// Decodes one physical row into an exactly sized FP32 destination.
    pub fn decode_row(&self, row: usize, output: &mut [f32]) -> Result<()> {
        let end = row
            .checked_add(1)
            .ok_or(Error::Overflow("packed row index"))?;
        self.decode_rows(row..end, output)
    }

    /// Decodes a contiguous physical row range into an exactly sized destination.
    /// Bytes outside the selected range are left encoded.
    pub fn decode_rows(&self, rows: Range<usize>, output: &mut [f32]) -> Result<()> {
        if rows.start > rows.end || rows.end > self.physical_rows {
            return Err(Error::tensor(
                "<blocks>",
                "packed row range exceeds storage",
            ));
        }
        // The constructor checked the entire physical extent.
        let encoded = &self.encoded[rows.start * self.row_bytes..rows.end * self.row_bytes];
        self.decoder.decode_into(encoded, output)
    }
}

/// Extracts the eight six-bit scale/min pairs shared by Q4_K and Q5_K blocks.
pub fn unpack_k_scale_min(table: &[u8; 12]) -> [(u8, u8); 8] {
    std::array::from_fn(|group| {
        if group < 4 {
            (table[group] & 63, table[group + 4] & 63)
        } else {
            let packed = table[group + 4];
            (
                (packed & 15) | ((table[group - 4] >> 6) << 4),
                (packed >> 4) | ((table[group] >> 6) << 4),
            )
        }
    })
}

pub(crate) fn nvfp4_half_scale(scale: u8) -> f32 {
    let exponent = u32::from(scale >> 3);
    let mantissa = f32::from(scale & 7);
    if exponent == 0 {
        mantissa / 1024.0
    } else {
        let half_scale_exponent = exponent + 127 - 7 - 1;
        (1.0 + mantissa / 8.0) * f32::from_bits(half_scale_exponent << 23)
    }
}
