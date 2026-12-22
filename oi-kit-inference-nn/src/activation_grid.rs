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
