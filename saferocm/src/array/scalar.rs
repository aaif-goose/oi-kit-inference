//! Host scalars and their conversion to element bits, following the same
//! casting rules as the device kernels.

use half::{bf16, f16};

use crate::dtype::DType;

/// A host value to fill an array with or to combine with one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scalar {
    F64(f64),
    I64(i64),
    U64(u64),
    Bool(bool),
}

impl From<f64> for Scalar {
    fn from(value: f64) -> Self {
        Self::F64(value)
    }
}

impl From<f32> for Scalar {
    fn from(value: f32) -> Self {
        Self::F64(f64::from(value))
    }
}

impl From<i64> for Scalar {
    fn from(value: i64) -> Self {
        Self::I64(value)
    }
}

impl From<u64> for Scalar {
    fn from(value: u64) -> Self {
        Self::U64(value)
    }
}

impl From<bool> for Scalar {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

/// Rounds `x` to `f32` toward zero and sets the last bit when inexact
/// ("round to odd"). Rounding that result once more to a format with at
/// least two fewer significand bits equals rounding `x` directly.
fn f64_to_f32_odd(x: f64) -> f32 {
    let f = x as f32;
    if x.is_nan() || f64::from(f) == x {
        return f;
    }
    let mut bits = f.to_bits();
    if f64::from(f).abs() > x.abs() {
        bits -= 1;
    }
    f32::from_bits(bits | 1)
}

fn u64_to_f32_odd(m: u64) -> f32 {
    if m < 1 << 24 {
        return m as f32;
    }
    let shift = 40 - m.leading_zeros();
    let mut kept = m >> shift;
    if m & ((1 << shift) - 1) != 0 {
        kept |= 1;
    }
    kept as f32 * f32::from_bits((127 + shift) << 23)
}

fn i64_to_f32_odd(x: i64) -> f32 {
    let r = u64_to_f32_odd(x.unsigned_abs());
    if x < 0 {
        -r
    } else {
        r
    }
}

impl Scalar {
    /// The element bits of this value cast to `dtype`, in the low
    /// `dtype.size()` bytes. Follows the array casting rules (see the crate
    /// README): round-to-nearest-even with a single rounding into float
    /// types, saturation with NaN to 0 from floats into integers, wrapping
    /// between integers, and nonzero to 1 into Bool.
    pub fn to_bits(self, dtype: DType) -> u64 {
        match self {
            Self::F64(x) => float_bits(x, dtype),
            Self::I64(v) => int_bits(v as u64, i64_to_f32_odd(v), v as f64, v as f32, dtype),
            Self::U64(v) => int_bits(v, u64_to_f32_odd(v), v as f64, v as f32, dtype),
            Self::Bool(b) => {
                let one = f32::from(u8::from(b));
                int_bits(u64::from(b), one, f64::from(one), one, dtype)
            }
        }
    }
}

fn float_bits(x: f64, dtype: DType) -> u64 {
    match dtype {
        DType::F32 => u64::from((x as f32).to_bits()),
        DType::F16 => u64::from(f16::from_f32(f64_to_f32_odd(x)).to_bits()),
        DType::BF16 => u64::from(bf16::from_f32(f64_to_f32_odd(x)).to_bits()),
        DType::F64 => x.to_bits(),
        DType::I8 => x as i8 as u8 as u64,
        DType::I16 => x as i16 as u16 as u64,
        DType::I32 => x as i32 as u32 as u64,
        DType::I64 => x as i64 as u64,
        DType::U8 => u64::from(x as u8),
        DType::U16 => u64::from(x as u16),
        DType::U32 => u64::from(x as u32),
        DType::U64 => x as u64,
        DType::Bool => u64::from(x != 0.0),
    }
}

/// `bits` is the two's-complement value; `odd`, `wide` and `narrow` are its
/// round-to-odd `f32`, its `f64` and its `f32` conversions.
fn int_bits(bits: u64, odd: f32, wide: f64, narrow: f32, dtype: DType) -> u64 {
    match dtype {
        DType::F32 => u64::from(narrow.to_bits()),
        DType::F16 => u64::from(f16::from_f32(odd).to_bits()),
        DType::BF16 => u64::from(bf16::from_f32(odd).to_bits()),
        DType::F64 => wide.to_bits(),
        DType::Bool => u64::from(bits != 0),
        other => bits & mask(other.size()),
    }
}

fn mask(bytes: usize) -> u64 {
    if bytes >= 8 {
        u64::MAX
    } else {
        (1u64 << (bytes * 8)) - 1
    }
}
