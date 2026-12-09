//! Element types and their device-side representation.

use std::fmt;

use crate::memory::Pod;

/// Element types of device buffers and kernel instantiations.
///
/// `BF16` is stored and passed to kernels as raw `unsigned short` bits and
/// `Bool` as one byte holding 0 or 1, because hipRTC offers neither
/// `hip_bf16.h` nor a usable `bool` storage convention across host and
/// device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DType {
    F32,
    F16,
    BF16,
    F64,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    Bool,
}

impl DType {
    pub const ALL: [DType; 13] = [
        DType::F32,
        DType::F16,
        DType::BF16,
        DType::F64,
        DType::I8,
        DType::I16,
        DType::I32,
        DType::I64,
        DType::U8,
        DType::U16,
        DType::U32,
        DType::U64,
        DType::Bool,
    ];

    /// The floating-point types with 32-bit accumulation used by GEMM.
    pub const GEMM: [DType; 3] = [DType::F32, DType::F16, DType::BF16];

    /// Bytes per element.
    pub const fn size(self) -> usize {
        match self {
            Self::I8 | Self::U8 | Self::Bool => 1,
            Self::F16 | Self::BF16 | Self::I16 | Self::U16 => 2,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F64 | Self::I64 | Self::U64 => 8,
        }
    }

    /// Alignment in bytes, equal to the size for every element type.
    pub const fn align(self) -> usize {
        self.size()
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::F64 => "f64",
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::Bool => "bool",
        }
    }

    /// The storage type in kernel sources, as defined by [`DEVICE_PRELUDE`].
    pub const fn device_type(self) -> &'static str {
        match self {
            Self::F32 => "float",
            Self::F16 => "_Float16",
            Self::BF16 => "saferocm_bf16",
            Self::F64 => "double",
            Self::I8 => "signed char",
            Self::I16 => "short",
            Self::I32 => "int",
            Self::I64 => "long long",
            Self::U8 => "unsigned char",
            Self::U16 => "unsigned short",
            Self::U32 => "unsigned int",
            Self::U64 => "unsigned long long",
            Self::Bool => "saferocm_bool",
        }
    }

    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F16 | Self::BF16 | Self::F64)
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Host element types and their [`DType`]. `Bool` elements are handled on
/// the host as `u8` holding 0 or 1, which maps to [`DType::U8`] here.
pub trait Element: Pod {
    const DTYPE: DType;
}

macro_rules! element {
    ($($ty:ty => $dtype:ident),* $(,)?) => { $(
        impl Element for $ty {
            const DTYPE: DType = DType::$dtype;
        }
    )* };
}
element!(
    f32 => F32,
    half::f16 => F16,
    half::bf16 => BF16,
    f64 => F64,
    i8 => I8,
    i16 => I16,
    i32 => I32,
    i64 => I64,
    u8 => U8,
    u16 => U16,
    u32 => U32,
    u64 => U64,
);

/// Device-side definitions shared by every templated kernel.
///
/// hipRTC provides neither `hip_fp16.h` nor `hip_bf16.h`. F16 uses the
/// compiler's `_Float16`; BF16 is `saferocm_bf16` raw bits, converted to
/// `float` by widening and from `float` with round-to-nearest-even (NaN
/// stays a quiet NaN). For every dtype `<name>` there are
/// `saferocm_<name>_to_f32` and `saferocm_<name>_from_f32`; `bool` converts
/// any non-zero value to 1.
pub const DEVICE_PRELUDE: &str = r#"
typedef unsigned short saferocm_bf16;
typedef unsigned char saferocm_bool;
__device__ inline float saferocm_bf16_to_f32(saferocm_bf16 x) {
    return __builtin_bit_cast(float, (unsigned int)x << 16);
}
__device__ inline saferocm_bf16 saferocm_bf16_from_f32(float f) {
    unsigned int bits = __builtin_bit_cast(unsigned int, f);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return (saferocm_bf16)((bits >> 16) | 0x40u);
    }
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (saferocm_bf16)(bits >> 16);
}
__device__ inline float saferocm_bool_to_f32(saferocm_bool x) { return x != 0 ? 1.0f : 0.0f; }
__device__ inline saferocm_bool saferocm_bool_from_f32(float x) { return x != 0.0f ? 1 : 0; }
#define SAFEROCM_PLAIN_CONVERSIONS(name, type) \
    __device__ inline float saferocm_##name##_to_f32(type x) { return (float)x; } \
    __device__ inline type saferocm_##name##_from_f32(float x) { return (type)x; }
SAFEROCM_PLAIN_CONVERSIONS(f32, float)
SAFEROCM_PLAIN_CONVERSIONS(f16, _Float16)
SAFEROCM_PLAIN_CONVERSIONS(f64, double)
SAFEROCM_PLAIN_CONVERSIONS(i8, signed char)
SAFEROCM_PLAIN_CONVERSIONS(i16, short)
SAFEROCM_PLAIN_CONVERSIONS(i32, int)
SAFEROCM_PLAIN_CONVERSIONS(i64, long long)
SAFEROCM_PLAIN_CONVERSIONS(u8, unsigned char)
SAFEROCM_PLAIN_CONVERSIONS(u16, unsigned short)
SAFEROCM_PLAIN_CONVERSIONS(u32, unsigned int)
SAFEROCM_PLAIN_CONVERSIONS(u64, unsigned long long)
#undef SAFEROCM_PLAIN_CONVERSIONS
"#;
