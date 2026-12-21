//! Products with matrices stored as packed quantisation blocks (the GGML
//! block formats GGUF files use), without a dense copy of the matrix.
//!
//! A packed matrix is a U8 array `[rows, row_bytes]` whose rows are whole
//! blocks of one [`BlockFormat`]; row `j` holds `columns` values, `columns`
//! a multiple of the format's block length. Rows may have any byte stride;
//! bytes within a row are contiguous.
//!
//! Numeric rule: every weight is first decoded to the F32 value the
//! reference decoder (ggml-quants.c, as in `oi-kit-inference-gguf`'s
//! `BlockDecoder`) produces: binary16 scales widened exactly, then the
//! format's products and differences each rounded to F32, in the
//! reference's order (for example `(d * sc) * code - dmin * m` for Q4_K,
//! `(d * sc) * (code - 32)` for Q6_K), with no contraction into fused
//! operations. Products with F32 activations are then accumulated in F32
//! with one fused multiply-add each, `acc = fma(x, w, acc)`, so a product
//! equals the dense F32 product with the decoded matrix up to summation
//! order. The output is rounded once; a bias is added to the F32 sum with
//! one more rounding, as the dense projection does.
//!
//! Summation order of [`Gemm::packed_linear`]'s direct kernel: a row's
//! blocks are cut into units (one block of the 32-value formats, a quarter
//! of a 256-value block otherwise). Lane `l` of the row's `lanes` lanes
//! takes the units `u` with `u % lanes == l` in ascending order and folds
//! their values in the unit order of the format (ascending position, except
//! Q4_K and Q5_K, whose units hold two 32-value groups, low then high, and
//! Q6_K, whose units hold four 16-value runs 32 positions apart, in
//! ascending order), starting from `-0`. The lanes merge pairwise, lane `i`
//! adding lane `i + s` for `s = lanes / 2, ..., 1`. `lanes` is the row's
//! unit count rounded up to a power of two, at most [`DIRECT_LANES`] (32),
//! so a result depends only on the format and the width, on every device.
//!
//! Shape classes, by the input row count alone: inputs that one pass of
//! the direct kernel takes (at most [`DIRECT_ROWS`] rows, the rows its
//! largest instantiation holds accumulators for) run the direct kernel,
//! which reads every block once for all input rows (decode, and the few
//! rows of a verification step). More rows would need a second pass that
//! decodes every block again, so they decode the matrix once, in row tiles
//! of at most [`DEQUANTIZED_TILE_BYTES`], into a transient F32 workspace
//! and run the dense product on each tile, whose summation order is the
//! dense product's. A tile of one row of a matrix of several rows is
//! multiplied as a many-row product, as the whole matrix would be: under
//! [`GemmPolicy::Auto`] it does not take the matrix-vector kernel. The
//! boundary is structural, not a measured crossover;
//! its speed at other matrix sizes is not part of the rule. The two
//! classes sum in different orders: a row's result is the same for any
//! count of 1 to `DIRECT_ROWS` rows, but not bit-equal between a launch of
//! `DIRECT_ROWS` rows and one of more.

use std::sync::OnceLock;

use crate::completion::Completion;
use crate::dtype::DType;
use crate::error::{mul, Error, Result};
use crate::gemm::{Gemm, GemmPath, GemmPolicy};
use crate::kernel::{
    KernelArgs, KernelCompiler, KernelSource, KernelValue, LaunchConfig, TemplateArg,
};
use crate::kernels::{instantiated, SourceTable};
use crate::stream::Stream;

use super::{blocks_per_multiprocessor, eight_wavefronts, element_count, Array};

/// The input rows one pass of the direct kernel takes: its largest
/// instantiation, whose lanes hold one accumulator and one activation
/// chunk per row. Inputs of more rows would decode every block again per
/// pass, so they decode the matrix once into tiles instead.
pub const DIRECT_ROWS: usize = 8;

/// The most lanes of one output of the direct kernel: at most the
/// wavefront size of every HIP device, so the lanes merge by shuffles
/// within one wavefront everywhere.
pub const DIRECT_LANES: u32 = 32;

/// The largest F32 workspace one dequantised row tile takes (unless a
/// single row is larger).
pub const DEQUANTIZED_TILE_BYTES: usize = 64 << 20;

/// A block format of packed matrices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlockFormat {
    /// 32 values: binary16 scale `d`, 4-bit codes; `d * (code - 8)`.
    Q4_0,
    /// 32 values: scale `d` and offset `m`, 4-bit codes; `d * code + m`.
    Q4_1,
    /// 32 values: scale `d`, 5-bit codes; `d * (code - 16)`.
    Q5_0,
    /// 32 values: scale `d` and offset `m`, 5-bit codes; `d * code + m`.
    Q5_1,
    /// 32 values: scale `d`, signed 8-bit codes; `d * code`.
    Q8_0,
    /// 256 values in eight groups with 6-bit scales and minimums, 4-bit
    /// codes; `(d * sc) * code - dmin * m`.
    Q4K,
    /// As Q4_K with 5-bit codes.
    Q5K,
    /// 256 values in sixteen groups with signed 8-bit scales, 6-bit codes;
    /// `(d * sc) * (code - 32)`.
    Q6K,
    /// 256 values in sixteen groups with 4-bit scales and minimums, 2-bit
    /// codes; `(d * sc) * code - dmin * m`.
    Q2K,
    /// 256 values in sixteen groups with signed 6-bit scales, 3-bit codes
    /// (two low bits and a high-bit mask); `(d * sc) * code`.
    Q3K,
}

impl BlockFormat {
    pub const ALL: [BlockFormat; 10] = [
        Self::Q4_0,
        Self::Q4_1,
        Self::Q5_0,
        Self::Q5_1,
        Self::Q8_0,
        Self::Q4K,
        Self::Q5K,
        Self::Q6K,
        Self::Q2K,
        Self::Q3K,
    ];

    /// Values per block.
    pub const fn block_values(self) -> usize {
        match self {
            Self::Q4K | Self::Q5K | Self::Q6K | Self::Q2K | Self::Q3K => 256,
            _ => 32,
        }
    }

    /// Bytes per block.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q2K => 84,
            Self::Q3K => 110,
        }
    }

    /// Units (see the module documentation) per block.
    const fn units_per_block(self) -> usize {
        match self {
            Self::Q4K | Self::Q5K | Self::Q6K | Self::Q2K | Self::Q3K => 4,
            _ => 1,
        }
    }

    /// The format's index in the kernel source (`FMT`).
    const fn code(self) -> i64 {
        match self {
            Self::Q4_0 => 0,
            Self::Q4_1 => 1,
            Self::Q5_0 => 2,
            Self::Q5_1 => 3,
            Self::Q8_0 => 4,
            Self::Q4K => 5,
            Self::Q5K => 6,
            Self::Q6K => 7,
            Self::Q2K => 8,
            Self::Q3K => 9,
        }
    }

    /// Whether the kernels may read block fields with 16-byte loads when
    /// rows start 16-byte aligned: every block length is a multiple of 16
    /// and the fields read that way start at multiples of 16.
    const fn wide_loads(self) -> bool {
        matches!(self, Self::Q4K | Self::Q5K)
    }

    /// Bytes of a row of `columns` values, or an error when `columns` is
    /// not a positive multiple of the block length.
    pub fn row_bytes(self, columns: usize) -> Result<usize> {
        let values = self.block_values();
        if columns == 0 || !columns.is_multiple_of(values) {
            return Err(Error::InvalidArgument(format!(
                "{self:?} rows hold whole blocks of {values} values, not {columns}"
            )));
        }
        mul(columns / values, self.block_bytes(), "packed row bytes")
    }
}

const PACKED_COMMON: &str = r#"
#pragma clang fp contract(off)
typedef unsigned char saferocm_u8;
typedef unsigned short saferocm_u16;
typedef unsigned int saferocm_u4 __attribute__((ext_vector_type(4)));
/* Binary16 bits widened exactly; a NaN becomes the quiet NaN with its
   payload, as the host conversion does. */
__device__ inline float saferocm_half(unsigned int h) {
    const unsigned int sign = (h & 0x8000u) << 16;
    const unsigned int exponent = (h >> 10) & 0x1fu;
    const unsigned int mantissa = h & 0x3ffu;
    if (exponent == 0x1fu) {
        return __builtin_bit_cast(float,
            sign | 0x7f800000u | (mantissa != 0u ? 0x00400000u : 0u) | (mantissa << 13));
    }
    if (exponent == 0u) {
        const float magnitude = (float)mantissa * 5.9604644775390625e-8f;
        return sign != 0u ? -magnitude : magnitude;
    }
    return __builtin_bit_cast(float, sign | ((exponent + 112u) << 23) | (mantissa << 13));
}
__device__ inline unsigned int saferocm_ld16(const saferocm_u8* __restrict__ p) {
    return *(const saferocm_u16*)p;
}
/* BYTES bytes (a multiple of 4) from `p` into little-endian words: with
   WIDE one 16-byte load per 16 bytes (p 16-byte aligned), otherwise
   two-byte loads (every block field starts at an even offset). */
template <int BYTES, int WIDE>
__device__ inline void saferocm_load(const saferocm_u8* __restrict__ p, unsigned int* w) {
    if (WIDE) {
        _Pragma("unroll") for (int k = 0; k < BYTES / 16; ++k) {
            const saferocm_u4 v = ((const saferocm_u4*)p)[k];
            w[4 * k] = v.x;
            w[4 * k + 1] = v.y;
            w[4 * k + 2] = v.z;
            w[4 * k + 3] = v.w;
        }
    } else {
        const saferocm_u16* h = (const saferocm_u16*)p;
        _Pragma("unroll") for (int k = 0; k < BYTES / 4; ++k) {
            w[k] = (unsigned int)h[2 * k] | ((unsigned int)h[2 * k + 1] << 16);
        }
    }
}
#define SAFEROCM_BYTE(w, i) (((w)[(i) >> 2] >> (((i) & 3) * 8)) & 0xffu)

#if FMT <= 4
#define UV 32
#define UPB 1
#define BV 32
#define POS(p, v) (v)
#else
#define UV 64
#define UPB 4
#define BV 256
#if FMT == 7
/* Q6_K unit p: section p / 2, half p % 2; value v = 16 * part + i. */
#define POS(p, v) (((p) >> 1) * 128 + ((v) >> 4) * 32 + ((p) & 1) * 16 + ((v) & 15))
#else
#define POS(p, v) ((p) * 64 + (v))
#endif
#endif

#if FMT == 0
#define BB 18
#elif FMT == 1
#define BB 20
#elif FMT == 2
#define BB 22
#elif FMT == 3
#define BB 24
#elif FMT == 4
#define BB 34
#elif FMT == 5
#define BB 144
#elif FMT == 6
#define BB 176
#elif FMT == 7
#define BB 210
#elif FMT == 8
#define BB 84
#else
#define BB 110
#endif

/* Formats whose decode leaves room for a second unit's loads in flight:
   a lane's loop over its units is unrolled by two (the fold order is
   unchanged). */
#define UNROLL_UNITS (FMT == 6)

#if FMT == 5 || FMT == 6
/* The six-bit scale and minimum of group g of a Q4_K/Q5_K scale table. */
__device__ inline void saferocm_scale_min(const unsigned int* t, int g, unsigned int* sc, unsigned int* m) {
    if (g < 4) {
        *sc = SAFEROCM_BYTE(t, g) & 63u;
        *m = SAFEROCM_BYTE(t, g + 4) & 63u;
    } else {
        const unsigned int packed = SAFEROCM_BYTE(t, g + 4);
        *sc = (packed & 15u) | ((SAFEROCM_BYTE(t, g - 4) >> 6) << 4);
        *m = (packed >> 4) | ((SAFEROCM_BYTE(t, g) >> 6) << 4);
    }
}
#endif

/* The UV decoded values of unit p of the block at b, in unit order. */
__device__ inline void saferocm_unit(const saferocm_u8* __restrict__ b, int p, float* w) {
#if FMT == 4
    const float d = saferocm_half(saferocm_ld16(b));
    unsigned int q[8];
    saferocm_load<32, 0>(b + 2, q);
    _Pragma("unroll") for (int i = 0; i < 32; ++i) {
        w[i] = d * (float)(int)(signed char)SAFEROCM_BYTE(q, i);
    }
#elif FMT <= 3
#define ASYM (FMT == 1 || FMT == 3)
#define Q5 (FMT == 2 || FMT == 3)
    const float d = saferocm_half(saferocm_ld16(b));
#if ASYM
    const float m = saferocm_half(saferocm_ld16(b + 2));
#endif
#if Q5
    const unsigned int high = saferocm_ld16(b + (ASYM ? 4 : 2)) | (saferocm_ld16(b + (ASYM ? 6 : 4)) << 16);
#else
    const unsigned int high = 0u;
#endif
    unsigned int q[4];
    saferocm_load<16, 0>(b + (ASYM ? 4 : 2) + (Q5 ? 4 : 0), q);
    _Pragma("unroll") for (int j = 0; j < 16; ++j) {
        const unsigned int byte = SAFEROCM_BYTE(q, j);
        const int lo = (int)((byte & 15u) | (Q5 ? ((high >> j) & 1u) << 4 : 0u));
        const int hi = (int)((byte >> 4) | (Q5 ? ((high >> (j + 16)) & 1u) << 4 : 0u));
#if ASYM
        w[j] = d * (float)lo + m;
        w[j + 16] = d * (float)hi + m;
#else
        w[j] = d * (float)(lo - (Q5 ? 16 : 8));
        w[j + 16] = d * (float)(hi - (Q5 ? 16 : 8));
#endif
    }
#elif FMT == 5 || FMT == 6
    const float d = saferocm_half(saferocm_ld16(b));
    const float dm = saferocm_half(saferocm_ld16(b + 2));
    unsigned int t[3];
    saferocm_load<12, 0>(b + 4, t);
    unsigned int sc0, m0, sc1, m1;
    saferocm_scale_min(t, 2 * p, &sc0, &m0);
    saferocm_scale_min(t, 2 * p + 1, &sc1, &m1);
    const float s0 = d * (float)sc0;
    const float n0 = dm * (float)m0;
    const float s1 = d * (float)sc1;
    const float n1 = dm * (float)m1;
    unsigned int q[8];
    saferocm_load<32, VEC>(b + (FMT == 6 ? 48 : 16) + p * 32, q);
#if FMT == 6
    unsigned int h[8];
    saferocm_load<32, VEC>(b + 16, h);
#endif
    /* Four codes per word: the low and high nibbles of four code bytes,
       with the unit's two high bits of the same four positions. */
    _Pragma("unroll") for (int k = 0; k < 8; ++k) {
        unsigned int lo = q[k] & 0x0f0f0f0fu;
        unsigned int hi = (q[k] >> 4) & 0x0f0f0f0fu;
#if FMT == 6
        const unsigned int hb = h[k] >> (2 * p);
        lo |= (hb & 0x01010101u) << 4;
        hi |= (hb & 0x02020202u) << 3;
#endif
        _Pragma("unroll") for (int j = 0; j < 4; ++j) {
            w[4 * k + j] = s0 * (float)((lo >> (8 * j)) & 0xffu) - n0;
            w[4 * k + j + 32] = s1 * (float)((hi >> (8 * j)) & 0xffu) - n1;
        }
    }
#elif FMT == 8 || FMT == 9
    /* Unit p holds groups 4p..4p+3 of sixteen values; group 4p + j reads
       the sixteen code bytes at (p / 2) * 32 + (j % 2) * 16, shifted by
       4 * (p % 2) + 2 * (j / 2). */
#if FMT == 8
    const float d = saferocm_half(saferocm_ld16(b + 80));
    const float dm = saferocm_half(saferocm_ld16(b + 82));
    unsigned int sc[1];
    saferocm_load<4, 0>(b + 4 * p, sc);
    unsigned int q[8];
    saferocm_load<32, 0>(b + 16 + (p >> 1) * 32, q);
#else
    const float d = saferocm_half(saferocm_ld16(b + 108));
    unsigned int t[3];
    saferocm_load<12, 0>(b + 96, t);
    unsigned int hm[8];
    saferocm_load<32, 0>(b, hm);
    unsigned int q[8];
    saferocm_load<32, 0>(b + 32 + (p >> 1) * 32, q);
#endif
    _Pragma("unroll") for (int j = 0; j < 4; ++j) {
        const int g = 4 * p + j;
        const int shift = 4 * (p & 1) + 2 * (j >> 1);
#if FMT == 8
        const unsigned int packed = SAFEROCM_BYTE(sc, j);
        const float scaled = d * (float)(packed & 15u);
        const float minimum = dm * (float)(packed >> 4);
#else
        const unsigned int low = (SAFEROCM_BYTE(t, g % 8) >> (4 * (g / 8))) & 15u;
        const int scale = (int)(low | (((SAFEROCM_BYTE(t, 8 + g % 4) >> (2 * (g / 4))) & 3u) << 4)) - 32;
        const float scaled = d * (float)scale;
        const float minimum = 0.0f;
#endif
#if FMT == 9
        /* Four codes per word: two bits of four code bytes with the
           inverted high-mask bit as bit 2, so that the three bits read as
           a signed number are the code. */
        _Pragma("unroll") for (int k = 0; k < 4; ++k) {
            const unsigned int c = ((q[(j & 1) * 4 + k] >> shift) & 0x03030303u)
                | (((~hm[(j & 1) * 4 + k] >> (g >> 1)) & 0x01010101u) << 2);
            _Pragma("unroll") for (int i = 0; i < 4; ++i) {
                const int code = (int)(c << (29 - 8 * i)) >> 29;
                w[j * 16 + 4 * k + i] = scaled * (float)code - minimum;
            }
        }
#else
        _Pragma("unroll") for (int i = 0; i < 16; ++i) {
            const int code = (int)((SAFEROCM_BYTE(q, (j & 1) * 16 + i) >> shift) & 3u);
            w[j * 16 + i] = scaled * (float)code - minimum;
        }
#endif
    }
#else
    const int section = p >> 1;
    const int half = p & 1;
    const float d = saferocm_half(saferocm_ld16(b + 208));
    unsigned int la[4];
    unsigned int lb[4];
    unsigned int qh[4];
    unsigned int sc[2];
    saferocm_load<16, 0>(b + section * 64 + half * 16, la);
    saferocm_load<16, 0>(b + section * 64 + 32 + half * 16, lb);
    saferocm_load<16, 0>(b + 128 + section * 32 + half * 16, qh);
    saferocm_load<8, 0>(b + 192 + section * 8, sc);
    _Pragma("unroll") for (int part = 0; part < 4; ++part) {
        const float scale = d * (float)(int)(signed char)SAFEROCM_BYTE(sc, part * 2 + half);
        _Pragma("unroll") for (int i = 0; i < 16; ++i) {
            const unsigned int low = (part & 1) ? SAFEROCM_BYTE(lb, i) : SAFEROCM_BYTE(la, i);
            const unsigned int code = (part < 2 ? (low & 15u) : (low >> 4))
                | (((SAFEROCM_BYTE(qh, i) >> (part * 2)) & 3u) << 4);
            w[part * 16 + i] = scale * (float)((int)code - 32);
        }
    }
#endif
}
"#;

const PACKED_GEMV: &str = r#"
struct saferocm_packed {
    long long rows;
    long long n;
    long long units;
    long long w_row;
    long long x_row;
    long long y_row;
    int lanes;
};
extern "C" __global__ void ENTRY(
    float* __restrict__ y, const float* __restrict__ x, const saferocm_u8* __restrict__ w,
    const float* __restrict__ bias, saferocm_packed g)
{
    const int lanes = g.lanes;
    const int lane = threadIdx.x % lanes;
    const long long slots = (long long)gridDim.x * (blockDim.x / lanes);
    for (long long j = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / lanes; j < g.rows;
         j += slots) {
        float acc[NB];
        _Pragma("unroll") for (int r = 0; r < NB; ++r) {
            acc[r] = -0.0f;
        }
        const saferocm_u8* wr = w + j * g.w_row;
#if UNROLL_UNITS && NB == 1
        _Pragma("unroll 2")
#endif
        for (long long u = lane; u < g.units; u += lanes) {
            const long long block = u / UPB;
            const int p = (int)(u - block * UPB);
            float wv[UV];
            saferocm_unit(wr + block * BB, p, wv);
            const float* xb = x + block * BV;
            _Pragma("unroll") for (int r = 0; r < NB; ++r) {
                if (r < g.n) {
                    const float* xr = xb + r * g.x_row;
                    _Pragma("unroll") for (int v = 0; v < UV; v += 4) {
#if VEC
                        const float4 xv = *(const float4*)(xr + POS(p, v));
                        acc[r] = fmaf(xv.x, wv[v], acc[r]);
                        acc[r] = fmaf(xv.y, wv[v + 1], acc[r]);
                        acc[r] = fmaf(xv.z, wv[v + 2], acc[r]);
                        acc[r] = fmaf(xv.w, wv[v + 3], acc[r]);
#else
                        _Pragma("unroll") for (int i = 0; i < 4; ++i) {
                            acc[r] = fmaf(xr[POS(p, v + i)], wv[v + i], acc[r]);
                        }
#endif
                    }
                }
            }
        }
        _Pragma("unroll") for (int r = 0; r < NB; ++r) {
            for (int off = lanes >> 1; off > 0; off >>= 1) {
                acc[r] = acc[r] + __shfl_down(acc[r], off, lanes);
            }
        }
        if (lane == 0) {
            _Pragma("unroll") for (int r = 0; r < NB; ++r) {
                if (r < g.n) {
                    float v = acc[r];
                    if (bias != nullptr) {
                        v = v + bias[j];
                    }
                    y[r * g.y_row + j] = v;
                }
            }
        }
    }
}
"#;

const PACKED_GROUPED: &str = r#"
/* One input row through up to three packed matrices of one format in one
   launch. Each group keeps the direct kernel's fold for one row; the
   epilogue (`mode`) is 0 (store), 1 (`residual + value`) or 2 (the gated
   value of this row's gate value and a second, up, matrix `w1` of the
   same geometry). Values are F32, so the gated rounding points are the
   identity. */
typedef float C;
#define ROUND(v) (v)
#define F(name) name##f
GATED_VALUE_TEXT
struct saferocm_packed {
    long long rows;
    long long n;
    long long units;
    long long w_row;
    long long x_row;
    long long y_row;
    int lanes;
};
struct saferocm_packed_set {
    saferocm_packed g[3];
    saferocm_gated gated;
    int count;
    int mode;
    int block_end[3];
};
__device__ inline float saferocm_packed_dot(
    const saferocm_u8* __restrict__ wr, const float* __restrict__ x, long long units, int lane,
    int lanes)
{
    float acc = -0.0f;
#if UNROLL_UNITS
    _Pragma("unroll 2")
#endif
    for (long long u = lane; u < units; u += lanes) {
        const long long block = u / UPB;
        const int p = (int)(u - block * UPB);
        float wv[UV];
        saferocm_unit(wr + block * BB, p, wv);
        const float* xr = x + block * BV;
        _Pragma("unroll") for (int v = 0; v < UV; v += 4) {
#if VEC
            const float4 xv = *(const float4*)(xr + POS(p, v));
            acc = fmaf(xv.x, wv[v], acc);
            acc = fmaf(xv.y, wv[v + 1], acc);
            acc = fmaf(xv.z, wv[v + 2], acc);
            acc = fmaf(xv.w, wv[v + 3], acc);
#else
            _Pragma("unroll") for (int i = 0; i < 4; ++i) {
                acc = fmaf(xr[POS(p, v + i)], wv[v + i], acc);
            }
#endif
        }
    }
    return acc;
}
extern "C" __global__ void ENTRY(
    const float* __restrict__ x, float* y0, const saferocm_u8* w0, const float* b0, float* y1,
    const saferocm_u8* w1, const float* b1, float* y2, const saferocm_u8* w2, const float* b2,
    const float* residual, saferocm_packed_set s)
{
    int grp = 0;
    if (s.count > 1 && (int)blockIdx.x >= s.block_end[0]) {
        grp = 1;
    }
    if (s.count > 2 && (int)blockIdx.x >= s.block_end[1]) {
        grp = 2;
    }
    const saferocm_packed g = grp == 0 ? s.g[0] : (grp == 1 ? s.g[1] : s.g[2]);
    float* y = grp == 0 ? y0 : (grp == 1 ? y1 : y2);
    const saferocm_u8* w = grp == 0 ? w0 : (grp == 1 ? w1 : w2);
    const float* bias = grp == 0 ? b0 : (grp == 1 ? b1 : b2);
    const int first = grp == 0 ? 0 : s.block_end[grp - 1];
    const long long block = (long long)blockIdx.x - first;
    const long long blocks = (long long)s.block_end[grp] - first;
    const int lanes = g.lanes;
    const int lane = threadIdx.x % lanes;
    candidate best = 0;
    const long long slots = blocks * (blockDim.x / lanes);
    for (long long j = (block * blockDim.x + threadIdx.x) / lanes; j < g.rows; j += slots) {
        float acc = saferocm_packed_dot(w + j * g.w_row, x, g.units, lane, lanes);
        float up = 0.0f;
        if (!SELECT && s.mode == 2) {
            up = saferocm_packed_dot(w1 + j * g.w_row, x, g.units, lane, lanes);
        }
        for (int off = lanes >> 1; off > 0; off >>= 1) {
            acc = acc + __shfl_down(acc, off, lanes);
            if (!SELECT && s.mode == 2) {
                up = up + __shfl_down(up, off, lanes);
            }
        }
        if (lane == 0) {
            float v = acc;
            if (bias != nullptr) {
                v = v + bias[j];
            }
#if SELECT
            best = saferocm_max(best, saferocm_candidate(v, (unsigned int)j));
#else
            if (s.mode == 1) {
                v = residual[j] + v;
            } else if (!SELECT && s.mode == 2) {
                float u = up;
                if (b1 != nullptr) {
                    u = u + b1[j];
                }
                v = saferocm_gated_value(v, u, s.gated);
            }
            y[j] = v;
#endif
        }
    }
#if SELECT
    best = saferocm_block_max(best, lane, threadIdx.x / lanes, blockDim.x / lanes);
    if (threadIdx.x == 0) ((candidate*)y)[blockIdx.x] = best;
#endif
}
"#;

const PACKED_DEQUANTIZE: &str = r#"
struct saferocm_dequantize {
    long long rows;
    long long units;
    long long w_row;
    long long y_row;
};
extern "C" __global__ void ENTRY(
    float* __restrict__ y, const saferocm_u8* __restrict__ w, saferocm_dequantize g)
{
    const long long total = g.rows * g.units;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x; index < total;
         index += stride) {
        const long long row = index / g.units;
        const long long u = index - row * g.units;
        const long long block = u / UPB;
        const int p = (int)(u - block * UPB);
        float wv[UV];
        saferocm_unit(w + row * g.w_row + block * BB, p, wv);
        float* yr = y + row * g.y_row + block * BV;
        _Pragma("unroll") for (int v = 0; v < UV; ++v) {
            yr[POS(p, v)] = wv[v];
        }
    }
}
"#;

/// One instantiation of the packed kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PackedKernel {
    /// The direct product for up to `rows` input rows, with vector loads
    /// when `vector` (aligned activations and, for formats with wide
    /// fields, aligned rows).
    Direct {
        format: BlockFormat,
        rows: usize,
        vector: bool,
    },
    /// Decoding blocks to F32.
    Dequantize { format: BlockFormat },
    /// The direct product of one input row through up to three matrices
    /// of one format in one launch ([`Gemm::packed_linear_rows`]).
    Grouped {
        format: BlockFormat,
        vector: bool,
        select: bool,
    },
}

/// Input row counts the direct kernel is instantiated for.
const DIRECT_PASSES: [usize; 4] = [1, 2, 4, 8];

impl PackedKernel {
    /// The kernel source, instantiated once per process.
    pub fn source(&self) -> Result<&'static KernelSource> {
        static DIRECT_TEXT: OnceLock<String> = OnceLock::new();
        static DEQUANTIZE_TEXT: OnceLock<String> = OnceLock::new();
        static DIRECT: OnceLock<SourceTable> = OnceLock::new();
        static DEQUANTIZE: OnceLock<SourceTable> = OnceLock::new();
        static GROUPED_TEXT: OnceLock<String> = OnceLock::new();
        static GROUPED: OnceLock<SourceTable> = OnceLock::new();
        match *self {
            Self::Grouped {
                format,
                vector,
                select,
            } => {
                let text = GROUPED_TEXT.get_or_init(|| {
                    format!(
                        "{PACKED_COMMON}{}{}",
                        super::greedy::CANDIDATES,
                        PACKED_GROUPED.replace("GATED_VALUE_TEXT", super::GATED_VALUE)
                    )
                });
                instantiated(
                    &GROUPED,
                    text,
                    "saferocm_packed_grouped",
                    &[
                        ("FMT", TemplateArg::Int(format.code())),
                        ("VEC", TemplateArg::Int(i64::from(vector))),
                        ("SELECT", TemplateArg::Int(i64::from(select))),
                    ],
                )
            }
            Self::Direct {
                format,
                rows,
                vector,
            } => {
                if !DIRECT_PASSES.contains(&rows) {
                    return Err(Error::InvalidArgument(format!(
                        "the direct packed kernel takes 1, 2, 4 or 8 rows, not {rows}"
                    )));
                }
                let text = DIRECT_TEXT.get_or_init(|| format!("{PACKED_COMMON}{PACKED_GEMV}"));
                instantiated(
                    &DIRECT,
                    text,
                    "saferocm_packed_gemv",
                    &[
                        ("FMT", TemplateArg::Int(format.code())),
                        ("NB", TemplateArg::Int(rows as i64)),
                        ("VEC", TemplateArg::Int(i64::from(vector))),
                    ],
                )
            }
            Self::Dequantize { format } => {
                let text =
                    DEQUANTIZE_TEXT.get_or_init(|| format!("{PACKED_COMMON}{PACKED_DEQUANTIZE}"));
                instantiated(
                    &DEQUANTIZE,
                    text,
                    "saferocm_packed_dequantize",
                    &[
                        ("FMT", TemplateArg::Int(format.code())),
                        ("VEC", TemplateArg::Int(0)),
                    ],
                )
            }
        }
    }

    /// Every instantiation, for ahead-of-time compilation.
    pub fn catalogue() -> Vec<PackedKernel> {
        let mut kernels = Vec::new();
        for format in BlockFormat::ALL {
            for rows in DIRECT_PASSES {
                for vector in [false, true] {
                    kernels.push(Self::Direct {
                        format,
                        rows,
                        vector,
                    });
                }
            }
            kernels.push(Self::Dequantize { format });
            for vector in [false, true] {
                for select in [false, true] {
                    kernels.push(Self::Grouped {
                        format,
                        vector,
                        select,
                    });
                }
            }
        }
        kernels
    }
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct DirectGeometry {
    rows: i64,
    n: i64,
    units: i64,
    w_row: i64,
    x_row: i64,
    y_row: i64,
    lanes: i32,
}

impl KernelValue for DirectGeometry {}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct DequantizeGeometry {
    rows: i64,
    units: i64,
    w_row: i64,
    y_row: i64,
}

impl KernelValue for DequantizeGeometry {}

/// Which kernels ran a packed product.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PackedPath {
    /// The direct kernel, with the lanes per output (see the module
    /// documentation).
    Direct { lanes: u32 },
    /// Row tiles decoded to F32 and multiplied by the dense GEMM; the path
    /// of the last tile's product.
    Dequantized { tiles: usize, gemm: GemmPath },
    /// No output element (an empty input).
    Empty,
}

/// The checked geometry of a packed matrix: rows, units per row, the byte
/// stride between rows and the byte offset of the first row.
struct Packed {
    rows: usize,
    units: usize,
    row_stride: usize,
    offset: usize,
}

fn packed_geometry(
    op: &'static str,
    blocks: &Array,
    format: BlockFormat,
    columns: usize,
) -> Result<Packed> {
    if blocks.dtype != DType::U8 {
        return Err(Error::DTypeMismatch {
            op,
            expected: DType::U8,
            found: blocks.dtype,
        });
    }
    let row_bytes = format.row_bytes(columns)?;
    if blocks.rank() != 2 || blocks.shape()[1] != row_bytes {
        return Err(Error::ShapeMismatch {
            op,
            lhs: blocks.shape().to_vec(),
            rhs: vec![blocks.shape().first().copied().unwrap_or(0), row_bytes],
        });
    }
    let rows = blocks.shape()[0];
    let strides = blocks.strides();
    let row_stride = if rows <= 1 {
        row_bytes as i64
    } else {
        strides[0]
    };
    if strides[1] != 1 || row_stride < row_bytes as i64 {
        return Err(Error::InvalidArgument(format!(
            "{op}: packed rows need contiguous bytes and a non-overlapping positive row stride, \
             got strides {strides:?}"
        )));
    }
    Ok(Packed {
        rows,
        units: columns / format.block_values() * format.units_per_block(),
        row_stride: row_stride as usize,
        offset: blocks.layout.offset(),
    })
}

/// The lanes per output of the direct kernel for rows of `units` units: the
/// unit count rounded up to a power of two, at most [`DIRECT_LANES`].
fn direct_lanes(units: usize) -> u32 {
    units.max(1).next_power_of_two().min(DIRECT_LANES as usize) as u32
}

impl Array {
    /// This packed matrix (U8 `[rows, row_bytes]` of `format` blocks
    /// holding `columns` values per row) decoded to a new contiguous F32
    /// `[rows, columns]` array, with the values of the module's numeric
    /// rule.
    pub fn dequantize_blocks(
        &self,
        stream: &Stream,
        format: BlockFormat,
        columns: usize,
    ) -> Result<Array> {
        let packed = packed_geometry("dequantize_blocks", self, format, columns)?;
        let mut out = Array::empty_on(stream, DType::F32, &[packed.rows, columns])?;
        self.dequantize_blocks_into(stream, format, &mut out)?;
        Ok(out)
    }

    /// Decodes this packed matrix into `dst`, an F32 `[rows, columns]`
    /// array with unit column stride and any row stride that does not
    /// overlap rows, disjoint from this array.
    pub fn dequantize_blocks_into(
        &self,
        stream: &Stream,
        format: BlockFormat,
        dst: &mut Array,
    ) -> Result<Completion> {
        const OP: &str = "dequantize_blocks";
        if dst.dtype != DType::F32 {
            return Err(Error::DTypeMismatch {
                op: OP,
                expected: DType::F32,
                found: dst.dtype,
            });
        }
        let columns = dst.shape().get(1).copied().unwrap_or(0);
        let packed = packed_geometry(OP, self, format, columns)?;
        if dst.shape() != [packed.rows, columns] {
            return Err(Error::ShapeMismatch {
                op: OP,
                lhs: dst.shape().to_vec(),
                rhs: vec![packed.rows, columns],
            });
        }
        let y_row = if packed.rows <= 1 {
            columns as i64
        } else {
            dst.strides()[0]
        };
        if dst.strides()[1] != 1 || y_row < columns as i64 {
            return Err(Error::InvalidArgument(format!(
                "{OP}: the output needs unit column stride and non-overlapping rows"
            )));
        }
        self.check_device(stream)?;
        dst.check_device(stream)?;
        super::check_disjoint(OP, dst, &[self])?;
        if packed.offset % 2 != 0 || packed.row_stride % 2 != 0 {
            return Err(Error::InvalidArgument(format!(
                "{OP}: packed rows must start at even byte offsets"
            )));
        }
        if packed.rows == 0 {
            return Ok(Completion::ready());
        }
        let device = stream.device();
        let kernel = PackedKernel::Dequantize { format };
        let (function, _) = device.load_kernel(kernel.source()?, &KernelCompiler::global())?;
        let to_i64 = |value: usize| i64::try_from(value).map_err(|_| Error::Overflow(OP));
        let units = mul(packed.rows, packed.units, "packed units")?;
        let geometry = DequantizeGeometry {
            rows: to_i64(packed.rows)?,
            units: to_i64(packed.units)?,
            w_row: to_i64(packed.row_stride)?,
            y_row,
        };
        let mut args = KernelArgs::new();
        args.buffer_at(
            &dst.buffer,
            mul(dst.layout.offset(), 4, "dequantize offset")?,
        )?
        .input_at(&self.buffer, packed.offset)?
        .value(geometry);
        let block = eight_wavefronts(device);
        let config = LaunchConfig {
            grid: [
                (units.div_ceil(block as usize) as u64)
                    .clamp(1, u64::from(blocks_per_multiprocessor(device, 32)))
                    as u32,
                1,
                1,
            ],
            block: [block, 1, 1],
            shared_memory_bytes: 0,
        };
        // SAFETY: the kernel takes (y, w, geometry). It reads `rows` rows of
        // `row_bytes` bytes at `offset + j * row_stride` of the packed
        // buffer, within it by the array's layout invariant, and writes
        // `columns` F32 values of each row at `j * y_row` of `dst`, also
        // within its buffer and disjoint from the input (checked above).
        // Two-byte loads are aligned: block lengths and field offsets are
        // even, and the row stride and offset were checked even.
        let completion = unsafe { function.launch(stream, config, &args)? };
        Ok(completion)
    }
}

impl Gemm {
    /// The projection `input @ Wᵀ + bias` with `W` the packed matrix
    /// `blocks` (U8 `[out, row_bytes]` of `format` blocks, rows of `in`
    /// values), `input` F32 `[..., in]` (any strides) and `bias` F32
    /// `[out]`, as a new contiguous F32 `[..., out]` array, under the
    /// module's numeric rule and shape classes.
    pub fn packed_linear(
        &self,
        stream: &Stream,
        input: &Array,
        blocks: &Array,
        format: BlockFormat,
        bias: Option<&Array>,
    ) -> Result<(Array, PackedPath)> {
        const OP: &str = "packed_linear";
        if input.dtype != DType::F32 {
            return Err(Error::DTypeMismatch {
                op: OP,
                expected: DType::F32,
                found: input.dtype,
            });
        }
        if input.rank() == 0 {
            return Err(Error::InvalidArgument(format!(
                "{OP}: the input needs a feature axis"
            )));
        }
        let columns = input.shape()[input.rank() - 1];
        let packed = packed_geometry(OP, blocks, format, columns)?;
        for array in [input, blocks].into_iter().chain(bias) {
            array.check_device(stream)?;
        }
        self.device().same_as(stream.device())?;
        if packed.offset % 2 != 0 || packed.row_stride % 2 != 0 {
            return Err(Error::InvalidArgument(format!(
                "{OP}: packed rows must start at even byte offsets"
            )));
        }
        let bias = match bias {
            Some(bias) => {
                if bias.dtype != DType::F32 || bias.shape() != [packed.rows] {
                    return Err(Error::ShapeMismatch {
                        op: "packed_linear bias",
                        lhs: bias.shape().to_vec(),
                        rhs: vec![packed.rows],
                    });
                }
                Some(bias.contiguous(stream)?)
            }
            None => None,
        };
        let mut shape = input.shape().to_vec();
        *shape.last_mut().expect("rank checked") = packed.rows;
        let n = element_count(&input.shape()[..input.rank() - 1])?;
        let out = Array::empty_on(stream, DType::F32, &shape)?;
        if n == 0 || packed.rows == 0 {
            return Ok((out, PackedPath::Empty));
        }
        let x = input.contiguous(stream)?.reshape(&[n, columns])?;
        let mut y = out.reshape(&[n, packed.rows])?;
        let path = if n <= DIRECT_ROWS {
            self.packed_direct(stream, &x, blocks, &packed, format, bias.as_ref(), &y)?
        } else {
            let tile =
                (DEQUANTIZED_TILE_BYTES / mul(columns, 4, "packed tile")?).clamp(1, packed.rows);
            // A matrix of several rows never takes the matrix-vector kernel
            // under `Auto`, so a tile of one row must not either.
            let general;
            let tile_gemm = if self.policy() == GemmPolicy::Auto && packed.rows > 1 {
                general = Gemm::new(self.device()).with_policy(GemmPolicy::General);
                &general
            } else {
                self
            };
            let mut tiles = 0;
            let mut gemm = GemmPath::HipBlasLt;
            for first in (0..packed.rows).step_by(tile) {
                let count = tile.min(packed.rows - first);
                let mut decoded = Array::empty_on(stream, DType::F32, &[count, columns])?;
                blocks.narrow(0, first, count)?.dequantize_blocks_into(
                    stream,
                    format,
                    &mut decoded,
                )?;
                let mut target = y.narrow(1, first, count)?;
                let (_, path) = tile_gemm.array_matmul_into(
                    stream,
                    &x,
                    &decoded.transpose(0, 1)?,
                    &mut target,
                    1.0,
                    0.0,
                )?;
                tiles += 1;
                gemm = path;
            }
            if let Some(bias) = &bias {
                let biased = y.binary(stream, super::BinaryOp::Add, bias)?;
                biased.copy_into(stream, &mut y)?;
            }
            PackedPath::Dequantized { tiles, gemm }
        };
        Ok((out, path))
    }

    #[allow(clippy::too_many_arguments)]
    fn packed_direct(
        &self,
        stream: &Stream,
        x: &Array,
        blocks: &Array,
        packed: &Packed,
        format: BlockFormat,
        bias: Option<&Array>,
        y: &Array,
    ) -> Result<PackedPath> {
        let device = stream.device();
        let n = x.shape()[0];
        let rows = DIRECT_PASSES
            .into_iter()
            .find(|&rows| rows >= n)
            .expect("n is at most DIRECT_ROWS");
        let x_offset = mul(x.layout.offset(), 4, "packed input offset")?;
        let x_row = x.strides()[0];
        let x_aligned = (x.buffer.device_ptr() + x_offset).is_multiple_of(16)
            && (n <= 1 || x_row.unsigned_abs().is_multiple_of(4));
        let w_aligned = !format.wide_loads()
            || ((blocks.buffer.device_ptr() + packed.offset).is_multiple_of(16)
                && (packed.rows <= 1 || packed.row_stride.is_multiple_of(16)));
        let vector = x_aligned && w_aligned;
        let kernel = PackedKernel::Direct {
            format,
            rows,
            vector,
        };
        let (function, _) = device.load_kernel(kernel.source()?, &KernelCompiler::global())?;
        let lanes = direct_lanes(packed.units);
        let to_i64 =
            |value: usize| i64::try_from(value).map_err(|_| Error::Overflow("packed_linear"));
        let geometry = DirectGeometry {
            rows: to_i64(packed.rows)?,
            n: to_i64(n)?,
            units: to_i64(packed.units)?,
            w_row: to_i64(packed.row_stride)?,
            x_row: if n <= 1 { 0 } else { x_row },
            y_row: to_i64(packed.rows)?,
            lanes: lanes as i32,
        };
        let mut args = KernelArgs::new();
        args.buffer_at(
            &y.buffer,
            mul(y.layout.offset(), 4, "packed output offset")?,
        )?
        .input_at(&x.buffer, x_offset)?
        .input_at(&blocks.buffer, packed.offset)?;
        match bias {
            Some(bias) => {
                args.input_at(&bias.buffer, mul(bias.layout.offset(), 4, "bias offset")?)?
            }
            None => args.value(0u64),
        };
        args.value(geometry);
        let block = eight_wavefronts(device);
        let per_block = (block / lanes).max(1) as u64;
        let config = LaunchConfig {
            grid: [
                (packed.rows as u64)
                    .div_ceil(per_block)
                    .clamp(1, u64::from(blocks_per_multiprocessor(device, 32)))
                    as u32,
                1,
                1,
            ],
            block: [block, 1, 1],
            shared_memory_bytes: 0,
        };
        // SAFETY: the kernel takes (y, x, w, bias, geometry). `x` is a
        // contiguous `[n, columns]` F32 array (row stride `x_row`), `y` a
        // fresh contiguous `[n, rows]` F32 array, the bias `rows`
        // contiguous F32 values, and the packed matrix `rows` rows of whole
        // blocks at `offset + j * row_stride` (checked by
        // `packed_geometry`); the kernel addresses only those elements and
        // writes each output once. Two-byte loads are aligned (even offsets
        // and strides, checked by the caller); 16-byte loads are used only
        // when `vector` established their alignment.
        unsafe { function.launch(stream, config, &args)? };
        Ok(PackedPath::Direct { lanes })
    }
}

/// One matrix of [`Gemm::packed_linear_rows`]: a packed matrix (U8 `[out,
/// row_bytes]`) and an optional F32 `[out]` bias.
#[derive(Clone, Copy, Debug)]
pub struct PackedRowProjection<'a> {
    pub blocks: &'a Array,
    pub bias: Option<&'a Array>,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct PackedSet {
    geometry: [DirectGeometry; 3],
    gated: super::GatedValues,
    count: i32,
    mode: i32,
    block_end: [i32; 3],
}

impl KernelValue for PackedSet {}

impl Gemm {
    /// [`Gemm::packed_linear`] of one F32 input row (every dimension but
    /// the last has extent 1) through up to three packed matrices of one
    /// `format` in one launch, followed by the epilogue (see
    /// [`super::RowEpilogue`]: a residual added to the F32 projection, or
    /// the gated product of a gate and an up matrix of equal shape). Each
    /// projection keeps the direct kernel's fold for one row, so every
    /// value is bit-identical to `packed_linear` of the same operands and
    /// the separate epilogue operation for finite values; NaN results stay
    /// NaN.
    pub fn packed_linear_rows(
        &self,
        stream: &Stream,
        input: &Array,
        format: BlockFormat,
        projections: &[PackedRowProjection<'_>],
        epilogue: super::RowEpilogue<'_>,
    ) -> Result<Vec<Array>> {
        const OP: &str = "packed_linear_rows";
        let invalid = |reason: &str| Error::InvalidArgument(format!("{OP}: {reason}"));
        if input.dtype != DType::F32 {
            return Err(Error::DTypeMismatch {
                op: OP,
                expected: DType::F32,
                found: input.dtype,
            });
        }
        let rank = input.rank();
        if rank == 0 || input.shape()[..rank - 1].iter().any(|&extent| extent != 1) {
            return Err(invalid("the input must be one row"));
        }
        let columns = input.shape()[rank - 1];
        let expected = match epilogue {
            super::RowEpilogue::Plain => 1..=3,
            super::RowEpilogue::Residual(_) | super::RowEpilogue::Greedy { .. } => 1..=1,
            super::RowEpilogue::Gated(_) => 2..=2,
        };
        if !expected.contains(&projections.len()) {
            return Err(invalid("wrong number of projections for the epilogue"));
        }
        input.check_device(stream)?;
        self.device().same_as(stream.device())?;
        let mut packed = Vec::with_capacity(projections.len());
        for projection in projections {
            let geometry = packed_geometry(OP, projection.blocks, format, columns)?;
            projection.blocks.check_device(stream)?;
            if geometry.rows == 0 || geometry.offset % 2 != 0 || geometry.row_stride % 2 != 0 {
                return Err(invalid(
                    "packed rows must be nonempty and start at even byte offsets",
                ));
            }
            if let Some(bias) = projection.bias {
                if bias.dtype != DType::F32 || bias.shape() != [geometry.rows] {
                    return Err(Error::ShapeMismatch {
                        op: "packed_linear_rows bias",
                        lhs: bias.shape().to_vec(),
                        rhs: vec![geometry.rows],
                    });
                }
                bias.check_device(stream)?;
            }
            packed.push(geometry);
        }
        let output_shape = |rows: usize| {
            let mut shape = input.shape().to_vec();
            *shape.last_mut().expect("rank checked") = rows;
            shape
        };
        let mut set = PackedSet::default();
        match epilogue {
            super::RowEpilogue::Plain => {}
            super::RowEpilogue::Greedy { admitted } => {
                if admitted > packed[0].rows {
                    return Err(invalid("admitted scores exceed projection width"));
                }
            }
            super::RowEpilogue::Residual(residual) => {
                if residual.dtype != DType::F32
                    || residual.shape() != output_shape(packed[0].rows).as_slice()
                {
                    return Err(invalid("the residual must be F32 of the output's shape"));
                }
                residual.check_device(stream)?;
                set.mode = 1;
            }
            super::RowEpilogue::Gated(params) => {
                if packed[0].rows != packed[1].rows
                    || packed[0].row_stride != packed[1].row_stride
                    || projections[0].bias.is_some() != projections[1].bias.is_some()
                {
                    return Err(invalid("gate and up matrices differ in geometry"));
                }
                set.gated = super::gated_values(&params)?;
                set.mode = 2;
            }
        }
        let x = input.contiguous(stream)?;
        let biases = projections
            .iter()
            .map(|projection| {
                projection
                    .bias
                    .map(|bias| bias.contiguous(stream))
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        let residual = match epilogue {
            super::RowEpilogue::Residual(residual) => Some(residual.contiguous(stream)?),
            _ => None,
        };
        let outputs = if set.mode == 2 { 1 } else { projections.len() };
        let mut out = Vec::with_capacity(outputs);
        for geometry in &packed[..outputs] {
            out.push(match epilogue {
                super::RowEpilogue::Greedy { admitted } => {
                    super::greedy::candidates(stream, admitted)?
                }
                _ => Array::empty_on(stream, DType::F32, &output_shape(geometry.rows))?,
            });
        }
        let device = stream.device();
        let lanes = direct_lanes(packed[0].units);
        let block = eight_wavefronts(device);
        let per_block = (block / lanes).max(1) as u64;
        let x_offset = mul(x.layout.offset(), 4, "packed input offset")?;
        let mut vector = (x.buffer.device_ptr() + x_offset).is_multiple_of(16);
        let to_i64 = |value: usize| i64::try_from(value).map_err(|_| Error::Overflow(OP));
        let mut blocks = 0u32;
        let launched = if set.mode == 2 { 1 } else { projections.len() };
        for (index, (geometry, projection)) in packed.iter().zip(projections).enumerate() {
            vector &= !format.wide_loads()
                || ((projection.blocks.buffer.device_ptr() + geometry.offset).is_multiple_of(16)
                    && (geometry.rows <= 1 || geometry.row_stride.is_multiple_of(16)));
            set.geometry[index] = DirectGeometry {
                rows: to_i64(geometry.rows)?,
                n: 1,
                units: to_i64(geometry.units)?,
                w_row: to_i64(geometry.row_stride)?,
                x_row: 0,
                y_row: to_i64(geometry.rows)?,
                lanes: lanes as i32,
            };
            if index < launched {
                blocks += (geometry.rows as u64)
                    .div_ceil(per_block)
                    .clamp(1, u64::from(blocks_per_multiprocessor(device, 32)))
                    as u32;
                set.block_end[index] = blocks as i32;
            }
        }
        set.count = launched as i32;
        let select = matches!(epilogue, super::RowEpilogue::Greedy { .. });
        if let super::RowEpilogue::Greedy { admitted } = epilogue {
            blocks = out[0].element_count() as u32;
            set.geometry[0].rows = admitted as i64;
            set.block_end[0] = blocks as i32;
        }
        let kernel = PackedKernel::Grouped {
            format,
            vector,
            select,
        };
        let (function, _) = device.load_kernel(kernel.source()?, &KernelCompiler::global())?;
        let mut args = KernelArgs::new();
        args.input_at(&x.buffer, x_offset)?;
        for index in 0..3 {
            match (projections.get(index), packed.get(index), biases.get(index)) {
                (Some(projection), Some(geometry), Some(bias)) => {
                    match out.get(index) {
                        Some(output) => args.buffer_at(&output.buffer, 0)?,
                        None => args.value(0u64),
                    };
                    args.input_at(&projection.blocks.buffer, geometry.offset)?;
                    match bias {
                        Some(bias) => args
                            .input_at(&bias.buffer, mul(bias.layout.offset(), 4, "bias offset")?)?,
                        None => args.value(0u64),
                    };
                }
                _ => {
                    args.value(0u64).value(0u64).value(0u64);
                }
            }
        }
        match &residual {
            Some(residual) => args.input_at(
                &residual.buffer,
                mul(residual.layout.offset(), 4, "residual offset")?,
            )?,
            None => args.value(0u64),
        };
        args.value(set);
        let config = LaunchConfig {
            grid: [blocks, 1, 1],
            block: [block, 1, 1],
            shared_memory_bytes: 0,
        };
        // SAFETY: the kernel takes (x, then output, matrix and bias of each
        // group, residual, set). Each group addresses what the direct
        // kernel addresses for one row of its matrix (see `packed_direct`),
        // reading the one contiguous input row; outputs are fresh
        // contiguous F32 arrays of the group's rows. In gated mode the up
        // matrix and bias are read with the gate's geometry, checked equal
        // above; the residual holds the output's elements contiguously.
        // Two-byte loads are aligned (even offsets and strides, checked);
        // 16-byte loads only when `vector` established their alignment.
        // SELECT restricts the rows to an admitted prefix and writes one
        // U64 per block to the fresh candidate buffer of that length.
        // The block reduction holds at most 512 keys (one per thread).
        unsafe { function.launch(stream, config, &args)? };
        if select {
            out[0] = out[0].reduce_candidates(stream)?;
        }
        Ok(out)
    }
}
