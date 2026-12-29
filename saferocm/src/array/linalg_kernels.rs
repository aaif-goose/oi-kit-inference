//! Kernels behind the array layer's matrix products and convolutions:
//! the fallback GEMM, the matrix-vector kernel, im2col for convolutions over NHWC inputs (including
//! the gather form of transposed convolutions), and a direct kernel for
//! convolutions with one input channel per group.

use std::sync::OnceLock;

use crate::dtype::DType;
use crate::error::Result;
use crate::kernel::{KernelSource, KernelValue, TemplateArg};
use crate::kernels::{gemm_fallback_source, instantiated, SourceTable, FALLBACK_GEMM_DTYPES};

/// The dtypes of matrix products and convolutions: F32, F16 and BF16 (also
/// through hipBLASLt) and F64 (fallback kernel only).
pub const LINALG_DTYPES: [DType; 4] = FALLBACK_GEMM_DTYPES;

/// Shared geometry of the convolution kernels. The input is `[n, h, w, c]`
/// with arbitrary strides; output positions run over `[n, out_h, out_w]`.
/// A transposed convolution (`transposed != 0`) reads input position
/// `(o + padding - k * dilation) / stride` when that division is exact.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(crate) struct ConvGeometry {
    pub dims: [i64; 4],
    pub strides: [i64; 4],
    pub out: [i64; 2],
    pub kernel: [i64; 2],
    pub stride: [i64; 2],
    pub padding: [i64; 2],
    pub dilation: [i64; 2],
    pub groups: i64,
    pub transposed: i64,
    /// im2col: the first output position (row) and the number of rows.
    /// Direct: unused.
    pub row0: i64,
    pub rows: i64,
    /// Direct: the weight's strides over `[out, kh, kw, 1]` and the
    /// number of outputs per group. im2col: unused.
    pub weight_strides: [i64; 4],
    pub outputs_per_group: i64,
    pub outputs: i64,
}

impl KernelValue for ConvGeometry {}

const CONV_PRELUDE: &str = r#"
#pragma clang fp contract(off)
#if F64
typedef double ACC;
#define LOAD(x) (x)
#define STORE(v) (v)
#else
typedef float ACC;
#define LOAD(x) T_TO_F32(x)
#define STORE(v) T_FROM_F32(v)
#endif
struct saferocm_conv {
    long long dims[4];
    long long strides[4];
    long long out[2];
    long long kernel[2];
    long long stride[2];
    long long padding[2];
    long long dilation[2];
    long long groups;
    long long transposed;
    long long row0;
    long long rows;
    long long weight_strides[4];
    long long outputs_per_group;
    long long outputs;
};
/* The input position read by output position `o` and tap `k` along
   dimension `d`, or -1 if it is padding or skipped by the stride. */
__device__ inline long long saferocm_source(const saferocm_conv& g, int d, long long o, long long k) {
    long long i;
    if (g.transposed) {
        const long long num = o + g.padding[d] - k * g.dilation[d];
        if (num < 0 || num % g.stride[d] != 0) {
            return -1;
        }
        i = num / g.stride[d];
    } else {
        i = o * g.stride[d] - g.padding[d] + k * g.dilation[d];
    }
    return (i >= 0 && i < g.dims[1 + d]) ? i : -1;
}
#define SAFEROCM_LOOP(n) \
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; \
         i < (n); i += (unsigned long long)gridDim.x * blockDim.x)
"#;

/// `col[r][g][kh][kw][c]` for rows `row0 .. row0 + rows` of the output
/// positions; padding and skipped positions are zero.
const IM2COL_BODY: &str = r#"
extern "C" __global__ void ENTRY(T* col, const T* in, saferocm_conv g) {
    const long long cg = g.dims[3] / g.groups;
    const long long per_group = g.kernel[0] * g.kernel[1] * cg;
    const long long per_row = g.groups * per_group;
    const long long plane = g.out[0] * g.out[1];
    SAFEROCM_LOOP((unsigned long long)(g.rows * per_row)) {
        const long long r = (long long)i / per_row;
        long long e = (long long)i % per_row;
        const long long group = e / per_group;
        e %= per_group;
        const long long kh = e / (g.kernel[1] * cg);
        e %= g.kernel[1] * cg;
        const long long kw = e / cg;
        const long long c = e % cg;
        const long long row = g.row0 + r;
        const long long n = row / plane;
        const long long p = row % plane;
        const long long ih = saferocm_source(g, 0, p / g.out[1], kh);
        const long long iw = saferocm_source(g, 1, p % g.out[1], kw);
        T value = T_FROM_F32(0.0f);
        if (ih >= 0 && iw >= 0) {
            value = in[n * g.strides[0] + ih * g.strides[1] + iw * g.strides[2]
                       + (group * cg + c) * g.strides[3]];
        }
        col[i] = value;
    }
}
"#;

/// `out[n][oh][ow][o]` (contiguous) for one input channel per group:
/// output `o` reads channel `o / outputs_per_group`.
const DIRECT_BODY: &str = r#"
extern "C" __global__ void ENTRY(T* out, const T* in, const T* w, saferocm_conv g) {
    const unsigned long long total =
        (unsigned long long)(g.dims[0] * g.out[0] * g.out[1] * g.outputs);
    SAFEROCM_LOOP(total) {
        long long rest = (long long)i;
        const long long o = rest % g.outputs;
        rest /= g.outputs;
        const long long ow = rest % g.out[1];
        rest /= g.out[1];
        const long long oh = rest % g.out[0];
        const long long n = rest / g.out[0];
        const long long c = o / g.outputs_per_group;
        const T* base = in + n * g.strides[0] + c * g.strides[3];
        ACC acc = 0;
        for (long long kh = 0; kh < g.kernel[0]; ++kh) {
            const long long ih = saferocm_source(g, 0, oh, kh);
            if (ih < 0) {
                continue;
            }
            for (long long kw = 0; kw < g.kernel[1]; ++kw) {
                const long long iw = saferocm_source(g, 1, ow, kw);
                if (iw < 0) {
                    continue;
                }
                acc += LOAD(base[ih * g.strides[1] + iw * g.strides[2]])
                     * LOAD(w[o * g.weight_strides[0] + kh * g.weight_strides[1]
                              + kw * g.weight_strides[2]]);
            }
        }
        out[i] = STORE(acc);
    }
}
"#;

/// One kernel instantiation behind matrix products and convolutions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LinalgKernel {
    /// Stored-row BF16 matrix product with optional bias.
    Bf16RowAffine,
    /// The strided batched fallback GEMM.
    Gemm { dtype: DType },
    /// The matrix-vector kernel for products with `m == 1` or `n == 1`,
    /// with chunk loads (`vector`) or element loads through any strides,
    /// for weights of `weight` (`dtype`, or F16 or BF16 with F32 `dtype`).
    MatrixVector {
        dtype: DType,
        weight: DType,
        vector: bool,
    },
    /// The row-tiled kernel that folds each row as the matrix-vector
    /// kernel folds it alone, with chunk or element loads.
    MatrixVectorRows {
        dtype: DType,
        weight: DType,
        vector: bool,
    },
    /// The grouped matrix-vector kernel behind [`Gemm::linear_rows`].
    ///
    /// [`Gemm::linear_rows`]: crate::gemm::Gemm::linear_rows
    MatrixVectorGrouped {
        dtype: DType,
        vector: bool,
        select: bool,
    },
    /// im2col over NHWC input for convolutions and transposed
    /// convolutions.
    Im2col { dtype: DType },
    /// Direct convolution with one input channel per group (depthwise).
    Direct { dtype: DType },
}

impl LinalgKernel {
    pub fn source(&self) -> Result<&'static KernelSource> {
        static TEXT: OnceLock<[String; 2]> = OnceLock::new();
        let text = TEXT.get_or_init(|| {
            [
                format!("{CONV_PRELUDE}{IM2COL_BODY}"),
                format!("{CONV_PRELUDE}{DIRECT_BODY}"),
            ]
        });
        let params = |dtype: DType| {
            [
                ("T", TemplateArg::Type(dtype)),
                ("F64", TemplateArg::Int(i64::from(dtype == DType::F64))),
            ]
        };
        match *self {
            Self::Bf16RowAffine => {
                static TABLE: OnceLock<SourceTable> = OnceLock::new();
                instantiated(
                    &TABLE,
                    super::affine::AFFINE,
                    "saferocm_bf16_row_affine",
                    &[("T", TemplateArg::Type(DType::BF16))],
                )
            }
            Self::Gemm { dtype } => gemm_fallback_source(dtype),
            Self::MatrixVector {
                dtype,
                weight,
                vector,
            } => crate::gemv::gemv_source(dtype, weight, vector),
            Self::MatrixVectorRows {
                dtype,
                weight,
                vector,
            } => crate::gemv::gemv_rows_source(dtype, weight, vector),
            Self::MatrixVectorGrouped {
                dtype,
                vector,
                select,
            } => crate::gemv::grouped_source(dtype, vector, select),
            Self::Im2col { dtype } => {
                static TABLE: OnceLock<SourceTable> = OnceLock::new();
                instantiated(&TABLE, &text[0], "saferocm_im2col", &params(dtype))
            }
            Self::Direct { dtype } => {
                static TABLE: OnceLock<SourceTable> = OnceLock::new();
                instantiated(&TABLE, &text[1], "saferocm_conv_direct", &params(dtype))
            }
        }
    }

    /// Every supported instantiation for ahead-of-time compilation: each
    /// family for each dtype in [`LINALG_DTYPES`], and the matrix-vector
    /// kernels for F32 with F16 and BF16 weights.
    pub fn catalogue() -> Vec<LinalgKernel> {
        let matrix_vector = |dtype: DType, weight: DType| {
            [false, true].into_iter().flat_map(move |vector| {
                [
                    Self::MatrixVector {
                        dtype,
                        weight,
                        vector,
                    },
                    Self::MatrixVectorRows {
                        dtype,
                        weight,
                        vector,
                    },
                ]
            })
        };
        LINALG_DTYPES
            .into_iter()
            .flat_map(|dtype| {
                [
                    Self::Gemm { dtype },
                    Self::MatrixVectorGrouped {
                        dtype,
                        vector: false,
                        select: false,
                    },
                    Self::MatrixVectorGrouped {
                        dtype,
                        vector: false,
                        select: true,
                    },
                    Self::MatrixVectorGrouped {
                        dtype,
                        vector: true,
                        select: false,
                    },
                    Self::MatrixVectorGrouped {
                        dtype,
                        vector: true,
                        select: true,
                    },
                    Self::Im2col { dtype },
                    Self::Direct { dtype },
                ]
                .into_iter()
                .chain(matrix_vector(dtype, dtype))
            })
            .chain(
                [DType::F16, DType::BF16]
                    .into_iter()
                    .flat_map(|weight| matrix_vector(DType::F32, weight)),
            )
            .chain([Self::Bf16RowAffine])
            .collect()
    }
}
