//! RMS and layer normalization over the last axis in one launch.
//!
//! One group of `lanes` threads normalizes one row (or one group of a
//! row's features): lane `l` accumulates the elements `j = l, l + lanes,
//! ...` in ascending order, the lanes merge pairwise in shared memory, lane
//! `i` taking lane `i + s` for `s = lanes / 2, ..., 1`; then the outputs
//! are written, by the lanes that loaded the elements when a row has at most
//! 16 per lane (they keep them in registers), otherwise by every thread of
//! the block over the block's rows. The accumulation and
//! merge are those of the reduction kernel for `MeanSquare` and `moments`,
//! so a row reduced in the same lanes gives the same mean of squares, mean
//! and variance.

use std::sync::OnceLock;

use crate::dtype::DType;
use crate::error::{mul, Error, Result};
use crate::kernel::{
    KernelArgs, KernelCompiler, KernelSource, KernelValue, LaunchConfig, TemplateArg,
};
use crate::kernels::{instantiated, SourceTable};
use crate::stream::Stream;

use super::reduce::{single_pass_lanes, ReduceOrder};
use super::{blocks_per_multiprocessor, Array, MAX_RANK};

/// The input dtypes of [`Array::rms_norm`] and [`Array::layer_norm`].
pub const NORM_DTYPES: [DType; 4] = [DType::F32, DType::F16, DType::BF16, DType::F64];

/// The weight and bias dtypes for inputs of `dtype`: F32, F16 and BF16,
/// and F64 for F64 inputs.
pub fn norm_affine_dtypes(dtype: DType) -> &'static [DType] {
    if dtype == DType::F64 {
        &[DType::F64, DType::F32, DType::F16, DType::BF16]
    } else {
        &[DType::F32, DType::F16, DType::BF16]
    }
}

/// How [`Array::rms_norm`] scales the normalized value `v = x / sqrt(mean
/// of squares + epsilon)`, computed in `float` (`double` for F64).
#[derive(Clone, Copy, Debug)]
pub enum RmsNormScale<'a> {
    /// `v`, rounded once to the input dtype.
    Unit,
    /// `v` rounded to the input dtype, multiplied by the weight converted
    /// to the input dtype, and rounded once more.
    Rounded(&'a Array),
    /// `v * (weight + offset)` in the compute type, the weight converted to
    /// it and the offset added (rounded to it) only when nonzero, rounded
    /// once to the input dtype.
    Float { weight: &'a Array, offset: f32 },
}

/// The scale mode of an [`RmsNormKernel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RmsScaleMode {
    Unit,
    Rounded,
    Float,
}

impl RmsScaleMode {
    const fn code(self) -> i64 {
        match self {
            Self::Unit => 0,
            Self::Rounded => 1,
            Self::Float => 2,
        }
    }
}

/// How [`Array::layer_norm`] forms the normalized value from the row's
/// mean `m` and `d = sqrt(variance + epsilon)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LayerNormForm {
    /// `(x - m) / d`.
    Centered,
    /// `x * r - m * r` with `r = 1 / d`.
    Scaled,
}

/// Where [`Array::layer_norm`] rounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LayerNormRounding {
    /// The normalized value is rounded to the input dtype, then multiplied
    /// by the weight and added to the bias, each converted to the input
    /// dtype, with a rounding after each step.
    Input,
    /// Weight and bias are applied in the compute type and the result is
    /// rounded once.
    Float,
}

/// Parameters of [`Array::rms_norm`].
#[derive(Clone, Copy, Debug)]
pub struct RmsNormParams {
    pub epsilon: f32,
    /// Independent groups of the last axis, each normalized on its own;
    /// it must divide the axis.
    pub groups: usize,
    /// The order of the mean of squares; see [`Array::rms_norm`].
    pub order: ReduceOrder,
}

/// Parameters of [`Array::layer_norm`].
#[derive(Clone, Copy, Debug)]
pub struct LayerNormParams {
    pub epsilon: f32,
    /// The order of the moments; see [`Array::layer_norm`].
    pub order: ReduceOrder,
    pub form: LayerNormForm,
    pub rounding: LayerNormRounding,
}

/// The RMS normalization kernel for one input dtype, weight dtype (the
/// input dtype for [`RmsScaleMode::Unit`]) and scale mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RmsNormKernel {
    pub dtype: DType,
    pub weight: DType,
    pub scale: RmsScaleMode,
    /// Add a contiguous branch and retain the rounded sum.
    pub residual: bool,
}

/// The layer normalization kernel for one input dtype, weight and bias
/// dtype (the input dtype when neither is given), form and rounding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LayerNormKernel {
    pub dtype: DType,
    pub affine: DType,
    pub form: LayerNormForm,
    pub rounding: LayerNormRounding,
}

/// The L2 normalization kernel ([`Array::l2_normalize`]) for one dtype,
/// with the epsilon added under the root or taken as a floor of the norm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct L2NormKernel {
    pub dtype: DType,
    pub floor: bool,
}

/// The activation applied to the gate of [`Array::rms_norm_gated`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NormGate {
    /// `g / (1 + exp(-g))`.
    Silu,
    /// `1 / (1 + exp(-g))`.
    Sigmoid,
}

impl NormGate {
    const fn code(self) -> i64 {
        match self {
            Self::Silu => 1,
            Self::Sigmoid => 2,
        }
    }
}

/// The output-gated RMS normalization kernel ([`Array::rms_norm_gated`])
/// for one input dtype, one dtype of the weight and gate, and the gate's
/// activation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GatedRmsNormKernel {
    pub dtype: DType,
    pub weight: DType,
    pub gate: NormGate,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct NormGeometry {
    /// Leading dimensions and the input's strides over them, padded in
    /// front with size 1.
    dims: [i64; MAX_RANK - 1],
    strides: [i64; MAX_RANK - 1],
    feature_stride: i64,
    weight_stride: i64,
    bias_stride: i64,
    /// Rows times groups.
    rows: i64,
    groups: i64,
    /// Features per group.
    n: i64,
    epsilon: f32,
    offset: f32,
    lanes: i32,
    padding: i32,
}

impl KernelValue for NormGeometry {}

const NORM_BODY: &str = r#"
#pragma clang fp contract(off)
/* The value as a rounded `float`: the empty assembly keeps the compiler
   from converting an unrounded product straight to a 16-bit float, so
   each conversion rounds the `float` result once, as a separate kernel
   storing it would. */
__device__ inline float saferocm_float(float v) {
    __asm__ volatile("" : "+v"(v));
    return v;
}
#if KIND == 1
typedef double C;
#define LOAD(x) (x)
#define STORE(v) (v)
#define ROUND(v) (v)
#define SQRT(x) sqrt(x)
#else
typedef float C;
#define LOAD(x) T_TO_F32(x)
#define STORE(v) T_FROM_F32(saferocm_float(v))
#define ROUND(v) T_TO_F32(STORE(v))
#define SQRT(x) sqrtf(x)
#endif
#if WKIND == 1
#define LOADW(x) ((C)(x))
#else
#define LOADW(x) ((C)W_TO_F32(x))
#endif
#ifndef L2
#define L2 0
#endif
#ifndef GATE
#define GATE 0
#endif
#if KIND == 1
#define EXP(x) exp(x)
#else
#define EXP(x) expf(x)
#endif
struct saferocm_norm {
    long long dims[7];
    long long strides[7];
    long long feature_stride;
    long long weight_stride;
    long long bias_stride;
    long long rows;
    long long groups;
    long long n;
    float epsilon;
    float offset;
    int lanes;
    int padding;
};
#if LAYER
struct saferocm_moments {
    C a;
    C b;
    long long i;
};
typedef saferocm_moments St;
__device__ inline St saferocm_identity() {
    St s;
    s.a = (C)0;
    s.b = (C)0;
    s.i = 0;
    return s;
}
__device__ inline St saferocm_element(St s, C x) {
    s.i += 1;
    const C d = x - s.a;
    s.a = s.a + d / (C)s.i;
    s.b = s.b + d * (x - s.a);
    return s;
}
__device__ inline St saferocm_shfl_down(St s, int delta, int width) {
    s.a = __shfl_down(s.a, delta, width);
    s.b = __shfl_down(s.b, delta, width);
    s.i = __shfl_down(s.i, delta, width);
    return s;
}
__device__ inline St saferocm_merge(St x, St y) {
    if (y.i == 0) {
        return x;
    }
    if (x.i == 0) {
        return y;
    }
    const long long count = x.i + y.i;
    const C d = y.a - x.a;
    const C nx = (C)x.i;
    const C ny = (C)y.i;
    const C n = (C)count;
    x.a = x.a + d * (ny / n);
    x.b = x.b + y.b + d * d * (nx * ny / n);
    x.i = count;
    return x;
}
#else
typedef C St;
__device__ inline St saferocm_identity() { return -(C)0; }
__device__ inline St saferocm_element(St s, C x) { return s + x * x; }
__device__ inline St saferocm_merge(St x, St y) { return x + y; }
__device__ inline St saferocm_shfl_down(St s, int delta, int width) {
    return __shfl_down(s, delta, width);
}
#endif
/* `a / b` and `a % b` for nonnegative operands, in 32-bit arithmetic when
   both fit: 64-bit division is a long instruction sequence. */
__device__ inline long long saferocm_div(long long a, long long b, long long* rem) {
    if (((unsigned long long)a | (unsigned long long)b) <= 0xffffffffull) {
        const unsigned int q = (unsigned int)a / (unsigned int)b;
        *rem = (long long)((unsigned int)a - q * (unsigned int)b);
        return q;
    }
    const long long q = a / b;
    *rem = a - q * b;
    return q;
}
/* What the output pass needs of one row: where it starts, its first
   feature, and the mean and deviation (layer) or the inverse RMS. */
struct saferocm_row {
    long long base;
    long long f0;
    C a;
    C b;
};
/* The output element of input `x` at feature `f` of a row: `w` and `b`
   are the weight and bias elements at `f` as loaded (zero when absent). */
__device__ inline T saferocm_norm_output(
    C x, const saferocm_row& r, C w, C b, C gv, bool has_w, bool has_b, const saferocm_norm& g)
{
#if LAYER
    const C mean = r.a;
    const C deviation = r.b;
#if FORM == 1
    const C inverse = (C)1 / deviation;
    C y = x * inverse - mean * inverse;
#else
    C y = (x - mean) / deviation;
#endif
#if ROUNDING == 0
    y = ROUND(y);
    if (has_w) {
        y = ROUND(y * ROUND(w));
    }
    if (has_b) {
        y = ROUND(y + ROUND(b));
    }
#else
    if (has_w) {
        y = y * w;
    }
    if (has_b) {
        y = y + b;
    }
#endif
#else
#if L2
    C y = x / r.a;
#else
    C y = x * r.a;
#endif
#if SCALE == 1
    y = ROUND(y) * ROUND(w);
#elif SCALE == 2
    C scale = w;
    if (g.offset != 0.0f) {
        scale = scale + (C)g.offset;
    }
    y = y * scale;
#endif
#if GATE == 1
    y = y * (gv / ((C)1 + EXP(-gv)));
#elif GATE == 2
    y = y * ((C)1 / ((C)1 + EXP(-gv)));
#endif
#endif
    (void)gv;
    return STORE(y);
}
/* Elements each lane loads before folding them in, in order, into its
   accumulator, so that several loads are in flight even when a row has
   few lanes. */
#define SAFEROCM_BATCH 8
/* Rows of at most this many elements per lane keep them, with their
   weight and bias elements, in registers from one round of loads until
   the lane writes their outputs. */
#define SAFEROCM_HELD 16
#if RESIDUAL
/* Store exactly the sum that a separate addition would produce. Both the
   reduction and the output pass consume that rounded value. */
__device__ inline C saferocm_residual(T x, const T* branch, T* sum, long long i) {
    const T rounded = STORE(LOAD(x) + LOAD(branch[i]));
    sum[i] = rounded;
    return LOAD(rounded);
}
#define NORM_INPUT(j) saferocm_residual(row[(j) * g.feature_stride], branch, sum, v * g.n + (j))
#else
#define NORM_INPUT(j) LOAD(row[(j) * g.feature_stride])
#endif
extern "C" __global__ void ENTRY(
    T* out, const T* in, const W* weight, const W* bias, saferocm_norm g
#if RESIDUAL
    , const T* branch, T* sum
#endif
)
{
    extern __shared__ St saferocm_lanes[];
    saferocm_row* rows = (saferocm_row*)(saferocm_lanes + blockDim.x);
    const int tid = threadIdx.x;
    const int lanes = g.lanes;
    const int lane = tid % lanes;
    const long long per_block = blockDim.x / lanes;
    const bool held = g.n <= (long long)SAFEROCM_HELD * lanes;
    const bool has_w = weight != nullptr;
    const bool has_b = bias != nullptr;
    for (long long first = (long long)blockIdx.x * per_block; first < g.rows;
         first += (long long)gridDim.x * per_block) {
        const long long v = first + tid / lanes;
        const bool active = v < g.rows;
        long long base = 0;
        long long f0 = 0;
        if (active) {
            long long group;
            long long rest = saferocm_div(v, g.groups, &group);
            f0 = group * g.n;
            _Pragma("unroll") for (int d = 6; d >= 0; --d) {
                if (g.dims[d] != 1) {
                    long long idx;
                    rest = saferocm_div(rest, g.dims[d], &idx);
                    base += idx * g.strides[d];
                }
            }
        }
        const T* row = in + base + f0 * g.feature_stride;
        St s = saferocm_identity();
        C xs[SAFEROCM_HELD];
        C ws[SAFEROCM_HELD];
        C bs[SAFEROCM_HELD];
        if (held) {
            _Pragma("unroll") for (int k = 0; k < SAFEROCM_HELD; ++k) {
                const long long j = lane + (long long)k * lanes;
                xs[k] = (C)0;
                ws[k] = (C)0;
                bs[k] = (C)0;
                if (active && j < g.n) {
                    const long long f = f0 + j;
                    xs[k] = NORM_INPUT(j);
#if LAYER || SCALE != 0
                    if (has_w) {
                        ws[k] = LOADW(weight[f * g.weight_stride]);
                    }
#endif
#if LAYER
                    if (has_b) {
                        bs[k] = LOADW(bias[f * g.bias_stride]);
                    }
#endif
                }
            }
            _Pragma("unroll") for (int k = 0; k < SAFEROCM_HELD; ++k) {
                if (active && lane + (long long)k * lanes < g.n) {
                    s = saferocm_element(s, xs[k]);
                }
            }
        } else if (active) {
            long long j = lane;
            for (; j + (SAFEROCM_BATCH - 1) * lanes < g.n; j += SAFEROCM_BATCH * lanes) {
                C x[SAFEROCM_BATCH];
                _Pragma("unroll") for (int k = 0; k < SAFEROCM_BATCH; ++k) {
                    x[k] = NORM_INPUT(j + (long long)k * lanes);
                }
                _Pragma("unroll") for (int k = 0; k < SAFEROCM_BATCH; ++k) {
                    s = saferocm_element(s, x[k]);
                }
            }
            for (; j < g.n; j += lanes) {
                s = saferocm_element(s, NORM_INPUT(j));
            }
        }
        /* Merge rounds whose partner lies in another wavefront go through
           shared memory, the rest through shuffles; either way lane `i`
           takes lane `i + off`. */
        int off = lanes >> 1;
        if (off >= warpSize) {
            saferocm_lanes[tid] = s;
            __syncthreads();
            for (; off >= warpSize; off >>= 1) {
                if (lane < off) {
                    saferocm_lanes[tid] =
                        saferocm_merge(saferocm_lanes[tid], saferocm_lanes[tid + off]);
                }
                __syncthreads();
            }
            s = saferocm_lanes[tid];
        }
        const int width = lanes < warpSize ? lanes : warpSize;
        for (; off > 0; off >>= 1) {
            const St other = saferocm_shfl_down(s, off, width);
            if (lane < off) {
                s = saferocm_merge(s, other);
            }
        }
        if (active && lane == 0) {
            const St total = s;
            saferocm_row r;
            r.base = base;
            r.f0 = f0;
#if LAYER
            r.a = total.a;
            r.b = SQRT(total.b / (C)total.i + (C)g.epsilon);
#elif L2 == 1
            r.a = SQRT(total + (C)g.epsilon);
            r.b = (C)0;
#elif L2 == 2
            const C length = SQRT(total);
            const C lower = (C)g.epsilon;
            r.a = (length != length || lower != lower) ? length + lower
                                                       : (length > lower ? length : lower);
            r.b = (C)0;
#else
            r.a = (C)1 / SQRT(total / (C)g.n + (C)g.epsilon);
            r.b = (C)0;
#endif
            rows[tid / lanes] = r;
        }
        __syncthreads();
        if (held) {
            // Each lane writes the outputs of the elements it holds.
            if (active) {
                const saferocm_row r = rows[tid / lanes];
                _Pragma("unroll") for (int k = 0; k < SAFEROCM_HELD; ++k) {
                    const long long j = lane + (long long)k * lanes;
                    if (j < g.n) {
                        C gv = (C)0;
#if GATE
                        gv = LOADW(bias[v * g.n + j]);
#endif
                        out[v * g.n + j] =
                            saferocm_norm_output(xs[k], r, ws[k], bs[k], gv, has_w, has_b, g);
                    }
                }
            }
        } else {
            // Every thread of the block writes the block's rows.
            const long long count =
                (g.rows - first < per_block ? g.rows - first : per_block) * g.n;
            for (long long k = tid; k < count; k += blockDim.x) {
                long long j;
                const long long i = saferocm_div(k, g.n, &j);
                const saferocm_row r = rows[i];
                const long long f = r.f0 + j;
#if RESIDUAL
                // The block barrier above covers every sum in these rows.
                const C x = LOAD(sum[(first + i) * g.n + j]);
#else
                const C x = LOAD(in[r.base + f * g.feature_stride]);
#endif
                C w = (C)0;
                C b = (C)0;
#if LAYER || SCALE != 0
                if (has_w) {
                    w = LOADW(weight[f * g.weight_stride]);
                }
#endif
#if LAYER
                if (has_b) {
                    b = LOADW(bias[f * g.bias_stride]);
                }
#endif
                C gv = (C)0;
#if GATE
                gv = LOADW(bias[(first + i) * g.n + j]);
#endif
                out[(first + i) * g.n + j] =
                    saferocm_norm_output(x, r, w, b, gv, has_w, has_b, g);
            }
        }
        __syncthreads();
    }
}
"#;

fn kind(dtype: DType) -> i64 {
    i64::from(dtype == DType::F64)
}

fn source(
    table: &'static OnceLock<SourceTable>,
    base: &str,
    dtype: DType,
    affine: DType,
    params: [(&'static str, i64); 5],
) -> Result<&'static KernelSource> {
    instantiated(
        table,
        NORM_BODY,
        base,
        &[
            ("T", TemplateArg::Type(dtype)),
            ("W", TemplateArg::Type(affine)),
            ("KIND", TemplateArg::Int(kind(dtype))),
            ("WKIND", TemplateArg::Int(kind(affine))),
            (params[0].0, TemplateArg::Int(params[0].1)),
            (params[1].0, TemplateArg::Int(params[1].1)),
            (params[2].0, TemplateArg::Int(params[2].1)),
            (params[3].0, TemplateArg::Int(params[3].1)),
            (params[4].0, TemplateArg::Int(params[4].1)),
        ],
    )
}

impl RmsNormKernel {
    /// The kernel source, instantiated once per process.
    pub fn source(&self) -> Result<&'static KernelSource> {
        check_dtypes("rms_norm", self.dtype, Some(self.weight))?;
        static TABLE: OnceLock<SourceTable> = OnceLock::new();
        source(
            &TABLE,
            "saferocm_rms_norm",
            self.dtype,
            self.weight,
            [
                ("LAYER", 0),
                ("RESIDUAL", i64::from(self.residual)),
                ("SCALE", self.scale.code()),
                ("FORM", 0),
                ("ROUNDING", 0),
            ],
        )
    }

    /// Every instantiation, for ahead-of-time compilation.
    pub fn catalogue() -> Vec<RmsNormKernel> {
        let mut kernels = Vec::new();
        for dtype in NORM_DTYPES {
            for residual in [false, true] {
                kernels.push(Self {
                    dtype,
                    weight: dtype,
                    scale: RmsScaleMode::Unit,
                    residual,
                });
                for &weight in norm_affine_dtypes(dtype) {
                    for scale in [RmsScaleMode::Rounded, RmsScaleMode::Float] {
                        kernels.push(Self {
                            dtype,
                            weight,
                            scale,
                            residual,
                        });
                    }
                }
            }
        }
        kernels
    }
}

impl LayerNormKernel {
    /// The kernel source, instantiated once per process.
    pub fn source(&self) -> Result<&'static KernelSource> {
        check_dtypes("layer_norm", self.dtype, Some(self.affine))?;
        static TABLE: OnceLock<SourceTable> = OnceLock::new();
        source(
            &TABLE,
            "saferocm_layer_norm",
            self.dtype,
            self.affine,
            [
                ("LAYER", 1),
                ("RESIDUAL", 0),
                ("SCALE", 0),
                ("FORM", i64::from(self.form == LayerNormForm::Scaled)),
                (
                    "ROUNDING",
                    i64::from(self.rounding == LayerNormRounding::Float),
                ),
            ],
        )
    }

    /// Every instantiation, for ahead-of-time compilation.
    pub fn catalogue() -> Vec<LayerNormKernel> {
        let mut kernels = Vec::new();
        for dtype in NORM_DTYPES {
            for &affine in norm_affine_dtypes(dtype) {
                for form in [LayerNormForm::Centered, LayerNormForm::Scaled] {
                    for rounding in [LayerNormRounding::Input, LayerNormRounding::Float] {
                        kernels.push(Self {
                            dtype,
                            affine,
                            form,
                            rounding,
                        });
                    }
                }
            }
        }
        kernels
    }
}

impl L2NormKernel {
    /// The kernel source, instantiated once per process.
    pub fn source(&self) -> Result<&'static KernelSource> {
        check_dtypes("l2_normalize", self.dtype, None)?;
        static TABLE: OnceLock<SourceTable> = OnceLock::new();
        source(
            &TABLE,
            "saferocm_l2_norm",
            self.dtype,
            self.dtype,
            [
                ("LAYER", 0),
                ("SCALE", 0),
                ("FORM", 0),
                ("ROUNDING", 0),
                ("L2", if self.floor { 2 } else { 1 }),
            ],
        )
    }

    /// Every instantiation, for ahead-of-time compilation.
    pub fn catalogue() -> Vec<L2NormKernel> {
        NORM_DTYPES
            .iter()
            .flat_map(|&dtype| [false, true].map(|floor| Self { dtype, floor }))
            .collect()
    }
}

impl GatedRmsNormKernel {
    /// The kernel source, instantiated once per process.
    pub fn source(&self) -> Result<&'static KernelSource> {
        check_dtypes("rms_norm_gated", self.dtype, Some(self.weight))?;
        static TABLE: OnceLock<SourceTable> = OnceLock::new();
        source(
            &TABLE,
            "saferocm_gated_rms_norm",
            self.dtype,
            self.weight,
            [
                ("LAYER", 0),
                ("SCALE", RmsScaleMode::Float.code()),
                ("FORM", 0),
                ("ROUNDING", 0),
                ("GATE", self.gate.code()),
            ],
        )
    }

    /// Every instantiation, for ahead-of-time compilation.
    pub fn catalogue() -> Vec<GatedRmsNormKernel> {
        let mut kernels = Vec::new();
        for dtype in NORM_DTYPES {
            for &weight in norm_affine_dtypes(dtype) {
                for gate in [NormGate::Silu, NormGate::Sigmoid] {
                    kernels.push(Self {
                        dtype,
                        weight,
                        gate,
                    });
                }
            }
        }
        kernels
    }
}

fn check_dtypes(op: &'static str, dtype: DType, affine: Option<DType>) -> Result<()> {
    if !NORM_DTYPES.contains(&dtype) {
        return Err(Error::UnsupportedDType { op, dtype });
    }
    match affine {
        Some(affine) if affine != dtype && !norm_affine_dtypes(dtype).contains(&affine) => {
            Err(Error::UnsupportedDType { op, dtype: affine })
        }
        _ => Ok(()),
    }
}

fn invalid(op: &str, reason: String) -> Error {
    Error::InvalidArgument(format!("{op}: {reason}"))
}

/// Checks a `[width]` weight or bias on the stream's device.
fn check_affine(op: &str, stream: &Stream, affine: &Array, width: usize) -> Result<()> {
    affine.check_device(stream)?;
    if affine.shape() != [width] {
        return Err(invalid(
            op,
            format!(
                "weight and bias must have shape [{width}], got {:?}",
                affine.shape()
            ),
        ));
    }
    Ok(())
}

/// The launch shared by both normalizations.
struct Launch<'a> {
    op: &'static str,
    input: &'a Array,
    weight: Option<&'a Array>,
    bias: Option<&'a Array>,
    /// An array of the input's shape, read in the bias slot, contiguous.
    gate: Option<&'a Array>,
    groups: usize,
    epsilon: f32,
    offset: f32,
    order: ReduceOrder,
}

impl Launch<'_> {
    fn run(
        &self,
        stream: &Stream,
        source: &'static KernelSource,
        addition: Option<(&Array, &Array)>,
    ) -> Result<Array> {
        let input = self.input;
        let rank = input.rank();
        let width = input.shape()[rank - 1];
        let n = width / self.groups;
        let device = stream.device();
        let (lanes, block) = single_pass_lanes(device, n as u64, self.order)?;
        let out = Array::empty_on(stream, input.dtype, input.shape())?;
        if out.element_count() == 0 {
            return Ok(out);
        }
        let mut geometry = NormGeometry {
            dims: [1; MAX_RANK - 1],
            feature_stride: input.strides()[rank - 1],
            weight_stride: self.weight.map_or(0, |w| w.strides()[0]),
            bias_stride: self.bias.map_or(0, |b| b.strides()[0]),
            rows: (out.element_count() / n) as i64,
            groups: self.groups as i64,
            n: n as i64,
            epsilon: self.epsilon,
            offset: self.offset,
            lanes: lanes as i32,
            ..NormGeometry::default()
        };
        let lead = MAX_RANK - rank;
        for d in 0..rank - 1 {
            geometry.dims[lead + d] = input.shape()[d] as i64;
            geometry.strides[lead + d] = input.strides()[d];
        }
        let (function, _) = device.load_kernel(source, &KernelCompiler::global())?;
        let mut args = KernelArgs::new();
        args.buffer_at(&out.buffer, 0)?.input_at(
            &input.buffer,
            mul(
                input.layout.offset(),
                input.dtype.size(),
                "norm input offset",
            )?,
        )?;
        for affine in [self.weight, self.bias.or(self.gate)] {
            match affine {
                Some(affine) => args.input_at(
                    &affine.buffer,
                    mul(
                        affine.layout.offset(),
                        affine.dtype.size(),
                        "norm weight offset",
                    )?,
                )?,
                None => args.value(0u64),
            };
        }
        args.value(geometry);
        if let Some((branch, sum)) = addition {
            args.input_at(
                &branch.buffer,
                mul(
                    branch.layout.offset(),
                    branch.dtype.size(),
                    "RMS branch offset",
                )?,
            )?
            .buffer_at(&sum.buffer, 0)?;
        }
        let per_block = u64::from(block / lanes);
        let blocks = (geometry.rows as u64)
            .div_ceil(per_block)
            .clamp(1, u64::from(blocks_per_multiprocessor(device, 32)));
        let compute = input.dtype_compute_size();
        let state = if self.op == "layer_norm" {
            2 * compute + 8
        } else {
            compute
        };
        let row = 16 + 2 * compute;
        let config = LaunchConfig {
            grid: [blocks as u32, 1, 1],
            block: [block, 1, 1],
            shared_memory_bytes: (block as usize * state + per_block as usize * row) as u32,
        };
        // SAFETY: the kernel takes (out, in, weight, bias, geometry).
        // RESIDUAL appends (branch, sum), both contiguous arrays of the
        // output's shape and dtype checked or allocated in rms_norm. Each
        // sum has one writer, using the output's flat index, followed by
        // a block barrier before the output pass may read it. The kernel
        // writes elements `0..rows * n` of `out`, a fresh contiguous array of
        // that many elements; it reads the input at the positions of its
        // shape through its own strides (an `Array` invariant keeps them in
        // the buffer), and the weight and bias, checked to have shape
        // `[width]`, at `f * stride` for `f < width`. The shared memory holds
        // one state per thread of the block, then one row record per row
        // of the block.
        unsafe { function.launch(stream, config, &args)? };
        Ok(out)
    }

    fn check(&self, stream: &Stream) -> Result<()> {
        let input = self.input;
        input.check_device(stream)?;
        let rank = input.rank();
        if rank == 0 {
            return Err(invalid(self.op, "a scalar has no feature axis".into()));
        }
        let width = input.shape()[rank - 1];
        if self.groups == 0 || !width.is_multiple_of(self.groups) {
            return Err(invalid(
                self.op,
                format!("{} groups do not divide {width} features", self.groups),
            ));
        }
        if !self.epsilon.is_finite() || !self.offset.is_finite() {
            return Err(invalid(self.op, "epsilon and offset must be finite".into()));
        }
        for affine in [self.weight, self.bias].into_iter().flatten() {
            check_affine(self.op, stream, affine, width)?;
        }
        if let Some(gate) = self.gate {
            gate.check_device(stream)?;
            if gate.shape() != input.shape() || !gate.is_contiguous() {
                return Err(invalid(
                    self.op,
                    format!(
                        "the gate must be contiguous with the input's shape {:?}, got {:?}",
                        input.shape(),
                        gate.shape()
                    ),
                ));
            }
        }
        Ok(())
    }
}

impl Array {
    fn dtype_compute_size(&self) -> usize {
        if self.dtype == DType::F64 {
            8
        } else {
            4
        }
    }

    /// RMS normalization over the last axis, in `params.groups` equal
    /// groups of it, as a new contiguous array of the same shape and dtype
    /// (F32, F16, BF16 or F64) in one launch, with the input read through
    /// any strides.
    ///
    /// Each group's mean of squares is accumulated in `float` (`double` for
    /// F64) in `params.order`: [`ReduceOrder::Lanes`] as for
    /// [`Array::reduce_ordered`], and [`ReduceOrder::Auto`] in the lanes
    /// `Auto` uses for an unsegmented row of that length (the same on every
    /// device), so the mean of squares equals `reduce_ordered` with
    /// `MeanSquare` in the same order for groups of at most `AUTO_ROW`
    /// (4,096) elements, which `Auto` does not cut into segments. Then
    /// `v = x * (1 / sqrt(mean + epsilon))` and `scale` gives the output.
    /// The weight (shape `[features]`, any stride) is F32, F16 or BF16, or
    /// also F64 for an F64 input.
    ///
    /// The result is (normalized, optional sum). A contiguous `branch` of
    /// the input shape and dtype is added before normalization. The sum
    /// rounds to the input dtype and is returned in a separate array.
    pub fn rms_norm(
        &self,
        stream: &Stream,
        branch: Option<&Array>,
        scale: RmsNormScale<'_>,
        params: &RmsNormParams,
    ) -> Result<(Array, Option<Array>)> {
        let (weight, mode, offset) = match scale {
            RmsNormScale::Unit => (None, RmsScaleMode::Unit, 0.0),
            RmsNormScale::Rounded(weight) => (Some(weight), RmsScaleMode::Rounded, 0.0),
            RmsNormScale::Float { weight, offset } => (Some(weight), RmsScaleMode::Float, offset),
        };
        let kernel = RmsNormKernel {
            dtype: self.dtype,
            weight: weight.map_or(self.dtype, |w| w.dtype),
            scale: mode,
            residual: branch.is_some(),
        };
        check_dtypes("rms_norm", kernel.dtype, Some(kernel.weight))?;
        let launch = Launch {
            op: "rms_norm",
            input: self,
            weight,
            bias: None,
            gate: None,
            groups: params.groups,
            epsilon: params.epsilon,
            offset,
            order: params.order,
        };
        launch.check(stream)?;
        let sum = if let Some(branch) = branch {
            branch.check_device(stream)?;
            branch.expect_dtype("rms_norm branch", self.dtype)?;
            if self.shape() != branch.shape() || !branch.is_contiguous() {
                return Err(invalid(
                    "rms_norm",
                    "branch must be contiguous and match the input shape".into(),
                ));
            }
            Some(Self::empty_on(stream, self.dtype, self.shape())?)
        } else {
            None
        };
        let normalized = launch.run(stream, kernel.source()?, branch.zip(sum.as_ref()))?;
        Ok((normalized, sum))
    }

    /// Layer normalization over the last axis as a new contiguous array of
    /// the same shape and dtype (F32, F16, BF16 or F64) in one launch, with
    /// the input read through any strides.
    ///
    /// Each row's mean and population variance are accumulated in `float`
    /// (`double` for F64) as [`Array::moments_into`] does, in
    /// `params.order` ([`ReduceOrder::Auto`] as for [`Array::rms_norm`]),
    /// so they equal `moments_into` in the same order for rows of at most
    /// `AUTO_ROW` elements. With `d = sqrt(variance + epsilon)`, the normalized
    /// value follows `params.form`, then the optional weight and bias
    /// (shape `[features]`, any stride, one dtype: F32, F16 or BF16, or
    /// also F64 for an F64 input) apply as `params.rounding` says.
    pub fn layer_norm(
        &self,
        stream: &Stream,
        weight: Option<&Array>,
        bias: Option<&Array>,
        params: &LayerNormParams,
    ) -> Result<Array> {
        let affine = match (weight, bias) {
            (Some(w), Some(b)) if w.dtype != b.dtype => {
                return Err(Error::DTypeMismatch {
                    op: "layer_norm",
                    expected: w.dtype,
                    found: b.dtype,
                })
            }
            (Some(a), _) | (None, Some(a)) => a.dtype,
            (None, None) => self.dtype,
        };
        let kernel = LayerNormKernel {
            dtype: self.dtype,
            affine,
            form: params.form,
            rounding: params.rounding,
        };
        check_dtypes("layer_norm", kernel.dtype, Some(affine))?;
        let launch = Launch {
            op: "layer_norm",
            input: self,
            weight,
            bias,
            gate: None,
            groups: 1,
            epsilon: params.epsilon,
            offset: 0.0,
            order: params.order,
        };
        launch.check(stream)?;
        launch.run(stream, kernel.source()?, None)
    }

    /// L2 normalization over the last axis as a new contiguous array of the
    /// same shape and dtype (F32, F16, BF16 or F64) in one launch, with the
    /// input read through any strides: `x / sqrt(s + epsilon)`, or with
    /// `floor` `x / max(sqrt(s), epsilon)` (NaN propagating), where `s` is
    /// the row's sum of squares. Everything is computed in `float`
    /// (`double` for F64) and rounded once to the dtype.
    ///
    /// The sum is accumulated as [`Array::rms_norm`] accumulates its sum
    /// with [`ReduceOrder::Auto`], so it equals `reduce` with `Sum` over
    /// the squares whenever that reduction runs in one pass.
    pub fn l2_normalize(&self, stream: &Stream, epsilon: f32, floor: bool) -> Result<Array> {
        let kernel = L2NormKernel {
            dtype: self.dtype,
            floor,
        };
        check_dtypes("l2_normalize", kernel.dtype, None)?;
        let launch = Launch {
            op: "l2_normalize",
            input: self,
            weight: None,
            bias: None,
            gate: None,
            groups: 1,
            epsilon,
            offset: 0.0,
            order: ReduceOrder::Auto,
        };
        launch.check(stream)?;
        launch.run(stream, kernel.source()?, None)
    }

    /// RMS normalization with a weight and an activated gate in one
    /// launch: per group of `params.groups` equal groups of the last axis,
    /// `v = x * (1 / sqrt(mean of squares + epsilon))` as
    /// [`Array::rms_norm`] computes it, then `(v * w) * a(g)` in `float`
    /// (`double` for F64) with `a` the gate's activation, rounded once to
    /// the input dtype. The weight has shape `[features]` (any stride); the
    /// gate has the input's shape, is contiguous and has the weight's
    /// dtype.
    pub fn rms_norm_gated(
        &self,
        stream: &Stream,
        weight: &Array,
        gate: &Array,
        activation: NormGate,
        params: &RmsNormParams,
    ) -> Result<Array> {
        let kernel = GatedRmsNormKernel {
            dtype: self.dtype,
            weight: weight.dtype,
            gate: activation,
        };
        check_dtypes("rms_norm_gated", kernel.dtype, Some(kernel.weight))?;
        gate.expect_dtype_of("rms_norm_gated", weight.dtype)?;
        let launch = Launch {
            op: "rms_norm_gated",
            input: self,
            weight: Some(weight),
            bias: None,
            gate: Some(gate),
            groups: params.groups,
            epsilon: params.epsilon,
            offset: 0.0,
            order: params.order,
        };
        launch.check(stream)?;
        launch.run(stream, kernel.source()?, None)
    }
}
