//! The reduction kernel template and its instantiations.
//!
//! One template covers every reduction. A row is one output position: its
//! kept index is decomposed over up to eight kept dimensions (once per
//! row), and its reduced index `j` addresses the input through one reduced
//! dimension (`j * stride`) or, for reduced axes that do not merge, through
//! up to eight reduced dimensions. A group of `group` threads (a power of
//! two, independent of the wavefront size) reduces one row: lane `l`
//! accumulates the elements `j = l, l + group, ...` of its range in
//! ascending order, then the lanes merge pairwise (in shared memory across
//! wavefronts, by shuffles within one), lane `i` taking lane `i + s` for
//! `s = group / 2, ..., 1`.
//!
//! The launch stage is a runtime argument: 0 reduces whole rows into the
//! outputs, 1 reduces contiguous segments of rows into partial states, 2
//! merges a row's partial states into the outputs, 4 runs stages 1 and 2
//! for a row in one group with the same order, and 3 (softmax only) writes
//! the normalized elements from a row's final state.

use std::sync::OnceLock;

use crate::dtype::DType;
use crate::error::Result;
use crate::kernel::{KernelSource, TemplateArg};
use crate::kernels::{instantiated, SourceTable};

/// Reduced-dimension buckets: one reduced dimension addressed by its
/// stride, or up to eight decomposed per element.
pub const REDUCED_BUCKETS: [usize; 2] = [1, 8];

/// Bytes reserved per partial state, the largest `saferocm_state` (two
/// 64-bit accumulators and an index).
pub(crate) const STATE_BYTES: usize = 24;

const REDUCE_BODY: &str = r#"
#pragma clang fp contract(off)
#if KIND == 0
typedef float C;
#define LOAD(x) A_TO_F32(x)
#define STORE_O(v) O_FROM_F32(v)
#define INF __builtin_inff()
#define QNAN __builtin_nanf("")
#define EXP(x) expf(x)
#define LOG(x) logf(x)
#define LOWEST (-INF)
#define HIGHEST INF
#elif KIND == 1
typedef double C;
#define LOAD(x) (x)
#define STORE_O(v) ((O)(v))
#define INF __builtin_inf()
#define QNAN __builtin_nan("")
#define EXP(x) exp(x)
#define LOG(x) log(x)
#define LOWEST (-INF)
#define HIGHEST INF
#elif KIND == 2
typedef long long C;
#define LOAD(x) ((C)(x))
#define STORE_O(v) ((O)(v))
#define LOWEST ((long long)(1ull << 63))
#define HIGHEST ((long long)(~0ull >> 1))
#else
typedef unsigned long long C;
#define LOAD(x) ((C)(x))
#define STORE_O(v) ((O)(v))
#define LOWEST 0ull
#define HIGHEST (~0ull)
#endif

struct saferocm_state {
    C a;
    C b;
    long long i;
};
typedef saferocm_state St;

struct saferocm_reduce_geometry {
    long long kdims[8];
    long long kin[8];
    long long kout0[8];
    long long kout1[8];
    long long rdims[RD];
    long long rin[RD];
    long long rout[RD];
};

__device__ inline bool saferocm_is_nan(C x) {
#if KIND <= 1
    return x != x;
#else
    return false;
#endif
}

__device__ inline C saferocm_add(C a, C b) {
#if KIND <= 1
    return a + b;
#else
    return (C)((unsigned long long)a + (unsigned long long)b);
#endif
}

__device__ inline C saferocm_mul(C a, C b) {
#if KIND <= 1
    return a * b;
#else
    return (C)((unsigned long long)a * (unsigned long long)b);
#endif
}

__device__ inline C saferocm_max(C a, C x) {
    if (saferocm_is_nan(a)) {
        return a;
    }
    if (saferocm_is_nan(x)) {
        return x;
    }
#if KIND <= 1
    if (a == x) {
        return __builtin_signbit(a) ? x : a;
    }
#endif
    return x > a ? x : a;
}

__device__ inline C saferocm_min(C a, C x) {
    if (saferocm_is_nan(a)) {
        return a;
    }
    if (saferocm_is_nan(x)) {
        return x;
    }
#if KIND <= 1
    if (a == x) {
        return __builtin_signbit(a) ? a : x;
    }
#endif
    return x < a ? x : a;
}

/* Whether candidate (bv, bi) replaces (av, ai): NaN first, then the
   larger (ARGMAX) or smaller (ARGMIN) value, then the lower index. An
   index of -1 marks the empty state. */
__device__ inline bool saferocm_arg_takes(C av, long long ai, C bv, long long bi) {
    if (bi < 0) {
        return false;
    }
    if (ai < 0) {
        return true;
    }
    const bool an = saferocm_is_nan(av);
    const bool bn = saferocm_is_nan(bv);
    if (an || bn) {
        return bn && (!an || bi < ai);
    }
#if OP == 8
    if (bv > av) {
        return true;
    }
    if (bv < av) {
        return false;
    }
#else
    if (bv < av) {
        return true;
    }
    if (bv > av) {
        return false;
    }
#endif
    return bi < ai;
}

__device__ inline St saferocm_identity() {
    St s;
    s.a = (C)0;
    s.b = (C)0;
    s.i = 0;
#if OP == 0 || OP == 4 || OP == 5
#if KIND <= 1
    s.a = -(C)0;
#endif
#elif OP == 1 || OP == 7
    s.a = (C)1;
#elif OP == 2
    s.a = LOWEST;
#elif OP == 3
    s.a = HIGHEST;
#elif OP == 8 || OP == 9
    s.i = -1;
#elif OP >= 11
    s.a = -INF;
#endif
    return s;
}

__device__ inline St saferocm_merge(St x, St y) {
#if OP == 0 || OP == 4 || OP == 5
    x.a = saferocm_add(x.a, y.a);
#elif OP == 1
    x.a = saferocm_mul(x.a, y.a);
#elif OP == 2
    x.a = saferocm_max(x.a, y.a);
#elif OP == 3
    x.a = saferocm_min(x.a, y.a);
#elif OP == 6
    x.a = (x.a != 0 || y.a != 0) ? 1 : 0;
#elif OP == 7
    x.a = (x.a != 0 && y.a != 0) ? 1 : 0;
#elif OP == 8 || OP == 9
    if (saferocm_arg_takes(x.a, x.i, y.a, y.i)) {
        return y;
    }
#elif OP == 10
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
#elif OP >= 11
    if (x.a != x.a || y.a != y.a) {
        x.a = QNAN;
        x.b = QNAN;
        return x;
    }
    const C m = saferocm_max(x.a, y.a);
    if (m == -INF) {
        x.a = m;
        x.b = (C)0;
        return x;
    }
    const C sx = x.b == (C)0 ? (C)0 : x.b * EXP(x.a - m);
    const C sy = y.b == (C)0 ? (C)0 : y.b * EXP(y.a - m);
    x.a = m;
    x.b = sx + sy;
#endif
    return x;
}

__device__ inline St saferocm_element(St s, C x, long long j) {
#if OP == 0 || OP == 4
    s.a = saferocm_add(s.a, x);
#elif OP == 5
    s.a = s.a + x * x;
#elif OP == 1
    s.a = saferocm_mul(s.a, x);
#elif OP == 2
    s.a = saferocm_max(s.a, x);
#elif OP == 3
    s.a = saferocm_min(s.a, x);
#elif OP == 6
    s.a = (s.a != 0 || x != 0) ? 1 : 0;
#elif OP == 7
    s.a = (s.a != 0 && x != 0) ? 1 : 0;
#elif OP == 8 || OP == 9
    if (saferocm_arg_takes(s.a, s.i, x, j)) {
        s.a = x;
        s.i = j;
    }
#elif OP == 10
    s.i += 1;
    const C d = x - s.a;
    s.a = s.a + d / (C)s.i;
    s.b = s.b + d * (x - s.a);
#elif OP >= 11
    St e;
    e.a = x;
    e.b = (C)1;
    e.i = 0;
    s = saferocm_merge(s, e);
#endif
    return s;
}

__device__ inline void saferocm_finish(
    St s, void* out0, void* out1, St* fin, long long row, long long o0, long long o1, long long n)
{
    O* p0 = (O*)out0;
    O* p1 = (O*)out1;
    (void)p0;
    (void)p1;
    (void)fin;
    (void)row;
    (void)o1;
    (void)n;
#if OP <= 3
    p0[o0] = STORE_O(s.a);
#elif OP == 4 || OP == 5
    p0[o0] = STORE_O(s.a / (C)n);
#elif OP == 6 || OP == 7
    p0[o0] = s.a != 0 ? 1 : 0;
#elif OP == 8 || OP == 9
    p0[o0] = (O)s.i;
#elif OP == 10
    p0[o0] = STORE_O(s.i > 0 ? s.a : QNAN);
    p1[o1] = STORE_O(s.i > 0 ? s.b / (C)s.i : QNAN);
#elif OP == 11
    p0[o0] = STORE_O(s.a);
    p1[o1] = STORE_O(s.a - s.a == (C)0 ? s.b : QNAN);
#else
    fin[row] = s;
#endif
}

/* `a / b` with `*rem = a % b` for nonnegative operands, in 32-bit
   arithmetic when both fit: 64-bit division is a long instruction
   sequence. */
__device__ inline long long saferocm_divmod(long long a, long long b, long long* rem) {
    if (((unsigned long long)a | (unsigned long long)b) <= 0xffffffffull) {
        const unsigned int q = (unsigned int)a / (unsigned int)b;
        *rem = (long long)((unsigned int)a - q * (unsigned int)b);
        return q;
    }
    const long long q = a / b;
    *rem = a - q * b;
    return q;
}

__device__ inline long long saferocm_reduced_offset(
    const saferocm_reduce_geometry& g, const long long* strides, long long j)
{
#if RD == 1
    (void)g;
    return j * strides[0];
#else
    long long off = 0;
    long long rest = j;
    _Pragma("unroll") for (int d = RD - 1; d >= 0; --d) {
        if (g.rdims[d] != 1) {
            long long idx;
            rest = saferocm_divmod(rest, g.rdims[d], &idx);
            off += idx * strides[d];
        }
    }
    return off;
#endif
}

/* Pairwise merge of a group's lanes `0 <= lane < 2 * off` (lane `i` takes
   lane `i + s` for `s = off, ..., 1`), in shared memory with block
   barriers while partners are in another wavefront, then by shuffles.
   Every thread of the block takes part; lane 0 returns the result. */
__device__ inline St saferocm_group_merge(St s, St* lanes, int tid, int lane, int group, int off)
{
    if (off >= warpSize) {
        lanes[tid] = s;
        __syncthreads();
        for (; off >= warpSize; off >>= 1) {
            if (lane < off) {
                lanes[tid] = saferocm_merge(lanes[tid], lanes[tid + off]);
            }
            __syncthreads();
        }
        s = lanes[tid];
    }
    const int width = group < warpSize ? group : warpSize;
    for (; off > 0; off >>= 1) {
        St other;
        other.a = __shfl_down(s.a, off, width);
        other.b = __shfl_down(s.b, off, width);
        other.i = __shfl_down(s.i, off, width);
        if (lane < off) {
            s = saferocm_merge(s, other);
        }
    }
    return s;
}

extern "C" __global__ void ENTRY(
    const A* in, void* out0, void* out1, St* part, St* fin,
    long long rows, long long n, long long segs, long long seg_len, int stage, int group,
    int merge_group, saferocm_reduce_geometry g)
{
    extern __shared__ St saferocm_lanes[];
    const int tid = threadIdx.x;
    const int lane = tid % group;
    const long long groups = blockDim.x / group;
    const long long virt = stage == 2 || stage == 4 ? rows : rows * segs;
    for (long long first = (long long)blockIdx.x * groups; first < virt;
         first += (long long)gridDim.x * groups) {
        const long long v = first + tid / group;
        const bool active = v < virt;
        long long row = 0;
        long long seg = 0;
        if (active) {
            if (stage == 2 || stage == 4) {
                row = v;
            } else {
                row = saferocm_divmod(v, segs, &seg);
            }
        }
        long long io = 0;
        long long o0 = 0;
        long long o1 = 0;
        {
            long long rest = row;
            _Pragma("unroll") for (int d = 7; d >= 0; --d) {
                if (g.kdims[d] != 1) {
                    long long idx;
                    rest = saferocm_divmod(rest, g.kdims[d], &idx);
                    io += idx * g.kin[d];
                    o0 += idx * g.kout0[d];
                    o1 += idx * g.kout1[d];
                }
            }
        }
        const long long lo = seg * seg_len;
        const long long hi = lo + seg_len < n ? lo + seg_len : n;
        if (stage == 3) {
#if OP >= 12
            if (active) {
                const St st = fin[row];
                const bool finite = st.a - st.a == (C)0;
                O* out = (O*)out0;
                for (long long j = lo + lane; j < hi; j += group) {
                    const C x = LOAD(in[io + saferocm_reduced_offset(g, g.rin, j)]);
                    C y;
#if OP == 12
                    y = EXP(x - st.a) / st.b;
#else
                    y = (x - st.a) - LOG(st.b);
#endif
                    out[o0 + saferocm_reduced_offset(g, g.rout, j)] = STORE_O(finite ? y : QNAN);
                }
            }
#endif
            continue;
        }
        if (stage == 4) {
            /* Stages 1 and 2 in one pass, in their order: the group folds
               and merges each segment, merge lane `seg % merge_group` takes
               the segment's state in segment order, then the merge lanes
               merge. */
            St merged = saferocm_identity();
            for (long long seg_i = 0; seg_i < segs; ++seg_i) {
                const long long first_j = seg_i * seg_len;
                const long long end_j = first_j + seg_len < n ? first_j + seg_len : n;
                St part_s = saferocm_identity();
                if (active) {
                    for (long long j = first_j + lane; j < end_j; j += group) {
                        part_s = saferocm_element(
                            part_s, LOAD(in[io + saferocm_reduced_offset(g, g.rin, j)]), j);
                    }
                }
                part_s = saferocm_group_merge(part_s, saferocm_lanes, tid, lane, group, group >> 1);
                __syncthreads();
                if (lane == 0) {
                    saferocm_lanes[tid] = part_s;
                }
                __syncthreads();
                if (lane == (int)(seg_i % merge_group)) {
                    merged = saferocm_merge(merged, saferocm_lanes[tid - lane]);
                }
                __syncthreads();
            }
            merged = saferocm_group_merge(merged, saferocm_lanes, tid, lane, group, merge_group >> 1);
            if (active && lane == 0) {
                saferocm_finish(merged, out0, out1, fin, row, o0, o1, n);
            }
            __syncthreads();
            continue;
        }
        St s = saferocm_identity();
        if (active) {
            if (stage == 2) {
                for (long long j = lane; j < segs; j += group) {
                    s = saferocm_merge(s, part[row * segs + j]);
                }
            } else {
                for (long long j = lo + lane; j < hi; j += group) {
                    s = saferocm_element(s, LOAD(in[io + saferocm_reduced_offset(g, g.rin, j)]), j);
                }
            }
        }
        /* Rounds whose partner lies in another wavefront merge through
           shared memory, the rest through shuffles; either way lane `i`
           takes lane `i + off`. */
        s = saferocm_group_merge(s, saferocm_lanes, tid, lane, group, group >> 1);
        if (active && lane == 0) {
            if (stage == 1) {
                part[v] = s;
            } else {
                saferocm_finish(s, out0, out1, fin, row, o0, o1, n);
            }
        }
        __syncthreads();
    }
}
"#;

/// Value reductions: the output has the input's dtype, except
/// [`ReduceOp::MeanSquare`], whose output has the accumulator dtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    Sum,
    Prod,
    /// NaN if any element is NaN; `+0` over `-0`.
    Max,
    /// NaN if any element is NaN; `-0` over `+0`.
    Min,
    Mean,
    /// The mean of the squared elements, in the accumulator dtype; the
    /// reduction RMS normalization needs.
    MeanSquare,
    /// Logical or of Bool.
    Any,
    /// Logical and of Bool.
    All,
}

impl ReduceOp {
    pub const ALL: [ReduceOp; 8] = [
        Self::Sum,
        Self::Prod,
        Self::Max,
        Self::Min,
        Self::Mean,
        Self::MeanSquare,
        Self::Any,
        Self::All,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Prod => "prod",
            Self::Max => "max",
            Self::Min => "min",
            Self::Mean => "mean",
            Self::MeanSquare => "mean_square",
            Self::Any => "any",
            Self::All => "all",
        }
    }

    /// Whether the reduction is defined for `dtype`: `Sum` and `Prod` for
    /// every numeric type, `Max` and `Min` for every dtype, `Mean` and
    /// `MeanSquare` for floats, `Any` and `All` for Bool.
    pub fn supports(self, dtype: DType) -> bool {
        match self {
            Self::Sum | Self::Prod => dtype != DType::Bool,
            Self::Max | Self::Min => true,
            Self::Mean | Self::MeanSquare => dtype.is_float(),
            Self::Any | Self::All => dtype == DType::Bool,
        }
    }

    /// The output dtype for an input of `dtype`.
    pub fn output(self, dtype: DType) -> DType {
        match self {
            Self::MeanSquare => accumulator_dtype(dtype),
            _ => dtype,
        }
    }

    /// Whether the reduction of an empty axis fails instead of producing
    /// an identity.
    pub const fn needs_elements(self) -> bool {
        matches!(self, Self::Max | Self::Min)
    }

    const fn code(self) -> i64 {
        match self {
            Self::Sum => 0,
            Self::Prod => 1,
            Self::Max => 2,
            Self::Min => 3,
            Self::Mean => 4,
            Self::MeanSquare => 5,
            Self::Any => 6,
            Self::All => 7,
        }
    }
}

/// Index reductions; the index dtype is I32 or I64.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArgOp {
    ArgMax,
    ArgMin,
}

impl ArgOp {
    pub const ALL: [ArgOp; 2] = [Self::ArgMax, Self::ArgMin];

    pub const fn name(self) -> &'static str {
        match self {
            Self::ArgMax => "argmax",
            Self::ArgMin => "argmin",
        }
    }
}

/// The index dtypes of arg reductions, top-k and sorting.
pub const ARG_INDEX_DTYPES: [DType; 2] = [DType::I32, DType::I64];

/// The dtype float reductions accumulate in: F64 for F64, F32 for the
/// other float dtypes. Statistics outputs (`MeanSquare`, moments, max and
/// sum of exponentials) have this dtype.
pub fn accumulator_dtype(dtype: DType) -> DType {
    if dtype == DType::F64 {
        DType::F64
    } else {
        DType::F32
    }
}

/// What a reduction kernel computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReduceKind {
    Value(ReduceOp),
    Arg(ArgOp),
    /// Mean and population variance (Welford per lane, Chan merges).
    Moments,
    /// Row maximum and the sum of `exp(x - max)` (online rescaling).
    MaxSumExp,
    Softmax,
    LogSoftmax,
}

impl ReduceKind {
    const fn code(self) -> i64 {
        match self {
            Self::Value(op) => op.code(),
            Self::Arg(ArgOp::ArgMax) => 8,
            Self::Arg(ArgOp::ArgMin) => 9,
            Self::Moments => 10,
            Self::MaxSumExp => 11,
            Self::Softmax => 12,
            Self::LogSoftmax => 13,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Value(op) => op.name(),
            Self::Arg(op) => op.name(),
            Self::Moments => "moments",
            Self::MaxSumExp => "max_sum_exp",
            Self::Softmax => "softmax",
            Self::LogSoftmax => "log_softmax",
        }
    }

    pub fn supports(self, dtype: DType) -> bool {
        match self {
            Self::Value(op) => op.supports(dtype),
            Self::Arg(_) => true,
            _ => dtype.is_float(),
        }
    }
}

/// One reduction instantiation. `output` is the dtype of the outputs:
/// [`ReduceOp::output`] for value reductions, the index dtype for arg
/// reductions, the accumulator dtype for moments and max/sum-exp, the
/// input dtype for softmax. `reduced` is a bucket of [`REDUCED_BUCKETS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ReduceKernel {
    pub kind: ReduceKind,
    pub dtype: DType,
    pub output: DType,
    pub reduced: usize,
}

fn value_class(dtype: DType) -> i64 {
    match dtype {
        DType::F32 | DType::F16 | DType::BF16 => 0,
        DType::F64 => 1,
        DType::I8 | DType::I16 | DType::I32 | DType::I64 => 2,
        _ => 3,
    }
}

impl ReduceKernel {
    /// The kernel source, instantiated once per process.
    pub fn source(&self) -> Result<&'static KernelSource> {
        static TABLE: OnceLock<SourceTable> = OnceLock::new();
        instantiated(
            &TABLE,
            REDUCE_BODY,
            "saferocm_reduce",
            &[
                ("A", TemplateArg::Type(self.dtype)),
                ("O", TemplateArg::Type(self.output)),
                ("OP", TemplateArg::Int(self.kind.code())),
                ("KIND", TemplateArg::Int(value_class(self.dtype))),
                ("RD", TemplateArg::Int(self.reduced as i64)),
            ],
        )
    }

    /// Every instantiation the reductions can launch, in both reduced
    /// buckets: each value reduction for its supported dtypes, arg
    /// reductions for every dtype and index dtype, and moments, max/sum-exp,
    /// softmax and log-softmax for the float dtypes.
    pub fn catalogue() -> Vec<ReduceKernel> {
        let mut kernels = Vec::new();
        for reduced in REDUCED_BUCKETS {
            for dtype in DType::ALL {
                for op in ReduceOp::ALL.into_iter().filter(|op| op.supports(dtype)) {
                    kernels.push(Self {
                        kind: ReduceKind::Value(op),
                        dtype,
                        output: op.output(dtype),
                        reduced,
                    });
                }
                for op in ArgOp::ALL {
                    for output in ARG_INDEX_DTYPES {
                        kernels.push(Self {
                            kind: ReduceKind::Arg(op),
                            dtype,
                            output,
                            reduced,
                        });
                    }
                }
                if dtype.is_float() {
                    let acc = accumulator_dtype(dtype);
                    for (kind, output) in [
                        (ReduceKind::Moments, acc),
                        (ReduceKind::MaxSumExp, acc),
                        (ReduceKind::Softmax, dtype),
                        (ReduceKind::LogSoftmax, dtype),
                    ] {
                        kernels.push(Self {
                            kind,
                            dtype,
                            output,
                            reduced,
                        });
                    }
                }
            }
        }
        kernels
    }
}
