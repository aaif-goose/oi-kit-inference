//! F16 and BF16 products in a matrix instruction order ([`MatrixOrder`]),
//! whose steps and rounding points the crate README defines ("Matrix
//! instruction order").
//!
//! Lanes: operand A holds the activation rows (row `r` of a 16x16 tile on
//! lane `r % 16`), operand B the weight's rows (output `j` on lane `j %
//! 16`); lane half `h` holds `k = 16 s + 8 h .. + 7` of step `s`, and
//! accumulator element `v` of lane `l` is output row `8 (l / 16) + v`,
//! column `l % 16`. Values past `m`, `n` and `k` are zero in the
//! instruction and never stored.
//!
//! The kernels only decide which wavefront computes an output and how the
//! operands reach its registers; none splits `k` or merges partial sums.
//! The tiled kernel stages `k` 32 values at a time through shared memory
//! for many rows; the rows kernel takes up to 16 rows in one instruction
//! tile per wavefront and keeps several steps of loads in flight; the
//! grouped kernel runs up to three projections of one row in one launch,
//! each from its own 16-output tile, with the residual or gated epilogue.
//! Operands are read through their own signed strides, 16 bytes at a time
//! where the `k` stride is 1 and row starts are 16-byte aligned, element by
//! element otherwise.

use std::sync::OnceLock;

use crate::array::{GatedValues, GATED_VALUE};
use crate::completion::Completion;
use crate::device::{Device, MatrixOrder};
use crate::dtype::DType;
use crate::error::{mul, Error, Result};
use crate::gemm::{Operand, Problem, MATRIX_INSTRUCTION_DTYPES};
use crate::gemv::{group_launch, pack_group_arguments, GroupEpilogue};
use crate::kernel::{
    KernelArgs, KernelCompiler, KernelSource, KernelValue, LaunchConfig, TemplateArg,
};
use crate::kernels::{instantiated, SourceTable};
use crate::stream::Stream;

/// Shared definitions: the operand vector and instruction of the dtype,
/// the operand loads and the store.
const WMMA_HEAD: &str = r#"
#pragma clang fp contract(off)
#if F16
typedef _Float16 saferocm_v8 __attribute__((ext_vector_type(8)));
#define SAFEROCM_WMMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c)
#define SAFEROCM_ELEMENT(x) (x)
#else
typedef short saferocm_v8 __attribute__((ext_vector_type(8)));
#define SAFEROCM_WMMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c)
#define SAFEROCM_ELEMENT(x) ((short)(x))
#endif
typedef float saferocm_f8 __attribute__((ext_vector_type(8)));
/* Keeps the compiler from converting an unrounded expression straight to a
   16-bit float, so the result is the `float` value rounded once. */
__device__ inline float saferocm_float(float v) {
    __asm__ volatile("" : "+v"(v));
    return v;
}
#define ROUND(v) T_TO_F32(T_FROM_F32(saferocm_float(v)))
struct saferocm_wmma {
    long long m;
    long long n;
    long long k;
    long long batch;
    long long a_row;
    long long a_col;
    long long a_batch;
    long long w_out;
    long long w_k;
    long long w_batch;
    long long c_row;
    long long c_col;
    long long c_batch;
    long long row_tiles;
    long long col_tiles;
    long long tiles;
    float alpha;
    float beta;
};
/* Values `k0 .. k0 + 7` of an operand row at `p` with element stride
   `stride`, zero at and past `k`; with VEC (unit stride, 16-byte aligned
   row starts) eight complete values are one 16-byte load. */
__device__ inline saferocm_v8 saferocm_load8(const T* p, long long stride, long long k0, long long k)
{
#if VEC
    if (k0 + 8 <= k) {
        return *(const saferocm_v8*)(p + k0);
    }
#endif
    saferocm_v8 r = {0, 0, 0, 0, 0, 0, 0, 0};
    _Pragma("unroll") for (int i = 0; i < 8; ++i) {
        if (k0 + i < k) {
            r[i] = SAFEROCM_ELEMENT(p[(k0 + i) * stride]);
        }
    }
    return r;
}
typedef unsigned saferocm_u4w __attribute__((ext_vector_type(4)));
typedef unsigned saferocm_u8w __attribute__((ext_vector_type(8), aligned(16)));
/* Eight values `k0 ..` of an operand row, all before `k`. */
__device__ inline saferocm_v8 saferocm_full8(const T* p, long long stride, long long k0)
{
#if VEC
    return *(const saferocm_v8*)(p + k0);
#else
    saferocm_v8 r;
    _Pragma("unroll") for (int i = 0; i < 8; ++i) {
        r[i] = SAFEROCM_ELEMENT(p[(k0 + i) * stride]);
    }
    return r;
#endif
}
/* Operand A of complete step `s` for a single activation row `x` (stride
   `stride`): lane row 0 holds the row (`live`), the other lanes zero. With
   VEC the step is one uniform 32-byte load, which the compiler issues as a
   scalar load, so the activation never waits behind the weight loads. */
__device__ inline saferocm_v8 saferocm_act_full(
    const T* __restrict__ x, long long stride, long long s, bool live, int half)
{
#if VEC
    const saferocm_u8w v = *(const saferocm_u8w*)(x + 16 * s);
    saferocm_u4w r;
    r.x = live ? (half != 0 ? v.s4 : v.s0) : 0u;
    r.y = live ? (half != 0 ? v.s5 : v.s1) : 0u;
    r.z = live ? (half != 0 ? v.s6 : v.s2) : 0u;
    r.w = live ? (half != 0 ? v.s7 : v.s3) : 0u;
    return __builtin_bit_cast(saferocm_v8, r);
#else
    const saferocm_v8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
    return live ? saferocm_full8(x, stride, 16 * s + half) : zero;
#endif
}
#ifdef U
/* Steps `s ..` of one activation row of `k` values against the weight
   rows of a lane (`wp`, `k` stride `w_k`; zero where `col_live` is false,
   `all_live` when no lane of the wavefront is), `U` complete steps of
   weight loads at a time, each lane loading its own chunks; the steps
   after the last complete batch, including a final partial step, one at
   a time with zero past `k`. */
__device__ inline saferocm_f8 saferocm_chain1(
    saferocm_f8 acc, const T* __restrict__ wp, long long w_k, bool col_live, bool all_live,
    const T* __restrict__ x, long long x_stride, long long k, long long s, bool live, int half)
{
    const saferocm_v8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
    const long long complete = k / 16;
    const long long steps = (k + 15) / 16;
    if (all_live) {
        for (; s + U <= complete; s += U) {
            saferocm_v8 vb[U];
            saferocm_v8 va[U];
            _Pragma("unroll") for (int u = 0; u < U; ++u) {
                vb[u] = saferocm_full8(wp, w_k, (s + u) * 16 + half);
            }
            _Pragma("unroll") for (int u = 0; u < U; ++u) {
                va[u] = saferocm_act_full(x, x_stride, s + u, live, half);
            }
            /* Keeps the batch's loads issued together, ahead of its steps,
               instead of each next to its step. */
            __builtin_amdgcn_sched_barrier(0);
            _Pragma("unroll") for (int u = 0; u < U; ++u) {
                acc = SAFEROCM_WMMA(va[u], vb[u], acc);
            }
        }
    } else {
        for (; s + U <= complete; s += U) {
            saferocm_v8 vb[U];
            saferocm_v8 va[U];
            _Pragma("unroll") for (int u = 0; u < U; ++u) {
                vb[u] = col_live ? saferocm_full8(wp, w_k, (s + u) * 16 + half) : zero;
            }
            _Pragma("unroll") for (int u = 0; u < U; ++u) {
                va[u] = saferocm_act_full(x, x_stride, s + u, live, half);
            }
            __builtin_amdgcn_sched_barrier(0);
            _Pragma("unroll") for (int u = 0; u < U; ++u) {
                acc = SAFEROCM_WMMA(va[u], vb[u], acc);
            }
        }
    }
    for (; s < steps; ++s) {
        const saferocm_v8 vb = col_live ? saferocm_load8(wp, w_k, s * 16 + half, k) : zero;
        const saferocm_v8 va = s < complete ? saferocm_act_full(x, x_stride, s, live, half)
                                            : (live ? saferocm_load8(x, x_stride, s * 16 + half, k) : zero);
        acc = SAFEROCM_WMMA(va, vb, acc);
    }
    return acc;
}
#endif
/* The epilogue of output `(r, j)` of batch item `y`. */
__device__ inline void saferocm_wmma_store(
    OUT* y, const T* bias, const saferocm_wmma& g, long long r, long long j, float acc)
{
    const long long at = r * g.c_row + j * g.c_col;
    float v = g.alpha * acc;
    if (g.beta != 0.0f) {
        v = v + g.beta * OUT_TO_F32(y[at]);
    }
    if (bias != nullptr) {
        v = v + T_TO_F32(bias[j]);
    }
    y[at] = OUT_FROM_F32(saferocm_float(v));
}
"#;

/// Many rows: blocks of `THREADS` (eight wavefronts) take `TB x TB` output
/// tiles, each wavefront `TB / 2 x TB / 4` of it in 16x16 instruction
/// tiles. `k` is staged 32 values (two steps) at a time through
/// double-buffered shared memory with rows of `LDK` values; the last stage
/// runs one step when `ceil(k / 16)` is odd.
const TILED_ENTRY: &str = r#"
#define WM (TB / 2)
#define WN (TB / 4)
#define TI (WM / 16)
#define TJ (WN / 16)
#define CH (TB * 4 / THREADS)
extern "C" __global__ void __launch_bounds__(THREADS) ENTRY(
    OUT* y, const T* a, const T* w, const T* bias, saferocm_wmma g)
{
    __shared__ __attribute__((aligned(16))) T sa[2][TB * LDK];
    __shared__ __attribute__((aligned(16))) T sb[2][TB * LDK];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm = (wave >> 2) * WM;
    const int wn = (wave & 3) * WN;
    const int half = (lane >> 4) * 8;
    const int l16 = lane & 15;
    const long long steps = (g.k + 15) / 16;
    const long long stages = (g.k + 31) / 32;
    const saferocm_v8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
    for (long long t = blockIdx.x; t < g.tiles; t += gridDim.x) {
        const long long per_item = g.row_tiles * g.col_tiles;
        const long long z = t / per_item;
        const long long m0 = (t - z * per_item) / g.col_tiles * TB;
        const long long n0 = (t - z * per_item) % g.col_tiles * TB;
        const T* ab = a + z * g.a_batch;
        const T* wb = w + z * g.w_batch;
        saferocm_f8 acc[TI][TJ];
        _Pragma("unroll") for (int i = 0; i < TI; ++i) {
            _Pragma("unroll") for (int j = 0; j < TJ; ++j) {
                acc[i][j] = (saferocm_f8){0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
        saferocm_v8 ra[CH];
        saferocm_v8 rb[CH];
#define GLOAD(kb) \
        _Pragma("unroll") for (int c = 0; c < CH; ++c) { \
            const int id = tid + c * THREADS; \
            const long long r = id >> 2; \
            const long long kc = (long long)(kb) * 32 + (id & 3) * 8; \
            ra[c] = m0 + r < g.m ? saferocm_load8(ab + (m0 + r) * g.a_row, g.a_col, kc, g.k) : zero; \
            rb[c] = n0 + r < g.n ? saferocm_load8(wb + (n0 + r) * g.w_out, g.w_k, kc, g.k) : zero; \
        }
#define SSTORE(buf) \
        _Pragma("unroll") for (int c = 0; c < CH; ++c) { \
            const int id = tid + c * THREADS; \
            *(saferocm_v8*)&sa[buf][(id >> 2) * LDK + (id & 3) * 8] = ra[c]; \
            *(saferocm_v8*)&sb[buf][(id >> 2) * LDK + (id & 3) * 8] = rb[c]; \
        }
        GLOAD(0);
        SSTORE(0);
        __syncthreads();
        for (long long kb = 0; kb < stages; ++kb) {
            const int buf = kb & 1;
            if (kb + 1 < stages) {
                GLOAD(kb + 1);
            }
            _Pragma("unroll") for (int ks = 0; ks < 2; ++ks) {
                if (2 * kb + ks < steps) {
                    saferocm_v8 va[TI];
                    saferocm_v8 vb[TJ];
                    _Pragma("unroll") for (int i = 0; i < TI; ++i) {
                        va[i] = *(const saferocm_v8*)&sa[buf][(wm + i * 16 + l16) * LDK + ks * 16 + half];
                    }
                    _Pragma("unroll") for (int j = 0; j < TJ; ++j) {
                        vb[j] = *(const saferocm_v8*)&sb[buf][(wn + j * 16 + l16) * LDK + ks * 16 + half];
                    }
                    _Pragma("unroll") for (int i = 0; i < TI; ++i) {
                        _Pragma("unroll") for (int j = 0; j < TJ; ++j) {
                            acc[i][j] = SAFEROCM_WMMA(va[i], vb[j], acc[i][j]);
                        }
                    }
                }
            }
            if (kb + 1 < stages) {
                SSTORE(buf ^ 1);
            }
            __syncthreads();
        }
        OUT* yb = y + z * g.c_batch;
        _Pragma("unroll") for (int i = 0; i < TI; ++i) {
            _Pragma("unroll") for (int j = 0; j < TJ; ++j) {
                _Pragma("unroll") for (int v = 0; v < 8; ++v) {
                    const long long r = m0 + wm + i * 16 + half + v;
                    const long long c = n0 + wn + j * 16 + l16;
                    if (r < g.m && c < g.n) {
                        saferocm_wmma_store(yb, bias, g, r, c, acc[i][j][v]);
                    }
                }
            }
        }
    }
}
"#;

/// Up to 16 rows: each wavefront takes 16 outputs of every row (the rows
/// on the lanes of operand A, rows past `m` zero) and loads `U` steps of
/// the weight (with more than one row, also of the rows) before it runs
/// them; with one row (`ONE`) the activation comes by uniform loads.
/// Blocks of `WPB` wavefronts, batch items over the grid's second
/// dimension.
const ROWS_ENTRY: &str = r#"
extern "C" __global__ void __launch_bounds__(WPB * 32) ENTRY(
    OUT* y, const T* __restrict__ a, const T* __restrict__ w, const T* __restrict__ bias,
    saferocm_wmma g)
{
    const int lane = threadIdx.x & 31;
    const long long o0 = ((long long)blockIdx.x * WPB + (threadIdx.x >> 5)) * 16;
    if (o0 >= g.n) {
        return;
    }
    const int l16 = lane & 15;
    const int half = (lane >> 4) * 8;
    const long long steps = (g.k + 15) / 16;
    const bool row_live = l16 < g.m;
    const bool col_live = o0 + l16 < g.n;
    const saferocm_v8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
    for (long long z = blockIdx.y; z < g.batch; z += gridDim.y) {
        const T* ap = a + z * g.a_batch + (row_live ? l16 * g.a_row : 0);
        const T* wp = w + z * g.w_batch + (col_live ? (o0 + l16) * g.w_out : 0);
        saferocm_f8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#if ONE
        acc = saferocm_chain1(acc, wp, g.w_k, col_live, o0 + 16 <= g.n, a + z * g.a_batch, g.a_col,
                              g.k, 0, l16 == 0, half);
#else
        long long s = 0;
        for (; s + U <= steps; s += U) {
            saferocm_v8 va[U];
            saferocm_v8 vb[U];
            _Pragma("unroll") for (int u = 0; u < U; ++u) {
                vb[u] = col_live ? saferocm_load8(wp, g.w_k, (s + u) * 16 + half, g.k) : zero;
            }
            _Pragma("unroll") for (int u = 0; u < U; ++u) {
                va[u] = row_live ? saferocm_load8(ap, g.a_col, (s + u) * 16 + half, g.k) : zero;
            }
            _Pragma("unroll") for (int u = 0; u < U; ++u) {
                acc = SAFEROCM_WMMA(va[u], vb[u], acc);
            }
        }
        for (; s < steps; ++s) {
            const saferocm_v8 vb = col_live ? saferocm_load8(wp, g.w_k, s * 16 + half, g.k) : zero;
            const saferocm_v8 va = row_live ? saferocm_load8(ap, g.a_col, s * 16 + half, g.k) : zero;
            acc = SAFEROCM_WMMA(va, vb, acc);
        }
#endif
        OUT* yb = y + z * g.c_batch;
        _Pragma("unroll") for (int v = 0; v < 8; ++v) {
            if (half + v < g.m && col_live) {
                saferocm_wmma_store(yb, bias, g, half + v, o0 + l16, acc[v]);
            }
        }
    }
}
"#;

/// Projections of one shared input row (`linear_rows`): up to three
/// groups, each from its own 16-output tile, `WPB` wavefronts per block,
/// each wavefront 16 outputs with the one-row chain of the rows kernel.
/// `mode` 0 stores each value, 1 `residual + value` with the value rounded
/// first. With GATED the block is two wavefronts of one tile: the gate
/// chain in the first, the up chain (`w1`, the gate's geometry) in the
/// second, which hands its accumulators over through shared memory; the
/// gate wavefront stores the gated value of the two rounded results. With
/// STRIP each wavefront of a complete tile stages `SU` steps of its 16
/// weight rows (`32 SU` bytes per row) at a time through shared memory,
/// the next strip's loads in flight while a strip's steps run; remaining
/// steps take the direct loads. With ACC_OUT every chain's accumulator is
/// stored as it is (F32), the gated up chain into `y1`.
const GROUPED_ENTRY: &str = r#"
typedef float C;
#define GATED_STORAGE T
#define F(name) name##f
GATED_VALUE_TEXT
struct saferocm_wmma_group {
    long long n;
    long long w_out;
    long long w_k;
    long long y_stride;
    float alpha;
    int pad;
};
struct saferocm_wmma_set {
    saferocm_wmma_group g[3];
    long long k;
    long long x_stride;
    saferocm_gated gated;
    int count;
    int mode;
    int block_end[3];
};
#if STRIP
#define SAFEROCM_SLOTS SLOTS
#define SAFEROCM_FENCE() do { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront"); \
    __builtin_amdgcn_wave_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront"); } while (0)
/* The first `nb` strips of `SU` steps of a complete tile's 16 weight rows
   (row `i` at `w + i * w_out`, unit `k` stride, 16-byte aligned). Load `i`
   of lane `l` reads 16 bytes of row `i / IPR`, chunk `32 (i % IPR) + l`
   of the strip (step `c / 2`, lane half `c % 2`); the strip is stored in
   operand order, `SAFEROCM_SLOTS` slots per step, and each lane reads its
   own slot of a step. */
__device__ inline saferocm_f8 saferocm_strips(
    saferocm_f8 acc, const T* __restrict__ w, long long w_out, saferocm_v8* strip,
    const T* __restrict__ x, long long x_stride, long long k, long long nb, int lane, bool live,
    int half)
{
    const int ipr = SU / 16;
    const int wl = (lane >> 1) * SAFEROCM_SLOTS + 16 * (lane & 1);
    saferocm_v8 r[SU];
    if (nb > 0) {
        _Pragma("unroll") for (int i = 0; i < SU; ++i) {
            r[i] = *(const saferocm_v8*)(w + (i / ipr) * w_out + 256 * (i % ipr) + 8 * lane);
        }
    }
    for (long long b = 0; b < nb; ++b) {
        _Pragma("unroll") for (int i = 0; i < SU; ++i) {
            strip[wl + 16 * SAFEROCM_SLOTS * (i % ipr) + i / ipr] = r[i];
        }
        SAFEROCM_FENCE();
        if (b + 1 < nb) {
            const long long off = (b + 1) * SU * 16;
            _Pragma("unroll") for (int i = 0; i < SU; ++i) {
                r[i] = *(const saferocm_v8*)(w + (i / ipr) * w_out + off + 256 * (i % ipr) + 8 * lane);
            }
        }
        _Pragma("unroll") for (int t = 0; t < SU; ++t) {
            acc = SAFEROCM_WMMA(saferocm_act_full(x, x_stride, b * SU + t, live, half),
                                strip[t * SAFEROCM_SLOTS + lane], acc);
            /* Keeps the strip reads from being hoisted far ahead of their
               steps, which would double the registers. */
            if (t % 8 == 7) {
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        SAFEROCM_FENCE();
    }
    return acc;
}
#endif
extern "C" __global__ void __launch_bounds__(WPB * 32) ENTRY(
    const T* __restrict__ x,
    OUT* y0, const T* __restrict__ w0, const T* __restrict__ b0,
    OUT* y1, const T* __restrict__ w1, const T* __restrict__ b1,
    OUT* y2, const T* __restrict__ w2, const T* __restrict__ b2,
    const T* __restrict__ residual, saferocm_wmma_set s)
{
    int grp = 0;
    if (s.count > 1 && (int)blockIdx.x >= s.block_end[0]) {
        grp = 1;
    }
    if (s.count > 2 && (int)blockIdx.x >= s.block_end[1]) {
        grp = 2;
    }
    const saferocm_wmma_group g = grp == 0 ? s.g[0] : (grp == 1 ? s.g[1] : s.g[2]);
    OUT* y = grp == 0 ? y0 : (grp == 1 ? y1 : y2);
    const T* w = grp == 0 ? w0 : (grp == 1 ? w1 : w2);
    const T* bias = grp == 0 ? b0 : (grp == 1 ? b1 : b2);
    const int first = grp == 0 ? 0 : s.block_end[grp - 1];
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
#if GATED
    const long long tile = (long long)blockIdx.x - first;
    const bool up_wave = wave == 1;
    const T* wa = up_wave ? w1 : w;
#else
    const long long tile = ((long long)blockIdx.x - first) * WPB + wave;
    const T* wa = w;
#endif
    const long long o0 = tile * 16;
    const bool active = o0 < g.n;
    const int l16 = lane & 15;
    const int half = (lane >> 4) * 8;
    const bool col_live = active && o0 + l16 < g.n;
    saferocm_f8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#if STRIP
    __shared__ saferocm_v8 saferocm_strip_slots[WPB * SU * SAFEROCM_SLOTS];
#endif
    if (active) {
        long long st = 0;
#if STRIP
        if (o0 + 16 <= g.n) {
            const long long nb = s.k / (SU * 16);
            acc = saferocm_strips(acc, wa + o0 * g.w_out, g.w_out,
                                  saferocm_strip_slots + wave * SU * SAFEROCM_SLOTS, x, s.x_stride,
                                  s.k, nb, lane, l16 == 0, half);
            st = nb * SU;
        }
#endif
        acc = saferocm_chain1(acc, wa + (col_live ? (o0 + l16) * g.w_out : 0), g.w_k, col_live,
                              o0 + 16 <= g.n, x, s.x_stride, s.k, st, l16 == 0, half);
    }
    const long long j = o0 + l16;
    const long long at = j * g.y_stride;
#if GATED
    __shared__ float saferocm_up[16];
    if (up_wave && lane < 16) {
        saferocm_up[lane] = acc[0];
    }
    __syncthreads();
    if (up_wave || lane >= 16 || !col_live) {
        return;
    }
    const float up = saferocm_up[lane];
#else
    if (lane >= 16 || !col_live) {
        return;
    }
#endif
#if ACC_OUT
    y[at] = acc[0];
#if GATED
    y1[at] = up;
#endif
#else
    float v = g.alpha * acc[0];
    if (bias != nullptr) {
        v = v + T_TO_F32(bias[j]);
    }
    if (s.mode == 1) {
        v = T_TO_F32(residual[at]) + ROUND(v);
    }
#if GATED
    float u = g.alpha * up;
    if (b1 != nullptr) {
        u = u + T_TO_F32(b1[j]);
    }
    v = saferocm_gated_value(ROUND(v), ROUND(u), s.gated);
#endif
    y[at] = OUT_FROM_F32(saferocm_float(v));
#endif
}
"#;

/// Waves per block of the grouped kernel's plain and residual modes (one
/// tile each), chosen by measurement on gfx1201.
const GROUP_WAVES: u32 = 4;

/// Waves per block of the grouped kernel's gated mode: the gate and the up
/// chain of one tile.
const GATED_WAVES: u32 = 2;

/// Steps per strip of the gated mode's shared-memory staging: 1 KiB of
/// each weight row. It never reaches the bits; bounded by the register
/// file (one 4-register operand per step, 170 registers at 32) and chosen
/// by measurement on gfx1201 (512 bytes per row is slower, 48 steps
/// spill).
const STRIP_STEPS: usize = 32;

/// 16-byte slots per strip step: one per lane and one of padding, so the
/// lanes' stores of one load fall on different banks.
const STRIP_SLOTS: usize = 33;

/// Static shared memory of the gated mode with 16-byte loads: one strip
/// per wave, and the up chain's 16 F32 accumulators handed to the gate
/// wave.
const STRIP_BYTES: usize = GATED_WAVES as usize * STRIP_STEPS * STRIP_SLOTS * 16 + 16 * 4;

/// The most rows the rows kernel takes: one instruction tile.
const ROWS_LIMIT: usize = 16;

/// Steps of loads the rows kernel keeps in flight per wavefront. It never
/// reaches the bits. Bounded by the register file (4 registers per operand
/// and step of 256) and chosen by measurement on gfx1201: 16 is as fast as
/// 8 and faster with plain weights, 32 spills.
const ROWS_STEPS: i64 = 16;

/// Wavefronts per block of the rows kernel, chosen by measurement on
/// gfx1201.
const ROWS_WAVES: u32 = 4;

/// Threads of a tiled block: eight 32-lane wavefronts, the layout of its
/// wavefronts over the tile.
const TILED_THREADS: u32 = 256;

/// The tiled kernel's output tile edge.
const TILE: usize = 128;

/// The row pitch of a staged stage in shared memory, in 16-bit values: 32
/// values of `k` and 8 of padding, so the 16-byte reads of neighbouring
/// rows fall on different banks.
const STAGE_PITCH: usize = 40;

/// Static shared memory of the tiled kernel: two buffers each of `A` and
/// `B` stages.
const TILED_SHARED_BYTES: usize = 2 * 2 * TILE * STAGE_PITCH * 2;

/// Shared memory per block the matrix instruction kernels need, the
/// largest of their needs ([`crate::MatrixOrder::SHARED_MEMORY_PER_BLOCK`]).
pub(crate) const SHARED_BYTES: usize = if TILED_SHARED_BYTES > STRIP_BYTES {
    TILED_SHARED_BYTES
} else {
    STRIP_BYTES
};

/// The device's matrix instruction order, or why it has none.
pub(crate) fn order(device: &Device) -> Result<MatrixOrder> {
    device.matrix_order().ok_or_else(|| {
        Error::InvalidArgument(format!(
            "{} has no matrix instruction order for 16-bit products",
            device.info().gcn_arch_name
        ))
    })
}

/// Fails unless the device's shared memory per block holds `bytes`.
fn check_shared(device: &Device, bytes: usize) -> Result<()> {
    let limit = device.info().limits.max_shared_memory_per_block as usize;
    if bytes <= limit {
        Ok(())
    } else {
        Err(Error::InvalidArgument(format!(
            "the matrix instruction kernels need {bytes} bytes of shared memory per block, \
             the device has {limit}"
        )))
    }
}

fn check_dtypes(dtype: DType, out: DType) -> Result<()> {
    if MATRIX_INSTRUCTION_DTYPES.contains(&dtype) && (out == dtype || out == DType::F32) {
        Ok(())
    } else {
        Err(Error::InvalidArgument(format!(
            "the matrix instruction kernels take F16 or BF16 operands with a result of \
             their dtype or F32, got {dtype} operands and a {out} result"
        )))
    }
}

fn base_params(dtype: DType, out: DType, vector: bool) -> [(&'static str, TemplateArg); 4] {
    [
        ("T", TemplateArg::Type(dtype)),
        ("OUT", TemplateArg::Type(out)),
        ("F16", TemplateArg::Int(i64::from(dtype == DType::F16))),
        ("VEC", TemplateArg::Int(i64::from(vector))),
    ]
}

/// The tiled kernel for `dtype` operands and an `out` result, with 16-byte
/// loads when `vector`.
pub(crate) fn tiled_source(
    dtype: DType,
    out: DType,
    vector: bool,
) -> Result<&'static KernelSource> {
    check_dtypes(dtype, out)?;
    static TEXT: OnceLock<String> = OnceLock::new();
    static TABLE: OnceLock<SourceTable> = OnceLock::new();
    let [t, o, f, v] = base_params(dtype, out, vector);
    instantiated(
        &TABLE,
        TEXT.get_or_init(|| format!("{WMMA_HEAD}{TILED_ENTRY}")),
        "saferocm_wmma_tiled",
        &[
            t,
            o,
            f,
            v,
            ("TB", TemplateArg::Int(TILE as i64)),
            ("LDK", TemplateArg::Int(STAGE_PITCH as i64)),
            ("THREADS", TemplateArg::Int(i64::from(TILED_THREADS))),
        ],
    )
}

/// The rows kernel for `dtype` operands and an `out` result, with 16-byte
/// loads when `vector` and uniform activation loads for one row (`one`).
pub(crate) fn rows_source(
    dtype: DType,
    out: DType,
    vector: bool,
    one: bool,
) -> Result<&'static KernelSource> {
    check_dtypes(dtype, out)?;
    static TEXT: OnceLock<String> = OnceLock::new();
    static TABLE: OnceLock<SourceTable> = OnceLock::new();
    let [t, o, f, v] = base_params(dtype, out, vector);
    instantiated(
        &TABLE,
        TEXT.get_or_init(|| format!("{WMMA_HEAD}{ROWS_ENTRY}")),
        "saferocm_wmma_rows",
        &[
            t,
            o,
            f,
            v,
            ("U", TemplateArg::Int(ROWS_STEPS)),
            ("WPB", TemplateArg::Int(i64::from(ROWS_WAVES))),
            ("ONE", TemplateArg::Int(i64::from(one))),
        ],
    )
}

/// The grouped kernel for `dtype`, with 16-byte loads when `vector`, the
/// gated mode when `gated` (with shared-memory strips when also
/// `vector`), and F32 accumulators as its result when `accumulators`.
pub(crate) fn grouped_source(
    dtype: DType,
    vector: bool,
    gated: bool,
    accumulators: bool,
) -> Result<&'static KernelSource> {
    let out = if accumulators { DType::F32 } else { dtype };
    check_dtypes(dtype, out)?;
    static TEXT: OnceLock<String> = OnceLock::new();
    static TABLE: OnceLock<SourceTable> = OnceLock::new();
    let [t, o, f, v] = base_params(dtype, out, vector);
    instantiated(
        &TABLE,
        TEXT.get_or_init(|| {
            format!(
                "{WMMA_HEAD}{}",
                GROUPED_ENTRY.replace("GATED_VALUE_TEXT", GATED_VALUE)
            )
        }),
        "saferocm_wmma_grouped",
        &[
            t,
            o,
            f,
            v,
            ("U", TemplateArg::Int(ROWS_STEPS)),
            ("SU", TemplateArg::Int(STRIP_STEPS as i64)),
            (
                "WPB",
                TemplateArg::Int(i64::from(if gated { GATED_WAVES } else { GROUP_WAVES })),
            ),
            ("GATED", TemplateArg::Int(i64::from(gated))),
            ("STRIP", TemplateArg::Int(i64::from(gated && vector))),
            ("SLOTS", TemplateArg::Int(STRIP_SLOTS as i64)),
            ("ACC_OUT", TemplateArg::Int(i64::from(accumulators))),
        ],
    )
}

/// Every matrix instruction kernel of `order`, for ahead-of-time
/// compilation for the processors that have it.
pub(crate) fn sources(order: MatrixOrder) -> Result<Vec<&'static KernelSource>> {
    let MatrixOrder::Gfx12Wmma16 = order;
    let mut sources = Vec::new();
    for dtype in MATRIX_INSTRUCTION_DTYPES {
        for out in [dtype, DType::F32] {
            for vector in [false, true] {
                sources.push(tiled_source(dtype, out, vector)?);
                for one in [false, true] {
                    sources.push(rows_source(dtype, out, vector, one)?);
                }
                let accumulators = out == DType::F32;
                if !accumulators || cfg!(feature = "row-accumulators") {
                    for gated in [false, true] {
                        sources.push(grouped_source(dtype, vector, gated, accumulators)?);
                    }
                }
            }
        }
    }
    Ok(sources)
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct Geometry {
    m: i64,
    n: i64,
    k: i64,
    batch: i64,
    a_row: i64,
    a_col: i64,
    a_batch: i64,
    w_out: i64,
    w_k: i64,
    w_batch: i64,
    c_row: i64,
    c_col: i64,
    c_batch: i64,
    row_tiles: i64,
    col_tiles: i64,
    tiles: i64,
    alpha: f32,
    beta: f32,
}

impl KernelValue for Geometry {}

/// The 16-byte alignment of 16-bit operand rows: whether `operand` starts
/// on a 16-byte boundary and each stride of an extent above one moves by a
/// multiple of 16 bytes.
fn aligned(operand: &Operand<'_>, size: usize, extents: &[(usize, i64)]) -> Result<bool> {
    let start = operand.buffer.device_ptr() + mul(operand.offset, size, "operand offset")?;
    Ok(start.is_multiple_of(16)
        && extents.iter().all(|&(extent, stride)| {
            extent <= 1 || (stride.unsigned_abs() as usize * size).is_multiple_of(16)
        }))
}

fn to_i64(value: usize) -> Result<i64> {
    i64::try_from(value).map_err(|_| Error::Overflow("matrix instruction geometry"))
}

/// Runs `problem` (F16 or BF16 operands, see [`Problem`]'s invariants; any
/// signed strides) in the device's matrix instruction order and returns
/// its completion and the order.
pub(crate) fn launch(
    device: &Device,
    stream: &Stream,
    problem: &Problem<'_>,
) -> Result<(Completion, MatrixOrder)> {
    let order = order(device)?;
    let (dtype, out) = (problem.dtype, problem.out);
    check_dtypes(dtype, out)?;
    let size = dtype.size();
    let (a, b, c) = (&problem.a, &problem.b, &problem.c);
    // `W[j][p] = B[p][j]`: the weight's rows are `B`'s columns.
    let vector = a.col == 1
        && b.row == 1
        && aligned(a, size, &[(problem.m, a.row), (problem.batch, a.batch)])?
        && aligned(b, size, &[(problem.n, b.col), (problem.batch, b.batch)])?;
    let rows = problem.m <= ROWS_LIMIT;
    if !rows {
        check_shared(device, TILED_SHARED_BYTES)?;
    }
    let tile = if rows { ROWS_LIMIT } else { TILE };
    let row_tiles = problem.m.div_ceil(tile);
    let col_tiles = problem.n.div_ceil(tile);
    let tiles = mul(
        mul(row_tiles, col_tiles, "matrix instruction tiles")?,
        problem.batch,
        "matrix instruction tiles",
    )?;
    let geometry = Geometry {
        m: to_i64(problem.m)?,
        n: to_i64(problem.n)?,
        k: to_i64(problem.k)?,
        batch: to_i64(problem.batch)?,
        a_row: a.row,
        a_col: a.col,
        a_batch: a.batch,
        w_out: b.col,
        w_k: b.row,
        w_batch: b.batch,
        c_row: c.row,
        c_col: c.col,
        c_batch: c.batch,
        row_tiles: to_i64(row_tiles)?,
        col_tiles: to_i64(col_tiles)?,
        tiles: to_i64(tiles)?,
        alpha: problem.alpha,
        beta: problem.beta,
    };
    let source = if rows {
        rows_source(dtype, out, vector, problem.m == 1)?
    } else {
        tiled_source(dtype, out, vector)?
    };
    let (function, _) = device.load_kernel(source, &KernelCompiler::global())?;
    // With `k == 0` neither operand is read, and an empty operand's view may
    // start past the end of its buffer.
    let operand_offset = |operand: &Operand<'_>| {
        if problem.k == 0 {
            Ok(0)
        } else {
            mul(operand.offset, size, "operand offset")
        }
    };
    let mut args = KernelArgs::new();
    args.buffer_at(c.buffer, mul(c.offset, out.size(), "operand offset")?)?
        .input_at(a.buffer, operand_offset(a)?)?
        .input_at(b.buffer, operand_offset(b)?)?;
    match problem.bias {
        Some((buffer, offset)) => args.input_at(buffer, mul(offset, size, "bias offset")?)?,
        None => args.value(0u64),
    };
    args.value(geometry);
    let limits = device.info().limits;
    let config = if rows {
        let blocks = u32::try_from(col_tiles.div_ceil(ROWS_WAVES as usize))
            .ok()
            .filter(|&blocks| blocks <= limits.max_grid[0])
            .ok_or(Error::Overflow("matrix instruction grid"))?;
        LaunchConfig {
            grid: [
                blocks.max(1),
                u32::try_from(problem.batch)
                    .unwrap_or(u32::MAX)
                    .clamp(1, limits.max_grid[1].max(1)),
                1,
            ],
            block: [ROWS_WAVES * 32, 1, 1],
            shared_memory_bytes: 0,
        }
    } else {
        LaunchConfig {
            grid: [
                u32::try_from(tiles)
                    .unwrap_or(u32::MAX)
                    .clamp(1, limits.max_grid[0].max(1)),
                1,
                1,
            ],
            block: [TILED_THREADS, 1, 1],
            shared_memory_bytes: 0,
        }
    };
    // SAFETY: the kernel takes (y, a, w, bias, geometry). For `z < batch`,
    // `i < m`, `j < n` and `p < k` it reads `A` at `z * a.batch + i * a.row
    // + p * a.col`, `B` at `z * b.batch + p * b.row + j * b.col` and the
    // bias at `j`, and writes (and with `beta != 0` reads) `C` at `z *
    // c.batch + i * c.row + j * c.col`: the problem's invariants keep each
    // within its buffer, and `C` addresses each element once without
    // overlapping the inputs. Rows and columns past `m`, `n` and `k` are
    // not read. 16-byte loads are used only where every row start is
    // 16-byte aligned and the `k` stride is 1. The tiled kernel's static
    // shared memory fits the device's limit (checked above); the rows
    // kernel has none.
    let completion = unsafe { function.launch(stream, config, &args)? };
    Ok((completion, order))
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct GroupGeometry {
    n: i64,
    w_out: i64,
    w_k: i64,
    y_stride: i64,
    alpha: f32,
    pad: i32,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct GroupSet {
    geometry: [GroupGeometry; crate::gemv::MAX_GROUPS],
    k: i64,
    x_stride: i64,
    gated: GatedValues,
    count: i32,
    mode: i32,
    block_end: [i32; crate::gemv::MAX_GROUPS],
}

impl KernelValue for GroupSet {}

/// Runs up to three F16 or BF16 problems with `m == 1` that share their `x`
/// operand as one launch of the grouped kernel, each output in the device's
/// matrix instruction order (see [`GroupEpilogue`] for what is stored).
/// Problems with an F32 `C` store their accumulators: every problem's,
/// including the up problem of the gated epilogue.
pub(crate) fn launch_grouped(
    device: &Device,
    stream: &Stream,
    problems: &[Problem<'_>],
    epilogue: GroupEpilogue<'_>,
) -> Result<Completion> {
    order(device)?;
    // A candidate buffer cannot hold a full matrix instruction output.
    if matches!(epilogue, GroupEpilogue::Greedy { .. }) {
        return Err(Error::InvalidArgument(
            "WMMA requires a score buffer".into(),
        ));
    }
    let launch = group_launch("grouped matrix instruction kernel", problems, epilogue)?;
    let first = &problems[0];
    let (dtype, out) = (first.dtype, first.out);
    check_dtypes(dtype, out)?;
    let accumulators = out == DType::F32;
    let size = dtype.size();
    let a = &first.a;
    let mut vector = a.col == 1 && aligned(a, size, &[])?;
    let mut set = GroupSet {
        k: to_i64(first.k)?,
        x_stride: a.col,
        count: launch.count as i32,
        mode: launch.mode,
        gated: launch.gated,
        ..GroupSet::default()
    };
    for (index, problem) in problems.iter().enumerate() {
        let b = &problem.b;
        vector &= b.row == 1 && aligned(b, size, &[(problem.n, b.col)])?;
        set.geometry[index] = GroupGeometry {
            n: to_i64(problem.n)?,
            w_out: b.col,
            w_k: b.row,
            y_stride: problem.c.col,
            alpha: problem.alpha,
            pad: 0,
        };
    }
    let gated = launch.mode == 2;
    if gated {
        let (g, u) = (set.geometry[0], set.geometry[1]);
        if (g.w_out, g.w_k, g.y_stride) != (u.w_out, u.w_k, u.y_stride) {
            return Err(Error::InvalidArgument(
                "grouped matrix instruction kernel: gate and up projections differ in geometry"
                    .into(),
            ));
        }
        if vector {
            check_shared(device, STRIP_BYTES)?;
        }
    }
    let waves = if gated { 1 } else { GROUP_WAVES as usize };
    let mut blocks = 0usize;
    for index in 0..launch.count {
        blocks += problems[index].n.div_ceil(16).div_ceil(waves);
        set.block_end[index] = i32::try_from(blocks)
            .ok()
            .filter(|&end| end as u32 <= device.info().limits.max_grid[0])
            .ok_or(Error::Overflow("grouped matrix instruction blocks"))?;
    }
    let (function, _) = device.load_kernel(
        grouped_source(dtype, vector, gated, accumulators)?,
        &KernelCompiler::global(),
    )?;
    let mut args = KernelArgs::new();
    pack_group_arguments(&mut args, problems, &launch, accumulators)?;
    args.value(set);
    let config = LaunchConfig {
        grid: [
            u32::try_from(blocks.max(1)).map_err(|_| Error::Overflow("grid"))?,
            1,
            1,
        ],
        block: [32 * if gated { GATED_WAVES } else { GROUP_WAVES }, 1, 1],
        shared_memory_bytes: 0,
    };
    // SAFETY: the kernel takes (x, then output, weight and bias of each
    // group, residual, set). Each group reads `x` at `p * a.col` and its
    // weight at `j * b.col + p * b.row` for `j < n`, `p < k`, its bias at
    // `j`, and writes its output at `j * c.col`: within their buffers by
    // the problems' invariants; outputs are distinct arrays that overlap no
    // input. In gated mode the up weight and bias are read with the gate's
    // geometry, which the check above found equal to their own, and with
    // accumulators the up output is written with it too. The residual is
    // read at the output's addresses, within its buffer by the caller's
    // contract. 16-byte and strip loads are used only for unit `k` strides
    // and 16-byte aligned rows; the strips' static shared memory fits the
    // device's limit (checked above).
    let completion = unsafe { function.launch(stream, config, &args)? };
    Ok(completion)
}
