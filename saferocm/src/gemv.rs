//! The matrix-vector kernel: products with one row on the left (`m == 1`)
//! or one column on the right (`n == 1`) in every batch, run as `y = W x`
//! with one dot product per output element.
//!
//! A product with `m == 1` takes `x` from `A`'s row and `W[j][p] = B[p][j]`;
//! one with `n == 1` is the transposed problem, `x` from `B`'s column and
//! `W = A`. Every operand is read through its own signed strides, so no
//! layout is copied.
//!
//! Order and precision: the `k` products of an output are split into
//! chunks of `16 / size` consecutive elements (one 16-byte load: 4 for F32,
//! 8 for F16 and BF16, 2 for F64). Lane `l` of the output's `lanes` lanes
//! takes the chunks `c` with `c % lanes == l` in ascending order and folds
//! each product into its accumulator with one fused multiply-add,
//! `acc = fma(x[p], W[j][p], acc)` for ascending `p`, starting from `-0`.
//! Inputs are widened exactly to `float` (`double` for F64). The lanes merge
//! pairwise, lane `i` adding lane `i + s` for `s = lanes / 2, ..., 1`. Then
//! `v = alpha * acc`, `v = v + beta * c` when `beta != 0` and `v = v + bias`
//! when there is a bias, each operation rounded in the accumulator type, and
//! `v` is rounded once to the output dtype.
//!
//! Operands: `x`, `y`, the weight and the bias share one dtype, except in
//! two kinds of instantiations. In the 16-bit weight instantiations (`x`,
//! `y` and the bias F32, the weight F16 or BF16; see [`weight_supported`])
//! a chunk's weight part is its four elements, in one 8-byte load where
//! the chunks are aligned (element loads otherwise), each widened exactly
//! to `float` where the F32 weight would be read, so chunks, lanes, order
//! and epilogue are those of the F32 problem with the weight stored as
//! F32, and the result has its values. In the block-FP8 instantiations
//! (`fp8_source`): F32 `x` and bias, a weight of E4M3 bytes with one scale
//! per 128 x 128 block, and an output of F32, F16 or BF16. Their weight
//! part of a chunk is its four codes in one 4-byte word, each value
//! `decode(code) * scale` (one rounded multiplication) folded where the
//! F32 weight would be, so chunks, lanes, order and epilogue are those of
//! the F32 problem on the decoded matrix.
//!
//! Decomposition: the lanes of an output are a function of the dtype, `k`
//! and the outputs `r` of one logical row (`r = n` for a product with `m ==
//! 1`, `r = 1` for one with `n == 1`), never of the device or of how many
//! rows or batch items share the launch: with `C` the row's chunks rounded
//! up to a power of two, `lanes = min(C, 256, max(32, floor_pow2(8192 /
//! r)))`. A row of at least 256 outputs takes at most 32 lanes per output;
//! a row with fewer outputs doubles its lanes each time its outputs halve,
//! up to 256. So a row has the same bits alone, in a batch and on every
//! device. One block has eight wavefronts of the device's reported
//! wavefront size (rounded up to a power of two, at least 256 threads); the
//! block count and the merge path follow the device but not the order.
//! Threads of a block are assigned lane-fastest unless the weight's output
//! stride is 1 and its `k` stride is not: then neighbouring threads take
//! neighbouring outputs, so their element loads are coalesced. Lane-fastest
//! lanes read consecutive chunks of one row (one 16-byte load per chunk
//! when both operands have unit `k` strides and aligned chunks) and, when
//! they fit in a wavefront, merge by shuffles so wavefronts run
//! independently; otherwise the lanes merge in shared memory. The
//! assignment changes which thread computes a lane, not the order.

use std::sync::OnceLock;

use crate::array::{GatedValues, GATED_VALUE};
use crate::completion::Completion;
use crate::device::Device;
use crate::dtype::DType;
use crate::error::{mul, Error, Result};
use crate::gemm::{Operand, Problem};
use crate::kernel::{
    KernelArgs, KernelCompiler, KernelSource, KernelValue, LaunchConfig, TemplateArg,
};
use crate::kernels::{instantiated, merge_steps, SourceTable, FALLBACK_GEMM_DTYPES, MERGE_LANES};
use crate::memory::DeviceBuffer;
use crate::stream::Stream;

/// Bytes of one chunk: one 16-byte load.
const CHUNK_BYTES: usize = 16;

const GEMV_HEAD: &str = r#"
#pragma clang fp contract(off)
#if F64
typedef double ACC;
#define LOAD(x) (x)
#define FMA(a, b, c) fma(a, b, c)
#define STORE(v) (v)
#else
typedef float ACC;
#define LOAD(x) T_TO_F32(x)
#define FMA(a, b, c) fmaf(a, b, c)
/* Keeps the compiler from converting an unrounded expression straight to a
   16-bit float, so the result is the `float` value rounded once. */
__device__ inline float saferocm_float(float v) {
    __asm__ volatile("" : "+v"(v));
    return v;
}
#define STORE(v) T_FROM_F32(saferocm_float(v))
#endif
#define CHUNK (16 / (int)sizeof(T))
/* Complete chunks each lane loads before folding them in, in order: eight
   16-byte loads per operand, or, with element loads, which take a register
   per element, two chunks. */
#if VEC
#define UNROLL 8
#else
#define UNROLL 2
#endif
/* The same for two weight rows sharing the input chunks. */
#if VEC
#define UNROLL2 4
#else
#define UNROLL2 2
#endif
typedef unsigned int saferocm_u4 __attribute__((ext_vector_type(4)));
/* One chunk as stored: CHUNK elements, 16 bytes. */
struct saferocm_raw {
    T t[CHUNK];
};
struct saferocm_gemv {
    long long outputs;
    long long n;
    long long k;
    long long x_stride;
    long long x_batch;
    long long w_row;
    long long w_col;
    long long w_batch;
    long long y_stride;
    long long y_batch;
    long long bias_stride;
    float alpha;
    float beta;
    int lanes;
    int columns;
    int wave_merge;
};
/* `count` elements from `p` with stride `stride`, the rest zero. */
__device__ inline saferocm_raw saferocm_scalar_load(const T* p, long long stride, int count)
{
    saferocm_raw r;
    _Pragma("unroll") for (int i = 0; i < CHUNK; ++i) {
        r.t[i] = i < count ? p[i * stride] : (T)0;
    }
    return r;
}
/* A complete chunk: with VEC (unit strides, 16-byte aligned chunks) one
   16-byte load. Chunks stay in their stored form until they are folded in,
   so a lane's loads in flight take few registers. */
#if VEC
#define SAFEROCM_CHUNK(p, stride) __builtin_bit_cast(saferocm_raw, *(const saferocm_u4*)(p))
#else
#define SAFEROCM_CHUNK(p, stride) saferocm_scalar_load(p, stride, CHUNK)
#endif
WEIGHT_LOADER
/* The documented fold of one output's products for lane `lane`: its
   chunks in ascending order. Groups of up to UNROLL complete chunks are
   loaded before they are folded in; a final partial chunk (the last chunk
   of the row, when `k` is not a multiple of CHUNK) comes last. */
__device__ inline ACC saferocm_dot(
    const W* wr, const S* sr, const T* xr, const saferocm_gemv& g, int lane, long long chunks)
{
    ACC acc = -(ACC)0;
    const long long complete = g.k / CHUNK;
    const long long step = g.lanes;
    for (long long c = lane; c < complete; c += UNROLL * step) {
        saferocm_wraw wv[UNROLL];
        float sv[UNROLL];
        saferocm_raw xv[UNROLL];
        _Pragma("unroll") for (int u = 0; u < UNROLL; ++u) {
            const long long p = (c + u * step) * CHUNK;
            if (c + u * step < complete) {
                wv[u] = SAFEROCM_WCHUNK(wr + p * g.w_col, g.w_col);
                sv[u] = WSCALE(sr, p);
                xv[u] = SAFEROCM_CHUNK(xr + p * g.x_stride, g.x_stride);
            }
        }
        _Pragma("unroll") for (int u = 0; u < UNROLL; ++u) {
            if (c + u * step < complete) {
                _Pragma("unroll") for (int i = 0; i < CHUNK; ++i) {
                    acc = FMA(LOAD(xv[u].t[i]), WVALUE(wv[u], i, sv[u]), acc);
                }
            }
        }
    }
    if (complete < chunks && lane == complete % step) {
        const long long p = complete * CHUNK;
        const int count = (int)(g.k - p);
        const saferocm_wraw wv = saferocm_scalar_wload(wr + p * g.w_col, g.w_col, count);
        const float s = WSCALE(sr, p);
        const saferocm_raw xv = saferocm_scalar_load(xr + p * g.x_stride, g.x_stride, count);
        _Pragma("unroll") for (int i = 0; i < CHUNK; ++i) {
            if (i < count) {
                acc = FMA(LOAD(xv.t[i]), WVALUE(wv, i, s), acc);
            }
        }
    }
    return acc;
}
/* saferocm_dot of two weight rows `wr` and `ur` against one input, with
   the loads of both in flight together; each result is folded exactly as
   saferocm_dot folds it. */
__device__ inline void saferocm_dot2(
    const W* wr, const W* ur, const T* xr, const saferocm_gemv& g, int lane, long long chunks,
    ACC* acc_out, ACC* up_out)
{
    ACC acc = -(ACC)0;
    ACC up = -(ACC)0;
    const long long complete = g.k / CHUNK;
    const long long step = g.lanes;
    for (long long c = lane; c < complete; c += UNROLL2 * step) {
        saferocm_wraw wv[UNROLL2];
        saferocm_wraw uv[UNROLL2];
        saferocm_raw xv[UNROLL2];
        _Pragma("unroll") for (int u = 0; u < UNROLL2; ++u) {
            const long long p = (c + u * step) * CHUNK;
            if (c + u * step < complete) {
                wv[u] = SAFEROCM_WCHUNK(wr + p * g.w_col, g.w_col);
                uv[u] = SAFEROCM_WCHUNK(ur + p * g.w_col, g.w_col);
                xv[u] = SAFEROCM_CHUNK(xr + p * g.x_stride, g.x_stride);
            }
        }
        _Pragma("unroll") for (int u = 0; u < UNROLL2; ++u) {
            if (c + u * step < complete) {
                _Pragma("unroll") for (int i = 0; i < CHUNK; ++i) {
                    acc = FMA(LOAD(xv[u].t[i]), WVALUE(wv[u], i, 0.0f), acc);
                }
                _Pragma("unroll") for (int i = 0; i < CHUNK; ++i) {
                    up = FMA(LOAD(xv[u].t[i]), WVALUE(uv[u], i, 0.0f), up);
                }
            }
        }
    }
    if (complete < chunks && lane == complete % step) {
        const long long p = complete * CHUNK;
        const int count = (int)(g.k - p);
        const saferocm_wraw wv = saferocm_scalar_wload(wr + p * g.w_col, g.w_col, count);
        const saferocm_wraw uv = saferocm_scalar_wload(ur + p * g.w_col, g.w_col, count);
        const saferocm_raw xv = saferocm_scalar_load(xr + p * g.x_stride, g.x_stride, count);
        _Pragma("unroll") for (int i = 0; i < CHUNK; ++i) {
            if (i < count) {
                acc = FMA(LOAD(xv.t[i]), WVALUE(wv, i, 0.0f), acc);
            }
        }
        _Pragma("unroll") for (int i = 0; i < CHUNK; ++i) {
            if (i < count) {
                up = FMA(LOAD(xv.t[i]), WVALUE(uv, i, 0.0f), up);
            }
        }
    }
    *acc_out = acc;
    *up_out = up;
}
__device__ inline void saferocm_store(
    Y* y, const T* bias, const saferocm_gemv& g, long long z, long long j, ACC acc)
{
    Y* out = y + z * g.y_batch + j * g.y_stride;
    ACC v = (ACC)g.alpha * acc;
    if (g.beta != 0.0f) {
        v = v + (ACC)g.beta * YLOAD(*out);
    }
    if (bias != nullptr) {
        v = v + LOAD(bias[j * g.bias_stride]);
    }
    *out = YSTORE(v);
}
"#;

const GEMV_ENTRY: &str = r#"extern "C" __global__ void ENTRY(
    Y* y, const T* x, const W* w, const T* bias, saferocm_gemv g WEIGHT_ARGS)
{
    const int tid = threadIdx.x;
    const int lanes = g.lanes;
    const long long chunks = (g.k + CHUNK - 1) / CHUNK;
    if (g.wave_merge) {
        /* The lanes of an output are consecutive threads of one wavefront
           and merge by shuffles, so wavefronts run independently. */
        const int lane = tid % lanes;
        const long long slots = (long long)gridDim.x * blockDim.x / lanes;
        for (long long o = ((long long)blockIdx.x * blockDim.x + tid) / lanes; o < g.outputs;
             o += slots) {
            const long long z = g.outputs == g.n ? 0 : o / g.n;
            const long long j = o - z * g.n;
            ACC acc = saferocm_dot(w + z * g.w_batch + j * g.w_row, SCALE_ROW(j), x + z * g.x_batch, g,
                                   lane, chunks);
            for (int off = lanes >> 1; off > 0; off >>= 1) {
                acc = acc + __shfl_down(acc, off, lanes);
            }
            if (lane == 0) {
                saferocm_store(y, bias, g, z, j, acc);
            }
        }
        return;
    }
    extern __shared__ ACC saferocm_lanes[];
    const int per_block = blockDim.x / lanes;
    const int lane = g.columns ? tid / per_block : tid % lanes;
    const int local = g.columns ? tid % per_block : tid / lanes;
    for (long long first = (long long)blockIdx.x * per_block; first < g.outputs;
         first += (long long)gridDim.x * per_block) {
        const long long o = first + local;
        const bool active = o < g.outputs;
        long long z = 0;
        long long j = 0;
        ACC acc = -(ACC)0;
        if (active) {
            z = g.outputs == g.n ? 0 : o / g.n;
            j = o - z * g.n;
            acc = saferocm_dot(w + z * g.w_batch + j * g.w_row, SCALE_ROW(j), x + z * g.x_batch, g,
                               lane, chunks);
        }
        ACC* state = saferocm_lanes + lane * per_block + local;
        *state = acc;
        __syncthreads();
        for (int off = lanes >> 1; off > 0; off >>= 1) {
            if (lane < off) {
                *state = *state + state[off * per_block];
            }
            __syncthreads();
        }
        if (active && lane == 0) {
            saferocm_store(y, bias, g, z, j, *state);
        }
        __syncthreads();
    }
}
"#;

/// The row-tiled kernel: every row of `A` folded against `W` exactly as the
/// matrix-vector kernel folds a lone row (same chunks per lane, same fused
/// multiply-adds in the same order from `-0`, same pairwise lane merge,
/// same epilogue), with a block computing a tile of ROWS rows by OUTS
/// outputs per lane group so each loaded chunk serves several rows and
/// outputs. A thread owns one lane of ROWS x OUTS accumulators; each
/// accumulator sees only its own row's and output's products, in the
/// order of the one-row fold.
const ROWS_TEMPLATE: &str = r#"
#pragma clang fp contract(off)
#if F64
typedef double ACC;
#define LOAD(x) (x)
#define FMA(a, b, c) fma(a, b, c)
#define STORE(v) (v)
#else
typedef float ACC;
#define LOAD(x) T_TO_F32(x)
#define FMA(a, b, c) fmaf(a, b, c)
__device__ inline float saferocm_float(float v) {
    __asm__ volatile("" : "+v"(v));
    return v;
}
#define STORE(v) T_FROM_F32(saferocm_float(v))
#endif
/* An operand widened where the compiler cannot fold the conversion into
   its multiply: it would otherwise pair two F16 products into one
   two-element dot product instruction, which rounds differently from two
   fused multiply-adds. */
#if F16
__device__ inline float saferocm_widened(float v) {
    __asm__("" : "+v"(v));
    return v;
}
#define WIDEN(x) saferocm_widened(LOAD(x))
#else
#define WIDEN(x) LOAD(x)
#endif
#define CHUNK (16 / (int)sizeof(T))
/* Outputs per thread merged through shared memory at once. */
#define MERGE_SUMS (ROWS * OUTS < 32 ? ROWS * OUTS : 32)
typedef unsigned int saferocm_u4 __attribute__((ext_vector_type(4)));
struct saferocm_raw {
    T t[CHUNK];
};
struct saferocm_gemv_rows {
    long long rows;
    long long n;
    long long k;
    long long x_stride;
    long long x_row;
    long long x_batch;
    long long w_row;
    long long w_col;
    long long w_batch;
    long long y_row;
    long long y_col;
    long long y_batch;
    long long row_tiles;
    long long out_tiles;
    long long tiles;
    float alpha;
    float beta;
    int lanes;
    int wave_merge;
    int tree_merge;
    int lane_bits;
    int pitch;
};
__device__ inline saferocm_raw saferocm_scalar_load(const T* p, long long stride, int count)
{
    saferocm_raw r;
    _Pragma("unroll") for (int i = 0; i < CHUNK; ++i) {
        r.t[i] = i < count ? p[i * stride] : (T)0;
    }
    return r;
}
#if VEC
#define SAFEROCM_CHUNK(p, stride) __builtin_bit_cast(saferocm_raw, *(const saferocm_u4*)(p))
#else
#define SAFEROCM_CHUNK(p, stride) saferocm_scalar_load(p, stride, CHUNK)
#endif
WEIGHT_LOADER
__device__ inline int saferocm_reversed(int idx, int bits) {
    return bits == 0 ? 0 : (int)(__builtin_bitreverse32((unsigned)idx) >> (32 - bits));
}
/* The matrix-vector kernel's epilogue for output `j` of row `row`. */
__device__ inline void saferocm_rows_store(
    Y* y, const T* bias, const saferocm_gemv_rows& g, long long z, long long row, long long j,
    ACC acc)
{
    Y* out = y + z * g.y_batch + row * g.y_row + j * g.y_col;
    ACC v = (ACC)g.alpha * acc;
    if (g.beta != 0.0f) {
        v = v + (ACC)g.beta * YLOAD(*out);
    }
    if (bias != nullptr) {
        v = v + LOAD(bias[j]);
    }
    *out = YSTORE(v);
}
extern "C" __global__ void ENTRY(
    Y* y, const T* x, const W* w, const T* bias, saferocm_gemv_rows g WEIGHT_ARGS)
{
    extern __shared__ ACC saferocm_lanes[];
    const int tid = threadIdx.x;
    const int lanes = g.lanes;
    const int lane = tid % lanes;
    const int group = tid / lanes;
    const int groups = blockDim.x / lanes;
    const long long chunks = (g.k + CHUNK - 1) / CHUNK;
    const long long complete = g.k / CHUNK;
    for (long long tile = blockIdx.x; tile < g.tiles; tile += gridDim.x) {
        const long long row_tile = tile % g.row_tiles;
        const long long rest = tile / g.row_tiles;
        const long long out_tile = rest % g.out_tiles;
        const long long z = rest / g.out_tiles;
        const long long r0 = row_tile * ROWS;
        const long long j0 = (out_tile * groups + group) * OUTS;
        /* Rows and outputs past the end read the tile's first row or
           output and are not stored. */
        const T* xr[ROWS];
        const W* wr[OUTS];
        const S* sr[OUTS];
        _Pragma("unroll") for (int r = 0; r < ROWS; ++r) {
            const long long row = r0 + r < g.rows ? r0 + r : r0;
            xr[r] = x + z * g.x_batch + row * g.x_row;
        }
        _Pragma("unroll") for (int o = 0; o < OUTS; ++o) {
            const long long j = j0 + o < g.n ? j0 + o : (j0 < g.n ? j0 : 0);
            wr[o] = w + z * g.w_batch + j * g.w_row;
            sr[o] = SCALE_ROW(j);
        }
        ACC acc[ROWS][OUTS];
        _Pragma("unroll") for (int r = 0; r < ROWS; ++r) {
            _Pragma("unroll") for (int o = 0; o < OUTS; ++o) {
                acc[r][o] = -(ACC)0;
            }
        }
        for (long long c = lane; c < complete; c += lanes) {
            const long long p = c * CHUNK;
            saferocm_wraw wv[OUTS];
            float sv[OUTS];
            saferocm_raw xv[ROWS];
            _Pragma("unroll") for (int o = 0; o < OUTS; ++o) {
                wv[o] = SAFEROCM_WCHUNK(wr[o] + p * g.w_col, g.w_col);
                sv[o] = WSCALE(sr[o], p);
            }
            _Pragma("unroll") for (int r = 0; r < ROWS; ++r) {
                xv[r] = SAFEROCM_CHUNK(xr[r] + p * g.x_stride, g.x_stride);
            }
            _Pragma("unroll") for (int i = 0; i < CHUNK; ++i) {
                ACC wi[OUTS];
                _Pragma("unroll") for (int o = 0; o < OUTS; ++o) {
                    wi[o] = WROWVALUE(wv[o], i, sv[o]);
                }
                _Pragma("unroll") for (int r = 0; r < ROWS; ++r) {
                    const ACC xi = WIDEN(xv[r].t[i]);
                    _Pragma("unroll") for (int o = 0; o < OUTS; ++o) {
                        acc[r][o] = FMA(xi, WROWUSE(wi[o], wv[o], i), acc[r][o]);
                    }
                }
            }
        }
        if (complete < chunks && lane == complete % lanes) {
            const long long p = complete * CHUNK;
            const int count = (int)(g.k - p);
            saferocm_wraw wv[OUTS];
            float sv[OUTS];
            saferocm_raw xv[ROWS];
            _Pragma("unroll") for (int o = 0; o < OUTS; ++o) {
                wv[o] = saferocm_scalar_wload(wr[o] + p * g.w_col, g.w_col, count);
                sv[o] = WSCALE(sr[o], p);
            }
            _Pragma("unroll") for (int r = 0; r < ROWS; ++r) {
                xv[r] = saferocm_scalar_load(xr[r] + p * g.x_stride, g.x_stride, count);
            }
            _Pragma("unroll") for (int i = 0; i < CHUNK; ++i) {
                if (i < count) {
                    ACC wi[OUTS];
                    _Pragma("unroll") for (int o = 0; o < OUTS; ++o) {
                        wi[o] = WROWVALUE(wv[o], i, sv[o]);
                    }
                    _Pragma("unroll") for (int r = 0; r < ROWS; ++r) {
                        const ACC xi = WIDEN(xv[r].t[i]);
                        _Pragma("unroll") for (int o = 0; o < OUTS; ++o) {
                            acc[r][o] = FMA(xi, WROWUSE(wi[o], wv[o], i), acc[r][o]);
                        }
                    }
                }
            }
        }
        /* The pairwise merge of the matrix-vector kernel: lane i adds lane
           i + s for s = lanes / 2, ..., 1. */
        if (g.tree_merge) {
            /* Each lane's sums go to shared memory, one row of `lanes`
               (padded to `pitch`) per output, MERGE_SUMS outputs per
               thread at a time; then a thread merges one output's lanes in
               registers and stores it. */
            _Pragma("unroll") for (int pass = 0; pass < ROWS * OUTS; pass += MERGE_SUMS) {
                _Pragma("unroll") for (int x = 0; x < MERGE_SUMS; ++x) {
                    const int r = (pass + x) / OUTS;
                    const int o = (pass + x) % OUTS;
                    saferocm_lanes[(group * MERGE_SUMS + x) * g.pitch + lane] = acc[r][o];
                }
                __syncthreads();
                for (int index = tid; index < groups * MERGE_SUMS; index += blockDim.x) {
                    const int owner = index / MERGE_SUMS;
                    const int r = (pass + index % MERGE_SUMS) / OUTS;
                    const int o = (pass + index % MERGE_SUMS) % OUTS;
                    const ACC* v = saferocm_lanes + index * g.pitch;
                    ACC stack[6][1];
#define SAFEROCM_LEAF(IDX) ACC acc[1]; acc[0] = v[saferocm_reversed(IDX, g.lane_bits)];
/*MERGE_STEPS*/
#undef SAFEROCM_LEAF
                    const long long row = r0 + r;
                    const long long j = (out_tile * groups + owner) * OUTS + o;
                    if (row < g.rows && j < g.n) {
                        saferocm_rows_store(y, bias, g, z, row, j, stack[0][0]);
                    }
                }
                __syncthreads();
            }
            continue;
        }
        if (g.wave_merge) {
            for (int off = lanes >> 1; off > 0; off >>= 1) {
                _Pragma("unroll") for (int r = 0; r < ROWS; ++r) {
                    _Pragma("unroll") for (int o = 0; o < OUTS; ++o) {
                        acc[r][o] = acc[r][o] + __shfl_down(acc[r][o], off, lanes);
                    }
                }
            }
        } else {
            ACC* state = saferocm_lanes + tid;
            _Pragma("unroll") for (int r = 0; r < ROWS; ++r) {
                _Pragma("unroll") for (int o = 0; o < OUTS; ++o) {
                    *state = acc[r][o];
                    __syncthreads();
                    for (int off = lanes >> 1; off > 0; off >>= 1) {
                        if (lane < off) {
                            *state = *state + state[off];
                        }
                        __syncthreads();
                    }
                    acc[r][o] = *state;
                    __syncthreads();
                }
            }
        }
        if (lane == 0) {
            _Pragma("unroll") for (int r = 0; r < ROWS; ++r) {
                _Pragma("unroll") for (int o = 0; o < OUTS; ++o) {
                    if (r0 + r < g.rows && j0 + o < g.n) {
                        saferocm_rows_store(y, bias, g, z, r0 + r, j0 + o, acc[r][o]);
                    }
                }
            }
        }
    }
}
"#;

const GROUPED_ENTRY: &str = r#"
/* Projections of one shared input row in one launch: up to three groups,
   each with the geometry, lanes and fold of its own matrix-vector launch,
   and an epilogue (`mode`): 0 stores each group's value; 1 stores
   `residual + value`, the value rounded first; 2 computes a second dot
   product per output from `w1` (the up projection, same geometry) and
   stores the gated value of the two rounded results. SELECT instead
   writes one candidate per block from the rounded projection. */
typedef ACC C;
#define ROUND(v) LOAD(STORE(v))
#define GATED_STORAGE T
#if F64
#define F(name) name
#else
#define F(name) name##f
#endif
GATED_VALUE_TEXT
#define SAFEROCM_GROUPS 3
struct saferocm_group_set {
    saferocm_gemv g[SAFEROCM_GROUPS];
    saferocm_gated gated;
    int count;
    int mode;
    int block_end[SAFEROCM_GROUPS];
};
__device__ inline void saferocm_finish(
    T* y, const T* bias, const T* up_bias, const T* residual, const saferocm_group_set& s,
    const saferocm_gemv& g, long long z, long long j, ACC acc, ACC up, candidate& best)
{
    const long long at = z * g.y_batch + j * g.y_stride;
    ACC v = (ACC)g.alpha * acc;
    if (bias != nullptr) {
        v = v + LOAD(bias[j * g.bias_stride]);
    }
#if SELECT
    best = saferocm_max(best, saferocm_candidate(T_TO_F32(STORE(v)), (unsigned int)j));
#else
    if (s.mode == 1) {
        v = LOAD(residual[at]) + ROUND(v);
    } else if (s.mode == 2) {
        ACC u = (ACC)g.alpha * up;
        if (up_bias != nullptr) {
            u = u + LOAD(up_bias[j * g.bias_stride]);
        }
        v = saferocm_gated_value(ROUND(v), ROUND(u), s.gated);
    }
    y[at] = STORE(v);
#endif
}
extern "C" __global__ void ENTRY(
    const T* x, T* y0, const W* w0, const T* b0, T* y1, const W* w1, const T* b1,
    T* y2, const W* w2, const T* b2, const T* residual, saferocm_group_set s)
{
    int grp = 0;
    if (s.count > 1 && (int)blockIdx.x >= s.block_end[0]) {
        grp = 1;
    }
    if (s.count > 2 && (int)blockIdx.x >= s.block_end[1]) {
        grp = 2;
    }
    const saferocm_gemv g = grp == 0 ? s.g[0] : (grp == 1 ? s.g[1] : s.g[2]);
    T* y = grp == 0 ? y0 : (grp == 1 ? y1 : y2);
    const W* w = grp == 0 ? w0 : (grp == 1 ? w1 : w2);
    const T* bias = grp == 0 ? b0 : (grp == 1 ? b1 : b2);
    candidate best = 0;
    const bool gated = !SELECT && s.mode == 2;
    const int first = grp == 0 ? 0 : s.block_end[grp - 1];
    const long long block = (long long)blockIdx.x - first;
    const long long blocks = (long long)s.block_end[grp] - first;
    const int tid = threadIdx.x;
    const int lanes = g.lanes;
    const long long chunks = (g.k + CHUNK - 1) / CHUNK;
    if (g.wave_merge) {
        const int lane = tid % lanes;
        const long long slots = blocks * blockDim.x / lanes;
        for (long long o = (block * blockDim.x + tid) / lanes; o < g.outputs; o += slots) {
            const long long z = g.outputs == g.n ? 0 : o / g.n;
            const long long j = o - z * g.n;
            ACC acc;
            ACC up = 0;
            if (gated) {
                saferocm_dot2(w + z * g.w_batch + j * g.w_row, w1 + z * g.w_batch + j * g.w_row,
                              x + z * g.x_batch, g, lane, chunks, &acc, &up);
            } else {
                acc = saferocm_dot(w + z * g.w_batch + j * g.w_row, nullptr, x + z * g.x_batch, g, lane,
                                   chunks);
            }
            for (int off = lanes >> 1; off > 0; off >>= 1) {
                acc = acc + __shfl_down(acc, off, lanes);
                if (gated) {
                    up = up + __shfl_down(up, off, lanes);
                }
            }
            if (lane == 0) {
                saferocm_finish(y, bias, b1, residual, s, g, z, j, acc, up, best);
            }
        }
#if SELECT
        best = saferocm_block_max(best, lane, tid / lanes, blockDim.x / lanes);
        if (tid == 0) ((candidate*)y)[blockIdx.x] = best;
#endif
        return;
    }
    extern __shared__ ACC saferocm_lanes[];
    const int per_block = blockDim.x / lanes;
    const int lane = g.columns ? tid / per_block : tid % lanes;
    const int local = g.columns ? tid % per_block : tid / lanes;
    for (long long first_output = block * per_block; first_output < g.outputs;
         first_output += blocks * per_block) {
        const long long o = first_output + local;
        const bool active = o < g.outputs;
        long long z = 0;
        long long j = 0;
        ACC acc = -(ACC)0;
        ACC up = -(ACC)0;
        if (active) {
            z = g.outputs == g.n ? 0 : o / g.n;
            j = o - z * g.n;
            if (gated) {
                saferocm_dot2(w + z * g.w_batch + j * g.w_row, w1 + z * g.w_batch + j * g.w_row,
                              x + z * g.x_batch, g, lane, chunks, &acc, &up);
            } else {
                acc = saferocm_dot(w + z * g.w_batch + j * g.w_row, nullptr, x + z * g.x_batch, g, lane,
                                   chunks);
            }
        }
        ACC* state = saferocm_lanes + lane * per_block + local;
        ACC* up_state = state + blockDim.x;
        *state = acc;
        if (gated) {
            *up_state = up;
        }
        __syncthreads();
        for (int off = lanes >> 1; off > 0; off >>= 1) {
            if (lane < off) {
                *state = *state + state[off * per_block];
                if (gated) {
                    *up_state = *up_state + up_state[off * per_block];
                }
            }
            __syncthreads();
        }
        if (active && lane == 0) {
            saferocm_finish(y, bias, b1, residual, s, g, z, j, *state, gated ? *up_state : up, best);
        }
        __syncthreads();
    }
#if SELECT
    best = saferocm_block_max(best, lane, local, per_block);
    if (tid == 0) ((candidate*)y)[blockIdx.x] = best;
#endif
}
"#;

/// The weight loader of kernels whose weight, output and bias have the
/// operands' dtype (the template's `WEIGHT_LOADER`).
const DENSE_WEIGHT: &str = r#"
typedef T W;
typedef float S;
typedef T Y;
#define YLOAD(x) LOAD(x)
#define YSTORE(v) STORE(v)
#define saferocm_wraw saferocm_raw
#define saferocm_scalar_wload saferocm_scalar_load
#define SAFEROCM_WCHUNK(p, stride) SAFEROCM_CHUNK(p, stride)
#define WSCALE(sr, p) 0.0f
#define WVALUE(raw, i, s) LOAD((raw).t[i])
#define WROWVALUE(raw, i, s) 0.0f
#define WROWUSE(wi, raw, i) WIDEN((raw).t[i])
#define SCALE_ROW(j) ((const S*)nullptr)
"#;

/// The weight loader of block-FP8 kernels: F32 inputs (`T`), E4M3 weight
/// bytes with one scale of dtype `S` per 128 x 128 block, an output of
/// dtype `Y`. A chunk's weight part is its four codes in one 4-byte word;
/// each value is `decode(code) * scale`, one rounded multiplication, folded
/// exactly as the F32 weight with those values would be.
const FP8_WEIGHT: &str = r#"
typedef unsigned char W;
#define YLOAD(x) Y_TO_F32(x)
#define YSTORE(v) Y_FROM_F32(saferocm_float(v))
struct saferocm_wraw {
    unsigned char t[CHUNK];
};
__device__ inline saferocm_wraw saferocm_scalar_wload(const W* p, long long stride, int count)
{
    saferocm_wraw r;
    _Pragma("unroll") for (int i = 0; i < CHUNK; ++i) {
        r.t[i] = i < count ? p[i * stride] : (W)0;
    }
    return r;
}
#if VEC
#define SAFEROCM_WCHUNK(p, stride) __builtin_bit_cast(saferocm_wraw, *(const unsigned int*)(p))
#else
#define SAFEROCM_WCHUNK(p, stride) saferocm_scalar_wload(p, stride, CHUNK)
#endif
#define WSCALE(sr, p) S_TO_F32((sr)[(p) / EDGE])
#define WVALUE(raw, i, s) (saferocm_e4m3_decode((raw).t[i]) * (s))
#define WROWVALUE(raw, i, s) (saferocm_e4m3_decode((raw).t[i]) * (s))
#define WROWUSE(wi, raw, i) (wi)
struct saferocm_fp8w {
    long long s_row;
    long long rpp;
    long long spp;
};
#define SCALE_ROW(j) (scales + ((j) / f.rpp * f.spp + ((j) % f.rpp) / EDGE) * f.s_row)
"#;

/// The weight loader of F32 kernels over F16 or BF16 weights (`WT`): a
/// chunk's weight part is its four elements, in one 8-byte load with
/// `VEC` (aligned chunks) and element loads otherwise, each widened exactly
/// to `float` where the F32 weight would be read, so the fold is the F32
/// kernel's fold of the same weights stored as F32.
const WIDE_WEIGHT: &str = r#"
typedef WT W;
typedef float S;
typedef T Y;
#define YLOAD(x) LOAD(x)
#define YSTORE(v) STORE(v)
struct saferocm_wraw {
    W t[CHUNK];
};
__device__ inline saferocm_wraw saferocm_scalar_wload(const W* p, long long stride, int count)
{
    saferocm_wraw r;
    _Pragma("unroll") for (int i = 0; i < CHUNK; ++i) {
        r.t[i] = i < count ? p[i * stride] : (W)0;
    }
    return r;
}
#if VEC
typedef unsigned int saferocm_u2 __attribute__((ext_vector_type(2)));
#define SAFEROCM_WCHUNK(p, stride) __builtin_bit_cast(saferocm_wraw, *(const saferocm_u2*)(p))
#else
#define SAFEROCM_WCHUNK(p, stride) saferocm_scalar_wload(p, stride, CHUNK)
#endif
#define WSCALE(sr, p) 0.0f
#define WVALUE(raw, i, s) WT_TO_F32((raw).t[i])
#define WROWVALUE(raw, i, s) WT_TO_F32((raw).t[i])
#define WROWUSE(wi, raw, i) (wi)
#define SCALE_ROW(j) ((const S*)nullptr)
"#;

/// The weight loader a kernel text is instantiated with.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Loader {
    /// Weights of the operands' dtype.
    Dense,
    /// F16 or BF16 weights of F32 operands.
    Wide,
    /// E4M3 weights with block scales.
    BlockFp8,
}

/// `template` with the weight loader `loader`.
fn with_weight(template: &str, loader: Loader) -> String {
    let (text, args) = match loader {
        Loader::Dense => (DENSE_WEIGHT, ""),
        Loader::Wide => (WIDE_WEIGHT, ""),
        Loader::BlockFp8 => (FP8_WEIGHT, ", const S* scales, saferocm_fp8w f"),
    };
    let text = template
        .replace("WEIGHT_LOADER", text)
        .replace("WEIGHT_ARGS", args);
    if loader == Loader::BlockFp8 {
        format!("{}{text}", crate::array::E4M3_DEVICE)
    } else {
        text
    }
}

/// The weight dtypes F32 products read directly besides F32.
const WIDE_WEIGHTS: [DType; 2] = [DType::F16, DType::BF16];

/// Whether the matrix-vector kernels take a weight of dtype `weight` with
/// input, output and bias of `dtype`: the same dtype, or F16 or BF16 with
/// F32.
pub(crate) fn weight_supported(dtype: DType, weight: DType) -> bool {
    if weight == dtype {
        FALLBACK_GEMM_DTYPES.contains(&dtype)
    } else {
        dtype == DType::F32 && WIDE_WEIGHTS.contains(&weight)
    }
}

/// An error unless [`weight_supported`] holds for `kernel`.
fn check_weight(kernel: &str, dtype: DType, weight: DType) -> Result<()> {
    if weight_supported(dtype, weight) {
        Ok(())
    } else if weight == dtype {
        Err(Error::InvalidArgument(format!(
            "the {kernel} kernel does not support {dtype}"
        )))
    } else {
        Err(Error::InvalidArgument(format!(
            "the {kernel} kernel does not support {weight} weights with {dtype} operands"
        )))
    }
}

/// The 16-bit weight instantiation's type parameters: F32 operands and
/// weights of `weight`.
fn wide_params(weight: DType) -> [(&'static str, TemplateArg); 3] {
    [
        ("T", TemplateArg::Type(DType::F32)),
        ("WT", TemplateArg::Type(weight)),
        ("F64", TemplateArg::Int(0)),
    ]
}

/// Bytes of one chunk's weight part: [`CHUNK_BYTES`] of `dtype` elements,
/// each stored as `weight`.
fn weight_chunk_bytes(dtype: DType, weight: DType) -> usize {
    CHUNK_BYTES / dtype.size() * weight.size()
}

/// Rows of one tile of the row-tiled kernel.
pub(crate) const TILE_ROWS: usize = 8;

/// The most shared memory the row-tiled kernel merges lanes in.
const TREE_MERGE_BYTES: usize = 40 * 1024;

/// Outputs per lane group of one tile of the row-tiled kernel.
pub(crate) const TILE_OUTPUTS: usize = 4;

/// The row-tiled kernel instantiated for operands of `dtype` and weights of
/// `weight`, with chunk loads when `vector`, as for [`gemv_source`].
pub(crate) fn gemv_rows_source(
    dtype: DType,
    weight: DType,
    vector: bool,
) -> Result<&'static KernelSource> {
    check_weight("row-tiled matrix-vector", dtype, weight)?;
    let rows_text = |loader| {
        with_weight(
            &ROWS_TEMPLATE.replace("/*MERGE_STEPS*/", &merge_steps("g.lanes", "1", "ACC")),
            loader,
        )
    };
    if weight != dtype {
        static TABLE: OnceLock<SourceTable> = OnceLock::new();
        static TEXT: OnceLock<String> = OnceLock::new();
        let [t, wt, f64] = wide_params(weight);
        return instantiated(
            &TABLE,
            TEXT.get_or_init(|| rows_text(Loader::Wide)),
            "saferocm_gemv_rows",
            &[
                t,
                wt,
                f64,
                ("VEC", TemplateArg::Int(i64::from(vector))),
                ("ROWS", TemplateArg::Int(TILE_ROWS as i64)),
                ("OUTS", TemplateArg::Int(TILE_OUTPUTS as i64)),
                ("F16", TemplateArg::Int(0)),
            ],
        );
    }
    static TABLE: OnceLock<SourceTable> = OnceLock::new();
    static TEXT: OnceLock<String> = OnceLock::new();
    let text = TEXT.get_or_init(|| rows_text(Loader::Dense));
    instantiated(
        &TABLE,
        text,
        "saferocm_gemv_rows",
        &[
            ("T", TemplateArg::Type(dtype)),
            ("F64", TemplateArg::Int(i64::from(dtype == DType::F64))),
            ("VEC", TemplateArg::Int(i64::from(vector))),
            ("ROWS", TemplateArg::Int(TILE_ROWS as i64)),
            ("OUTS", TemplateArg::Int(TILE_OUTPUTS as i64)),
            ("F16", TemplateArg::Int(i64::from(dtype == DType::F16))),
        ],
    )
}

/// The matrix-vector kernel instantiated for operands of `dtype` (F32, F16,
/// BF16 or F64) and weights of `weight` (see [`weight_supported`]), with
/// one load per complete chunk when `vector` (operands with unit `k`
/// strides and chunks aligned to their size) or element loads through any
/// strides.
pub(crate) fn gemv_source(
    dtype: DType,
    weight: DType,
    vector: bool,
) -> Result<&'static KernelSource> {
    check_weight("matrix-vector", dtype, weight)?;
    if weight != dtype {
        static TEXT: OnceLock<String> = OnceLock::new();
        static TABLE: OnceLock<SourceTable> = OnceLock::new();
        let [t, wt, f64] = wide_params(weight);
        return instantiated(
            &TABLE,
            TEXT.get_or_init(|| with_weight(&format!("{GEMV_HEAD}{GEMV_ENTRY}"), Loader::Wide)),
            "saferocm_gemv",
            &[t, wt, f64, ("VEC", TemplateArg::Int(i64::from(vector)))],
        );
    }
    static TEXT: OnceLock<String> = OnceLock::new();
    static TABLE: OnceLock<SourceTable> = OnceLock::new();
    instantiated(
        &TABLE,
        TEXT.get_or_init(|| with_weight(&format!("{GEMV_HEAD}{GEMV_ENTRY}"), Loader::Dense)),
        "saferocm_gemv",
        &[
            ("T", TemplateArg::Type(dtype)),
            ("F64", TemplateArg::Int(i64::from(dtype == DType::F64))),
            ("VEC", TemplateArg::Int(i64::from(vector))),
        ],
    )
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct Geometry {
    outputs: i64,
    n: i64,
    k: i64,
    x_stride: i64,
    x_batch: i64,
    w_row: i64,
    w_col: i64,
    w_batch: i64,
    y_stride: i64,
    y_batch: i64,
    bias_stride: i64,
    alpha: f32,
    beta: f32,
    lanes: i32,
    columns: i32,
    wave_merge: i32,
}

impl KernelValue for Geometry {}

/// Whether a product of `m x k` by `k x n` belongs to the matrix-vector
/// kernel's class.
pub(crate) fn in_class(m: usize, n: usize) -> bool {
    m == 1 || n == 1
}

/// The most lanes of one output: eight 32-wide wavefronts, the smallest
/// block of eight wavefronts of any HIP device.
const MAX_LANES: u64 = 256;

/// The lanes of an output whose row has at least `ROW_THREADS / ROW_LANES`
/// (256) outputs: one 32-wide wavefront, the smallest of any HIP device.
const ROW_LANES: u64 = 32;

/// Threads a row with fewer outputs spreads its outputs' lanes over: 32
/// lanes for each of 256 outputs.
const ROW_THREADS: u64 = 8192;

/// Threads per block: eight wavefronts, rounded up to a power of two, and
/// at least [`MAX_LANES`].
fn block_threads(device: &Device) -> u32 {
    (device.info().warp_size.clamp(1, 64) * 8)
        .next_power_of_two()
        .max(MAX_LANES as u32)
}

/// The lanes per output for dot products of length `k` in `dtype` in a row
/// of `row_outputs` outputs (see the module documentation).
pub(crate) fn lanes(dtype: DType, row_outputs: u64, k: u64) -> u32 {
    let chunks = k
        .div_ceil((CHUNK_BYTES / dtype.size()) as u64)
        .max(1)
        .next_power_of_two();
    let share = (ROW_THREADS / row_outputs.max(1)).max(1);
    // The largest power of two not above `share`.
    let floor = 1u64 << (63 - share.leading_zeros());
    chunks.min(MAX_LANES).min(floor.max(ROW_LANES)) as u32
}

/// `x`, `W` and `y` of a matrix-vector problem: each as (operand, stride
/// along the vector or `k`, stride along the outputs).
struct Mapping<'a> {
    x: (&'a Operand<'a>, i64),
    w: (&'a Operand<'a>, i64, i64),
    y_stride: i64,
    bias_stride: i64,
}

fn mapping<'a>(problem: &'a Problem<'a>) -> Mapping<'a> {
    if problem.m == 1 {
        Mapping {
            x: (&problem.a, problem.a.col),
            w: (&problem.b, problem.b.row, problem.b.col),
            y_stride: problem.c.col,
            bias_stride: 1,
        }
    } else {
        Mapping {
            x: (&problem.b, problem.b.row),
            w: (&problem.a, problem.a.col, problem.a.row),
            y_stride: problem.c.row,
            bias_stride: 0,
        }
    }
}

/// The launch of one matrix-vector problem: its geometry, whether its
/// operands allow 16-byte loads, and its block count.
struct Plan {
    geometry: Geometry,
    vector: bool,
    blocks: u32,
}

/// Whether every chunk of `operand` (elements of `size` bytes, chunks of
/// `chunk` bytes) starts on a multiple of `chunk` bytes, for its first
/// element and each `(extent, stride)` it is stepped along.
fn chunk_aligned(
    operand: &Operand<'_>,
    size: usize,
    chunk: usize,
    extents: &[(usize, i64)],
) -> Result<bool> {
    let start = operand.buffer.device_ptr() + address(operand, size)?;
    Ok(start.is_multiple_of(chunk)
        && extents.iter().all(|&(extent, stride)| {
            extent <= 1 || (stride.unsigned_abs() as usize * size).is_multiple_of(chunk)
        }))
}

/// An error unless a problem with a weight of another dtype than its
/// operands is one the 16-bit weight instantiations of `kernel` take: one
/// row on the left (`one_row`: the weight is `B`, read as `W`) or the
/// row-tiled kernel.
fn check_problem_weight(problem: &Problem<'_>, kernel: &str, one_row: bool) -> Result<()> {
    check_weight(kernel, problem.dtype, problem.weight)?;
    if problem.weight != problem.dtype && one_row && problem.m != 1 {
        return Err(Error::InvalidArgument(format!(
            "the {kernel} kernel takes {} weights with {} operands only with one row on the left",
            problem.weight, problem.dtype
        )));
    }
    Ok(())
}

fn plan(device: &Device, problem: &Problem<'_>) -> Result<Plan> {
    check_problem_weight(problem, "matrix-vector", true)?;
    let dtype = problem.dtype;
    let size = dtype.size();
    let map = mapping(problem);
    let outputs_per_batch = if problem.m == 1 { problem.n } else { problem.m };
    let outputs = mul(outputs_per_batch, problem.batch, "matrix-vector outputs")?;
    let to_i64 = |value: usize| i64::try_from(value).map_err(|_| Error::Overflow("matrix-vector"));
    let row_outputs = if problem.m == 1 { problem.n } else { 1 };
    let lanes = lanes(dtype, row_outputs as u64, problem.k as u64);
    let block = block_threads(device);
    let (x, x_stride) = map.x;
    let (w, w_k, w_out) = map.w;
    let w_vector = w_k == 1
        && chunk_aligned(
            w,
            problem.weight.size(),
            weight_chunk_bytes(dtype, problem.weight),
            &[(outputs_per_batch, w_out), (problem.batch, w.batch)],
        )?;
    let x_vector =
        x_stride == 1 && chunk_aligned(x, size, CHUNK_BYTES, &[(problem.batch, x.batch)])?;
    let columns = w_out.unsigned_abs() == 1 && w_k.unsigned_abs() != 1;
    let wave_merge = !columns && lanes <= device.info().warp_size.clamp(1, 64).next_power_of_two();
    let geometry = Geometry {
        outputs: to_i64(outputs)?,
        n: to_i64(outputs_per_batch)?,
        k: to_i64(problem.k)?,
        x_stride,
        x_batch: x.batch,
        w_row: w_out,
        w_col: w_k,
        w_batch: w.batch,
        y_stride: map.y_stride,
        y_batch: problem.c.batch,
        bias_stride: map.bias_stride,
        alpha: problem.alpha,
        beta: problem.beta,
        lanes: lanes as i32,
        columns: i32::from(columns),
        wave_merge: i32::from(wave_merge),
    };
    let per_block = u64::from(block / lanes);
    let blocks = (outputs as u64)
        .div_ceil(per_block)
        .clamp(1, u64::from(device.info().multiprocessor_count.max(1)) * 32);
    Ok(Plan {
        geometry,
        vector: w_vector && x_vector,
        blocks: blocks as u32,
    })
}

fn address(operand: &Operand<'_>, size: usize) -> Result<usize> {
    mul(operand.offset, size, "matrix-vector operand offset")
}

/// Runs `problem` (`m == 1` or `n == 1`, see [`Problem`]'s invariants; any
/// signed strides) as one launch and returns its completion and the lanes
/// per output.
pub(crate) fn launch(
    device: &Device,
    stream: &Stream,
    problem: &Problem<'_>,
) -> Result<(Completion, u32)> {
    let dtype = problem.dtype;
    let size = dtype.size();
    let map = mapping(problem);
    let (x, _) = map.x;
    let (w, _, _) = map.w;
    let Plan {
        geometry,
        vector,
        blocks,
    } = plan(device, problem)?;
    let lanes = geometry.lanes as u32;
    let wave_merge = geometry.wave_merge != 0;
    let block = block_threads(device);
    let (function, _) = device.load_kernel(
        gemv_source(dtype, problem.weight, vector)?,
        &KernelCompiler::global(),
    )?;
    let mut args = KernelArgs::new();
    args.buffer_at(problem.c.buffer, address(&problem.c, size)?)?
        .input_at(x.buffer, address(x, size)?)?
        .input_at(w.buffer, address(w, problem.weight.size())?)?;
    match problem.bias {
        Some((buffer, offset)) => args.input_at(buffer, mul(offset, size, "bias offset")?)?,
        None => args.value(0u64),
    };
    args.value(geometry);
    let accumulator = if dtype == DType::F64 { 8 } else { 4 };
    let config = LaunchConfig {
        grid: [blocks, 1, 1],
        block: [block, 1, 1],
        shared_memory_bytes: if wave_merge { 0 } else { block * accumulator },
    };
    // SAFETY: the kernel takes (y, x, w, bias, geometry). The problem's
    // invariants keep every element it addresses (`x` at `z * x_batch + p *
    // x_stride`, `W` at `z * w_batch + j * w_row + p * w_col`, `y` at `z *
    // y_batch + j * y_stride` and the bias at `j * bias_stride` for `z <
    // batch`, `j < outputs per batch`, `p < k`) within its buffer, and `y`
    // addresses each element once without overlapping the inputs. Chunk
    // loads are used only where the pointer of every such chunk is aligned
    // to the chunk's size (16 bytes, 8 for a 16-bit weight's chunk of an
    // F32 product). The shared memory holds one accumulator per thread.
    let completion = unsafe { function.launch(stream, config, &args)? };
    Ok((completion, lanes))
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct RowsGeometry {
    rows: i64,
    n: i64,
    k: i64,
    x_stride: i64,
    x_row: i64,
    x_batch: i64,
    w_row: i64,
    w_col: i64,
    w_batch: i64,
    y_row: i64,
    y_col: i64,
    y_batch: i64,
    row_tiles: i64,
    out_tiles: i64,
    tiles: i64,
    alpha: f32,
    beta: f32,
    lanes: i32,
    wave_merge: i32,
    tree_merge: i32,
    lane_bits: i32,
    pitch: i32,
}

impl KernelValue for RowsGeometry {}

/// Runs `problem` (any `m`, see [`Problem`]'s invariants; any signed
/// strides) with every row of `A` folded as the one-row product `A[i] @ B`
/// is folded by [`launch`]: the same lanes, chunks, order and epilogue, so
/// each row of `C` has the bits the matrix-vector kernel gives that row
/// alone. Returns the completion and the lanes per output.
pub(crate) fn launch_rows(
    device: &Device,
    stream: &Stream,
    problem: &Problem<'_>,
) -> Result<(Completion, u32)> {
    check_problem_weight(problem, "row-tiled matrix-vector", false)?;
    let dtype = problem.dtype;
    let size = dtype.size();
    let weight_size = problem.weight.size();
    let (a, b, c) = (&problem.a, &problem.b, &problem.c);
    let to_i64 = |value: usize| i64::try_from(value).map_err(|_| Error::Overflow("matrix-vector"));
    let lanes = lanes(dtype, problem.n as u64, problem.k as u64);
    let block = block_threads(device);
    let groups = (block / lanes) as usize;
    // `x` is `A`'s rows (`k` stride `a.col`), `W[j][p] = B[p][j]`.
    let w_vector = b.row == 1
        && chunk_aligned(
            b,
            weight_size,
            weight_chunk_bytes(dtype, problem.weight),
            &[(problem.n, b.col), (problem.batch, b.batch)],
        )?;
    let x_vector = a.col == 1
        && chunk_aligned(
            a,
            size,
            CHUNK_BYTES,
            &[(problem.m, a.row), (problem.batch, a.batch)],
        )?;
    let wave_merge = lanes <= device.info().warp_size.clamp(1, 64).next_power_of_two();
    // Up to MERGE_LANES lanes merge through shared memory, a row of
    // `lanes` sums per output (32 lanes padded to 33 so the threads that
    // merge neighbouring outputs read different banks), when the rows of
    // one pass fit in TREE_MERGE_BYTES.
    let pitch = if lanes == 32 { 33 } else { lanes as usize };
    let accumulator = if dtype == DType::F64 { 8 } else { 4 };
    let merge_bytes = groups * (TILE_ROWS * TILE_OUTPUTS).min(32) * pitch * accumulator as usize;
    let tree_merge = lanes <= MERGE_LANES && merge_bytes <= TREE_MERGE_BYTES;
    let row_tiles = problem.m.div_ceil(TILE_ROWS);
    let out_tiles = problem.n.div_ceil(groups * TILE_OUTPUTS);
    let tiles = mul(
        mul(row_tiles, out_tiles, "matrix-vector tiles")?,
        problem.batch,
        "matrix-vector tiles",
    )?;
    let geometry = RowsGeometry {
        rows: to_i64(problem.m)?,
        n: to_i64(problem.n)?,
        k: to_i64(problem.k)?,
        x_stride: a.col,
        x_row: a.row,
        x_batch: a.batch,
        w_row: b.col,
        w_col: b.row,
        w_batch: b.batch,
        y_row: c.row,
        y_col: c.col,
        y_batch: c.batch,
        row_tiles: to_i64(row_tiles)?,
        out_tiles: to_i64(out_tiles)?,
        tiles: to_i64(tiles)?,
        alpha: problem.alpha,
        beta: problem.beta,
        lanes: lanes as i32,
        wave_merge: i32::from(wave_merge),
        tree_merge: i32::from(tree_merge),
        lane_bits: lanes.trailing_zeros() as i32,
        pitch: pitch as i32,
    };
    let (function, _) = device.load_kernel(
        gemv_rows_source(dtype, problem.weight, w_vector && x_vector)?,
        &KernelCompiler::global(),
    )?;
    let mut args = KernelArgs::new();
    args.buffer_at(c.buffer, address(c, size)?)?
        .input_at(a.buffer, address(a, size)?)?
        .input_at(b.buffer, address(b, weight_size)?)?;
    match problem.bias {
        Some((buffer, offset)) => args.input_at(buffer, mul(offset, size, "bias offset")?)?,
        None => args.value(0u64),
    };
    args.value(geometry);
    let blocks = (tiles as u64).clamp(1, u64::from(device.info().multiprocessor_count.max(1)) * 32);
    let config = LaunchConfig {
        grid: [blocks as u32, 1, 1],
        block: [block, 1, 1],
        shared_memory_bytes: if tree_merge {
            merge_bytes as u32
        } else if wave_merge {
            0
        } else {
            block * accumulator
        },
    };
    // SAFETY: the kernel takes (y, x, w, bias, geometry). For `z < batch`,
    // `i < m`, `j < n` and `p < k` it reads `A` at `z * a.batch + i * a.row
    // + p * a.col`, `B` at `z * b.batch + p * b.row + j * b.col` and the
    // bias at `j`, and writes (and with `beta != 0` reads) `C` at `z *
    // c.batch + i * c.row + j * c.col`: the problem's invariants keep each
    // within its buffer, and `C` addresses each element once without
    // overlapping the inputs. Rows and outputs past `m` and `n` read row 0
    // of the tile or its first valid output and are never stored. Chunk
    // loads are used only where every chunk's pointer is aligned to the
    // chunk's size. The shared memory holds one accumulator per thread.
    let completion = unsafe { function.launch(stream, config, &args)? };
    Ok((completion, lanes))
}

/// The most problems [`launch_grouped`] runs in one launch.
pub(crate) const MAX_GROUPS: usize = 3;

/// The epilogue of [`launch_grouped`].
#[derive(Clone, Copy)]
pub(crate) enum GroupEpilogue<'a> {
    /// Each problem's value is stored as [`launch`] stores it.
    Plain,
    /// The one problem stores `residual + value` with the value rounded to
    /// the dtype first; the residual (buffer, element offset) has the
    /// output's layout.
    Residual(&'a DeviceBuffer, usize),
    /// The first problem is the gate, the second the up projection of the
    /// same geometry; the gate problem's output receives the gated value
    /// of the two rounded results. The second problem's output is unused.
    Gated(GatedValues),
    /// A single projection writes per-block keys into the candidate buffer.
    Greedy { admitted: usize },
}

/// The matrix-vector grouped kernel for operands of `dtype` and weights of
/// `weight` (see [`weight_supported`]) with or without chunk loads.
pub(crate) fn grouped_source(
    dtype: DType,
    weight: DType,
    vector: bool,
    select: bool,
) -> Result<&'static KernelSource> {
    check_weight("matrix-vector", dtype, weight)?;
    let text = |loader| {
        with_weight(
            &format!(
                "{GEMV_HEAD}{}{}",
                crate::array::greedy::CANDIDATES,
                GROUPED_ENTRY.replace("GATED_VALUE_TEXT", GATED_VALUE)
            ),
            loader,
        )
    };
    if weight != dtype {
        static TEXT: OnceLock<String> = OnceLock::new();
        static TABLE: OnceLock<SourceTable> = OnceLock::new();
        let [t, wt, f64] = wide_params(weight);
        return instantiated(
            &TABLE,
            TEXT.get_or_init(|| text(Loader::Wide)),
            "saferocm_gemv_grouped",
            &[
                t,
                wt,
                f64,
                ("VEC", TemplateArg::Int(i64::from(vector))),
                ("SELECT", TemplateArg::Int(i64::from(select))),
            ],
        );
    }
    static TEXT: OnceLock<String> = OnceLock::new();
    static TABLE: OnceLock<SourceTable> = OnceLock::new();
    instantiated(
        &TABLE,
        TEXT.get_or_init(|| text(Loader::Dense)),
        "saferocm_gemv_grouped",
        &[
            ("T", TemplateArg::Type(dtype)),
            ("F64", TemplateArg::Int(i64::from(dtype == DType::F64))),
            ("VEC", TemplateArg::Int(i64::from(vector))),
            ("SELECT", TemplateArg::Int(i64::from(select))),
        ],
    )
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct GroupSet {
    geometry: [Geometry; MAX_GROUPS],
    gated: GatedValues,
    count: i32,
    mode: i32,
    block_end: [i32; MAX_GROUPS],
}

impl KernelValue for GroupSet {}

/// Runs up to [`MAX_GROUPS`] problems with `m == 1` that share their `x`
/// operand (the same buffer, offset and stride) and their weight dtype as
/// one launch. Each output receives the value [`launch`] would compute for
/// its problem: every problem keeps its own lanes and fold. See
/// [`GroupEpilogue`] for what is stored.
pub(crate) fn launch_grouped(
    device: &Device,
    stream: &Stream,
    problems: &[Problem<'_>],
    epilogue: GroupEpilogue<'_>,
) -> Result<Completion> {
    let invalid = |reason: &str| {
        Err(Error::InvalidArgument(format!(
            "grouped matrix-vector: {reason}"
        )))
    };
    let Some(first) = problems.first() else {
        return invalid("no problems");
    };
    if problems.len() > MAX_GROUPS {
        return invalid("too many problems");
    }
    let dtype = first.dtype;
    let size = dtype.size();
    let shares_input = |problem: &Problem<'_>| {
        problem.m == 1
            && problem.batch == 1
            && problem.dtype == dtype
            && problem.weight == first.weight
            && problem.k == first.k
            && std::ptr::eq(problem.a.buffer, first.a.buffer)
            && problem.a.offset == first.a.offset
            && problem.a.col == first.a.col
    };
    if !problems.iter().all(shares_input) {
        return invalid("problems must be single rows of one shared input");
    }
    let mut set = GroupSet::default();
    let mut vector = true;
    let mut blocks = 0u32;
    let mut shared = false;
    for (index, problem) in problems.iter().enumerate() {
        let plan = plan(device, problem)?;
        vector &= plan.vector;
        shared |= plan.geometry.wave_merge == 0;
        blocks = blocks
            .checked_add(plan.blocks)
            .filter(|&total| total <= i32::MAX as u32)
            .ok_or(Error::Overflow("grouped matrix-vector blocks"))?;
        set.geometry[index] = plan.geometry;
        set.block_end[index] = blocks as i32;
    }
    set.count = problems.len() as i32;
    let mut residual = None;
    match epilogue {
        GroupEpilogue::Plain => {}
        GroupEpilogue::Greedy { admitted } => {
            if problems.len() != 1 || admitted > first.n || first.c.offset != 0 {
                return invalid("greedy selection needs one admitted projection");
            }
            blocks = crate::array::greedy::candidate_count(device, admitted)?;
            if first.c.buffer.len() < mul(blocks as usize, 8, "candidate buffer")? {
                return invalid("candidate buffer is too small");
            }
            // The original output count determines summation order. Only
            // the iteration bound and grid shrink to the admitted prefix.
            set.geometry[0].outputs = admitted as i64;
            set.block_end[0] = blocks as i32;
        }
        GroupEpilogue::Residual(buffer, offset) => {
            if problems.len() != 1 {
                return invalid("a residual epilogue takes one problem");
            }
            set.mode = 1;
            residual = Some((buffer, offset));
        }
        GroupEpilogue::Gated(values) => {
            let (gate, up) = match problems {
                [gate, up] => (gate, up),
                _ => return invalid("a gated epilogue takes a gate and an up problem"),
            };
            let (g, u) = (set.geometry[0], set.geometry[1]);
            if gate.n != up.n
                || (g.w_row, g.w_col, g.bias_stride) != (u.w_row, u.w_col, u.bias_stride)
                || gate.bias.is_some() != up.bias.is_some()
            {
                return invalid("gate and up projections differ in geometry");
            }
            set.mode = 2;
            set.gated = values;
            // The up problem runs inside the gate problem's blocks.
            set.count = 1;
            blocks = set.block_end[0] as u32;
        }
    }
    let block = block_threads(device);
    let (function, _) = device.load_kernel(
        grouped_source(
            dtype,
            first.weight,
            vector,
            matches!(epilogue, GroupEpilogue::Greedy { .. }),
        )?,
        &KernelCompiler::global(),
    )?;
    let mut args = KernelArgs::new();
    args.input_at(first.a.buffer, address(&first.a, size)?)?;
    for index in 0..MAX_GROUPS {
        match problems.get(index) {
            Some(problem) => {
                let map = mapping(problem);
                let (w, _, _) = map.w;
                if matches!(epilogue, GroupEpilogue::Gated(_)) && index == 1 {
                    args.value(0u64);
                } else {
                    args.buffer_at(problem.c.buffer, address(&problem.c, size)?)?;
                }
                args.input_at(w.buffer, address(w, first.weight.size())?)?;
                match problem.bias {
                    Some((buffer, offset)) => {
                        args.input_at(buffer, mul(offset, size, "bias offset")?)?
                    }
                    None => args.value(0u64),
                };
            }
            None => {
                args.value(0u64).value(0u64).value(0u64);
            }
        }
    }
    match residual {
        Some((buffer, offset)) => args.input_at(buffer, mul(offset, size, "residual offset")?)?,
        None => args.value(0u64),
    };
    args.value(set);
    let accumulator = if dtype == DType::F64 { 8 } else { 4 };
    let copies = if set.mode == 2 { 2 } else { 1 };
    let config = LaunchConfig {
        grid: [blocks, 1, 1],
        block: [block, 1, 1],
        shared_memory_bytes: if shared {
            block * accumulator * copies
        } else {
            0
        },
    };
    // SAFETY: the kernel takes (x, then output, weight and bias of each
    // group, residual, set). Each group addresses what its problem's
    // matrix-vector launch addresses (see `launch`), all reading the one
    // shared `x`; outputs are distinct fresh arrays that overlap no input.
    // In gated mode the up weight and bias are read with the gate's
    // geometry, which the check above found equal to their own. The
    // residual is read at the output's addresses, within its buffer by the
    // caller's contract. Shared memory holds one (gated: two) accumulators
    // per thread. SELECT reads only an admitted prefix and writes one
    // U64 per block, bounded by the checked candidate buffer length.
    // The block reduction holds at most 512 keys (one per thread).
    let completion = unsafe { function.launch(stream, config, &args)? };
    Ok(completion)
}

/// The output dtypes of block-FP8 products.
pub(crate) const FP8_OUTPUT_DTYPES: [DType; 3] = [DType::F32, DType::F16, DType::BF16];

/// The block-FP8 matrix-vector kernel (`rows` false) or row-tiled kernel
/// (`rows` true): F32 inputs and biases, E4M3 weights with scales of
/// `scale`, outputs of `output`, with one load per chunk when `vector`.
pub(crate) fn fp8_source(
    rows: bool,
    scale: DType,
    output: DType,
    vector: bool,
) -> Result<&'static KernelSource> {
    if !crate::array::BLOCK_FP8_SCALE_DTYPES.contains(&scale)
        || !FP8_OUTPUT_DTYPES.contains(&output)
    {
        return Err(Error::InvalidArgument(format!(
            "block-FP8 products take F32, F16 or BF16 scales and outputs, not {scale} and {output}"
        )));
    }
    static TEXTS: [OnceLock<String>; 2] = [OnceLock::new(), OnceLock::new()];
    static TABLES: [OnceLock<SourceTable>; 2] = [OnceLock::new(), OnceLock::new()];
    let int = |value: i64| TemplateArg::Int(value);
    let mut params = vec![
        ("T", TemplateArg::Type(DType::F32)),
        ("S", TemplateArg::Type(scale)),
        ("Y", TemplateArg::Type(output)),
        ("F64", int(0)),
        ("VEC", int(i64::from(vector))),
        ("EDGE", int(crate::array::BLOCK_FP8_EDGE as i64)),
    ];
    if rows {
        params.extend([
            ("ROWS", int(TILE_ROWS as i64)),
            ("OUTS", int(TILE_OUTPUTS as i64)),
            ("F16", int(0)),
        ]);
        let text = TEXTS[1].get_or_init(|| {
            with_weight(
                &ROWS_TEMPLATE.replace("/*MERGE_STEPS*/", &merge_steps("g.lanes", "1", "ACC")),
                Loader::BlockFp8,
            )
        });
        instantiated(&TABLES[1], text, "saferocm_gemv_rows_fp8", &params)
    } else {
        let text = TEXTS[0]
            .get_or_init(|| with_weight(&format!("{GEMV_HEAD}{GEMV_ENTRY}"), Loader::BlockFp8));
        instantiated(&TABLES[0], text, "saferocm_gemv_fp8", &params)
    }
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct Fp8Geometry {
    s_row: i64,
    rpp: i64,
    spp: i64,
}

impl KernelValue for Fp8Geometry {}

/// A block-FP8 product: buffers with byte offsets and element strides.
/// `x` is F32 `[m, k]` (row and column strides), the weight E4M3 bytes
/// `[n, k]` (row stride, unit column stride), the scales `[scale rows,
/// ceil(k / 128)]` of `scale` (row stride, unit column stride) for
/// partitions of `rpp` rows with `spp` scale rows each, the bias F32 `[n]`
/// (contiguous) and `y` `[m, n]` of `output` (contiguous).
pub(crate) struct Fp8Problem<'a> {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub x: (&'a DeviceBuffer, usize, i64, i64),
    pub weight: (&'a DeviceBuffer, usize, i64),
    pub scales: (&'a DeviceBuffer, usize, i64, DType),
    pub rpp: usize,
    pub spp: usize,
    pub bias: Option<(&'a DeviceBuffer, usize)>,
    pub y: (&'a DeviceBuffer, usize, DType),
}

/// Runs `problem` in the order of the F32 problem `x @ Dᵀ + bias` with `D`
/// the decoded matrix: one row in the matrix-vector kernel ([`launch`]'s
/// lanes, chunks, fold and epilogue), several in the row-tiled kernel
/// ([`launch_rows`]'s), each output rounded once to `y`'s dtype. Returns
/// the completion and the lanes per output.
pub(crate) fn launch_block_fp8(
    device: &Device,
    stream: &Stream,
    problem: &Fp8Problem<'_>,
) -> Result<(Completion, u32)> {
    let &Fp8Problem {
        m,
        n,
        k,
        x: (x_buffer, x_offset, x_row, x_col),
        weight: (w_buffer, w_offset, w_row),
        scales: (s_buffer, s_offset, s_row, scale),
        rpp,
        spp,
        bias,
        y: (y_buffer, y_offset, output),
    } = problem;
    let to_i64 = |value: usize| i64::try_from(value).map_err(|_| Error::Overflow("block-FP8"));
    let lanes = lanes(DType::F32, n as u64, k as u64);
    let block = block_threads(device);
    let warp = device.info().warp_size.clamp(1, 64).next_power_of_two();
    let w_vector = (w_buffer.device_ptr() + w_offset).is_multiple_of(4)
        && (n <= 1 || w_row.unsigned_abs().is_multiple_of(4));
    let x_vector = x_col == 1
        && (x_buffer.device_ptr() + x_offset).is_multiple_of(CHUNK_BYTES)
        && (m <= 1 || (x_row.unsigned_abs() as usize * 4).is_multiple_of(CHUNK_BYTES));
    let vector = w_vector && x_vector;
    let mut args = KernelArgs::new();
    args.buffer_at(y_buffer, y_offset)?
        .input_at(x_buffer, x_offset)?
        .input_at(w_buffer, w_offset)?;
    match bias {
        Some((buffer, offset)) => args.input_at(buffer, offset)?,
        None => args.value(0u64),
    };
    let config = if m == 1 {
        let wave_merge = lanes <= warp;
        args.value(Geometry {
            outputs: to_i64(n)?,
            n: to_i64(n)?,
            k: to_i64(k)?,
            x_stride: x_col,
            x_batch: 0,
            w_row,
            w_col: 1,
            w_batch: 0,
            y_stride: 1,
            y_batch: 0,
            bias_stride: 1,
            alpha: 1.0,
            beta: 0.0,
            lanes: lanes as i32,
            columns: 0,
            wave_merge: i32::from(wave_merge),
        });
        let per_block = u64::from(block / lanes);
        let blocks = (n as u64)
            .div_ceil(per_block)
            .clamp(1, u64::from(device.info().multiprocessor_count.max(1)) * 32);
        LaunchConfig {
            grid: [blocks as u32, 1, 1],
            block: [block, 1, 1],
            shared_memory_bytes: if wave_merge { 0 } else { block * 4 },
        }
    } else {
        let groups = (block / lanes) as usize;
        let wave_merge = lanes <= warp;
        let pitch = if lanes == 32 { 33 } else { lanes as usize };
        let merge_bytes = groups * (TILE_ROWS * TILE_OUTPUTS).min(32) * pitch * 4;
        let tree_merge = lanes <= MERGE_LANES && merge_bytes <= TREE_MERGE_BYTES;
        let row_tiles = m.div_ceil(TILE_ROWS);
        let out_tiles = n.div_ceil(groups * TILE_OUTPUTS);
        let tiles = mul(row_tiles, out_tiles, "block-FP8 tiles")?;
        args.value(RowsGeometry {
            rows: to_i64(m)?,
            n: to_i64(n)?,
            k: to_i64(k)?,
            x_stride: x_col,
            x_row,
            x_batch: 0,
            w_row,
            w_col: 1,
            w_batch: 0,
            y_row: to_i64(n)?,
            y_col: 1,
            y_batch: 0,
            row_tiles: to_i64(row_tiles)?,
            out_tiles: to_i64(out_tiles)?,
            tiles: to_i64(tiles)?,
            alpha: 1.0,
            beta: 0.0,
            lanes: lanes as i32,
            wave_merge: i32::from(wave_merge),
            tree_merge: i32::from(tree_merge),
            lane_bits: lanes.trailing_zeros() as i32,
            pitch: pitch as i32,
        });
        let blocks =
            (tiles as u64).clamp(1, u64::from(device.info().multiprocessor_count.max(1)) * 32);
        LaunchConfig {
            grid: [blocks as u32, 1, 1],
            block: [block, 1, 1],
            shared_memory_bytes: if tree_merge {
                merge_bytes as u32
            } else if wave_merge {
                0
            } else {
                block * 4
            },
        }
    };
    args.input_at(s_buffer, s_offset)?;
    args.value(Fp8Geometry {
        s_row,
        rpp: to_i64(rpp)?,
        spp: to_i64(spp)?,
    });
    let source = fp8_source(m != 1, scale, output, vector)?;
    let (function, _) = device.load_kernel(source, &KernelCompiler::global())?;
    // SAFETY: the kernel takes (y, x, w, bias, geometry, scales, fp8
    // geometry). For `i < m`, `j < n` and `p < k` it reads `x` at `i * x_row
    // + p * x_col`, the weight at `j * w_row + p`, the scale of row `j` at
    // its scale row times `s_row` plus `p / 128` and the bias at `j`, and
    // writes `y` at `i * n + j`; the caller checked every operand against
    // these extents, and `y` is a fresh contiguous array that overlaps no
    // input. Rows and outputs past `m` and `n` read the tile's first row or
    // output and are never stored. Word loads are used only where every
    // chunk's pointer is aligned for them. Shared memory as in `launch` and
    // `launch_rows`, with F32 accumulators.
    let completion = unsafe { function.launch(stream, config, &args)? };
    Ok((completion, lanes))
}
