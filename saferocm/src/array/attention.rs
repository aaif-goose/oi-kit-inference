//! Attention of one query position per sequence: scores, scale, softcap,
//! mask, sinks, softmax and the value product, with grouped-query heads,
//! over strided key and value views.
//!
//! The summation tree of a query row depends only on the number of keys,
//! the key and value widths and the input dtype ([`AttentionTree`]), never
//! on the device, its wavefront size or multiprocessor count, or the launch
//! form:
//!
//! - Keys are cut into chunks of `C` keys: `C` = [`KEY_CHUNK`] (128) for up
//!   to `KEY_CHUNK * MAX_CHUNKS` (4,096) keys, otherwise `KEY_CHUNK *
//!   ceil(keys / 4096)` up to `KEY_CHUNK * MAX_CHUNK_SCALE` (512), so a row
//!   has at most 32 chunks up to 16,384 keys and chunks of 512 keys beyond.
//!   The last chunk ends at the last key and also holds the sink (the logit
//!   after the last key).
//! - A score folds the products of a key row in `L` lanes, `L` the number
//!   of 16-byte chunks of a key row rounded up to a power of two and at
//!   most [`SCORE_LANES`] (32): chunk `c` goes to lane `c % L`, a lane folds
//!   its chunks in ascending order (each chunk's features ascending) with
//!   fused multiply-adds from `-0`, and the lanes merge pairwise (lane `i`
//!   takes lane `i + s` for `s = L / 2, ..., 1`).
//! - The softmax normalizer of a chunk folds `exp(x - m)` of its logits in
//!   [`SUM_LANES`] (32) lanes (logit `j` to lane `(j - first) % 32`,
//!   ascending, from `0`) merged pairwise; the chunk sums are then added in
//!   ascending chunk order.
//! - The value product of a chunk folds keys in `W` key lanes (key `j` to
//!   lane `(j - first) % W`, ascending, one fused multiply-add each from
//!   `-0`) merged pairwise, with `W = min(32, 256 / P)` and `P` the number
//!   of 16-byte chunks of a value row rounded up to a power of two (at most
//!   256); the chunk results are then added in ascending chunk order.
//!
//! The maximum is exact, so its order is free. The device decides only the
//! schedule: [`AttentionForm::Rows`] runs one block per query row in one
//! launch; [`AttentionForm::Split`] reads each key/value head once per
//! group of up to eight query heads in three launches (scores and maxima per tile of
//! keys; each row's maximum and normalizer; probabilities and chunk value
//! products, the last block of a key/value head adding the chunks). Both
//! produce the same bits; [`select_form`] picks one from the shapes, and
//! the rows form runs instead of the split form where the split form's
//! shared memory does not fit the device's queried limit. That choice is
//! one of feasibility only: it changes the schedule, never a result bit.

use std::sync::OnceLock;

use crate::dtype::DType;
use crate::error::{mul, Error, Result};
use crate::kernel::{
    Function, KernelArgs, KernelCompiler, KernelSource, KernelValue, LaunchConfig, TemplateArg,
};
use crate::kernels::{instantiated, merge_steps, SourceTable};
use crate::stream::Stream;

use super::{blocks_per_multiprocessor, Array};

/// The input dtypes of [`Array::decode_attention`].
pub const ATTENTION_DTYPES: [DType; 3] = [DType::F32, DType::F16, DType::BF16];

/// Keys per chunk of the summation tree.
pub const KEY_CHUNK: usize = 128;

/// Chunks a row is cut into before its chunks grow: a row of more than
/// `KEY_CHUNK * MAX_CHUNKS` keys takes chunks of `KEY_CHUNK * ceil(keys /
/// (KEY_CHUNK * MAX_CHUNKS))` keys, at most `KEY_CHUNK * MAX_CHUNK_SCALE`.
pub const MAX_CHUNKS: usize = 32;

/// The most a chunk grows, in multiples of [`KEY_CHUNK`].
pub const MAX_CHUNK_SCALE: usize = 4;

/// The most lanes a score folds in.
pub const SCORE_LANES: usize = 32;

/// Lanes of a chunk's softmax normalizer.
pub const SUM_LANES: usize = 32;

/// Threads per block; the value product's key lanes derive from it, so it
/// is part of the summation tree and the same on every device.
const THREADS: u32 = 256;

/// Chunk sums a block keeps in shared memory (the kernel's LOCAL_CHUNKS).
const LOCAL_CHUNKS: usize = 256;

/// Keys a thread of the split form loads at once (the kernel's BATCH).
const BATCH: usize = 4;

/// Query heads one block of the split form handles together.
const HEADS_PER_PASS: usize = 8;

/// Scores and adjustments of one decode attention.
#[derive(Clone, Copy, Debug)]
pub struct DecodeAttentionParams<'a> {
    /// Multiplier of the query-key products.
    pub scale: f32,
    /// `cap * tanh(score / cap)` when set; finite and positive.
    pub softcap: Option<f32>,
    /// Bool or U8 visibility (nonzero is visible), or an F32, F16 or BF16
    /// additive mask, broadcastable to `[batch, heads, 1, keys]`.
    pub mask: Option<&'a Array>,
    /// Keys before this position are hidden.
    pub first_visible: usize,
    /// One F32, F16 or BF16 logit per query head that takes part in the
    /// softmax and is then dropped.
    pub sinks: Option<&'a Array>,
    /// The dtype scores and probabilities are rounded to: the input dtype,
    /// or F32 to keep them in `float`.
    pub work: DType,
}

/// How a decode attention is scheduled; every form computes the same
/// summation tree, so the results are bit-identical.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttentionForm {
    /// One launch, one block per query row (looping over further rows).
    Rows,
    /// Three launches over (key/value head, key chunk) blocks: scores and
    /// chunk maxima for all query heads of a key/value head, then each
    /// row's maximum and normalizer, then probabilities and chunk value
    /// products; the last block of a key/value head adds its chunks.
    Split,
}

/// The decode attention kernel for one input dtype, work dtype, phase (0
/// for [`AttentionForm::Rows`], 1 to 3 for the launches of
/// [`AttentionForm::Split`]) and load width (`vector`: 16-byte loads of
/// key and value chunks).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AttentionKernel {
    pub dtype: DType,
    pub work: DType,
    pub phase: u32,
    pub vector: bool,
}

/// The launches of the split form.
const PHASES: u32 = 3;

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct Geometry {
    /// Query rows (`batch * heads`), heads, query heads per key/value head,
    /// keys, key width and value width.
    rows: i64,
    heads: i64,
    group: i64,
    keys: i64,
    width: i64,
    value_width: i64,
    /// Strides of the queries `[batch, head, feature]`.
    q: [i64; 3],
    /// Strides of the keys and values `[batch, head, key, feature]`.
    k: [i64; 4],
    v: [i64; 4],
    /// Strides of the mask `[batch, head, key]` (zero where broadcast).
    mask: [i64; 3],
    sinks: i64,
    first_visible: i64,
    /// Keys per chunk and chunks per row.
    chunk: i64,
    chunks: i64,
    /// `batch * kv_heads`, and groups of query heads per key/value head in
    /// the split form.
    kv_rows: i64,
    head_groups: i64,
    /// Keys per block and blocks per head group in the split form's
    /// first launch.
    tile: i64,
    tiles: i64,
    scale: f32,
    cap: f32,
    reciprocal_cap: f32,
    softcap: i32,
    /// 0 none, 1 visibility bytes, 2 F32, 3 F16, 4 BF16.
    mask_kind: i32,
    /// 0 none, 2 F32, 3 F16, 4 BF16.
    sink_kind: i32,
    /// Score lanes, value key lanes and value column slots.
    lanes: i32,
    key_lanes: i32,
    column_slots: i32,
    /// Query heads per block in the split form.
    heads_per_pass: i32,
    /// 1 when the rows form keeps a row's scores in shared memory.
    local_scores: i32,
}

impl KernelValue for Geometry {}

const ATTENTION_BODY: &str = r#"
#pragma clang fp contract(off)
/* Keeps the compiler from converting an unrounded expression straight to a
   16-bit float, so a conversion rounds the `float` value once. */
__device__ inline float saferocm_float(float v) {
    __asm__ volatile("" : "+v"(v));
    return v;
}
#if WORK_F32
#define ROUND_W(v) (v)
#else
#define ROUND_W(v) T_TO_F32(T_FROM_F32(saferocm_float(v)))
#endif
#define LOAD(x) T_TO_F32(x)
#define STORE(v) T_FROM_F32(saferocm_float(v))
#define CHUNK (16 / (int)sizeof(T))
#define THREADS 256
#define SUM_LANES 32
/* Keys a thread loads at once. */
#define BATCH 4
/* Chunk sums of a row kept in shared memory; rows with more chunks keep
   them in device memory. */
#define LOCAL_CHUNKS 256
#if PHASE == 0
#define HEADS 1
#else
#define HEADS 8
#endif
typedef unsigned int saferocm_u4 __attribute__((ext_vector_type(4)));
/* One chunk as stored (CHUNK elements, 16 bytes) in four 32-bit words, so
   a batch of chunks in flight takes four registers each. */
typedef saferocm_u4 saferocm_raw;
/* Element `e` of a chunk as `float`. */
template <typename U = T>
__device__ inline float saferocm_elem(saferocm_raw r, int e) {
    if constexpr (sizeof(U) == 4) {
        const unsigned int bits = r[e];
        return LOAD(__builtin_bit_cast(U, bits));
    } else {
        const unsigned short bits = (unsigned short)(r[e >> 1] >> ((e & 1) * 16));
        return LOAD(__builtin_bit_cast(U, bits));
    }
}
/* `count` elements from `p` with stride `stride`, the rest zero. */
template <typename U = T>
__device__ inline saferocm_raw saferocm_scalar_load(const U* p, long long stride, int count)
{
    saferocm_raw r = {0u, 0u, 0u, 0u};
    _Pragma("unroll") for (int i = 0; i < CHUNK; ++i) {
        if (i < count) {
            if constexpr (sizeof(U) == 4) {
                r[i] = __builtin_bit_cast(unsigned int, p[i * stride]);
            } else {
                r[i >> 1] |= (unsigned int)__builtin_bit_cast(unsigned short, p[i * stride])
                             << ((i & 1) * 16);
            }
        }
    }
    return r;
}
/* A complete chunk: with VEC (unit feature strides, 16-byte aligned rows
   of whole chunks) one 16-byte load. */
#if VEC
#define SAFEROCM_CHUNK(p, stride) (*(const saferocm_u4*)(p))
#else
#define SAFEROCM_CHUNK(p, stride) saferocm_scalar_load(p, stride, CHUNK)
#endif
/* A chunk of `count` elements (`complete` when it has CHUNK). With VEC
   every row is a whole number of chunks, so every chunk is complete. */
#if VEC
#define SAFEROCM_LOAD(p, stride, complete, count) SAFEROCM_CHUNK(p, stride)
#else
#define SAFEROCM_LOAD(p, stride, complete, count) \
    ((complete) ? SAFEROCM_CHUNK(p, stride) : saferocm_scalar_load(p, stride, count))
#endif
struct saferocm_attention {
    long long rows;
    long long heads;
    long long group;
    long long keys;
    long long width;
    long long value_width;
    long long q[3];
    long long k[4];
    long long v[4];
    long long mask[3];
    long long sinks;
    long long first_visible;
    long long chunk;
    long long chunks;
    long long kv_rows;
    long long head_groups;
    long long tile;
    long long tiles;
    float scale;
    float cap;
    float reciprocal_cap;
    int softcap;
    int mask_kind;
    int sink_kind;
    int lanes;
    int key_lanes;
    int column_slots;
    int heads_per_pass;
    int local_scores;
};
__device__ inline float saferocm_load_kind(const unsigned char* p, long long i, int kind) {
    if (kind == 2) {
        return ((const float*)p)[i];
    } else if (kind == 3) {
        return saferocm_f16_to_f32(((const _Float16*)p)[i]);
    }
    return saferocm_bf16_to_f32(((const saferocm_bf16*)p)[i]);
}
/* A NaN operand is dropped unless both are NaN; otherwise the larger. The
   result over a set does not depend on the order. */
__device__ inline float saferocm_attention_max(float a, float b) {
    return (a != a || b > a) ? b : a;
}
/* The block's maximum of `v`, returned to every thread. */
__device__ inline float saferocm_block_max(float v, float* shared) {
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        v = saferocm_attention_max(v, __shfl_down(v, off, warpSize));
    }
    if (threadIdx.x % warpSize == 0) {
        shared[threadIdx.x / warpSize] = v;
    }
    __syncthreads();
    float m = shared[0];
    for (int w = 1; w < (int)(blockDim.x / warpSize); ++w) {
        m = saferocm_attention_max(m, shared[w]);
    }
    __syncthreads();
    return m;
}
/* The chunk results `x[c * stride]` added in ascending chunk order. The
   loads do not depend on each other, so they are all in flight together. */
__device__ inline float saferocm_chunk_fold(const float* x, long long n, long long stride) {
    float acc = x[0];
    _Pragma("unroll 8") for (long long c = 1; c < n; ++c) {
        acc = acc + x[c * stride];
    }
    return acc;
}
/* The dot products of keys `j0 <= j < j1` for `nh` query heads of one
   key/value head into `sr[hl * sr_stride + j - sr_base]`, with the queries
   read from the row `qr` (rows form) or staged as `float` in `qs[hl *
   width + i]` (`nh` heads). Lane `l` of a
   key's `lanes` lanes folds the 16-byte chunks `c % lanes == l` in
   ascending order (each chunk's features ascending), then the lanes merge
   pairwise. This form takes any width and loads as it goes. */
__device__ inline void saferocm_scores(
    const T* kr, const T* qr, const float* qs, float* sr, long long sr_stride, long long sr_base,
    const saferocm_attention& g, int nh, long long j0, long long j1)
{
    const int tid = threadIdx.x;
    const int lanes = g.lanes;
    const int lane = tid % lanes;
    const int slots = THREADS / lanes;
    const int slot = tid / lanes;
    const long long width = g.width;
    const long long complete = width / CHUNK;
    const long long chunks = (width + CHUNK - 1) / CHUNK;
    for (long long j = j0 + slot; j < j1; j += (long long)BATCH * slots) {
        float acc[BATCH][HEADS];
        const T* kj[BATCH];
        _Pragma("unroll") for (int u = 0; u < BATCH; ++u) {
            const long long ju = j + (long long)u * slots;
            kj[u] = kr + (ju < j1 ? ju : j) * g.k[2];
            _Pragma("unroll") for (int hl = 0; hl < HEADS; ++hl) {
                acc[u][hl] = -0.0f;
            }
        }
        for (long long c = lane; c < chunks; c += lanes) {
            const int count = c < complete ? CHUNK : (int)(width - c * CHUNK);
            saferocm_raw x[BATCH];
            _Pragma("unroll") for (int u = 0; u < BATCH; ++u) {
                const T* at = kj[u] + c * CHUNK * g.k[3];
                x[u] = SAFEROCM_LOAD(at, g.k[3], c < complete, count);
            }
            _Pragma("unroll") for (int e = 0; e < CHUNK; ++e) {
                if (e < count) {
                    _Pragma("unroll") for (int hl = 0; hl < HEADS; ++hl) {
#if PHASE == 0
                        const float qv = LOAD(qr[(c * CHUNK + e) * g.q[2]]);
#else
                        const float qv =
                            hl < nh ? qs[hl * (int)width + (int)c * CHUNK + e] : 0.0f;
#endif
                        _Pragma("unroll") for (int u = 0; u < BATCH; ++u) {
                            acc[u][hl] = fmaf(qv, saferocm_elem(x[u], e), acc[u][hl]);
                        }
                    }
                }
            }
        }
        for (int off = lanes >> 1; off > 0; off >>= 1) {
            _Pragma("unroll") for (int u = 0; u < BATCH; ++u) {
                _Pragma("unroll") for (int hl = 0; hl < HEADS; ++hl) {
                    acc[u][hl] = acc[u][hl] + __shfl_down(acc[u][hl], off, lanes);
                }
            }
        }
        if (lane == 0) {
            _Pragma("unroll") for (int u = 0; u < BATCH; ++u) {
                const long long ju = j + (long long)u * slots;
                _Pragma("unroll") for (int hl = 0; hl < HEADS; ++hl) {
                    if (ju < j1 && hl < nh) {
                        sr[hl * sr_stride + ju - sr_base] = acc[u][hl];
                    }
                }
            }
        }
    }
}
/* Scale, softcap, mask and window of the dot products left in `sr`, one
   score per thread. */
__device__ inline void saferocm_finish_scores(
    const unsigned char* mask, float* sr, long long sr_stride, long long sr_base,
    const saferocm_attention& g, long long b, long long h0, int nh, long long j0, long long j1)
{
    const long long n = j1 - j0;
    _Pragma("unroll 1") for (long long i = threadIdx.x; i < nh * n; i += THREADS) {
        const int hl = (int)(i / n);
        const long long ju = j0 + (i - hl * n);
        const long long h = h0 + hl;
        float* at = sr + hl * sr_stride + ju - sr_base;
        float s = ROUND_W(g.scale * *at);
        if (g.softcap) {
            s = ROUND_W(tanhf(s * g.reciprocal_cap) * g.cap);
        }
        if (g.mask_kind == 1) {
            if (mask[b * g.mask[0] + h * g.mask[1] + ju * g.mask[2]] == 0) {
                s = -__builtin_inff();
            }
        } else if (g.mask_kind >= 2) {
            const float m = saferocm_load_kind(
                mask, b * g.mask[0] + h * g.mask[1] + ju * g.mask[2], g.mask_kind);
            s = ROUND_W(s + ROUND_W(m));
        }
        if (ju < g.first_visible) {
            s = -__builtin_inff();
        }
        *at = s;
    }
}
__device__ inline float saferocm_sink(const unsigned char* sinks, const saferocm_attention& g,
                                      long long row) {
    const long long h = row % g.heads;
    return g.sink_kind != 0 ? ROUND_W(saferocm_load_kind(sinks, h * g.sinks, g.sink_kind)) : 0.0f;
}
/* The normalizer of the logits `j0 <= j < end` (logit `keys` is the
   sink): lane `p` of a group of SUM_LANES threads folds `exp(x - m)` of
   logits `j0 + p, j0 + p + SUM_LANES, ...` from 0, then the lanes merge
   pairwise. Lane 0 of the group returns the sum. */
__device__ inline float saferocm_chunk_sum(
    const float* sr, float sink, float m, long long j0, long long end, long long keys)
{
    const int lane = threadIdx.x % SUM_LANES;
    float sum = 0.0f;
    _Pragma("unroll 4") for (long long j = j0 + lane; j < end; j += SUM_LANES) {
        sum = sum + expf((j < keys ? sr[j] : sink) - m);
    }
    for (int off = SUM_LANES >> 1; off > 0; off >>= 1) {
        sum = sum + __shfl_down(sum, off, SUM_LANES);
    }
    return sum;
}
/* The value products of keys `j0 <= j < j1` (one chunk) for `nh` query
   heads of one key/value head, with probabilities `p[hl * p_stride + j -
   p_base]`. Key lane `w` of a column's `key_lanes` lanes folds keys `j0 +
   w, j0 + w + key_lanes, ...` in ascending order, then the lanes merge
   pairwise; `emit(hl, column, sum)` receives each merged sum. A slot of
   `key_lanes` adjacent threads takes the 16-byte column chunks `cc %
   column_slots == slot`. This form takes any value width. */
template <typename Emit>
__device__ inline void saferocm_values(
    const T* vr, const float* p, long long p_stride, long long p_base,
    const saferocm_attention& g, int nh, long long j0, long long j1, Emit emit)
{
    const int tid = threadIdx.x;
    const int lanes = g.key_lanes;
    const int w = tid % lanes;
    const int slot = tid / lanes;
    if (slot >= g.column_slots) {
        return;
    }
    const long long dv = g.value_width;
    const long long complete = dv / CHUNK;
    const long long chunks = (dv + CHUNK - 1) / CHUNK;
    for (long long cc = slot; cc < chunks; cc += g.column_slots) {
        const int count = cc < complete ? CHUNK : (int)(dv - cc * CHUNK);
        const T* vc = vr + cc * CHUNK * g.v[3];
        float acc[HEADS][CHUNK];
        _Pragma("unroll") for (int hl = 0; hl < HEADS; ++hl) {
            _Pragma("unroll") for (int e = 0; e < CHUNK; ++e) {
                acc[hl][e] = -0.0f;
            }
        }
        for (long long j = j0 + w; j < j1; j += (long long)BATCH * lanes) {
            saferocm_raw x[BATCH];
            _Pragma("unroll") for (int u = 0; u < BATCH; ++u) {
                const long long ju = j + (long long)u * lanes;
                const T* at = vc + (ju < j1 ? ju : j) * g.v[2];
                x[u] = SAFEROCM_LOAD(at, g.v[3], cc < complete, count);
            }
            _Pragma("unroll") for (int u = 0; u < BATCH; ++u) {
                const long long ju = j + (long long)u * lanes;
                if (ju < j1) {
                    _Pragma("unroll") for (int hl = 0; hl < HEADS; ++hl) {
                        const float pj =
                            hl < nh ? p[hl * p_stride + ju - p_base] : 0.0f;
                        _Pragma("unroll") for (int e = 0; e < CHUNK; ++e) {
                            acc[hl][e] = fmaf(pj, saferocm_elem(x[u], e), acc[hl][e]);
                        }
                    }
                }
            }
        }
        for (int off = lanes >> 1; off > 0; off >>= 1) {
            _Pragma("unroll") for (int hl = 0; hl < HEADS; ++hl) {
                _Pragma("unroll") for (int e = 0; e < CHUNK; ++e) {
                    acc[hl][e] = acc[hl][e] + __shfl_down(acc[hl][e], off, lanes);
                }
            }
        }
        if (w == 0) {
            _Pragma("unroll") for (int hl = 0; hl < HEADS; ++hl) {
                _Pragma("unroll") for (int e = 0; e < CHUNK; ++e) {
                    if (hl < nh && e < count) {
                        emit(hl, cc * CHUNK + e, acc[hl][e]);
                    }
                }
            }
        }
    }
}
/* Queries of `nh` heads from `h0` of sequence `b` as `float` into `qs`. */
__device__ inline void saferocm_stage_queries(
    const T* q, float* qs, const saferocm_attention& g, long long b, long long h0, int nh)
{
    const int n = (int)(nh * g.width);
    for (int i = threadIdx.x; i < n; i += THREADS) {
        const int hl = i / (int)g.width;
        const long long f = i - hl * g.width;
        qs[i] = LOAD(q[b * g.q[0] + (h0 + hl) * g.q[1] + f * g.q[2]]);
    }
}
/* PHASE 0 (rows form) runs the whole attention of a query row in one
   block. The split form runs: 1 scores and tile maxima of a (key/value
   head, head group, tile of keys), 2 each row's maximum and normalizer, 3
   probabilities and chunk value products of a (key/value head, head
   group, chunk), the last such block of a key/value head adding the
   chunks of its rows. Key and value loads are issued before the queries
   and probabilities they meet are ready. */
extern "C" __global__ void __launch_bounds__(THREADS) ENTRY(
    T* out, const T* q, const T* k, const T* v, float* scores, float* stats, float* partial,
    unsigned int* counters, const unsigned char* mask, const unsigned char* sinks,
    saferocm_attention g)
{
    /* Block reductions and flags in the first 64 floats, chunk sums after. */
    __shared__ float shared[64 + LOCAL_CHUNKS];
    extern __shared__ float saferocm_dynamic[];
    const int tid = threadIdx.x;
    const long long t = g.keys;
    const long long nc = g.chunks;
    const long long C = g.chunk;
    const long long kv_heads = g.heads / g.group;
#if PHASE == 0
    for (long long row = blockIdx.x; row < g.rows; row += gridDim.x) {
        const long long b = row / g.heads;
        const long long h = row - b * g.heads;
        const long long hk = h / g.group;
        const T* kr = k + b * g.k[0] + hk * g.k[1];
        const T* vr = v + b * g.v[0] + hk * g.v[1];
        /* Scores stay in shared memory when the launch reserved it. */
        float* sr = g.local_scores ? saferocm_dynamic : scores + row * t;
        saferocm_scores(kr, q + b * g.q[0] + h * g.q[1], nullptr, sr, 0, 0, g, 1, 0, t);
        __syncthreads();
        saferocm_finish_scores(mask, sr, 0, 0, g, b, h, 1, 0, t);
        __syncthreads();
        const float sink = saferocm_sink(sinks, g, row);
        const long long logits = t + (g.sink_kind != 0 ? 1 : 0);
        float m = -__builtin_inff();
        for (long long j = tid; j < logits; j += THREADS) {
            m = saferocm_attention_max(m, j < t ? sr[j] : sink);
        }
        m = saferocm_block_max(m, shared);
        float* zc = nc <= LOCAL_CHUNKS ? shared + 64 : stats + row * nc;
        for (long long c = tid / SUM_LANES; c < nc; c += THREADS / SUM_LANES) {
            const long long end = c == nc - 1 ? logits : (c + 1) * C;
            const float s = saferocm_chunk_sum(sr, sink, m, c * C, end, t);
            if (tid % SUM_LANES == 0) {
                zc[c] = s;
            }
        }
        __syncthreads();
        if (tid == 0) {
            shared[40] = saferocm_chunk_fold(zc, nc, 1);
        }
        __syncthreads();
        const float z = shared[40];
        const bool finite = m - m == 0.0f;
        for (long long j = tid; j < t; j += THREADS) {
            sr[j] = finite ? ROUND_W(expf(sr[j] - m) / z) : __builtin_nanf("");
        }
        __syncthreads();
        float* pr = nc > 1 ? partial + row * nc * g.value_width : nullptr;
        for (long long c = 0; c < nc; ++c) {
            const long long j0 = c * C;
            const long long j1 = j0 + C < t ? j0 + C : t;
            auto emit = [&](int, long long col, float acc) {
                if (nc == 1) {
                    out[row * g.value_width + col] = STORE(ROUND_W(acc));
                } else {
                    pr[c * g.value_width + col] = acc;
                }
            };
            saferocm_values(vr, sr, 0, 0, g, 1, j0, j1, emit);
        }
        if (nc > 1) {
            __syncthreads();
            for (long long col = tid; col < g.value_width; col += THREADS) {
                const float acc = saferocm_chunk_fold(pr + col, nc, g.value_width);
                out[row * g.value_width + col] = STORE(ROUND_W(acc));
            }
        }
        __syncthreads();
    }
#else
    const long long spans = PHASE == 1 ? g.tiles : nc;
    const long long items = PHASE == 2 ? g.rows : g.kv_rows * g.head_groups * spans;
    for (long long item = blockIdx.x; item < items; item += gridDim.x) {
#if PHASE == 2
        const long long row = item;
        const float sink = saferocm_sink(sinks, g, row);
        const long long logits = t + (g.sink_kind != 0 ? 1 : 0);
        float m = g.sink_kind != 0 ? sink : -__builtin_inff();
        for (long long c = tid; c < g.tiles; c += THREADS) {
            m = saferocm_attention_max(m, stats[row * g.tiles + c]);
        }
        m = saferocm_block_max(m, shared);
        float* zc = nc <= LOCAL_CHUNKS ? shared + 64 : stats + g.rows * g.tiles + row * nc;
        const float* sr = scores + row * t;
        for (long long c = tid / SUM_LANES; c < nc; c += THREADS / SUM_LANES) {
            const long long end = c == nc - 1 ? logits : (c + 1) * C;
            const float s = saferocm_chunk_sum(sr, sink, m, c * C, end, t);
            if (tid % SUM_LANES == 0) {
                zc[c] = s;
            }
        }
        __syncthreads();
        if (tid == 0) {
            float* rs = stats + g.rows * (g.tiles + nc) + row * 2;
            rs[0] = m;
            rs[1] = saferocm_chunk_fold(zc, nc, 1);
        }
        __syncthreads();
#else
        const long long c = item % spans;
        const long long rest = item / spans;
        const long long hg = rest % g.head_groups;
        const long long kvr = rest / g.head_groups;
        const long long b = kvr / kv_heads;
        const long long hk = kvr - b * kv_heads;
        const long long h0 = hk * g.group + hg * g.heads_per_pass;
        const int nh = (int)(g.group - hg * g.heads_per_pass < g.heads_per_pass
                                 ? g.group - hg * g.heads_per_pass
                                 : g.heads_per_pass);
        const long long row0 = b * g.heads + h0;
        const long long span = PHASE == 1 ? g.tile : C;
        const long long j0 = c * span;
        const long long j1 = j0 + span < t ? j0 + span : t;
#if PHASE == 1
        const T* kr = k + b * g.k[0] + hk * g.k[1];
        if (c == 0 && hg == 0 && tid == 0) {
            counters[kvr] = 0;
        }
        float* qs = saferocm_dynamic;
        float* ss = saferocm_dynamic + g.heads_per_pass * g.width;
        saferocm_stage_queries(q, qs, g, b, h0, nh);
        __syncthreads();
        saferocm_scores(kr, nullptr, qs, ss, g.tile, j0, g, nh, j0, j1);
        __syncthreads();
        saferocm_finish_scores(mask, ss, g.tile, j0, g, b, h0, nh, j0, j1);
        __syncthreads();
        const int n = (int)(j1 - j0);
        for (int i = tid; i < nh * n; i += THREADS) {
            const int hl = i / n;
            const int j = i - hl * n;
            scores[(row0 + hl) * t + j0 + j] = ss[hl * g.tile + j];
        }
        const int hl = tid / SUM_LANES;
        if (hl < nh) {
            float mx = -__builtin_inff();
            for (int j = tid % SUM_LANES; j < n; j += SUM_LANES) {
                mx = saferocm_attention_max(mx, ss[hl * g.tile + j]);
            }
            for (int off = SUM_LANES >> 1; off > 0; off >>= 1) {
                mx = saferocm_attention_max(mx, __shfl_down(mx, off, SUM_LANES));
            }
            if (tid % SUM_LANES == 0) {
                stats[(row0 + hl) * g.tiles + c] = mx;
            }
        }
        __syncthreads();
#else
        const T* vr = v + b * g.v[0] + hk * g.v[1];
        const float* rs = stats + g.rows * (g.tiles + nc);
        float* ps = saferocm_dynamic;
        const int n = (int)(j1 - j0);
        for (int i = tid; i < nh * n; i += THREADS) {
            const int hl = i / n;
            const int j = i - hl * n;
            const long long row = row0 + hl;
            const float m = rs[row * 2];
            const float z = rs[row * 2 + 1];
            const bool finite = m - m == 0.0f;
            ps[hl * (int)C + j] =
                finite ? ROUND_W(expf(scores[row * t + j0 + j] - m) / z) : __builtin_nanf("");
        }
        __syncthreads();
        auto emit = [&](int hl, long long col, float acc) {
            partial[((row0 + hl) * nc + c) * g.value_width + col] = acc;
        };
        saferocm_values(vr, ps, C, j0, g, nh, j0, j1, emit);
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const unsigned int done = atomicAdd(&counters[kvr], 1u);
            shared[0] = done == (unsigned int)(g.head_groups * nc - 1) ? 1.0f : 0.0f;
        }
        __syncthreads();
        if (shared[0] != 0.0f) {
            __threadfence();
            /* Four columns per thread at once, so their chunk results are
               loaded together. */
            const long long first = b * g.heads + hk * g.group;
            const long long total = g.group * g.value_width;
            for (long long i0 = tid; i0 < total; i0 += 4 * THREADS) {
                float acc[4];
                const float* pr[4];
                _Pragma("unroll") for (int u = 0; u < 4; ++u) {
                    const long long i = i0 + u * THREADS < total ? i0 + u * THREADS : i0;
                    const long long hl = i / g.value_width;
                    const long long col = i - hl * g.value_width;
                    pr[u] = partial + (first + hl) * nc * g.value_width + col;
                    acc[u] = pr[u][0];
                }
                _Pragma("unroll 4") for (long long cc = 1; cc < nc; ++cc) {
                    _Pragma("unroll") for (int u = 0; u < 4; ++u) {
                        acc[u] = acc[u] + pr[u][cc * g.value_width];
                    }
                }
                _Pragma("unroll") for (int u = 0; u < 4; ++u) {
                    if (i0 + u * THREADS < total) {
                        out[first * g.value_width + i0 + u * THREADS] = STORE(ROUND_W(acc[u]));
                    }
                }
            }
        }
        __syncthreads();
#endif
#endif
    }
#endif
}
"#;

impl AttentionKernel {
    /// The kernel source, instantiated once per process.
    pub fn source(&self) -> Result<&'static KernelSource> {
        check_dtypes(self.dtype, self.work)?;
        if self.phase > PHASES {
            return Err(invalid(format!("no phase {}", self.phase)));
        }
        static TABLE: OnceLock<SourceTable> = OnceLock::new();
        instantiated(
            &TABLE,
            ATTENTION_BODY,
            "saferocm_decode_attention",
            &[
                ("T", TemplateArg::Type(self.dtype)),
                (
                    "WORK_F32",
                    TemplateArg::Int(i64::from(self.work == DType::F32)),
                ),
                ("PHASE", TemplateArg::Int(i64::from(self.phase))),
                ("VEC", TemplateArg::Int(i64::from(self.vector))),
            ],
        )
    }

    /// Every instantiation, for ahead-of-time compilation: each input dtype
    /// with itself and with F32 as the work dtype, in every phase, with
    /// 16-byte and with element loads.
    pub fn catalogue() -> Vec<AttentionKernel> {
        let mut kernels = Vec::new();
        for dtype in ATTENTION_DTYPES {
            let works: &[DType] = if dtype == DType::F32 {
                &[DType::F32]
            } else {
                &[dtype, DType::F32]
            };
            for &work in works {
                for phase in 0..=PHASES {
                    for vector in [false, true] {
                        kernels.push(Self {
                            dtype,
                            work,
                            phase,
                            vector,
                        });
                    }
                }
            }
        }
        kernels
    }
}

fn invalid(reason: String) -> Error {
    Error::InvalidArgument(format!("decode attention: {reason}"))
}

fn check_dtypes(dtype: DType, work: DType) -> Result<()> {
    if !ATTENTION_DTYPES.contains(&dtype) {
        return Err(Error::UnsupportedDType {
            op: "decode attention",
            dtype,
        });
    }
    if work != dtype && work != DType::F32 {
        return Err(invalid(format!(
            "work dtype {work} is neither the input dtype {dtype} nor F32"
        )));
    }
    Ok(())
}

/// The code of a float operand's dtype in the kernel.
fn float_kind(dtype: DType) -> Option<i32> {
    match dtype {
        DType::F32 => Some(2),
        DType::F16 => Some(3),
        DType::BF16 => Some(4),
        _ => None,
    }
}

/// The 16-byte chunks of a row of `width` elements of `size` bytes.
fn row_chunks(width: usize, size: usize) -> usize {
    (width * size).div_ceil(16)
}

/// The summation tree of one query row: the score lanes, the value key
/// lanes and column slots, and the keys per chunk with the chunk count.
/// A function of the shapes and the input dtype only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionTree {
    pub score_lanes: usize,
    pub key_lanes: usize,
    pub column_slots: usize,
    pub chunk: usize,
    pub chunks: usize,
}

impl AttentionTree {
    /// The tree for `keys` keys, key width `width` and value width
    /// `value_width` of an input dtype of `size` bytes.
    pub fn new(keys: usize, width: usize, value_width: usize, size: usize) -> Self {
        let score_lanes = row_chunks(width, size)
            .max(1)
            .next_power_of_two()
            .min(SCORE_LANES);
        let column_slots = row_chunks(value_width, size)
            .max(1)
            .next_power_of_two()
            .min(THREADS as usize);
        let key_lanes = (THREADS as usize / column_slots).clamp(1, 32);
        let chunk = KEY_CHUNK
            * keys
                .div_ceil(KEY_CHUNK * MAX_CHUNKS)
                .clamp(1, MAX_CHUNK_SCALE);
        Self {
            score_lanes,
            key_lanes,
            column_slots,
            chunk,
            chunks: keys.div_ceil(chunk).max(1),
        }
    }
}

impl Array {
    /// Scaled dot-product attention of one query position per sequence,
    /// as a new contiguous `[batch, heads, 1, value_width]` array of the
    /// query dtype.
    ///
    /// `self` holds the queries `[batch, heads, 1, width]`, `keys` and
    /// `values` are `[batch, kv_heads, keys, width]` and `[batch, kv_heads,
    /// keys, value_width]` with `heads` a multiple of `kv_heads` (query
    /// head `h` reads key/value head `h / (heads / kv_heads)`), all of one
    /// dtype (F32, F16 or BF16) and read through any strides, so cache
    /// views are not copied. `keys` may be empty only with sinks.
    ///
    /// Each score is `round_w(scale * acc)` with `acc` the dot product
    /// accumulated in `float` by fused multiply-adds and `round_w` rounding
    /// to `params.work` (kept as `float`); a softcap gives
    /// `round_w(tanh(s * (1 / cap)) * cap)`; a visibility mask or a key
    /// before `first_visible` makes the score `-inf`, and an additive mask
    /// gives `round_w(s + round_w(mask))`. With `m` the row maximum over the
    /// scores and the sink (rounded to the work dtype) and `z` the sum of
    /// `exp(x - m)` over the same logits, each probability is
    /// `round_w(exp(s - m) / z)`, or NaN when `m` is not finite (a row whose
    /// every logit is `-inf`, or a NaN or `+inf` logit). The output is the
    /// product of the probabilities and the values accumulated in `float`,
    /// rounded to the work dtype and then to the query dtype. These are the
    /// rounding points of the score product, softcap, mask, softmax and
    /// value product run as separate operations in the work dtype; the
    /// summation orders are this module's tree, the same on every device
    /// and in every [`AttentionForm`]. Returns the output and selected form.
    pub fn decode_attention(
        &self,
        stream: &Stream,
        keys: &Array,
        values: &Array,
        params: &DecodeAttentionParams<'_>,
    ) -> Result<(Array, AttentionForm)> {
        let dtype = self.dtype;
        check_dtypes(dtype, params.work)?;
        for operand in [self, keys, values] {
            operand.check_device(stream)?;
            if operand.dtype != dtype {
                return Err(Error::DTypeMismatch {
                    op: "decode attention",
                    expected: dtype,
                    found: operand.dtype,
                });
            }
        }
        let (&[batch, heads, rows, width], &[kb, kv_heads, t, kw], &[vb, vh, vt, value_width]) =
            (self.shape(), keys.shape(), values.shape())
        else {
            return Err(invalid(
                "queries, keys and values must have rank four".into(),
            ));
        };
        if rows != 1 {
            return Err(invalid(format!("{rows} query rows per sequence, not one")));
        }
        if kb != batch || vb != batch || vh != kv_heads || vt != t || kw != width {
            return Err(invalid(format!(
                "queries {:?}, keys {:?} and values {:?} do not match",
                self.shape(),
                keys.shape(),
                values.shape()
            )));
        }
        if heads > 0 && (kv_heads == 0 || !heads.is_multiple_of(kv_heads)) {
            return Err(invalid(format!(
                "{heads} query heads over {kv_heads} key/value heads"
            )));
        }
        if !params.scale.is_finite() {
            return Err(invalid("the scale must be finite".into()));
        }
        if let Some(cap) = params.softcap {
            if !cap.is_finite() || cap <= 0.0 {
                return Err(invalid("the softcap must be finite and positive".into()));
            }
        }
        let sink_kind = match params.sinks {
            Some(sinks) => {
                sinks.check_device(stream)?;
                if sinks.shape() != [heads] {
                    return Err(invalid(format!(
                        "sinks {:?} for {heads} heads",
                        sinks.shape()
                    )));
                }
                float_kind(sinks.dtype).ok_or(Error::UnsupportedDType {
                    op: "decode attention sinks",
                    dtype: sinks.dtype,
                })?
            }
            None => 0,
        };
        if t == 0 && sink_kind == 0 && batch * heads > 0 {
            return Err(invalid("no keys and no sinks".into()));
        }
        let (mask_kind, mask_strides) = match params.mask {
            Some(mask) => {
                mask.check_device(stream)?;
                let kind = match mask.dtype {
                    DType::Bool | DType::U8 => 1,
                    other => float_kind(other).ok_or(Error::UnsupportedDType {
                        op: "decode attention mask",
                        dtype: other,
                    })?,
                };
                let full = mask.broadcast_to(&[batch, heads, 1, t])?;
                let s = full.strides();
                (kind, [s[0], s[1], s[3]])
            }
            None => (0, [0; 3]),
        };
        let size = dtype.size();
        let tree = AttentionTree::new(t, width, value_width, size);
        let out = Self::empty_on(stream, dtype, &[batch, heads, 1, value_width])?;
        let query_rows = batch * heads;
        if query_rows == 0 || value_width == 0 {
            let form = select_form(t, width, value_width, size);
            return Ok((out, form));
        }
        let group = heads / kv_heads;
        let nc = tree.chunks;
        let heads_per_pass = group.min(HEADS_PER_PASS);
        let head_groups = group.div_ceil(heads_per_pass);
        let kv_rows = batch * kv_heads;
        // A block of the first split launch takes one batch of its score
        // slots' keys, at most a chunk; scores have no summation across
        // keys, so this tiling is free.
        let (tile, tiles) = decode_tiles(&tree, t);
        let offset = |array: &Array, size: usize| {
            mul(array.layout.offset(), size, "attention operand offset")
        };
        let aligned = |array: &Array| -> Result<bool> {
            let start = array.buffer.device_ptr() + offset(array, size)?;
            let (shape, strides) = (array.shape(), array.strides());
            Ok(start.is_multiple_of(16)
                && (shape[3] <= 1 || strides[3] == 1)
                && (0..3).all(|d| {
                    shape[d] <= 1 || (strides[d].unsigned_abs() as usize * size).is_multiple_of(16)
                }))
        };
        let vector = (width * size).is_multiple_of(16)
            && (value_width * size).is_multiple_of(16)
            && aligned(keys)?
            && aligned(values)?;
        let device = stream.device();
        let load = |phase: u32| -> Result<Function> {
            let kernel = AttentionKernel {
                dtype,
                work: params.work,
                phase,
                vector,
            };
            Ok(device
                .load_kernel(kernel.source()?, &KernelCompiler::global())?
                .0)
        };
        // Whether a launch of `function` with `dynamic` bytes of dynamic
        // shared memory fits the device's shared memory per block.
        let limit = device.info().limits.max_shared_memory_per_block as usize;
        let fits = |function: &Function, dynamic: usize| {
            dynamic.saturating_add(function.static_shared_memory_bytes() as usize) <= limit
        };
        let split = [
            (
                1,
                kv_rows.saturating_mul(head_groups).saturating_mul(tiles),
                width
                    .saturating_add(tile)
                    .saturating_mul(heads_per_pass * 4),
            ),
            (2, query_rows, 0),
            (
                3,
                kv_rows.saturating_mul(head_groups).saturating_mul(nc),
                heads_per_pass * tree.chunk * 4,
            ),
        ];
        // Each split counter observes all (query group, chunk) pairs of
        // one KV head. Keep the loaded functions for submission.
        let mut functions: [Option<Function>; 4] = std::array::from_fn(|_| None);
        let mut form = select_form(t, width, value_width, size);
        if head_groups.saturating_mul(nc) > u32::MAX as usize
            || split
                .iter()
                .any(|&(_, work, dynamic)| work > i64::MAX as usize || dynamic > limit)
        {
            form = AttentionForm::Rows;
        }
        if form == AttentionForm::Split {
            for &(phase, _, dynamic) in &split {
                let function = load(phase)?;
                if !fits(&function, dynamic) {
                    form = AttentionForm::Rows;
                    break;
                }
                functions[phase as usize] = Some(function);
            }
        }
        let local_scores = if form == AttentionForm::Rows {
            let function = load(0)?;
            let local = t <= LOCAL_SCORE_BYTES / 4 && fits(&function, t * 4);
            functions[0] = Some(function);
            local
        } else {
            false
        };
        let sizes = DecodeAttentionScratch::new(
            form,
            local_scores,
            [batch, heads, kv_heads],
            [t, width, value_width],
            size,
        )?;
        let rows_scratch = |values: Option<usize>| {
            values
                .map(|values| Self::empty_on(stream, DType::F32, &[query_rows, values.max(1)]))
                .transpose()
        };
        let (scores, stats, partial) = (
            rows_scratch(sizes.scores)?,
            rows_scratch(sizes.stats)?,
            rows_scratch(sizes.partials)?,
        );
        let counters = sizes
            .counters
            .map(|rows| Self::empty_on(stream, DType::U32, &[rows]))
            .transpose()?;
        let scratch = [&scores, &stats, &partial, &counters];
        crate::profiling::record(|s| {
            s.scratch(
                scratch
                    .iter()
                    .filter_map(|a| a.as_ref())
                    .map(|a| a.buffer.len())
                    .sum(),
            );
        });
        let to_i64 = |value: usize| i64::try_from(value).map_err(|_| Error::Overflow("attention"));
        let to_i32 = |value: usize| i32::try_from(value).map_err(|_| Error::Overflow("attention"));
        let (q, k, v) = (self.strides(), keys.strides(), values.strides());
        let geometry = Geometry {
            rows: to_i64(query_rows)?,
            heads: to_i64(heads)?,
            group: to_i64(group)?,
            keys: to_i64(t)?,
            width: to_i64(width)?,
            value_width: to_i64(value_width)?,
            q: [q[0], q[1], q[3]],
            k: [k[0], k[1], k[2], k[3]],
            v: [v[0], v[1], v[2], v[3]],
            mask: mask_strides,
            sinks: params.sinks.map_or(0, |sinks| sinks.strides()[0]),
            first_visible: to_i64(params.first_visible.min(t))?,
            chunk: to_i64(tree.chunk)?,
            chunks: to_i64(nc)?,
            kv_rows: to_i64(kv_rows)?,
            head_groups: to_i64(head_groups)?,
            tile: to_i64(tile)?,
            tiles: to_i64(tiles)?,
            scale: params.scale,
            cap: params.softcap.unwrap_or(1.0),
            reciprocal_cap: params.softcap.map_or(1.0, f32::recip),
            softcap: i32::from(params.softcap.is_some()),
            mask_kind,
            sink_kind,
            lanes: to_i32(tree.score_lanes)?,
            key_lanes: to_i32(tree.key_lanes)?,
            column_slots: to_i32(tree.column_slots)?,
            heads_per_pass: to_i32(heads_per_pass)?,
            local_scores: i32::from(local_scores),
        };
        let grid_cap = u64::from(blocks_per_multiprocessor(device, 32));
        let launches: &[(u32, usize, usize)] = match form {
            AttentionForm::Rows => &[(0, query_rows, if local_scores { t * 4 } else { 0 })],
            AttentionForm::Split => &split,
        };
        let mut args = KernelArgs::new();
        args.buffer_at(&out.buffer, 0)?
            .input_at(&self.buffer, offset(self, size)?)?
            .input_at(&keys.buffer, offset(keys, size)?)?
            .input_at(&values.buffer, offset(values, size)?)?;
        for scratch in scratch {
            match scratch {
                Some(scratch) => args.buffer_at(&scratch.buffer, 0)?,
                None => args.value(0u64),
            };
        }
        match params.mask {
            Some(mask) => args.input_at(&mask.buffer, offset(mask, mask.dtype.size())?)?,
            None => args.value(0u64),
        };
        match params.sinks {
            Some(sinks) => args.input_at(&sinks.buffer, offset(sinks, sinks.dtype.size())?)?,
            None => args.value(0u64),
        };
        args.value(geometry);
        for &(phase, work_items, shared_bytes) in launches {
            let function = functions[phase as usize]
                .as_ref()
                .expect("selected phase loaded");
            let blocks = (work_items as u64).clamp(1, grid_cap);
            let config = LaunchConfig {
                grid: [blocks as u32, 1, 1],
                block: [THREADS, 1, 1],
                shared_memory_bytes: u32::try_from(shared_bytes)
                    .map_err(|_| Error::Overflow("attention shared memory"))?,
            };
            // SAFETY: the kernel takes (out, q, k, v, scores, stats,
            // partial, counters, mask, sinks, geometry). For query row `r =
            // b * heads + h` it reads the query at `b, h, i` (`i < width`),
            // keys at `b, h / group, j, i` and values at `b, h / group, j,
            // c` (`j < keys`, `c < value_width`) through the operands' own
            // strides, 16 bytes at a time only for complete chunks of a row
            // when `vector` (unit feature strides, 16-byte aligned starts
            // and strides), the mask at `b, h, j` through the strides of
            // its broadcast to `[batch, heads, 1, keys]` and the sinks at
            // `h`: all positions of their layouts, which lie within their
            // buffers (an `Array` invariant). It writes `out[r *
            // value_width + c]` of a fresh contiguous output and the fresh
            // scratch arrays: `scores[r * keys + j]` (rows form without
            // `local_scores`, and split form), `stats` (`rows * chunks`
            // chunk sums in the rows form; `rows * (tiles + chunks + 2)`
            // tile maxima, chunk sums and row statistics in the split
            // form), `partial[(r * chunks + c) * value_width + col]` when
            // there is more than one chunk, and `counters[kv_row]` (split
            // form). Dynamic shared memory holds the staged queries and a
            // tile of scores of a pass (`heads_per_pass * (width + tile)`
            // floats), the local scores (`keys` floats) or the
            // probabilities of a pass (`heads_per_pass * chunk` floats),
            // as reserved here. Blocks have THREADS
            // threads, a multiple of the score and key lanes (powers of
            // two of at most 32) and of SUM_LANES.
            unsafe { function.launch(stream, config, &args)? };
        }
        Ok((out, form))
    }
}

/// The key and value bytes of one row up to which [`AttentionForm::Rows`]
/// runs by default. This is a scheduling threshold only.
pub const ROWS_FORM_BYTES: usize = 256 * 1024;

/// The form [`Array::decode_attention`] runs for `keys` keys of the given
/// widths and an input dtype of `size` bytes: rows for a single chunk or
/// at most [`ROWS_FORM_BYTES`] of keys and values per row. Longer rows use
/// split where its counters and shared memory fit.
pub fn select_form(keys: usize, width: usize, value_width: usize, size: usize) -> AttentionForm {
    let bytes = keys
        .saturating_mul(width.saturating_add(value_width))
        .saturating_mul(size);
    if keys <= KEY_CHUNK || bytes <= ROWS_FORM_BYTES {
        AttentionForm::Rows
    } else {
        AttentionForm::Split
    }
}

/// The most shared memory the rows form takes for a row's scores (one
/// `float` per key); rows with more keys keep them in device memory.
const LOCAL_SCORE_BYTES: usize = 16 * 1024;

/// Keys per block of the split form's first launch and the number of such
/// tiles over `keys` keys.
fn decode_tiles(tree: &AttentionTree, keys: usize) -> (usize, usize) {
    let tile = (BATCH * THREADS as usize / tree.score_lanes).min(KEY_CHUNK);
    (tile, keys.div_ceil(tile).max(1))
}

/// The device scratch [`Array::decode_attention`] allocates: F32 arrays
/// of `query_rows` rows by the given widths (each at least one wide) and
/// U32 counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeAttentionScratch {
    /// `batch * heads`.
    pub query_rows: usize,
    /// One score per key, unless the rows form keeps them in shared memory.
    pub scores: Option<usize>,
    /// Chunk maxima and normalizers.
    pub stats: Option<usize>,
    /// Each chunk's value product.
    pub partials: Option<usize>,
    /// Counters, one per key/value row (split form).
    pub counters: Option<usize>,
}

impl DecodeAttentionScratch {
    /// The scratch of `form` for `[batch, heads, kv_heads]` heads over
    /// `[keys, width, value_width]` of an input dtype of `size` bytes;
    /// `local_scores` is whether the rows form keeps a row's scores in
    /// shared memory, which [`Array::decode_attention`] decides from the
    /// device's limits.
    pub fn new(
        form: AttentionForm,
        local_scores: bool,
        [batch, heads, kv_heads]: [usize; 3],
        [keys, width, value_width]: [usize; 3],
        size: usize,
    ) -> Result<Self> {
        let tree = AttentionTree::new(keys, width, value_width, size);
        let nc = tree.chunks;
        let query_rows = mul(batch, heads, "attention query rows")?;
        let partials = mul(nc, value_width, "attention partials")?;
        Ok(match form {
            AttentionForm::Rows => Self {
                query_rows,
                scores: (!local_scores).then_some(keys),
                stats: (nc > LOCAL_CHUNKS).then_some(nc),
                partials: (nc > 1).then_some(partials),
                counters: None,
            },
            AttentionForm::Split => Self {
                query_rows,
                scores: Some(keys),
                stats: Some(decode_tiles(&tree, keys).1 + nc + 2),
                partials: Some(partials),
                counters: Some(mul(batch, kv_heads, "attention counters")?),
            },
        })
    }

    /// Bytes of all scratch arrays.
    pub fn bytes(&self) -> usize {
        [self.scores, self.stats, self.partials]
            .into_iter()
            .flatten()
            .map(|values| self.query_rows.saturating_mul(values.max(1)))
            .chain(self.counters)
            .fold(0usize, |total, elements| {
                total.saturating_add(elements.saturating_mul(4))
            })
    }
}

/// How [`Array::prompt_attention`] tiles its query rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptAttentionTiling {
    /// Shared bytes of one staged query row: widened to F32, padded by
    /// four floats.
    pub query_row: usize,
    /// Query heads of one key/value head per tile.
    pub tile_heads: usize,
    /// Positions per tile.
    pub tile_positions: usize,
    /// `tile_heads * tile_positions`.
    pub tile_rows: usize,
    /// Tiles over a key/value head's query heads.
    pub head_tiles: usize,
    /// Tiles over the positions.
    pub position_tiles: usize,
    /// All tiles; a launch runs at most this many blocks.
    pub items: usize,
}

impl PromptAttentionTiling {
    /// The tiling for `[batch, heads, kv_heads, rows]` queries of key width
    /// `width` and an input dtype of `size` bytes.
    pub fn new([batch, heads, kv_heads, rows]: [usize; 4], width: usize, size: usize) -> Self {
        let group = heads / kv_heads.max(1);
        let chunk = 16 / size;
        let query_row = (width.div_ceil(chunk) * chunk + 4) * 4;
        let tile_heads = group.clamp(1, PROMPT_ROWS);
        // At most PROMPT_SHARED_QUERIES of staged queries per tile.
        let tile_positions = (PROMPT_ROWS / tile_heads)
            .min((PROMPT_SHARED_QUERIES / (query_row * tile_heads)).max(1))
            .min(rows)
            .max(1);
        let head_tiles = group.div_ceil(tile_heads);
        let position_tiles = rows.div_ceil(tile_positions);
        Self {
            query_row,
            tile_heads,
            tile_positions,
            tile_rows: tile_heads * tile_positions,
            head_tiles,
            position_tiles,
            items: batch
                .saturating_mul(kv_heads)
                .saturating_mul(head_tiles)
                .saturating_mul(position_tiles),
        }
    }

    /// Rows of the F32 score scratch, one per query row of each of `blocks`
    /// blocks (at most [`Self::items`]); each row holds one score per key.
    pub fn scratch_rows(&self, blocks: usize) -> usize {
        blocks.min(self.items).saturating_mul(self.tile_rows)
    }
}

/// Bytes of dynamic shared memory a block of [`Array::prompt_attention`]
/// uses at most.
const PROMPT_SHARED_BYTES: usize = 60 * 1024;

/// Bytes of [`PROMPT_SHARED_BYTES`] at most for a block's staged queries.
const PROMPT_SHARED_QUERIES: usize = 16 * 1024;

/// Keys whose scores one thread of [`Array::prompt_attention`] computes
/// together (`KEYS` in the kernel).
const KEYS_PER_THREAD: usize = 4;

/// Query rows a block of [`Array::prompt_attention`] takes together (the
/// query heads of one key/value head at one or more positions), so they
/// share each key and value load.
pub const PROMPT_ROWS: usize = 16;

/// Scores and adjustments of one prompt attention.
#[derive(Clone, Copy, Debug)]
pub struct PromptAttentionParams<'a> {
    /// Multiplier of the query-key products.
    pub scale: f32,
    /// `cap * tanh(score / cap)` when set; finite and positive.
    pub softcap: Option<f32>,
    /// Keys a query row sees, ending at its own position; all earlier keys
    /// when unset.
    pub window: Option<usize>,
    /// One F32, F16 or BF16 logit per query head that takes part in the
    /// softmax and is then dropped.
    pub sinks: Option<&'a Array>,
    /// The dtype scores and probabilities are rounded to: the input dtype,
    /// or F32 to keep them in `float`.
    pub work: DType,
}

/// The prompt attention kernel for one input dtype and work dtype, with
/// 16-byte key and value loads (`vector`) or element loads through any
/// strides.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PromptAttentionKernel {
    pub dtype: DType,
    pub work: DType,
    pub vector: bool,
    /// Whether the value products stage each key chunk in shared memory
    /// (every row's chunks hold [`KEY_CHUNK`] keys and a staged chunk
    /// fits) or read the values from device memory.
    pub staged: bool,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct PromptGeometry {
    heads: i64,
    kv_heads: i64,
    group: i64,
    /// Query rows per sequence and keys per sequence.
    rows: i64,
    keys: i64,
    width: i64,
    value_width: i64,
    /// Strides of the queries, keys and values `[batch, head, row, feature]`.
    q: [i64; 4],
    k: [i64; 4],
    v: [i64; 4],
    sinks: i64,
    /// Keys a row sees ending at its own position, or 0 for all.
    window: i64,
    /// Head tiles per key/value head, query row tiles, and work items
    /// (`batch * kv_heads * head tiles * row tiles`).
    head_tiles: i64,
    position_tiles: i64,
    items: i64,
    max_chunks: i64,
    max_chunk_scale: i64,
    scale: f32,
    cap: f32,
    reciprocal_cap: f32,
    softcap: i32,
    sink_kind: i32,
    /// Score lanes and value key lanes, with their base-two logarithms.
    lanes: i32,
    lane_bits: i32,
    key_lanes: i32,
    key_lane_bits: i32,
    /// Query heads and query rows of one tile.
    tile_heads: i32,
    tile_positions: i32,
    /// Keys staged in shared memory per block of scores.
    key_block: i32,
}

impl KernelValue for PromptGeometry {}

/// A block takes a tile of query rows of sequence `b`: up to
/// [`PROMPT_ROWS`] query heads of one key/value head at one or more
/// consecutive query rows, so they share every staged key and value. Query
/// row `i` sees the keys `0 <= j < t` with `t = keys - rows + i + 1`, those
/// before `t - window` hidden, and every step is the decode kernel's for a
/// single query over those `t` keys with that first visible key: the same
/// score lanes and merge, rounding points, key chunks of `t`, chunk
/// normalizers in 32 lanes summed in ascending chunk order, value key lanes
/// and merge per chunk, chunk products summed in ascending chunk order and
/// rounded once. Only who computes each partial sum differs: a thread
/// folds all lanes of its scores and value columns itself, merging them in
/// registers in the decode kernel's tree (see `merge_steps`).
const PROMPT_BODY: &str = r#"
#pragma clang fp contract(off)
__device__ inline float saferocm_float(float v) {
    __asm__ volatile("" : "+v"(v));
    return v;
}
#if WORK_F32
#define ROUND_W(v) (v)
#else
#define ROUND_W(v) T_TO_F32(T_FROM_F32(saferocm_float(v)))
#endif
#define LOAD(x) T_TO_F32(x)
#define STORE(v) T_FROM_F32(saferocm_float(v))
#define CHUNK (16 / (int)sizeof(T))
#define SUM_LANES 32
/* Threads per row of the row maxima. */
#define MAX_LANES 16
/* Keys whose scores one thread computes together. */
#define KEYS 4
/* Probabilities of one staged key chunk per row, padded against bank
   conflicts. */
#define PROB_PITCH (KEY_CHUNK + 1)
typedef unsigned int saferocm_u4 __attribute__((ext_vector_type(4)));
struct saferocm_raw {
    T t[CHUNK];
};
struct saferocm_prompt_attention {
    long long heads;
    long long kv_heads;
    long long group;
    long long rows;
    long long keys;
    long long width;
    long long value_width;
    long long q[4];
    long long k[4];
    long long v[4];
    long long sinks;
    long long window;
    long long head_tiles;
    long long position_tiles;
    long long items;
    long long max_chunks;
    long long max_chunk_scale;
    float scale;
    float cap;
    float reciprocal_cap;
    int softcap;
    int sink_kind;
    int lanes;
    int lane_bits;
    int key_lanes;
    int key_lane_bits;
    int tile_heads;
    int tile_positions;
    int key_block;
};
__device__ inline float saferocm_load_kind(const unsigned char* p, long long i, int kind) {
    if (kind == 2) {
        return ((const float*)p)[i];
    } else if (kind == 3) {
        return saferocm_f16_to_f32(((const _Float16*)p)[i]);
    }
    return saferocm_bf16_to_f32(((const saferocm_bf16*)p)[i]);
}
__device__ inline float saferocm_attention_max(float a, float b) {
    return (a != a || b > a) ? b : a;
}
__device__ inline float saferocm_block_max(float v, float* shared) {
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        v = saferocm_attention_max(v, __shfl_down(v, off, warpSize));
    }
    if (threadIdx.x % warpSize == 0) {
        shared[threadIdx.x / warpSize] = v;
    }
    __syncthreads();
    float m = shared[0];
    for (int w = 1; w < (int)(blockDim.x / warpSize); ++w) {
        m = saferocm_attention_max(m, shared[w]);
    }
    __syncthreads();
    return m;
}
/* `count` elements from `p` with stride `stride`, the rest zero. */
__device__ inline saferocm_raw saferocm_scalar_load(const T* p, long long stride, int count)
{
    saferocm_raw r;
    _Pragma("unroll") for (int i = 0; i < CHUNK; ++i) {
        r.t[i] = i < count ? p[i * stride] : (T)0;
    }
    return r;
}
__device__ inline saferocm_raw saferocm_chunk(const T* p, long long stride, int count)
{
#if VEC
    if (count == CHUNK) {
        return __builtin_bit_cast(saferocm_raw, *(const saferocm_u4*)(p));
    }
#endif
    return saferocm_scalar_load(p, stride, count);
}
__device__ inline saferocm_raw saferocm_shared_chunk(const T* p)
{
    return __builtin_bit_cast(saferocm_raw, *(const saferocm_u4*)(p));
}
__device__ inline void saferocm_store_chunk(T* p, saferocm_raw value)
{
    *(saferocm_u4*)(p) = __builtin_bit_cast(saferocm_u4, value);
}
/* The lane taken at step `idx` of a pairwise merge of `1 << bits` lanes:
   `idx` with its `bits` low bits reversed. */
__device__ inline int saferocm_reversed(int idx, int bits) {
    return bits == 0 ? 0 : (int)(__builtin_bitreverse32((unsigned)idx) >> (32 - bits));
}
/* The decode kernel's keys per chunk for a row of `t` keys. */
__device__ inline long long saferocm_key_chunk(const saferocm_prompt_attention& g, long long t) {
    long long scale_up = (t + KEY_CHUNK * g.max_chunks - 1) / (KEY_CHUNK * g.max_chunks);
    scale_up = scale_up < 1 ? 1 : (scale_up > g.max_chunk_scale ? g.max_chunk_scale : scale_up);
    return KEY_CHUNK * scale_up;
}
extern "C" __global__ void __launch_bounds__(256) ENTRY(
    T* out, const T* q, const T* k, const T* v, float* scratch, const unsigned char* sinks,
    saferocm_prompt_attention g)
{
    extern __shared__ __attribute__((aligned(16))) float saferocm_shared[];
    __shared__ float shared[64];
    __shared__ float row_max[MAX_ROWS];
    __shared__ float row_sum[MAX_ROWS];
    __shared__ float row_sink[MAX_ROWS];
    const int tid = threadIdx.x;
    const int threads = blockDim.x;
    const int heads_per_tile = g.tile_heads;
    const int tile_rows = g.tile_heads * g.tile_positions;
    const int wchunks = (int)((g.width + CHUNK - 1) / CHUNK);
    const int vchunks = (int)((g.value_width + CHUNK - 1) / CHUNK);
    /* Threads copying a row of `chunks` 16-byte chunks into shared memory:
       `chunks` (or all) neighbouring threads per row, several rows at once. */
    const int stage_chunks = wchunks < threads ? wchunks : threads;
    const int stage_chunk = tid % stage_chunks;
    const int stage_keys = threads / stage_chunks;
    const int stage_key = tid / stage_chunks;
    const int value_chunks = vchunks < threads ? vchunks : threads;
    const int value_chunk = tid % value_chunks;
    const int value_keys = threads / value_chunks;
    const int value_key = tid / value_chunks;
    /* Shared memory: the tile's query rows, then either a block of keys
       or a key chunk of values and the tile's probabilities for it. Rows
       are padded by one chunk against bank conflicts. */
    const int qpitch = wchunks * CHUNK + 4;
    const int vpitch = (vchunks + 1) * CHUNK;
    float* qs = saferocm_shared;
    float* ks = qs + tile_rows * qpitch;
    T* vs = (T*)ks;
    float* ps = (float*)(vs + KEY_CHUNK * vpitch);
    float* rows_scratch = scratch + (long long)blockIdx.x * tile_rows * g.keys;
    for (long long item = blockIdx.x; item < g.items; item += gridDim.x) {
        long long rest = item;
        const long long ptile = rest % g.position_tiles;
        rest /= g.position_tiles;
        const long long htile = rest % g.head_tiles;
        rest /= g.head_tiles;
        const long long hk = rest % g.kv_heads;
        const long long b = rest / g.kv_heads;
        const long long i0 = ptile * g.tile_positions;
        const int positions = g.rows - i0 < g.tile_positions ? (int)(g.rows - i0) : g.tile_positions;
        const long long h0 = hk * g.group + htile * heads_per_tile;
        const int hcount = g.group - htile * heads_per_tile < heads_per_tile
            ? (int)(g.group - htile * heads_per_tile) : heads_per_tile;
        const int rows = positions * heads_per_tile;
        /* Row `r` is head `h0 + r % heads_per_tile` at query row `i0 + r /
           heads_per_tile`; it sees `t0 + r / heads_per_tile` keys. */
        const long long t0 = g.keys - g.rows + i0 + 1;
        const long long tmax = t0 + positions - 1;
        const T* kb = k + b * g.k[0] + hk * g.k[1];
        const T* vb = v + b * g.v[0] + hk * g.v[1];
        __syncthreads();
        for (long long e = tid; e < (long long)rows * qpitch; e += threads) {
            const int r = (int)(e / qpitch);
            const long long f = e - r * qpitch;
            const int hh = r % heads_per_tile;
            const long long head = h0 + (hh < hcount ? hh : 0);
            const long long i = i0 + r / heads_per_tile;
            qs[e] = f < g.width ? LOAD(q[b * g.q[0] + head * g.q[1] + i * g.q[2] + f * g.q[3]]) : 0.0f;
        }
        /* Scores of blocks of `key_block` keys: a thread takes one row and
           KEYS keys; each score folds lane `l`'s chunks `l, l + lanes,
           ...` (features ascending, fused multiply-adds from -0) and merges
           the lanes pairwise. */
        {
            const int r = tid % tile_rows;
            const int kg = tid / tile_rows;
            const bool active = r < rows && kg < g.key_block / KEYS;
            const long long t = t0 + r / heads_per_tile;
            const long long first = g.window > 0 && t > g.window ? t - g.window : 0;
            const float* qr = qs + r * qpitch;
            float* sr = rows_scratch + (long long)r * g.keys;
            for (long long block = 0; block < tmax; block += g.key_block) {
                __syncthreads();
                for (int key = stage_key; key < g.key_block; key += stage_keys) {
                    const long long j = block + key;
                    for (int c = stage_chunk; c < wchunks; c += stage_chunks) {
                        const int f0 = c * CHUNK;
                        const int valid = g.width - f0 < CHUNK ? (int)(g.width - f0) : CHUNK;
                        saferocm_raw chunk = saferocm_scalar_load(kb, 0, 0);
                        if (j < tmax) {
                            chunk = saferocm_chunk(kb + j * g.k[2] + f0 * g.k[3], g.k[3], valid);
                        }
                        float* to = ks + key * qpitch + f0;
                        _Pragma("unroll") for (int e = 0; e < CHUNK; ++e) {
                            to[e] = LOAD(chunk.t[e]);
                        }
                    }
                }
                __syncthreads();
                if (active && block + kg * KEYS < t) {
                    const float* kr = ks + kg * KEYS * qpitch;
                    float stack[6][KEYS];
#define SAFEROCM_LEAF(IDX)                                                              \
    float acc[KEYS];                                                                    \
    _Pragma("unroll") for (int u = 0; u < KEYS; ++u) {                                  \
        acc[u] = -0.0f;                                                                 \
    }                                                                                   \
    for (long long c = saferocm_reversed(IDX, g.lane_bits); c < wchunks; c += g.lanes) { \
        const long long f0 = c * CHUNK;                                                 \
        const int valid = g.width - f0 < CHUNK ? (int)(g.width - f0) : CHUNK;           \
        const float* qc = qr + f0;                                                      \
        if (valid == CHUNK) {                                                           \
            _Pragma("unroll") for (int u = 0; u < KEYS; ++u) {                          \
                const float* kc = kr + u * qpitch + f0;                                 \
                _Pragma("unroll") for (int e = 0; e < CHUNK; ++e) {                     \
                    acc[u] = fmaf(qc[e], kc[e], acc[u]);                                \
                }                                                                       \
            }                                                                           \
        } else {                                                                        \
            _Pragma("unroll") for (int u = 0; u < KEYS; ++u) {                          \
                const float* kc = kr + u * qpitch + f0;                                 \
                _Pragma("unroll") for (int e = 0; e < CHUNK; ++e) {                     \
                    if (e < valid) {                                                    \
                        acc[u] = fmaf(qc[e], kc[e], acc[u]);                            \
                    }                                                                   \
                }                                                                       \
            }                                                                           \
        }                                                                               \
    }
/*SCORE_STEPS*/
#undef SAFEROCM_LEAF
                    _Pragma("unroll") for (int u = 0; u < KEYS; ++u) {
                        const long long j = block + kg * KEYS + u;
                        if (j < t) {
                            float s = ROUND_W(g.scale * stack[0][u]);
                            if (g.softcap) {
                                s = ROUND_W(tanhf(s * g.reciprocal_cap) * g.cap);
                            }
                            if (j < first) {
                                s = -__builtin_inff();
                            }
                            sr[j] = s;
                        }
                    }
                }
            }
        }
        __syncthreads();
        const long long logits_extra = g.sink_kind != 0 ? 1 : 0;
        /* Row maxima (exact, so in any order): MAX_LANES neighbouring
           threads per row. */
        for (int base = 0; base < rows; base += threads / MAX_LANES) {
            const int r = base + tid / MAX_LANES;
            const int lane = tid % MAX_LANES;
            float m = -__builtin_inff();
            float sink = 0.0f;
            if (r < rows) {
                const int hh = r % heads_per_tile;
                const long long head = h0 + (hh < hcount ? hh : 0);
                sink = g.sink_kind != 0
                    ? ROUND_W(saferocm_load_kind(sinks, head * g.sinks, g.sink_kind)) : 0.0f;
                const long long t = t0 + r / heads_per_tile;
                const float* sr = rows_scratch + (long long)r * g.keys;
                for (long long j = lane; j < t + logits_extra; j += MAX_LANES) {
                    m = saferocm_attention_max(m, j < t ? sr[j] : sink);
                }
            }
            for (int off = MAX_LANES >> 1; off > 0; off >>= 1) {
                m = saferocm_attention_max(m, __shfl_down(m, off, MAX_LANES));
            }
            if (r < rows && lane == 0) {
                row_max[r] = m;
                row_sink[r] = sink;
            }
        }
        __syncthreads();
        /* Chunk normalizers in 32 lanes per row, summed in ascending chunk
           order; the sink is the last logit of the last chunk. */
        for (int base = 0; base < rows; base += threads / SUM_LANES) {
            const int r = base + tid / SUM_LANES;
            const int p = tid % SUM_LANES;
            if (r < rows) {
                const long long t = t0 + r / heads_per_tile;
                const long long chunk = saferocm_key_chunk(g, t);
                long long splits = (t + chunk - 1) / chunk;
                splits = splits < 1 ? 1 : splits;
                const float* sr = rows_scratch + (long long)r * g.keys;
                const float m = row_max[r];
                const float sk = row_sink[r];
                float total = 0.0f;
                for (long long s = 0; s < splits; ++s) {
                    const long long j0 = s * chunk;
                    const long long j1 = j0 + chunk < t ? j0 + chunk : t;
                    const long long end = s == splits - 1 && g.sink_kind != 0 ? t + 1 : j1;
                    float sum = 0.0f;
                    for (long long j = j0 + p; j < end; j += SUM_LANES) {
                        sum = sum + expf((j < t ? sr[j] : sk) - m);
                    }
                    for (int off = SUM_LANES >> 1; off > 0; off >>= 1) {
                        sum = sum + __shfl_down(sum, off, SUM_LANES);
                    }
                    total = s == 0 ? sum : total + sum;
                }
                if (p == 0) {
                    row_sum[r] = total;
                }
            }
        }
        __syncthreads();
        for (int r = 0; r < rows; ++r) {
            const long long t = t0 + r / heads_per_tile;
            float* sr = rows_scratch + (long long)r * g.keys;
            const float m = row_max[r];
            const float sum = row_sum[r];
            const bool finite = m - m == 0.0f;
            for (long long j = tid; j < t; j += threads) {
                sr[j] = finite ? ROUND_W(expf(sr[j] - m) / sum) : __builtin_nanf("");
            }
        }
        /* Value products: a thread takes one row and one 16-byte column
           chunk; per key chunk, key lane `w` folds keys `j0 + w, j0 + w +
           key_lanes, ...` and the lanes merge pairwise; the chunk products
           are added in ascending chunk order. */
        const long long dv = g.value_width;
#if STAGED
        {
            /* Every row of the tile has chunks of KEY_CHUNK keys: stage each
               chunk's values and probabilities, one (row, column chunk) per
               thread. */
            const int r = tid % tile_rows;
            const long long cc = tid / tile_rows;
            const bool active = r < rows && cc < vchunks;
            const int p = r / heads_per_tile;
            const int hh = r % heads_per_tile;
            const long long t = t0 + p;
            const int valid = dv - cc * CHUNK < CHUNK ? (int)(dv - cc * CHUNK) : CHUNK;
            const float* pr = ps + r * PROB_PITCH;
            float total[CHUNK];
            for (long long j0 = 0; j0 < tmax; j0 += KEY_CHUNK) {
                const long long span = tmax - j0 < KEY_CHUNK ? tmax - j0 : KEY_CHUNK;
                __syncthreads();
                for (int key = value_key; key < span; key += value_keys) {
                    for (int c = value_chunk; c < vchunks; c += value_chunks) {
                        const int count = dv - c * CHUNK < CHUNK ? (int)(dv - c * CHUNK) : CHUNK;
                        saferocm_store_chunk(
                            vs + key * vpitch + c * CHUNK,
                            saferocm_chunk(vb + (j0 + key) * g.v[2] + (long long)c * CHUNK * g.v[3],
                                           g.v[3], count));
                    }
                }
                for (int e = tid; e < rows * KEY_CHUNK; e += threads) {
                    const int row = e / KEY_CHUNK;
                    const int key = e % KEY_CHUNK;
                    if (j0 + key < t0 + row / heads_per_tile) {
                        ps[row * PROB_PITCH + key] = rows_scratch[(long long)row * g.keys + j0 + key];
                    }
                }
                __syncthreads();
                if (active && j0 < t) {
                    const long long j1 = j0 + KEY_CHUNK < t ? j0 + KEY_CHUNK : t;
                    const T* vc = vs + cc * CHUNK;
                    float stack[6][CHUNK];
#define SAFEROCM_LEAF(IDX)                                                              \
    float acc[CHUNK];                                                                   \
    _Pragma("unroll") for (int e = 0; e < CHUNK; ++e) {                                 \
        acc[e] = -0.0f;                                                                 \
    }                                                                                   \
    if (valid == CHUNK) {                                                               \
        for (long long j = j0 + saferocm_reversed(IDX, g.key_lane_bits); j < j1; j += g.key_lanes) { \
            const float pj = pr[j - j0];                                                \
            const saferocm_raw vv = saferocm_shared_chunk(vc + (j - j0) * vpitch);      \
            _Pragma("unroll") for (int e = 0; e < CHUNK; ++e) {                         \
                acc[e] = fmaf(pj, LOAD(vv.t[e]), acc[e]);                               \
            }                                                                           \
        }                                                                               \
    } else {                                                                            \
        for (long long j = j0 + saferocm_reversed(IDX, g.key_lane_bits); j < j1; j += g.key_lanes) { \
            const float pj = pr[j - j0];                                                \
            const saferocm_raw vv = saferocm_shared_chunk(vc + (j - j0) * vpitch);      \
            _Pragma("unroll") for (int e = 0; e < CHUNK; ++e) {                         \
                if (e < valid) {                                                        \
                    acc[e] = fmaf(pj, LOAD(vv.t[e]), acc[e]);                           \
                }                                                                       \
            }                                                                           \
        }                                                                               \
    }
/*VALUE_STEPS*/
#undef SAFEROCM_LEAF
                    _Pragma("unroll") for (int e = 0; e < CHUNK; ++e) {
                        total[e] = j0 == 0 ? stack[0][e] : total[e] + stack[0][e];
                    }
                }
            }
            if (active && hh < hcount) {
                T* o = out + ((b * g.heads + h0 + hh) * g.rows + i0 + p) * dv + cc * CHUNK;
                _Pragma("unroll") for (int e = 0; e < CHUNK; ++e) {
                    if (e < valid) {
                        o[e] = STORE(ROUND_W(total[e]));
                    }
                }
            }
        }
#else
        __syncthreads();
        for (long long pair = tid; pair < (long long)rows * vchunks; pair += threads) {
            const int r = (int)(pair % rows);
            const long long cc = pair / rows;
            const int p = r / heads_per_tile;
            const int hh = r % heads_per_tile;
            const long long t = t0 + p;
            const long long chunk = saferocm_key_chunk(g, t);
            long long splits = (t + chunk - 1) / chunk;
            splits = splits < 1 ? 1 : splits;
            const float* sr = rows_scratch + (long long)r * g.keys;
            const int valid = dv - cc * CHUNK < CHUNK ? (int)(dv - cc * CHUNK) : CHUNK;
            const T* vc = vb + cc * CHUNK * g.v[3];
            float total[CHUNK];
            for (long long s = 0; s < splits; ++s) {
                const long long j0 = s * chunk;
                const long long j1 = j0 + chunk < t ? j0 + chunk : t;
                float stack[6][CHUNK];
#define SAFEROCM_LEAF(IDX)                                                              \
    float acc[CHUNK];                                                                   \
    _Pragma("unroll") for (int e = 0; e < CHUNK; ++e) {                                 \
        acc[e] = -0.0f;                                                                 \
    }                                                                                   \
    for (long long j = j0 + saferocm_reversed(IDX, g.key_lane_bits); j < j1; j += g.key_lanes) { \
        const float pj = sr[j];                                                         \
        const saferocm_raw vv = saferocm_chunk(vc + j * g.v[2], g.v[3], valid);         \
        _Pragma("unroll") for (int e = 0; e < CHUNK; ++e) {                             \
            if (e < valid) {                                                            \
                acc[e] = fmaf(pj, LOAD(vv.t[e]), acc[e]);                               \
            }                                                                           \
        }                                                                               \
    }
/*VALUE_STEPS*/
#undef SAFEROCM_LEAF
                _Pragma("unroll") for (int e = 0; e < CHUNK; ++e) {
                    total[e] = s == 0 ? stack[0][e] : total[e] + stack[0][e];
                }
            }
            if (hh < hcount) {
                T* o = out + ((b * g.heads + h0 + hh) * g.rows + i0 + p) * dv + cc * CHUNK;
                _Pragma("unroll") for (int e = 0; e < CHUNK; ++e) {
                    if (e < valid) {
                        o[e] = STORE(ROUND_W(total[e]));
                    }
                }
            }
        }
#endif
    }
}
"#;

impl PromptAttentionKernel {
    /// The kernel source, instantiated once per process.
    pub fn source(&self) -> Result<&'static KernelSource> {
        check_dtypes(self.dtype, self.work)?;
        static TABLE: OnceLock<SourceTable> = OnceLock::new();
        static TEXT: OnceLock<String> = OnceLock::new();
        let text = TEXT.get_or_init(|| {
            PROMPT_BODY
                .replace("/*SCORE_STEPS*/", &merge_steps("g.lanes", "KEYS", "float"))
                .replace(
                    "/*VALUE_STEPS*/",
                    &merge_steps("g.key_lanes", "CHUNK", "float"),
                )
        });
        instantiated(
            &TABLE,
            text,
            "saferocm_prompt_attention",
            &[
                ("T", TemplateArg::Type(self.dtype)),
                (
                    "WORK_F32",
                    TemplateArg::Int(i64::from(self.work == DType::F32)),
                ),
                ("VEC", TemplateArg::Int(i64::from(self.vector))),
                ("STAGED", TemplateArg::Int(i64::from(self.staged))),
                ("KEY_CHUNK", TemplateArg::Int(KEY_CHUNK as i64)),
                ("MAX_ROWS", TemplateArg::Int(PROMPT_ROWS as i64)),
            ],
        )
    }

    /// Every instantiation, for ahead-of-time compilation: each input dtype
    /// with itself and with F32 as the work dtype, with 16-byte and with
    /// element loads, with staged and with unstaged value products.
    pub fn catalogue() -> Vec<PromptAttentionKernel> {
        let mut kernels = Vec::new();
        for dtype in ATTENTION_DTYPES {
            let works: &[DType] = if dtype == DType::F32 {
                &[DType::F32]
            } else {
                &[dtype, DType::F32]
            };
            for &work in works {
                for vector in [false, true] {
                    for staged in [false, true] {
                        kernels.push(Self {
                            dtype,
                            work,
                            vector,
                            staged,
                        });
                    }
                }
            }
        }
        kernels
    }
}

impl Array {
    /// Causal attention of the last `rows` positions of each sequence,
    /// as a new contiguous `[batch, heads, rows, value_width]` array of the
    /// query dtype, in one launch: query row `i` sees the keys `0 <= j <
    /// t` with `t = keys - rows + i + 1` (its own position and every
    /// earlier one), and with a `window` only the last `window` of them.
    ///
    /// Each row has the bits [`Array::decode_attention`] gives that query
    /// alone over its `t` keys (`keys` and `values` narrowed to `t`), with
    /// `first_visible = t - window` (0 without a window), no mask and the
    /// same scale, softcap, sinks and work dtype: the same score lanes and
    /// merge, rounding points, key chunks of `t` keys, normalizers, value
    /// key lanes and chunk sums. So a row's bits depend neither on how
    /// many rows share the call nor on whether its position is computed in
    /// a prompt or as a one-token step.
    ///
    /// `self` holds the queries `[batch, heads, rows, width]`, `keys` and
    /// `values` are `[batch, kv_heads, keys, width]` and `[batch, kv_heads,
    /// keys, value_width]` with `rows <= keys` and `heads` a multiple of
    /// `kv_heads`, all of one dtype (F32, F16 or BF16), read through any
    /// strides.
    pub fn prompt_attention(
        &self,
        stream: &Stream,
        keys: &Array,
        values: &Array,
        params: &PromptAttentionParams<'_>,
    ) -> Result<Array> {
        let dtype = self.dtype;
        check_dtypes(dtype, params.work)?;
        for operand in [self, keys, values] {
            operand.check_device(stream)?;
            if operand.dtype != dtype {
                return Err(Error::DTypeMismatch {
                    op: "prompt attention",
                    expected: dtype,
                    found: operand.dtype,
                });
            }
        }
        let (&[batch, heads, rows, width], &[kb, kv_heads, t, kw], &[vb, vh, vt, value_width]) =
            (self.shape(), keys.shape(), values.shape())
        else {
            return Err(invalid(
                "queries, keys and values must have rank four".into(),
            ));
        };
        if kb != batch || vb != batch || vh != kv_heads || vt != t || kw != width {
            return Err(invalid(format!(
                "queries {:?}, keys {:?} and values {:?} do not match",
                self.shape(),
                keys.shape(),
                values.shape()
            )));
        }
        if rows > t {
            return Err(invalid(format!("{rows} query rows over {t} keys")));
        }
        if heads > 0 && (kv_heads == 0 || !heads.is_multiple_of(kv_heads)) {
            return Err(invalid(format!(
                "{heads} query heads over {kv_heads} key/value heads"
            )));
        }
        if !params.scale.is_finite() {
            return Err(invalid("the scale must be finite".into()));
        }
        if let Some(cap) = params.softcap {
            if !cap.is_finite() || cap <= 0.0 {
                return Err(invalid("the softcap must be finite and positive".into()));
            }
        }
        if params.window == Some(0) {
            return Err(invalid("a window must hold at least one key".into()));
        }
        let sink_kind = match params.sinks {
            Some(sinks) => {
                sinks.check_device(stream)?;
                if sinks.shape() != [heads] {
                    return Err(invalid(format!(
                        "sinks {:?} for {heads} heads",
                        sinks.shape()
                    )));
                }
                float_kind(sinks.dtype).ok_or(Error::UnsupportedDType {
                    op: "prompt attention sinks",
                    dtype: sinks.dtype,
                })?
            }
            None => 0,
        };
        let out = Self::empty_on(stream, dtype, &[batch, heads, rows, value_width])?;
        if batch * heads * rows == 0 || value_width == 0 {
            return Ok(out);
        }
        let device = stream.device();
        let group = heads / kv_heads;
        let size = dtype.size();
        let chunk = 16 / size;
        let tiling = PromptAttentionTiling::new([batch, heads, kv_heads, rows], width, size);
        let PromptAttentionTiling {
            query_row,
            tile_heads,
            tile_positions,
            tile_rows,
            head_tiles,
            position_tiles,
            items,
        } = tiling;
        let value_row = (value_width.div_ceil(chunk) + 1) * 16;
        let query_bytes = tile_rows * query_row;
        let budget = PROMPT_SHARED_BYTES
            .checked_sub(query_bytes)
            .filter(|&rest| rest >= KEYS_PER_THREAD * query_row)
            .ok_or_else(|| invalid(format!("key width {width} too large")))?;
        let key_block = (budget / query_row / KEYS_PER_THREAD * KEYS_PER_THREAD)
            .min(KEYS_PER_THREAD * (THREADS as usize / tile_rows))
            .max(KEYS_PER_THREAD);
        let value_bytes = KEY_CHUNK * value_row + tile_rows * (KEY_CHUNK + 1) * 4;
        let stage_values = t <= KEY_CHUNK * MAX_CHUNKS
            && tile_rows * value_width.div_ceil(chunk) <= THREADS as usize
            && value_bytes <= budget;
        let shared_bytes =
            query_bytes + (key_block * query_row).max(if stage_values { value_bytes } else { 0 });
        let blocks = (items as u64).min(u64::from(blocks_per_multiprocessor(device, 8)));
        // The tree of the longest row; score and value lanes do not depend
        // on the key count.
        let tree = AttentionTree::new(t, width, value_width, dtype.size());
        let scratch = Self::empty_on(
            stream,
            DType::F32,
            &[tiling.scratch_rows(blocks as usize), t],
        )?;
        crate::profiling::record(|s| s.scratch(scratch.buffer.len()));
        let to_i64 = |value: usize| i64::try_from(value).map_err(|_| Error::Overflow("attention"));
        let (q, k, v) = (self.strides(), keys.strides(), values.strides());
        let bits = |lanes: usize| lanes.trailing_zeros() as i32;
        let geometry = PromptGeometry {
            heads: to_i64(heads)?,
            kv_heads: to_i64(kv_heads)?,
            group: to_i64(group)?,
            rows: to_i64(rows)?,
            keys: to_i64(t)?,
            width: to_i64(width)?,
            value_width: to_i64(value_width)?,
            q: [q[0], q[1], q[2], q[3]],
            k: [k[0], k[1], k[2], k[3]],
            v: [v[0], v[1], v[2], v[3]],
            sinks: params.sinks.map_or(0, |sinks| sinks.strides()[0]),
            window: to_i64(params.window.unwrap_or(0))?,
            head_tiles: to_i64(head_tiles)?,
            position_tiles: to_i64(position_tiles)?,
            items: to_i64(items)?,
            max_chunks: to_i64(MAX_CHUNKS)?,
            max_chunk_scale: to_i64(MAX_CHUNK_SCALE)?,
            scale: params.scale,
            cap: params.softcap.unwrap_or(1.0),
            reciprocal_cap: params.softcap.map_or(1.0, f32::recip),
            softcap: i32::from(params.softcap.is_some()),
            sink_kind,
            lanes: tree.score_lanes as i32,
            lane_bits: bits(tree.score_lanes),
            key_lanes: tree.key_lanes as i32,
            key_lane_bits: bits(tree.key_lanes),
            tile_heads: tile_heads as i32,
            tile_positions: tile_positions as i32,
            key_block: key_block as i32,
        };
        let offset = |array: &Array, size: usize| {
            mul(array.layout.offset(), size, "attention operand offset")
        };
        // 16-byte loads need unit feature strides and every key and value
        // row 16-byte aligned.
        let aligned = |array: &Array| -> Result<bool> {
            let strides = array.strides();
            let start = array.buffer.device_ptr() + offset(array, size)?;
            Ok(strides[3] == 1
                && start.is_multiple_of(16)
                && strides[..3]
                    .iter()
                    .all(|&stride| (stride.unsigned_abs() as usize * size).is_multiple_of(16)))
        };
        let kernel = PromptAttentionKernel {
            dtype,
            work: params.work,
            vector: aligned(keys)? && aligned(values)?,
            staged: stage_values,
        };
        let (function, _) = device.load_kernel(kernel.source()?, &KernelCompiler::global())?;
        let mut args = KernelArgs::new();
        args.buffer_at(&out.buffer, 0)?
            .input_at(&self.buffer, offset(self, size)?)?
            .input_at(&keys.buffer, offset(keys, size)?)?
            .input_at(&values.buffer, offset(values, size)?)?
            .buffer_at(&scratch.buffer, 0)?;
        match params.sinks {
            Some(sinks) => args.input_at(&sinks.buffer, offset(sinks, sinks.dtype.size())?)?,
            None => args.value(0u64),
        };
        args.value(geometry);
        let config = LaunchConfig {
            grid: [blocks as u32, 1, 1],
            block: [THREADS, 1, 1],
            shared_memory_bytes: shared_bytes as u32,
        };
        // SAFETY: the kernel takes (out, q, k, v, scratch, sinks, geometry).
        // For work item `(b, hk, head tile, row tile)` and its query head
        // `h` (of key/value head `hk`) and query row `i < rows` it reads the
        // query at `b, h, i, f` (`f < width`), keys at `b, hk, j, f` and
        // values at `b, hk, j, c` (`j < keys - rows + i + 1 <= keys`, `c <
        // value_width`) through the operands' own strides (16-byte loads
        // only when every such row is 16-byte aligned with unit feature
        // stride) and the sinks at `h`: all positions of their layouts,
        // within their buffers (an `Array` invariant). It writes `out[((b *
        // heads + h) * rows + i) * value_width + c]` of a fresh contiguous
        // output and, as scratch, `scratch[(block * tile_rows + r) * keys +
        // j]` (`r < tile_rows`, `j < keys`) of a fresh `[blocks * tile_rows,
        // keys]` F32 array, one row set per block. The dynamic shared memory
        // holds the tile's queries, `tile_rows` rows of `width` rounded up
        // to 16 bytes. Blocks have 256 threads, a multiple of the wavefront
        // size (32 or 64, checked at device creation) and of 32 normalizer
        // lanes for each of at most eight tile rows; the shared array holds
        // at most one float per wavefront.
        unsafe { function.launch(stream, config, &args)? };
        Ok(out)
    }
}
