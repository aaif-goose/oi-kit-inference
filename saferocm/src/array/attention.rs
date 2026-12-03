//! Attention of one query position per sequence: scores, scale, softcap,
//! mask, sinks, softmax and the value product, with grouped-query heads,
//! over strided key and value views. A row of at most one key chunk runs
//! in one block of one launch; longer rows run over their key chunks in
//! four launches.
//!
//! The summation tree of a query row depends only on the number of keys,
//! the key and value widths and the input dtype, never on the device, its
//! wavefront size or multiprocessor count, or the number of rows:
//!
//! - Keys are cut into chunks of `C` keys: `C` = [`KEY_CHUNK`] (128) for up
//!   to `KEY_CHUNK * MAX_CHUNKS` (4,096) keys, otherwise `KEY_CHUNK *
//!   ceil(keys / 4096)` up to `KEY_CHUNK * MAX_CHUNK_SCALE` (512). The last
//!   chunk ends at the last key and also holds the sink (the logit after
//!   the last key).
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
//! number of blocks.

use std::sync::OnceLock;

use crate::dtype::DType;
use crate::error::{mul, Error, Result};
use crate::kernel::{
    KernelArgs, KernelCompiler, KernelSource, KernelValue, LaunchConfig, TemplateArg,
};
use crate::kernels::{instantiated, SourceTable};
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

/// The decode attention kernel for one input dtype, work dtype and phase:
/// 0 for the one-launch form, 1 to 4 for the launches of the key-range
/// form.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AttentionKernel {
    pub dtype: DType,
    pub work: DType,
    pub phase: u32,
}

/// The launches of the key-range form.
const PHASES: u32 = 4;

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
    /// Key chunks per row and keys per chunk.
    splits: i64,
    chunk: i64,
    scale: f32,
    cap: f32,
    reciprocal_cap: f32,
    softcap: i32,
    /// 0 none, 1 visibility bytes, 2 F32, 3 F16, 4 BF16.
    mask_kind: i32,
    /// 0 none, 2 F32, 3 F16, 4 BF16.
    sink_kind: i32,
    /// Score lanes and value key lanes.
    lanes: i32,
    key_lanes: i32,
    /// 1 when the one-launch form keeps a row's scores in shared memory.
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
#define SUM_LANES 32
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
    long long splits;
    long long chunk;
    float scale;
    float cap;
    float reciprocal_cap;
    int softcap;
    int mask_kind;
    int sink_kind;
    int lanes;
    int key_lanes;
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
/* The normalizer of the logits `j0 <= j < end` (logit `keys` is the
   sink) under the maximum `m`: lane `p` of the first SUM_LANES threads
   folds `exp(x - m)` of logits `j0 + p, j0 + p + SUM_LANES, ...` from 0,
   then the lanes merge pairwise. Returned to every thread. */
__device__ inline float saferocm_chunk_sum(
    const float* sr, float sink, float m, long long j0, long long end, long long keys,
    float* shared)
{
    const int tid = threadIdx.x;
    float sum = 0.0f;
    if (tid < SUM_LANES) {
        for (long long j = j0 + tid; j < end; j += SUM_LANES) {
            sum = sum + expf((j < keys ? sr[j] : sink) - m);
        }
    }
    for (int off = SUM_LANES >> 1; off > 0; off >>= 1) {
        sum = sum + __shfl_down(sum, off, SUM_LANES);
    }
    if (tid == 0) {
        shared[0] = sum;
    }
    __syncthreads();
    const float total = shared[0];
    __syncthreads();
    return total;
}
/* Scores of keys `j0 <= j < j1` of query row `row` into `sr`: lane `l` of
   a position's `lanes` lanes folds the 16-byte chunks `c % lanes == l` in
   ascending order (each chunk's features ascending), then the lanes merge
   pairwise. A slot takes SAFEROCM_KEY_BATCH of its positions at once, so
   their loads are in flight together. */
#define SAFEROCM_KEY_BATCH 4
__device__ inline void saferocm_scores(
    const T* q, const T* k, const unsigned char* mask, float* sr,
    const saferocm_attention& g, long long row, long long j0, long long j1)
{
    const int tid = threadIdx.x;
    const int lanes = g.lanes;
    const int lane = tid % lanes;
    const int slots = blockDim.x / lanes;
    const int slot = tid / lanes;
    const long long b = row / g.heads;
    const long long h = row - b * g.heads;
    const long long hk = h / g.group;
    const T* qr = q + b * g.q[0] + h * g.q[1];
    const T* kr = k + b * g.k[0] + hk * g.k[1];
    const long long chunks = (g.width + CHUNK - 1) / CHUNK;
    for (long long j = j0 + slot; j < j1; j += (long long)SAFEROCM_KEY_BATCH * slots) {
        float acc[SAFEROCM_KEY_BATCH];
        const T* kj[SAFEROCM_KEY_BATCH];
        _Pragma("unroll") for (int u = 0; u < SAFEROCM_KEY_BATCH; ++u) {
            const long long ju = j + (long long)u * slots;
            acc[u] = -0.0f;
            kj[u] = kr + (ju < j1 ? ju : j) * g.k[2];
        }
        for (long long c = lane; c < chunks; c += lanes) {
            const long long i0 = c * CHUNK;
            const int count = g.width - i0 < CHUNK ? (int)(g.width - i0) : CHUNK;
            _Pragma("unroll") for (int e = 0; e < CHUNK; ++e) {
                if (e < count) {
                    const long long i = i0 + e;
                    const float qi = LOAD(qr[i * g.q[2]]);
                    float ki[SAFEROCM_KEY_BATCH];
                    _Pragma("unroll") for (int u = 0; u < SAFEROCM_KEY_BATCH; ++u) {
                        ki[u] = LOAD(kj[u][i * g.k[3]]);
                    }
                    _Pragma("unroll") for (int u = 0; u < SAFEROCM_KEY_BATCH; ++u) {
                        acc[u] = fmaf(qi, ki[u], acc[u]);
                    }
                }
            }
        }
        _Pragma("unroll") for (int u = 0; u < SAFEROCM_KEY_BATCH; ++u) {
            for (int off = lanes >> 1; off > 0; off >>= 1) {
                acc[u] = acc[u] + __shfl_down(acc[u], off, lanes);
            }
        }
        if (lane == 0) {
            _Pragma("unroll") for (int u = 0; u < SAFEROCM_KEY_BATCH; ++u) {
                const long long ju = j + (long long)u * slots;
                if (ju >= j1) {
                    continue;
                }
                float s = ROUND_W(g.scale * acc[u]);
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
                sr[ju] = s;
            }
        }
    }
}
__device__ inline float saferocm_sink(const unsigned char* sinks, const saferocm_attention& g,
                                      long long row) {
    const long long h = row % g.heads;
    return g.sink_kind != 0 ? ROUND_W(saferocm_load_kind(sinks, h * g.sinks, g.sink_kind)) : 0.0f;
}
/* Value product over keys `j0 <= j < j1` (one chunk) of row `row` with
   probabilities `sr`: key lane `w` of a column's `key_lanes` lanes folds
   keys `j0 + w, j0 + w + key_lanes, ...` in ascending order, then the
   lanes merge pairwise. A slot of `key_lanes` adjacent threads takes the
   16-byte column chunks `cc % slots == slot`. `emit` receives each
   column's merged sum. */
template <typename Emit>
__device__ inline void saferocm_value_product(
    const T* v, const float* sr, const saferocm_attention& g, long long row, long long j0,
    long long j1, Emit emit)
{
    const int tid = threadIdx.x;
    const int lanes = g.key_lanes;
    const int w = tid % lanes;
    const int slot = tid / lanes;
    const int slots = blockDim.x / lanes;
    const long long b = row / g.heads;
    const long long hk = (row - b * g.heads) / g.group;
    const T* vr = v + b * g.v[0] + hk * g.v[1];
    const long long dv = g.value_width;
    const long long chunks = (dv + CHUNK - 1) / CHUNK;
    for (long long cc = slot; cc < chunks; cc += slots) {
        const int count = dv - cc * CHUNK < CHUNK ? (int)(dv - cc * CHUNK) : CHUNK;
        const T* vc = vr + cc * CHUNK * g.v[3];
        float acc[CHUNK];
        _Pragma("unroll") for (int e = 0; e < CHUNK; ++e) {
            acc[e] = -0.0f;
        }
        _Pragma("unroll 4")
        for (long long j = j0 + w; j < j1; j += lanes) {
            const float p = sr[j];
            const T* at = vc + j * g.v[2];
            _Pragma("unroll") for (int e = 0; e < CHUNK; ++e) {
                if (e < count) {
                    acc[e] = fmaf(p, LOAD(at[e * g.v[3]]), acc[e]);
                }
            }
        }
        for (int off = lanes >> 1; off > 0; off >>= 1) {
            _Pragma("unroll") for (int e = 0; e < CHUNK; ++e) {
                acc[e] = acc[e] + __shfl_down(acc[e], off, lanes);
            }
        }
        if (w == 0) {
            _Pragma("unroll") for (int e = 0; e < CHUNK; ++e) {
                if (e < count) {
                    emit(cc * CHUNK + e, acc[e]);
                }
            }
        }
    }
}
/* PHASE 0 runs the whole attention of a row of one key chunk in one
   block. Rows of more chunks run over `splits` chunks of `chunk` keys in
   four launches with the same tree and rounding points: 1 scores and
   chunk maxima, 2 chunk normalizers under the row maximum, 3
   probabilities and chunk value products, 4 the sum of the chunk products
   in ascending chunk order. */
extern "C" __global__ void ENTRY(
    T* out, const T* q, const T* k, const T* v, float* scores, float* stats, float* partial,
    const unsigned char* mask, const unsigned char* sinks, saferocm_attention g)
{
    __shared__ float shared[64];
    extern __shared__ float saferocm_local_scores[];
    const int tid = threadIdx.x;
    const int threads = blockDim.x;
    const long long t = g.keys;
#if PHASE == 0
    for (long long row = blockIdx.x; row < g.rows; row += gridDim.x) {
        /* Scores stay in shared memory when the launch reserved it. */
        float* sr = g.local_scores ? saferocm_local_scores : scores + row * t;
        saferocm_scores(q, k, mask, sr, g, row, 0, t);
        const float sink = saferocm_sink(sinks, g, row);
        const long long logits = t + (g.sink_kind != 0 ? 1 : 0);
        __syncthreads();
        float m = -__builtin_inff();
        for (long long j = tid; j < logits; j += threads) {
            m = saferocm_attention_max(m, j < t ? sr[j] : sink);
        }
        m = saferocm_block_max(m, shared);
        const float sum = saferocm_chunk_sum(sr, sink, m, 0, logits, t, shared);
        const bool finite = m - m == 0.0f;
        for (long long j = tid; j < t; j += threads) {
            sr[j] = finite ? ROUND_W(expf(sr[j] - m) / sum) : __builtin_nanf("");
        }
        __syncthreads();
        saferocm_value_product(v, sr, g, row, 0, t, [&](long long c, float acc) {
            out[row * g.value_width + c] = STORE(ROUND_W(acc));
        });
    }
#elif PHASE == 4
    for (long long row = blockIdx.x; row < g.rows; row += gridDim.x) {
        const float* pr = partial + row * g.splits * g.value_width;
        for (long long c = tid; c < g.value_width; c += threads) {
            float acc = pr[c];
            for (long long s = 1; s < g.splits; ++s) {
                acc = acc + pr[s * g.value_width + c];
            }
            out[row * g.value_width + c] = STORE(ROUND_W(acc));
        }
    }
#else
    for (long long block = blockIdx.x; block < g.rows * g.splits; block += gridDim.x) {
        const long long row = block / g.splits;
        const long long split = block - row * g.splits;
        const long long j0 = split * g.chunk;
        const long long j1 = j0 + g.chunk < t ? j0 + g.chunk : t;
        float* sr = scores + row * t;
        float* st = stats + row * g.splits * 2;
#if PHASE == 1
        saferocm_scores(q, k, mask, sr, g, row, j0, j1);
        __syncthreads();
        float m = -__builtin_inff();
        for (long long j = j0 + tid; j < j1; j += threads) {
            m = saferocm_attention_max(m, sr[j]);
        }
        m = saferocm_block_max(m, shared);
        if (tid == 0) {
            st[split * 2] = m;
        }
#else
        const float sink = saferocm_sink(sinks, g, row);
        float m = g.sink_kind != 0 ? sink : -__builtin_inff();
        for (long long s = 0; s < g.splits; ++s) {
            m = saferocm_attention_max(m, st[s * 2]);
        }
#if PHASE == 2
        /* The sink is the last logit of the last chunk. */
        const long long end = split == g.splits - 1 && g.sink_kind != 0 ? t + 1 : j1;
        const float sum = saferocm_chunk_sum(sr, sink, m, j0, end, t, shared);
        if (tid == 0) {
            st[split * 2 + 1] = sum;
        }
#else
        float sum = st[1];
        for (long long s = 1; s < g.splits; ++s) {
            sum = sum + st[s * 2 + 1];
        }
        const bool finite = m - m == 0.0f;
        for (long long j = j0 + tid; j < j1; j += threads) {
            sr[j] = finite ? ROUND_W(expf(sr[j] - m) / sum) : __builtin_nanf("");
        }
        __syncthreads();
        float* pr = partial + (row * g.splits + split) * g.value_width;
        saferocm_value_product(v, sr, g, row, j0, j1, [&](long long c, float acc) {
            pr[c] = acc;
        });
#endif
#endif
        __syncthreads();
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
            ],
        )
    }

    /// Every instantiation, for ahead-of-time compilation: each input dtype
    /// with itself and with F32 as the work dtype, in every phase.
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
                    kernels.push(Self { dtype, work, phase });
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
    /// query dtype, in one launch.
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
    /// summation orders (see the crate README) are this kernel's own.
    pub fn decode_attention(
        &self,
        stream: &Stream,
        keys: &Array,
        values: &Array,
        params: &DecodeAttentionParams<'_>,
    ) -> Result<Array> {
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
        let out = Self::empty_on(stream, dtype, &[batch, heads, 1, value_width])?;
        let query_rows = batch * heads;
        if query_rows == 0 || value_width == 0 {
            return Ok(out);
        }
        let device = stream.device();
        let threads = THREADS;
        let tree = AttentionTree::new(t, width, value_width, dtype.size());
        let (splits, chunk) = (tree.chunks, tree.chunk);
        let local_scores = splits == 1 && t * 4 <= LOCAL_SCORE_BYTES;
        let scores = if local_scores {
            None
        } else {
            Some(Self::empty_on(stream, DType::F32, &[query_rows, t])?)
        };
        let to_i64 = |value: usize| i64::try_from(value).map_err(|_| Error::Overflow("attention"));
        let (q, k, v) = (self.strides(), keys.strides(), values.strides());
        let geometry = Geometry {
            rows: to_i64(query_rows)?,
            heads: to_i64(heads)?,
            group: to_i64(heads / kv_heads)?,
            keys: to_i64(t)?,
            width: to_i64(width)?,
            value_width: to_i64(value_width)?,
            q: [q[0], q[1], q[3]],
            k: [k[0], k[1], k[2], k[3]],
            v: [v[0], v[1], v[2], v[3]],
            mask: mask_strides,
            sinks: params.sinks.map_or(0, |sinks| sinks.strides()[0]),
            first_visible: to_i64(params.first_visible.min(t))?,
            splits: to_i64(splits)?,
            chunk: to_i64(chunk.max(1))?,
            scale: params.scale,
            cap: params.softcap.unwrap_or(1.0),
            reciprocal_cap: params.softcap.map_or(1.0, f32::recip),
            softcap: i32::from(params.softcap.is_some()),
            mask_kind,
            sink_kind,
            lanes: tree.score_lanes as i32,
            key_lanes: tree.key_lanes as i32,
            local_scores: i32::from(local_scores),
        };
        // Range statistics (maximum, sum) and range value products.
        let scratch = if splits > 1 {
            Some((
                Self::empty_on(stream, DType::F32, &[query_rows, splits, 2])?,
                Self::empty_on(stream, DType::F32, &[query_rows, splits, value_width])?,
            ))
        } else {
            None
        };
        let size = dtype.size();
        let offset = |array: &Array, size: usize| {
            mul(array.layout.offset(), size, "attention operand offset")
        };
        let phases: &[u32] = if splits > 1 { &[1, 2, 3, 4] } else { &[0] };
        let row_blocks = u64::from(blocks_per_multiprocessor(device, 32));
        for &phase in phases {
            let kernel = AttentionKernel {
                dtype,
                work: params.work,
                phase,
            };
            let (function, _) = device.load_kernel(kernel.source()?, &KernelCompiler::global())?;
            let mut args = KernelArgs::new();
            args.buffer_at(&out.buffer, 0)?
                .input_at(&self.buffer, offset(self, size)?)?
                .input_at(&keys.buffer, offset(keys, size)?)?
                .input_at(&values.buffer, offset(values, size)?)?;
            match &scores {
                Some(scores) => args.buffer_at(&scores.buffer, 0)?,
                None => args.value(0u64),
            };
            match &scratch {
                Some((stats, partial)) => {
                    args.buffer_at(&stats.buffer, 0)?
                        .buffer_at(&partial.buffer, 0)?;
                }
                None => {
                    args.value(0u64).value(0u64);
                }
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
            let work_items = if matches!(phase, 1..=3) {
                query_rows * splits
            } else {
                query_rows
            };
            let blocks = (work_items as u64).min(row_blocks);
            let config = LaunchConfig {
                grid: [blocks as u32, 1, 1],
                block: [threads, 1, 1],
                shared_memory_bytes: if local_scores { (t * 4) as u32 } else { 0 },
            };
            // SAFETY: the kernel takes (out, q, k, v, scores, stats, partial,
            // mask, sinks, geometry). For query row `r = b * heads + h` it
            // reads the query at `b, h, i` (`i < width`), keys at `b, h /
            // group, j, i` and values at `b, h / group, j, c` (`j < keys`,
            // `c < value_width`) through the operands' own strides, the mask
            // at `b, h, j` through the strides of its broadcast to `[batch,
            // heads, 1, keys]` and the sinks at `h`: all positions of their
            // layouts, which lie within their buffers (an `Array` invariant).
            // It writes `scores[r * keys + j]` of a fresh `[rows, keys]` F32
            // array, or, with `local_scores`, element `j` of the `keys`
            // floats of dynamic shared memory the launch reserves, `out[r *
            // value_width + c]` of a fresh contiguous output
            // and, in the key-range phases (`splits > 1`), `stats[(r *
            // splits + s) * 2 + i]` (`i < 2`) and `partial[(r * splits + s)
            // * value_width + c]` of fresh arrays of those shapes, for
            // chunks `s < splits` of `chunk` keys covering the keys. Blocks
            // have 256 threads, a multiple of the wavefront size (32 or 64,
            // checked at device creation), of the score lanes and of the key
            // lanes; the shared array holds at most one float per
            // wavefront.
            unsafe { function.launch(stream, config, &args)? };
        }
        Ok(out)
    }
}

/// The most shared memory the one-launch form takes for a row's scores
/// (one `float` per key); rows with more keys keep them in device memory.
const LOCAL_SCORE_BYTES: usize = 16 * 1024;
