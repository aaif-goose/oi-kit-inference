//! Attention of one query position per sequence in one launch: scores,
//! scale, softcap, mask, sinks, softmax and the value product, with
//! grouped-query heads, over strided key and value views.

use std::sync::OnceLock;

use crate::dtype::DType;
use crate::error::{mul, Error, Result};
use crate::kernel::{
    KernelArgs, KernelCompiler, KernelSource, KernelValue, LaunchConfig, TemplateArg,
};
use crate::kernels::{instantiated, SourceTable};
use crate::stream::Stream;

use super::{blocks_per_multiprocessor, eight_wavefronts, Array};

/// The input dtypes of [`Array::decode_attention`].
pub const ATTENTION_DTYPES: [DType; 3] = [DType::F32, DType::F16, DType::BF16];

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

/// The decode attention kernel for one input dtype and work dtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AttentionKernel {
    pub dtype: DType,
    pub work: DType,
}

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
    scale: f32,
    cap: f32,
    reciprocal_cap: f32,
    softcap: i32,
    /// 0 none, 1 visibility bytes, 2 F32, 3 F16, 4 BF16.
    mask_kind: i32,
    /// 0 none, 2 F32, 3 F16, 4 BF16.
    sink_kind: i32,
    lanes: i32,
    padding: i32,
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
    float scale;
    float cap;
    float reciprocal_cap;
    int softcap;
    int mask_kind;
    int sink_kind;
    int lanes;
    int padding;
};
__device__ inline float saferocm_load_kind(const unsigned char* p, long long i, int kind) {
    if (kind == 2) {
        return ((const float*)p)[i];
    } else if (kind == 3) {
        return saferocm_f16_to_f32(((const _Float16*)p)[i]);
    }
    return saferocm_bf16_to_f32(((const saferocm_bf16*)p)[i]);
}
/* NaN wins; otherwise the larger value. */
__device__ inline float saferocm_attention_max(float a, float b) {
    return (a != a || b > a) ? b : a;
}
extern "C" __global__ void ENTRY(
    T* out, const T* q, const T* k, const T* v, float* scores,
    const unsigned char* mask, const unsigned char* sinks, saferocm_attention g)
{
    __shared__ float shared[512];
    const int tid = threadIdx.x;
    const int threads = blockDim.x;
    const int lanes = g.lanes;
    const int lane = tid % lanes;
    const int slots = threads / lanes;
    const int slot = tid / lanes;
    const int wave = warpSize;
    const int waves = threads / wave;
    const long long t = g.keys;
    for (long long row = blockIdx.x; row < g.rows; row += gridDim.x) {
        const long long b = row / g.heads;
        const long long h = row - b * g.heads;
        const long long hk = h / g.group;
        const T* qr = q + b * g.q[0] + h * g.q[1];
        const T* kr = k + b * g.k[0] + hk * g.k[1];
        const T* vr = v + b * g.v[0] + hk * g.v[1];
        float* sr = scores + row * t;
        /* Scores: lane `l` of a position's `lanes` lanes folds features
           `i % lanes == l` in ascending order, then the lanes merge
           pairwise. */
        for (long long j = slot; j < t; j += slots) {
            const T* kj = kr + j * g.k[2];
            float acc = -0.0f;
            for (long long i = lane; i < g.width; i += lanes) {
                acc = fmaf(LOAD(qr[i * g.q[2]]), LOAD(kj[i * g.k[3]]), acc);
            }
            for (int off = lanes >> 1; off > 0; off >>= 1) {
                acc = acc + __shfl_down(acc, off, lanes);
            }
            if (lane == 0) {
                float s = ROUND_W(g.scale * acc);
                if (g.softcap) {
                    s = ROUND_W(tanhf(s * g.reciprocal_cap) * g.cap);
                }
                if (g.mask_kind == 1) {
                    if (mask[b * g.mask[0] + h * g.mask[1] + j * g.mask[2]] == 0) {
                        s = -__builtin_inff();
                    }
                } else if (g.mask_kind >= 2) {
                    const float m = saferocm_load_kind(
                        mask, b * g.mask[0] + h * g.mask[1] + j * g.mask[2], g.mask_kind);
                    s = ROUND_W(s + ROUND_W(m));
                }
                if (j < g.first_visible) {
                    s = -__builtin_inff();
                }
                sr[j] = s;
            }
        }
        float sink = 0.0f;
        if (g.sink_kind != 0) {
            sink = ROUND_W(saferocm_load_kind(sinks, h * g.sinks, g.sink_kind));
        }
        const long long logits = t + (g.sink_kind != 0 ? 1 : 0);
        __syncthreads();
        /* Row maximum, exact in any order. */
        float m = -__builtin_inff();
        for (long long j = tid; j < logits; j += threads) {
            m = saferocm_attention_max(m, j < t ? sr[j] : sink);
        }
        shared[tid] = m;
        __syncthreads();
        for (int off = threads >> 1; off > 0; off >>= 1) {
            if (tid < off) {
                shared[tid] = saferocm_attention_max(shared[tid], shared[tid + off]);
            }
            __syncthreads();
        }
        m = shared[0];
        __syncthreads();
        /* Sum of exp(s - max): thread `p` folds logits `j % threads == p`
           in ascending order, then the threads merge pairwise. */
        float sum = 0.0f;
        for (long long j = tid; j < logits; j += threads) {
            sum = sum + expf((j < t ? sr[j] : sink) - m);
        }
        shared[tid] = sum;
        __syncthreads();
        for (int off = threads >> 1; off > 0; off >>= 1) {
            if (tid < off) {
                shared[tid] = shared[tid] + shared[tid + off];
            }
            __syncthreads();
        }
        sum = shared[0];
        const bool finite = m - m == 0.0f;
        __syncthreads();
        for (long long j = tid; j < t; j += threads) {
            sr[j] = finite ? ROUND_W(expf(sr[j] - m) / sum) : __builtin_nanf("");
        }
        __syncthreads();
        /* Value product: lane `c % wave` of wavefront `w` folds keys
           `j % waves == w` in ascending order, then the wavefronts merge
           pairwise. */
        const int column = tid % wave;
        const int w = tid / wave;
        for (long long c0 = 0; c0 < g.value_width; c0 += wave) {
            const long long c = c0 + column;
            float acc = -0.0f;
            if (c < g.value_width) {
                for (long long j = w; j < t; j += waves) {
                    acc = fmaf(sr[j], LOAD(vr[j * g.v[2] + c * g.v[3]]), acc);
                }
            }
            shared[w * wave + column] = acc;
            __syncthreads();
            for (int off = waves >> 1; off > 0; off >>= 1) {
                if (w < off) {
                    shared[w * wave + column] =
                        shared[w * wave + column] + shared[(w + off) * wave + column];
                }
                __syncthreads();
            }
            if (w == 0 && c < g.value_width) {
                out[row * g.value_width + c] = STORE(ROUND_W(shared[column]));
            }
            __syncthreads();
        }
    }
}
"#;

impl AttentionKernel {
    /// The kernel source, instantiated once per process.
    pub fn source(&self) -> Result<&'static KernelSource> {
        check_dtypes(self.dtype, self.work)?;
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
            ],
        )
    }

    /// Every instantiation, for ahead-of-time compilation: each input dtype
    /// with itself and with F32 as the work dtype.
    pub fn catalogue() -> Vec<AttentionKernel> {
        let mut kernels = Vec::new();
        for dtype in ATTENTION_DTYPES {
            kernels.push(Self { dtype, work: dtype });
            if dtype != DType::F32 {
                kernels.push(Self {
                    dtype,
                    work: DType::F32,
                });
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

/// Lanes per score: one per 16-byte chunk of a key row, rounded up to a
/// power of two, at most the wavefront size (a power of two).
fn score_lanes(wave: u32, width: usize, size: usize) -> u32 {
    let wave = wave.clamp(1, 64).next_power_of_two() as usize;
    let chunks = (width * size).div_ceil(16).max(1);
    chunks.next_power_of_two().min(wave) as u32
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
        let scores = Self::empty_on(stream, DType::F32, &[query_rows, t])?;
        let device = stream.device();
        let threads = eight_wavefronts(device).next_power_of_two();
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
            scale: params.scale,
            cap: params.softcap.unwrap_or(1.0),
            reciprocal_cap: params.softcap.map_or(1.0, f32::recip),
            softcap: i32::from(params.softcap.is_some()),
            mask_kind,
            sink_kind,
            lanes: score_lanes(device.info().warp_size, width, dtype.size()) as i32,
            padding: 0,
        };
        let kernel = AttentionKernel {
            dtype,
            work: params.work,
        };
        let (function, _) = device.load_kernel(kernel.source()?, &KernelCompiler::global())?;
        let size = dtype.size();
        let offset = |array: &Array, size: usize| {
            mul(array.layout.offset(), size, "attention operand offset")
        };
        let mut args = KernelArgs::new();
        args.buffer_at(&out.buffer, 0)?
            .input_at(&self.buffer, offset(self, size)?)?
            .input_at(&keys.buffer, offset(keys, size)?)?
            .input_at(&values.buffer, offset(values, size)?)?
            .buffer_at(&scores.buffer, 0)?;
        match params.mask {
            Some(mask) => args.input_at(&mask.buffer, offset(mask, mask.dtype.size())?)?,
            None => args.value(0u64),
        };
        match params.sinks {
            Some(sinks) => args.input_at(&sinks.buffer, offset(sinks, sinks.dtype.size())?)?,
            None => args.value(0u64),
        };
        args.value(geometry);
        let blocks = (query_rows as u64).min(u64::from(blocks_per_multiprocessor(device, 32)));
        let config = LaunchConfig {
            grid: [blocks as u32, 1, 1],
            block: [threads, 1, 1],
            shared_memory_bytes: 0,
        };
        // SAFETY: the kernel takes (out, q, k, v, scores, mask, sinks,
        // geometry). For query row `r = b * heads + h` it reads the query at
        // `b, h, i` (`i < width`), keys at `b, h / group, j, i` and values at
        // `b, h / group, j, c` (`j < keys`, `c < value_width`) through the
        // operands' own strides, the mask at `b, h, j` through the strides of
        // its broadcast to `[batch, heads, 1, keys]` and the sinks at `h`:
        // all positions of their layouts, which lie within their buffers (an
        // `Array` invariant). It writes `scores[r * keys + j]` of a fresh
        // `[rows, keys]` F32 array and `out[r * value_width + c]` of a fresh
        // contiguous output. Blocks have at most 512 threads (eight
        // wavefronts of at most 64), the size of the shared array, and a
        // multiple of the wavefront size and of the score lanes.
        unsafe { function.launch(stream, config, &args)? };
        Ok(out)
    }
}
