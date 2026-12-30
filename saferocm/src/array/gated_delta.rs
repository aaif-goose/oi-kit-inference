//! The gated-delta recurrent scan (one-step decode and prefill) in one
//! launch.
//!
//! For each batch row `b`, head `h` and value column `j` the scan runs, for
//! positions `t = 0, 1, ...` in order, over the state column `s[i] =
//! S[b, h, i, j]` (`i < key_dim`) with `k = key[b, t, h]`, `q = query[b,
//! t, h]`, `v = value[b, t, h, j]`, `beta = beta[b, t, h]` and the decay
//! `x = log_decay[b, t, h]` (or `log_decay[b, t, h, i]` per key):
//!
//! 1. `g = exp(x)` by the exponential below (once per position for a scalar
//!    decay, once per key for a vector decay);
//! 2. `s[i] = s[i] * g` for every key;
//! 3. `m = dot(s, k)`;
//! 4. `d = (v - m) * beta`, the difference rounded, then the product;
//! 5. `s[i] = s[i] + k[i] * d` for every key, the product rounded, then the
//!    sum;
//! 6. `o = dot(s, q)`, rounded once to the output dtype and stored as
//!    `output[b, t, h, j]`.
//!
//! The final `s` is stored, unrounded, as the new state. Every operation is
//! one IEEE single-precision operation rounded to nearest, ties to even, on
//! inputs widened exactly to `float`; nothing is contracted into a fused
//! multiply-add and subnormal values are kept.
//!
//! *Dot products.* With `L` the wavefront size the device reports, a column
//! is owned by the `L` lanes of one wavefront: lane `l` holds the keys `i =
//! l, l + L, l + 2L, ...`. Each lane folds its keys in ascending order into
//! an accumulator that starts at `+0` (`acc = acc + s[i] * k[i]`, the
//! product rounded, then the sum); then for `off = L / 2, L / 4, ..., 1`
//! every lane `l` replaces its partial by the sum of its own and lane `l ^
//! off`'s. Addition is commutative, so every lane ends with the same value
//! and the result is fixed by `L` and the shapes alone.
//!
//! *Exponential.* `exp(x)` is computed from rounded single-precision
//! operations only, so the host can reproduce it: NaN returns itself; `x` is
//! clamped to `[-104, 89]`; `n = rint(x * 1.44269504)` (ties to even); `r =
//! (x - n * 0.693359375) - n * -2.12194440e-4`; with `z = r * r` and `P` the
//! polynomial `((((1.9875691500e-4 * r + 1.3981999507e-3) * r +
//! 8.3334519073e-3) * r + 4.1665795894e-2) * r + 1.6666665459e-1) * r +
//! 5.0000001201e-1` evaluated in that order, `p = (P * z + r) + 1`; then
//! with `n1 = n / 2` (truncated) and `n2 = n - n1`, the result is `(p *
//! 2^n1) * 2^n2`, where the powers of two are exact, the first product is
//! exact and the second rounds once (to a subnormal or zero when the result
//! is that small, to infinity above the largest float).
//!
//! *Non-finite values* follow from the operations: NaN anywhere in a column
//! propagates; `x = -inf` gives `g = +0`, so a finite state entry becomes
//! `+-0` and an infinite one NaN; `x = +inf` gives `g = +inf`.
//!
//! A wavefront scans up to four consecutive columns of one head side by
//! side, sharing their query, key, decay and beta loads and interleaving
//! their independent operations; each column's operations and their order
//! are those above, so the number of columns affects only the scheduling.
//! Registers hold each lane's state entries for the whole launch, with its
//! query and key elements and the next position's inputs, which are loaded
//! while the current position is computed. Every load is of an element
//! inside the given shapes. The state is read once (or taken as zeros) and
//! a new state array is written; the input state is never modified. The
//! new state is stored key-minor: element `[b, h, i, j]` at `((b * heads +
//! h) * value_dim + j) * key_dim + i`, and returned as the `[batch, heads,
//! key_dim, value_dim]` view of that storage, so that a column's entries
//! are contiguous and a wavefront reads and writes them in whole lines
//! when the next call takes that state. The kernel uses no shared memory.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use crate::dtype::DType;
use crate::error::{add, hip_check, mul, Error, Result};
use crate::kernel::{
    KernelArgs, KernelCompiler, KernelSource, KernelValue, LaunchConfig, TemplateArg,
};
use crate::kernels::{instantiated, SourceTable};
use crate::stream::Stream;

use super::Array;

/// The dtypes of the query, key, value, decay and beta inputs; each input
/// may have its own. The state is F32.
pub const GATED_DELTA_DTYPES: [DType; 3] = [DType::F32, DType::F16, DType::BF16];

/// The most state entries one lane holds: the key width may be at most this
/// many times the wavefront size.
pub const GATED_DELTA_MAX_HELD: usize = 32;

/// Wavefront sizes the kernel catalogue covers.
const CATALOGUE_LANES: [u32; 2] = [32, 64];

/// Wavefronts per block when the threads-per-block limit allows. It
/// changes only the scheduling, never a value.
const WAVEFRONTS_PER_BLOCK: u32 = 4;

/// The scan kernel's helpers: widening loads, the exponential, the lane
/// merge and one position's inputs, shared by the plain and projected
/// scans.
macro_rules! gated_delta_helpers {
    () => {
        r#"/* Element `index` of an F32 (0), F16 (1) or BF16 (2) array, widened. */
__device__ inline float saferocm_gdn_load(const void* p, long long index, int type) {
    if (type == 0) {
        return ((const float*)p)[index];
    }
    if (type == 1) {
        return (float)((const _Float16*)p)[index];
    }
    return saferocm_bf16_to_f32(((const saferocm_bf16*)p)[index]);
}
__device__ inline float saferocm_gdn_pow2(int e) {
    return __builtin_bit_cast(float, (unsigned int)(e + 127) << 23);
}
__device__ inline float saferocm_gdn_exp(float x) {
    if (x != x) {
        return x;
    }
    x = x > 89.0f ? 89.0f : x;
    x = x < -104.0f ? -104.0f : x;
    const float n = __builtin_rintf(x * 1.44269504f);
    const float r = (x - n * 0.693359375f) - n * -2.12194440e-4f;
    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    const float z = r * r;
    p = (p * z + r) + 1.0f;
    const int ni = (int)n;
    const int n1 = ni / 2;
    return (p * saferocm_gdn_pow2(n1)) * saferocm_gdn_pow2(ni - n1);
}
/* Merges each column's lane partials; the columns' rounds are interleaved
   but each column's additions are those of the rule. */
__device__ inline void saferocm_gdn_merge(float (&acc)[WIDE]) {
    _Pragma("unroll") for (int off = LANES / 2; off > 0; off >>= 1) {
        _Pragma("unroll") for (int c = 0; c < WIDE; ++c) {
            acc[c] = acc[c] + __shfl_xor(acc[c], off, LANES);
        }
    }
}
/* The output value as a rounded `float`, so the conversion to a 16-bit
   type rounds the stored `float` once. */
__device__ inline float saferocm_gdn_float(float v) {
    __asm__ volatile("" : "+v"(v));
    return v;
}
#if VECTOR
#define DECAYS HELD
#else
#define DECAYS 1
#endif
/* One position's inputs of a wavefront: the head's query, key and decay
   elements of the lane, beta, and the value of each of its columns. */
struct saferocm_gdn_token {
    float k[HELD];
    float q[HELD];
    float x[DECAYS];
    float v[WIDE];
    float beta;
};
"#
    };
}

const GATED_DELTA_BODY: &str = concat!(
    r#"#pragma clang fp contract(off)
struct saferocm_gdn {
    long long batch;
    long long sequence;
    long long heads;
    long long keys;
    long long values;
    long long q[4];
    long long k[4];
    long long v[4];
    long long d[4];
    long long b[3];
    long long s[4];
    int q_type;
    int k_type;
    int v_type;
    int d_type;
    int b_type;
    int has_state;
};
"#,
    gated_delta_helpers!(),
    r#"__device__ inline void saferocm_gdn_fetch(
    saferocm_gdn_token& in, const saferocm_gdn& g, long long b, long long t, long long h,
    long long j0, int lane, const void* query, const void* key, const void* value,
    const void* log_decay, const void* beta)
{
    const long long qb = b * g.q[0] + t * g.q[1] + h * g.q[2];
    const long long kb = b * g.k[0] + t * g.k[1] + h * g.k[2];
    const long long db = b * g.d[0] + t * g.d[1] + h * g.d[2];
    _Pragma("unroll") for (int r = 0; r < HELD; ++r) {
        const long long i = lane + (long long)r * LANES;
        in.k[r] = 0.0f;
        in.q[r] = 0.0f;
        if (i < g.keys) {
            in.k[r] = saferocm_gdn_load(key, kb + i * g.k[3], g.k_type);
            in.q[r] = saferocm_gdn_load(query, qb + i * g.q[3], g.q_type);
        }
    }
#if VECTOR
    _Pragma("unroll") for (int r = 0; r < HELD; ++r) {
        const long long i = lane + (long long)r * LANES;
        in.x[r] = 0.0f;
        if (i < g.keys) {
            in.x[r] = saferocm_gdn_load(log_decay, db + i * g.d[3], g.d_type);
        }
    }
#else
    in.x[0] = saferocm_gdn_load(log_decay, db, g.d_type);
#endif
    const long long vb = b * g.v[0] + t * g.v[1] + h * g.v[2];
    _Pragma("unroll") for (int c = 0; c < WIDE; ++c) {
        in.v[c] = saferocm_gdn_load(value, vb + (j0 + c) * g.v[3], g.v_type);
    }
    in.beta = saferocm_gdn_load(beta, b * g.b[0] + t * g.b[1] + h * g.b[2], g.b_type);
}
extern "C" __global__ void ENTRY(
    float* out_state, void* out, const void* query, const void* key, const void* value,
    const void* log_decay, const void* beta, const float* state, saferocm_gdn g)
{
    const int lane = threadIdx.x % LANES;
    /* A wavefront owns WIDE consecutive columns of one head; WIDE divides
       the value width. */
    const long long wave = (long long)blockIdx.x * (blockDim.x / LANES) + threadIdx.x / LANES;
    const long long per_head = g.values / WIDE;
    if (wave >= g.batch * g.heads * per_head) {
        return;
    }
    const long long j0 = (wave % per_head) * WIDE;
    const long long h = (wave / per_head) % g.heads;
    const long long b = wave / per_head / g.heads;
    float s[WIDE][HELD];
    _Pragma("unroll") for (int c = 0; c < WIDE; ++c) {
        _Pragma("unroll") for (int r = 0; r < HELD; ++r) {
            const long long i = lane + (long long)r * LANES;
            s[c][r] = 0.0f;
            if (g.has_state && i < g.keys) {
                s[c][r] = state[b * g.s[0] + h * g.s[1] + i * g.s[2] + (j0 + c) * g.s[3]];
            }
        }
    }
    saferocm_gdn_token cur;
    saferocm_gdn_token next;
    if (g.sequence > 0) {
        saferocm_gdn_fetch(cur, g, b, 0, h, j0, lane, query, key, value, log_decay, beta);
    }
    for (long long t = 0; t < g.sequence; ++t) {
        if (t + 1 < g.sequence) {
            saferocm_gdn_fetch(next, g, b, t + 1, h, j0, lane, query, key, value, log_decay, beta);
        }
#if !VECTOR
        const float decay = saferocm_gdn_exp(cur.x[0]);
#endif
        float acc[WIDE];
        _Pragma("unroll") for (int c = 0; c < WIDE; ++c) {
            acc[c] = 0.0f;
            _Pragma("unroll") for (int r = 0; r < HELD; ++r) {
                if (lane + (long long)r * LANES < g.keys) {
#if VECTOR
                    s[c][r] = s[c][r] * saferocm_gdn_exp(cur.x[r]);
#else
                    s[c][r] = s[c][r] * decay;
#endif
                    acc[c] = acc[c] + s[c][r] * cur.k[r];
                }
            }
        }
        saferocm_gdn_merge(acc);
        _Pragma("unroll") for (int c = 0; c < WIDE; ++c) {
            const float d = (cur.v[c] - acc[c]) * cur.beta;
            acc[c] = 0.0f;
            _Pragma("unroll") for (int r = 0; r < HELD; ++r) {
                if (lane + (long long)r * LANES < g.keys) {
                    s[c][r] = s[c][r] + cur.k[r] * d;
                    acc[c] = acc[c] + s[c][r] * cur.q[r];
                }
            }
        }
        saferocm_gdn_merge(acc);
        if (lane == 0) {
            const long long at = ((b * g.sequence + t) * g.heads + h) * g.values + j0;
            _Pragma("unroll") for (int c = 0; c < WIDE; ++c) {
                const float o = acc[c];
                if (g.q_type == 0) {
                    ((float*)out)[at + c] = o;
                } else if (g.q_type == 1) {
                    ((_Float16*)out)[at + c] = (_Float16)saferocm_gdn_float(o);
                } else {
                    ((saferocm_bf16*)out)[at + c] = saferocm_bf16_from_f32(o);
                }
            }
        }
        if (t + 1 < g.sequence) {
            cur = next;
        }
    }
    _Pragma("unroll") for (int c = 0; c < WIDE; ++c) {
        _Pragma("unroll") for (int r = 0; r < HELD; ++r) {
            const long long i = lane + (long long)r * LANES;
            if (i < g.keys) {
                out_state[((b * g.heads + h) * g.values + j0 + c) * g.keys + i] = s[c][r];
            }
        }
    }
}
"#
);

/// One instantiation of the scan kernel: the wavefront size it runs on, the
/// state entries each lane holds per column (a power of two), whether the
/// decay is one value per head or one per key, and the columns of one head
/// a wavefront scans side by side (1, 2 or 4; scheduling only).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GatedDeltaKernel {
    pub lanes: u32,
    pub held: u32,
    pub vector_decay: bool,
    pub columns: u32,
}

/// State entries one lane may hold across the columns it scans.
const HELD_ACROSS_COLUMNS: u32 = 16;

impl GatedDeltaKernel {
    /// The kernel for `keys` key elements on a device of wavefront size
    /// `lanes`.
    pub fn for_shape(lanes: u32, keys: usize, vector_decay: bool) -> Result<Self> {
        if !lanes.is_power_of_two() || lanes > 64 {
            return Err(invalid(format!("unsupported wavefront size {lanes}")));
        }
        let held = keys.div_ceil(lanes as usize).max(1).next_power_of_two();
        if held > GATED_DELTA_MAX_HELD {
            return Err(invalid(format!(
                "{keys} key elements exceed {GATED_DELTA_MAX_HELD} per lane at {lanes} lanes"
            )));
        }
        Ok(Self {
            lanes,
            held: held as u32,
            vector_decay,
            columns: 1,
        })
    }

    /// This kernel scanning the most columns of a head per wavefront that
    /// divide `values` and keep a lane's state entries within
    /// [`HELD_ACROSS_COLUMNS`]. It changes only the scheduling, never a
    /// value.
    pub fn with_columns_for(self, values: usize) -> Self {
        let mut columns = 4;
        while columns > 1
            && (!values.is_multiple_of(columns as usize)
                || self.held * columns > HELD_ACROSS_COLUMNS)
        {
            columns /= 2;
        }
        Self { columns, ..self }
    }

    /// The kernel source, instantiated once per process.
    pub fn source(&self) -> Result<&'static KernelSource> {
        static TABLE: OnceLock<SourceTable> = OnceLock::new();
        instantiated(
            &TABLE,
            GATED_DELTA_BODY,
            "saferocm_gated_delta",
            &[
                ("LANES", TemplateArg::Int(i64::from(self.lanes))),
                ("HELD", TemplateArg::Int(i64::from(self.held))),
                ("VECTOR", TemplateArg::Int(i64::from(self.vector_decay))),
                ("WIDE", TemplateArg::Int(i64::from(self.columns))),
            ],
        )
    }

    /// Every instantiation for wavefronts of 32 and 64 lanes, for
    /// ahead-of-time compilation.
    pub fn catalogue() -> Vec<GatedDeltaKernel> {
        let mut kernels = Vec::new();
        for lanes in CATALOGUE_LANES {
            let mut held = 1;
            while held <= GATED_DELTA_MAX_HELD as u32 {
                for vector_decay in [false, true] {
                    let mut columns = 1;
                    while columns <= 4 && (columns == 1 || held * columns <= HELD_ACROSS_COLUMNS) {
                        kernels.push(Self {
                            lanes,
                            held,
                            vector_decay,
                            columns,
                        });
                        columns *= 2;
                    }
                }
                held *= 2;
            }
        }
        kernels
    }
}

/// The inputs of [`Array::gated_delta_scan`].
#[derive(Clone, Copy, Debug)]
pub struct GatedDeltaScan<'a> {
    /// `[batch, sequence, heads, key_dim]`.
    pub query: &'a Array,
    /// `[batch, sequence, heads, key_dim]`.
    pub key: &'a Array,
    /// `[batch, sequence, heads, value_dim]`.
    pub value: &'a Array,
    /// `[batch, sequence, heads]`, or `[batch, sequence, heads, key_dim]`
    /// for one decay per key.
    pub log_decay: &'a Array,
    /// `[batch, sequence, heads]`.
    pub beta: &'a Array,
    /// F32 `[batch, heads, key_dim, value_dim]`; zeros when absent.
    pub state: Option<&'a Array>,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct ScanGeometry {
    batch: i64,
    sequence: i64,
    heads: i64,
    keys: i64,
    values: i64,
    q: [i64; 4],
    k: [i64; 4],
    v: [i64; 4],
    d: [i64; 4],
    b: [i64; 3],
    s: [i64; 4],
    q_type: i32,
    k_type: i32,
    v_type: i32,
    d_type: i32,
    b_type: i32,
    has_state: i32,
}

impl KernelValue for ScanGeometry {}

fn invalid(reason: String) -> Error {
    Error::InvalidArgument(format!("gated_delta_scan: {reason}"))
}

fn type_code(dtype: DType) -> Result<i32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        dtype => Err(Error::UnsupportedDType {
            op: "gated_delta_scan",
            dtype,
        }),
    }
}

/// The device's threads-per-block limit, queried from the runtime once per
/// device.
fn max_threads_per_block(ordinal: i32) -> Result<u32> {
    static LIMITS: OnceLock<Mutex<HashMap<i32, u32>>> = OnceLock::new();
    let mut limits = LIMITS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if let Some(&known) = limits.get(&ordinal) {
        return Ok(known);
    }
    let hip = crate::sys::hip()?;
    let mut value = 0;
    // SAFETY: valid out-pointer and attribute; the ordinal is that of an
    // opened device.
    hip_check(
        unsafe {
            hip.hipDeviceGetAttribute(
                &mut value,
                crate::sys::hipDeviceAttributeMaxThreadsPerBlock,
                ordinal,
            )
        },
        "hipDeviceGetAttribute",
    )?;
    let known = u32::try_from(value).unwrap_or(0);
    limits.insert(ordinal, known);
    Ok(known)
}

impl Array {
    /// The gated-delta recurrent scan over a sequence, in one launch: the
    /// new state (a fresh F32 `[batch, heads, key_dim, value_dim]` array,
    /// the view of key-minor storage described in the module
    /// documentation) and the per-position output (a fresh contiguous
    /// `[batch, sequence, heads, value_dim]` array of the query's dtype).
    ///
    /// Query, key, value, decay and beta are each F32, F16 or BF16 and are
    /// read through any strides (broadcast heads included); the optional
    /// state is F32 with any strides and is not modified. Decode is a
    /// sequence of one position; a sequence of zero positions returns a
    /// copy of the state (zeros when absent) and an empty output. The
    /// arithmetic is the rule of this module's documentation with `L` the
    /// device's wavefront size, so a scan split into consecutive calls,
    /// each continuing from the previous state, gives the same state and
    /// outputs bit for bit as one call over the whole sequence. Key widths
    /// above [`GATED_DELTA_MAX_HELD`] times the wavefront size are
    /// rejected.
    pub fn gated_delta_scan(stream: &Stream, scan: &GatedDeltaScan<'_>) -> Result<(Array, Array)> {
        let GatedDeltaScan {
            query,
            key,
            value,
            log_decay,
            beta,
            state,
        } = *scan;
        let [batch, sequence, heads, keys] = *query.shape() else {
            return Err(invalid(format!(
                "query must have four axes, got {:?}",
                query.shape()
            )));
        };
        let values = match *value.shape() {
            [b, s, h, v] if [b, s, h] == [batch, sequence, heads] => v,
            _ => {
                return Err(invalid(format!(
                    "value shape {:?} does not match query {:?}",
                    value.shape(),
                    query.shape()
                )))
            }
        };
        if key.shape() != query.shape() {
            return Err(invalid(format!(
                "key shape {:?} differs from query {:?}",
                key.shape(),
                query.shape()
            )));
        }
        let groups = [batch, sequence, heads];
        if beta.shape() != groups {
            return Err(invalid(format!(
                "beta shape {:?}, expected {groups:?}",
                beta.shape()
            )));
        }
        let vector_decay = log_decay.shape() == query.shape();
        if !vector_decay && log_decay.shape() != groups {
            return Err(invalid(format!(
                "decay shape {:?}, expected {groups:?} or {:?}",
                log_decay.shape(),
                query.shape()
            )));
        }
        let state_shape = [batch, heads, keys, values];
        if let Some(state) = state {
            if state.dtype() != DType::F32 {
                return Err(Error::DTypeMismatch {
                    op: "gated_delta_scan",
                    expected: DType::F32,
                    found: state.dtype(),
                });
            }
            if state.shape() != state_shape {
                return Err(invalid(format!(
                    "state shape {:?}, expected {state_shape:?}",
                    state.shape()
                )));
            }
            state.check_device(stream)?;
        }
        let codes = [
            type_code(query.dtype())?,
            type_code(key.dtype())?,
            type_code(value.dtype())?,
            type_code(log_decay.dtype())?,
            type_code(beta.dtype())?,
        ];
        for input in [query, key, value, log_decay, beta] {
            input.check_device(stream)?;
        }
        let device = stream.device();
        let lanes = device.info().warp_size;
        let kernel =
            GatedDeltaKernel::for_shape(lanes, keys, vector_decay)?.with_columns_for(values);
        let new_state = Self::empty_on(stream, DType::F32, &[batch, heads, values, keys])?;
        let output = Self::empty_on(stream, query.dtype(), &[batch, sequence, heads, values])?;
        let columns = batch
            .checked_mul(heads)
            .and_then(|n| n.checked_mul(values))
            .filter(|&n| i64::try_from(n).is_ok())
            .ok_or(Error::Overflow("gated_delta_scan columns"))?;
        if columns == 0 {
            return Ok((new_state.transpose(2, 3)?, output));
        }
        let max_threads = max_threads_per_block(device.ordinal())?;
        let wavefronts = columns / kernel.columns as usize;
        let per_block = WAVEFRONTS_PER_BLOCK
            .min(max_threads / lanes)
            .min(u32::try_from(wavefronts).unwrap_or(u32::MAX));
        if per_block == 0 {
            return Err(invalid(format!(
                "a wavefront of {lanes} exceeds {max_threads} threads per block"
            )));
        }
        let blocks = u32::try_from(wavefronts.div_ceil(per_block as usize))
            .map_err(|_| Error::Overflow("gated_delta_scan grid"))?;
        let strides4 = |array: &Array| -> [i64; 4] {
            let s = array.strides();
            [s[0], s[1], s[2], s[3]]
        };
        let decay_strides = if vector_decay {
            strides4(log_decay)
        } else {
            let s = log_decay.strides();
            [s[0], s[1], s[2], 0]
        };
        let geometry = ScanGeometry {
            batch: batch as i64,
            sequence: sequence as i64,
            heads: heads as i64,
            keys: keys as i64,
            values: values as i64,
            q: strides4(query),
            k: strides4(key),
            v: strides4(value),
            d: decay_strides,
            b: {
                let s = beta.strides();
                [s[0], s[1], s[2]]
            },
            s: state.map_or([0; 4], strides4),
            q_type: codes[0],
            k_type: codes[1],
            v_type: codes[2],
            d_type: codes[3],
            b_type: codes[4],
            has_state: i32::from(state.is_some()),
        };
        let (function, _) = device.load_kernel(kernel.source()?, &KernelCompiler::global())?;
        let offset = |array: &Array| {
            mul(
                array.layout.offset(),
                array.dtype.size(),
                "gated_delta_scan offset",
            )
        };
        let mut args = KernelArgs::new();
        args.buffer_at(&new_state.buffer, 0)?
            .buffer_at(&output.buffer, 0)?;
        for input in [query, key, value, log_decay, beta] {
            args.input_at(&input.buffer, offset(input)?)?;
        }
        match state {
            Some(state) => args.input_at(&state.buffer, offset(state)?)?,
            None => args.value(0u64),
        };
        args.value(geometry);
        let config = LaunchConfig {
            grid: [blocks, 1, 1],
            block: [per_block * lanes, 1, 1],
            shared_memory_bytes: 0,
        };
        // SAFETY: the kernel takes (out_state, out, query, key, value,
        // log_decay, beta, state, geometry). Wavefront `w` of the grid owns
        // the columns `w * wide + c < batch * heads * value_dim` (`c <
        // wide`, its columns per wavefront) and writes only their
        // elements of the two fresh outputs (the state `[batch, heads,
        // value_dim, key_dim]` and the output, both contiguous), of the
        // shapes the geometry gives; a wavefront past the last column
        // returns at once, and one with columns past the last reads its
        // first column for them and stores nothing for them. Inputs are
        // read only at indices inside their checked shapes through their
        // own strides, which an `Array` invariant keeps inside their
        // buffers; the state is read only when present. No shared memory.
        unsafe { function.launch(stream, config, &args)? };
        Ok((new_state.transpose(2, 3)?, output))
    }
}

const PROJECTED_BODY: &str = concat!(
    r#"#pragma clang fp contract(off)
struct saferocm_gdp {
    long long batch;
    long long sequence;
    long long heads;
    long long keys;
    long long values;
    long long m[3];
    long long u[3];
    long long d[3];
    long long bias_stride;
    long long transition_stride;
    long long s[4];
    long long key_width;
    long long repeats;
    float epsilon;
    float scale;
    int m_type;
    int u_type;
    int d_type;
    int bias_type;
    int transition_type;
    int has_state;
    int norm_lanes;
    int negative;
};
"#,
    gated_delta_helpers!(),
    r#"/* `v` rounded to an F32 (0), F16 (1) or BF16 (2) element and widened. */
__device__ inline float saferocm_gdp_round(float v, int type) {
    if (type == 1) {
        return (float)(_Float16)saferocm_gdn_float(v);
    }
    if (type == 2) {
        return saferocm_bf16_to_f32(saferocm_bf16_from_f32(v));
    }
    return v;
}
/* The sums of squares of the query and key rows (`keys` elements each) as
   the L2 normalization kernel accumulates them in `n` lanes (a power of two
   up to LANES): lane `l` folds the elements `l, l + n, ...` in ascending
   order into `-0`, then for `off = n / 2, ..., 1` lane `i < off` adds lane
   `i + off`'s partial, and lane 0 holds the total. With `n == LANES` the
   lane's elements are the ones it holds (element `lane + r * LANES` at `r`)
   and the merge is the butterfly of `saferocm_gdn_merge`, whose every lane
   ends with lane 0's total: at each round lane 0's partner is `off`, as in
   the tree. Otherwise the elements are loaded again and merged as the
   normalization kernel merges them. Both totals are returned to every lane
   in `sums`. */
__device__ inline void saferocm_gdp_squares(
    float (&sums)[2], const float (&q)[HELD], const float (&k)[HELD], const void* p,
    long long qb, long long kb, long long stride, int type, long long keys, int n, int lane)
{
    sums[0] = -0.0f;
    sums[1] = -0.0f;
    if (n == LANES) {
        _Pragma("unroll") for (int r = 0; r < HELD; ++r) {
            if (lane + (long long)r * LANES < keys) {
                sums[0] = sums[0] + q[r] * q[r];
                sums[1] = sums[1] + k[r] * k[r];
            }
        }
        _Pragma("unroll") for (int off = LANES / 2; off > 0; off >>= 1) {
            _Pragma("unroll") for (int c = 0; c < 2; ++c) {
                sums[c] = sums[c] + __shfl_xor(sums[c], off, LANES);
            }
        }
        return;
    }
    if (lane < n) {
        for (long long j = lane; j < keys; j += n) {
            const float x = saferocm_gdn_load(p, qb + j * stride, type);
            const float y = saferocm_gdn_load(p, kb + j * stride, type);
            sums[0] = sums[0] + x * x;
            sums[1] = sums[1] + y * y;
        }
    }
    for (int off = n >> 1; off > 0; off >>= 1) {
        _Pragma("unroll") for (int c = 0; c < 2; ++c) {
            const float other = __shfl_down(sums[c], off, n);
            if (lane < off) {
                sums[c] = sums[c] + other;
            }
        }
    }
    _Pragma("unroll") for (int c = 0; c < 2; ++c) {
        sums[c] = __shfl(sums[c], 0, LANES);
    }
}
/* The factor that normalizes the elements of a row with sum of squares
   `total`: the L2 normalization's divisor (LogTransition), or the inverse
   RMS of `rms_norm` with a unit scale, `epsilon` added to the mean of
   squares (NegativeTransition). */
__device__ inline float saferocm_gdp_factor(float total, const saferocm_gdp& g) {
    if (g.negative) {
        return 1.0f / sqrtf(total / (float)g.keys + g.epsilon);
    }
    return sqrtf(total + g.epsilon);
}
/* A query (`query`) or key element normalized by its row's `factor`:
   divided by it, a query then multiplied by the scale (LogTransition), or
   multiplied by it and then by the scale (NegativeTransition). */
__device__ inline float saferocm_gdp_normalize(
    float x, float factor, const saferocm_gdp& g, bool query)
{
    if (g.negative) {
        return (x * factor) * g.scale;
    }
    const float y = x / factor;
    return query ? y * g.scale : y;
}
__device__ inline void saferocm_gdp_fetch(
    saferocm_gdn_token& in, const saferocm_gdp& g, long long b, long long t, long long h,
    long long j0, int lane, const void* mixed, const void* update, const void* decay,
    const void* bias, const void* transition)
{
    const long long row = b * g.m[0] + t * g.m[1];
    const long long kh = h / g.repeats;
    const long long qb = row + kh * g.keys * g.m[2];
    const long long kb = row + (g.key_width + kh * g.keys) * g.m[2];
    _Pragma("unroll") for (int r = 0; r < HELD; ++r) {
        const long long i = lane + (long long)r * LANES;
        in.k[r] = 0.0f;
        in.q[r] = 0.0f;
        if (i < g.keys) {
            in.k[r] = saferocm_gdn_load(mixed, kb + i * g.m[2], g.m_type);
            in.q[r] = saferocm_gdn_load(mixed, qb + i * g.m[2], g.m_type);
        }
    }
    const long long vb = row + (2 * g.key_width + h * g.values) * g.m[2];
    _Pragma("unroll") for (int c = 0; c < WIDE; ++c) {
        in.v[c] = saferocm_gdn_load(mixed, vb + (j0 + c) * g.m[2], g.m_type);
    }
    const float u = saferocm_gdn_load(update, b * g.u[0] + t * g.u[1] + h * g.u[2], g.u_type);
    const float a = saferocm_gdn_load(decay, b * g.d[0] + t * g.d[1] + h * g.d[2], g.d_type)
                  + saferocm_gdn_load(bias, h * g.bias_stride, g.bias_type);
    float transition_value =
        saferocm_gdn_load(transition, h * g.transition_stride, g.transition_type);
    float sums[2];
    saferocm_gdp_squares(
        sums, in.q, in.k, mixed, qb, kb, g.m[2], g.m_type, g.keys, g.norm_lanes, lane);
    const float qf = saferocm_gdp_factor(sums[0], g);
    const float kf = saferocm_gdp_factor(sums[1], g);
    _Pragma("unroll") for (int r = 0; r < HELD; ++r) {
        if (lane + (long long)r * LANES < g.keys) {
            in.k[r] = saferocm_gdp_normalize(in.k[r], kf, g, false);
            in.q[r] = saferocm_gdp_normalize(in.q[r], qf, g, true);
        }
    }
    const float s = a * 1.0f;
    float softplus;
    if (s > 20.0f) {
        softplus = a;
    } else {
        softplus = log1pf(expf(s)) / 1.0f;
    }
    if (!g.negative) {
        transition_value = expf(transition_value) * -1.0f;
    }
    in.x[0] = softplus * transition_value;
    in.beta = saferocm_gdp_round(1.0f / (1.0f + expf(-u)), g.u_type);
}
/* Prepared rows (STAGE 1 writes them, STAGE 2 reads them): `qk` holds for each
   position and key head its normalized queries, then its normalized keys
   (`keys` each); `bx` holds for each position and value head beta, then the
   decay before its exponential (`x[0]` of the position's inputs). */
__device__ inline long long saferocm_gdp_qk_at(const saferocm_gdp& g, long long b, long long t,
                                              long long h)
{
    return ((b * g.sequence + t) * (g.heads / g.repeats) + h / g.repeats) * 2 * g.keys;
}
__device__ inline long long saferocm_gdp_bx_at(const saferocm_gdp& g, long long b, long long t,
                                              long long h)
{
    return ((b * g.sequence + t) * g.heads + h) * 2;
}
#if STAGE == 1
/* One wavefront per position and value head: the inputs `saferocm_gdp_fetch`
   gives a wavefront scanning that head, stored as prepared rows; the query
   and key rows by the first value head of each key head. */
extern "C" __global__ void ENTRY(
    float* qk, float* bx, const void* mixed, const void* update, const void* decay,
    const void* bias, const void* transition, const float* state, saferocm_gdp g)
{
    const int lane = threadIdx.x % LANES;
    const long long wave = (long long)blockIdx.x * (blockDim.x / LANES) + threadIdx.x / LANES;
    if (wave >= g.batch * g.sequence * g.heads) {
        return;
    }
    const long long h = wave % g.heads;
    const long long t = (wave / g.heads) % g.sequence;
    const long long b = wave / g.heads / g.sequence;
    saferocm_gdn_token in;
    saferocm_gdp_fetch(in, g, b, t, h, 0, lane, mixed, update, decay, bias, transition);
    if (h % g.repeats == 0) {
        const long long at = saferocm_gdp_qk_at(g, b, t, h);
        _Pragma("unroll") for (int r = 0; r < HELD; ++r) {
            const long long i = lane + (long long)r * LANES;
            if (i < g.keys) {
                qk[at + i] = in.q[r];
                qk[at + g.keys + i] = in.k[r];
            }
        }
    }
    if (lane == 0) {
        const long long at = saferocm_gdp_bx_at(g, b, t, h);
        bx[at] = in.beta;
        bx[at + 1] = in.x[0];
    }
}
#else
#if STAGE == 2
/* The inputs of one position from the prepared rows, the values from `mixed`. */
__device__ inline void saferocm_gdp_fetch_prepared(
    saferocm_gdn_token& in, const saferocm_gdp& g, long long b, long long t, long long h,
    long long j0, int lane, const void* mixed, const float* qk, const float* bx)
{
    const long long at = saferocm_gdp_qk_at(g, b, t, h);
    _Pragma("unroll") for (int r = 0; r < HELD; ++r) {
        const long long i = lane + (long long)r * LANES;
        in.k[r] = 0.0f;
        in.q[r] = 0.0f;
        if (i < g.keys) {
            in.q[r] = qk[at + i];
            in.k[r] = qk[at + g.keys + i];
        }
    }
    const long long vb = b * g.m[0] + t * g.m[1] + (2 * g.key_width + h * g.values) * g.m[2];
    _Pragma("unroll") for (int c = 0; c < WIDE; ++c) {
        in.v[c] = saferocm_gdn_load(mixed, vb + (j0 + c) * g.m[2], g.m_type);
    }
    const long long xb = saferocm_gdp_bx_at(g, b, t, h);
    in.beta = bx[xb];
    in.x[0] = bx[xb + 1];
}
/* With STAGE 2 `update` and `decay` are the prepared `qk` and `bx` rows. */
#define SAFEROCM_GDP_FETCH(in, t)                                                              \
    saferocm_gdp_fetch_prepared(in, g, b, t, h, j0, lane, mixed, (const float*)update,         \
                                (const float*)decay)
#else
#define SAFEROCM_GDP_FETCH(in, t)                                                              \
    saferocm_gdp_fetch(in, g, b, t, h, j0, lane, mixed, update, decay, bias, transition)
#endif
extern "C" __global__ void ENTRY(
    float* out_state, float* out, const void* mixed, const void* update, const void* decay,
    const void* bias, const void* transition, const float* state, saferocm_gdp g)
{
    const int lane = threadIdx.x % LANES;
    const long long wave = (long long)blockIdx.x * (blockDim.x / LANES) + threadIdx.x / LANES;
    const long long per_head = g.values / WIDE;
    if (wave >= g.batch * g.heads * per_head) {
        return;
    }
    const long long j0 = (wave % per_head) * WIDE;
    const long long h = (wave / per_head) % g.heads;
    const long long b = wave / per_head / g.heads;
    float s[WIDE][HELD];
    _Pragma("unroll") for (int c = 0; c < WIDE; ++c) {
        _Pragma("unroll") for (int r = 0; r < HELD; ++r) {
            const long long i = lane + (long long)r * LANES;
            s[c][r] = 0.0f;
            if (g.has_state && i < g.keys) {
                s[c][r] = state[b * g.s[0] + h * g.s[1] + i * g.s[2] + (j0 + c) * g.s[3]];
            }
        }
    }
    saferocm_gdn_token cur;
    saferocm_gdn_token next;
    if (g.sequence > 0) {
        SAFEROCM_GDP_FETCH(cur, 0);
    }
    for (long long t = 0; t < g.sequence; ++t) {
        if (t + 1 < g.sequence) {
            SAFEROCM_GDP_FETCH(next, t + 1);
        }
        const float decay_value = saferocm_gdn_exp(cur.x[0]);
        float acc[WIDE];
        _Pragma("unroll") for (int c = 0; c < WIDE; ++c) {
            acc[c] = 0.0f;
            _Pragma("unroll") for (int r = 0; r < HELD; ++r) {
                if (lane + (long long)r * LANES < g.keys) {
                    s[c][r] = s[c][r] * decay_value;
                    acc[c] = acc[c] + s[c][r] * cur.k[r];
                }
            }
        }
        saferocm_gdn_merge(acc);
        _Pragma("unroll") for (int c = 0; c < WIDE; ++c) {
            const float d = (cur.v[c] - acc[c]) * cur.beta;
            acc[c] = 0.0f;
            _Pragma("unroll") for (int r = 0; r < HELD; ++r) {
                if (lane + (long long)r * LANES < g.keys) {
                    s[c][r] = s[c][r] + cur.k[r] * d;
                    acc[c] = acc[c] + s[c][r] * cur.q[r];
                }
            }
        }
        saferocm_gdn_merge(acc);
        if (lane == 0) {
            const long long at = ((b * g.sequence + t) * g.heads + h) * g.values + j0;
            _Pragma("unroll") for (int c = 0; c < WIDE; ++c) {
                float o = acc[c];
                if (g.negative) {
                    o = o * g.scale;
                }
                out[at + c] = o;
            }
        }
        if (t + 1 < g.sequence) {
            cur = next;
        }
    }
    _Pragma("unroll") for (int c = 0; c < WIDE; ++c) {
        _Pragma("unroll") for (int r = 0; r < HELD; ++r) {
            const long long i = lane + (long long)r * LANES;
            if (i < g.keys) {
                out_state[((b * g.heads + h) * g.values + j0 + c) * g.keys + i] = s[c][r];
            }
        }
    }
}
#endif
"#
);

/// Sequences of at least this many positions run the projected scan as two
/// launches (see [`Array::projected_gated_delta_scan`]); shorter ones, decode
/// steps among them, in one.
pub const PROJECTED_PREPARED_ROWS: usize = 2;

/// One instantiation of the projected scan kernel
/// ([`Array::projected_gated_delta_scan`]): the wavefront size, the state
/// entries each lane holds per column and the columns of one head a
/// wavefront scans side by side, as for [`GatedDeltaKernel`] with one decay
/// per head, and whether it scans prepared rows (the second of two
/// launches) or prepares each position itself (one launch).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ProjectedGatedDeltaKernel {
    pub lanes: u32,
    pub held: u32,
    pub columns: u32,
    pub prepared: bool,
}

impl ProjectedGatedDeltaKernel {
    /// The one-launch kernel for `keys` key elements and `values` value
    /// columns per head on a device of wavefront size `lanes`.
    pub fn for_shape(lanes: u32, keys: usize, values: usize) -> Result<Self> {
        let scan = GatedDeltaKernel::for_shape(lanes, keys, false)?.with_columns_for(values);
        Ok(Self {
            lanes,
            held: scan.held,
            columns: scan.columns,
            prepared: false,
        })
    }

    fn instantiate(&self, stage: i64, columns: u32) -> Result<&'static KernelSource> {
        static TABLE: OnceLock<SourceTable> = OnceLock::new();
        instantiated(
            &TABLE,
            PROJECTED_BODY,
            "saferocm_projected_gated_delta",
            &[
                ("LANES", TemplateArg::Int(i64::from(self.lanes))),
                ("HELD", TemplateArg::Int(i64::from(self.held))),
                ("VECTOR", TemplateArg::Int(0)),
                ("WIDE", TemplateArg::Int(i64::from(columns))),
                ("STAGE", TemplateArg::Int(stage)),
            ],
        )
    }

    /// The scan kernel source, instantiated once per process.
    pub fn source(&self) -> Result<&'static KernelSource> {
        self.instantiate(if self.prepared { 2 } else { 0 }, self.columns)
    }

    /// The source of the kernel that prepares the rows a prepared scan
    /// reads (the first of the two launches; it does not depend on the
    /// columns).
    pub fn preparation_source(&self) -> Result<&'static KernelSource> {
        self.instantiate(1, 1)
    }

    /// Every instantiation for wavefronts of 32 and 64 lanes, both forms,
    /// for ahead-of-time compilation.
    pub fn catalogue() -> Vec<ProjectedGatedDeltaKernel> {
        GatedDeltaKernel::catalogue()
            .into_iter()
            .filter(|kernel| !kernel.vector_decay)
            .flat_map(|kernel| {
                [false, true].map(|prepared| Self {
                    lanes: kernel.lanes,
                    held: kernel.held,
                    columns: kernel.columns,
                    prepared,
                })
            })
            .collect()
    }
}

/// The convention of [`Array::projected_gated_delta_scan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProjectedGatedDeltaArithmetic {
    /// Query and key divided by `sqrt(s + epsilon)` with `s` their sum of
    /// squares, the query then multiplied by the scale, and the decay's
    /// transition `-exp(transition)`.
    LogTransition,
    /// Query and key normalized by [`Array::rms_norm`] with a unit scale
    /// and epsilon `epsilon / key_dim` (`x * (1 / sqrt(s / key_dim +
    /// epsilon / key_dim))`), then multiplied by the scale, the decay's
    /// transition the stored value, and the output multiplied by the scale.
    NegativeTransition,
}

/// The inputs of [`Array::projected_gated_delta_scan`].
#[derive(Clone, Copy, Debug)]
pub struct ProjectedGatedDeltaScan<'a> {
    /// `[batch, sequence, 2 * key_heads * key_dim + value_heads *
    /// value_dim]`: queries, keys, then values, each head-major.
    pub mixed: &'a Array,
    /// `[batch, sequence, value_heads]`, before the sigmoid.
    pub update: &'a Array,
    /// `[batch, sequence, value_heads]`, before the bias and softplus.
    pub decay: &'a Array,
    /// `[value_heads]`.
    pub decay_bias: &'a Array,
    /// `[value_heads]`.
    pub transition: &'a Array,
    /// F32 `[batch, value_heads, key_dim, value_dim]`; zeros when absent.
    pub state: Option<&'a Array>,
    pub key_heads: usize,
    pub key_dim: usize,
    pub value_heads: usize,
    pub value_dim: usize,
    pub epsilon: f32,
    pub arithmetic: ProjectedGatedDeltaArithmetic,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct ProjectedGeometry {
    batch: i64,
    sequence: i64,
    heads: i64,
    keys: i64,
    values: i64,
    m: [i64; 3],
    u: [i64; 3],
    d: [i64; 3],
    bias_stride: i64,
    transition_stride: i64,
    s: [i64; 4],
    key_width: i64,
    repeats: i64,
    epsilon: f32,
    scale: f32,
    m_type: i32,
    u_type: i32,
    d_type: i32,
    bias_type: i32,
    transition_type: i32,
    has_state: i32,
    norm_lanes: i32,
    negative: i32,
}

impl KernelValue for ProjectedGeometry {}

impl Array {
    /// The gated-delta scan of [`Array::gated_delta_scan`] on a mixer's
    /// projected inputs, with their preprocessing; `None` when the
    /// normalization ([`Array::l2_normalize`] or [`Array::rms_norm`] in
    /// [`ReduceOrder::Auto`](super::ReduceOrder::Auto)) reduces a row of
    /// `key_dim` elements in more lanes than a wavefront has.
    ///
    /// A sequence shorter than `PROJECTED_PREPARED_ROWS` runs in one
    /// launch, whose wavefronts each prepare every position's inputs for the
    /// columns they scan. A longer one runs in two: the first prepares each
    /// position's inputs once per head, with the same operations, in
    /// parallel over the positions, into scratch rows; the second scans
    /// them. A wavefront of the second computes on exactly the values a
    /// wavefront of the one launch would, so both forms give the same
    /// results.
    ///
    /// For finite values the result equals, bit for bit, this composition
    /// of separate launches (NaN results stay NaN): the query and key heads of `mixed` widened to F32 and
    /// normalized by [`Array::l2_normalize`] without `floor` for
    /// [`ProjectedGatedDeltaArithmetic::LogTransition`], the query then
    /// multiplied by `scale = 1 / sqrt(key_dim)`, or for
    /// [`ProjectedGatedDeltaArithmetic::NegativeTransition`] normalized by
    /// [`Array::rms_norm`] with a unit scale and epsilon `epsilon /
    /// key_dim` (an F32 division) and both multiplied by `scale`; both
    /// expanded so that value head `h` reads key head `h / (value_heads /
    /// key_heads)`;
    /// the values sliced from `mixed`; `beta` the sigmoid `1 / (1 +
    /// exp(-u))` of the update rounded to its dtype; the decay `softplus(d +
    /// bias) * transition` in F32 with `transition` or `-exp(transition)`
    /// for `LogTransition` and the softplus of [`Array::softplus`] at
    /// `beta = 1`; [`Array::gated_delta_scan`] on those; and for
    /// `NegativeTransition` the F32 output multiplied by `scale`. The
    /// output is F32 `[batch, sequence, value_heads, value_dim]`; the state
    /// is as [`Array::gated_delta_scan`] returns it. Inputs are F32, F16 or
    /// BF16, each of its own dtype, read through any strides. Batch and
    /// sequence must be nonempty. The effective normalization epsilon must
    /// be finite and positive, including after division for `NegativeTransition`.
    pub fn projected_gated_delta_scan(
        stream: &Stream,
        scan: &ProjectedGatedDeltaScan<'_>,
    ) -> Result<Option<(Array, Array)>> {
        let ProjectedGatedDeltaScan {
            mixed,
            update,
            decay,
            decay_bias,
            transition,
            state,
            key_heads,
            key_dim,
            value_heads,
            value_dim,
            epsilon,
            arithmetic,
        } = *scan;
        if key_heads == 0 || value_heads == 0 || key_dim == 0 || value_dim == 0 {
            return Err(invalid("projected scan heads must be nonzero".into()));
        }
        if !value_heads.is_multiple_of(key_heads) {
            return Err(invalid(format!(
                "{value_heads} value heads do not expand {key_heads} key heads"
            )));
        }
        let epsilon = match arithmetic {
            ProjectedGatedDeltaArithmetic::LogTransition => epsilon,
            ProjectedGatedDeltaArithmetic::NegativeTransition => epsilon / key_dim as f32,
        };
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(invalid(
                "normalization epsilon must be finite and positive".into(),
            ));
        }
        let op = "projected_gated_delta_scan width";
        let key_width = mul(key_heads, key_dim, op)?;
        let width = add(mul(2, key_width, op)?, mul(value_heads, value_dim, op)?, op)?;
        let [batch, sequence, mixed_width] = *mixed.shape() else {
            return Err(invalid(format!(
                "mixed input must have three axes, got {:?}",
                mixed.shape()
            )));
        };
        if batch == 0 || sequence == 0 {
            return Err(invalid(
                "projected scan requires nonempty batch and sequence".into(),
            ));
        }
        if mixed_width != width {
            return Err(invalid(format!(
                "mixed input width {mixed_width}, expected {width}"
            )));
        }
        let groups = [batch, sequence, value_heads];
        for (name, input) in [("update", update), ("decay", decay)] {
            if input.shape() != groups {
                return Err(invalid(format!(
                    "{name} shape {:?}, expected {groups:?}",
                    input.shape()
                )));
            }
        }
        for (name, input) in [("decay bias", decay_bias), ("transition", transition)] {
            if input.shape() != [value_heads] {
                return Err(invalid(format!(
                    "{name} shape {:?}, expected [{value_heads}]",
                    input.shape()
                )));
            }
        }
        let state_shape = [batch, value_heads, key_dim, value_dim];
        if let Some(state) = state {
            if state.dtype() != DType::F32 {
                return Err(Error::DTypeMismatch {
                    op: "projected_gated_delta_scan",
                    expected: DType::F32,
                    found: state.dtype(),
                });
            }
            if state.shape() != state_shape {
                return Err(invalid(format!(
                    "state shape {:?}, expected {state_shape:?}",
                    state.shape()
                )));
            }
            state.check_device(stream)?;
        }
        let inputs = [mixed, update, decay, decay_bias, transition];
        let mut codes = [0; 5];
        for (code, input) in codes.iter_mut().zip(inputs) {
            *code = type_code(input.dtype())?;
            input.check_device(stream)?;
        }
        let device = stream.device();
        let lanes = device.info().warp_size;
        let (norm_lanes, _) =
            super::reduce::single_pass_lanes(device, key_dim as u64, super::ReduceOrder::Auto)?;
        if norm_lanes > lanes {
            return Ok(None);
        }
        let kernel = ProjectedGatedDeltaKernel::for_shape(lanes, key_dim, value_dim)?;
        let new_state = Self::empty_on(
            stream,
            DType::F32,
            &[batch, value_heads, value_dim, key_dim],
        )?;
        let output = Self::empty_on(
            stream,
            DType::F32,
            &[batch, sequence, value_heads, value_dim],
        )?;
        let columns = batch
            .checked_mul(value_heads)
            .and_then(|n| n.checked_mul(value_dim))
            .filter(|&n| i64::try_from(n).is_ok())
            .ok_or(Error::Overflow("projected_gated_delta_scan columns"))?;
        let max_threads = max_threads_per_block(device.ordinal())?;
        let wavefronts = columns / kernel.columns as usize;
        let per_block = WAVEFRONTS_PER_BLOCK
            .min(max_threads / lanes)
            .min(u32::try_from(wavefronts).unwrap_or(u32::MAX));
        if per_block == 0 {
            return Err(invalid(format!(
                "a wavefront of {lanes} exceeds {max_threads} threads per block"
            )));
        }
        let blocks = u32::try_from(wavefronts.div_ceil(per_block as usize))
            .map_err(|_| Error::Overflow("projected_gated_delta_scan grid"))?;
        let strides3 = |array: &Array| -> [i64; 3] {
            let s = array.strides();
            [s[0], s[1], s[2]]
        };
        let geometry = ProjectedGeometry {
            batch: batch as i64,
            sequence: sequence as i64,
            heads: value_heads as i64,
            keys: key_dim as i64,
            values: value_dim as i64,
            m: strides3(mixed),
            u: strides3(update),
            d: strides3(decay),
            bias_stride: decay_bias.strides()[0],
            transition_stride: transition.strides()[0],
            s: state.map_or([0; 4], |state| {
                let s = state.strides();
                [s[0], s[1], s[2], s[3]]
            }),
            key_width: key_width as i64,
            repeats: (value_heads / key_heads) as i64,
            epsilon,
            scale: (key_dim as f32).sqrt().recip(),
            m_type: codes[0],
            u_type: codes[1],
            d_type: codes[2],
            bias_type: codes[3],
            transition_type: codes[4],
            has_state: i32::from(state.is_some()),
            norm_lanes: norm_lanes as i32,
            negative: i32::from(arithmetic == ProjectedGatedDeltaArithmetic::NegativeTransition),
        };
        let offset = |array: &Array| {
            mul(
                array.layout.offset(),
                array.dtype.size(),
                "projected_gated_delta_scan offset",
            )
        };
        let mut args = KernelArgs::new();
        args.buffer_at(&new_state.buffer, 0)?
            .buffer_at(&output.buffer, 0)?;
        // Kept to the end of the call: the prepared rows of a two-launch scan.
        let mut prepared = None;
        if sequence >= PROJECTED_PREPARED_ROWS {
            let kernel = ProjectedGatedDeltaKernel {
                prepared: true,
                ..kernel
            };
            let op = "projected_gated_delta_scan prepared rows";
            let rows = mul(batch, sequence, op)?;
            let qk = Self::empty_on(stream, DType::F32, &[mul(rows, 2 * key_width, op)?])?;
            let bx = Self::empty_on(stream, DType::F32, &[mul(rows, 2 * value_heads, op)?])?;
            let waves = mul(rows, value_heads, op)?;
            let prepare_block = WAVEFRONTS_PER_BLOCK
                .min(max_threads / lanes)
                .min(u32::try_from(waves).unwrap_or(u32::MAX));
            let prepare_blocks = u32::try_from(waves.div_ceil(prepare_block as usize))
                .map_err(|_| Error::Overflow("projected_gated_delta_scan grid"))?;
            let mut prepare = KernelArgs::new();
            prepare.buffer_at(&qk.buffer, 0)?.buffer_at(&bx.buffer, 0)?;
            for input in inputs {
                prepare.input_at(&input.buffer, offset(input)?)?;
            }
            prepare.value(0u64).value(geometry);
            let (function, _) =
                device.load_kernel(kernel.preparation_source()?, &KernelCompiler::global())?;
            let config = LaunchConfig {
                grid: [prepare_blocks, 1, 1],
                block: [prepare_block * lanes, 1, 1],
                shared_memory_bytes: 0,
            };
            // SAFETY: the kernel takes (qk, bx, mixed, update, decay, bias,
            // transition, unused state, geometry). Wavefront `w` of the grid
            // prepares position and value head `w < batch * sequence *
            // value_heads` and writes only that pair's two `bx` elements and,
            // for the first value head of a key head, that key head's `2 *
            // key_dim` `qk` elements, inside the two fresh contiguous F32
            // arrays sized for every pair; a wavefront past the last pair
            // returns at once. Inputs are read as by the one-launch kernel
            // below (for column 0 of the head). No shared memory.
            unsafe { function.launch(stream, config, &prepare)? };
            args.input_at(&mixed.buffer, offset(mixed)?)?
                .input_at(&qk.buffer, 0)?
                .input_at(&bx.buffer, 0)?
                .input_at(&decay_bias.buffer, offset(decay_bias)?)?
                .input_at(&transition.buffer, offset(transition)?)?;
            prepared = Some((kernel, qk, bx));
        } else {
            for input in inputs {
                args.input_at(&input.buffer, offset(input)?)?;
            }
        }
        match state {
            Some(state) => args.input_at(&state.buffer, offset(state)?)?,
            None => args.value(0u64),
        };
        args.value(geometry);
        let scan = prepared.as_ref().map_or(kernel, |(kernel, _, _)| *kernel);
        let (function, _) = device.load_kernel(scan.source()?, &KernelCompiler::global())?;
        let config = LaunchConfig {
            grid: [blocks, 1, 1],
            block: [per_block * lanes, 1, 1],
            shared_memory_bytes: 0,
        };
        // SAFETY: the kernel takes (out_state, out, mixed, update, decay,
        // bias, transition, state, geometry), and for prepared rows the
        // `qk` and `bx` arrays the first launch writes in place of update
        // and decay, read at the elements of the positions and heads the
        // geometry gives. Wavefront `w` of the grid
        // owns the columns `w * wide + c < batch * value_heads * value_dim`
        // and writes only their elements of the two fresh contiguous F32
        // outputs (the state `[batch, value_heads, value_dim, key_dim]` and
        // the output), of the shapes the geometry gives; a wavefront past
        // the last column returns at once. Inputs are read only at indices
        // inside their checked shapes through their own strides (the
        // query and key rows `< key_width` and the values from `2 *
        // key_width` inside the checked width of `mixed`), which an `Array`
        // invariant keeps inside their buffers; the state is read only when
        // present. No shared memory.
        unsafe { function.launch(stream, config, &args)? };
        drop(prepared);
        Ok(Some((new_state.transpose(2, 3)?, output)))
    }
}
