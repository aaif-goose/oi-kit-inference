//! RMS normalization whose sum of squares follows a fixed cascade of four
//! chains of eight lanes, in one launch.
//!
//! The order is that of the neutral reference cascade for eight lanes
//! (`cascaded_sum_squares::<8>` of `oi-kit-inference-nn`), so a row gives
//! the reference's sum bit for bit. With `n` features, `v = n / 8` vectors
//! of eight elements and `s = v / 4` steps of four vectors, element
//! `(4i + p) * 8 + l` of step `i < s` belongs to chain `p` and lane `l`.
//! Each of the 32 `(p, l)` accumulators adds the squares of its elements
//! in ascending `i` into a level-0 sum and carries it into three further
//! levels: after every `c = 2^max(4, ceil(log2 s) / 4)` steps, level 0 is
//! added to level 1 and cleared, and level `k` is added to level `k + 1`
//! and cleared while the step count is a multiple of `c^(k + 1)`, for `k`
//! up to 2. Steps after the last multiple of `c` add into level 0, and
//! the levels merge as `((l0 + l1) + l2) + l3`. The squares of vectors
//! `4s .. v` then add, in ascending order, into chain 0, chains 1 to 3 add
//! into chain 0 one after another, and the row's sum is the squares of
//! the `n mod 8` trailing elements, in ascending order from `+0`, followed
//! by lanes 0 to 7. Every product and sum rounds to `float` on its own.
//!
//! The level-0 sums of the blocks of `c` steps, and of the steps after the
//! last block, each start from `+0` and depend on nothing else, so one
//! group of `32 w` threads normalizes one row and computes `w` of them per
//! accumulator at a time, with thread `32k + 8p + l` summing the `k`-th of
//! those `w` blocks of accumulator `(p, l)`; `w` follows from the row count
//! and the device's resident threads. Thread `8p + l` then carries the
//! block sums of its accumulator into the levels in ascending order, the
//! group's first thread forms the row's sum and the inverse root, and every
//! thread of the group writes outputs. The operations and their order are
//! those above whatever `w` is.

use std::sync::OnceLock;

use crate::device::Device;
use crate::dtype::DType;
use crate::error::{mul, Error, Result};
use crate::kernel::{
    KernelArgs, KernelCompiler, KernelSource, KernelValue, LaunchConfig, TemplateArg,
};
use crate::kernels::{instantiated, SourceTable};
use crate::stream::Stream;

use super::{blocks_per_multiprocessor, eight_wavefronts, Array, MAX_RANK};

/// The input dtypes of [`Array::rms_norm_cascaded`].
pub const CASCADED_RMS_DTYPES: [DType; 4] = [DType::F32, DType::F16, DType::BF16, DType::F64];

/// Accumulators of one row: four chains of eight lanes.
const ACCUMULATORS: u64 = 32;

/// The kernel of [`Array::rms_norm_cascaded`] for one input dtype and
/// weight dtype (the input dtype without a weight).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CascadedRmsKernel {
    pub dtype: DType,
    pub weight: DType,
    pub scaled: bool,
}

impl CascadedRmsKernel {
    /// The kernel source, instantiated once per process.
    pub fn source(&self) -> Result<&'static KernelSource> {
        check_dtypes(self.dtype, self.weight)?;
        static TABLE: OnceLock<SourceTable> = OnceLock::new();
        instantiated(
            &TABLE,
            CASCADE_BODY,
            "saferocm_rms_norm_cascaded",
            &[
                ("T", TemplateArg::Type(self.dtype)),
                ("W", TemplateArg::Type(self.weight)),
                (
                    "KIND",
                    TemplateArg::Int(i64::from(self.dtype == DType::F64)),
                ),
                (
                    "WKIND",
                    TemplateArg::Int(i64::from(self.weight == DType::F64)),
                ),
                ("SCALED", TemplateArg::Int(i64::from(self.scaled))),
            ],
        )
    }

    /// Every instantiation, for ahead-of-time compilation.
    pub fn catalogue() -> Vec<CascadedRmsKernel> {
        let mut kernels = Vec::new();
        for dtype in CASCADED_RMS_DTYPES {
            kernels.push(Self {
                dtype,
                weight: dtype,
                scaled: false,
            });
            for weight in weights(dtype) {
                kernels.push(Self {
                    dtype,
                    weight,
                    scaled: true,
                });
            }
        }
        kernels
    }
}

/// The weight dtypes for inputs of `dtype`: F32, F16 and BF16, and F64 for
/// F64 inputs.
fn weights(dtype: DType) -> Vec<DType> {
    let mut weights = vec![DType::F32, DType::F16, DType::BF16];
    if dtype == DType::F64 {
        weights.push(DType::F64);
    }
    weights
}

fn check_dtypes(dtype: DType, weight: DType) -> Result<()> {
    const OP: &str = "rms_norm_cascaded";
    if !CASCADED_RMS_DTYPES.contains(&dtype) {
        return Err(Error::UnsupportedDType { op: OP, dtype });
    }
    if weight != dtype && !weights(dtype).contains(&weight) {
        return Err(Error::UnsupportedDType {
            op: OP,
            dtype: weight,
        });
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct CascadeGeometry {
    /// Leading dimensions and the input's strides over them, padded in
    /// front with size 1.
    dims: [i64; MAX_RANK - 1],
    strides: [i64; MAX_RANK - 1],
    feature_stride: i64,
    weight_stride: i64,
    rows: i64,
    n: i64,
    epsilon: f32,
    /// Threads normalizing one row, a multiple of 32.
    row_threads: i32,
}

impl KernelValue for CascadeGeometry {}

const CASCADE_BODY: &str = r#"
#pragma clang fp contract(off)
/* The value as a rounded `float`: the empty assembly keeps the compiler
   from converting an unrounded product straight to a 16-bit float. */
__device__ inline float saferocm_float(float v) {
    __asm__ volatile("" : "+v"(v));
    return v;
}
#if KIND == 1
typedef double R;
#define LOAD(x) ((float)(x))
#define STORE(v) ((T)(v))
#define ROUND(v) ((double)(v))
#else
typedef float R;
#define LOAD(x) T_TO_F32(x)
#define STORE(v) T_FROM_F32(saferocm_float(v))
#define ROUND(v) T_TO_F32(STORE(v))
#endif
#if WKIND == 1
#define WVAL(x) ((R)(x))
#else
#define WVAL(x) ((R)ROUND(W_TO_F32(x)))
#endif
#define SAFEROCM_LANES 8
#define SAFEROCM_CHAINS 4
#define SAFEROCM_ROW (SAFEROCM_LANES * SAFEROCM_CHAINS)
/* Carries the level-0 sum of block `q` of an accumulator into its levels,
   or takes it as level 0 when it is the steps after the last block. */
__device__ inline void saferocm_carry(
    long long q, float sum, long long blocks, long long chunk,
    unsigned long long mask1, unsigned long long mask2,
    float& l0, float& l1, float& l2, float& l3)
{
    if (q < blocks) {
        l1 = l1 + sum;
        const unsigned long long index = (unsigned long long)((q + 1) * chunk);
        if ((index & mask1) == 0) {
            l2 = l2 + l1;
            l1 = 0.0f;
            if ((index & mask2) == 0) {
                l3 = l3 + l2;
                l2 = 0.0f;
            }
        }
    } else {
        l0 = sum;
    }
}
struct saferocm_cascade {
    long long dims[7];
    long long strides[7];
    long long feature_stride;
    long long weight_stride;
    long long rows;
    long long n;
    float epsilon;
    int row_threads;
};
extern "C" __global__ void ENTRY(
    T* out, const T* in, const W* weight, saferocm_cascade g)
{
    extern __shared__ float saferocm_partial[];
    const int threads = g.row_threads;
    const int per_block = blockDim.x / threads;
    const int slot = threadIdx.x / threads;
    const int t = threadIdx.x % threads;
    const int width = threads / SAFEROCM_ROW;
    float* partial = saferocm_partial + slot * threads;
    float* inverses = saferocm_partial + per_block * threads;
    const int c = t % SAFEROCM_ROW;
    const int p = c / SAFEROCM_LANES;
    const int lane = c % SAFEROCM_LANES;
    const long long vectors = g.n / SAFEROCM_LANES;
    const long long steps = vectors / SAFEROCM_CHAINS;
    int log = 0;
    while (log < 64 && (1ull << log) < (unsigned long long)steps) {
        ++log;
    }
    const int power = log / 4 > 4 ? log / 4 : 4;
    const long long chunk = 1ll << power;
    const unsigned long long mask1 = (unsigned long long)(chunk - 1) << power;
    const unsigned long long mask2 = (unsigned long long)(chunk - 1) << (2 * power);
    const long long blocks = steps / chunk;
    const long long sums = blocks + (blocks * chunk < steps ? 1 : 0);
    for (long long first = (long long)blockIdx.x * per_block; first < g.rows;
         first += (long long)gridDim.x * per_block) {
        const long long v = first + slot;
        const bool active = v < g.rows;
        long long base = 0;
        if (active) {
            long long rest = v;
            _Pragma("unroll") for (int d = 6; d >= 0; --d) {
                if (g.dims[d] != 1) {
                    const long long idx = rest % g.dims[d];
                    rest = rest / g.dims[d];
                    base += idx * g.strides[d];
                }
            }
        }
        const T* row = in + base;
        const long long fs = g.feature_stride;
        float l0 = 0.0f;
        float l1 = 0.0f;
        float l2 = 0.0f;
        float l3 = 0.0f;
        for (long long pass = 0; pass < sums; pass += width) {
            const long long k = pass + t / SAFEROCM_ROW;
            if (active && k < sums) {
                long long index = k * chunk;
                const long long end = index + chunk < steps ? index + chunk : steps;
                float sum = 0.0f;
                for (; index < end; ++index) {
                    const float x = LOAD(row[((index * SAFEROCM_CHAINS + p) * SAFEROCM_LANES + lane) * fs]);
                    sum = sum + x * x;
                }
                if (width == 1) {
                    saferocm_carry(k, sum, blocks, chunk, mask1, mask2, l0, l1, l2, l3);
                } else {
                    partial[t] = sum;
                }
            }
            if (width == 1) {
                continue;
            }
            __syncthreads();
            if (active && t < SAFEROCM_ROW) {
                const long long last = pass + width < sums ? pass + width : sums;
                for (long long q = pass; q < last; ++q) {
                    saferocm_carry(q, partial[(q - pass) * SAFEROCM_ROW + t], blocks, chunk,
                                   mask1, mask2, l0, l1, l2, l3);
                }
            }
            __syncthreads();
        }
        if (active && t < SAFEROCM_ROW) {
            l0 = l0 + l1;
            l0 = l0 + l2;
            l0 = l0 + l3;
            if (p == 0) {
                for (long long vector = steps * SAFEROCM_CHAINS; vector < vectors; ++vector) {
                    const float x = LOAD(row[(vector * SAFEROCM_LANES + lane) * fs]);
                    l0 = l0 + x * x;
                }
            }
            partial[t] = l0;
        }
        __syncthreads();
        if (active && t == 0) {
            float sum = 0.0f;
            for (long long j = vectors * SAFEROCM_LANES; j < g.n; ++j) {
                const float x = LOAD(row[j * fs]);
                sum = sum + x * x;
            }
            for (int l = 0; l < SAFEROCM_LANES; ++l) {
                float lane_sum = partial[l];
                for (int q = 1; q < SAFEROCM_CHAINS; ++q) {
                    lane_sum = lane_sum + partial[q * SAFEROCM_LANES + l];
                }
                sum = sum + lane_sum;
            }
            inverses[slot] = 1.0f / sqrtf(sum / (float)g.n + g.epsilon);
        }
        __syncthreads();
        if (active) {
            const float inverse = inverses[slot];
            for (long long j = t; j < g.n; j += threads) {
                const float y = LOAD(row[j * fs]) * inverse;
#if SCALED
                const R scaled = (R)ROUND(y) * WVAL(weight[j * g.weight_stride]);
                out[v * g.n + j] = STORE(scaled);
#else
                out[v * g.n + j] = STORE(y);
#endif
            }
        }
        __syncthreads();
    }
}
"#;

/// Block sums each accumulator of `rows` rows of `n` features computes at
/// a time: all of them, while the rows' threads fit in what the device
/// holds at once and each row's threads in one block.
fn width(n: u64, rows: u64, device: &Device) -> u64 {
    let steps = n / 8 / 4;
    let log = u64::from(u64::BITS - steps.saturating_sub(1).leading_zeros());
    let chunk = 1u64 << (log / 4).max(4);
    let sums = steps.div_ceil(chunk);
    let info = device.info();
    let resident =
        u64::from(info.multiprocessor_count) * u64::from(info.max_threads_per_multiprocessor);
    let limit = (resident / rows.max(1)).min(u64::from(info.limits.max_threads_per_block));
    sums.min(limit / ACCUMULATORS).max(1)
}

/// `value` as a launch parameter of type `T`.
fn launch_extent<T: TryFrom<u64>>(value: u64, what: &str) -> Result<T> {
    T::try_from(value).map_err(|_| {
        Error::InvalidArgument(format!("rms_norm_cascaded: {value} {what} out of range"))
    })
}

impl Array {
    /// RMS normalization over the last axis, as a new contiguous array of
    /// the same shape and dtype (F32, F16, BF16 or F64) in one launch, with
    /// the input read through any strides, whose sum of squares follows
    /// the eight-lane cascade described in this module.
    ///
    /// The input is converted to `float` (also an F64 input), and the sum
    /// of squares `q` of a row of `n` features gives `r = 1 / sqrt(q / n +
    /// epsilon)` and `y = x * r` in `float`. Without a weight the output
    /// is `y` rounded once to the input dtype. With a weight (shape
    /// `[features]`, any stride, F32, F16 or BF16, or also F64 for an F64
    /// input), `y` is rounded to the input dtype and multiplied by the
    /// weight converted to the input dtype, and the product is rounded
    /// once more (in `float`, or in `double` for an F64 input).
    pub fn rms_norm_cascaded(
        &self,
        stream: &Stream,
        weight: Option<&Array>,
        epsilon: f32,
    ) -> Result<Array> {
        const OP: &str = "rms_norm_cascaded";
        let kernel = CascadedRmsKernel {
            dtype: self.dtype,
            weight: weight.map_or(self.dtype, |w| w.dtype),
            scaled: weight.is_some(),
        };
        check_dtypes(kernel.dtype, kernel.weight)?;
        self.check_device(stream)?;
        let rank = self.rank();
        if rank == 0 {
            return Err(Error::InvalidArgument(format!(
                "{OP}: a scalar has no feature axis"
            )));
        }
        if !epsilon.is_finite() {
            return Err(Error::InvalidArgument(format!(
                "{OP}: epsilon must be finite"
            )));
        }
        let n = self.shape()[rank - 1];
        if let Some(weight) = weight {
            weight.check_device(stream)?;
            if weight.shape() != [n] {
                return Err(Error::InvalidArgument(format!(
                    "{OP}: the weight must have shape [{n}], got {:?}",
                    weight.shape()
                )));
            }
        }
        let source = kernel.source()?;
        let out = Array::empty_on(stream, self.dtype, self.shape())?;
        if out.element_count() == 0 {
            return Ok(out);
        }
        let device = stream.device();
        let rows = (out.element_count() / n) as u64;
        let row_threads = ACCUMULATORS * width(n as u64, rows, device);
        let mut geometry = CascadeGeometry {
            dims: [1; MAX_RANK - 1],
            feature_stride: self.strides()[rank - 1],
            weight_stride: weight.map_or(0, |w| w.strides()[0]),
            rows: rows as i64,
            n: n as i64,
            epsilon,
            row_threads: launch_extent(row_threads, "threads per row")?,
            ..CascadeGeometry::default()
        };
        let lead = MAX_RANK - rank;
        for d in 0..rank - 1 {
            geometry.dims[lead + d] = self.shape()[d] as i64;
            geometry.strides[lead + d] = self.strides()[d];
        }
        let (function, _) = device.load_kernel(source, &KernelCompiler::global())?;
        let mut args = KernelArgs::new();
        args.buffer_at(&out.buffer, 0)?.input_at(
            &self.buffer,
            mul(
                self.layout.offset(),
                self.dtype.size(),
                "cascade input offset",
            )?,
        )?;
        match weight {
            Some(weight) => args.input_at(
                &weight.buffer,
                mul(
                    weight.layout.offset(),
                    weight.dtype.size(),
                    "cascade weight offset",
                )?,
            )?,
            None => args.value(0u64),
        };
        args.value(geometry);
        let rows_per_block = (u64::from(eight_wavefronts(device)) / row_threads).clamp(1, rows);
        let block = rows_per_block * row_threads;
        let blocks = rows
            .div_ceil(rows_per_block)
            .clamp(1, u64::from(blocks_per_multiprocessor(device, 32)));
        let config = LaunchConfig {
            grid: [launch_extent(blocks, "blocks")?, 1, 1],
            block: [launch_extent(block, "threads per block")?, 1, 1],
            shared_memory_bytes: launch_extent((block + rows_per_block) * 4, "shared memory")?,
        };
        // SAFETY: the kernel takes (out, in, weight, geometry). It writes
        // elements `0..rows * n` of `out`, a fresh contiguous array of that
        // many elements; it reads the input at the positions of its shape
        // through its own strides (an `Array` invariant keeps them in the
        // buffer), and the weight, checked to have shape `[n]`, at
        // `f * stride` for `f < n`. The shared memory holds one partial sum
        // per thread of the block, then one inverse root per row of the
        // block; `block` is a multiple of `row_threads`.
        unsafe { function.launch(stream, config, &args)? };
        Ok(out)
    }
}
