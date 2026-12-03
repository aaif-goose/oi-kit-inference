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

use crate::completion::Completion;
use crate::device::Device;
use crate::dtype::DType;
use crate::error::{mul, Error, Result};
use crate::gemm::{Operand, Problem};
use crate::kernel::{
    KernelArgs, KernelCompiler, KernelSource, KernelValue, LaunchConfig, TemplateArg,
};
use crate::kernels::{instantiated, SourceTable, FALLBACK_GEMM_DTYPES};
use crate::stream::Stream;

/// Bytes of one chunk: one 16-byte load.
const CHUNK_BYTES: usize = 16;

const GEMV_TEMPLATE: &str = r#"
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
/* The documented fold of one output's products for lane `lane`: its
   chunks in ascending order. Groups of up to UNROLL complete chunks are
   loaded before they are folded in; a final partial chunk (the last chunk
   of the row, when `k` is not a multiple of CHUNK) comes last. */
__device__ inline ACC saferocm_dot(
    const T* wr, const T* xr, const saferocm_gemv& g, int lane, long long chunks)
{
    ACC acc = -(ACC)0;
    const long long complete = g.k / CHUNK;
    const long long step = g.lanes;
    for (long long c = lane; c < complete; c += UNROLL * step) {
        saferocm_raw wv[UNROLL];
        saferocm_raw xv[UNROLL];
        _Pragma("unroll") for (int u = 0; u < UNROLL; ++u) {
            const long long p = (c + u * step) * CHUNK;
            if (c + u * step < complete) {
                wv[u] = SAFEROCM_CHUNK(wr + p * g.w_col, g.w_col);
                xv[u] = SAFEROCM_CHUNK(xr + p * g.x_stride, g.x_stride);
            }
        }
        _Pragma("unroll") for (int u = 0; u < UNROLL; ++u) {
            if (c + u * step < complete) {
                _Pragma("unroll") for (int i = 0; i < CHUNK; ++i) {
                    acc = FMA(LOAD(xv[u].t[i]), LOAD(wv[u].t[i]), acc);
                }
            }
        }
    }
    if (complete < chunks && lane == complete % step) {
        const long long p = complete * CHUNK;
        const int count = (int)(g.k - p);
        const saferocm_raw wv = saferocm_scalar_load(wr + p * g.w_col, g.w_col, count);
        const saferocm_raw xv = saferocm_scalar_load(xr + p * g.x_stride, g.x_stride, count);
        _Pragma("unroll") for (int i = 0; i < CHUNK; ++i) {
            if (i < count) {
                acc = FMA(LOAD(xv.t[i]), LOAD(wv.t[i]), acc);
            }
        }
    }
    return acc;
}
__device__ inline void saferocm_store(
    T* y, const T* bias, const saferocm_gemv& g, long long z, long long j, ACC acc)
{
    T* out = y + z * g.y_batch + j * g.y_stride;
    ACC v = (ACC)g.alpha * acc;
    if (g.beta != 0.0f) {
        v = v + (ACC)g.beta * LOAD(*out);
    }
    if (bias != nullptr) {
        v = v + LOAD(bias[j * g.bias_stride]);
    }
    *out = STORE(v);
}
extern "C" __global__ void ENTRY(
    T* y, const T* x, const T* w, const T* bias, saferocm_gemv g)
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
            ACC acc = saferocm_dot(w + z * g.w_batch + j * g.w_row, x + z * g.x_batch, g, lane, chunks);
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
            acc = saferocm_dot(w + z * g.w_batch + j * g.w_row, x + z * g.x_batch, g, lane, chunks);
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

/// The matrix-vector kernel instantiated for `dtype` (F32, F16, BF16 or
/// F64), with 16-byte loads of complete chunks when `vector` (operands
/// with unit `k` strides and 16-byte aligned chunks) or element loads
/// through any strides.
pub(crate) fn gemv_source(dtype: DType, vector: bool) -> Result<&'static KernelSource> {
    if !FALLBACK_GEMM_DTYPES.contains(&dtype) {
        return Err(Error::InvalidArgument(format!(
            "the matrix-vector kernel does not support {dtype}"
        )));
    }
    static TABLE: OnceLock<SourceTable> = OnceLock::new();
    instantiated(
        &TABLE,
        GEMV_TEMPLATE,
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
    let outputs_per_batch = if problem.m == 1 { problem.n } else { problem.m };
    let outputs = mul(outputs_per_batch, problem.batch, "matrix-vector outputs")?;
    let to_i64 = |value: usize| i64::try_from(value).map_err(|_| Error::Overflow("matrix-vector"));
    let row_outputs = if problem.m == 1 { problem.n } else { 1 };
    let lanes = lanes(dtype, row_outputs as u64, problem.k as u64);
    let block = block_threads(device);
    let (x, x_stride) = map.x;
    let (w, w_k, w_out) = map.w;
    let address = |operand: &Operand<'_>| -> Result<usize> {
        mul(operand.offset, size, "matrix-vector operand offset")
    };
    let aligned = |operand: &Operand<'_>, extents: &[(usize, i64)]| -> Result<bool> {
        let start = operand.buffer.device_ptr() + address(operand)?;
        Ok(start.is_multiple_of(CHUNK_BYTES)
            && extents.iter().all(|&(extent, stride)| {
                extent <= 1 || (stride.unsigned_abs() as usize * size).is_multiple_of(CHUNK_BYTES)
            }))
    };
    let w_vector = w_k == 1 && aligned(w, &[(outputs_per_batch, w_out), (problem.batch, w.batch)])?;
    let x_vector = x_stride == 1 && aligned(x, &[(problem.batch, x.batch)])?;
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
    let (function, _) = device.load_kernel(
        gemv_source(dtype, w_vector && x_vector)?,
        &KernelCompiler::global(),
    )?;
    let mut args = KernelArgs::new();
    args.buffer_at(problem.c.buffer, address(&problem.c)?)?
        .input_at(x.buffer, address(x)?)?
        .input_at(w.buffer, address(w)?)?;
    match problem.bias {
        Some((buffer, offset)) => args.input_at(buffer, mul(offset, size, "bias offset")?)?,
        None => args.value(0u64),
    };
    args.value(geometry);
    let per_block = u64::from(block / lanes);
    let blocks = (outputs as u64)
        .div_ceil(per_block)
        .clamp(1, u64::from(device.info().multiprocessor_count.max(1)) * 32);
    let accumulator = if dtype == DType::F64 { 8 } else { 4 };
    let config = LaunchConfig {
        grid: [blocks as u32, 1, 1],
        block: [block, 1, 1],
        shared_memory_bytes: if wave_merge { 0 } else { block * accumulator },
    };
    // SAFETY: the kernel takes (y, x, w, bias, geometry). The problem's
    // invariants keep every element it addresses (`x` at `z * x_batch + p *
    // x_stride`, `W` at `z * w_batch + j * w_row + p * w_col`, `y` at `z *
    // y_batch + j * y_stride` and the bias at `j * bias_stride` for `z <
    // batch`, `j < outputs per batch`, `p < k`) within its buffer, and `y`
    // addresses each element once without overlapping the inputs. 16-byte
    // loads are used only where the pointer of every such chunk is 16-byte
    // aligned. The shared memory holds one accumulator per thread.
    let completion = unsafe { function.launch(stream, config, &args)? };
    Ok((completion, lanes))
}
