//! Kernel sources shipped with the crate and their safe launchers.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use crate::completion::Completion;
use crate::device::Device;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::kernel::{
    check_extent, CacheOutcome, KernelArgs, KernelCompiler, KernelSource, KernelTemplate,
    LaunchConfig, TemplateArg,
};
use crate::memory::DeviceBuffer;
use crate::stream::Stream;
use crate::sync::lock;

const AXPY_TEMPLATE: &str = r#"
extern "C" __global__ void ENTRY(T* y, const T* x, float a, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = T_FROM_F32(a * T_TO_F32(x[i]) + T_TO_F32(y[i]));
    }
}
"#;

/// Strided batched GEMM, one 16x16 output tile per block. Operand element
/// `(i, p)` of batch `z` lives at `z * batch + i * row + p * col`, which
/// expresses transposed, strided and broadcast operands alike. 16- and
/// 32-bit types accumulate in `float`, F64 in `double`: an output folds its
/// products in ascending `k` with one fused multiply-add each from `0`;
/// then `v = alpha * acc`, `v = v + beta * c` and `v = v + bias[col]`, each
/// rounded in the accumulator type, and `v` is rounded once to the output
/// dtype. `c` is not read when `beta` is 0, and a null `bias` adds nothing.
const GEMM_TEMPLATE: &str = r#"
#pragma clang fp contract(off)
#define TILE 16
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
extern "C" __global__ void ENTRY(
    const T* a, const T* b, T* c, const T* bias,
    int m, int n, int k,
    long long a_row, long long a_col, long long a_batch,
    long long b_row, long long b_col, long long b_batch,
    long long c_row, long long c_col, long long c_batch,
    float alpha, float beta)
{
    __shared__ ACC a_tile[TILE][TILE + 1];
    __shared__ ACC b_tile[TILE][TILE + 1];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty;
    const int col = blockIdx.x * TILE + tx;
    const long long z = blockIdx.z;
    const T* ab = a + z * a_batch;
    const T* bb = b + z * b_batch;
    T* cb = c + z * c_batch;
    ACC acc = 0;
    for (int t = 0; t < k; t += TILE) {
        const int ak = t + tx;
        const int bk = t + ty;
        a_tile[ty][tx] = (row < m && ak < k)
            ? LOAD(ab[(long long)row * a_row + (long long)ak * a_col]) : (ACC)0;
        b_tile[ty][tx] = (bk < k && col < n)
            ? LOAD(bb[(long long)bk * b_row + (long long)col * b_col]) : (ACC)0;
        __syncthreads();
        for (int p = 0; p < TILE; ++p) {
            acc = FMA(a_tile[ty][p], b_tile[p][tx], acc);
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        const long long index = (long long)row * c_row + (long long)col * c_col;
        ACC value = (ACC)alpha * acc;
        if (beta != 0.0f) {
            value = value + (ACC)beta * LOAD(cb[index]);
        }
        if (bias != nullptr) {
            value = value + LOAD(bias[col]);
        }
        cb[index] = STORE(value);
    }
}
"#;

pub(crate) type SourceTable = Mutex<HashMap<Vec<(String, TemplateArg)>, &'static KernelSource>>;

/// Instantiates `template` once per parameter set for the process.
pub(crate) fn instantiated(
    table: &'static OnceLock<SourceTable>,
    template: &str,
    base: &str,
    params: &[(&str, TemplateArg)],
) -> Result<&'static KernelSource> {
    let key: Vec<(String, TemplateArg)> = params
        .iter()
        .map(|(name, arg)| ((*name).to_owned(), *arg))
        .collect();
    let mut table = lock(table.get_or_init(Default::default));
    if let Some(source) = table.get(&key) {
        return Ok(source);
    }
    let source: &'static KernelSource = Box::leak(Box::new(
        KernelTemplate::new(base, template).instantiate(params)?,
    ));
    table.insert(key, source);
    Ok(source)
}

/// The `y = a * x + y` kernel for `dtype`.
pub fn axpy_source(dtype: DType) -> Result<&'static KernelSource> {
    static TABLE: OnceLock<SourceTable> = OnceLock::new();
    instantiated(
        &TABLE,
        AXPY_TEMPLATE,
        "saferocm_axpy",
        &[("T", TemplateArg::Type(dtype))],
    )
}

/// The dtypes of the fallback GEMM kernel: [`DType::GEMM`] and F64.
pub const FALLBACK_GEMM_DTYPES: [DType; 4] = [DType::F32, DType::F16, DType::BF16, DType::F64];

/// The fallback GEMM kernel instantiated for `dtype`.
pub fn gemm_fallback_source(dtype: DType) -> Result<&'static KernelSource> {
    if !FALLBACK_GEMM_DTYPES.contains(&dtype) {
        return Err(Error::InvalidArgument(format!(
            "GEMM does not support {dtype}"
        )));
    }
    static TABLE: OnceLock<SourceTable> = OnceLock::new();
    instantiated(
        &TABLE,
        GEMM_TEMPLATE,
        "saferocm_gemm_fallback",
        &[
            ("T", TemplateArg::Type(dtype)),
            ("F64", TemplateArg::Int(i64::from(dtype == DType::F64))),
        ],
    )
}

/// Every kernel source the crate ships, for ahead-of-time compilation
/// checks: AXPY for F32 and the GEMM fallback for every dtype it supports.
pub fn shipped_sources() -> Result<Vec<&'static KernelSource>> {
    let mut sources = vec![axpy_source(DType::F32)?];
    for dtype in FALLBACK_GEMM_DTYPES {
        sources.push(gemm_fallback_source(dtype)?);
    }
    Ok(sources)
}

/// Computes `y[i] = a * x[i] + y[i]` for the first `n` `f32` elements.
pub fn axpy_f32(
    stream: &Stream,
    compiler: &KernelCompiler,
    a: f32,
    x: &DeviceBuffer,
    y: &DeviceBuffer,
    n: usize,
) -> Result<(Completion, CacheOutcome)> {
    check_extent(x.len(), 0, n, 4)?;
    check_extent(y.len(), 0, n, 4)?;
    let count = u32::try_from(n).map_err(|_| Error::Overflow("axpy element count"))?;
    let (function, outcome) = stream
        .device()
        .load_kernel(axpy_source(DType::F32)?, compiler)?;
    let mut args = KernelArgs::new();
    args.buffer(y).buffer(x).value(a).value(count);
    // SAFETY: the arguments match the kernel signature and both buffers hold
    // at least `n` floats, the only elements the kernel touches.
    let completion = unsafe { function.launch(stream, LaunchConfig::linear(n, 256)?, &args)? };
    Ok((completion, outcome))
}

/// Operand geometry for [`launch_gemm_fallback`]: each operand is a buffer,
/// a byte offset and its row, column and batch strides in elements.
pub(crate) struct FallbackGemm<'a> {
    pub dtype: DType,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub batch: usize,
    pub a: (&'a DeviceBuffer, usize, [i64; 3]),
    pub b: (&'a DeviceBuffer, usize, [i64; 3]),
    pub c: (&'a DeviceBuffer, usize, [i64; 3]),
    pub bias: Option<(&'a DeviceBuffer, usize)>,
    pub alpha: f32,
    pub beta: f32,
}

/// Launches the fallback kernel; the caller guarantees that every element
/// the geometry addresses lies within its buffer and that `c` addresses
/// each element once without overlapping the inputs.
pub(crate) fn launch_gemm_fallback(
    device: &Device,
    stream: &Stream,
    gemm: FallbackGemm<'_>,
) -> Result<Completion> {
    let int = |value: usize, what| i32::try_from(value).map_err(|_| Error::Overflow(what));
    let tiles =
        |extent: usize, what| u32::try_from(extent.div_ceil(16)).map_err(|_| Error::Overflow(what));
    let config = LaunchConfig {
        grid: [
            tiles(gemm.n, "gemm grid x")?.max(1),
            tiles(gemm.m, "gemm grid y")?.max(1),
            u32::try_from(gemm.batch)
                .ok()
                .filter(|&z| z <= 65_535)
                .ok_or(Error::Overflow("gemm batch grid"))?,
        ],
        block: [16, 16, 1],
        shared_memory_bytes: 0,
    };
    if config.grid[1] > 65_535 {
        return Err(Error::Overflow("gemm grid y"));
    }
    let (function, _) =
        device.load_kernel(gemm_fallback_source(gemm.dtype)?, &KernelCompiler::global())?;
    let mut args = KernelArgs::new();
    args.buffer_at(gemm.a.0, gemm.a.1)?
        .buffer_at(gemm.b.0, gemm.b.1)?
        .buffer_at(gemm.c.0, gemm.c.1)?;
    match gemm.bias {
        Some((buffer, offset)) => args.buffer_at(buffer, offset)?,
        None => args.value(0u64),
    };
    args.value(int(gemm.m, "gemm m")?)
        .value(int(gemm.n, "gemm n")?)
        .value(int(gemm.k, "gemm k")?);
    for strides in [gemm.a.2, gemm.b.2, gemm.c.2] {
        args.value(strides[0]).value(strides[1]).value(strides[2]);
    }
    args.value(gemm.alpha).value(gemm.beta);
    // SAFETY: the arguments match the template's signature, and the caller
    // guarantees every addressed element lies within its buffer.
    unsafe { function.launch(stream, config, &args) }
}
