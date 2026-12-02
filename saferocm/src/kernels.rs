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

/// Row-major batched GEMM with float accumulation, one 16x16 output tile per
/// block. Operand element `(i, p)` of batch `z` lives at
/// `z * stride + i * row_stride + p * col_stride`, which expresses both
/// transposed and untransposed operands.
const GEMM_TEMPLATE: &str = r#"
#define TILE 16
extern "C" __global__ void ENTRY(
    const T* a, const T* b, T* c,
    int m, int n, int k,
    long long a_row, long long a_col, long long b_row, long long b_col,
    long long stride_a, long long stride_b, long long stride_c,
    float alpha, float beta)
{
    __shared__ float a_tile[TILE][TILE + 1];
    __shared__ float b_tile[TILE][TILE + 1];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty;
    const int col = blockIdx.x * TILE + tx;
    const long long z = blockIdx.z;
    const T* ab = a + z * stride_a;
    const T* bb = b + z * stride_b;
    T* cb = c + z * stride_c;
    float acc = 0.0f;
    for (int t = 0; t < k; t += TILE) {
        const int ak = t + tx;
        const int bk = t + ty;
        a_tile[ty][tx] = (row < m && ak < k)
            ? T_TO_F32(ab[(long long)row * a_row + (long long)ak * a_col]) : 0.0f;
        b_tile[ty][tx] = (bk < k && col < n)
            ? T_TO_F32(bb[(long long)bk * b_row + (long long)col * b_col]) : 0.0f;
        __syncthreads();
        for (int p = 0; p < TILE; ++p) {
            acc += a_tile[ty][p] * b_tile[p][tx];
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        const long long index = (long long)row * n + col;
        const float previous = beta != 0.0f ? T_TO_F32(cb[index]) : 0.0f;
        cb[index] = T_FROM_F32(alpha * acc + beta * previous);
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

/// The fallback GEMM kernel instantiated for `dtype`.
pub fn gemm_fallback_source(dtype: DType) -> Result<&'static KernelSource> {
    if !DType::GEMM.contains(&dtype) {
        return Err(Error::InvalidArgument(format!(
            "GEMM does not support {dtype}"
        )));
    }
    static TABLE: OnceLock<SourceTable> = OnceLock::new();
    instantiated(
        &TABLE,
        GEMM_TEMPLATE,
        "saferocm_gemm_fallback",
        &[("T", TemplateArg::Type(dtype))],
    )
}

/// Every kernel source the crate ships, for ahead-of-time compilation
/// checks: AXPY for F32 and the GEMM fallback for every GEMM dtype.
pub fn shipped_sources() -> Result<Vec<&'static KernelSource>> {
    let mut sources = vec![axpy_source(DType::F32)?];
    for dtype in DType::GEMM {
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

/// Operand geometry for [`launch_gemm_fallback`], already validated.
pub(crate) struct FallbackGemm<'a> {
    pub dtype: DType,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub batch: usize,
    pub a: (&'a DeviceBuffer, [i64; 3]),
    pub b: (&'a DeviceBuffer, [i64; 3]),
    pub c: (&'a DeviceBuffer, i64),
    pub alpha: f32,
    pub beta: f32,
}

pub(crate) fn launch_gemm_fallback(
    device: &Device,
    stream: &Stream,
    compiler: &KernelCompiler,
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
    let (function, _) = device.load_kernel(gemm_fallback_source(gemm.dtype)?, compiler)?;
    let mut args = KernelArgs::new();
    args.buffer(gemm.a.0)
        .buffer(gemm.b.0)
        .buffer(gemm.c.0)
        .value(int(gemm.m, "gemm m")?)
        .value(int(gemm.n, "gemm n")?)
        .value(int(gemm.k, "gemm k")?)
        .value(gemm.a.1[0])
        .value(gemm.a.1[1])
        .value(gemm.b.1[0])
        .value(gemm.b.1[1])
        .value(gemm.a.1[2])
        .value(gemm.b.1[2])
        .value(gemm.c.1)
        .value(gemm.alpha)
        .value(gemm.beta);
    // SAFETY: the arguments match the template's signature, and the caller
    // validated every operand extent against its buffer.
    unsafe { function.launch(stream, config, &args) }
}
