//! Kernel sources shipped with the crate and their safe launchers.

use crate::completion::Completion;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::kernel::{
    check_extent, CacheOutcome, DType, KernelArgs, KernelCompiler, KernelSource, LaunchConfig,
};
use crate::memory::DeviceBuffer;
use crate::stream::Stream;

const AXPY_F32: &str = r#"
extern "C" __global__ void saferocm_axpy_f32(float* y, const float* x, float a, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = a * x[i] + y[i];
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
            ? TO_F32(ab[(long long)row * a_row + (long long)ak * a_col]) : 0.0f;
        b_tile[ty][tx] = (bk < k && col < n)
            ? TO_F32(bb[(long long)bk * b_row + (long long)col * b_col]) : 0.0f;
        __syncthreads();
        for (int p = 0; p < TILE; ++p) {
            acc += a_tile[ty][p] * b_tile[p][tx];
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        const long long index = (long long)row * n + col;
        const float previous = beta != 0.0f ? TO_F32(cb[index]) : 0.0f;
        cb[index] = FROM_F32(alpha * acc + beta * previous);
    }
}
"#;

/// The `y = a * x + y` smoke kernel for `f32`.
pub fn axpy_f32_source() -> KernelSource {
    KernelSource::new("saferocm_axpy_f32", AXPY_F32)
}

/// The fallback GEMM kernel instantiated for `dtype`.
pub fn gemm_fallback_source(dtype: DType) -> KernelSource {
    KernelSource::instantiate(
        "saferocm_gemm_fallback",
        dtype.name(),
        dtype.template_prelude(),
        GEMM_TEMPLATE,
    )
}

/// Every kernel source the crate ships, for ahead-of-time compilation checks.
pub fn shipped_sources() -> Vec<KernelSource> {
    std::iter::once(axpy_f32_source())
        .chain(DType::ALL.into_iter().map(gemm_fallback_source))
        .collect()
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
    let (function, outcome) = stream.device().load_kernel(&axpy_f32_source(), compiler)?;
    let mut args = KernelArgs::new();
    args.buffer(y).buffer(x).scalar(a).scalar(count);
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
    let (function, _) = device.load_kernel(&gemm_fallback_source(gemm.dtype), compiler)?;
    let mut args = KernelArgs::new();
    args.buffer(gemm.a.0)
        .buffer(gemm.b.0)
        .buffer(gemm.c.0)
        .scalar(int(gemm.m, "gemm m")?)
        .scalar(int(gemm.n, "gemm n")?)
        .scalar(int(gemm.k, "gemm k")?)
        .scalar(gemm.a.1[0])
        .scalar(gemm.a.1[1])
        .scalar(gemm.b.1[0])
        .scalar(gemm.b.1[1])
        .scalar(gemm.a.1[2])
        .scalar(gemm.b.1[2])
        .scalar(gemm.c.1)
        .scalar(gemm.alpha)
        .scalar(gemm.beta);
    // SAFETY: the arguments match the template's signature, and the caller
    // validated every operand extent against its buffer.
    unsafe { function.launch(stream, config, &args) }
}
