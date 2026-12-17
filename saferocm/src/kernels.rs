//! Kernel sources shipped with the crate and their safe launchers.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use crate::completion::Completion;
use crate::device::Device;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::kernel::{
    KernelArgs, KernelCompiler, KernelSource, KernelTemplate, LaunchConfig, TemplateArg,
    MAX_GRID_YZ,
};
use crate::memory::DeviceBuffer;
use crate::stream::Stream;
use crate::sync::lock;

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
    const long long row = (long long)blockIdx.y * TILE + ty;
    const long long col = (long long)blockIdx.x * TILE + tx;
    const long long z = blockIdx.z;
    const T* ab = a + z * a_batch;
    const T* bb = b + z * b_batch;
    T* cb = c + z * c_batch;
    ACC acc = 0;
    for (long long t = 0; t < k; t += TILE) {
        const long long ak = t + tx;
        const long long bk = t + ty;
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

pub(crate) type SourceTable = Mutex<
    HashMap<Box<[(&'static str, TemplateArg)]>, &'static KernelSource, crate::kernel::FastBuild>,
>;

/// Instantiates `template` once per parameter set for the process. A
/// lookup of an instantiated set allocates nothing.
pub(crate) fn instantiated(
    table: &'static OnceLock<SourceTable>,
    template: &str,
    base: &str,
    params: &[(&'static str, TemplateArg)],
) -> Result<&'static KernelSource> {
    let mut table = lock(table.get_or_init(Default::default));
    if let Some(source) = table.get(params) {
        return Ok(source);
    }
    let source: &'static KernelSource = Box::leak(Box::new(
        KernelTemplate::new(base, template).instantiate(params)?,
    ));
    table.insert(params.into(), source);
    Ok(source)
}

/// The most lanes [`merge_steps`] merges.
pub(crate) const MERGE_LANES: u32 = 32;

/// The pairwise merge of up to [`MERGE_LANES`] lanes as straight-line
/// kernel code: step `idx` computes the partial sums `acc` of lane `idx`
/// with its low bits reversed (`SAFEROCM_LEAF(idx)`, `values` sums of type
/// `ty` at once), then adds them to the sums completed before it, as a
/// binary counter carries, in `stack` (`ty stack[6][values]`). Taking the
/// lanes in that order, this adds lane `i + s` to lane `i` for `s = lanes
/// / 2, ..., 1`, and leaves the merged sums in `stack[0]`. Steps from
/// `lanes` (a power of two) on are skipped. Every index is a constant, so
/// the stack stays in registers.
pub(crate) fn merge_steps(lanes: &str, values: &str, ty: &str) -> String {
    let mut text = String::new();
    for idx in 0..MERGE_LANES {
        let depth = idx.count_ones();
        let merges = (idx + 1).trailing_zeros();
        text.push_str(&format!(
            "if ({idx} < {lanes}) {{ SAFEROCM_LEAF({idx}) \
             _Pragma(\"unroll\") for (int x_ = 0; x_ < {values}; ++x_) {{ {ty} cur_ = acc[x_];"
        ));
        for merge in 0..merges {
            text.push_str(&format!(" cur_ = stack[{}][x_] + cur_;", depth - 1 - merge));
        }
        text.push_str(&format!(" stack[{}][x_] = cur_; }} }}\n", depth - merges));
    }
    text
}

/// The dtypes of the fallback GEMM kernel: [`DType::GEMM`] and F64.
pub(crate) const FALLBACK_GEMM_DTYPES: [DType; 4] =
    [DType::F32, DType::F16, DType::BF16, DType::F64];

/// The edge of the square output tile each fallback GEMM block computes
/// (`TILE` in the kernel source).
pub(crate) const FALLBACK_GEMM_TILE: usize = 16;

/// The fallback GEMM kernel instantiated for `dtype`.
pub(crate) fn gemm_fallback_source(dtype: DType) -> Result<&'static KernelSource> {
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
/// checks: the matrix-product and convolution kernels of
/// [`crate::array::LinalgKernel::catalogue`], the packed block kernels
/// of [`crate::array::PackedKernel::catalogue`] and the gated-delta scan
/// kernels of [`crate::array::GatedDeltaKernel::catalogue`] and
/// [`crate::array::ProjectedGatedDeltaKernel::catalogue`], the causal
/// convolution kernels of [`crate::array::CausalConvKernel::catalogue`] and
/// the block-FP8 kernels of [`crate::array::BlockFp8Kernel::catalogue`].
pub fn shipped_sources() -> Result<Vec<&'static KernelSource>> {
    let mut sources = Vec::new();
    for kernel in crate::array::LinalgKernel::catalogue() {
        sources.push(kernel.source()?);
    }
    for kernel in crate::array::PackedKernel::catalogue() {
        sources.push(kernel.source()?);
    }
    for kernel in crate::array::GatedDeltaKernel::catalogue() {
        sources.push(kernel.source()?);
    }
    for kernel in crate::array::ProjectedGatedDeltaKernel::catalogue() {
        sources.push(kernel.source()?);
    }
    for kernel in crate::array::CausalConvKernel::catalogue() {
        sources.push(kernel.source()?);
    }
    for kernel in crate::array::BlockFp8Kernel::catalogue() {
        sources.push(kernel.source()?);
    }
    Ok(sources)
}

/// The matrix instruction kernels of `order` (see [`crate::MatrixOrder`]),
/// for ahead-of-time compilation checks on the processors of that order
/// only: other processors may not have the instruction.
pub fn matrix_order_sources(order: crate::MatrixOrder) -> Result<Vec<&'static KernelSource>> {
    crate::wmma::sources(order)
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
    let tiles = |extent: usize, what| {
        u32::try_from(extent.div_ceil(FALLBACK_GEMM_TILE)).map_err(|_| Error::Overflow(what))
    };
    let config = LaunchConfig {
        grid: [
            tiles(gemm.n, "gemm grid x")?.max(1),
            tiles(gemm.m, "gemm grid y")?.max(1),
            u32::try_from(gemm.batch)
                .ok()
                .filter(|&z| z <= MAX_GRID_YZ)
                .ok_or(Error::Overflow("gemm batch grid"))?,
        ],
        block: [FALLBACK_GEMM_TILE as u32, FALLBACK_GEMM_TILE as u32, 1],
        shared_memory_bytes: 0,
    };
    if config.grid[1] > MAX_GRID_YZ {
        return Err(Error::Overflow("gemm grid y"));
    }
    let (function, _) =
        device.load_kernel(gemm_fallback_source(gemm.dtype)?, &KernelCompiler::global())?;
    let mut args = KernelArgs::new();
    args.input_at(gemm.a.0, gemm.a.1)?
        .input_at(gemm.b.0, gemm.b.1)?
        .buffer_at(gemm.c.0, gemm.c.1)?;
    match gemm.bias {
        Some((buffer, offset)) => args.input_at(buffer, offset)?,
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
