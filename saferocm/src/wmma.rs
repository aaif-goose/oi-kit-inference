//! F16 and BF16 products in a matrix instruction order ([`MatrixOrder`]),
//! whose steps and rounding points the crate README defines ("Matrix
//! instruction order").
//!
//! Lanes: operand A holds the activation rows (row `r` of a 16x16 tile on
//! lane `r % 16`), operand B the weight's rows (output `j` on lane `j %
//! 16`); lane half `h` holds `k = 16 s + 8 h .. + 7` of step `s`, and
//! accumulator element `v` of lane `l` is output row `8 (l / 16) + v`,
//! column `l % 16`. Values past `m`, `n` and `k` are zero in the
//! instruction and never stored.
//!
//! The kernels only decide which wavefront computes an output and how the
//! operands reach its registers; none splits `k` or merges partial sums.
//! The tiled kernel stages `k` 32 values at a time through shared memory
//! for many rows. Operands are read through their own signed strides, 16
//! bytes at a time where the `k` stride is 1 and row starts are 16-byte
//! aligned, element by element otherwise.

use std::sync::OnceLock;

use crate::completion::Completion;
use crate::device::{Device, MatrixOrder};
use crate::dtype::DType;
use crate::error::{mul, Error, Result};
use crate::gemm::{Operand, Problem, MATRIX_INSTRUCTION_DTYPES};
use crate::kernel::{
    KernelArgs, KernelCompiler, KernelSource, KernelValue, LaunchConfig, TemplateArg,
};
use crate::kernels::{instantiated, SourceTable};
use crate::stream::Stream;

/// Shared definitions: the operand vector and instruction of the dtype,
/// the operand loads and the store.
const WMMA_HEAD: &str = r#"
#pragma clang fp contract(off)
#if F16
typedef _Float16 saferocm_v8 __attribute__((ext_vector_type(8)));
#define SAFEROCM_WMMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c)
#define SAFEROCM_ELEMENT(x) (x)
#else
typedef short saferocm_v8 __attribute__((ext_vector_type(8)));
#define SAFEROCM_WMMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c)
#define SAFEROCM_ELEMENT(x) ((short)(x))
#endif
typedef float saferocm_f8 __attribute__((ext_vector_type(8)));
/* Keeps the compiler from converting an unrounded expression straight to a
   16-bit float, so the result is the `float` value rounded once. */
__device__ inline float saferocm_float(float v) {
    __asm__ volatile("" : "+v"(v));
    return v;
}
#define ROUND(v) T_TO_F32(T_FROM_F32(saferocm_float(v)))
struct saferocm_wmma {
    long long m;
    long long n;
    long long k;
    long long batch;
    long long a_row;
    long long a_col;
    long long a_batch;
    long long w_out;
    long long w_k;
    long long w_batch;
    long long c_row;
    long long c_col;
    long long c_batch;
    long long row_tiles;
    long long col_tiles;
    long long tiles;
    float alpha;
    float beta;
};
/* Values `k0 .. k0 + 7` of an operand row at `p` with element stride
   `stride`, zero at and past `k`; with VEC (unit stride, 16-byte aligned
   row starts) eight complete values are one 16-byte load. */
__device__ inline saferocm_v8 saferocm_load8(const T* p, long long stride, long long k0, long long k)
{
#if VEC
    if (k0 + 8 <= k) {
        return *(const saferocm_v8*)(p + k0);
    }
#endif
    saferocm_v8 r = {0, 0, 0, 0, 0, 0, 0, 0};
    _Pragma("unroll") for (int i = 0; i < 8; ++i) {
        if (k0 + i < k) {
            r[i] = SAFEROCM_ELEMENT(p[(k0 + i) * stride]);
        }
    }
    return r;
}
/* The epilogue of output `(r, j)` of batch item `y`. */
__device__ inline void saferocm_wmma_store(
    OUT* y, const T* bias, const saferocm_wmma& g, long long r, long long j, float acc)
{
    const long long at = r * g.c_row + j * g.c_col;
    float v = g.alpha * acc;
    if (g.beta != 0.0f) {
        v = v + g.beta * OUT_TO_F32(y[at]);
    }
    if (bias != nullptr) {
        v = v + T_TO_F32(bias[j]);
    }
    y[at] = OUT_FROM_F32(saferocm_float(v));
}
"#;

/// Many rows: blocks of `THREADS` (eight wavefronts) take `TB x TB` output
/// tiles, each wavefront `TB / 2 x TB / 4` of it in 16x16 instruction
/// tiles. `k` is staged 32 values (two steps) at a time through
/// double-buffered shared memory with rows of `LDK` values; the last stage
/// runs one step when `ceil(k / 16)` is odd.
const TILED_ENTRY: &str = r#"
#define WM (TB / 2)
#define WN (TB / 4)
#define TI (WM / 16)
#define TJ (WN / 16)
#define CH (TB * 4 / THREADS)
extern "C" __global__ void __launch_bounds__(THREADS) ENTRY(
    OUT* y, const T* a, const T* w, const T* bias, saferocm_wmma g)
{
    __shared__ __attribute__((aligned(16))) T sa[2][TB * LDK];
    __shared__ __attribute__((aligned(16))) T sb[2][TB * LDK];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm = (wave >> 2) * WM;
    const int wn = (wave & 3) * WN;
    const int half = (lane >> 4) * 8;
    const int l16 = lane & 15;
    const long long steps = (g.k + 15) / 16;
    const long long stages = (g.k + 31) / 32;
    const saferocm_v8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
    for (long long t = blockIdx.x; t < g.tiles; t += gridDim.x) {
        const long long per_item = g.row_tiles * g.col_tiles;
        const long long z = t / per_item;
        const long long m0 = (t - z * per_item) / g.col_tiles * TB;
        const long long n0 = (t - z * per_item) % g.col_tiles * TB;
        const T* ab = a + z * g.a_batch;
        const T* wb = w + z * g.w_batch;
        saferocm_f8 acc[TI][TJ];
        _Pragma("unroll") for (int i = 0; i < TI; ++i) {
            _Pragma("unroll") for (int j = 0; j < TJ; ++j) {
                acc[i][j] = (saferocm_f8){0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
        saferocm_v8 ra[CH];
        saferocm_v8 rb[CH];
#define GLOAD(kb) \
        _Pragma("unroll") for (int c = 0; c < CH; ++c) { \
            const int id = tid + c * THREADS; \
            const long long r = id >> 2; \
            const long long kc = (long long)(kb) * 32 + (id & 3) * 8; \
            ra[c] = m0 + r < g.m ? saferocm_load8(ab + (m0 + r) * g.a_row, g.a_col, kc, g.k) : zero; \
            rb[c] = n0 + r < g.n ? saferocm_load8(wb + (n0 + r) * g.w_out, g.w_k, kc, g.k) : zero; \
        }
#define SSTORE(buf) \
        _Pragma("unroll") for (int c = 0; c < CH; ++c) { \
            const int id = tid + c * THREADS; \
            *(saferocm_v8*)&sa[buf][(id >> 2) * LDK + (id & 3) * 8] = ra[c]; \
            *(saferocm_v8*)&sb[buf][(id >> 2) * LDK + (id & 3) * 8] = rb[c]; \
        }
        GLOAD(0);
        SSTORE(0);
        __syncthreads();
        for (long long kb = 0; kb < stages; ++kb) {
            const int buf = kb & 1;
            if (kb + 1 < stages) {
                GLOAD(kb + 1);
            }
            _Pragma("unroll") for (int ks = 0; ks < 2; ++ks) {
                if (2 * kb + ks < steps) {
                    saferocm_v8 va[TI];
                    saferocm_v8 vb[TJ];
                    _Pragma("unroll") for (int i = 0; i < TI; ++i) {
                        va[i] = *(const saferocm_v8*)&sa[buf][(wm + i * 16 + l16) * LDK + ks * 16 + half];
                    }
                    _Pragma("unroll") for (int j = 0; j < TJ; ++j) {
                        vb[j] = *(const saferocm_v8*)&sb[buf][(wn + j * 16 + l16) * LDK + ks * 16 + half];
                    }
                    _Pragma("unroll") for (int i = 0; i < TI; ++i) {
                        _Pragma("unroll") for (int j = 0; j < TJ; ++j) {
                            acc[i][j] = SAFEROCM_WMMA(va[i], vb[j], acc[i][j]);
                        }
                    }
                }
            }
            if (kb + 1 < stages) {
                SSTORE(buf ^ 1);
            }
            __syncthreads();
        }
        OUT* yb = y + z * g.c_batch;
        _Pragma("unroll") for (int i = 0; i < TI; ++i) {
            _Pragma("unroll") for (int j = 0; j < TJ; ++j) {
                _Pragma("unroll") for (int v = 0; v < 8; ++v) {
                    const long long r = m0 + wm + i * 16 + half + v;
                    const long long c = n0 + wn + j * 16 + l16;
                    if (r < g.m && c < g.n) {
                        saferocm_wmma_store(yb, bias, g, r, c, acc[i][j][v]);
                    }
                }
            }
        }
    }
}
"#;

/// Threads of a tiled block: eight 32-lane wavefronts, the layout of its
/// wavefronts over the tile.
const TILED_THREADS: u32 = 256;

/// The tiled kernel's output tile edge.
const TILE: usize = 128;

/// The row pitch of a staged stage in shared memory, in 16-bit values: 32
/// values of `k` and 8 of padding, so the 16-byte reads of neighbouring
/// rows fall on different banks.
const STAGE_PITCH: usize = 40;

/// Static shared memory of the tiled kernel: two buffers each of `A` and
/// `B` stages.
const TILED_SHARED_BYTES: usize = 2 * 2 * TILE * STAGE_PITCH * 2;

/// Shared memory per block the matrix instruction kernels need, the
/// largest of their needs ([`crate::MatrixOrder::SHARED_MEMORY_PER_BLOCK`]).
pub(crate) const SHARED_BYTES: usize = TILED_SHARED_BYTES;

/// The device's matrix instruction order, or why it has none.
pub(crate) fn order(device: &Device) -> Result<MatrixOrder> {
    device.matrix_order().ok_or_else(|| {
        Error::InvalidArgument(format!(
            "{} has no matrix instruction order for 16-bit products",
            device.info().gcn_arch_name
        ))
    })
}

/// Fails unless the device's shared memory per block holds `bytes`.
fn check_shared(device: &Device, bytes: usize) -> Result<()> {
    let limit = device.info().limits.max_shared_memory_per_block as usize;
    if bytes <= limit {
        Ok(())
    } else {
        Err(Error::InvalidArgument(format!(
            "the matrix instruction kernels need {bytes} bytes of shared memory per block, \
             the device has {limit}"
        )))
    }
}

fn check_dtypes(dtype: DType, out: DType) -> Result<()> {
    if MATRIX_INSTRUCTION_DTYPES.contains(&dtype) && (out == dtype || out == DType::F32) {
        Ok(())
    } else {
        Err(Error::InvalidArgument(format!(
            "the matrix instruction kernels take F16 or BF16 operands with a result of \
             their dtype or F32, got {dtype} operands and a {out} result"
        )))
    }
}

fn base_params(dtype: DType, out: DType, vector: bool) -> [(&'static str, TemplateArg); 4] {
    [
        ("T", TemplateArg::Type(dtype)),
        ("OUT", TemplateArg::Type(out)),
        ("F16", TemplateArg::Int(i64::from(dtype == DType::F16))),
        ("VEC", TemplateArg::Int(i64::from(vector))),
    ]
}

/// The tiled kernel for `dtype` operands and an `out` result, with 16-byte
/// loads when `vector`.
pub(crate) fn tiled_source(
    dtype: DType,
    out: DType,
    vector: bool,
) -> Result<&'static KernelSource> {
    check_dtypes(dtype, out)?;
    static TEXT: OnceLock<String> = OnceLock::new();
    static TABLE: OnceLock<SourceTable> = OnceLock::new();
    let [t, o, f, v] = base_params(dtype, out, vector);
    instantiated(
        &TABLE,
        TEXT.get_or_init(|| format!("{WMMA_HEAD}{TILED_ENTRY}")),
        "saferocm_wmma_tiled",
        &[
            t,
            o,
            f,
            v,
            ("TB", TemplateArg::Int(TILE as i64)),
            ("LDK", TemplateArg::Int(STAGE_PITCH as i64)),
            ("THREADS", TemplateArg::Int(i64::from(TILED_THREADS))),
        ],
    )
}

/// Every matrix instruction kernel of `order`, for ahead-of-time
/// compilation for the processors that have it.
pub(crate) fn sources(order: MatrixOrder) -> Result<Vec<&'static KernelSource>> {
    let MatrixOrder::Gfx12Wmma16 = order;
    let mut sources = Vec::new();
    for dtype in MATRIX_INSTRUCTION_DTYPES {
        for out in [dtype, DType::F32] {
            for vector in [false, true] {
                sources.push(tiled_source(dtype, out, vector)?);
            }
        }
    }
    Ok(sources)
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct Geometry {
    m: i64,
    n: i64,
    k: i64,
    batch: i64,
    a_row: i64,
    a_col: i64,
    a_batch: i64,
    w_out: i64,
    w_k: i64,
    w_batch: i64,
    c_row: i64,
    c_col: i64,
    c_batch: i64,
    row_tiles: i64,
    col_tiles: i64,
    tiles: i64,
    alpha: f32,
    beta: f32,
}

impl KernelValue for Geometry {}

/// The 16-byte alignment of 16-bit operand rows: whether `operand` starts
/// on a 16-byte boundary and each stride of an extent above one moves by a
/// multiple of 16 bytes.
fn aligned(operand: &Operand<'_>, size: usize, extents: &[(usize, i64)]) -> Result<bool> {
    let start = operand.buffer.device_ptr() + mul(operand.offset, size, "operand offset")?;
    Ok(start.is_multiple_of(16)
        && extents.iter().all(|&(extent, stride)| {
            extent <= 1 || (stride.unsigned_abs() as usize * size).is_multiple_of(16)
        }))
}

fn to_i64(value: usize) -> Result<i64> {
    i64::try_from(value).map_err(|_| Error::Overflow("matrix instruction geometry"))
}

/// Runs `problem` (F16 or BF16 operands, see [`Problem`]'s invariants; any
/// signed strides) in the device's matrix instruction order and returns
/// its completion and the order.
pub(crate) fn launch(
    device: &Device,
    stream: &Stream,
    problem: &Problem<'_>,
) -> Result<(Completion, MatrixOrder)> {
    let order = order(device)?;
    let (dtype, out) = (problem.dtype, problem.out);
    check_dtypes(dtype, out)?;
    let size = dtype.size();
    let (a, b, c) = (&problem.a, &problem.b, &problem.c);
    // `W[j][p] = B[p][j]`: the weight's rows are `B`'s columns.
    let vector = a.col == 1
        && b.row == 1
        && aligned(a, size, &[(problem.m, a.row), (problem.batch, a.batch)])?
        && aligned(b, size, &[(problem.n, b.col), (problem.batch, b.batch)])?;
    check_shared(device, TILED_SHARED_BYTES)?;
    let tile = TILE;
    let row_tiles = problem.m.div_ceil(tile);
    let col_tiles = problem.n.div_ceil(tile);
    let tiles = mul(
        mul(row_tiles, col_tiles, "matrix instruction tiles")?,
        problem.batch,
        "matrix instruction tiles",
    )?;
    let geometry = Geometry {
        m: to_i64(problem.m)?,
        n: to_i64(problem.n)?,
        k: to_i64(problem.k)?,
        batch: to_i64(problem.batch)?,
        a_row: a.row,
        a_col: a.col,
        a_batch: a.batch,
        w_out: b.col,
        w_k: b.row,
        w_batch: b.batch,
        c_row: c.row,
        c_col: c.col,
        c_batch: c.batch,
        row_tiles: to_i64(row_tiles)?,
        col_tiles: to_i64(col_tiles)?,
        tiles: to_i64(tiles)?,
        alpha: problem.alpha,
        beta: problem.beta,
    };
    let (function, _) =
        device.load_kernel(tiled_source(dtype, out, vector)?, &KernelCompiler::global())?;
    // With `k == 0` neither operand is read, and an empty operand's view may
    // start past the end of its buffer.
    let operand_offset = |operand: &Operand<'_>| {
        if problem.k == 0 {
            Ok(0)
        } else {
            mul(operand.offset, size, "operand offset")
        }
    };
    let mut args = KernelArgs::new();
    args.buffer_at(c.buffer, mul(c.offset, out.size(), "operand offset")?)?
        .input_at(a.buffer, operand_offset(a)?)?
        .input_at(b.buffer, operand_offset(b)?)?;
    match problem.bias {
        Some((buffer, offset)) => args.input_at(buffer, mul(offset, size, "bias offset")?)?,
        None => args.value(0u64),
    };
    args.value(geometry);
    let blocks = u32::try_from(tiles)
        .unwrap_or(u32::MAX)
        .clamp(1, device.info().limits.max_grid[0].max(1));
    let config = LaunchConfig {
        grid: [blocks, 1, 1],
        block: [TILED_THREADS, 1, 1],
        shared_memory_bytes: 0,
    };
    // SAFETY: the kernel takes (y, a, w, bias, geometry). For `z < batch`,
    // `i < m`, `j < n` and `p < k` it reads `A` at `z * a.batch + i * a.row
    // + p * a.col`, `B` at `z * b.batch + p * b.row + j * b.col` and the
    // bias at `j`, and writes (and with `beta != 0` reads) `C` at `z *
    // c.batch + i * c.row + j * c.col`: the problem's invariants keep each
    // within its buffer, and `C` addresses each element once without
    // overlapping the inputs. Rows and columns past `m`, `n` and `k` are
    // not read. 16-byte loads are used only where every row start is
    // 16-byte aligned and the `k` stride is 1. The kernel's static shared
    // memory fits the device's limit (checked above).
    let completion = unsafe { function.launch(stream, config, &args)? };
    Ok((completion, order))
}
