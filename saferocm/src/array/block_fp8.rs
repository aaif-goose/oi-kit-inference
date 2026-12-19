//! E4M3 block-FP8 activations and weights.
//!
//! `round_block_fp8_rows` realizes the block-FP8 activation arithmetic of
//! `oi_kit_inference_nn::block_fp8::round_activation_rows` bit for bit.
//! Every row of the input (its last axis) is cut into consecutive blocks of
//! `block` columns, the last one possibly shorter. Per block, with the
//! values widened exactly to `float`:
//!
//! - `m` is the largest magnitude of the block, at least `1e-4`;
//! - `scale = m / 448`, one correctly rounded division;
//! - each value `x` becomes `decode(encode(x / scale)) * scale`: one
//!   correctly rounded division, the E4M3 encoder, an exact decode and one
//!   rounded multiplication, nothing fused.
//!
//! The encoder takes the nearest of the 127 non-negative finite E4M3
//! magnitudes, ties to the even code, gives 448 (code `0x7E`) for every
//! magnitude above it and takes the sign bit of the input, so `-0` and
//! negative values rounding to zero give `0x80`. It works on the `float`
//! bits: a magnitude below `2^-6` is `rint(a * 512)` subnormal steps, any
//! other `rint(a * 2^(3 - e))` steps of its binade `e`, carried into the
//! next binade at 16; `rint` rounds half to even. The maximum is order-free,
//! so the result does not depend on how the block's threads share the work.
//!
//! A block holding a value that is not finite has no result: its outputs
//! are NaN and the kernel sets [`IndexStatus::NON_FINITE`] in the status
//! word, which the caller reports when it observes the word.
//!
//! A [`BlockFp8Matrix`] holds an E4M3 matrix with one inverse scale per
//! block of [`BLOCK_FP8_EDGE`] rows by as many columns; its value at `[j,
//! p]` is `decode(byte) * scale`, one rounded multiplication with the scale
//! widened exactly to `float`. Rows may form equal partitions, each with its
//! own scale rows: row `j` takes scale row `j / rpp * ceil(rpp / 128) + (j %
//! rpp) / 128` for `rpp` rows per partition. Codes `0x7F` and `0xFF` are NaN.

use std::sync::OnceLock;

use crate::dtype::DType;
use crate::error::{mul, Error, Result};
use crate::kernel::{
    KernelArgs, KernelCompiler, KernelSource, KernelValue, LaunchConfig, TemplateArg,
};
use crate::kernels::{instantiated, SourceTable};
use crate::stream::Stream;

use super::indexing::{check_status, push_status};
use super::{blocks_per_multiprocessor, Array, IndexStatus};

/// The rows and columns of one scale block of a block-FP8 matrix.
pub const BLOCK_FP8_EDGE: usize = 128;

/// The input dtypes of [`Array::round_block_fp8_rows`].
pub const BLOCK_FP8_INPUT_DTYPES: [DType; 3] = [DType::F32, DType::F16, DType::BF16];

/// The scale dtypes of block-FP8 matrices.
pub const BLOCK_FP8_SCALE_DTYPES: [DType; 3] = [DType::F32, DType::F16, DType::BF16];

/// The largest activation block [`Array::round_block_fp8_rows`] takes.
pub const BLOCK_FP8_MAX_BLOCK: usize = 1024;

/// Device helpers of the E4M3 encoding, shared by every block-FP8 kernel.
pub(crate) const E4M3_DEVICE: &str = r#"
/* The nearest E4M3 code of `v`, ties to even, saturating at 448. */
__device__ inline unsigned char saferocm_e4m3_encode(float v) {
    const unsigned char sign = (unsigned char)((__float_as_uint(v) >> 24) & 0x80u);
    const float a = fabsf(v);
    if (a >= 448.0f) {
        return sign | 0x7E;
    }
    if (a < 0.015625f) {
        return sign | (unsigned char)__builtin_rintf(a * 512.0f);
    }
    int e = (int)((__float_as_uint(a) >> 23) & 0xFF) - 127;
    float m = __builtin_rintf(__builtin_ldexpf(a, 3 - e));
    if (m == 16.0f) {
        e += 1;
        m = 8.0f;
    }
    return sign | (unsigned char)(((e + 7) << 3) | ((int)m - 8));
}
/* The value of E4M3 code `c`; 0x7F and 0xFF are NaN. The code's exponent
   and mantissa bits placed in a float's (a subnormal float for exponent 0)
   are the value times 2^-120, so one exact multiplication by 2^120 gives
   it; the sign bit is moved over. Exponent-0 codes rely on F32 subnormals
   being kept, which `KernelCompiler`'s options leave in force. */
__device__ inline float saferocm_e4m3_decode(unsigned char c) {
    const unsigned int magnitude = c & 0x7Fu;
    const float v = __uint_as_float(magnitude << 20) * 0x1p120f;
    const float signed_v = __uint_as_float(__float_as_uint(v) | ((unsigned int)(c & 0x80u) << 24));
    return magnitude == 0x7Fu ? __builtin_nanf("") : signed_v;
}
"#;

const ROUND_BODY: &str = r#"
#pragma clang fp contract(off)
struct saferocm_fp8_rows {
    unsigned long long blocks;
    unsigned long long per_row;
    long long width;
    int block;
};
extern "C" __global__ void ENTRY(
    float* out, const T* in, unsigned int* status, saferocm_fp8_rows g)
{
    extern __shared__ float saferocm_max[];
    const int tid = threadIdx.x;
    for (unsigned long long b = blockIdx.x; b < g.blocks; b += gridDim.x) {
        const unsigned long long row = b / g.per_row;
        const long long first = (long long)(b % g.per_row) * g.block;
        const int count = (int)(g.width - first < g.block ? g.width - first : g.block);
        const long long base = (long long)row * g.width + first;
        float m = 0.0f;
        int bad = 0;
        for (int c = tid; c < count; c += blockDim.x) {
            const float x = T_TO_F32(in[base + c]);
            bad |= !__builtin_isfinite(x);
            m = fmaxf(m, fabsf(x));
        }
        saferocm_max[tid] = m;
        bad = __syncthreads_or(bad);
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                saferocm_max[tid] = fmaxf(saferocm_max[tid], saferocm_max[tid + s]);
            }
            __syncthreads();
        }
        const float scale = __fdiv_rn(fmaxf(1e-4f, saferocm_max[0]), 448.0f);
        if (bad && tid == 0 && status != nullptr) {
            __hip_atomic_fetch_or(status, NON_FINITE, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        for (int c = tid; c < count; c += blockDim.x) {
            const float x = T_TO_F32(in[base + c]);
            out[base + c] = bad ? __builtin_nanf("")
                                : saferocm_e4m3_decode(saferocm_e4m3_encode(__fdiv_rn(x, scale))) * scale;
        }
        __syncthreads();
    }
}
"#;

/// One block-FP8 kernel instantiation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlockFp8Kernel {
    /// Activation rounding of an input of `dtype`.
    RoundRows { dtype: DType },
    /// The product of [`Array::block_fp8_linear`]: one input row (`rows`
    /// false) or several, scales of `scale`, outputs of `output`, with one
    /// load per chunk (`vector`) or element loads.
    Product {
        rows: bool,
        scale: DType,
        output: DType,
        vector: bool,
    },
}

impl BlockFp8Kernel {
    /// The kernel source, instantiated once per process.
    pub fn source(&self) -> Result<&'static KernelSource> {
        match *self {
            Self::RoundRows { dtype } => {
                if !BLOCK_FP8_INPUT_DTYPES.contains(&dtype) {
                    return Err(Error::UnsupportedDType {
                        op: "round_block_fp8_rows",
                        dtype,
                    });
                }
                static TEXT: OnceLock<String> = OnceLock::new();
                static TABLE: OnceLock<SourceTable> = OnceLock::new();
                instantiated(
                    &TABLE,
                    TEXT.get_or_init(|| format!("{E4M3_DEVICE}{ROUND_BODY}")),
                    "saferocm_fp8_round",
                    &[
                        ("T", TemplateArg::Type(dtype)),
                        (
                            "NON_FINITE",
                            TemplateArg::Int(IndexStatus::NON_FINITE.into()),
                        ),
                    ],
                )
            }
            Self::Product {
                rows,
                scale,
                output,
                vector,
            } => crate::gemv::fp8_source(rows, scale, output, vector),
        }
    }

    /// Every instantiation, for ahead-of-time compilation.
    pub fn catalogue() -> Vec<BlockFp8Kernel> {
        BLOCK_FP8_INPUT_DTYPES
            .map(|dtype| Self::RoundRows { dtype })
            .into_iter()
            .chain(BLOCK_FP8_SCALE_DTYPES.into_iter().flat_map(|scale| {
                crate::gemv::FP8_OUTPUT_DTYPES
                    .into_iter()
                    .flat_map(move |output| {
                        [false, true].into_iter().flat_map(move |rows| {
                            [false, true].map(|vector| Self::Product {
                                rows,
                                scale,
                                output,
                                vector,
                            })
                        })
                    })
            }))
            .collect()
    }
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct RoundGeometry {
    blocks: u64,
    per_row: u64,
    width: i64,
    block: i32,
}

impl KernelValue for RoundGeometry {}

/// A block-FP8 matrix: E4M3 bytes `[rows, columns]` (U8, unit column
/// stride) and inverse scales `[scale rows, ceil(columns / 128)]` (F32, F16
/// or BF16, unit column stride), rows forming partitions of
/// `rows_per_partition` rows with their own scale rows (see the module
/// documentation).
#[derive(Clone, Copy, Debug)]
pub struct BlockFp8Matrix<'a> {
    pub weight: &'a Array,
    pub scales: &'a Array,
    pub rows_per_partition: usize,
}

impl BlockFp8Matrix<'_> {
    /// Rows and columns of the matrix.
    pub fn shape(&self) -> Result<(usize, usize)> {
        match self.weight.shape() {
            &[rows, columns] => Ok((rows, columns)),
            shape => Err(Error::InvalidArgument(format!(
                "a block-FP8 matrix has rank two, got {shape:?}"
            ))),
        }
    }

    /// Scale rows of one partition.
    pub fn partition_scale_rows(&self) -> usize {
        self.rows_per_partition.div_ceil(BLOCK_FP8_EDGE)
    }

    /// Checks dtypes, shapes, strides and devices against `stream`.
    pub fn check(&self, stream: &Stream) -> Result<()> {
        let (rows, columns) = self.shape()?;
        let invalid = |reason: String| {
            Err(Error::InvalidArgument(format!(
                "block-FP8 matrix: {reason}"
            )))
        };
        if self.weight.dtype() != DType::U8 {
            return invalid(format!("weight dtype {}", self.weight.dtype()));
        }
        if !BLOCK_FP8_SCALE_DTYPES.contains(&self.scales.dtype()) {
            return invalid(format!("scale dtype {}", self.scales.dtype()));
        }
        let rpp = self.rows_per_partition;
        if rpp == 0 || !rows.is_multiple_of(rpp) {
            return invalid(format!("{rows} rows in partitions of {rpp}"));
        }
        let scale_rows = mul(
            rows / rpp,
            self.partition_scale_rows(),
            "block-FP8 scale rows",
        )?;
        let scale_columns = columns.div_ceil(BLOCK_FP8_EDGE);
        if self.scales.shape() != [scale_rows, scale_columns] {
            return invalid(format!(
                "scales {:?} for a [{rows}, {columns}] matrix in partitions of {rpp} rows",
                self.scales.shape()
            ));
        }
        if self.weight.strides()[1] != 1 || self.weight.strides()[0] < 0 {
            return invalid(format!("weight strides {:?}", self.weight.strides()));
        }
        if self.scales.strides()[1] != 1 || self.scales.strides()[0] < 0 {
            return invalid(format!("scale strides {:?}", self.scales.strides()));
        }
        self.weight.check_device(stream)?;
        self.scales.check_device(stream)
    }
}

impl Array {
    /// The block-FP8 activation rounding of every row (the last axis) in
    /// blocks of `block` columns (see the module documentation), as a new
    /// contiguous F32 array of the same shape, in one launch. The input is
    /// F32, F16 or BF16; a non-contiguous one is copied first. A block
    /// holding a value that is not finite gives NaN outputs and sets
    /// [`IndexStatus::NON_FINITE`] in `status`; nothing waits.
    pub fn round_block_fp8_rows(
        &self,
        stream: &Stream,
        block: usize,
        status: &IndexStatus,
    ) -> Result<Array> {
        let source = BlockFp8Kernel::RoundRows { dtype: self.dtype }.source()?;
        if block == 0 || block > BLOCK_FP8_MAX_BLOCK {
            return Err(Error::InvalidArgument(format!(
                "round_block_fp8_rows: block {block} is outside 1..={BLOCK_FP8_MAX_BLOCK}"
            )));
        }
        let Some(&width) = self.shape().last() else {
            return Err(Error::InvalidArgument(
                "round_block_fp8_rows: the input has no row axis".into(),
            ));
        };
        self.check_device(stream)?;
        let compact;
        let input = if self.is_contiguous() {
            self
        } else {
            compact = self.contiguous(stream)?;
            &compact
        };
        let out = Array::empty_on(stream, DType::F32, self.shape())?;
        check_status("round_block_fp8_rows", stream, Some(status), &[input, &out])?;
        let n = out.element_count();
        if n == 0 {
            return Ok(out);
        }
        let per_row = width.div_ceil(block);
        let blocks = mul(n / width, per_row, "block-FP8 activation blocks")?;
        let geometry = RoundGeometry {
            blocks: blocks as u64,
            per_row: per_row as u64,
            width: i64::try_from(width).map_err(|_| Error::Overflow("block-FP8 width"))?,
            block: block as i32,
        };
        let threads = (block.next_power_of_two().clamp(32, BLOCK_FP8_MAX_BLOCK)) as u32;
        let device = stream.device();
        let (function, _) = device.load_kernel(source, &KernelCompiler::global())?;
        let mut args = KernelArgs::new();
        args.buffer_at(&out.buffer, 0)?.input_at(
            &input.buffer,
            mul(
                input.layout.offset(),
                input.dtype.size(),
                "block-FP8 input offset",
            )?,
        )?;
        push_status(&mut args, Some(status))?;
        args.value(geometry);
        let grid = u32::try_from(blocks)
            .unwrap_or(u32::MAX)
            .min(blocks_per_multiprocessor(device, 32))
            .max(1);
        let config = LaunchConfig {
            grid: [grid, 1, 1],
            block: [threads, 1, 1],
            shared_memory_bytes: threads * 4,
        };
        // SAFETY: the kernel takes (out, in, status, geometry). It reads
        // elements `0..n` of the contiguous input from its offset, writes
        // elements `0..n` of the fresh output, and updates the status word,
        // which overlaps neither (checked above). Shared memory holds one
        // float per thread.
        unsafe { function.launch(stream, config, &args)? };
        Ok(out)
    }

    /// The block-FP8 projection `self @ Dᵀ + bias` of F32 activations
    /// `[..., columns]` (usually [`Self::round_block_fp8_rows`]' result),
    /// with `D` the values of `matrix` and an optional F32 bias `[rows]`, as
    /// a new contiguous `[..., rows]` array of `output` (F32, F16 or BF16),
    /// in one launch. Each output is the F32 product in the order of the
    /// matrix-vector kernel for F32 operands (`crate::gemv`): a product with
    /// one input row in that kernel, any other with every row folded as that
    /// kernel folds it alone, so a row's result does not depend on the other
    /// rows of the call. Each weight value is `decode(byte) * scale` (see
    /// the module documentation); the bias is added in F32 and the sum
    /// rounded once to `output`. So the result equals the F32 product with
    /// the matrix of those values under `GemmPolicy::MatrixVectorOrder`,
    /// rounded to `output`, bit for bit.
    pub fn block_fp8_linear(
        &self,
        stream: &Stream,
        matrix: &BlockFp8Matrix<'_>,
        bias: Option<&Array>,
        output: DType,
    ) -> Result<Array> {
        matrix.check(stream)?;
        let (rows, columns) = matrix.shape()?;
        let invalid = |reason: String| {
            Err(Error::InvalidArgument(format!(
                "block_fp8_linear: {reason}"
            )))
        };
        if self.dtype != DType::F32 || self.shape().last() != Some(&columns) {
            return invalid(format!(
                "{} input {:?} for a [{rows}, {columns}] matrix",
                self.dtype,
                self.shape()
            ));
        }
        if !crate::gemv::FP8_OUTPUT_DTYPES.contains(&output) {
            return invalid(format!("output dtype {output}"));
        }
        self.check_device(stream)?;
        let bias = match bias {
            Some(bias) => {
                if bias.dtype != DType::F32 || bias.shape() != [rows] {
                    return invalid(format!("{} bias {:?}", bias.dtype, bias.shape()));
                }
                bias.check_device(stream)?;
                Some(bias.contiguous(stream)?)
            }
            None => None,
        };
        let mut shape = self.shape().to_vec();
        *shape.last_mut().expect("rank checked") = rows;
        let m = shape[..shape.len() - 1].iter().product::<usize>();
        let flat = match self.reshape(&[m, columns]) {
            Ok(flat) => flat,
            Err(_) => self.contiguous(stream)?.reshape(&[m, columns])?,
        };
        let out = Array::empty_on(stream, output, &shape)?;
        if m == 0 || rows == 0 {
            return Ok(out);
        }
        if columns == 0 {
            return Err(Error::InvalidArgument(
                "block_fp8_linear: a matrix without columns".into(),
            ));
        }
        let offset =
            |array: &Array| mul(array.layout.offset(), array.dtype.size(), "operand offset");
        let problem = crate::gemv::Fp8Problem {
            m,
            n: rows,
            k: columns,
            x: (
                &flat.buffer,
                offset(&flat)?,
                flat.strides()[0],
                flat.strides()[1],
            ),
            weight: (
                &matrix.weight.buffer,
                offset(matrix.weight)?,
                matrix.weight.strides()[0],
            ),
            scales: (
                &matrix.scales.buffer,
                offset(matrix.scales)?,
                matrix.scales.strides()[0],
                matrix.scales.dtype,
            ),
            rpp: matrix.rows_per_partition,
            spp: matrix.partition_scale_rows(),
            bias: match &bias {
                Some(bias) => Some((&bias.buffer, offset(bias)?)),
                None => None,
            },
            y: (&out.buffer, 0, output),
        };
        crate::gemv::launch_block_fp8(stream.device(), stream, &problem)?;
        Ok(out)
    }
}
