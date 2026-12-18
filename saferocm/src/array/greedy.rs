//! Greedy selection over score rows on the device.

use std::sync::OnceLock;

use crate::dtype::DType;
use crate::error::{mul, Error, Result};
use crate::kernel::{KernelArgs, KernelCompiler, KernelSource, LaunchConfig, TemplateArg};
use crate::kernels::{instantiated, SourceTable};
use crate::stream::Stream;

use super::Array;

/// The score dtypes [`Array::greedy_rows`] reads: their widening to `float`
/// is exact, so comparisons equal those of the scores read as F32.
pub const GREEDY_DTYPES: [DType; 3] = [DType::F32, DType::F16, DType::BF16];

/// Result word of a row holding NaN or positive infinity.
pub const GREEDY_NON_FINITE: u32 = u32::MAX;

/// Result word of a row whose every score is negative infinity.
pub const GREEDY_EMPTY: u32 = u32::MAX - 1;

/// The longest row [`Array::greedy_rows`] accepts; every index is below
/// both result codes.
pub const GREEDY_MAX_ROW: usize = (u32::MAX - 1) as usize;

const GREEDY_BLOCK: u32 = 1024;
const GREEDY_UNROLL: u32 = 8;

/// One block per row. Each thread scans its elements in increasing index
/// order keeping the first strict maximum, then the block merges pairs by
/// larger value and, between equal values (`-0 == +0`), smaller index.
const GREEDY_BODY: &str = r#"
#define NONE 0xffffffffu
extern "C" __global__ void __launch_bounds__(BLOCK) ENTRY(
    unsigned int* out, const T* scores, long long row_stride, unsigned int n)
{
    __shared__ float values[BLOCK];
    __shared__ unsigned int indices[BLOCK];
    const T* row = scores + (long long)blockIdx.x * row_stride;
    const unsigned int tid = threadIdx.x;
    float best = 0.0f;
    unsigned int index = NONE;
    int bad = 0;
    for (unsigned long long base = tid; base < n; base += (unsigned long long)BLOCK * UNROLL) {
        float v[UNROLL];
        _Pragma("unroll") for (int u = 0; u < UNROLL; ++u) {
            const unsigned long long i = base + (unsigned long long)u * BLOCK;
            v[u] = i < n ? T_TO_F32(row[i]) : -__builtin_inff();
        }
        _Pragma("unroll") for (int u = 0; u < UNROLL; ++u) {
            const float x = v[u];
            if (x == -__builtin_inff()) {
                continue;
            }
            if (x != x || x == __builtin_inff()) {
                bad = 1;
            } else if (index == NONE || x > best) {
                best = x;
                index = (unsigned int)(base + (unsigned long long)u * BLOCK);
            }
        }
    }
    bad = __syncthreads_or(bad);
    values[tid] = best;
    indices[tid] = index;
    __syncthreads();
    for (unsigned int half = BLOCK / 2; half > 0; half /= 2) {
        if (tid < half) {
            const unsigned int other = indices[tid + half];
            const float candidate = values[tid + half];
            const unsigned int mine = indices[tid];
            if (other != NONE && (mine == NONE || candidate > values[tid]
                    || (candidate == values[tid] && other < mine))) {
                values[tid] = candidate;
                indices[tid] = other;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[blockIdx.x] = bad ? NON_FINITE : (indices[0] == NONE ? EMPTY : indices[0]);
    }
}
"#;

/// The greedy-selection kernel for one score dtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GreedyKernel {
    pub dtype: DType,
}

impl GreedyKernel {
    /// The kernel source, instantiated once per process.
    pub fn source(&self) -> Result<&'static KernelSource> {
        check_dtype(self.dtype)?;
        static TABLE: OnceLock<SourceTable> = OnceLock::new();
        instantiated(
            &TABLE,
            GREEDY_BODY,
            "saferocm_greedy",
            &[
                ("T", TemplateArg::Type(self.dtype)),
                ("BLOCK", TemplateArg::Int(i64::from(GREEDY_BLOCK))),
                ("UNROLL", TemplateArg::Int(i64::from(GREEDY_UNROLL))),
                ("NON_FINITE", TemplateArg::Int(i64::from(GREEDY_NON_FINITE))),
                ("EMPTY", TemplateArg::Int(i64::from(GREEDY_EMPTY))),
            ],
        )
    }

    /// Every instantiation, for ahead-of-time compilation.
    pub fn catalogue() -> Vec<GreedyKernel> {
        GREEDY_DTYPES
            .into_iter()
            .map(|dtype| Self { dtype })
            .collect()
    }
}

fn check_dtype(dtype: DType) -> Result<()> {
    if GREEDY_DTYPES.contains(&dtype) {
        Ok(())
    } else {
        Err(Error::UnsupportedDType {
            op: "greedy_rows",
            dtype,
        })
    }
}

impl Array {
    /// The greedy choice of each row of a `[rows, n]` (or one `[n]`) score
    /// array of a [`GREEDY_DTYPES`] dtype, as a new U32 array `[rows]`, in
    /// one launch (plus a compacting copy when the last axis is strided or
    /// a row stride is negative).
    ///
    /// Scores equal to negative infinity are excluded. A row holding NaN
    /// or positive infinity yields [`GREEDY_NON_FINITE`]; otherwise a row
    /// with no other score yields [`GREEDY_EMPTY`]; otherwise the result is
    /// the smallest index of the largest score, comparing values as
    /// floats, so `-0` and `+0` are equal. Rows must be nonempty and at
    /// most [`GREEDY_MAX_ROW`] long.
    pub fn greedy_rows(&self, stream: &Stream) -> Result<Array> {
        check_dtype(self.dtype)?;
        let rows = match *self.shape() {
            [_] => self.expand_dims(0)?,
            [_, _] => self.clone(),
            _ => {
                return Err(Error::InvalidArgument(format!(
                    "greedy_rows expects one or two axes, got shape {:?}",
                    self.shape()
                )))
            }
        };
        let (count, n) = (rows.shape()[0], rows.shape()[1]);
        if n == 0 || n > GREEDY_MAX_ROW {
            return Err(Error::InvalidArgument(format!(
                "greedy_rows needs rows of 1..={GREEDY_MAX_ROW} scores, got {n}"
            )));
        }
        let out = Self::empty_on(stream, DType::U32, &[count])?;
        if count == 0 {
            return Ok(out);
        }
        let grid = u32::try_from(count).map_err(|_| Error::Overflow("greedy row count"))?;
        let rows = if rows.strides()[1] == 1 && (count == 1 || rows.strides()[0] >= 0) {
            rows
        } else {
            rows.contiguous(stream)?
        };
        let row_stride = if count == 1 { 0 } else { rows.strides()[0] };
        let device = stream.device();
        let (function, _) = device.load_kernel(
            GreedyKernel { dtype: self.dtype }.source()?,
            &KernelCompiler::global(),
        )?;
        let offset = mul(rows.layout.offset(), rows.dtype.size(), "greedy offset")?;
        let mut args = KernelArgs::new();
        args.buffer_at(&out.buffer, 0)?
            .input_at(&rows.buffer, offset)?
            .value(row_stride)
            .value(n as u32);
        let config = LaunchConfig {
            grid: [grid, 1, 1],
            block: [GREEDY_BLOCK, 1, 1],
            shared_memory_bytes: 0,
        };
        // SAFETY: the kernel takes (out, scores, row_stride, n); block `r`
        // reads elements `r * row_stride + 0..n` past the input's offset,
        // which the input's layout (unit last stride, nonnegative row
        // stride) places inside its buffer, and writes element `r` of the
        // fresh `[rows]` output.
        unsafe { function.launch(stream, config, &args)? };
        Ok(out)
    }
}
