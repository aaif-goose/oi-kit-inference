//! Greedy selection over score rows on the device.

use std::sync::OnceLock;

use crate::dtype::DType;
use crate::error::{mul, Error, Result};
use crate::kernel::{KernelArgs, KernelCompiler, KernelSource, LaunchConfig, TemplateArg};
use crate::kernels::{instantiated, SourceTable};
use crate::stream::Stream;

use super::Array;

/// Score storage dtypes. Each value converts to F32 before classification
/// and comparison, exactly as for a score row read as F32.
pub const GREEDY_DTYPES: [DType; 4] = [DType::F32, DType::F16, DType::BF16, DType::F64];

/// Result word of a row holding NaN or positive infinity.
pub const GREEDY_NON_FINITE: u32 = u32::MAX;

/// Result word of a row whose every score is negative infinity.
pub const GREEDY_EMPTY: u32 = u32::MAX - 1;

/// The longest row [`Array::greedy_rows`] accepts; every index is below
/// both result codes.
pub const GREEDY_MAX_ROW: usize = (u32::MAX - 1) as usize;

const GREEDY_BLOCK: u32 = 512;

/// A maximum of unsigned keys gives the first largest score. NaN and
/// positive infinity win unconditionally, negative infinity loses to every
/// finite value, and signed zero has one encoding. This comparison also
/// preserves subnormals independently of device arithmetic modes.
pub(crate) const CANDIDATES: &str = r#"
typedef unsigned long long candidate;
__device__ inline candidate saferocm_candidate(float score, unsigned int i) {
    unsigned int bits = __builtin_bit_cast(unsigned int, score);
    if (bits == 0xff800000u) return 0;
    if ((bits & 0x7fffffffu) >= 0x7f800000u) return ~0ull;
    if (bits == 0x80000000u) bits = 0;
    const unsigned int ordered = bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
    return ((candidate)ordered << 32) | ~i;
}
__device__ inline candidate saferocm_max(candidate a, candidate b) {
    return a < b ? b : a;
}
/* Lane zero of each dot product contributes its best key. Every lane
   participates in the barrier, including those without an output. */
__device__ inline candidate saferocm_block_max(candidate key, int lane, int local, int groups) {
    __shared__ candidate keys[512];
    const unsigned int tid = threadIdx.x;
    if (lane == 0) keys[local] = key;
    __syncthreads();
    candidate best = 0;
    if (tid < 32) {
        for (int i = tid; i < groups; i += 32) best = saferocm_max(best, keys[i]);
        for (int off = 16; off > 0; off /= 2) {
            best = saferocm_max(best, __shfl_down(best, off, 32));
        }
    }
    return best;
}
"#;

const GREEDY_BODY: &str = r#"
extern "C" __global__ void __launch_bounds__(BLOCK) ENTRY(
    unsigned int* out, const T* scores, long long row_stride, unsigned int n)
{
    const T* row = scores + (long long)blockIdx.x * row_stride;
    const unsigned int tid = threadIdx.x;
    candidate best = 0;
    for (unsigned long long base = tid; base < n; base += (unsigned long long)BLOCK * UNROLL) {
        T v[UNROLL];
        _Pragma("unroll") for (int u = 0; u < UNROLL; ++u) {
            const unsigned long long i = base + (unsigned long long)u * BLOCK;
            if (i < n) v[u] = row[i];
        }
        _Pragma("unroll") for (int u = 0; u < UNROLL; ++u) {
            const unsigned long long i = base + (unsigned long long)u * BLOCK;
            if (i < n) {
#if KEYS
                best = saferocm_max(best, v[u]);
#else
                best = saferocm_max(best, saferocm_candidate(T_TO_F32(v[u]), (unsigned int)i));
#endif
            }
        }
    }
    best = saferocm_block_max(best, 0, tid, BLOCK);
    if (tid == 0) {
        out[blockIdx.x] = best == ~0ull ? NON_FINITE : best == 0 ? EMPTY : ~(unsigned int)best;
    }
}
"#;

/// The greedy-selection kernel for a row of scores or partial maxima.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GreedyKernel {
    /// Compare scores as F32.
    Scores(DType),
    /// Reduce the per-block keys from a projection epilogue.
    Candidates,
}

impl GreedyKernel {
    /// The workgroup reduction uses one shared key per thread and a
    /// 32-lane shuffle. A caller with another sampling path can decline
    /// before launching any part of the projection.
    pub fn supported(device: &crate::Device) -> bool {
        let limits = &device.info().limits;
        device.info().warp_size >= 32
            && limits.max_threads_per_block >= GREEDY_BLOCK
            && limits.max_block[0] >= GREEDY_BLOCK
            && limits.max_shared_memory_per_block >= GREEDY_BLOCK * 8
    }

    /// The kernel source, instantiated once per process.
    pub fn source(&self) -> Result<&'static KernelSource> {
        let dtype = match *self {
            Self::Scores(dtype) => {
                check_dtype(dtype)?;
                dtype
            }
            Self::Candidates => DType::U64,
        };
        static TABLE: OnceLock<SourceTable> = OnceLock::new();
        static TEXT: OnceLock<String> = OnceLock::new();
        instantiated(
            &TABLE,
            TEXT.get_or_init(|| format!("{CANDIDATES}{GREEDY_BODY}")),
            "saferocm_greedy",
            &[
                ("T", TemplateArg::Type(dtype)),
                ("KEYS", TemplateArg::Int(i64::from(dtype == DType::U64))),
                ("BLOCK", TemplateArg::Int(i64::from(GREEDY_BLOCK))),
                (
                    "UNROLL",
                    TemplateArg::Int(if dtype == DType::U64 { 2 } else { 8 }),
                ),
                ("NON_FINITE", TemplateArg::Int(i64::from(GREEDY_NON_FINITE))),
                ("EMPTY", TemplateArg::Int(i64::from(GREEDY_EMPTY))),
            ],
        )
    }

    /// Every instantiation, for ahead-of-time compilation.
    pub fn catalogue() -> Vec<GreedyKernel> {
        GREEDY_DTYPES
            .into_iter()
            .map(Self::Scores)
            .chain([Self::Candidates])
            .collect()
    }
}

/// Keep the ordinary reduction geometry per dot, distributing admitted
/// outputs over a bounded number of workgroups. Each writes one key.
pub(crate) fn candidate_count(device: &crate::Device, admitted: usize) -> Result<u32> {
    if !(1..=GREEDY_MAX_ROW).contains(&admitted) {
        return Err(Error::InvalidArgument(format!(
            "greedy projection needs 1..={GREEDY_MAX_ROW} scores, got {admitted}"
        )));
    }
    Ok((admitted.div_ceil(64) as u32)
        .min(super::blocks_per_multiprocessor(device, 32))
        .min(device.info().limits.max_grid[0]))
}

pub(super) fn candidates(stream: &Stream, admitted: usize) -> Result<Array> {
    let count = candidate_count(stream.device(), admitted)?;
    let array = Array::empty_on(stream, DType::U64, &[count as usize])?;
    crate::profiling::record(|stats| stats.scratch(array.buffer.len()));
    Ok(array)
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
        self.reduce_greedy(stream, GreedyKernel::Scores(self.dtype))
    }

    /// The buffer is allocated by `candidates` and populated by the
    /// projection kernel on the same stream.
    pub(super) fn reduce_candidates(&self, stream: &Stream) -> Result<Array> {
        self.expect_dtype("candidate reduction", DType::U64)?;
        self.reduce_greedy(stream, GreedyKernel::Candidates)
    }

    fn reduce_greedy(&self, stream: &Stream, kernel: GreedyKernel) -> Result<Array> {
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
        let (function, _) = device.load_kernel(kernel.source()?, &KernelCompiler::global())?;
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
