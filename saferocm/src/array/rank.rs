//! Top-k, sorting and sorted unique values along the last axis.
//!
//! Elements are ranked by an order-preserving unsigned key of their bits:
//! floats with `-0` mapped to `+0` and every NaN to one key above `+inf`,
//! signed integers with the sign bit flipped, unsigned integers and Bool
//! as they are. Equal keys rank by ascending index, so every ranking is a
//! total order and the results are exact.
//!
//! One block handles one row at a time. Top-k finds the k-th key by an
//! MSB-first radix select with 8-bit digits (one pass over the row per
//! digit, a shared-memory histogram per pass), then compacts the keys
//! above it and the lowest-index keys equal to it in index order with
//! block-wide prefix sums, and sorts those `k` pairs with a bitonic network
//! in global scratch memory. A sort runs the bitonic network over the whole
//! row. With `p` the power of two at or above the sorted count, a row costs
//! `O(n * bits / 8)` reads for the selection and `O(p log^2 p)` compare
//! exchanges, and needs `16 p` bytes of scratch per resident block.

use std::sync::OnceLock;

use crate::completion::Completion;
use crate::dtype::DType;
use crate::error::{mul, Error, Result};
use crate::kernel::{
    KernelArgs, KernelCompiler, KernelSource, KernelValue, LaunchConfig, TemplateArg,
};
use crate::kernels::{instantiated, SourceTable};
use crate::stream::Stream;

use super::reduce_kernels::ARG_INDEX_DTYPES;
use super::{blocks_per_multiprocessor, check_index_dtype, eight_wavefronts, Array};

const RANK_BODY: &str = r#"
struct saferocm_pair {
    unsigned long long key;
    long long idx;
};
struct saferocm_rows {
    long long dims[8];
    long long strides[8];
    long long last;
};
#define KEYBITS ((int)sizeof(A) * 8)

__device__ inline unsigned long long saferocm_key_mask() {
    return KEYBITS == 64 ? ~0ull : ((1ull << (KEYBITS & 63)) - 1ull);
}

/* The ranking key: larger keys rank first. `largest == 0` reverses the
   value order; ties still rank by ascending index. */
__device__ inline unsigned long long saferocm_key(A x, int largest) {
    unsigned long long raw = 0;
    __builtin_memcpy(&raw, &x, sizeof(A));
    const unsigned long long mask = saferocm_key_mask();
    const unsigned long long sign = 1ull << (KEYBITS - 1);
    unsigned long long key;
#if KIND <= 1
#if KIND == 0
    const float v = A_TO_F32(x);
#else
    const double v = x;
#endif
    if (v != v) {
        key = mask;
    } else {
        if (v == 0) {
            raw = 0;
        }
        key = (raw & sign) != 0 ? (~raw & mask) : (raw | sign);
    }
#elif KIND == 2
    key = (raw ^ sign) & mask;
#else
    key = raw & mask;
#endif
    return largest != 0 ? key : mask - key;
}

__device__ inline bool saferocm_before(saferocm_pair a, saferocm_pair b) {
    return a.key > b.key || (a.key == b.key && a.idx < b.idx);
}

/* Exclusive prefix sum of `v` over the block; `*total` gets the sum. */
__device__ inline int saferocm_block_scan(int v, int* buf, int* total) {
    const int tid = threadIdx.x;
    const int block = blockDim.x;
    buf[tid] = v;
    __syncthreads();
    for (int off = 1; off < block; off <<= 1) {
        const int t = tid >= off ? buf[tid - off] : 0;
        __syncthreads();
        buf[tid] += t;
        __syncthreads();
    }
    *total = buf[block - 1];
    const int r = buf[tid] - v;
    __syncthreads();
    return r;
}

/* mode 0: sort, 1: top-k, 2: sorted unique of one row. */
extern "C" __global__ void ENTRY(
    const A* in, A* vals, IDX* idx, long long* count, saferocm_pair* scratch,
    long long rows, long long n, long long k, long long p, int mode, int largest,
    saferocm_rows g)
{
    __shared__ unsigned int hist[256];
    __shared__ int scan_a[1024];
    __shared__ int scan_b[1024];
    __shared__ unsigned long long sh_prefix;
    __shared__ long long sh_remaining;
    const int tid = threadIdx.x;
    const int block = blockDim.x;
    saferocm_pair* s = scratch + (long long)blockIdx.x * p;
    saferocm_pair sentinel;
    sentinel.key = 0ull;
    sentinel.idx = (long long)(~0ull >> 1);
    for (long long r = blockIdx.x; r < rows; r += gridDim.x) {
        long long base = 0;
        {
            long long rest = r;
            for (int d = 7; d >= 0; --d) {
                base += (rest % g.dims[d]) * g.strides[d];
                rest /= g.dims[d];
            }
        }
        const A* row = in + base;
        if (mode == 1) {
            unsigned long long prefix = 0ull;
            unsigned long long high = 0ull;
            long long remaining = k;
            for (int shift = KEYBITS - 8; shift >= 0; shift -= 8) {
                for (int q = tid; q < 256; q += block) {
                    hist[q] = 0u;
                }
                __syncthreads();
                for (long long j = tid; j < n; j += block) {
                    const unsigned long long key = saferocm_key(row[j * g.last], largest);
                    if ((key & high) == prefix) {
                        atomicAdd(&hist[(key >> shift) & 255ull], 1u);
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    long long cum = 0;
                    int d = 255;
                    for (; d > 0; --d) {
                        if (cum + (long long)hist[d] >= remaining) {
                            break;
                        }
                        cum += hist[d];
                    }
                    sh_remaining = remaining - cum;
                    sh_prefix = prefix | ((unsigned long long)d << shift);
                }
                __syncthreads();
                remaining = sh_remaining;
                prefix = sh_prefix;
                high |= 255ull << shift;
                __syncthreads();
            }
            const long long greater = k - remaining;
            long long gb = 0;
            long long eb = 0;
            for (long long t0 = 0; t0 < n; t0 += block) {
                const long long j = t0 + tid;
                const bool valid = j < n;
                const unsigned long long key = valid ? saferocm_key(row[j * g.last], largest) : 0ull;
                const int fg = valid && key > prefix ? 1 : 0;
                const int fe = valid && key == prefix ? 1 : 0;
                int tg = 0;
                int te = 0;
                const int rg = saferocm_block_scan(fg, scan_a, &tg);
                const int re = saferocm_block_scan(fe, scan_b, &te);
                saferocm_pair pair;
                pair.key = key;
                pair.idx = j;
                if (fg) {
                    s[gb + rg] = pair;
                }
                if (fe && eb + re < remaining) {
                    s[greater + eb + re] = pair;
                }
                gb += tg;
                eb += te;
                if (gb >= greater && eb >= remaining) {
                    break;
                }
            }
            for (long long q = k + tid; q < p; q += block) {
                s[q] = sentinel;
            }
        } else {
            for (long long q = tid; q < p; q += block) {
                saferocm_pair pair = sentinel;
                if (q < n) {
                    pair.key = saferocm_key(row[q * g.last], largest);
                    pair.idx = q;
                }
                s[q] = pair;
            }
        }
        __syncthreads();
        for (long long size = 2; size <= p; size <<= 1) {
            for (long long stride = size >> 1; stride > 0; stride >>= 1) {
                for (long long t = tid; t < p / 2; t += block) {
                    const long long i = 2 * stride * (t / stride) + (t % stride);
                    const long long j = i + stride;
                    const saferocm_pair a = s[i];
                    const saferocm_pair b = s[j];
                    const bool forward = (i & size) == 0;
                    if (forward ? saferocm_before(b, a) : saferocm_before(a, b)) {
                        s[i] = b;
                        s[j] = a;
                    }
                }
                __syncthreads();
            }
        }
        if (mode == 2) {
            long long written = 0;
            for (long long t0 = 0; t0 < n; t0 += block) {
                const long long j = t0 + tid;
                const bool valid = j < n;
                const int first = valid && (j == 0 || s[j - 1].key != s[j].key) ? 1 : 0;
                int total = 0;
                const int rank = saferocm_block_scan(first, scan_a, &total);
                if (first) {
                    vals[written + rank] = row[s[j].idx * g.last];
                }
                written += total;
            }
            if (tid == 0) {
                count[0] = written;
            }
        } else {
            const long long m = mode == 1 ? k : n;
            for (long long q = tid; q < m; q += block) {
                const saferocm_pair pair = s[q];
                vals[r * m + q] = row[pair.idx * g.last];
                idx[r * m + q] = (IDX)pair.idx;
            }
        }
        __syncthreads();
    }
}
"#;

/// Scratch memory per launch is bounded by limiting the resident blocks.
const SCRATCH_LIMIT: usize = 256 << 20;

const SORT: i32 = 0;
const TOPK: i32 = 1;
const UNIQUE: i32 = 2;

/// One ranking instantiation: the element dtype and the index dtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RankKernel {
    pub dtype: DType,
    pub index: DType,
}

impl RankKernel {
    /// The kernel source, instantiated once per process.
    pub fn source(&self) -> Result<&'static KernelSource> {
        static TABLE: OnceLock<SourceTable> = OnceLock::new();
        let kind = match self.dtype {
            DType::F32 | DType::F16 | DType::BF16 => 0,
            DType::F64 => 1,
            DType::I8 | DType::I16 | DType::I32 | DType::I64 => 2,
            _ => 3,
        };
        instantiated(
            &TABLE,
            RANK_BODY,
            "saferocm_rank",
            &[
                ("A", TemplateArg::Type(self.dtype)),
                ("IDX", TemplateArg::Type(self.index)),
                ("KIND", TemplateArg::Int(kind)),
            ],
        )
    }

    /// Every dtype with both index dtypes.
    pub fn catalogue() -> Vec<RankKernel> {
        DType::ALL
            .into_iter()
            .flat_map(|dtype| ARG_INDEX_DTYPES.map(|index| Self { dtype, index }))
            .collect()
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Rows {
    dims: [i64; 8],
    strides: [i64; 8],
    last: i64,
}

impl KernelValue for Rows {}

/// Rejects a row whose bitonic scratch (16 bytes per element of the sorted
/// count rounded up to a power of two) exceeds [`SCRATCH_LIMIT`], so at
/// most 2^24 elements are sorted per row.
fn check_row_scratch(op: &'static str, sorted: usize) -> Result<()> {
    let p = sorted
        .max(1)
        .checked_next_power_of_two()
        .ok_or(Error::Overflow("rank scratch"))?;
    if mul(p, 16, "rank scratch")? > SCRATCH_LIMIT {
        return Err(Error::InvalidArgument(format!(
            "{op}: sorting {sorted} elements per row needs more than the {} MiB scratch \
             limit; at most {} elements are supported",
            SCRATCH_LIMIT >> 20,
            SCRATCH_LIMIT / 16
        )));
    }
    Ok(())
}

impl Array {
    /// The `k` largest (or, unless `largest`, smallest) elements along the
    /// last axis, ordered from the first-ranked, and their indices as
    /// `index` (I32 or I64). Equal values rank by ascending index; NaN
    /// ranks above `+inf`, and `-0` equals `+0`. The outputs have this
    /// array's shape with the last extent `k`, which must not exceed it.
    pub fn topk(
        &self,
        stream: &Stream,
        k: usize,
        largest: bool,
        index: DType,
    ) -> Result<(Array, Array)> {
        let n = self.last_extent("topk")?;
        if k > n {
            return Err(Error::InvalidArgument(format!(
                "topk of {k} from an axis of {n}"
            )));
        }
        check_row_scratch("topk", k)?;
        self.ranking(stream, TOPK, k, largest, index)
    }

    /// The elements along the last axis in descending (or ascending)
    /// order, with the ranking rules of [`Self::topk`], and the indices
    /// that sort them.
    pub fn sort(&self, stream: &Stream, descending: bool, index: DType) -> Result<(Array, Array)> {
        let n = self.last_extent("sort")?;
        check_row_scratch("sort", n)?;
        self.ranking(stream, SORT, n, descending, index)
    }

    /// The distinct elements of the whole array in ascending order and
    /// their count as a one-element I64 array, both on the device. The
    /// values array has one element per input element; only the first
    /// `count` are defined. Equality follows the ranking key: `-0` equals
    /// `+0` and every NaN equals every other NaN (sorted last); of equal
    /// elements the one first in row-major order is kept.
    pub fn sorted_unique(&self, stream: &Stream) -> Result<(Array, Array)> {
        let n = self.element_count();
        check_row_scratch("sorted_unique", n)?;
        let flat = self.contiguous(stream)?.reshape(&[n])?;
        let mut count = Array::zeros(stream, DType::I64, &[1])?;
        let values = Array::empty(stream.device(), self.dtype, &[n])?;
        if n > 0 {
            flat.launch_ranking(stream, UNIQUE, n, false, &values, &mut count)?;
        }
        Ok((values, count))
    }

    fn last_extent(&self, op: &'static str) -> Result<usize> {
        let n = *self.shape().last().ok_or(Error::Layout {
            op,
            reason: "needs rank 1 or more".into(),
        })?;
        if n > i32::MAX as usize {
            return Err(Error::Overflow("ranked axis extent"));
        }
        Ok(n)
    }

    fn ranking(
        &self,
        stream: &Stream,
        mode: i32,
        k: usize,
        largest: bool,
        index: DType,
    ) -> Result<(Array, Array)> {
        check_index_dtype("topk", index, &ARG_INDEX_DTYPES)?;
        self.check_device(stream)?;
        let mut shape = self.shape().to_vec();
        *shape.last_mut().expect("rank checked") = k;
        let values = Array::empty(stream.device(), self.dtype, &shape)?;
        let mut indices = Array::empty(stream.device(), index, &shape)?;
        if values.element_count() > 0 {
            self.launch_ranking(stream, mode, k, largest, &values, &mut indices)?;
        }
        Ok((values, indices))
    }

    /// Launches one ranking kernel over the rows of the last axis. `out`
    /// is the indices for sort and top-k, and the count for unique.
    fn launch_ranking(
        &self,
        stream: &Stream,
        mode: i32,
        k: usize,
        largest: bool,
        values: &Array,
        out: &mut Array,
    ) -> Result<Completion> {
        let device = stream.device();
        let rank = self.rank();
        let n = self.shape()[rank - 1];
        let rows: usize = self.shape()[..rank - 1].iter().product();
        let sorted = if mode == TOPK { k } else { n };
        let p = sorted.max(1).next_power_of_two();
        let pair_bytes = mul(p, 16, "rank scratch")?;
        let blocks = rows
            .min(blocks_per_multiprocessor(device, 4) as usize)
            .min(SCRATCH_LIMIT / pair_bytes)
            .max(1);
        let scratch = device.allocate(mul(blocks, pair_bytes, "rank scratch")?)?;
        let mut geometry = Rows {
            dims: [1; 8],
            strides: [0; 8],
            last: self.strides()[rank - 1],
        };
        let lead = 8 - (rank - 1);
        for d in 0..rank - 1 {
            geometry.dims[lead + d] = self.shape()[d] as i64;
            geometry.strides[lead + d] = self.strides()[d];
        }
        let index = if mode == UNIQUE {
            DType::I64
        } else {
            out.dtype
        };
        let kernel = RankKernel {
            dtype: self.dtype,
            index,
        };
        let (function, _) = device.load_kernel(kernel.source()?, &KernelCompiler::global())?;
        let mut args = KernelArgs::new();
        let pointer = |args: &mut KernelArgs, array: &Array| -> Result<()> {
            let offset = mul(array.layout.offset(), array.dtype.size(), "operand offset")?;
            args.buffer_at(&array.buffer, offset)?;
            Ok(())
        };
        args.input_at(
            &self.buffer,
            mul(self.layout.offset(), self.dtype.size(), "operand offset")?,
        )?;
        pointer(&mut args, values)?;
        if mode == UNIQUE {
            args.value(0u64);
            pointer(&mut args, out)?;
        } else {
            pointer(&mut args, out)?;
            args.value(0u64);
        }
        args.buffer(&scratch);
        args.value(rows as i64)
            .value(n as i64)
            .value(k as i64)
            .value(p as i64)
            .value(mode)
            .value(i32::from(largest))
            .value(geometry);
        let block = eight_wavefronts(device)
            .next_power_of_two()
            .clamp(256, 1024);
        let config = LaunchConfig {
            grid: [blocks as u32, 1, 1],
            block: [block, 1, 1],
            shared_memory_bytes: 0,
        };
        // SAFETY: the arguments follow the template's parameter list. Every
        // row element the geometry addresses lies within the input (an
        // `Array` invariant), the value and index outputs are fresh
        // contiguous arrays of `rows * k` (or `n`) elements, the count is a
        // one-element I64 array, and each block uses its own `p` pairs of
        // the scratch buffer, which holds `blocks * p` pairs.
        unsafe { function.launch(stream, config, &args) }
    }
}
