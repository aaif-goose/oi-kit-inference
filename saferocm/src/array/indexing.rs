//! Index-driven data movement: gather, scatter, masked scatter,
//! concatenation, stacking and padding.
//!
//! # Index bounds
//!
//! Index arrays are I32, I64 or U32. An index `j` into an axis of length
//! `len` is valid in `-len..len`; a negative index counts from the end
//! (`j + len`). Kernels never read or write outside an array's layout:
//!
//! - a gather writes zero bits for an invalid index, and
//! - a scatter skips the update of an invalid index,
//!
//! and both set [`IndexStatus::OUT_OF_RANGE`] in the optional status
//! passed to them. The status is a device word that kernels only `or`
//! flags into, so checking it needs no host round trip on the hot path: the
//! caller reads it when it next synchronizes ([`IndexStatus::check`]), or
//! uses a copy of it ([`IndexStatus::snapshot`]) in further device work.
//! The word itself is never exposed, and an indexed operation rejects any
//! operand that shares bytes with the status it updates. Without a status
//! the bad indices still read and write nothing, but go unreported. When
//! a gather's result (`take`, `take_along_axis`) or a scatter's update
//! (`index_put`, `scatter_along_axis`) is empty while the index array is
//! not, no element would check an index, so with a status the whole index
//! array is checked in a separate launch instead: the flags never depend on
//! the other extents. [`Array::validate_indices`] checks an index array
//! synchronously.

use std::sync::{Arc, Mutex, OnceLock};

use crate::completion::Completion;
use crate::dtype::DType;
use crate::error::{mul, Error, Result};
use crate::kernel::{
    KernelArgs, KernelCompiler, KernelSource, KernelValue, LaunchConfig, TemplateArg,
};
use crate::kernels::{instantiated, SourceTable};
use crate::memory::{PinnedBuffer, Tracked};
use crate::stream::Stream;
use crate::sync::lock;

use super::kernels::{rank_bucket, storage_dtype, width_dtype, ARRAY_PRELUDE, WIDTHS};
use super::layout::{to_i64, Collapsed, InlineVec};
use super::{
    broadcast_shapes, check_disjoint, check_index_dtype, launch_config, push_bits, push_geometry,
    Array, Layout, PreparedLaunch, Scalar, MAX_RANK,
};

/// The index dtypes gathers and scatters accept.
pub const INDEX_DTYPES: [DType; 3] = [DType::I32, DType::I64, DType::U32];

/// The rank buckets of the indexed kernels (they have no contiguous path).
pub const INDEX_RANKS: [usize; 2] = [4, 8];

const FLAG: &str = r#"
#define SAFEROCM_FLAG(bit) \
    if (status != nullptr) { \
        __hip_atomic_fetch_or(status, (unsigned int)(bit), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); \
    }
"#;

const GATHER_BODY: &str = r#"
extern "C" __global__ void ENTRY(
    T* out, const T* src, const I* idx, unsigned int* status,
    long long axis_len, long long axis_stride, unsigned long long n SAFEROCM_GEOMETRY_PARAM)
{
    SAFEROCM_LOOP(n) {
        long long off[NOP];
        SAFEROCM_OFFSETS(i, off)
        long long j = (long long)idx[off[2]];
#if SKIP
        if (j < 0) {
            continue;
        }
        if (j >= axis_len) {
            SAFEROCM_FLAG(1)
            continue;
        }
#else
        if (j < 0) {
            j += axis_len;
        }
        if (j < 0 || j >= axis_len) {
            SAFEROCM_FLAG(1)
            out[off[0]] = (T)0;
            continue;
        }
#endif
        out[off[0]] = src[off[1] + j * axis_stride];
    }
}
"#;

const VALIDATE_BODY: &str = r#"
extern "C" __global__ void ENTRY(
    const I* idx, unsigned int* status, long long axis_len, unsigned long long n SAFEROCM_GEOMETRY_PARAM)
{
    SAFEROCM_LOOP(n) {
        long long off[NOP];
        SAFEROCM_OFFSETS(i, off)
        long long j = (long long)idx[off[0]];
        if (j < 0) {
            j += axis_len;
        }
        if (j < 0 || j >= axis_len) {
            SAFEROCM_FLAG(1)
        }
    }
}
"#;

const SCATTER_BODY: &str = r#"
#if MODE == 2
#if KIND == 0
__device__ inline T saferocm_sum(T a, T b) { return T_FROM_F32(T_TO_F32(a) + T_TO_F32(b)); }
#elif KIND == 1
__device__ inline T saferocm_sum(T a, T b) { return a + b; }
#else
__device__ inline T saferocm_sum(T a, T b) { return (T)((unsigned long long)a + (unsigned long long)b); }
#endif
__device__ inline void saferocm_atomic_add(T* p, T v) {
#if NATIVE
    __hip_atomic_fetch_add(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    unsigned int* word = (unsigned int*)((unsigned long long)p & ~3ull);
    const unsigned int shift = (unsigned int)((unsigned long long)p & 3ull) * 8u;
    const unsigned int mask = ((1u << (8u * (unsigned int)sizeof(T))) - 1u) << shift;
    unsigned int old = __hip_atomic_load(word, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    for (;;) {
        const T current = __builtin_bit_cast(T, (W)((old & mask) >> shift));
        const unsigned int bits = (unsigned int)__builtin_bit_cast(W, saferocm_sum(current, v));
        const unsigned int update = (old & ~mask) | (bits << shift);
        if (__hip_atomic_compare_exchange_weak(word, &old, update, __ATOMIC_RELAXED,
                                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) {
            break;
        }
    }
#endif
}
#endif
extern "C" __global__ void ENTRY(
    const T* values, T* dst, const I* idx, unsigned int* claims, unsigned int* status,
    long long axis_len, long long dst_axis_stride, long long claim_axis_stride,
    unsigned long long n SAFEROCM_GEOMETRY_PARAM)
{
    SAFEROCM_LOOP(n) {
        long long off[NOP];
        SAFEROCM_OFFSETS(i, off)
        long long j = (long long)idx[off[2]];
        if (j < 0) {
            j += axis_len;
        }
        if (j < 0 || j >= axis_len) {
            SAFEROCM_FLAG(1)
            continue;
        }
        T* p = dst + off[1] + j * dst_axis_stride;
        const T v = values[off[0]];
#if MODE == 0
        *p = v;
#elif MODE == 1
        unsigned int* claim = claims + off[3] + j * claim_axis_stride;
        if (__hip_atomic_fetch_add(claim, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) {
            SAFEROCM_FLAG(2)
        }
        *p = v;
#else
        saferocm_atomic_add(p, v);
#endif
    }
}
"#;

/// Threads of the single block that numbers the true mask positions.
const SCAN_BLOCK: u32 = 256;

const SCAN_BODY: &str = r#"
extern "C" __global__ void ENTRY(
    const saferocm_bool* mask, long long* pos, unsigned int* status,
    unsigned long long n, unsigned long long rows)
{
    __shared__ unsigned long long sums[BLOCK];
    const unsigned int t = threadIdx.x;
    unsigned long long carry = 0ull;
    for (unsigned long long base = 0ull; base < n; base += BLOCK) {
        const unsigned long long i = base + t;
        const unsigned long long v = (i < n && mask[i] != 0) ? 1ull : 0ull;
        sums[t] = v;
        __syncthreads();
        for (unsigned int step = 1u; step < BLOCK; step <<= 1) {
            const unsigned long long add = t >= step ? sums[t - step] : 0ull;
            __syncthreads();
            sums[t] += add;
            __syncthreads();
        }
        if (i < n) {
            pos[i] = v != 0ull ? (long long)(carry + sums[t] - 1ull) : -1ll;
        }
        carry += sums[BLOCK - 1];
        __syncthreads();
    }
    if (t == 0u && carry != rows) {
        SAFEROCM_FLAG(4)
    }
}
"#;

const PAD_BODY: &str = r#"
struct saferocm_pad_geometry {
    long long dims[RANK];
    long long out_strides[RANK];
    long long src_strides[RANK];
    long long before[RANK];
    long long src_dims[RANK];
};
extern "C" __global__ void ENTRY(
    T* out, const T* src, T value, unsigned long long n, saferocm_pad_geometry g)
{
    SAFEROCM_LOOP(n) {
        unsigned long long rest = i;
        long long o = 0;
        long long s = 0;
        bool inside = true;
        _Pragma("unroll") for (int d = RANK - 1; d >= 0; --d) {
            const unsigned long long dim = (unsigned long long)g.dims[d];
            const long long idx = (long long)(rest % dim);
            rest /= dim;
            o += idx * g.out_strides[d];
            long long k = idx - g.before[d];
#if EDGE
            k = k < 0 ? 0 : (k >= g.src_dims[d] ? g.src_dims[d] - 1 : k);
#else
            if (k < 0 || k >= g.src_dims[d]) {
                inside = false;
            }
#endif
            s += k * g.src_strides[d];
        }
        out[o] = inside ? src[s] : value;
    }
}
"#;

/// How a scatter combines a value with its destination element.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScatterMode {
    /// Stores the value. When several updates address one element, the
    /// element ends up holding exactly one of their values (no torn
    /// writes), but which one is unspecified.
    Overwrite,
    /// [`Self::Overwrite`] that also sets [`IndexStatus::DUPLICATE`] when
    /// several updates address one element. Uses a zeroed U32 scratch array
    /// of the destination's shape.
    Unique,
    /// Atomically adds the value, for every dtype except Bool. Integers
    /// wrap and are exact in any order. F32 and F64 add in their own
    /// precision; F16 and BF16 add in `float` and round each partial sum,
    /// so with several updates per element the float result depends on
    /// the order in which they arrive, which is not deterministic.
    Add,
}

impl ScatterMode {
    /// Whether the mode is defined for `dtype`.
    pub fn supports(self, dtype: DType) -> bool {
        self != Self::Add || dtype != DType::Bool
    }
}

/// Values for the positions [`Array::pad`] adds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PadMode {
    /// The value, cast to the array's dtype.
    Constant(Scalar),
    /// The nearest element of the input along each axis.
    Edge,
}

/// One kernel instantiation of the indexing family. `rank` is one of
/// [`INDEX_RANKS`], `width` one of [`WIDTHS`] and `index` one of
/// [`INDEX_DTYPES`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndexKernel {
    /// `out = src[.., idx, ..]`, zero for invalid indices.
    Gather {
        index: DType,
        width: usize,
        rank: usize,
    },
    /// Gather with I64 indices where a negative index leaves the output
    /// element untouched; used by masked scatter.
    GatherMasked { width: usize, rank: usize },
    /// Flags invalid indices.
    Validate { index: DType, rank: usize },
    /// Overwrite or unique scatter, moving `width`-byte elements.
    Scatter {
        index: DType,
        width: usize,
        rank: usize,
        unique: bool,
    },
    /// Atomic-add scatter of `dtype`.
    ScatterAdd {
        index: DType,
        dtype: DType,
        rank: usize,
    },
    /// Constant or edge padding.
    Pad {
        width: usize,
        rank: usize,
        edge: bool,
    },
    /// Numbers the true positions of a Bool mask in one block.
    MaskScan,
}

fn value_kind(dtype: DType) -> i64 {
    match dtype {
        DType::F32 | DType::F16 | DType::BF16 => 0,
        DType::F64 => 1,
        _ => 2,
    }
}

fn text(slot: &'static OnceLock<String>, operands: usize, body: &str) -> &'static str {
    slot.get_or_init(|| format!("#define NOP {operands}\n{ARRAY_PRELUDE}{FLAG}{body}"))
}

impl IndexKernel {
    /// The kernel source, instantiated once per process.
    pub fn source(&self) -> Result<&'static KernelSource> {
        let rank = |rank: usize| ("RANK", TemplateArg::Int(rank as i64));
        let ty = |dtype: DType| TemplateArg::Type(dtype);
        static GATHER: OnceLock<String> = OnceLock::new();
        static VALIDATE: OnceLock<String> = OnceLock::new();
        static SCATTER: OnceLock<String> = OnceLock::new();
        static SCAN: OnceLock<String> = OnceLock::new();
        static PAD: OnceLock<String> = OnceLock::new();
        match *self {
            Self::Gather {
                index,
                width,
                rank: r,
            } => {
                static TABLE: OnceLock<SourceTable> = OnceLock::new();
                instantiated(
                    &TABLE,
                    text(&GATHER, 3, GATHER_BODY),
                    "saferocm_gather",
                    &[
                        ("T", ty(width_dtype(width))),
                        ("I", ty(index)),
                        ("SKIP", TemplateArg::Int(0)),
                        rank(r),
                    ],
                )
            }
            Self::GatherMasked { width, rank: r } => {
                static TABLE: OnceLock<SourceTable> = OnceLock::new();
                instantiated(
                    &TABLE,
                    text(&GATHER, 3, GATHER_BODY),
                    "saferocm_gather",
                    &[
                        ("T", ty(width_dtype(width))),
                        ("I", ty(DType::I64)),
                        ("SKIP", TemplateArg::Int(1)),
                        rank(r),
                    ],
                )
            }
            Self::Validate { index, rank: r } => {
                static TABLE: OnceLock<SourceTable> = OnceLock::new();
                instantiated(
                    &TABLE,
                    text(&VALIDATE, 1, VALIDATE_BODY),
                    "saferocm_validate_indices",
                    &[("I", ty(index)), rank(r)],
                )
            }
            Self::Scatter {
                index,
                width,
                rank: r,
                unique,
            } => {
                static TABLE: OnceLock<SourceTable> = OnceLock::new();
                instantiated(
                    &TABLE,
                    text(&SCATTER, 4, SCATTER_BODY),
                    "saferocm_scatter",
                    &[
                        ("T", ty(width_dtype(width))),
                        ("I", ty(index)),
                        ("MODE", TemplateArg::Int(i64::from(unique))),
                        rank(r),
                    ],
                )
            }
            Self::ScatterAdd {
                index,
                dtype,
                rank: r,
            } => {
                static TABLE: OnceLock<SourceTable> = OnceLock::new();
                instantiated(
                    &TABLE,
                    text(&SCATTER, 4, SCATTER_BODY),
                    "saferocm_scatter_add",
                    &[
                        ("T", ty(dtype)),
                        ("W", ty(storage_dtype(dtype))),
                        ("I", ty(index)),
                        ("MODE", TemplateArg::Int(2)),
                        ("KIND", TemplateArg::Int(value_kind(dtype))),
                        ("NATIVE", TemplateArg::Int(i64::from(dtype.size() >= 4))),
                        rank(r),
                    ],
                )
            }
            Self::Pad {
                width,
                rank: r,
                edge,
            } => {
                static TABLE: OnceLock<SourceTable> = OnceLock::new();
                instantiated(
                    &TABLE,
                    text(&PAD, 2, PAD_BODY),
                    "saferocm_pad",
                    &[
                        ("T", ty(width_dtype(width))),
                        ("EDGE", TemplateArg::Int(i64::from(edge))),
                        rank(r),
                    ],
                )
            }
            Self::MaskScan => {
                static TABLE: OnceLock<SourceTable> = OnceLock::new();
                instantiated(
                    &TABLE,
                    text(&SCAN, 1, SCAN_BODY),
                    "saferocm_mask_scan",
                    &[("BLOCK", TemplateArg::Int(i64::from(SCAN_BLOCK)))],
                )
            }
        }
    }

    /// Every instantiation the indexing operators can launch: movement
    /// kernels per storage width, atomic add per dtype, each in every
    /// index dtype and rank bucket.
    pub fn catalogue() -> Vec<IndexKernel> {
        let mut kernels = vec![Self::MaskScan];
        for rank in INDEX_RANKS {
            for width in WIDTHS {
                kernels.push(Self::GatherMasked { width, rank });
                for edge in [false, true] {
                    kernels.push(Self::Pad { width, rank, edge });
                }
                for index in INDEX_DTYPES {
                    kernels.push(Self::Gather { index, width, rank });
                    for unique in [false, true] {
                        kernels.push(Self::Scatter {
                            index,
                            width,
                            rank,
                            unique,
                        });
                    }
                }
            }
            for index in INDEX_DTYPES {
                kernels.push(Self::Validate { index, rank });
                for dtype in DType::ALL {
                    if ScatterMode::Add.supports(dtype) {
                        kernels.push(Self::ScatterAdd { index, dtype, rank });
                    }
                }
            }
        }
        kernels
    }
}

/// A device word of error flags that indexed kernels set and never clear.
///
/// Clones share the word and the pinned slots its observations are copied
/// into.
#[derive(Clone, Debug)]
pub struct IndexStatus {
    word: Array,
    mailbox: Arc<Mutex<Mailbox>>,
}

/// Slots of one page of pinned memory per slab.
const MAILBOX_SLOTS: usize = 1024;

/// Four-byte pinned slots that observations copy the status word into.
/// A slot returns to `free` when its flags were read, or, for an
/// observation dropped unread, once its copy is releasable; a slot whose
/// copy failed is never reused. A dropped mailbox hands its slabs to
/// [`SLAB_POOL`] instead of freeing them.
#[derive(Default)]
struct Mailbox {
    slabs: Vec<PinnedBuffer>,
    free: Vec<(usize, usize)>,
    pending: Vec<(Completion, usize, usize)>,
}

/// A slab of a dropped mailbox with the copies into it that may still be
/// pending; it is handed out again once all of them are releasable.
struct PooledSlab {
    slab: PinnedBuffer,
    pending: Vec<Completion>,
}

/// Status slabs of dropped mailboxes, for every device. Freeing pinned
/// memory (`hipHostFree`) blocks the host until the device is idle, so a
/// status dropped with its context (a forked executor, say) must not free
/// its slabs while other streams are busy; they are kept for the next
/// status instead, for the life of the process.
static SLAB_POOL: Mutex<Vec<PooledSlab>> = Mutex::new(Vec::new());

/// Forgets the finished copies of the pooled slabs of device `ordinal`, so
/// that the pool does not keep the streams of closed timelines alive.
pub(crate) fn poll_status_slabs(ordinal: i32) {
    let mut pool = lock(&SLAB_POOL);
    for entry in pool
        .iter_mut()
        .filter(|entry| entry.slab.device().ordinal() == ordinal)
    {
        entry
            .pending
            .retain(|completion| !completion.resources_releasable());
        entry.slab.uses().forget_completed();
    }
}

impl std::fmt::Debug for Mailbox {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mailbox")
            .field("slabs", &self.slabs.len())
            .field("free", &self.free.len())
            .field("pending", &self.pending.len())
            .finish()
    }
}

impl Mailbox {
    fn acquire(&mut self, stream: &Stream) -> Result<(usize, usize)> {
        let free = &mut self.free;
        self.pending.retain(|(completion, slab, slot)| {
            if completion.resources_releasable() {
                free.push((*slab, *slot));
                false
            } else {
                true
            }
        });
        if let Some(slot) = self.free.pop() {
            return Ok(slot);
        }
        let ordinal = stream.device().ordinal();
        let pooled = {
            let mut pool = lock(&SLAB_POOL);
            pool.iter()
                .position(|entry| {
                    entry.slab.device().ordinal() == ordinal
                        && entry
                            .pending
                            .iter()
                            .all(|completion| completion.resources_releasable())
                })
                .map(|index| pool.swap_remove(index).slab)
        };
        let slab = self.slabs.len();
        self.slabs.push(match pooled {
            Some(slab) => slab,
            None => PinnedBuffer::new(stream.device(), MAILBOX_SLOTS * 4)?,
        });
        self.free
            .extend((1..MAILBOX_SLOTS).rev().map(|slot| (slab, slot)));
        Ok((slab, 0))
    }
}

impl Drop for Mailbox {
    fn drop(&mut self) {
        let mut pending: Vec<Vec<Completion>> = vec![Vec::new(); self.slabs.len()];
        for (completion, slab, _) in self.pending.drain(..) {
            pending[slab].push(completion);
        }
        let mut pool = lock(&SLAB_POOL);
        for (slab, pending) in self.slabs.drain(..).zip(pending) {
            pool.push(PooledSlab { slab, pending });
        }
    }
}

impl IndexStatus {
    /// An index was outside `-len..len`.
    pub const OUT_OF_RANGE: u32 = 1;
    /// A [`ScatterMode::Unique`] scatter addressed an element twice.
    pub const DUPLICATE: u32 = 2;
    /// A masked scatter's mask had a different number of true positions
    /// than the source has rows.
    pub const MASK_COUNT: u32 = 4;
    /// A block-FP8 activation block held a value that is not finite (see
    /// [`Array::round_block_fp8_rows`]).
    pub const NON_FINITE: u32 = 8;

    /// A cleared status on `stream`'s device.
    pub fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            word: Array::zeros(stream, DType::U32, &[1])?,
            mailbox: Arc::default(),
        })
    }

    /// A U32 array of shape `[1]` holding the flags set by work enqueued
    /// before on `stream`, for device-side use. It is a copy, so later
    /// flags do not change it and it can be any operand of an indexed
    /// operation that updates this status.
    pub fn snapshot(&self, stream: &Stream) -> Result<Array> {
        let mut out = Array::empty_on(stream, DType::U32, &[1])?;
        self.word.copy_into(stream, &mut out)?;
        Ok(out)
    }

    /// Clears the flags after the work enqueued before on `stream`.
    pub fn reset(&mut self, stream: &Stream) -> Result<Completion> {
        self.word.fill(stream, Scalar::U64(0))
    }

    /// The flags set by work enqueued before on `stream`; waits for it.
    pub fn read(&self, stream: &Stream) -> Result<u32> {
        Ok(self.word.to_vec::<u32>(stream)?[0])
    }

    /// [`Self::read`], failing with [`Error::IndexCheck`] if any flag is set.
    pub fn check(&self, stream: &Stream) -> Result<()> {
        flags_result(self.read(stream)?)
    }

    /// Enqueues a copy of the flags set by work enqueued before on
    /// `stream` into a four-byte pinned slot and returns without waiting.
    /// The observation reports them once its copy has completed. Slots
    /// come from pinned pages owned by this status (shared by its clones),
    /// not from the staging pool, so live observations hold four bytes
    /// each.
    pub fn observe(&self, stream: &Stream) -> Result<StatusObservation> {
        observe_word(&self.mailbox, stream, &self.word)
    }

    /// [`Self::observe`], then clears the flags after the copy on
    /// `stream`, so the next observation reports only flags set by work
    /// enqueued after this call. Neither step waits.
    pub fn observe_and_reset(&mut self, stream: &Stream) -> Result<StatusObservation> {
        let observation = self.observe(stream)?;
        self.reset(stream)?;
        Ok(observation)
    }
}

/// Enqueues a copy of the U32 element of `word` into a slot of `mailbox`.
fn observe_word(
    mailbox: &Arc<Mutex<Mailbox>>,
    stream: &Stream,
    word: &Array,
) -> Result<StatusObservation> {
    word.check_device(stream)?;
    let offset = mul(word.layout.offset(), DType::U32.size(), "word offset")?;
    let mut slots = lock(mailbox);
    let (slab, slot) = slots.acquire(stream)?;
    let copied =
        stream.copy_device_to_host(&word.buffer, offset, &mut slots.slabs[slab], slot * 4, 4);
    let completion = match copied {
        Ok(completion) => completion,
        Err(error) => {
            slots.free.push((slab, slot));
            return Err(error);
        }
    };
    Ok(StatusObservation {
        mailbox: Arc::clone(mailbox),
        slot: Mutex::new(Some((slab, slot))),
        completion,
        flags: OnceLock::new(),
    })
}

/// Four-byte pinned slots that single U32 words are copied into without
/// waiting, as [`IndexStatus::observe`] copies its flags. Clones share the
/// slots.
#[derive(Clone, Debug, Default)]
pub struct WordMailbox {
    mailbox: Arc<Mutex<Mailbox>>,
}

impl WordMailbox {
    /// Enqueues a copy of `word`, a U32 array of one element, as written by
    /// the work enqueued before on `stream`, and returns without waiting;
    /// the observation's [`StatusObservation::flags`] is the copied word.
    pub fn observe(&self, stream: &Stream, word: &Array) -> Result<StatusObservation> {
        word.expect_dtype("observe word", DType::U32)?;
        if word.element_count() != 1 {
            return Err(Error::InvalidArgument(format!(
                "a word observation copies one element, got shape {:?}",
                word.shape()
            )));
        }
        observe_word(&self.mailbox, stream, word)
    }
}

fn flags_result(flags: u32) -> Result<()> {
    match flags {
        0 => Ok(()),
        flags => Err(Error::IndexCheck { flags }),
    }
}

/// A pending host copy of an [`IndexStatus`] word, from
/// [`IndexStatus::observe`], or of another word, from
/// [`WordMailbox::observe`] (its "flags" are then that word). Its pinned
/// slot is released when the flags are first read; dropping it unread
/// releases the slot once the copy is releasable.
pub struct StatusObservation {
    mailbox: Arc<Mutex<Mailbox>>,
    slot: Mutex<Option<(usize, usize)>>,
    completion: Completion,
    flags: OnceLock<u32>,
}

impl std::fmt::Debug for StatusObservation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StatusObservation")
            .field("flags", &self.flags.get())
            .finish_non_exhaustive()
    }
}

impl StatusObservation {
    /// The completion of the copy.
    pub fn completion(&self) -> Completion {
        self.completion.clone()
    }

    /// Reads the slot after the copy completed and releases it.
    fn take(&self) -> Result<u32> {
        let mut slot = lock(&self.slot);
        if let Some(flags) = self.flags.get() {
            return Ok(*flags);
        }
        let (slab, index) = slot.expect("an unread observation holds its slot");
        let mut mailbox = lock(&self.mailbox);
        // SAFETY: the only transfer writing this slot is this
        // observation's copy, which has completed, and the slot is not
        // reused before it is released below.
        let flags = unsafe { mailbox.slabs[slab].read_u32_unsynchronized(index * 4)? };
        mailbox.free.push((slab, index));
        *slot = None;
        Ok(*self.flags.get_or_init(|| flags))
    }

    /// The observed flags once the copy has completed, or `None` while it
    /// is pending. Never blocks.
    pub fn try_flags(&self) -> Result<Option<u32>> {
        if let Some(flags) = self.flags.get() {
            return Ok(Some(*flags));
        }
        if !self.completion.is_complete()? {
            return Ok(None);
        }
        self.take().map(Some)
    }

    /// The observed flags, after waiting for the copy.
    pub fn flags(&self) -> Result<u32> {
        if let Some(flags) = self.flags.get() {
            return Ok(*flags);
        }
        self.completion.wait()?;
        self.take()
    }

    /// [`Self::flags`], failing with [`Error::IndexCheck`] when a flag is
    /// set.
    pub fn check(&self) -> Result<()> {
        flags_result(self.flags()?)
    }
}

impl Drop for StatusObservation {
    fn drop(&mut self) {
        let slot = self
            .slot
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner())
            .take();
        if let Some((slab, index)) = slot {
            lock(&self.mailbox)
                .pending
                .push((self.completion.clone(), slab, index));
        }
    }
}

fn check_axis(op: &'static str, axis: usize, rank: usize) -> Result<()> {
    if axis >= rank {
        return Err(Error::Layout {
            op,
            reason: format!("axis {axis} out of range for rank {rank}"),
        });
    }
    Ok(())
}

fn shape_mismatch(op: &'static str, lhs: &[usize], rhs: &[usize]) -> Error {
    Error::ShapeMismatch {
        op,
        lhs: lhs.to_vec(),
        rhs: rhs.to_vec(),
    }
}

/// Shape `pre ++ middle ++ post`, where `pre` and `post` are `shape`
/// around `axis`.
fn splice(shape: &[usize], axis: usize, middle: &[usize]) -> Spliced<usize> {
    shape[..axis]
        .iter()
        .chain(middle)
        .chain(&shape[axis + 1..])
        .copied()
        .collect()
}

/// A spliced shape or its strides: up to two ranks, inline. Results above
/// `MAX_RANK` are rejected later by the layout they are used for.
type Spliced<T> = InlineVec<T, { 2 * MAX_RANK }>;

/// Strides over `splice(shape, axis, middle)`: `outer` around the axis and
/// `inner` (or zeros) over the middle dimensions.
fn splice_strides(
    outer: &[i64],
    axis: usize,
    middle: usize,
    inner: Option<&[i64]>,
) -> Spliced<i64> {
    let middle: Spliced<i64> = match inner {
        Some(inner) => inner.iter().copied().collect(),
        None => (0..middle).map(|_| 0).collect(),
    };
    outer[..axis]
        .iter()
        .chain(middle.iter())
        .chain(&outer[axis + 1..])
        .copied()
        .collect()
}

fn push_operand(args: &mut KernelArgs, array: &Array) -> Result<()> {
    let offset = mul(array.layout.offset(), array.dtype.size(), "operand offset")?;
    args.buffer_at(&array.buffer, offset)?;
    Ok(())
}

fn push_input(args: &mut KernelArgs, array: &Array) -> Result<()> {
    let offset = mul(array.layout.offset(), array.dtype.size(), "operand offset")?;
    args.input_at(&array.buffer, offset)?;
    Ok(())
}

pub(super) fn push_status(args: &mut KernelArgs, status: Option<&IndexStatus>) -> Result<()> {
    match status {
        Some(status) => push_operand(args, &status.word),
        None => {
            args.value(0u64);
            Ok(())
        }
    }
}

/// Checks the status word's device and that no operand of the kernel that
/// sets its flags shares bytes with it: the kernel updates the word
/// atomically while reading or writing the operands.
pub(super) fn check_status(
    op: &'static str,
    stream: &Stream,
    status: Option<&IndexStatus>,
    operands: &[&Array],
) -> Result<()> {
    let Some(status) = status else {
        return Ok(());
    };
    status.word.check_device(stream)?;
    let Some((low, high)) = status.word.byte_span()? else {
        return Ok(());
    };
    for operand in operands {
        if !operand.buffer.same_allocation(&status.word.buffer) {
            continue;
        }
        if let Some((a, b)) = operand.byte_span()? {
            if a < high && low < b {
                return Err(Error::Layout {
                    op,
                    reason: "an operand overlaps the index status word".into(),
                });
            }
        }
    }
    Ok(())
}

/// Pushes the collapsed geometry of `shape` and `operands` and returns the
/// rank bucket.
fn push_index_geometry(args: &mut KernelArgs, shape: &[usize], operands: &[&[i64]]) -> usize {
    let collapsed = Collapsed::from_strides(shape, operands);
    let rank = rank_bucket(false, collapsed.dims.len());
    match (rank, operands.len()) {
        (4, 1) => push_geometry::<4, 1>(args, &collapsed),
        (4, 3) => push_geometry::<4, 3>(args, &collapsed),
        (4, 4) => push_geometry::<4, 4>(args, &collapsed),
        (8, 1) => push_geometry::<8, 1>(args, &collapsed),
        (8, 3) => push_geometry::<8, 3>(args, &collapsed),
        (8, 4) => push_geometry::<8, 4>(args, &collapsed),
        _ => unreachable!("indexed kernels take 1, 3 or 4 operands in bucket 4 or 8"),
    }
    rank
}

/// Launches `source` over `n` elements with the array layer's launch shape.
///
/// # Safety
/// `args` must match the kernel's parameters, and the kernel must stay
/// within the buffers for `n` elements.
unsafe fn launch(
    stream: &Stream,
    source: &'static KernelSource,
    n: usize,
    args: &KernelArgs,
) -> Result<Completion> {
    let device = stream.device();
    let (function, _) = device.load_kernel(source, &KernelCompiler::global())?;
    // SAFETY: forwarded from the caller.
    unsafe { function.launch(stream, launch_config(device, n)?, args) }
}

/// A gather writing every element of `dst` from `src` at its operand
/// position plus `index * axis_stride`, the index read from `indices` at
/// its operand position. `src_strides` and `index_strides` are over
/// `dst`'s shape; `src` with `src_strides` and the index in `0..axis_len`
/// along `axis_stride` must address only elements of `src`'s layout.
#[allow(clippy::too_many_arguments)]
fn gather_launch(
    stream: &Stream,
    dst: &mut Array,
    src: &Array,
    src_strides: &[i64],
    indices: &Array,
    index_strides: &[i64],
    axis_len: usize,
    axis_stride: i64,
    status: Option<&IndexStatus>,
    masked: bool,
) -> Result<Completion> {
    let prepared = gather_prepare(
        stream,
        dst,
        src,
        src_strides,
        indices,
        index_strides,
        axis_len,
        axis_stride,
        status,
        masked,
    )?;
    prepared.map_or(Ok(Completion::ready()), |prepared| prepared.run(stream))
}

/// [`gather_launch`], prepared without enqueuing; `None` when `dst` is
/// empty.
#[allow(clippy::too_many_arguments)]
fn gather_prepare(
    stream: &Stream,
    dst: &mut Array,
    src: &Array,
    src_strides: &[i64],
    indices: &Array,
    index_strides: &[i64],
    axis_len: usize,
    axis_stride: i64,
    status: Option<&IndexStatus>,
    masked: bool,
) -> Result<Option<PreparedLaunch>> {
    let n = dst.element_count();
    if n == 0 {
        return Ok(None);
    }
    let mut args = KernelArgs::new();
    push_operand(&mut args, dst)?;
    push_input(&mut args, src)?;
    push_input(&mut args, indices)?;
    push_status(&mut args, status)?;
    args.value(to_i64(axis_len, "axis length")?);
    args.value(axis_stride);
    args.value(n as u64);
    let layout = dst.layout;
    let rank = push_index_geometry(
        &mut args,
        layout.shape(),
        &[dst.strides(), src_strides, index_strides],
    );
    let width = dst.dtype.size();
    let kernel = if masked {
        IndexKernel::GatherMasked { width, rank }
    } else {
        IndexKernel::Gather {
            index: indices.dtype,
            width,
            rank,
        }
    };
    // SAFETY: the kernel takes (out, src, idx, status-or-null, i64 length,
    // i64 stride, u64 n, geometry for 3 operands). The output and index
    // positions lie within their layouts; the source position is a valid
    // position of `src` outside the axis plus `j * axis_stride` with `j`
    // checked against `0..axis_len`, so it lies within `src`'s layout.
    // `check_disjoint` rejected outputs that overlap an input.
    let device = stream.device();
    let (function, _) = device.load_kernel(kernel.source()?, &KernelCompiler::global())?;
    let config = launch_config(device, n)?;
    Ok(Some(unsafe { PreparedLaunch::new(function, config, args) }))
}

/// What a scatter reads and writes over the update shape `shape`.
struct ScatterPlan<'a> {
    op: &'static str,
    shape: Vec<usize>,
    values: Layout,
    /// `dst` strides over `shape`, zero along the index dimensions.
    dst_strides: Vec<i64>,
    dst_axis: usize,
    /// The number of index dimensions replacing `dst_axis` in `shape`
    /// for an index put, or `None` for a scatter along the axis.
    middle: Option<usize>,
    indices: &'a Array,
    index_strides: Vec<i64>,
}

impl ScatterPlan<'_> {
    /// Strides over `shape` for an array of the destination's shape with
    /// `strides`, zero along the index dimensions.
    fn project(&self, strides: &[i64]) -> Vec<i64> {
        match self.middle {
            Some(middle) => splice_strides(strides, self.dst_axis, middle, None).to_vec(),
            None => {
                let mut over = strides.to_vec();
                over[self.dst_axis] = 0;
                over
            }
        }
    }
}

impl Array {
    /// The elements at `indices` along `axis` (an index select): the
    /// result has shape `shape[..axis] ++ indices.shape ++ shape[axis + 1..]`.
    /// See the module documentation for invalid indices and `status`.
    pub fn take(
        &self,
        stream: &Stream,
        indices: &Array,
        axis: usize,
        status: Option<&IndexStatus>,
    ) -> Result<Array> {
        check_axis("take", axis, self.rank())?;
        let shape = splice(self.shape(), axis, indices.shape());
        let mut out = Array::empty_on(stream, self.dtype, &shape)?;
        self.take_into(stream, indices, axis, status, &mut out)?;
        Ok(out)
    }

    /// [`Self::take`] into `dst`, which must have the result's shape and
    /// this array's dtype and must not overlap `self` or `indices`.
    pub fn take_into(
        &self,
        stream: &Stream,
        indices: &Array,
        axis: usize,
        status: Option<&IndexStatus>,
        dst: &mut Array,
    ) -> Result<Completion> {
        const OP: &str = "take";
        check_axis(OP, axis, self.rank())?;
        check_index_dtype(OP, indices.dtype, &INDEX_DTYPES)?;
        self.expect_dtype_of(OP, dst.dtype)?;
        let shape = splice(self.shape(), axis, indices.shape());
        if dst.shape() != shape.as_slice() {
            return Err(shape_mismatch(OP, &shape, dst.shape()));
        }
        for array in [self, indices, &*dst] {
            array.check_device(stream)?;
        }
        check_status(OP, stream, status, &[self, indices, dst])?;
        check_disjoint(OP, dst, &[self, indices])?;
        if dst.element_count() == 0 {
            // No element is gathered, so no index would be checked; check
            // them on their own so invalid ones are still reported.
            return match status {
                Some(status) => indices.validate_launch(stream, self.shape()[axis], status),
                None => Ok(Completion::ready()),
            };
        }
        let src_strides = splice_strides(self.strides(), axis, indices.rank(), None);
        let index_strides: Spliced<i64> = (0..axis)
            .map(|_| 0)
            .chain(indices.strides().iter().copied())
            .chain(std::iter::repeat(0))
            .take(shape.len())
            .collect();
        gather_launch(
            stream,
            dst,
            self,
            &src_strides,
            indices,
            &index_strides,
            self.shape()[axis],
            self.strides()[axis],
            status,
            false,
        )
    }

    /// `out[.., i, ..] = self[.., indices[.., i, ..], ..]` along `axis`
    /// (take along axis). `indices` has this array's rank; along every
    /// other axis the two broadcast, and the result has `indices`' extent
    /// along `axis`.
    pub fn take_along_axis(
        &self,
        stream: &Stream,
        indices: &Array,
        axis: usize,
        status: Option<&IndexStatus>,
    ) -> Result<Array> {
        let shape = self.along_shape(indices, axis)?;
        let mut out = Array::empty_on(stream, self.dtype, &shape)?;
        self.take_along_axis_into(stream, indices, axis, status, &mut out)?;
        Ok(out)
    }

    fn along_shape(&self, indices: &Array, axis: usize) -> Result<Vec<usize>> {
        const OP: &str = "take_along_axis";
        check_axis(OP, axis, self.rank())?;
        if indices.rank() != self.rank() {
            return Err(shape_mismatch(OP, self.shape(), indices.shape()));
        }
        let mut outer = self.shape().to_vec();
        outer[axis] = 1;
        let mut shape = broadcast_shapes(OP, &outer, indices.shape())?;
        shape[axis] = indices.shape()[axis];
        Ok(shape)
    }

    /// [`Self::take_along_axis`] into `dst`.
    pub fn take_along_axis_into(
        &self,
        stream: &Stream,
        indices: &Array,
        axis: usize,
        status: Option<&IndexStatus>,
        dst: &mut Array,
    ) -> Result<Completion> {
        const OP: &str = "take_along_axis";
        let shape = self.along_shape(indices, axis)?;
        check_index_dtype(OP, indices.dtype, &INDEX_DTYPES)?;
        self.expect_dtype_of(OP, dst.dtype)?;
        if dst.shape() != shape.as_slice() {
            return Err(shape_mismatch(OP, &shape, dst.shape()));
        }
        for array in [self, indices, &*dst] {
            array.check_device(stream)?;
        }
        check_status(OP, stream, status, &[self, indices, dst])?;
        check_disjoint(OP, dst, &[self, indices])?;
        if dst.element_count() == 0 {
            // As for `take`: the indices are checked on their own.
            return match status {
                Some(status) => indices.validate_launch(stream, self.shape()[axis], status),
                None => Ok(Completion::ready()),
            };
        }
        let src_strides: Vec<i64> = (0..self.rank())
            .map(|d| {
                if d == axis || self.shape()[d] == 1 {
                    0
                } else {
                    self.strides()[d]
                }
            })
            .collect();
        let index_layout = indices.layout.broadcast_to(&shape)?;
        gather_launch(
            stream,
            dst,
            self,
            &src_strides,
            indices,
            index_layout.strides(),
            self.shape()[axis],
            self.strides()[axis],
            status,
            false,
        )
    }

    /// Checks that every element of this index array lies in `-len..len`.
    /// Enqueues a check on `stream` and waits for it; fails with
    /// [`Error::IndexCheck`] otherwise.
    pub fn validate_indices(&self, stream: &Stream, len: usize) -> Result<()> {
        check_index_dtype("validate_indices", self.dtype, &INDEX_DTYPES)?;
        self.check_device(stream)?;
        let status = IndexStatus::new(stream)?;
        self.validate_launch(stream, len, &status)?;
        status.check(stream)
    }

    /// Enqueues a check that sets [`IndexStatus::OUT_OF_RANGE`] in
    /// `status` if an element of this index array lies outside `-len..len`.
    fn validate_launch(
        &self,
        stream: &Stream,
        len: usize,
        status: &IndexStatus,
    ) -> Result<Completion> {
        check_index_dtype("validate_indices", self.dtype, &INDEX_DTYPES)?;
        self.check_device(stream)?;
        status.word.check_device(stream)?;
        let n = self.element_count();
        if n == 0 {
            return Ok(Completion::ready());
        }
        let mut args = KernelArgs::new();
        push_input(&mut args, self)?;
        push_status(&mut args, Some(status))?;
        args.value(to_i64(len, "axis length")?);
        args.value(n as u64);
        let rank = push_index_geometry(&mut args, self.shape(), &[self.strides()]);
        let kernel = IndexKernel::Validate {
            index: self.dtype,
            rank,
        };
        // SAFETY: the kernel takes (idx, status, i64 length, u64 n,
        // geometry for 1 operand) and reads only the index layout's
        // elements and writes only the status word, which the callers'
        // `check_status` keeps from overlapping the index array.
        unsafe { launch(stream, kernel.source()?, n, &args) }
    }

    /// Writes `values` into this array at `indices` along `axis` (an index
    /// put, the inverse of [`Self::take`]): `values` broadcasts to
    /// `shape[..axis] ++ indices.shape ++ shape[axis + 1..]`, and its
    /// element at `(pre, i, post)` updates `self[pre, indices[i], post]`.
    /// Invalid indices skip their updates (see the module documentation).
    /// `values` must have this array's dtype, and neither it nor `indices`
    /// may overlap this array.
    pub fn index_put(
        &mut self,
        stream: &Stream,
        axis: usize,
        indices: &Array,
        values: &Array,
        mode: ScatterMode,
        status: Option<&IndexStatus>,
    ) -> Result<Completion> {
        const OP: &str = "index_put";
        check_axis(OP, axis, self.rank())?;
        let shape = splice(self.shape(), axis, indices.shape());
        let values_layout = values.layout.broadcast_to(&shape)?;
        let mut index_strides = vec![0; axis];
        index_strides.extend_from_slice(indices.strides());
        index_strides.resize(shape.len(), 0);
        let mut plan = ScatterPlan {
            op: OP,
            dst_strides: Vec::new(),
            middle: Some(indices.rank()),
            shape: shape.to_vec(),
            values: values_layout,
            dst_axis: axis,
            indices,
            index_strides,
        };
        plan.dst_strides = plan.project(self.strides());
        self.scatter(stream, plan, values, mode, status)
    }

    /// Writes `values` along `axis` at `indices` (scatter along axis):
    /// `values` has this array's shape except along `axis`; `indices`
    /// broadcasts to `values`' shape, and `values[.., i, ..]` updates
    /// `self[.., indices[.., i, ..], ..]`. Otherwise as [`Self::index_put`].
    pub fn scatter_along_axis(
        &mut self,
        stream: &Stream,
        axis: usize,
        indices: &Array,
        values: &Array,
        mode: ScatterMode,
        status: Option<&IndexStatus>,
    ) -> Result<Completion> {
        const OP: &str = "scatter_along_axis";
        check_axis(OP, axis, self.rank())?;
        let shape = values.shape().to_vec();
        let matches = values.rank() == self.rank()
            && (0..self.rank()).all(|d| d == axis || shape[d] == self.shape()[d]);
        if !matches {
            return Err(shape_mismatch(OP, self.shape(), &shape));
        }
        let index_layout = indices.layout.broadcast_to(&shape)?;
        let mut plan = ScatterPlan {
            op: OP,
            values: values.layout,
            dst_strides: Vec::new(),
            middle: None,
            shape,
            dst_axis: axis,
            indices,
            index_strides: index_layout.strides().to_vec(),
        };
        plan.dst_strides = plan.project(self.strides());
        self.scatter(stream, plan, values, mode, status)
    }

    fn scatter(
        &mut self,
        stream: &Stream,
        plan: ScatterPlan<'_>,
        values: &Array,
        mode: ScatterMode,
        status: Option<&IndexStatus>,
    ) -> Result<Completion> {
        let op = plan.op;
        check_index_dtype(op, plan.indices.dtype, &INDEX_DTYPES)?;
        values.expect_dtype_of(op, self.dtype)?;
        if !mode.supports(self.dtype) {
            return Err(Error::UnsupportedDType {
                op,
                dtype: self.dtype,
            });
        }
        for array in [&*self, plan.indices, values] {
            array.check_device(stream)?;
        }
        check_status(op, stream, status, &[self, values, plan.indices])?;
        check_disjoint(op, self, &[values, plan.indices])?;
        let n = element_count_of(&plan.shape)?;
        let axis = plan.dst_axis;
        if n == 0 {
            // No update runs, so no index would be checked; check them on
            // their own so invalid ones are still reported.
            return match status {
                Some(status) => plan
                    .indices
                    .validate_launch(stream, self.shape()[axis], status),
                None => Ok(Completion::ready()),
            };
        }
        let claims = match mode {
            ScatterMode::Unique => Some(Array::zeros(stream, DType::U32, self.shape())?),
            _ => None,
        };
        let (claim_strides, claim_axis_stride) = match &claims {
            Some(claims) => (plan.project(claims.strides()), claims.strides()[axis]),
            None => (vec![0; plan.shape.len()], 0),
        };
        let mut args = KernelArgs::new();
        let mut values_view = values.clone();
        values_view.layout = plan.values;
        push_input(&mut args, &values_view)?;
        push_operand(&mut args, self)?;
        push_input(&mut args, plan.indices)?;
        match &claims {
            Some(claims) => push_operand(&mut args, claims)?,
            None => {
                args.value(0u64);
            }
        }
        push_status(&mut args, status)?;
        args.value(to_i64(self.shape()[axis], "axis length")?);
        args.value(self.strides()[axis]);
        args.value(claim_axis_stride);
        args.value(n as u64);
        let rank = push_index_geometry(
            &mut args,
            &plan.shape,
            &[
                plan.values.strides(),
                &plan.dst_strides,
                &plan.index_strides,
                &claim_strides,
            ],
        );
        let index = plan.indices.dtype;
        let width = self.dtype.size();
        let kernel = match mode {
            ScatterMode::Add => IndexKernel::ScatterAdd {
                index,
                dtype: self.dtype,
                rank,
            },
            _ => IndexKernel::Scatter {
                index,
                width,
                rank,
                unique: mode == ScatterMode::Unique,
            },
        };
        // SAFETY: the kernel takes (values, dst, idx, claims-or-null,
        // status-or-null, i64 length, i64 dst stride, i64 claim stride, u64
        // n, geometry for 4 operands). Value and index positions lie within
        // their (broadcast) layouts. The destination position is a position
        // of `self` outside the axis plus `j` times the axis stride with `j`
        // checked against `0..len`, so it lies within `self`'s layout, and
        // likewise for the claims, which have `self`'s shape; claims are
        // only touched in unique mode, where they are non-null. Sub-word
        // atomic adds update the aligned 32-bit word holding the element,
        // which lies within the allocation (allocations are multiples of
        // 512 bytes), with a compare-and-swap that preserves the other bytes.
        // `check_disjoint` rejected inputs overlapping the destination.
        unsafe { launch(stream, kernel.source()?, n, &args) }
    }

    /// Writes the rows of `source` into the positions where `mask` is true,
    /// in row-major order of those positions (masked scatter). `mask` is
    /// Bool with the leading `mask.rank()` dimensions of this array;
    /// `source` has shape `[rows] ++ shape[mask.rank()..]` and this array's
    /// dtype. Positions where `mask` is false keep their values.
    ///
    /// The true positions are numbered on the device, so the count is not
    /// known on the host: when it differs from `rows`,
    /// [`IndexStatus::MASK_COUNT`] is set, true positions beyond `rows` are
    /// left unchanged and also set [`IndexStatus::OUT_OF_RANGE`]. Uses an
    /// I64 scratch array of the mask's shape, numbered by one block.
    pub fn masked_scatter(
        &mut self,
        stream: &Stream,
        mask: &Array,
        source: &Array,
        status: Option<&IndexStatus>,
    ) -> Result<Completion> {
        const OP: &str = "masked_scatter";
        mask.expect_dtype(OP, DType::Bool)?;
        source.expect_dtype_of(OP, self.dtype)?;
        let lead = mask.rank();
        if lead > self.rank() || mask.shape() != &self.shape()[..lead] {
            return Err(shape_mismatch(OP, self.shape(), mask.shape()));
        }
        let rows = source.shape().first().copied().unwrap_or(0);
        let mut expected = vec![rows];
        expected.extend_from_slice(&self.shape()[lead..]);
        if source.shape() != expected.as_slice() {
            return Err(shape_mismatch(OP, &expected, source.shape()));
        }
        for array in [&*self, mask, source] {
            array.check_device(stream)?;
        }
        check_status(OP, stream, status, &[self, mask, source])?;
        check_disjoint(OP, self, &[mask, source])?;
        // Every launch is prepared before the first is enqueued.
        let count = mask.element_count();
        let (mask, mask_copy) = if mask.is_contiguous() {
            (mask.clone(), None)
        } else {
            let mut copy = Array::empty_on(stream, mask.dtype, mask.shape())?;
            let prepared = mask.prepare_copy(stream, &mut copy)?;
            (copy, prepared)
        };
        let positions = Array::empty_on(stream, DType::I64, mask.shape())?;
        let mut args = KernelArgs::new();
        push_input(&mut args, &mask)?;
        push_operand(&mut args, &positions)?;
        push_status(&mut args, status)?;
        args.value(count as u64);
        args.value(rows as u64);
        let config = LaunchConfig::linear(SCAN_BLOCK as usize, SCAN_BLOCK)?;
        let device = stream.device();
        let (function, _) =
            device.load_kernel(IndexKernel::MaskScan.source()?, &KernelCompiler::global())?;
        // SAFETY: the kernel takes (mask, positions, status-or-null, u64 n,
        // u64 rows), runs as one block of `SCAN_BLOCK` threads, and touches
        // only the first `n` elements of the contiguous mask and positions,
        // which both hold `n` elements, and the status word.
        let scan = unsafe { PreparedLaunch::new(function, config, args) };
        let shape = self.shape().to_vec();
        let mut source_strides = vec![0; lead];
        source_strides.extend_from_slice(&source.strides()[1..]);
        let mut position_strides = positions.strides().to_vec();
        position_strides.resize(shape.len(), 0);
        let row_stride = source.strides()[0];
        let gather = gather_prepare(
            stream,
            self,
            source,
            &source_strides,
            &positions,
            &position_strides,
            rows,
            row_stride,
            status,
            true,
        )?;
        if let Some(copy) = mask_copy {
            copy.run(stream)?;
        }
        let scanned = scan.run(stream)?;
        gather.map_or(Ok(scanned), |gather| gather.run(stream))
    }

    /// The inputs joined along `axis`. They must share the dtype, rank and
    /// every other dimension.
    pub fn concatenate(stream: &Stream, inputs: &[&Array], axis: usize) -> Result<Array> {
        let (dtype, shape) = concat_shape(inputs, axis)?;
        let mut out = Array::empty_on(stream, dtype, &shape)?;
        Self::concatenate_into(stream, inputs, axis, &mut out)?;
        Ok(out)
    }

    /// [`Self::concatenate`] into `dst`: each non-empty input is copied
    /// into its range of `dst` along `axis`, all in one launch when there
    /// are at most [`MAX_COPY_PAIRS`](super::MAX_COPY_PAIRS) of them and
    /// their ranges occupy disjoint byte spans (as with a single leading
    /// row), otherwise one copy per input. No input may overlap `dst`.
    pub fn concatenate_into(
        stream: &Stream,
        inputs: &[&Array],
        axis: usize,
        dst: &mut Array,
    ) -> Result<Completion> {
        const OP: &str = "concatenate";
        let (dtype, shape) = concat_shape(inputs, axis)?;
        expect_dtype(OP, dtype, dst.dtype)?;
        if dst.shape() != shape.as_slice() {
            return Err(shape_mismatch(OP, &shape, dst.shape()));
        }
        dst.check_device(stream)?;
        for input in inputs {
            input.check_device(stream)?;
        }
        check_disjoint(OP, dst, inputs)?;
        let filled: Vec<&Array> = inputs
            .iter()
            .copied()
            .filter(|input| input.element_count() > 0)
            .collect();
        if (2..=super::MAX_COPY_PAIRS).contains(&filled.len()) {
            let mut parts = Vec::with_capacity(filled.len());
            let mut start = 0;
            for input in inputs {
                let len = input.shape()[axis];
                if input.element_count() > 0 {
                    parts.push(dst.narrow(axis, start, len)?);
                }
                start += len;
            }
            let mut pairs: Vec<(&Array, &mut Array)> =
                filled.iter().copied().zip(parts.iter_mut()).collect();
            // Parts whose byte spans interleave (several leading rows) are
            // refused before anything is enqueued; they copy one by one.
            match Self::copy_pairs(stream, &mut pairs) {
                Err(Error::Layout { .. }) => {}
                result => return result,
            }
        }
        // Every copy is prepared before the first is enqueued.
        let mut copies = Vec::with_capacity(inputs.len());
        let mut start = 0;
        for input in inputs {
            let len = input.shape()[axis];
            if input.element_count() > 0 {
                let mut part = dst.narrow(axis, start, len)?;
                copies.extend(input.prepare_copy(stream, &mut part)?);
            }
            start += len;
        }
        let mut completion = Completion::ready();
        for copy in &copies {
            completion = copy.run(stream)?;
        }
        Ok(completion)
    }

    /// The inputs, which must share dtype and shape, stacked along a new
    /// axis `axis` (`0..=rank`).
    pub fn stack(stream: &Stream, inputs: &[&Array], axis: usize) -> Result<Array> {
        let expanded = inputs
            .iter()
            .map(|input| input.expand_dims(axis))
            .collect::<Result<Vec<_>>>()?;
        let refs: Vec<&Array> = expanded.iter().collect();
        Self::concatenate(stream, &refs, axis)
    }

    /// This array with `widths[d] = (before, after)` elements added around
    /// axis `d`, filled according to `mode`. Edge padding of an axis of
    /// size 0 with a non-zero width is rejected.
    pub fn pad(&self, stream: &Stream, widths: &[(usize, usize)], mode: PadMode) -> Result<Array> {
        let shape = self.pad_shape(widths, mode)?;
        let mut out = Array::empty_on(stream, self.dtype, &shape)?;
        self.pad_into(stream, widths, mode, &mut out)?;
        Ok(out)
    }

    fn pad_shape(&self, widths: &[(usize, usize)], mode: PadMode) -> Result<Vec<usize>> {
        const OP: &str = "pad";
        if widths.len() != self.rank() {
            return Err(Error::InvalidArgument(format!(
                "pad: {} widths for rank {}",
                widths.len(),
                self.rank()
            )));
        }
        let mut shape = Vec::with_capacity(widths.len());
        for (&dim, &(before, after)) in self.shape().iter().zip(widths) {
            if mode == PadMode::Edge && dim == 0 && before + after > 0 {
                return Err(Error::Layout {
                    op: OP,
                    reason: "edge padding of an empty axis".into(),
                });
            }
            let total = dim
                .checked_add(before)
                .and_then(|d| d.checked_add(after))
                .ok_or(Error::Overflow("padded extent"))?;
            shape.push(total);
        }
        element_count_of(&shape)?;
        Ok(shape)
    }

    /// [`Self::pad`] into `dst`, which must have the padded shape and this
    /// array's dtype and must not overlap this array.
    pub fn pad_into(
        &self,
        stream: &Stream,
        widths: &[(usize, usize)],
        mode: PadMode,
        dst: &mut Array,
    ) -> Result<Completion> {
        const OP: &str = "pad";
        let shape = self.pad_shape(widths, mode)?;
        self.expect_dtype_of(OP, dst.dtype)?;
        if dst.shape() != shape.as_slice() {
            return Err(shape_mismatch(OP, &shape, dst.shape()));
        }
        self.check_device(stream)?;
        dst.check_device(stream)?;
        check_disjoint(OP, dst, &[self])?;
        let n = dst.element_count();
        if n == 0 {
            return Ok(Completion::ready());
        }
        let rank = if shape.len() <= 4 { 4 } else { 8 };
        let width = self.dtype.size();
        let mut args = KernelArgs::new();
        push_operand(&mut args, dst)?;
        if self.element_count() == 0 {
            // Never read: every output element is the constant (edge mode
            // rejected padding an empty axis).
            args.value(0u64);
        } else {
            push_input(&mut args, self)?;
        }
        let bits = match mode {
            PadMode::Constant(value) => value.to_bits(self.dtype),
            PadMode::Edge => 0,
        };
        push_bits(&mut args, bits, width);
        args.value(n as u64);
        let parts = PadParts {
            dims: &shape,
            out_strides: dst.strides(),
            src_strides: self.strides(),
            before: widths.iter().map(|w| w.0).collect(),
            src_dims: self.shape(),
        };
        if rank == 4 {
            args.value(PadGeometry::<4>::new(&parts)?);
        } else {
            args.value(PadGeometry::<8>::new(&parts)?);
        }
        let kernel = IndexKernel::Pad {
            width,
            rank,
            edge: mode == PadMode::Edge,
        };
        // SAFETY: the kernel takes (out, src, value, u64 n, pad geometry).
        // Output positions lie within `dst`'s layout. A source element is
        // read only for coordinates inside `0..src_dims` (constant mode)
        // or clamped into it (edge mode, where every padded axis has a
        // non-empty source), so it lies within the source layout.
        // `check_disjoint` rejected an overlapping destination.
        unsafe { launch(stream, kernel.source()?, n, &args) }
    }

    /// The first `tokens` rows of the pages of this pool listed in `table`
    /// (a paged gather). The pool has shape `[pages, page_size, rest..]`
    /// and the result `[tokens, rest..]`, a view of a contiguous array of
    /// `table.len() * page_size` rows; [`Self::take`] along axis 0 does the
    /// work, so the bounds policy and `status` are those of `take`.
    pub fn take_pages(
        &self,
        stream: &Stream,
        table: &Array,
        tokens: usize,
        status: Option<&IndexStatus>,
    ) -> Result<Array> {
        if self.rank() < 2 || table.rank() != 1 {
            return Err(shape_mismatch("take_pages", self.shape(), table.shape()));
        }
        let rows = mul(table.shape()[0], self.shape()[1], "paged rows")?;
        if tokens > rows {
            return Err(Error::InvalidArgument(format!(
                "take_pages: {tokens} tokens exceed the {rows} rows of the listed pages"
            )));
        }
        let pages = self.take(stream, table, 0, status)?;
        let mut shape = vec![rows];
        shape.extend_from_slice(&self.shape()[2..]);
        pages.reshape(&shape)?.narrow(0, 0, tokens)
    }
}

fn element_count_of(shape: &[usize]) -> Result<usize> {
    if shape.len() > MAX_RANK {
        return Err(Error::Layout {
            op: "indexing",
            reason: format!("rank {} exceeds {MAX_RANK}", shape.len()),
        });
    }
    super::element_count(shape)
}

fn expect_dtype(op: &'static str, expected: DType, found: DType) -> Result<()> {
    super::expect(op, expected, found)
}

fn concat_shape(inputs: &[&Array], axis: usize) -> Result<(DType, Vec<usize>)> {
    const OP: &str = "concatenate";
    let first = inputs
        .first()
        .ok_or_else(|| Error::InvalidArgument("concatenate of no arrays".into()))?;
    check_axis(OP, axis, first.rank())?;
    let mut shape = first.shape().to_vec();
    shape[axis] = 0;
    for input in inputs {
        expect_dtype(OP, first.dtype, input.dtype)?;
        let same = input.rank() == first.rank()
            && (0..first.rank()).all(|d| d == axis || input.shape()[d] == first.shape()[d]);
        if !same {
            return Err(shape_mismatch(OP, first.shape(), input.shape()));
        }
        shape[axis] = shape[axis]
            .checked_add(input.shape()[axis])
            .ok_or(Error::Overflow("concatenated extent"))?;
    }
    element_count_of(&shape)?;
    Ok((first.dtype, shape))
}

struct PadParts<'a> {
    dims: &'a [usize],
    out_strides: &'a [i64],
    src_strides: &'a [i64],
    before: Vec<usize>,
    src_dims: &'a [usize],
}

#[derive(Clone, Copy)]
#[repr(C)]
struct PadGeometry<const R: usize> {
    dims: [i64; R],
    out_strides: [i64; R],
    src_strides: [i64; R],
    before: [i64; R],
    src_dims: [i64; R],
}

impl<const R: usize> KernelValue for PadGeometry<R> {}

impl<const R: usize> PadGeometry<R> {
    /// Unused leading dimensions have size 1 and an empty pad.
    fn new(parts: &PadParts<'_>) -> Result<Self> {
        let mut g = Self {
            dims: [1; R],
            out_strides: [0; R],
            src_strides: [0; R],
            before: [0; R],
            src_dims: [1; R],
        };
        let lead = R - parts.dims.len();
        for d in 0..parts.dims.len() {
            g.dims[lead + d] = to_i64(parts.dims[d], "pad extent")?;
            g.out_strides[lead + d] = parts.out_strides[d];
            g.src_strides[lead + d] = parts.src_strides[d];
            g.before[lead + d] = to_i64(parts.before[d], "pad width")?;
            g.src_dims[lead + d] = to_i64(parts.src_dims[d], "pad extent")?;
        }
        Ok(g)
    }
}
