# saferocm

`saferocm` is the safe runtime layer for AMD GPUs through ROCm. It sits on
`saferocm-sys`, which loads the HIP runtime, hipRTC and hipBLASLt at runtime,
so the crate builds without ROCm installed and reports a missing library as
an error.

## Execution model

- **Asynchronous submission on a timeline.** Every operation enqueues on a
  `Stream` (created with `hipStreamNonBlocking`) and returns a `Completion`.
  Each submission takes the stream's next sequence number under the
  stream's submission lock together with the enqueue, so sequence order is
  execution order. A completion is a set of `(stream, sequence number)`
  points, at most one per stream. `Stream::submissions` reports
  the newest sequence number, i.e. the launches, copies and fills enqueued
  so far, so callers can count the device operations of a code path.
  `Completion::wait` polls the stream's events until the work completes,
  and fails the stream with `Error::WaitTimedOut` once it has seen no
  event of that stream complete for 300 seconds (see "Concurrent
  processes");
  `Completion::wait_timeout` polls until a deadline instead, so it returns
  also for work that never completes.
- **Lazily recorded, pooled events.** Submitting records no completion
  event. An event from the device's pool is recorded at the stream's tail
  only when a completion is observed, waited for, ordered after with
  `Stream::wait`, or used for retention, and one event covers every earlier
  sequence number. Every 64th submission also records a progress event,
  which only bounded waits observe (see "Concurrent processes").
  Each stream advances a completed watermark by polling its recorded events
  in order and returns completed ones to the pool. With 32 events in flight
  a stream re-records its newest event when nothing else holds it, so the
  number of events stays bounded without blocking. `Device::event_stats`
  reports the events created and pooled and counts host waits: every time
  the host blocks on a completion point not yet known to be complete
  (waits, readbacks, staging waits, the allocator's backpressure) or
  synchronizes the device or a stream, and every `hipFree` of device
  memory and `hipHostFree` of pinned memory, which on ROCm 10.2 and 7.14
  block while other streams of the device run (measured at about 10 ms
  behind a busy stream; `hipHostFree` waits until the device is idle), so
  callers can check that a sequence of submissions never waited. Device
  frees happen only when a released buffer exceeds the cache limit, on
  `trim_cache` and on the out-of-memory retry; pinned frees when a dropped
  `PinnedBuffer` is released and when the staging pool evicts or trims
  chunks.
- **Retention and failure.** `Device::retain_until(completion, value)` keeps
  any value until the completion is releasable: its work completed without
  failure. A failed event or recording fails its stream from that sequence
  number on. Failure is sticky: affected completions report the error forever, never become
  releasable, and the values and memory retained until them are
  quarantined. `Device::failure` reports the first failure on the device.
- **Cross-stream ordering.** Each buffer (and pinned host buffer) keeps,
  per stream, the sequence number of its last use and of its last write.
  Before a submission is enqueued, its stream is ordered on the device
  (`hipStreamWaitEvent`, no host wait) after the conflicting work of other
  streams: a read after their pending writes, a write after all their
  pending uses (reads and writes). Reads never order streams after each
  other, so a weight read by several streams creates no dependency between
  them. Kernel arguments passed with `KernelArgs::input`/`input_at` count
  as reads and all other buffer arguments as writes; copies read their
  source and write their destination. Entries are dropped once their
  stream's completed watermark passes them, so a buffer holds at most one
  entry per stream with pending work, and each stream remembers the last
  16 producer points it was ordered after so a repeated read of the same
  pending write waits once. On a single stream the check finds nothing:
  one extra lock of the buffer's use record per operand and no event.
  Ordering is established against submissions that returned before this
  one started. Conflicting submissions made at the same time from two
  threads on two streams are not ordered with each other: their device
  work may overlap, so a read can see a mix of old and new elements and
  two writes can interleave. Callers that share a buffer across threads
  hand it off: the producer's submission returns before the consumer's
  starts (a lock, a channel, or waiting for its completion), as for any
  data shared between threads. Debug builds, and builds with the
  `submit-race-check` feature, detect such a race: a submission registers
  its resources from before its conflict check until its uses are
  recorded, and one that conflicts with another stream's submission in
  that window panics with the buffer and both streams. Release builds
  without the feature compile no check. `EventStats::stream_orderings` counts the
  device-side waits this inserted. Buffers are device-local (every operation
  rejects operands of another device), so conflicts on device memory are
  always on one device. A pinned host buffer can be used from several
  devices: a use that conflicts with pending work of a stream on another
  device fails with `DeviceMismatch` before anything is enqueued; the
  caller waits for the producer's completion on the host first (a
  host-mediated hand-off). `Stream::wait` remains available for ordering
  that is not expressed through a buffer.
- **Launch limits.** Opening a device queries its threads per block, block
  and grid extents and shared memory per block (`DeviceInfo::limits`), and
  every launch is checked against them before it is enqueued
  (`Error::LaunchLimit`); the shared memory checked is the launch's dynamic
  request plus the kernel's static shared memory, queried when the kernel
  loads. A device whose wavefront size is
  not 32 or 64 lanes is refused (`UnsupportedWavefront`).
  Lane groups are laid out on the host from the reported wavefront size, so
  before the first kernel is loaded on a device a one-thread probe reads the
  kernels' `warpSize`; if the two differ, every kernel load fails with
  `WavefrontMismatch`. The probe's wait for its own stream and its free
  count as two host waits of that first load. A probe that cannot run (out
  of memory, a compile or cache failure) fails only that load, with its
  own error, and runs again at the next load.
- **Explicit devices.** Every object carries its `Device`, and every entry
  point selects that device for the calling thread before calling HIP, so no
  API depends on the thread's current device.
- **Versions and discovery.** `versions()` and `device_count()` work without
  a device, and `device_info(ordinal)` describes a device without opening
  it. `Device::info()` reports the name, `gcnArchName`, total memory,
  the integrated flag, warp size and multiprocessor count;
  `Device::memory_info()` wraps `hipMemGetInfo`.

### Concurrent processes

On Radeon AI PRO R9700 cards (gfx1201) under Linux 7.3 with ROCm 7.14.0
and 10.2.0, the only configuration observed, a card stalled for every
process on it once more than 8 SDMA copy queues, summed over all
processes, were open on it: kernels and copies stopped making progress
while every HIP call still returned success and events stayed not
ready, until enough of the processes holding the queues exited. A
process takes one or two (one with its first host-device copy of 64 KiB
or more). Setting `HSA_ENABLE_SDMA=0` in every process on the card
avoided the stall (copies then run as kernels, at no measured cost in
throughput or latency); it does not protect a process while others on
the card use SDMA queues. This library does not set it.

A host wait through `Completion::wait` (and everything that waits through
it: readbacks, `Stream::synchronize`, the allocator's backpressure) that
sees no event of its stream complete for 300 seconds fails that stream
from the waited submission on with `Error::WaitTimedOut`, as a failed
event does, and marks the device failed; other streams of the device keep
working, and the memory the failed work used is quarantined. The bound is
per wait and restarts whenever the stream's completed watermark moves or
one of its progress events completes. A stream records a progress event
after every 64th submission, so while the device works through a queue the
bound applies to the device time of at most 64 consecutive submissions,
not to the whole queue: a single operation, or 64 in a row, running longer
than the bound is taken for a stall. A stream keeps at most 32 progress
events in flight, so while the host is more than about 2,000 submissions
ahead of the device, the submissions beyond them form one stretch that the
bound covers as a whole. `SAFEROCM_WAIT_TIMEOUT_SECS` sets the bound in
seconds, read once per process; `0` removes it, and a value that is not a
whole number leaves the default. `Device::synchronize` and the waits
inside HIP calls (frees, pageable copies) are not bounded; frees of cached
memory run under the device's allocator lock, so one that blocks on a
stalled card blocks every allocation and buffer drop of that device in the
process.

## Profiling

`profiling::Scope` counts host API calls on the current thread. Nested
scopes pause their parent. Taking a snapshot adds no GPU work or polls.
Launches count successful `hipModuleLaunchKernel` calls. Successful
hipBLASLt products are separate because their internal kernel counts are
opaque. Submissions count stream operations assigned a timeline point,
including failed enqueues. Transfers count successful host-to-device and
device-to-host copy requests and their payload bytes.

Synchronization counts explicit stream and device synchronization
requests. Completion waits include waits on points already known complete.
Wait time measures wall time inside those calls. Pending time starts at
the first observed pending status of a wait and ends at wait exit. Both
include host overhead and neither measures GPU execution time.

Allocations count successful device buffer requests, including pool reuse,
with requested bytes before size-class rounding. Peak scratch covers the
largest tracked workspace for one operation among attention, reduction,
greedy projection and hipBLASLt products. It excludes allocator padding, retained pool capacity
and library-internal memory.

## Memory and deferred retirement

Each device ordinal has one process-wide state, so every `Device` handle for
it shares one allocator over plain `hipMalloc`/`hipFree`. Requests are
rounded to size classes (powers of two up to 1 MiB, then multiples of 2 MiB),
and released allocations are kept in a per-class cache. `MemoryStats` reports
active, retiring, cached and reserved bytes. `Device::trim_cache` returns
cached memory to HIP.

`AllocatorPolicy` bounds the allocator. A device starts with
`AllocatorPolicy::for_device_memory(total, free)`, from its total memory and
the memory free when the process first opens it: with `basis` the smaller
of the two, at most `basis / 4` bytes stay in the cache (an allocation
released beyond that first frees the least recently cached allocations of
any size class; one larger than the limit is freed itself), and at most `basis / 32` bytes (at least
2 MiB) of dropped buffers may wait for their last use ("retiring") before
an allocation that the cache cannot serve waits on the host for the oldest
of them, until the retiring bytes are within the limit again. That wait is
the allocator's only host wait besides the out-of-memory path, is counted
in `EventStats::host_waits`, and happens only when the host enqueues large
temporaries faster than the device retires them; allocations served by the
cache never wait. So reserved memory stays within the live bytes plus the
retiring limit plus the cache limit, however deep the queue.
`Device::set_allocator_policy` replaces the policy (for example with
`AllocatorPolicy::UNBOUNDED`, or one derived from a smaller memory size),
`Device::allocator_policy` reports it, `Device::allocator_policy_is_default`
whether it is still the policy derived from the device's memory, and
`Device::set_cache_limit` and `Device::cache_limit` change and report the
cache bound alone. On
`hipErrorOutOfMemory` the allocator waits for all retiring memory, trims the
cache and retries once; if that fails, the error is returned
(`Error::is_out_of_memory`) and the allocator stays usable.

`DeviceBuffer` is reference-counted; recorded uses hold no handle, so
`DeviceBuffer::is_exclusive` tells an owner that no other handle can
observe an in-place write. Each submission that uses a buffer
stores its sequence number as that stream's last use, keeping the maximum
per stream, so concurrent submitters cannot replace a newer use with an
older one; uses whose stream already completed past them are dropped. When
the last handle drops, the allocation joins the device's deferred queue
with a completion over those uses, the same queue `retain_until` uses. It
moves to the cache once releasable and is quarantined if that completion
failed. Quarantined and lost bytes (including a failed `hipFree`) are
reported in `MemoryStats` and never block further allocation. The queue is
polled without blocking on every allocation, retention and drop, and by
`Device::poll_retired`. No host callbacks are used.

`Stream::allocate` (and `Array::empty_on`, through which every value-form
operator allocates its output and scratch on the stream it is given)
allocates for work on one stream. When the cache has no buffer of the
size class, it takes a retiring buffer of that class whose pending uses
are all on the same stream, without waiting for them: later work on that
stream runs after them in stream order, so the buffer can be written at
once. The new buffer carries those uses as its first recorded writes, so
work on another stream that uses it is ordered after them on the device
like after any earlier write (see "Execution model"). A host that enqueues
ahead of the device thus reuses the temporaries it drops instead of
calling `hipMalloc` for each; the reuse moves bytes from retiring to
active, so it never adds memory, and `MemoryStats::stream_reuses` counts
it. `Device::allocate` has no stream and serves only from the cache or
`hipMalloc`.

`MemoryStats` maps to the neutral `NativeMemoryFacts` as follows:
`active_allocation_bytes` is `active_bytes + retiring_bytes +
quarantined_bytes`, `allocator_cache_bytes` is `cached_bytes`, and
`device_allocated_bytes` is `reserved_bytes`. `DeviceInfo::integrated`
selects unified or separate physical memory.

`PinnedBuffer` (`hipHostMalloc`) is the source and destination of
asynchronous host transfers. Device-to-host copies take it by `&mut`, and
host access waits for every recorded transfer, so a host reference never
overlaps a pending device write. Dropping it defers the free through the
deferred queue. `Stream::upload` and `Stream::download` copy from and to
ordinary slices through a pageable staging copy owned by the call and
wait for completion. When the copy fails or its wait times out, the
staging stays in the deferred queue (quarantined if the work failed), so
the device never accesses the caller's slice after the call returned.

### Pinned staging pool

Uploads and readbacks of host slices go through a per-device pool of
reusable pinned chunks instead of one `hipHostMalloc` per transfer. A
transfer is split into pieces of at most the chunk size (4 MiB by
default). Each piece takes a chunk of its size class (powers of two from
64 KiB up to the chunk size), so small transfers do not hold whole chunks.
A chunk is returned to the pool when its transfer drops it, together with
the completion of the copies that used it, and is reused only once that
completion is releasable; if it failed, the chunk is quarantined like any
retained resource. The pool's cap (64 MiB by default) bounds the bytes in
use, in flight and cached together: a request that does not fit evicts
cached chunks of other classes, then waits for the oldest in-flight chunk
and retries, so a multi-gigabyte upload streams through a bounded amount
of pinned memory. Only when no chunk is in flight, because callers hold
every chunk on the host, does a request allocate beyond the cap.
`Stream::upload_staged` copies each piece into its chunk before
enqueuing it, so it returns without waiting for the device unless the pool
is full. `Stream::read_staged` keeps two pieces in flight and copies each
out after its copy completes. `Device::set_staging_limits`,
`Device::staging_limits` and `Device::trim_staging` configure and release
the pool; `MemoryStats` reports staging bytes in use and cached,
allocations, reuses, and waits caused by the cap. In-flight chunks are
moved to the cache by the next staging request and by
`Device::poll_retired`; until then each keeps the stream of its copies
alive, so an owner that closes its streams polls to let them go.

## Kernels

`KernelCompiler` compiles a `KernelSource` with hipRTC for a target derived
from the device's `gcnArchName` (`target_arch` keeps the processor and any
`sramecc`/`xnack` setting). A source's SHA-256 digest is computed once when
it is built. Code objects are cached in memory and on disk, keyed by that
digest, the compile options, target, HIP runtime version and hipRTC
version. The disk cache defaults to `$SAFEROCM_KERNEL_CACHE_DIR`, then
`$XDG_CACHE_HOME/saferocm/kernels`, then `~/.cache/saferocm/kernels`.
Each disk entry stores the code object's length and SHA-256 digest; an entry
that fails either check is recompiled and overwritten rather than loaded.
`Device::load_kernel` additionally caches the loaded `Function` per device
by source digest and options, so repeated launches neither hash the source
nor call `hipModuleGetFunction`.

`DType` covers F32, F16, BF16, F64, I8, I16, I32, I64, U8, U16, U32, U64 and
Bool, with size, alignment, the device storage type and, through `Element`,
the host type. hipRTC offers neither the C++ standard library nor HIP's
`hip_fp16.h` and `hip_bf16.h`, so every templated kernel starts with
`DEVICE_PRELUDE`: F16 uses the compiler's `_Float16`, BF16 is
`saferocm_bf16` raw bits with round-to-nearest-even conversion from
`float`, Bool is one byte, and every dtype has `saferocm_<name>_to_f32` and
`saferocm_<name>_from_f32`. `KernelTemplate::instantiate` takes several
named parameters: a type parameter `P` defines `typedef ... P` with
`P_TO_F32`/`P_FROM_F32`, an integer parameter defines `P` as a constant,
and every value becomes part of the entry point name and the source, and
thus of every cache key.

`KernelArgs` copies each argument into owned, 16-byte-aligned storage at an
offset aligned for its type: device pointers with offsets, every scalar
type including `f16` and `bf16`, arrays, and `#[repr(C)]` structs that
implement `KernelValue`. The `kernelParams` pointers are built from those
offsets just before `hipModuleLaunchKernel` and live until it returns.
Arguments beyond 4096 bytes or with alignment above 16 are rejected. Up to
512 bytes, 24 arguments and 6 buffers are stored inline, so packing a launch
allocates nothing. Buffer arguments are kept and recorded as used by the
launch. `Function::launch`
is `unsafe` because the argument list cannot be checked against the kernel
signature. The crate's own kernels in `kernels` have safe launchers.

## Arrays

`array::Array` is a shared `DeviceBuffer`, a `DType` and a `Layout`: shape,
signed element strides and an element offset, up to rank 8
(`array::MAX_RANK`). All size and offset arithmetic is checked, and every
constructor verifies that the elements the layout addresses lie within the
buffer. Views clone the buffer handle rather than allocate, so the uses any
view records keep the one allocation alive until that work completes.
Every operator has a value form that writes a new contiguous output and a
write form that writes into an existing, possibly strided destination
view of a larger buffer.

- **Construction and transfer.** `empty` allocates; `zeros` enqueues a
  memset; `full` enqueues a fill kernel with the value cast by the rules
  below. `from_bytes`, `from_slice` and `from_bools` upload through the
  staging pool (`Stream::upload_staged`), so the host slice need not
  outlive the call. Bool bytes must be 0 or 1. `to_bytes`, `to_vec` and
  `to_bools` make the array contiguous if needed and read back through the
  staging pool (`Stream::read_staged`), which waits.
- **Sequences.** `arange(dtype, start, step, len)` writes the 1-D array
  `start + i * step` on the device in one launch: each element is computed
  in wrapping 64-bit integer arithmetic and converted by the casting rules
  below (floats rounded once). Bool is rejected. Positions and causal
  masks are built this way without a host upload.
- **Byte views.** `from_buffer_at` places a layout at a byte offset into a
  buffer that must be a multiple of the element size. `reinterpret(dtype)`
  views the same bytes as another dtype; with a different element size it
  rescales the innermost dimension and requires rank 1 or more, a unit
  innermost stride (or one innermost element), and byte offset, innermost
  extent and outer strides divisible by the new size. Packed quantized
  data (GGUF blocks as U8, MXFP4 words as U32) use these views. Viewing
  other dtypes as Bool is rejected.
- **Views.** `reshape` (only when the strides can express the new shape,
  otherwise a `Layout` error so the caller decides to copy), `permute`,
  `transpose`, `slice` with any positive step, `narrow`, `flip` (negated
  stride), `expand_dims`, `squeeze` and `broadcast_to` (stride 0).
  `is_contiguous` means row-major without gaps, ignoring size-1
  dimensions; `contiguous` copies only when that does not hold.
- **Operators.** `unary` (`UnaryOp`), `binary` and `binary_scalar`
  (`BinaryOp`, including comparisons to Bool and logical `And`/`Or`),
  `where_select` on a Bool condition, `cast` between any two dtypes, and
  `is_finite`, which tests float elements and returns Bool.
  Operands broadcast NumPy-style. Dtypes are never promoted implicitly:
  binary operands and the two `where` branches must share a dtype, and
  `UnaryOp::supports`/`BinaryOp::supports` list the dtypes of each
  operator (`check` returns the `UnsupportedDType` error). `binary_scalar`
  passes the scalar to the binary kernel by value. Shape, dtype and device
  errors (`ShapeMismatch`, `DTypeMismatch`, `UnsupportedDType`, `Layout`,
  `DeviceMismatch`) are raised before anything is enqueued.
- **Writes.** `copy_into`, `cast_into`, `unary_into`, `binary_into`,
  `binary_scalar_into`, `where_into` and `fill` take the destination as
  `&mut Array` and broadcast the inputs to its shape. Other views of the
  same buffer may coexist: a write changes exactly the addressed elements.
  A destination that addresses an element twice, and an input in the same
  allocation whose byte span overlaps the destination without reading
  exactly the element written at each index, are rejected. Cross-stream
  ordering of reads and writes is automatic (see "Execution model"). The module documentation of `array` states the full
  contract. `copy_pairs` performs up to four such copies (equal shapes,
  one element size, destinations not sharing bytes and following
  `copy_into`'s rules against every source) in one launch of
  `CopyPairsKernel` (one instantiation per element width: 4), with each
  pair's dimensions merged to at most four; a pair that keeps more copies
  pair by pair.
- **Indexing.** `take` (index select: the axis is replaced by the index
  array's shape), `take_along_axis`, `index_put` and `scatter_along_axis`
  (their inverses, writing into an existing array), `masked_scatter`,
  `concatenate`, `stack`, `pad` and `take_pages`, with `_into` forms for
  the value forms. Index arrays are I32, I64 or U32, strided like any
  operand, and valid in `-len..len` (negative counts from the end).
  Kernels never access memory outside an operand's layout: an invalid
  index makes a gather write zero bits and a scatter skip the update, and
  sets `IndexStatus::OUT_OF_RANGE` in an optional `IndexStatus`, a device
  word that kernels only `or` flags into; when a status is given and a
  gather's result (`take`, `take_along_axis`) or a scatter's update
  (`index_put`, `scatter_along_axis`) is empty while the index array is
  not, the whole index array is checked in a separate launch instead. Callers read it when they next
  synchronize (`IndexStatus::check` fails with `Error::IndexCheck`), so the
  hot path has no host round trip. `IndexStatus::observe` enqueues a copy
  of the word into a four-byte slot of pinned pages that the status and
  its clones own (1,024 slots per page, not the staging pool) and returns
  a `StatusObservation` that reports the flags once the copy completed
  (`try_flags` never blocks). The slot is released when the flags are
  first read, or, for an observation dropped unread, once its copy is
  releasable, so a live observation holds four bytes of pinned memory.
  When a status, its clones and its observations are all dropped, its
  pages go to a process-wide pool and serve the next status on that
  device once their copies are releasable; they are never freed, because
  `hipHostFree` blocks until the device is idle. `Device::poll_retired`
  makes the pooled pages of its device forget their finished copies, so
  that they stop keeping the streams of closed timelines alive. Under
  cross-stream ordering the copy reads the word and writes its page, so an
  observation on one stream waits on the device for other streams' pending
  flag writes, and observations of one status on two streams are ordered
  after each other's pending copies;
  `observe_and_reset` also clears the word
  after the copy, so successive observations report the flags of the work
  enqueued between them; `IndexStatus::snapshot` copies the word
  into an array for device-side use, and the word itself is never
  exposed; `validate_indices` checks an index array synchronously.
  `ScatterMode::Overwrite` leaves one of several values written to one
  element, unspecified which; `Unique` also sets
  `DUPLICATE`, counting claims in a U32 scratch array of the
  destination's shape; `Add` adds atomically for every dtype but Bool
  (native atomics for 32- and 64-bit types, a compare-and-swap of the
  aligned 32-bit word for 8- and 16-bit types), exact for integers and
  order-dependent for floats. `masked_scatter` numbers the true mask
  positions on the device with a one-block scan into an I64 scratch
  array, then gathers source rows into them; a count that differs from
  the source rows sets `MASK_COUNT`. Gathers and scatters read and write
  no operand that overlaps the destination. `concatenate` copies each
  non-empty input into its range of the output: up to four inputs whose
  ranges occupy disjoint byte spans in one `copy_pairs` launch, otherwise
  with `copy_into`, one launch per input, reusing the elementwise collapse
  and every input's own layout; `stack` concatenates inputs with an inserted axis. `pad` writes
  each output element once, either the constant or the source element
  (clamped for `Edge`). `take_pages` gathers whole pages of a
  `[pages, page_size, ..]` pool through `take` on axis 0 and returns the
  first `tokens` rows of the contiguous result.

### Rotary position encoding

`rotary(angles, params)` applies rotary position encoding to a float
array (F32, F16, BF16, F64) of rank two or more, read through any
strides, whose second-to-last axis is the sequence and whose last axis
holds the features, and writes a new contiguous array of the same shape
and dtype in one launch. Pair `k` is features `(2k, 2k + 1)` (`adjacent`)
or `(k, k + dims / 2)`; features from `dims` on are copied. Position `p`
of sequence row `s` is `offset + s` in `float`. `RotaryAngles::Table`
gives the angle `(p * scale) * table[k]` from an F32 table of inverse
frequencies; `RotaryAngles::Recurrent { step }` forms `a_0 = p`,
`a_{k+1} = a_k * step` by repeated `float` multiplication, then
`a_k * scale`, which reproduces a recurrent host table exactly. Cosine
and sine are computed in `float` and multiplied by `amplitude`. With
`c`, `s` those values, the outputs are `x_i c - x_j s` and
`x_i s + x_j c`, in `float` (`double` for F64) and rounded once
(`RotaryRounding::Float`); `InputTable` first rounds `c` and `s` to the
input dtype; `InputProducts` also rounds each product to it before the
sum. Recurrent angles combine the two products with one fused
multiply-add, as the host recurrence does. Leading axes that do not merge
into two strided dimensions are copied to a contiguous array first.
`rotary_pair(other, angles, params)` rotates two arrays of one dtype
(each with its own shape and strides) with the same angles and
parameters in one launch; each output is bit-identical to its own
`rotary`. `RotaryKernel` has one instantiation per dtype, angle source,
rounding mode and single or paired input: 48 in total.

### Greedy selection

`greedy_rows` reduces nonempty floating-point score rows directly to one
U32 per row. It compares values converted to F32, taking the first index
on ties including signed zero. NaN or positive infinity yields
`GREEDY_NON_FINITE`. Negative infinity excludes an entry, and an entirely
excluded row yields `GREEDY_EMPTY`. The two sentinel words sit above every
valid index. `WordMailbox::observe` schedules a one-word pinned readback and
returns an observation that retains the slot through completion.

The `Greedy` epilogue for `linear_rows` and `packed_linear_rows` evaluates
only the admitted prefix of a single projection. The original matrix
width still determines how many lanes fold each dot product. Each block
reduces the rounded outputs to one U64 key, using the F32 value in
numeric order and the complemented index to resolve ties. A second
kernel reduces the keys to one word. Both kernels use the same ordering
and status codes as `greedy_rows`.

### Normalization

`rms_norm(branch, scale, params)` and `layer_norm(weight, bias, params)`
normalize a float array (F32, F16, BF16, F64) of rank one or more over
its last axis, read through any strides, and write a new contiguous
array of the same shape and dtype in one launch. A group of `lanes`
threads handles one row (for `rms_norm`, one of `params.groups` equal
groups of the row's features): each lane accumulates its elements in
`float` (`double` for F64) as the reduction kernel does, loading several
of its elements before folding them in, the lanes merge pairwise (in
shared memory across wavefronts, by shuffles within one), and then the
outputs are written: by the lanes holding the elements, in registers
from one round of loads together with the weight and bias, when a row
has at most 16 elements per lane, otherwise by all threads of the block
over the block's rows.
`ReduceOrder::Lanes(l)` uses `l` lanes; `Auto` uses the lanes of an
unsegmented `Auto` reduction of that row length (`ceil(n / 4)` rounded up
to a power of two, at most 256). So the mean of squares, mean and
variance equal those of `reduce_ordered` (`MeanSquare`) and
`moments_into` in the same order, except for rows of more than 4,096
elements, which an `Auto` reduction cuts into segments. `rms_norm` forms `v = x * (1 / sqrt(mean + epsilon))` and
`RmsNormScale` gives the output: `Unit` rounds `v` once; `Rounded` rounds
`v`, multiplies by the weight converted to the input dtype and rounds
again; `Float` multiplies by the weight in the compute type (plus a
nonzero `offset`, rounded to it) and rounds once. `layer_norm` forms
`(x - mean) / d` (`LayerNormForm::Centered`) or `x * r - mean * r` with
`r = 1 / d` (`Scaled`), `d = sqrt(variance + epsilon)`; with
`LayerNormRounding::Input` it rounds that value, then applies the weight
and the bias converted to the input dtype with a rounding after each,
and with `Float` applies them in the compute type and rounds once.
Weights and biases have shape `[features]`, any stride, one dtype (F32,
F16 or BF16, or also F64 for an F64 input). Every step follows the
elementwise rules, so each result equals the corresponding sequence of
separate operations bit for bit wherever the reductions agree, for finite
values (NaN results stay NaN): every
conversion to F16 rounds the `float` result (an empty assembly statement
keeps the compiler from converting an unrounded product directly).
`l2_normalize(epsilon, floor)` reuses the kernel with the sum of squares
(accumulated in the same lanes) and writes `x / sqrt(sum + epsilon)`, or
with `floor` `x / max(sqrt(sum), epsilon)` (NaN propagating as the
elementwise maximum does). `rms_norm_gated(weight, gate, activation,
params)` forms `rms_norm`'s `v`, then `(v * w) * a(g)` in the compute
type with `a` the gate's SiLU (`g / (1 + exp(-g))`) or sigmoid (`1 / (1 +
exp(-g))`) and rounds once; the gate has the input's shape, is
contiguous and has the weight's dtype. Both equal the separate
operations (square, sum, root, maximum or addition, division; unit RMS
normalization, products and the activation) bit for bit wherever the
reductions agree, for finite values; NaN results stay NaN.
`RmsNormKernel` has one instantiation per input dtype, weight dtype,
scale mode and presence of a branch (60), `LayerNormKernel` per input dtype, affine dtype, form
and rounding (52), `L2NormKernel` per dtype and form (8),
`GatedRmsNormKernel` per input dtype, weight dtype and activation (26).

`rms_norm_cascaded(weight, epsilon)` is RMS normalization whose sum of
squares follows a fixed cascade of four chains of eight lanes with
multi-level partial sums, the order of the neutral reference's
eight-lane cascade (`cascaded_sum_squares::<8>` of
`oi-kit-inference-nn`; the module documentation of `array::rms_cascade`
states it), so a row's sum equals the reference bit for bit. One group
of threads handles one row: the level-0 sums of an accumulator's blocks
of steps start from `+0`, so several of them per accumulator run on
separate threads of one block, as many as keep the launch's threads
within what the device holds at once
(`DeviceInfo::max_threads_per_multiprocessor` on each multiprocessor),
and one thread per accumulator carries them into the levels in the
cascade's order; the bits do not depend on that count. The input is
converted to `float` (also F64), `v = x * (1 / sqrt(sum / n +
epsilon))`, and the output is `v` rounded once, or with a weight `v`
rounded, multiplied by the weight converted to the input dtype and
rounded again. `CascadedRmsKernel` has one instantiation per input
dtype, weight dtype and scaling (17).

With a matching contiguous branch, `rms_norm` also returns the residual
sum. The kernel rounds the sum to the input dtype and normalizes that
rounded value. Rows held in registers avoid another global load.

`softplus(beta)` computes, elementwise in one launch, `x` where `x *
beta > 20` and `log1p(exp(x * beta)) / beta` otherwise, each operation
rounded in the compute type with the unary kernels' `exp` and `log1p`,
and rounds once to the dtype (F32, F16, BF16, F64); a non-contiguous
input is copied first. `SoftplusKernel` has one instantiation per dtype
(4).

### Gated product

`gated_product(up, params)` computes `activation(gate) * up` for a gate
and `up` of one float dtype (F32, F16, BF16, F64), broadcast together and
read through any strides, as a new contiguous array in one launch over
the elementwise geometry. The optional gate bound (`min`), up bound
(`max` with `-bound` then `min` with `bound`, NaN propagating as the
elementwise operators do) and nonzero up offset apply first; then
`GateActivation::Silu` (`gate / (1 + exp(-gate))`), `Sigmoid` (`gate *
sigmoid(gate * multiplier)`, or `(gate * up) * sigmoid(...)` with
`multiply_first`), `GeluErf` or `GeluTanh` (the unary operators'
formulas), and the product with `up`. Each step computes in `float`
(`double` for F64) and rounds to the dtype where the separate operations
would, bounds and offset included. `GatedKernel` has one instantiation
per dtype and rank bucket: 12.

### Decode attention

`decode_attention(keys, values, params)` computes scaled dot-product
attention for one query position per sequence: queries
`[batch, heads, 1, width]`, keys `[batch, kv_heads, keys, width]` and
values `[batch, kv_heads, keys, value_width]` of one dtype (F32, F16 or
BF16), read through any strides (so key/value cache views are used in
place), with query head `h` reading key/value head `h / (heads /
kv_heads)`. `DecodeAttentionParams` gives the scale, an optional softcap,
an optional mask broadcastable to `[batch, heads, 1, keys]` (Bool or U8
visibility, or an F32, F16 or BF16 additive mask), a first visible key
(earlier keys are hidden, as a sliding window does), optional sinks (one
F32, F16 or BF16 logit per head that joins the softmax and is dropped) and
the work dtype: the input dtype or F32. The output is a new contiguous
`[batch, heads, 1, value_width]` array of the input dtype. An empty key
axis is accepted only with sinks (the output is then `-0.0`).

- *Numeric rule.* With `r` rounding to the work dtype (kept as `float`):
  score `s = r(scale * acc)` with `acc` the dot product accumulated in
  `float` by fused multiply-adds; softcap `r(tanh(s * (1 / cap)) * cap)`;
  a hidden key gives `-inf`, an additive mask `r(s + r(mask))`; with `m`
  the maximum over the scores and the rounded sink and `z` the sum of
  `exp(x - m)` over the same logits, the probability of key `j` is
  `r(exp(s_j - m) / z)`, NaN for every key when `m` is not finite (a row
  whose every logit is `-inf`, or a NaN or `+inf` logit, as for
  `softmax`); the output is the `float` sum of probability times value,
  `r` once more and then rounded to the input dtype. These are the
  rounding points of the score product, softcap, mask, softmax and value
  product run as separate operations in the work dtype, so the result is
  in the accumulating class of those operations; it is not bit-identical
  to them, because the summation orders below differ from hipBLASLt's and
  from the reduction kernel's online max/sum.
- *Order.* The summation tree of a query row depends only on the number
  of keys, the key and value widths and the input dtype, never on the
  device (wavefront size, multiprocessor count) or on the launch form.
  Keys are cut into chunks of 128 keys (for more than 4,096 keys, `128 *
  ceil(keys / 4096)` keys, at most 512); the last chunk also holds the
  sink. A score's `L` lanes (one per 16-byte chunk of a key row, rounded
  up to a power of two, at most 32) take chunk `c` in lane `c % L`, fold
  their chunks in ascending order from `-0` with fused multiply-adds and
  merge pairwise by shuffles. The maximum is exact. A chunk's normalizer
  folds `exp(x - m)` in 32 lanes (logit `j` in lane `(j - first) % 32`,
  ascending, from `0`) merged pairwise; a chunk's value product folds keys
  in `W` key lanes (`W = min(32, 256 / P)`, `P` the 16-byte chunks of a
  value row rounded up to a power of two, at most 256), ascending from
  `-0`, merged pairwise. Chunk normalizers and chunk value products are
  then added in ascending chunk order.
- *Forms.* `decode_attention` reports the selected `AttentionForm` alongside
  the output. Both forms give the same bits. `Rows` uses
  one launch, one block of 256 threads per query row (at most 32 blocks
  per multiprocessor, looping over further rows), scores in shared memory
  up to 4,096 keys where they fit. `Split`: three launches that read each key/value head
  once for all of its query heads (up to eight per block): scores and tile
  maxima per (key/value head, tile of keys), each row's maximum and
  normalizer, then probabilities and chunk value products per (key/value
  head, chunk); the last block of a key/value head (an atomic counter)
  adds the chunk products. `select_form` chooses `Rows` up to 128 keys
  or while a row's keys and values take at most `ROWS_FORM_BYTES` (256 KiB).
  Otherwise it prefers `Split`. The split form keeps the queries of
  a pass and a tile of scores in shared memory, so for wide heads it can
  need more than the device's queried limit per block. The selection uses
  `Rows` when shared memory or the split grid cannot fit.
  Scratch (`rows * keys` scores, chunk
  statistics, `rows * chunks * value_width` chunk products, counters) is
  allocated on the stream when a form needs it. Keys and values are read
  16 bytes at a time when both have unit feature strides, 16-byte aligned
  rows and widths of whole 16-byte chunks, otherwise element by element in
  the same order.
- `AttentionKernel` has one instantiation per input dtype, work dtype (the
  input dtype, and F32 for F16 and BF16), phase (rows form, three split
  launches) and load width: 40.

### Prompt attention

`prompt_attention(keys, values, params)` is causal attention for the last
`rows` positions of each sequence: queries `[batch, heads, rows, width]`
over the same keys and values as `decode_attention` (`rows <= keys`, any
strides), where query row `i` sees keys `0 <= j < t` with `t = keys - rows
+ i + 1`, its own position and every earlier one, and with a `window`
only the last `window` of them. `PromptAttentionParams` gives the scale,
an optional softcap, the window, optional sinks and the work dtype; there
is no mask argument. The output is a new contiguous `[batch, heads, rows,
value_width]` array of the input dtype.

- *Numeric rule and order.* Each row has the bits `decode_attention` gives
  that query alone over its `t` keys with `first_visible = t - window` (0
  without a window), no mask and the same scale, softcap, sinks and work
  dtype: the same rounding points and the same summation tree, including
  the key chunks of `t` keys. A row's bits therefore depend neither on
  how many rows share the call nor on whether its position is attended
  in a prompt or as a one-token step.
- *Launch.* One launch; blocks of 256 threads take tiles of up to 16
  query rows (the query heads of one key/value head, at one or more
  consecutive positions) and loop over tiles. Queries and blocks of keys
  are staged in shared memory widened to `float`; when every row of the
  call has chunks of 128 keys (at most 4,096 keys) and a chunk of values
  fits, the values and probabilities of each key chunk are staged too.
  A thread computes all lanes of its scores (or of one 16-byte value
  column chunk) itself and merges them in registers in the decode tree's
  order. Scores and probabilities live in an F32 scratch array of
  `blocks * 16 * keys` elements allocated on the stream.
- `PromptAttentionKernel` has one instantiation per input dtype, work
  dtype, load width (16-byte or element) and value staging: 20.

### Gated-delta scan

`Array::gated_delta_scan(stream, &GatedDeltaScan { query, key, value,
log_decay, beta, state })` runs the gated-delta recurrence of the Qwen3.5
family's linear-attention layers over a sequence in one launch: query and
key `[batch, sequence, heads, key_dim]`, value `[batch, sequence, heads,
value_dim]`, beta `[batch, sequence, heads]`, log-decay `[batch, sequence,
heads]` or one per key (`[batch, sequence, heads, key_dim]`), each F32,
F16 or BF16 and read through any strides (broadcast heads included), and
an optional F32 state `[batch, heads, key_dim, value_dim]` (zeros when
absent). It returns a new F32 state and a new contiguous `[batch,
sequence, heads, value_dim]` output of the query's dtype; the input state
is never modified. The state is stored key-minor (`[batch, heads,
value_dim, key_dim]` in memory) and returned as the `[batch, heads,
key_dim, value_dim]` view of it, so a wavefront reads and writes its
column's entries in whole lines when the next call continues from it. Decode is a sequence of one position; zero
positions copy the state.

- *Numeric rule.* Per batch row, head and value column `j`, with `s[i] =
  S[i][j]`, each position in order: `g = exp(x)`; `s[i] = s[i] * g`; `m =
  dot(s, k)`; `d = (v - m) * beta`; `s[i] = s[i] + k[i] * d`; `o =
  dot(s, q)`, rounded once to the output dtype. Each step is one
  single-precision operation rounded to nearest even on inputs widened
  exactly; nothing is fused into a multiply-add and subnormals are kept.
  `exp` is the crate's own form built from such operations (Cody-Waite
  reduction with `n = rint(x * log2 e)`, a degree-6 polynomial, an exact
  two-step scaling by `2^n`; the module documentation lists every
  constant and step), within 2.5 units of `2^-24` relative of the exact
  value, so the rule is reproducible bit for bit on the host. Non-finite
  values propagate through the operations as IEEE arithmetic says (`x =
  -inf` gives `g = 0`, `+inf` gives `g = +inf`).
- *Order.* `L` is the wavefront size the device reports. A column belongs
  to one wavefront: lane `l` holds the state entries `i = l, l + L, ...`
  in registers for the whole sequence, folds them in ascending order from
  `+0` for both dot products, and the lanes merge by `acc + shuffle_xor(acc,
  off)` for `off = L/2, ..., 1`, which leaves the same value in every lane.
  The result depends only on `L` and the shapes, so decode step by step,
  chunked prefill and one call over the sequence agree bit for bit.
- *Launch.* A wavefront scans 4, 2 or 1 consecutive columns of one head
  side by side (`GatedDeltaKernel::with_columns_for`: the most that
  divide `value_dim` with at most 16 state entries per lane across them),
  sharing the head's query, key, decay and beta; blocks of up to four
  wavefronts (bounded by the device's threads-per-block limit); both
  choices affect only scheduling. No shared memory; the next position's
  inputs are loaded while the current one is computed. A lane holds up to `GATED_DELTA_MAX_HELD` (32) state entries,
  rounded up to a power of two, so `key_dim` may be at most 32 times the
  wavefront size. `GatedDeltaKernel` has one instantiation per wavefront
  size (32, 64), entries per lane (1 to 32), decay form and admitted
  column count: 52, part of `kernels::shipped_sources`.

### Packed quantisation blocks

`Gemm::packed_linear` multiplies F32 activations by a matrix stored as
packed GGML blocks (a U8 `[rows, row bytes]` array of Q4_0, Q4_1, Q5_0,
Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K or Q6_K blocks); `dequantize_blocks`
decodes such rows to F32. Every weight decodes to exactly the F32 value of
the reference decoder (binary16 scales widened exactly, each product and
difference of the format rounded to F32 in the reference order, no
contraction), and products accumulate in F32 with one fused multiply-add
each, so results equal the dense product with the decoded matrix up to
summation order. Inputs that one pass of the direct kernel takes (at
most `DIRECT_ROWS`, 8 rows: the rows its largest instantiation holds
accumulators for) run that kernel, which reads each block once for all
rows, in a documented order that depends only on the format and the
width (lanes: the units of a row rounded up to a power of two, at most
`DIRECT_LANES`, 32; see the `array::packed` module documentation). More
rows would decode every block again per pass, so they decode row tiles
of at most `DEQUANTIZED_TILE_BYTES` into a transient F32 workspace and
run the dense GEMM on each, in the dense product's order. The boundary
is a function of the row count alone, and the two sides sum in different
orders: a row's bits are the same for any count of 1 to 8 rows, but not
between a launch of 8 rows and one of 9. `Gemm::packed_linear_rows` runs one F32
input row through up to three matrices of one format in one launch,
each with the direct kernel's fold. It supports the residual, gated and
[greedy](#greedy-selection) epilogues of `linear_rows`. Each projection
agrees bit for bit with `packed_linear` for finite values. NaNs stay NaNs.

### Block-FP8 activations and matrices

`round_block_fp8_rows(block, status)` realizes the block-FP8 activation
arithmetic of `oi_kit_inference_nn::block_fp8::round_activation_rows` bit
for bit: each row of an F32, F16 or BF16 input is cut into blocks of
`block` columns (the last possibly shorter); per block `scale =
max(1e-4, max |x|) / 448`, and each value becomes `decode(encode(x /
scale)) * scale` with the saturating, ties-to-even E4M3 encoder, each
division correctly rounded and nothing fused. The result is a new F32
array of the input's shape, in one launch. A block holding a value that is
not finite gives NaN outputs and sets `IndexStatus::NON_FINITE` in the
status word; nothing waits. `BlockFp8Kernel::RoundRows` has one
instantiation per input dtype (3).

A `BlockFp8Matrix` describes E4M3 bytes `[rows, columns]` (U8) with one
inverse scale (F32, F16 or BF16) per block of 128 rows by 128 columns,
rows forming equal partitions with their own scale rows; the value of a
byte is `decode(byte) * scale`, one rounded multiplication (exact for BF16
and F16 scales), and codes `0x7F` and `0xFF` are NaN.

`block_fp8_linear(matrix, bias, output)` multiplies F32 activations (the
rounded ones above) by such a matrix without decoding it into memory. Its
order is that of the F32 problem on the decoded matrix under
`GemmPolicy::MatrixVectorOrder`: the matrix-vector kernel for one input
row and the row-tiled kernel for more, both instantiated with a weight
loader that reads a chunk's four codes as one 4-byte word and forms each
value as `decode(byte) * scale` before its fused multiply-add. The chunks,
lanes, fold, merge and epilogue are those of the F32 kernels, the F32 bias
is added in F32, and the sum is rounded once to `output` (F32, F16 or
BF16). The result therefore equals the F32 `MatrixVectorOrder` product
with the matrix of values `decode(byte) * scale`, followed by a cast, bit
for bit, and a row's bits do not depend on the other rows of the call.
With 32 lanes per output, the lanes of a row read one 128-column scale
block per step. `BlockFp8Kernel::Product` has one
instantiation per form (one row or several), scale dtype, output dtype and
load width: 36.

### Matrix products and convolutions

`Gemm::array_matmul` and `Gemm::array_matmul_into` (and `Array::matmul`,
`Array::matmul_into` with the default policy) compute `alpha * A @ B +
beta * C` for `A` `[..., m, k]` and `B` `[..., k, n]` of rank 2 or more,
with NumPy-style broadcast batch dimensions, in F32, F16, BF16 (hipBLASLt,
then the fallback kernel) or F64 (fallback kernel). All operands share one
dtype. The destination is any non-overlapping strided view whose shape is
the broadcast batch shape plus `[m, n]`; it must not share bytes with `A`,
`B` or a bias, and with `beta == 0` it is not read. An empty reduction
(`k == 0`) writes `beta * C`. `Gemm::linear` (`Array::linear`) computes
`x @ wᵀ + b` for `x` `[..., in]`, `w` `[out, in]` and an optional `b` `[out]`: `x` is
viewed as `[rows, in]` when its strides allow, otherwise its batch
dimensions stay batch dimensions with `w` broadcast, `wᵀ` is a view, and
the bias runs as hipBLASLt's bias epilogue or in the fallback kernel's
store, so the result is rounded once.

Products with one row on the left or one column on the right (`m == 1`
or `n == 1`) run the matrix-vector kernel under the default policy (see
GEMM), which reads every operand, the destination and the bias through
their own strides, including negative ones, and copies nothing. Other
products are mapped onto GEMM calls as follows; only the cases marked
"copy" move data.

| Operand layout (last two dims) | Mapping |
| --- | --- |
| `A`/`B` with unit column stride, row stride at least the column count | operation N, leading dimension = row stride |
| `A`/`B` with unit row stride, column stride at least the row count (a transposed view) | operation T, leading dimension = column stride |
| `A`/`B` with a single row or column | either form, any positive stride |
| `A`/`B` with neither unit stride, a broadcast (stride 0) or negative matrix stride, an overlapping leading dimension, or a negative batch stride | copy: `contiguous()` of the unbroadcast operand |
| `C` with unit column stride and row stride at least `n` | written directly |
| `C` with unit row stride (a transposed view), no bias | problem transposed: `Cᵀ = Bᵀ Aᵀ` written directly |
| any other `C` (or transposed `C` with a bias), including negative strides | copy: computed into a contiguous temporary (initialized from `C` when `beta != 0`) and copied into `C` |

Batch dimensions of `A`, `B` and `C` (after broadcasting `A` and `B` to
the batch shape) drop size-1 dimensions and merge adjacent dimensions
whenever all three operands' strides allow. The innermost merged dimension
is the strided batch of one GEMM call, with batch stride 0 for an operand
broadcast along it; any outer dimensions are looped with one call each
(for example `[b, h, m, k] @ [b, 1, k, n]`, where `B` is broadcast over
`h` but not over `b`). hipBLASLt is asked to run stride-0 batches like
any other; if it reports no algorithm the fallback kernel runs them. The
returned `GemmPath` is the fallback if any call fell back.

`Gemm::conv1d`, `Gemm::conv_transpose1d` and `Gemm::conv2d` take
channels-last inputs (NLC `[batch, length, channels]`, NHWC) with any
strides, the layout the consumer's `conv1d` uses, and write new contiguous
outputs in the same convention. Weights are `[out, k, in / groups]` and
`[out, kh, kw, in / groups]`; transposed weights are `[out / groups, k,
in]`. Stride, padding, dilation and groups (input and output channels
divisible by `groups`) are supported in every form, and the transposed
form takes `output_padding` below the stride or dilation. Convolutions
with one input channel per group and several groups (depthwise, also with
a channel multiplier) run a direct kernel that reads input and weight
through their strides and accumulates in F32 (F64). Pointwise ones (one
tap, unit stride, no padding, one group) are one GEMM on the input viewed
as `[positions, channels]`. All others run im2col into a workspace from
the device allocator (`[positions, groups, taps x channels per group]`,
at most `CONV_WORKSPACE_LIMIT` = 64 MiB, processing output positions in
chunks) and one strided batched GEMM over the groups writing the output
in place. A transposed convolution uses im2col in gather form: each output
position and tap reads the input position that reaches it, or zero, so
the result is rounded once like a forward convolution and needs no atomic
scatter. The weight is reshaped by view; it is copied only when its
strides cannot express `[groups, out per group, taps x channels]`, which
for transposed convolutions with more than one group is always.

### Kernel strategy

Each operator family (unary, binary, cast, finiteness test, copy, `where`,
fill) is one template instantiated per rank bucket and, for unary, binary,
cast and the finiteness test, per element type, operator and value class. Copy, `where` and fill are
instantiated per storage width (1, 2, 4 or 8 bytes), and casts that keep
every bit pattern (between integers of one width, Bool into 8-bit
integers) run as copies. The binary kernel takes its right operand as a
pointer or, when the pointer is null, by value. The output is operand 0
and may be strided like any input. Before a launch, the inputs are
broadcast to the output shape, and dimensions of size 1 are dropped and
adjacent dimensions merged wherever every operand allows. If every operand
is then a flat run with stride 1, the contiguous path (bucket 0) indexes by
the flat position. Otherwise the strided path (bucket 4 or 8, the smallest
that holds the collapsed rank) receives the shape and every operand's
signed strides by value in a `#[repr(C)]` struct, padded with leading
size-1 dimensions, and decomposes the flat index (in 32-bit division
when the index and extents fit, skipping extents of 1). Operand pointers carry
the element offset. Launches use eight wavefronts per block from the
device's reported wavefront size (32 on RDNA, 64 on CDNA), at most 32
blocks per multiprocessor and a grid-stride loop with 64-bit indices.
Launches go through `Function::launch`, so every buffer use is recorded
on the stream's timeline.

Summation orders of the crate's kernels (decode attention,
`ReduceOrder::Auto` and `Lanes` reductions, normalization, the direct
packed product, the matrix-vector kernel and the tiled GEMM kernel) are
fixed by shapes, dtypes, formats and the documented constants above,
not by the device: its multiprocessor count and wavefront size decide
only how many blocks and launches run a fixed order (attention form,
parallel or one-pass segments, grids) and never the order itself. On a
device with wave-64 wavefronts decode attention runs blocks of 256
threads (four wavefronts), while reductions, normalization, packed and
matrix-vector launches run blocks of eight of the device's wavefronts
(512 threads); every lane group is at most 32 threads wide or merges
through shared memory in the same pairs, so the lane counts and the bits
are those of a wave-32 device. A device with more or fewer
multiprocessors runs the same chunks, segments, units and lanes with
another grid. Choices that only affect speed (the attention form's
`ROWS_FORM_BYTES`, the one-pass segment threshold of four groups per
multiprocessor, batch and unroll factors) may be retuned per device
without changing any result; `DIRECT_ROWS` is not one of them, since it
is the boundary of two row classes. Not covered: products that run in
hipBLASLt (its order is opaque and changes with the device architecture,
the library version and the problem shape, including the number of
rows; see the GEMM numerics), the row classes (one-row products against
products of more rows, one-query attention against the composed
attention, packed inputs of up to `DIRECT_ROWS` rows against more: the
same row sums differently on the two sides of a boundary), and `exp`,
`tanh`, `log` and `erf`, which come from the SDK's device math library.

`ElementwiseKernel::catalogue` lists every instantiation and
`ElementwiseKernel::source` gives its source, so `KernelCompiler::compile`
can build all of them for any target without a device. The indexing
family (`IndexKernel::catalogue`, 175 instantiations) has only strided
rank buckets 4 and 8; gather, overwrite scatter and padding are
instantiated per storage width and index dtype, atomic-add scatter per
dtype and index dtype. `LinalgKernel::catalogue` does the same for the
fallback GEMM, im2col and direct convolution kernels (one instantiation
per dtype in `LINALG_DTYPES`, and the matrix-vector and row-tiled kernels
per dtype with 16-byte or element loads) and the BF16 stored-row affine
kernel. All are included in `kernels::shipped_sources`. `Array::bf16_row_affine`
reduces complete 32-element groups in fixed FP32 lanes independently of
batch size and adds an optional bias before rounding the result to BF16.
hipRTC serializes compilations within a process, so bulk compilation
parallelizes across processes sharing the disk cache.

### Numeric rules

- **Floats.** F16, BF16 and F32 operands are widened to `float`, computed
  in `float` and rounded once to the output dtype (round to nearest, ties
  to even). F64 computes in `double`. Floating-point contraction is
  disabled. `max`/`min` return NaN when either operand is NaN; `sign`
  passes zeros and NaN through. Transcendentals and `sqrt`, `rsqrt`,
  `recip`, `div` use the device math library and are not guaranteed to be
  correctly rounded.
- **Integers.** Arithmetic wraps (two's complement), including `neg` and
  `abs` of the minimum and `square`. Division truncates toward zero;
  `x / 0` is 0 and `MIN / -1` is `MIN`.
- **Comparisons** compare exact values; any comparison with NaN is false
  except `ne`. Bool compares as 0 and 1.
- **Casts.** Into a float type: one correctly rounded step (ties to even),
  including from F64 and from 64-bit integers into F16 and BF16, which go
  through `float` with round-to-odd so that the second rounding is exact;
  overflow gives infinity and NaN stays NaN (payload unspecified). Float
  into integer: truncation toward zero, saturating at the type's bounds,
  NaN to 0. Integer into integer: wrapping. Into Bool: nonzero (including
  NaN) is 1. From Bool: 0 or 1. `Scalar::to_bits` applies the same rules
  on the host.

### Reductions, softmax and ranking

- **Reductions.** `reduce` (and `reduce_ordered`, `reduce_into`) applies a
  `ReduceOp` over a set of axes: `Sum` and `Prod` for numeric dtypes,
  `Max` and `Min` for every dtype, `Mean` and `MeanSquare` for floats,
  `Any` and `All` for Bool. The output drops the reduced axes or, with
  `keep_dims`, keeps them with size 1; a write form's destination may
  have either shape. `arg_reduce` (`ArgMax`, `ArgMin`) returns I32 or I64
  indices along one axis. `moments` returns the mean and population
  variance, `max_sum_exp` the row maximum and the sum of `exp(x - max)`
  (the state of an online softmax), and `softmax`, `log_softmax` and
  `softmax_into` normalize along one axis. A reduction destination must
  not overlap the input; softmax may write in place.
- **Accumulation.** F16, BF16 and F32 accumulate in `float` and F64 in
  `double`, with one rounding into the output dtype. `MeanSquare`,
  moments and `max_sum_exp` output the accumulator dtype
  (`accumulator_dtype`: F32, or F64 for F64). Integer sums and products
  accumulate in 64 bits and wrap, which equals wrapping in the input
  dtype, so they are exact.
- **Empty axes.** Sum gives `-0` for floats and 0 for integers, product
  1, `Any` false, `All` true, `Mean`, `MeanSquare` and moments NaN.
  `max_sum_exp` gives the maximum's identity `-inf` and, since that is
  not finite, a NaN sum. `Max`, `Min` and arg reductions of an empty axis
  fail with `InvalidArgument` before anything is enqueued. Softmax of an
  empty axis writes nothing.
- **NaN, zeros and ties.** As for the elementwise `max`/`min`, NaN
  propagates: `Max`/`Min` return NaN when a row has one, and
  `ArgMax`/`ArgMin` return the index of its first NaN. `Max` prefers
  `+0` over `-0` and `Min` the reverse, so both are exact and
  order-independent; the maximum of `max_sum_exp` follows the same
  rules. Otherwise arg reductions return the first occurrence of the
  extreme value. `max_sum_exp` reports a NaN sum, and softmax a
  NaN row, when the row maximum is not finite (a NaN or `+inf` element,
  or only `-inf`); `-inf` elements of other rows give 0 (`-inf` for
  log-softmax). Moments of rows with non-finite elements are
  unspecified.
- **Order.** Integer, Bool, `Max`/`Min` and arg results do not depend on
  the order. Float sums, products, means, moments and softmax
  normalizers follow `ReduceOrder`, and every order is the same on every
  device and for any number of rows. `Lanes(l)`: element `j` of a row
  goes to lane `j % l`, each lane accumulates its elements in ascending
  `j` from the identity (`-0` for sums), and the lanes merge pairwise,
  lane `i` taking lane `i + s` for `s = l / 2, ..., 1`; `Lanes(1)` is a
  sequential fold. `Auto` depends on the row length `n` alone: up to
  `AUTO_ROW` (4,096) elements it is `Lanes(l)` with `l = ceil(n / 4)`
  rounded up to a power of two, at most `AUTO_LANES` (256); longer rows
  are cut into segments of `max(AUTO_SEGMENT, ceil(n / AUTO_SEGMENTS)
  rounded up to a power of two)` elements (1,024 and 128: at most 128
  segments), each reduced as `Lanes(256)` from its first element, and the
  segment results reduce as `Lanes(m)` in segment order, `m =
  ceil(segments / 4)` rounded up to a power of two, at most 256. The
  device decides only whether a row's segments run in parallel blocks
  (two launches, when the rows alone give fewer than four groups per
  multiprocessor) or one after another in one group (one launch, the
  same order). `ReduceOrder` is non-exhaustive so that further documented
  orders can be added.
- **Kernel.** One template (`ReduceKernel`) separates kept axes, whose
  index is decomposed once per row over up to eight dimensions, from the
  reduced elements, which are addressed through one merged reduced
  dimension (`j * stride`, so a contiguous innermost axis reads
  coalesced) or, when the reduced axes do not merge, decomposed over up
  to eight dimensions. A group of a power-of-two number of threads
  reduces one row and merges its lanes pairwise, in shared memory with
  block barriers across wavefronts and by shuffles within one; the
  pairing is the same either way, so results do not depend on the
  wavefront size. Segmented rows run in two launches (segments into
  partial states, then a merge of each row's partials) or in one launch
  that does both for a row in one group. Softmax adds a final launch
  writing the elements from each row's state. Instantiations are keyed by kind, input dtype,
  output dtype and reduced bucket (1 or 8): 256 in total.
- **Ranking.** Along the last axis, `topk(k, largest, index)` returns the
  `k` first-ranked values and their indices, `sort(descending, index)`
  the sorted row and its permutation, and `sorted_unique` the distinct
  elements of the whole array in ascending order with their count (a
  one-element I64 array on the device; the values array has one element
  per input element and only the first `count` are defined). Ties rank by
  ascending index, NaN ranks above `+inf` (all NaN equal) and `-0`
  equals `+0`, so every result is exact. Elements are ranked by an
  order-preserving unsigned key of their bits. One block handles a row
  at a time: top-k finds the k-th key by an MSB-first radix select with
  8-bit digits (one read of the row per digit), compacts the keys above
  it and the lowest-index keys equal to it in index order with
  block-wide prefix sums, and sorts those pairs with a bitonic network in
  global scratch memory; a sort runs the network over the whole row.
  With `p` the power of two at or above the sorted count, a row costs
  `O(n * bits / 8)` reads plus `O(p log^2 p)` compare-exchanges and
  `16 p` bytes of scratch per resident block (at most 256 MiB per
  launch, so a row sorts at most 2^24 = 16,777,216 elements; `topk`
  with a larger `k`, `sort` of a longer row and `sorted_unique` of more
  elements fail with `InvalidArgument`). `RankKernel` has one
  instantiation per dtype and index dtype: 26 in total.

## GEMM

`Gemm` computes the row-major batched, strided `C = alpha * A B + beta * C`
for F32, F16 and BF16 (`DType::GEMM`) with F32 accumulation for the array
layer's matrix products and convolutions (see Arrays). hipBLASLt is
column-major, so the row-major `C = A B` runs as `Cᵀ = Bᵀ Aᵀ` with the
operands swapped: an operand with unit column stride is passed as its
transpose with operation N, one with unit row stride as itself with
operation T, and the other stride is the leading dimension (at least the
stored row count). `C` needs unit column stride. Batches use hipBLASLt's
strided batch offset, including stride 0 for a broadcast operand. A bias
(one element per column of `C`) runs as the `HIPBLASLT_EPILOGUE_BIAS`
epilogue.

Per stream, the hipBLASLt plan for a problem (matmul descriptor, three
matrix layouts and the heuristic's algorithm, or the fact that the
heuristic found none) is cached by dtype, operations, stored shapes and
leading dimensions, batch count and strides, bias and
whether each operand's pointers (first matrix and batch stride) are 16-byte
aligned, so a repeated shape does not query the heuristic again and a plan
chosen for aligned operands is never reused for misaligned ones. Views at
arbitrary element offsets reach hipBLASLt with misaligned pointers; whether
every algorithm the heuristic returns for them computes correctly is a GPU
validation item. The cache holds up to 4096 plans and is cleared when
full. The workspace the algorithm asks for
(at most 32 MiB) comes from the device
allocator per call, aligned to at least 256 bytes.

`GemmPolicy` selects the implementation: `Auto` (default) runs products
with `m == 1` or `n == 1` in the matrix-vector kernel (below) and all
others as `General` does. `General` uses hipBLASLt and
falls back to a tiled hipRTC kernel when hipBLASLt is unavailable, the
operands have no column-major form, or the heuristic or `hipblasLtMatmul`
returns `HIPBLAS_STATUS_NOT_SUPPORTED` or no algorithm, or a merged batch
count exceeds hipBLASLt's `i32` batch; `HipBlasLtOnly`
returns those cases as errors; `FallbackOnly` always uses the tiled kernel;
`MatrixVectorOnly` uses the matrix-vector kernel and rejects other products
with `InvalidArgument`; `MatrixVectorOrder` runs every product in the
matrix-vector kernel's order (below); `MatrixInstructionOrder` runs F16 and
BF16 products in the device's matrix instruction order (below) and other
products as `MatrixVectorOrder`, and fails with `InvalidArgument` on a
16-bit product where the device has no such order.
`GemmPolicy::row_invariant(&device)` is `MatrixInstructionOrder` where the
device has a matrix instruction order and `MatrixVectorOrder` elsewhere. The
kernel accepts arbitrary signed row, column and batch strides for every
operand, accumulates F32, F16 and BF16 in `float` and F64 in `double`
(hipBLASLt has no F64 GEMM, so F64 always uses it), folding each
output's products in ascending `k` with one fused multiply-add each from
`0` and rounding `alpha * acc`, the `beta` term and the bias as separate
operations, and covers any batch
count and row count by splitting launches at the grid limits. The returned
`GemmPath` records which implementation ran and, for the fallback, why,
including the hipBLASLt problem description when it had no algorithm; for
the matrix-vector kernel, the lanes per output.

**Matrix-vector kernel.** The selection is by shape class alone: a
product with a single row on the left (decode projections `[1, in] x [out,
in]ᵀ`, attention scores of one query) or a single column on the right is
memory-bound, every weight element is read once and used once, so a
general GEMM algorithm and its plan lookup gain nothing over one dot
product per output. One launch covers all batches; a problem with `n ==
1` runs transposed (`yᵀ = Bᵀ Aᵀ`). Each output `j` is the dot product of
`x` (`A`'s row, or `B`'s column) with row `j` of `W` (`B`'s column `j`,
or `A`'s row `j`), F32, F16, BF16 or F64, with optional bias, `alpha` and
`beta`.

- *Order and precision.* The `k` products are split into chunks of 16
  bytes (4 F32, 8 F16 or BF16, 2 F64 elements). Lane `l` of the output's
  `L` lanes takes chunks `c` with `c % L == l` in ascending order and
  folds each product into its accumulator with one fused multiply-add,
  `acc = fma(x[p], W[j][p], acc)` for ascending `p`, starting from `-0`;
  inputs are widened exactly to `float` (`double` for F64). The lanes
  merge pairwise, lane `i` adding lane `i + s` for `s = L / 2, ..., 1`.
  Then `v = alpha * acc`, `v = v + beta * c` when `beta != 0` and `v = v +
  bias` with a bias, each rounded in `float` (`double`), and `v` is rounded
  once to the output dtype. This satisfies the GEMM rule above (inputs in
  their dtype, F32 or F64 accumulation, one rounding of `alpha * acc +
  beta * C + bias`). It is not bit-identical to the tiled kernel, which
  folds each output's products in ascending `k` in one accumulator, nor
  to hipBLASLt, whose order depends on the
  algorithm it picks; all three are in the accumulating class. Given `L`
  (reported in `GemmPath::MatrixVector`), the result is reproducible on
  the host bit for bit.
- *Decomposition.* `L` is a function of the dtype, `k` and the outputs
  `r` of one logical row (`r = n` when `m == 1`, `r = 1` when `n == 1`)
  alone: with `C` the number of chunks of a row rounded up to a power of
  two, `L = min(C, 256, max(32, floor_pow2(8192 / r)))`. A row of at least
  256 outputs takes at most 32 lanes per output (one 32-wide wavefront,
  the smallest of any HIP device); a row with fewer outputs doubles `L`
  each time its outputs halve, up to 256 (eight such wavefronts). Neither
  the device nor the number of rows or batch items in the launch enters,
  so a row has the same bits alone, inside a batched launch, as one of
  many rows onto a one-column weight, and on every device. A block has
  eight wavefronts of the device's reported wavefront size (rounded up to
  a power of two, at least 256 threads), and the device decides the block
  count; neither changes `L`. When the weight's `k` stride
  is 1, the lanes of an output are consecutive threads of one wavefront,
  read consecutive 16-byte chunks of the row (one 16-byte load each when
  the weight and `x` have unit `k` stride and 16-byte aligned chunks;
  element loads otherwise) and merge by shuffles, so wavefronts proceed
  independently; when the weight's output stride is 1 and its `k` stride
  is not, neighbouring threads take neighbouring outputs and the lanes
  merge in shared memory. Each lane loads up to eight chunks (two with
  element loads) of each operand before folding them in, so several loads
  are in flight per lane without relying on occupancy; the gated row
  epilogue loads the gate and up chunks of an output together.
- *Row projections.* `Gemm::linear_rows` runs up to three projections
  `input @ Wᵀ + bias` of one input row (every dimension but the last of
  extent 1) in one launch of the grouped matrix-vector kernel: each
  projection uses the same lanes and fold as its own matrix-vector
  launch, so every value is bit-identical to `Gemm::linear`.
  `Residual(r)` stores `r + v` with `v`
  rounded to the dtype first and the sum rounded once (a separate
  projection then elementwise addition); `Gated(params)` computes a gate
  and an up projection of equal geometry, rounds both, and stores their
  gated product (`gated_product`'s rule). The epilogues give the
  separate operations' bits for finite values; NaN results stay NaN.
  [Greedy selection](#greedy-selection) avoids storing the scores.
  Prefill-sized inputs use `linear`.

**Row-tiled kernel.** Under `MatrixVectorOrder` a product with one row on
the left runs the matrix-vector kernel and every other product runs the
row-tiled kernel, which computes each row `i` of `C` as the one-row
product `A[i] @ B` in the matrix-vector kernel's order: the lanes `L` of
a row of `n` outputs, the same chunks per lane, the same fused
multiply-adds from `-0`, the same pairwise merge and epilogue. So a row has
the bits the matrix-vector kernel gives it alone, whatever the number of
rows, the batch or the device. A block of `L` lanes by `256 / L` lane
groups takes a tile of 8 rows; each group takes 4 outputs, so a thread
keeps 32 accumulators of its lane and each loaded chunk serves 8 rows or 4
outputs. Up to 32 lanes merge through shared memory: each output's lane
sums are written as a row, and one thread merges them in registers in the
pairwise order. For F16 the operands are widened where the compiler cannot
fold the conversion into its multiply, since it would otherwise pair two
products into one two-element dot product instruction, which rounds once
instead of twice. Every product is a fused multiply-add in `float`
(`double` for F64), without matrix cores, so it is several times slower
than hipBLASLt on many rows.

**Matrix instruction order.** `Device::matrix_order()` names the order of
F16 and BF16 products on the device's matrix instruction, from an exact
table of processors (`MatrixOrder::for_target`), not a family prefix:
`gfx1201` with 32-lane wavefronts has `MatrixOrder::Gfx12Wmma16`; every
other processor has none. Under `GemmPolicy::row_invariant` such a device
keeps the matrix-vector order, so no model needs the instruction; an
explicit `MatrixInstructionOrder` fails there. `gfx1200` has the same
instruction but no recorded hashes, and `gfx1250`, `gfx1251` and `gfx1100`
cannot compile it with ROCm 7.14 or 10.2. A processor joins a variant only
when it reproduces that variant's recorded hashes (otherwise it needs a
variant of its own) and when its kernels' launch shapes have been timed on
it. A device with less shared memory per block than the kernels use
(`MatrixOrder::SHARED_MEMORY_PER_BLOCK`, 40 KiB) has no matrix order either,
so a model on it keeps the matrix-vector order rather than failing at a
launch.

For `C = alpha * A B + beta * C (+ bias)` with F16 or BF16 `A` (the
activation rows, `m x k`) and `B` (the weight, `k x n`, stored as `[n, k]`
by `linear`), every output `(r, j)` is:

```text
c = +0.0f                                       # one F32 accumulator
for s in 0 .. ceil(k / 16):                     # ascending, in every kernel
    a[t] = A[r][16s + t] if 16s + t < k else 0  # t = 0..15, in the dtype
    b[t] = B[16s + t][j] if 16s + t < k else 0
    c = v_wmma_f32_16x16x16_{bf16,f16}(a, b, c) # the instruction's own
                                                # internal order and rounding
v = alpha * c; if beta != 0: v = v + beta * C[r][j]; if bias: v = v + bias[j]
C[r][j] = v rounded once to the dtype           # each step above in float
```

`A` is always the instruction's operand A and `B` operand B; there is no
split of `k` and no merge of partial sums, and rows and columns past `m`
and `n` are zero and never stored, so a single column is padded rather
than transposed. `C[r][j]` depends on row `r` of `A` and column `j` of
`B` only, so a row has the same bits however many rows, chunks or batch
items share the product. On `gfx1201` a step whose operands are all zero
leaves every accumulator the order produces unchanged (the accumulator
starts at `+0`, the instruction returns no `-0`, and NaN results have one
fixed pattern), so trailing all-zero steps are equivalent to the
`ceil(k / 16)` steps above and no check can tell them apart. AMD does not
specify the instruction's internal summation in a form a host can
reproduce, so the bits are fixed per processor rather than
host-reproducible. A reference kernel that executes the order step by
step (one wavefront per 16x16 tile, element loads, one instruction per
step) defines them; `examples/rocm_smoke.rs` runs it on zero-padded
contiguous copies, compares the product's F32 accumulators with it bit
for bit and records its hashes below. Compared with the matrix-vector
order, the accumulator starts at `+0` instead of `-0`; with `k == 0` the
result is `alpha * (+0)` and the epilogue.

The kernels choose only which wavefront computes an output and how the
operands reach its registers; none changes the steps or their order.
Products of up to 16 rows run a rows kernel that puts the rows on operand
A's lanes and keeps several steps of weight loads in flight; a single row
comes by uniform loads, which run as scalar loads beside the weight loads.
Products of more rows run a tiled kernel that stages `k` through shared
memory. Operands are read through their own signed row, column and batch
strides. Under `MatrixInstructionOrder` an F16 or BF16 product may also
write an F32 result (`array_matmul_into`, `Gemm::linear_into`), the
accumulator form: `v` above stored without the rounding to the dtype. It
exists on processors with a matrix instruction order only; other policies
refuse an F32 result for 16-bit operands.

Under `MatrixInstructionOrder`, `Gemm::linear_rows` runs F16 and BF16
rows in a grouped matrix instruction kernel: each projection starts on
its own 16-output tile, so a value has the bits of `Gemm::linear` of the
same operands, and the epilogues are those of the matrix-vector kernel's
row projections (each value rounded to the dtype before the residual
addition or the gated product). The gated epilogue runs the gate and up
chains of a tile in two wavefronts of one block, which stage strips of
their weight rows through shared memory in operand order; the up
wavefront hands its accumulators to the gate wavefront through shared
memory. With the `row-accumulators` feature,
`Gemm::linear_rows_accumulators` returns the F32 accumulators of the same
launch, gate and up separately, for checks of the order.

The smoke example's recorded FNV-1a (64 bit) hashes of the F32
accumulators (seeded operands; 1, 17 and 2,048 rows of two shapes, and 17
rows with NaN, infinities, `-0`, values that overflow F32 and subnormal
operands) are equal for the reference kernel and the product on these
devices and SDKs:

| order | processor | devices | ROCm |
|---|---|---|---|
| `Gfx12Wmma16` | `gfx1201` | 2 x Radeon AI PRO R9700 | 7.14, 10.2 |

**Numerics.** Inputs are read in their dtype and accumulated in F32 (F64
for the kernels' F64); the result `alpha * acc + beta * C + bias` is
rounded once to the output dtype. The three implementations sum in
different orders, so a product's bits depend on which one runs. The
matrix-vector kernel's and the tiled kernel's orders are functions of the
dtype and shape alone (the matrix-vector kernel's of the dtype, `k` and
the outputs of one row, not of the device, the launch or the layout).
hipBLASLt's results are not bit-reproducible across device
architectures, library versions, problem shapes (including the number of
rows and the batch count) or operand layouts: it picks the algorithm, and
with it the summation order and split-K, per device and problem, and
does not document the order. Under `GemmPolicy::Auto` every product with
more than one row and more than one column runs there when hipBLASLt is
available and has an algorithm for it; `MatrixVectorOrder` keeps every row
in the matrix-vector kernel's order instead. hipBLASLt 1.5
(ROCm 10.x) offers `HIPBLASLT_MATMUL_DESC_UNIFORM_SUMMATION_ORDER_EXT` to
fix the summation order across problem sizes, which would make results
independent of, for example, the number of rows in a batch, though not
of the device; it does not exist in ROCm 7.14, so it is not used.

## Thread safety

`Device`, `DeviceBuffer`, `PinnedBuffer`, `Stream` and `Completion` are
`Send` and `Sync`. Their shared state is behind mutexes, and device
addresses are stored as integers. Streams, events, `Function` and the loaded
module implement `Send` and `Sync` explicitly: HIP allows these opaque
handles to be used from any host thread, and they are destroyed only on
drop. Each stream creates its own hipBLASLt handle on its first product,
because hipBLASLt does not allow a handle to be used on several streams at
once, and hipBLASLt 1.5 (ROCm 10.2) gives a handle Stream-K flag regions
for at most 64 distinct streams, after which every Stream-K product on a
further stream fails with `HIPBLAS_STATUS_INTERNAL_ERROR`; calls through a
stream's handle are serialized. A handle holds device memory outside the
allocator and its statistics (hipBLASLt allocates `HIPBLASLT_HANDLE_BYTES`,
33 MiB, when creating it; more as it plans products) until its stream is
dropped and the stream's retiring work is released (a stream that failed
keeps it for the rest of the process, since its work may never drain).
Dropping a stream whose products are still running synchronizes it before
the handle is destroyed, a counted host wait in whichever thread drops the
last reference; an idle stream is not waited for.
hipBLASLt ends the process when its allocations at handle creation fail,
so a stream's first product first checks that the device reports that
much free memory, after waiting for retiring memory and trimming the
cache, and otherwise fails with an out-of-memory error. The device
allocator stays locked from that check until the handle exists, so no
allocation of this process through the allocator takes the memory in
between; the check and the creation are still not atomic against other
processes on the device or memory this process takes outside the
allocator (loaded code objects, other libraries), and if those take it
in between, hipBLASLt still ends the process. A failed handle
creation is an error for that product, never a switch to the fallback
kernel, whose bits differ.

## Validation

`examples/rocm_smoke.rs` loads the libraries and reports versions and
devices. On a GPU it exercises transfers, a hipRTC kernel with cold, loaded
and on-disk cache hits, deferred retirement, cross-stream waits, 20,000
tiny launches with the per-launch submission time and the number of
recorded events, retention until an aggregated completion, argument
packing with a by-value struct and f16/bf16 scalars, and GEMM on arrays
(plain and transposed views) for every GEMM dtype under `Auto`
(hipBLASLt, and the matrix-vector kernel for the single-row shapes) and
the fallback kernel against a host reference. On a device with a matrix
instruction order it compares 16-bit products under
`MatrixInstructionOrder` with the order's reference kernel (F32
accumulators bit for bit at row counts that select different kernels and
tiles and a strided input, the 16-bit results against the reference
rounded by a cast, grouped row projections with each epilogue, both
chains of the gated one, NaN and infinity confined to their rows) and
with the recorded hashes. With
`--compile-only <arch>...` it compiles every shipped kernel and the smoke
kernels without a device, and the matrix instruction kernels and the
reference kernel for the processors of a matrix instruction order only.
It exits with 3 when no device is present.
`scripts/rocm-gpu-check.sh <rocm-prefix>` builds and runs it against one
ROCm installation and prints a summary with the kernel version and device
count. Each step is killed after `SAFEROCM_STEP_TIMEOUT` whole seconds
(default 600) and then reported as a failure naming the step and the
device check in progress. A failed compile pass fails the run (exit 1)
also on a host without a device.

## Unsafe code

This crate opts out of the workspace `unsafe_code = "forbid"` lint to call
the runtime-loaded ROCm functions. Each `unsafe` block states the invariant
it relies on. The public API is safe, except `Function::launch` for
caller-supplied kernels.
