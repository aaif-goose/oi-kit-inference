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
  points, at most one per stream.
  `Completion::wait` blocks in the runtime until the work completes;
  `Completion::wait_timeout` polls until a deadline instead, so it returns
  also for work that never completes.
- **Lazily recorded, pooled events.** Submitting records no event. An event
  from the device's pool is recorded at the stream's tail only when a
  completion is observed, waited for, ordered after with `Stream::wait`, or
  used for retention, and one event covers every earlier sequence number.
  Each stream advances a completed watermark by polling its recorded events
  in order and returns completed ones to the pool. With 32 events in flight
  a stream re-records its newest event when nothing else holds it, so the
  number of events stays bounded without blocking.
- **Retention and failure.** `Device::retain_until(completion, value)` keeps
  any value until the completion is releasable: its work completed without
  failure. A failed event or recording fails its stream from that sequence
  number on. Failure is sticky: affected completions report the error forever, never become
  releasable, and the values and memory retained until them are
  quarantined. `Device::failure` reports the first failure on the device.
- **Explicit devices.** Every object carries its `Device`, and every entry
  point selects that device for the calling thread before calling HIP, so no
  API depends on the thread's current device.
- **Versions and discovery.** `versions()` and `device_count()` work without
  a device, and `device_info(ordinal)` describes a device without opening
  it. `Device::info()` reports the name, `gcnArchName`, total memory,
  the integrated flag, warp size and multiprocessor count;
  `Device::memory_info()` wraps `hipMemGetInfo`.

## Memory and deferred retirement

Each device ordinal has one process-wide state, so every `Device` handle for
it shares one allocator over plain `hipMalloc`/`hipFree`. Requests are
rounded to size classes (powers of two up to 1 MiB, then multiples of 2 MiB),
and released allocations are kept in a per-class cache. `MemoryStats` reports
active, retiring, cached and reserved bytes. `Device::trim_cache` returns
cached memory to HIP, and `Device::set_cache_limit` bounds the cache. On
`hipErrorOutOfMemory` the allocator waits for retiring memory, trims the
cache and retries once.

`DeviceBuffer` is reference-counted. Each submission that uses a buffer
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
ordinary slices and wait for completion.

## Kernels

`KernelCompiler` compiles a `KernelSource` with hipRTC for a target derived
from the device's `gcnArchName` (`target_arch` keeps the processor and any
`sramecc`/`xnack` setting). A source's SHA-256 digest is computed once when
it is built. Code objects are cached in memory and on disk, keyed by that
digest, the compile options, target, HIP runtime version and hipRTC
version. The disk cache defaults to `$SAFEROCM_KERNEL_CACHE_DIR`, then
`$XDG_CACHE_HOME/saferocm/kernels`, then `~/.cache/saferocm/kernels`.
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
Arguments beyond 4096 bytes or with alignment above 16 are rejected. Buffer
arguments are kept and recorded as used by the launch. `Function::launch`
is `unsafe` because the argument list cannot be checked against the kernel
signature. The crate's own kernels in `kernels` have safe launchers.

## GEMM

`Gemm::matmul` computes the row-major batched, strided
`C = alpha * op(A) * op(B) + beta * C` for F32, F16 and BF16 (`DType::GEMM`) with F32
accumulation. It uses hipBLASLt by passing the column-major transpose
problem with swapped operands. The workspace comes from the device allocator.
When hipBLASLt is unavailable, returns `HIPBLAS_STATUS_NOT_SUPPORTED`, or
finds no algorithm, `GemmPolicy::Auto` falls back to a tiled hipRTC kernel.
The returned `GemmPath` records which implementation ran and why.

## Thread safety

`Device`, `DeviceBuffer`, `PinnedBuffer`, `Stream` and `Completion` are
`Send` and `Sync`. Their shared state is behind mutexes, and device
addresses are stored as integers. Streams, events, `Function` and the loaded
module implement `Send` and `Sync` explicitly: HIP allows these opaque
handles to be used from any host thread, and they are destroyed only on
drop. hipBLASLt calls through
a device's handle are serialized.

## Validation

`examples/rocm_smoke.rs` loads the libraries and reports versions and
devices. On a GPU it exercises transfers, a hipRTC kernel with cold, loaded
and on-disk cache hits, deferred retirement, cross-stream waits, 20,000
tiny launches with the per-launch submission time and the number of
recorded events, retention until an aggregated completion, argument packing with a by-value struct and f16/bf16 scalars, and GEMM for every GEMM dtype on both
paths against a host reference. With `--compile-only <arch>...` it compiles
every shipped kernel and the smoke kernels without a device. It exits with
3 when no device is present.
`scripts/rocm-gpu-check.sh <rocm-prefix>` builds and runs it against one
ROCm installation and prints a summary.

## Unsafe code

This crate opts out of the workspace `unsafe_code = "forbid"` lint to call
the runtime-loaded ROCm functions. Each `unsafe` block states the invariant
it relies on. The public API is safe, except `Function::launch` for
caller-supplied kernels.
