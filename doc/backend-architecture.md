# Where backend work belongs

oi-kit-inference has one portable model driver. A model family supplies the equations and parameter layout. A backend implements the operations on native tensors. This lets the same model use resident or streamed weights, run on one or several ranks, and advance through an ordinary or controlled session.

The Candle backend denies unsafe Rust except for submitting its binary32 routing
and greedy row kernels to CUDA. The launcher checks the input extent and strides, allocates a
distinct output of the declared row stride, and passes tracked views on the
owning stream. Routing uses one thread per bounded row. Greedy selection
uses one block of 256 threads for one row, with a single writer and a
barrier between reduction stages.

## Dependency direction

Arrows point from the consumer to its dependency. The driver accesses native mechanisms through the contracts implemented by the backend selected at the facade.

```text
application → oi-kit-inference facade and feature-gated wiring → concrete backend → native runtime
                       ↓                                     ↓
              portable model driver                     core / nn contracts
                       ↓
              architectures / codec → portable runtime → core / nn contracts
                       ↓
              checkpoint / text / media
```

| If your change concerns… | Its owner |
| --- | --- |
| GGUF bytes and encodings, checkpoint views, recipes and leases | `oi-kit-inference-gguf` validates shard layouts and converts selected tensors. `oi-kit-inference-checkpoint` owns file identity and the bounded handle cache shared by leases and direct reads. |
| Tokenization, templates, host image/audio preparation | `oi-kit-inference-text` and `oi-kit-inference-media`. The optional media `audio` feature uses the neutral `oi-kit-inference-nn` host FFT plan on PCM slices. Media owns framing, filters and normalization. Application generation policy belongs in the facade. |
| Tensor operations and shared neural components | `oi-kit-inference-nn` defines operands, arithmetic, shapes and results. Its error carries the portable failure kind explicitly. Core re-exports the kind and retains the neural error as the source when converting it to an application failure. The optional `host-fft` feature supplies a shared FP32 real transform for media, Candle and MLX. Candle also uses this feature for its ordinary real and inverse transforms. |
| Execution capabilities, submission authority, completion and transport contracts | `oi-kit-inference-core`. Keep errors crossing the public API backend-neutral. |
| Planning, scheduling, cache transactions, residency, budgets and controlled advancement | `oi-kit-inference-runtime`. Selection can inspect native capability facts before allocating a device or tensor. |
| Model equations, logical layer visits, parameter ownership, processor and partition semantics | `oi-kit-inference-architectures` for language and multimodal families, `oi-kit-inference-codec` for audio codecs. |
| Materialization, kernels, native cache buffers, transfers, collectives and resource lifetime | `oi-kit-inference-backend-*` (`-candle`, `-mlx`, and `-rocm` on `saferocm`). Select kernels from operand encodings, arithmetic, layout and device capabilities. |
| Artifact-to-session orchestration, then public entry points and feature selection | `oi-kit-inference/src/runtime`, then `oi-kit-inference/src/api` and the facade's backend wiring. |
| Reference comparisons and application decisions | `oi-kit-inference-evaluation` owns metrics. `oi-kit-inference-recommendation`, CLI clients and downstream applications own application policy. |

The dependency-free `oi-kit-inference-failure` crate owns the shared failure kind and classification trait used by neural contracts, checkpoint storage and safemlx. MLX sampling preserves typed Rust causes and classifies native C++ exceptions at the C error callback. A native failure with no recognized category carries `Other`.

Mechanisms that pass errors into neural execution supply the kind through `ClassifiedError` or a typed conversion to `nn::Error`. A wrapper forwards the kind of its underlying failure and keeps the source available for diagnostics.

Portable crates build independently of native runtimes. Native implementations depend on neutral contracts and supply mechanisms to the portable driver. `oi-kit-inference-core` (`backend::local`) and `oi-kit-inference-nn` supply the local single-device realizations of the collective, pipeline and distributed-vocabulary traits for a backend whose communication group, route and parallel context are `Infallible`. The default workspace lint forbids unsafe Rust. The exceptions cover the `safemlx` native wrapper, raw `safemlx-sys` bindings, the `saferocm` native ROCm runtime, its raw runtime-loaded `saferocm-sys` bindings and the `oi-kit-inference-ios` example's C ABI. `saferocm` owns native ROCm runtime mechanisms: devices, streams, events, device memory and its allocator, hipRTC kernels and GEMM. It knows nothing about models, and `oi-kit-inference-backend-rocm` is the only workspace crate that depends on it. Its unsafe code is limited to calling the ROCm functions that `saferocm-sys` resolves at runtime. [Repository boundary rules](../AGENTS.md#dependency-direction)

Additional prefill activation workspace is budgeted per prefill. The MLX
residency installation owns conversion entries and shares them among its exact
parameter aliases. The Rust execution stream owner retains the bounded relative
attention replay plans. Process-wide MLX allocator limits and cache eviction are
application operations. [Memory policy](generation-memory.md)

## Activation precision for dense BF16 checkpoints

The family selects activation arithmetic during artifact inspection, before
parameter construction, state sizing or device selection. Standalone dense Qwen2,
Qwen3 and LFM2 default to eager BF16 when every SafeTensors parameter is
BF16. Inspection uses the tensor headers, independent of configuration
dtype hints. Mixed checkpoints in these families with a BF16 table and
Gemma2 and Qwen3-VL SafeTensors with BF16 tables use FP32 lookup.

`api::inspect_dense_artifact` accepts `DenseActivationPrecision::Float32`
or `Bfloat16` for the same all-BF16 dense artifacts. Both profiles retain
the original weights, including tied readout. FP32 lookup promotes the
gathered rows. The resulting inspection goes through ordinary preparation
and controlled execution. Cache fingerprints distinguish the profiles.
Execution and memory sizing use the same admitted lookup declaration.
Uncompressed floating cache elements occupy two bytes in BF16 and four
bytes in FP32. Explicit cache encodings still apply.

For eager BF16, the standard rotary schedule rounds the positive power to
FP32 before taking the reciprocal. The prepared schedule supplies the same
frequencies to each backend. ROCm caches them separately from directly
generated inverse powers. Rotary tables and individual products round
to input precision. Attention rounds the dot and scaled scores before
FP32 softmax and rounds probabilities before the value product. A biased
Qwen projection uses `RowMajorAffine`, adds bias in FP32 and rounds the
affine result once. Eager Qwen and LFM2 use `EightLaneInputPrecision`
for residual, per-head query and key, and final RMS normalization.
The gain consumes a rounded normalized value. The backend implements
the reduction, including partial tiles. An input observer sees the same
FP32 projection operand as in the unfused arithmetic.

MLX Metal combines BF16 frequency lookup, trigonometry, product rounding
and rotation in one kernel for eligible frequency-based inputs. Single-row
dense projections can distribute one output to each SIMD group. Independent
loads overlap while each lane consumes its features in the same order as
the tiled product.

For unmasked BF16 input-score decode with matching head widths of 32, 64,
96 or 128, MLX Metal can read shared key and value heads in place. The
short-history kernel keeps scores and probabilities in threadgroup memory.
From 128 through 4,096 positions, a group computes the scaled scores and
normalizes them with four ordered FP32 sums. It publishes only the BF16
probabilities for a separate value pass over independent channel groups.
The memory report includes that probability buffer. Small sequential dots,
other geometries, masks, sinks and softcaps retain their own execution paths.

## Ordered arithmetic on Metal

The [ordered FP32 contracts](../oi-kit-inference-nn/src/arithmetic/ordered_f32.rs)
specify reduction order and rounding. MLX and Candle share
[arithmetic source fragments](../oi-kit-inference-nn/src/arithmetic/ordered_metal.rs).
Both backends evaluate paired tanh on device using two FP32 components
for the exponential, reciprocal and quotient. The scalar tanh profile uses
a separate approximation. Candle Metal combines the paired FP32 forget and
update gates with the residual merge in one dispatch. It normalizes the
resulting rows with the same wide FP32 RMS reduction as standalone
normalization and applies the gain for each bank. Each backend owns compilation,
buffer binding and dispatch.

Candle Metal uses the same ordered projection for dense rows and grouped
routing. It clips gained rows in FP32 and rounds the result to the requested
storage type. A threadgroup mixes up to 256 rows per query. Larger banks use
the portable implementation. For IQ4_NL and IQ4_XS weights, the projection
reads the resident codes and scales directly and accumulates each output
in column order. Embedding lookup uses the same device decoder.

Candle compiles general operators, ordered FP32 operators and paged KV
operators independently on first use. Each library and its pipelines belong
to the current thread and Metal device.

## Composing native operations

The neural contracts express arithmetic and data dependencies. A shared
projection group gives the backend a single input and all its affine
consumers. Each result keeps its own arithmetic, output dtype and bias.
Paired rotary encoding retains the query and key head counts. A gated
projection applies its activation and product after projection rounding.
Residual projection and residual normalization preserve both rounding
points and return the updated residual when a later unit needs it.

Families select these compositions at boundaries where the intermediates
are private. Hooks that can observe or replace an intermediate, adapter
contributions, tensor-parallel reductions and additional consumers keep
their corresponding boundaries. Native implementations test layouts,
arithmetic and device support before dispatch. A declined specialization
uses the ordinary operations. A failure after submission propagates through
the same completion and rollback protocol as an ordinary operator failure.

* Candle reuses activation quantization across compatible projections and
  reads grouped K/V through their strides. Metal supplies paired rotary,
  residual RMS and a grouped value reduction for eligible decode shapes.
  Private Metal cache prefixes use same-queue ordering for allocation,
  growth and disjoint suffix writes. Command buffers retain the bindings.
  The enclosing submission settles queue errors. Copies for independent
  storage retain their explicit completion boundary.
* MLX builds lazy expressions. Compatible packed projections share one
  activation encoding within the call. A native packed gated projection can
  consume both weights without exposing the two intermediate arrays.
* ROCm groups eligible row projections, combines supported epilogues and
  selects a grouped or split decode attention kernel. The backend owns
  eligibility and scratch storage. [The ROCm mechanisms](../oi-kit-inference-backend-rocm/README.md#execution-and-measurement)
  describe the native operations and completion boundaries.

## Execution measurements

Use `oi_kit_inference::api::performance::Recorder::start()` on the calling
thread and collect the report with `finish()`. Only one interval is active
per thread. The CLI includes this report in `--telemetry-json` for generation.
The recorder issues no evaluations, event probes, synchronization or device
copies of its own. A phase describes where the host issues or observes work.
Lazy execution, overlapping queues and work on other threads prevent those
intervals from representing GPU execution time.

A logical forward, a selected implementation, a library call, a lazy
evaluation, a kernel launch and a queue submission have separate counters.
Candle counts explicit shader launches, native calls and allocations at
instrumented sites. MLX reports evaluation requests and logical mechanisms.
The MLX library hides physical dispatches and command buffer commits.
ROCm records direct launch, allocation, transfer and wait API calls through
`saferocm`. The library may dispatch internal work that the caller cannot see.
A null counter means no measurement is available at those sites. A missing
phase has no observations. Cache copy, pack and conversion sizes are logical
payloads. Shared-memory host reads count as readbacks. Explicit directional
transfers require evidence of a copy in that direction.

Wait duration includes driver overhead. Pending wait time is recorded only
when an existing observation establishes outstanding work. Neither measure
isolates time asleep in the operating system. Allocation bytes are cumulative
requests. Scratch peaks cover only storage with known, tracked lifetimes.
The allocator report provides independent device and process observations.

## Expert routing and completion on Candle Metal

The [sigmoid selector](../oi-kit-inference-backend-candle/src/grouped/selection.metal)
scores, ranks and normalizes FP32 routes for banks of up to 256 groups and
16 selected slots. A correction bias changes ranking only. Partition filtering,
per-group coefficient scales, supplied indices and interventions use the
general selector. Selected IDs, scores and coefficients remain on the device.
A device status scalar accumulates invalid ranking or normalization results
until queue settlement or a greedy read that validates the same status word.
Invalid rows receive bounded indices
and nonfinite weights. A failed completion fences the context.

For resident, contiguous gated banks with FP32 or BF16 inputs, the
[indexed projections](../oi-kit-inference-backend-candle/src/grouped/indexed.metal)
address each selected row directly. With FP32 inputs, dense weights use per-group
row counts saturated at four to select the same reduction tree as a grouped
projection. BF16 operands share the ordinary stored-row dot product.
Supported packed rows decode in registers. The mixed softcap uses an explicit
FP32 division before tanh through the neutral tensor contract. Gate and up reuse the
source token, and down consumes one activation per slot. Sequential reductions
visit ascending group IDs with stable slot order. Independent parameters,
observers and other unsupported layouts use host scheduling, which reads IDs
and keeps products on the device. Observers receive activated rows with the
original selection indices.

Reserved resident suffixes are disjoint. A successful append submits writes
on the same Metal queue as subsequent reads. Command buffers retain bound
resources. A partial failure settles submitted writes before releasing their
operands or quarantines them on completion failure. Resident relative attention
uses the same queue ordering. Paged reads settle before releasing leases.

## Committed attention for auxiliary execution

Architectures select the publishing layers and declare rotary and visibility
compatibility with the consumer. Runtime binds the selected publisher to a
target cache publication and resolves the accepted input frontier. The neural
contract `RetainedAttention` exposes a query against that immutable interval.
For a scoped invocation with transient keys, `ReadOnlyCache` delegates
`attention_with_transient` to the state owner. Only the latter operation adds
the supplied positions to the softmax domain.

External consumers can request each retained operation independently of the
forward activation taps. The producer receives the admitted number of decoder
inputs when publishing a read. Scoped refinement binds the retained-plus-transient
operation only for the paired K/V slots selected in the architecture's state
layout. Rank selection preserves that declaration while localizing head geometry
and state ordinals. The declaration holds host metadata and acquires no native
storage until the invocation.

Resident storage supplies tensor views. Paged storage forks the selected
stream's catalog using the ordinary sealed-backing owner, retains its current
tail and leases blocks through native scan completion. The native K/V and
accumulator operations are shared with ordinary attention. A target/draft
handoff on separate queues uses the selected completion dependencies. Across
devices the runtime requests the exact K/V interval on the target queue and
copies it to the draft queue. Separately opened Candle Metal contexts on the
same adapter also require this handoff because Candle binds storage to the
native context. Candle CPU and MLX support direct same-device reads. The
selected realization projects traffic from publisher geometry, scalar width,
storage, placement and the input frontier.
Binding verifies the actual row representation and absolute interval. Dense
realization on paged storage charges the packed operands and compacted page
slices to the cache pool before submission. A tail-only dense view carries the
original tail's pool membership until its last alias drops. Snapshot admission
charges the full tail backing even when the visible window is smaller. A publication
retains catalog entries only for intersecting sealed pages. The source forecast
bounds their full extents, the tail and catalog metadata, while the transfer
forecast uses visible rows. A tail alias materializes zero prefix bytes. Scan scratch includes query, key, and
value conversions that coexist at the score product. The Candle ARM FP32 value product reads token rows using the
original value strides and preserves the ordered accumulation lanes.
Each packed read binds its backing, result roots and both reservations to native
completion. The source high-water mark includes simultaneously live results across
publishers and proposal rounds. Failed settlement transfers those resources to recovery. Device copies are serial by operand. The proposal owns destination
storage through consumption. The source pool covers compaction, host staging and
in-flight bytes through settled transfer. Dense observations preserve the source pool.

Candle scans resident and paged grouped attention by narrowing each K/V head in place.
Its ordered CPU reduction reads F32 values from the original storage using the
batch, head, token and channel strides. The ordered BF16 Metal product binds these
strides and the native buffer offset for each operand. Its CPU counterpart widens
both score operands for the bounded tile and returns their allocation sizes with the
product. Native accumulators report workspace to the submitting lane for retained-only
and retained-plus-transient reads on resident and paged storage. Each online
merge charges its old and incoming partials, their scaled values and the result.
A separate value sweep accounts for the product and its accumulation alongside
the normalization state. The bounds describe explicit tensors at submission.
An opaque fused kernel can still have a known caller-owned query promotion.
MLX groups query heads into matrix rows and presents singleton K/V axes as
vector views so grouped products can consume the original K/V buffers.
Candle Metal's F32 product also accepts the original matrix strides for sliced heads.
MLX CPU passes padded leading dimensions to GEMM and indexes ordered BF16 operands
in their evaluated storage. The MLX Metal ordered score and value kernels use
the publisher's strides. The score kernel selects its reduction using the complete
attention interval, including when a page ends inside that interval.
Candle and MLX bound retained K/V conversions to 32-position tiles. Mixed
F16/BF16/F32 operands use F32 attention. Compatible resident MLX reads can use
native fused attention directly. Candle holds resident inputs through one
completion on the submitting Metal queue. Sealed pages settle before reusing a
page slot, and independent Metal queues can progress during the read. The backend reports its
handoff layout during preparation. A Metal download admits size-classed source
compaction and readback buffers. A second device leg also admits the exact host tensor, and both legs count
toward transport. Each native copier returns the byte counts of its completed copy.
The runtime checks them against admission. Incremental workspace excludes existing allocator pool capacity.
MLX transfers use the native copy queue and keep its source resources through completion.

Scoped refinement receives a temporary projection of its rank-local attention cursors.
The canonical state owner stays outside the model invocation. Expired projection
clones cannot read subsequent cache contents.

## Paged key and value encoding

The [row codecs](../oi-kit-inference-nn/src/kv_encoding.rs) operate on
individual head vectors. The runtime [conversion path](../oi-kit-inference-runtime/src/cache/live/encoding.rs)
dispatches through `LiveCacheBackend::convert_kv_rows`. MLX and Candle
bind the [shared Metal operator](../oi-kit-inference-nn/src/kv_encoding.metal)
with one 32-lane SIMD group per head vector. The write kernel fuses
statistics, transform, quantization and packing. The read kernel fuses
unpacking and reconstruction. Both use FP32 arithmetic and a device table
keyed by codec, width and scalar type. The portable fallback uses completed
host transfers. Cache telemetry separates native and host conversions and
reports the retained transform payload separately from KV pages.

The runtime stores each packed operand as
a U8 tensor with the original leading dimensions and token axis. A four-byte
header identifies logical width, scalar type and encoding. Metadata and
low-bit codes travel with each row, so a page cut or rollback only slices
the token axis. The cache pool charges the physical tensor sizes. Before
the first attention sweep the runtime supplies device tables for the
compressed operands through `CacheAttentionAccumulator::bind_packed_kv`.
An accepting accumulator receives physical rows for sealed pages and the
mutable tail. Dense operands and transient suffixes retain their logical
types. The same lease and completion rules apply to both representations.

On MLX and Candle Metal, the score dot reconstructs keys and the weighted
sum reconstructs values in threadgroup memory. A SIMD group shares a key
across up to 32 query rows from the same KV head. Eight SIMD groups share
a tile of eight values for prefill and for products requiring whole-row
reconstruction. For single-token queries with up to eight query heads per
KV head and at least 32 tokens on the page, the neutral grid selector can
assign one SIMD group per output coordinate. Lanes read independent value
coordinates at successive token positions and reduce their FP32 sums.
This applies to affine rows and FP32 Hadamard values in the rotated basis.
The changed summation order can change low bits. Ordered BF16 products
retain their prescribed reduction lanes. The kernels restore FP32, FP16 or BF16 precision
before the FP32 products. Online softmax merges page products. Rounded
attention uses a separate probability sweep. Ordered BF16 attention keeps
the full context's reduction lanes across page boundaries. For that path,
when a bank has at most 256 output elements and the page contains at least
32 tokens, each lane uses its own threadgroup. The maximum and mass sweeps
skip V. `kv_direct_blocks` counts physical blocks once per successful sweep
and excludes transient inputs. Fallback paths decode one page at a time
and report the decoded operands as scratch.

A sealed live KV page retains its logical K/V widths and original dtype
alongside its physical shapes. Catalog forks and crossing-page truncations
preserve this geometry. Reopening checks agreement across the selected rank's
pages before decoding any rows. An unsealed tail belongs to its cursor and
requires a checkpoint or explicit finalization before transfer of ownership.
The raw page publication API rejects compressed KV without logical geometry.

For ordinary single-token decode the runtime groups up to eight sealed
device-only pages per submission, subject to accumulator support. The group
limit is 16,384 positions for device budgets of at least 1 GiB and 4,096
otherwise. A larger page runs alone. MLX evaluates the recurrence at the
end of the group and keeps
its leases together in the recovery scope. Candle synchronizes once and
quarantines the group on completion failure. Scratch estimates sum the
page estimates within a group for the general scan. Promotion, separate
reconstruction, transient
suffixes, private tails and multi-token prefill keep individual submissions.

Fully visible pages without an explicit mask skip mask application. For
single-query F32 attention with 64 or 128 channels, MLX and Candle on Metal
share a split-KV kernel for uniform pages of 32 to 4,096 positions. The
neutral operator validates geometry and builds a table of buffer slots and
token offsets. Native bindings cache this immutable table independently
of the leased buffers. Each SIMD group reads up to 32 tokens, sharing dense,
affine or signed Hadamard K/V across up to two query heads. A second dispatch
merges maxima, masses and weighted values. The native allocators manage
temporary partials. The reduction order can affect rounding. Explicit masks,
relative bias, score caps, sinks, sliding windows and ordered reductions use
the general scan. `kv_fused_pages` counts page visits across sweeps including
dense inputs.

| Encoding | Payload bytes for width d | Metadata included in size |
| --- | ---: | --- |
| AffineInt8 | 12 + d | Header and FP32 minimum and maximum |
| AffineInt4 | 12 + ceil(d / 2) | Header and FP32 minimum and maximum |
| TurboQuant3 | 8 + ceil(3d / 8) | Header and FP32 norm |
| TurboQuant4 | 8 + ceil(d / 2) | Header and FP32 norm |
| Hadamard3 | 8 + ceil(3d / 8) | Header and FP32 norm |
| Hadamard4 | 8 + ceil(d / 2) | Header and FP32 norm |
| TurboQuantProd4 | 12 + ceil(d / 2) | Header, FP32 norm and residual norm |

The [TurboQuant algorithms](https://arxiv.org/abs/2504.19874) use a shared
seeded orthogonal rotation and Lloyd-Max centroids for the coordinate
distribution of a uniform unit vector. PROD uses three centroid bits and
one independent Gaussian projection sign per channel to correct the
reconstruction for inner products. Each paged policy shares the transforms
across matching layouts. The host implementation limits TurboQuant widths
to 512 to bound the quadratic matrices. Affine widths fit a positive u16.
Small vectors can cost more to encode than to store densely.

Hadamard3 and Hadamard4 use the same centroid quantizer with a seeded
sign vector followed by a normalized Walsh–Hadamard transform for
power-of-two widths. Other widths use the corresponding dense TurboQuant
rotation and row tag. For eligible FP32 Metal scans the backend transforms
the query once per scan for packed Hadamard keys. It sums Hadamard values
in their stored basis and applies the inverse to the final result. Each
operand makes this choice independently. FP16 and BF16 reconstruct before
rounding. Mixed scans with a transient dense suffix use ordinary decoding
when a shared rotated basis would be required.

## Paged-cache teardown

The portable execution owner closes admission and joins its disk and host-demotion workers before releasing execution resources. Each manager, fork and restored cache carries the execution owner's registration. Dropping the last manager handle signals its workers and returns while an active transfer can still finish. Standalone callers with their own execution lifetime open catalogs through `CacheExecutionContext::open` and drop the context outside native locks.

Worker inputs and completed host buffers retain their pool charges through physical release, including read results shared by completion tickets. The pool releases unrelated catalog occupancy on retirement. During host-to-device promotion, the transfer reservation covers an exclusively held rollback source until commit or restoration. [Live cache](../oi-kit-inference-runtime/src/cache/live.rs) · [Worker teardown](../oi-kit-inference-runtime/src/cache/live/execution_context.rs)

The device pool charges each sealed allocation once across rank-local catalogs, leases and pending transfers. Each branch owns and accounts for its private mutable tails. Host buffers and live spill files also retain a single pool charge across catalogs until their last owner releases them. When a prefill spans multiple pages, the cache compacts slices that would otherwise keep the entire input tensor alive after sibling pages spill. On Metal, appending or truncating a mutable tail retains a row-contiguous buffer whose Metal length equals the charged tensor payload. An oversized or externally owned buffer is copied into exact-sized storage. [Page construction](../oi-kit-inference-runtime/src/cache/live/stream.rs) · [MLX cache storage](../oi-kit-inference-backend-mlx/src/backend/runtime/cache/native.rs)

MLX settles the device-to-host copies and reclaims their terminal submission records on the submitting thread. Those records retain the native transfer allocation even after the copy event completes. In the reverse direction, Metal copies into an independent device array sized for the tensor payload. This lets the page-rounded host transfer buffer be released when its transfer and host owners finish. [MLX cache transfers](../oi-kit-inference-backend-mlx/src/backend/runtime/cache/native.rs) · [Native host transfer implementation](../safemlx-sys/src/mlx-c/patches/mlx-host-transfer-buffer.patch)

## Model load failures

Direct and planned loading use the core `ModelLoadError` contract. Placement,
materialization, and installation retain the mechanism's `BackendFailureKind`
and error source. Portable selection, source preparation, and construction
report their own causes. Architecture visitors and the runtime exchange a
single `PreparedExecutionError` across ordinary, routed, partitioned, and
prediction construction. The facade exposes the core result through
`LoadedModelLoadError::Load` and adds tokenizer and text metadata failures.

MLX and Candle CPU weight-only projections decode packed GGML weights into
worker-local stack buffers. Each buffer holds up to 256 FP32 values. Q8_0
conversion can fill it with eight blocks while preserving each block's
reduction boundary. Candle keeps its sixteen-lane dot. MLX accumulates in
column order, grouping four output rows during decode or up to 64 tokens
during prefill. Each worker uses at most four buffers. MLX stages at most
4 MiB of transposed activations and results per projection and uses direct
row contractions when a tile would exceed that limit. Both backends use
hardware FMA for these ordered projections on x86-64-v3 CPUs, including
in generic x86-64 builds. The weights remain packed. Direct Metal kernels
operate on the packed weights.

For FP32 activations and contiguous BF16 projection matrices on ARM CPUs,
Candle widens coefficients during contraction. It preserves the dense FP32
lane count, reduction order and scalar tail. Four-lane prefill can batch up to
16 tokens and uses at most 2 MiB of transposed input and 512 KiB of output
scratch per projection. Wider inputs, short batches and scalar projection
scopes use direct dot products. A batch of direct dot products or a 16-token
panel stays on the calling thread when it needs at most 131,072 multiplies.
On Metal, groups of four or sixteen threads consume the same mixed operands
directly and combine the FP32 partial sums in the dense reduction order.
Four complete token rows can share each coefficient. Neither path retains
a dense FP32 replica.

## Follow one operator from a loaded model to Metal

1. **Load the selected session.** The facade's selected plan calls `realize_text`. The portable model loader installs the prepared text driver and returns a model with its tokenizer and generation configuration. [Selected plan](../oi-kit-inference/src/api/prepared.rs) · [Session installation](../oi-kit-inference/src/runtime/model_loading.rs)
2. **Advance a request.** `LoadedModel::generate_tokens` starts generation through the installed session. The driver advances the decoder and manages cache state. At a Mini attention visit, the family supplies the input, gain, clipping threshold, reduction order and output dtype. [Public model](../oi-kit-inference/src/api/portable.rs) · [Prepared text driver](../oi-kit-inference-runtime/src/text_session_driver.rs) · [Family call site](../oi-kit-inference-architectures/src/inkling2_loop/attention.rs)
3. **Implement or specialize the operation.** `Tensor::ordered_f32_l2_clip` declares the shared behavior and has a portable implementation. The MLX tensor implementation checks whether its native kernel can execute those operands, and otherwise delegates to the shared arithmetic. A backend can specialize this operation without changing Mini's forward pass. [Tensor contract](../oi-kit-inference-nn/src/lib.rs) · [Portable arithmetic](../oi-kit-inference-nn/src/arithmetic/ordered_f32.rs) · [MLX binding](../oi-kit-inference-backend-mlx/src/tensor.rs) · [Kernel selection](../oi-kit-inference-backend-mlx/src/backend/nn/ordered_f32.rs)

For a new operator, define its semantics at step 3 and verify it through an actual family call at step 2. A new scheduling or residency decision belongs with the driver. Its native implementation receives the selected buffers and work to submit. [Model loading](model-loading.md) · [Execution control](execution-control.md) · [Parallel execution](parallel-execution.md) · [MLX implementation guide](../oi-kit-inference-backend-mlx/doc/architecture.md)
