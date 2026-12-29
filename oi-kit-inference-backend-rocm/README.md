# oi-kit-inference-backend-rocm

Native mechanisms of `oi-kit-inference` for AMD GPUs through ROCm, built on
`saferocm`. Applications use it through the facade's `rocm` feature and
`oi_kit_inference::backends::RocmBackendFactory`; the CLI selects it with
`--backend rocm`, and without `--backend` in a build without MLX whenever a
usable device is found.

## Runtime

The crate links no ROCm library. `saferocm` loads them when a device is first
used, so the `rocm` feature builds on hosts without ROCm. At run time it needs
`libamdhip64.so.7`, `libhiprtc.so.7` and `libhipblaslt.so.1` from ROCm 7.14 or
later. The HIP runtime is searched in `$ROCM_PATH/lib`, `$ROCM_PATH/lib64`,
`$HIP_PATH/lib`, `$HIP_PATH/lib64` and then the dynamic loader's path
(`LD_LIBRARY_PATH`, the `ld.so` cache); hipRTC and hipBLASLt are taken from the
directory the HIP runtime was loaded from first. Compiled kernels are cached
in `$SAFEROCM_KERNEL_CACHE_DIR`, else `$XDG_CACHE_HOME/saferocm/kernels`, else
`~/.cache/saferocm/kernels`; the first run on a device compiles them.

Devices are named `gpu:N` with the HIP ordinal `N`. A missing runtime and
an absent ordinal are reported as typed `BackendFailure`s of kind
`Unsupported`; the runtime failure names the paths that were searched.
Device out-of-memory is classified as `ResourceExhausted`, and callers of
the backend's own operations (tensors, operators, checkpoint loading,
weight residency) receive that kind, as do callers of the facade when it
happens while a model loads or inside a forward of a text session; the
message says that device memory ran out. Hardware discovery
lists every visible card, the configured one first; only the configured one
is opened, the others are described from their static properties.
`RocmBackendFactory::probe` checks that the HIP runtime and hipRTC load and
that the configured device is visible, without opening it; the CLI uses it
to choose its default backend.

```sh
ROCM_PATH=/opt/rocm cargo run --release -p oi-kit-inference-cli \
  --no-default-features --features rocm -- \
  --backend rocm --device gpu:0 --model /path/to/SmolLM2-135M-Instruct \
  --temperature 0 --max-tokens 32 "What is the capital of France?"
```

## Serving chat completions

Enable `rocm` and `openai-server` to serve OpenAI-compatible chat completions.

```sh
ROCM_PATH=/opt/rocm cargo run --release -p oi-kit-inference-cli \
  --no-default-features --features rocm,openai-server -- \
  serve --backend rocm --device gpu:0 --model /path/to/model.gguf \
  --prefill-chunk-size 512
```

Each worker loads its own session on the card and handles one request at
a time. The server defaults to two workers. Use `--workers 1` to keep a
single replica. Up to eight requests can wait in arrival order. A full
queue returns HTTP 429.

The server admits concurrent loads and requests against host and device
memory forecasts (see the [CLI README](../oi-kit-inference-cli/README.md)).
The attention forecast covers F32, input-score, softcap and fused arithmetic.
For fused attention it allows at least the shared score-matrix estimate
and covers ROCm's fused-attention scratch. Each session's forecast includes
the allocator's cache and retiring limits, even though sessions on the card
share the allocator. Under memory pressure the server can evict an idle
replica and its prompt cache, or return HTTP 429 for overlapping requests.

Each request starts from `reset()`. The worker restores the longest matching
prefix from its host prompt cache when available. A client disconnect
cancels generation at the next prompt chunk or decode step.

To reproduce the text command's prompt chunking, use the same positive
`--prefill-chunk-size` for both commands. Restored prefixes end on chunk
boundaries. Zero removes the caller's chunk limit and disables prompt
caching. Without the option, ROCm sessions use the automatic fallback of
512 tokens (see [Reproducibility](#reproducibility)).

If generation runs out of device memory and the session resets successfully,
the server can accept another request. The client receives HTTP 500 before
streaming starts or an error event if the stream is already open. If a
worker fails to finish loading an admitted model or cannot reset after a
request, the server rejects further admissions with HTTP 503 until restart.
An allocation failure during hipBLASLt handle creation can terminate the
process (see [Limitations](#limitations)).

## Contexts and API stability

One `RocmContext` is one execution timeline (a `saferocm` stream) on one
device; a context never spans cards, so using two cards means two contexts.
Sessions run on contexts of their own, while key/value cache transfers and
reads without an execution context use process-wide contexts per device,
shared by every session.

Only `RocmBackendFactory` and `RocmContext::open` are considered stable API.
The other public types exist to implement the neutral contracts and for
diagnostics, and may change.

## Scope

Dense text models from SafeTensors and GGUF run on one device, resident,
host-layerwise or disk-streamed, with prompt caching, chunked prefill and
controlled sessions. GGUF blocks of Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 and Q2_K to
Q6_K stay packed on the device (the stored copy holds the encoded bytes;
see Limitations for transient decodes) and run through packed products whose values equal the decoded-F32 product up
to summation order. Checkpoint recipes that only move whole blocks of one
packed format (the value-head regrouping of Qwen3.5 GGUF files) keep the
result packed; other recipes over blocks are unsupported.
A projection that requests GGML block dots (`LinearArithmetic::GgmlBlockDot`,
which Llama Q4_K_M files set) runs the same packed product on unquantized
F32 activations; one that requests `Q8Blocks` reductions is refused with a
typed error.
The gated-delta recurrent scan of hybrid layers runs in one launch per call,
for decode and prefill alike, and returns a new state array each call.
Cold selection admits up to 1,024 keys per head on either supported wavefront
size. Widths from 1,025 through 2,048 require a device reporting 64 lanes.

SafeTensors E4M3 block-FP8 projections (128 x 128 blocks with floating-point
inverse scales, the format of the official FP8 releases of the Qwen3.5 and
Qwen3.8 hybrids) keep the E4M3 bytes and the stored scales on the device.
The composite releases include a vision tower that ROCm processor selection
rejects. Use a [text-only view](../doc/rocm-validation.md#block-fp8) and
disable drafting at load (`DraftingLoadRequest::Disabled`) if the view
retains the MTP layer.

Explicit F32 compute, as requested by Qwen hybrid, preserves unquantized
F32 activations. Other block-FP8 projections round activations per
128-column block and report non-finite inputs at submission completion.
The projection observer sees the same F32 input used in the product.
The kernel decodes and scales each weight, accumulates in F32 and adds
any bias before the output cast. Only the projection can read a block-FP8
weight with its scales. Block-FP8 embedding tables, other block geometries
and exponent (`Ue8m0`) scales return a typed error.

These operators run in one launch, with the values of their composition
from separate operators (bit for bit for finite values where the composition
fixes the order, NaN results staying NaN; products and reductions keep the
summation order their contract leaves open), and otherwise fall back to that composition:

- RMS, layer, L2 and output-gated grouped RMS normalization;
- softplus and the other elementwise activations;
- the concatenation of up to four inputs, and copies of several arrays;
- rotary embedding of queries and keys together;
- decode attention over the cache and the append of keys and values;
- the products of one input row with several projections, grouped by dense
  dtype and packed block format (one launch per eligible group in
  `LinearOperator::forward_shared`); the gate and up projections with
  the gated product (`project_gated_product`); a projection with the
  residual addition in its store (`project_residual` or
  `project_residual_normalized`);
- the gated-delta scan, and the scan from a mixer's projected inputs with
  their normalization, expansion, activations and scaling
  (`projected_gated_delta_scan`);
- a multichannel causal depthwise convolution step with its history
  (`causal_depthwise_convolution`).

Rejected with a typed error (`Unsupported` or an invalid plan) instead of running:
GGUF files with tensors in the IQ types (IQ1_S to IQ4_XS), MXFP4 or NVFP4,
in every loading mode, while the model is planned: the backend reports
neither direct support nor a conversion for such tensors, so planning
rejects the file before any tensor is read. The backend has no kernels for these
formats and would have to decode them to F32, several times their
encoded size, while loading plans parameter memory, residency
reservations and the budgets of the bounded modes from the encoded
bytes, so such a load could be admitted and then fail to hold its
weights. A capacity bound in the shared planning crates that sees the
checkpoint's encoding will lift this refusal.
Also rejected:
speculative decoding (no speculative mechanism is reported; an external draft
model is refused by the factory), image, video and audio inputs (including
the CLI's audio commands), host block refinement (diffusion decoding),
grouped expert operators, load-time quantization of SafeTensors weights, and
tensor, pipeline or expert parallel placement.

## Execution and measurement

The stream orders dependent launches, validation and host copies. When the
runtime requests a greedy result, the device selects the lowest maximizing
index in the admitted part of the last row, comparing F32 values. NaN and
positive infinity fail the sample. Negative infinity excludes a token and
an entirely excluded row fails the sample. A pooled pinned slot holds one
index or error word and remains leased until the copy completes, including
if the consumer drops it early. A request for host sampling reads one score
row as F32. Validation and the submission lease follow the same completion
rules for either result.

For an eligible single-row vocabulary projection the grouped dense or
packed kernel reduces its own rounded outputs, storing only one candidate
per workgroup. A second kernel reduces the candidates to one word. If a
projection needs other arithmetic or the model transforms its scores, the
device can instead reduce the final score row directly.

Single-row projections can share a launch across up to three matrices.
Packed matrices share a launch within each encoding. Matching gate and
up projections can include the gated activation, and a single projection
can include a residual sum. RMS normalization can instead produce both
the residual sum and normalized output, with the sum rounded to its storage
dtype before reduction. Paired rotary encoding accepts independent input
geometries. The ordinary compositions handle incompatible arithmetic,
layouts and shapes. For cached attention, the native implementation chooses
between a single launch per batch of query rows and split work that reuses
key and value loads across query heads.

When performance reporting is enabled, scoped `saferocm` counters cover
text submissions, sampling, token uploads, cache storage, tensor reads and
completion. Implementation names distinguish native paths and fallbacks.
Physical counts reflect host API calls on the submitting thread. See the
[native counter definitions](../saferocm/README.md#profiling) for coverage
and timing limits.

## Reproducibility

The crate's own kernels (matrix-vector products, reductions,
normalization, decode attention, packed products and the tiled GEMM
fallback) sum in orders fixed by shapes, dtypes and formats, so with one
SDK a row's result does not depend on the device or on how many rows
share a launch. The limits:

- Products with more than one row and more than one column run in
  hipBLASLt, whose summation order is not documented and depends on the
  device architecture, the library version and the problem shape,
  including the number of rows. Prompt processing of F32 models runs
  there.
- Rows of different classes sum differently: one-row products and
  one-query attention (decode steps) against many-row products and the
  composed attention (prompt chunks), and packed products of 1 to 8 rows
  against those of more. A position's scores from a prompt chunk are
  therefore not bit-equal to the same position's scores from a decode
  step.
- F16 and BF16 models are the exception: their prompt rows take the
  one-token path's order. Projections of several rows run in `saferocm`'s
  row-tiled kernel, which folds every row as the matrix-vector kernel
  folds it alone, and causal attention of several query rows runs
  `Array::prompt_attention`, which gives every row the decode attention
  kernel's result over its own keys. A position's scores are therefore
  bit-equal under every prompt chunking and as a one-token step. Neither
  kernel uses matrix cores, so these prompts run several times slower
  than through hipBLASLt; decode steps are unchanged.
- A projection of one F32 row with F16 or BF16 weights (a decode step of
  a model with F32 activations and 16-bit weights) reads the stored
  weights in the matrix-vector kernel, with the values of the same
  weights widened to F32 and without a copy of them. Projections of
  several such rows widen the weights per call and run the F32 product
  (hipBLASLt for most shapes), as an F32 model's prompt rows do.
- Block-FP8 projections fold every row in the F32 matrix-vector kernel's
  order at every row count, without hipBLASLt (`saferocm`'s
  `block_fp8_linear`). The order is independent of prompt chunking.
  Other F32 operations in the same model can still depend on row count.
- ROCm text sessions use the 512-token fallback for automatic prefill
  sizing. `PrefillChunkPolicy::Bounded` sets an explicit chunk limit.
  How far a prefix's scores move between chunkings is measured
  per class of model file in
  [ROCm acceptance](../doc/rocm-validation.md#chunk-boundaries).
- `exp`, `tanh`, `log` and `erf` come from the SDK's device math library,
  so results can change with the SDK.

## Limitations

The device parameter budget of the bounded weight modes (host-layerwise,
disk-streamed) and the residency ledger count the parameters' payload
bytes, the bytes loading plans with. The device allocator rounds every
allocation up to a size class (the next power of two up to 1 MiB, then a
multiple of 2 MiB), so the device memory resident weights take can exceed
the budget by that rounding, at most twice the payload for parameters
from 256 bytes to 1 MiB, 512 bytes for smaller ones and less than 2 MiB
per parameter above; `saferocm::MemoryStats` counts the rounded sizes.
Transient F32 decodes of packed GGUF weights are counted in no budget and
no reservation: products of more than 8 input rows (prompt chunks) decode
the weight in row tiles of at most 64 MiB, and operations without a packed
kernel decode the whole matrix (rows x columns x 4 bytes) for one
operation: a weighted sum over a packed vocabulary matrix, generic tensor
operations on a packed parameter, and capture or intervention reading a
packed parameter. Generation does not take the second kind; projections,
tied readouts and embedding lookups stay packed or decode gathered rows
only.

On Radeon AI PRO R9700 cards under Linux 7.3 with both SDKs, a card
stalled for every process on it once the processes on it held more than
8 SDMA copy queues (see `saferocm`'s README, "Concurrent processes");
`HSA_ENABLE_SDMA=0` in every process on the card avoided it, and neither
crate sets it. A host wait that sees no event of its stream complete for
300 seconds (`SAFEROCM_WAIT_TIMEOUT_SECS`) fails the context's stream:
the operation fails with kind `InvalidSession` and the context is fenced,
as after any other failed device work. The stream records a progress
event after every 64th submission, so the bound applies to the device
time of at most 64 consecutive launches, not to a whole forward; a
single launch running longer than the bound is taken for a stall.

hipBLASLt ends the process (it calls `exit(1)`) when one of its device
allocations fails while it creates a handle. Each context creates one
before its first matrix product with more than one row and more than one
column, normally its first prompt chunk. Before that, `saferocm` checks
that the device reports at least 33 MiB free
(`saferocm::HIPBLASLT_HANDLE_BYTES`), after waiting for retiring memory
and trimming its cache, and otherwise fails the product with an
out-of-memory error. Allocations of this process through `saferocm`'s
allocator wait from that check until the handle exists, but the check and
the creation are not atomic: another process on the card, or memory this
process takes outside the allocator, can still take the memory in
between, and the process then ends.

## Validation

The backend is compared with the Candle CPU backend on the same
checkpoint and token sequence; [ROCm acceptance](../doc/rocm-validation.md)
lists the checkpoints, the method, the results with ROCm 10.2.0 and 7.14.0
on two cards, and what is not validated. Greedy tokens equal Candle's on
SmolLM2-135M (BF16, exactly widened F32, Q8_0 and Q4_K_M GGUF),
Qwen3-0.6B (Q4_K_M GGUF) and MiniCPM5-1B, and F32 scores agree within an
absolute `5e-4`. Whole BF16 models do not meet the fixed BF16 limits
against Candle (relative L2 0.02, cosine 0.999), and GGUF scores differ
from Candle's because Candle quantizes the activations of its block
products; the document reports both as such, and the measured BF16 error
next to Candle's own error against the widened F32 model. Within ROCm,
the same prefix scored under different prompt chunkings stays within
`5e-4` for F32 and packed GGUF files, and BF16 files, gated on the
repository's BF16 limits, give bit-identical rows. Target-only speculative
batches (`SpeculativeDraft::Target`), which settle every step through the
verification path, produce Candle's tokens and step observations on four
of these checkpoints.
