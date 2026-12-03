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
to summation order. Tokens are sampled on the host from one score row read per token.
A projection that requests GGML block dots (`LinearArithmetic::GgmlBlockDot`,
which Llama Q4_K_M files set) runs the same packed product on unquantized
F32 activations; one that requests `Q8Blocks` reductions is refused with a
typed error.

Rejected with a typed error (`Unsupported` or an invalid plan) instead of running:
GGUF files with tensors in the IQ types (IQ1_S to IQ4_XS), MXFP4 or NVFP4,
in every loading mode, while the model loads, when such a tensor's source
is validated and before it is read (through the facade the load fails
with kind `Other`, whose source chain holds a failure of kind `Io` with
the refusal's message as text). The backend has no kernels for these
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

## Reproducibility

The crate's own kernels (matrix-vector products, reductions,
normalization, packed products and the tiled GEMM fallback) sum in
orders fixed by shapes, dtypes and formats, so with one SDK a row's
result does not depend on the device or on how many rows
share a launch. The limits:

- Products with more than one row and more than one column run in
  hipBLASLt, whose summation order is not documented and depends on the
  device architecture, the library version and the problem shape,
  including the number of rows. Prompt processing runs there.
- Rows of different classes sum differently: one-row products and
  one-query attention (decode steps) against many-row products and the
  composed attention (prompt chunks), and packed products of 1 to 8 rows
  against those of more. A position's scores from a prompt chunk are
  therefore not bit-equal to the same position's scores from a decode
  step.
- The default prefill chunk (`PrefillChunkPolicy::Automatic`) is chosen
  from the free device and host memory, so prompt results can change
  with the memory available; `PrefillChunkPolicy::Bounded` fixes the
  chunking.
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
