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
weight residency) receive that kind, as do callers of the facade's
generation and session API when it happens inside a forward of a text
session; the message says that device memory ran out. Hardware discovery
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
controlled sessions. Tokens are sampled on the host from one score row
read per token.

Rejected with a typed error (`Unsupported` or an invalid plan) instead of running:
GGUF files with block-quantized tensors, in every loading mode, while the
model loads, when such a tensor's source is validated and before it is
read (through the facade the load fails with kind `Other`, whose source
chain holds a failure of kind `Io` with the refusal's message as text).
The backend has no kernels for these formats and would have to decode
them to F32, several times their encoded size, while loading plans
parameter memory, residency reservations and the budgets of the bounded
modes from the encoded bytes, so such a load could be admitted and then
fail to hold its weights.
Also rejected:
speculative decoding (no speculative mechanism is reported; an external draft
model is refused by the factory), image, video and audio inputs (including
the CLI's audio commands), host block refinement (diffusion decoding),
grouped expert operators, load-time quantization of SafeTensors weights, and
tensor, pipeline or expert parallel placement.

## Limitations

The device parameter budget of the bounded weight modes (host-layerwise,
disk-streamed) and the residency ledger count the parameters' payload
bytes, the bytes loading plans with. The device allocator rounds every
allocation up to a size class (the next power of two up to 1 MiB, then a
multiple of 2 MiB), so the device memory resident weights take can exceed
the budget by that rounding, at most twice the payload for parameters
from 256 bytes to 1 MiB, 512 bytes for smaller ones and less than 2 MiB
per parameter above; `saferocm::MemoryStats` counts the rounded sizes.
