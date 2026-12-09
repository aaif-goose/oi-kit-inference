# saferocm-sys

Raw Rust bindings for the parts of AMD ROCm that `saferocm` builds on: the HIP
runtime, hipRTC and hipBLASLt. Applications should use `saferocm` rather
than this crate.

## Runtime loading

Nothing links against ROCm at build time, so the workspace builds on machines
without ROCm. Each library is opened on first use and stays loaded for the
life of the process:

| Function | Library |
| --- | --- |
| `hip()` | `libamdhip64.so.7` |
| `hiprtc()` | `libhiprtc.so.7` |
| `hipblaslt()` | `libhipblaslt.so.1` |

The loader tries `$ROCM_PATH/lib`, `$ROCM_PATH/lib64`, `$HIP_PATH/lib` and
`$HIP_PATH/lib64`, then the bare soname through the default dynamic-loader
search. hipRTC and hipBLASLt are first looked up in the directory the HIP
runtime was loaded from, so libraries of different ROCm installations are
not mixed when HIP's installation provides them. Every allowlisted symbol is
resolved when the library opens; a candidate that lacks one is skipped and the
search continues. A missing library is `LoadError::NotFound` with each
attempted path and loader message; when every candidate that opened lacked a
symbol, the first is reported as `LoadError::MissingSymbol`. Libraries load
independently.

## Supported releases

The bindings are generated from the ROCm 10.2 (HIP 7.17, hipBLASLt 1.5.0)
headers. The function allowlist is restricted to symbols exported by ROCm 7.14
(HIP 7.14, hipBLASLt 1.4.1) as well, and the generated types for that set are
identical between both releases apart from appended enum values. Constants
that exist only in 10.2 (`hipErrorNotPermitted`, the DMA-buf and RDMA device
attributes, `HIPBLASLT_MATRIX_LAYOUT_OFFSET` and
`HIPBLASLT_MATMUL_DESC_UNIFORM_SUMMATION_ORDER_EXT`) must not be passed to a
7.14 library.

The header's inline `hipGetDeviceProperties` forwards to the exported symbol
`hipGetDevicePropertiesR0600`, which is what the bindings resolve. C enums are
generated as integer constants, so values unknown to the bindings remain
representable.

## Allowlist

`build.rs` holds the explicit allowlist: one function list per library, the
preprocessor constants, and the types those functions name.

## Regenerating

The checked-in bindings live in `src/bindings`. To regenerate them, point
`ROCM_PATH` at a ROCm installation or SDK whose `lib/llvm/lib` contains
libclang and run:

```sh
ROCM_PATH=/path/to/rocm saferocm-sys/scripts/regenerate-bindings.sh
```

The script builds with the `generate-bindings` feature, which runs bindgen
from `build.rs`, and copies the output into `src/bindings`.

## Unsafe code

This crate opts out of the workspace `unsafe_code = "forbid"` lint. The
generated function pointers are unsafe to call; the loader's only unsafe
operations are opening a library and resolving its symbols against the
generated signatures.
