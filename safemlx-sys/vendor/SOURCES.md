# Vendored native sources

The four archives below ship in the Cargo package. CMake verifies their SHA-256
digests before extraction and applies the patches in `src/mlx-c/patches` to a
build-tree copy of each patched dependency. The archive digest and patch contents identify each copy.

| Archive | Upstream revision | SHA-256 |
| --- | --- | --- |
| [mlx-v0.33.0.tar.gz](https://codeload.github.com/ml-explore/mlx/tar.gz/e3bfb83227c593f289824ee011d1e13e1f44ceb7) | `e3bfb83227c593f289824ee011d1e13e1f44ceb7` | `10301139e108dc304c8b7af7bf047608abbba7c52cd0fd49e42d1ae97e5c9c8d` |
| [fmt-12.2.1.tar.gz](https://codeload.github.com/fmtlib/fmt/tar.gz/208219daff58f2a7438f6931cc2ddc358acf33ef) | `208219daff58f2a7438f6931cc2ddc358acf33ef` | `c1106d5352f722a9ed1a822ec64d8ac6513db865bd218cb5e89a6a560c35a3b6` |
| [json-v3.12.0.tar.xz](https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz) | `55f93686c01528224f448c19128836e7df245f72` | `42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa` |
| [metal-cpp-27.0.1.tar.gz](https://codeload.github.com/apple/metal-cpp/tar.gz/8cdde68ae36a636c84cbb48ebcbc8f3b60251ea0) | `8cdde68ae36a636c84cbb48ebcbc8f3b60251ea0` | `c2f3d57088cef7264feb68c9fc552ce46e269979360db9877b16e251af368a08` |

The checked-in MLX C wrapper under `src/mlx-c` is based on
[v0.8.0, commit a26f2d584a14ec619ae8db9a09be03becd47598a](https://github.com/ml-explore/mlx-c/tree/a26f2d584a14ec619ae8db9a09be03becd47598a)
and includes the safe wrapper's native extensions.

Optional native patch tests fetch doctest. Windows builds can fetch dlfcn-win32
and OpenBLAS. CUDA builds can fetch CCCL, NVTX, cuDNN frontend and CUTLASS.
The C wrapper's CMakeLists.txt declares the archive URL and SHA-256 for each of
these inputs before configuring MLX.

Each archive retains its upstream license and attribution files.

The fmt patch backports the missing bitwise complement for its fallback 128-bit
integer. NVCC uses this type when compiling long-double hexadecimal formatting
on Linux. [Upstream fmt fix](https://github.com/fmtlib/fmt/commit/588b3a0f8f6a8bcf2a959cae882d5b2703e86737)

## MLX patch inventory

Each name below identifies a file under `src/mlx-c/patches` with the prefix
`mlx-` and suffix `.patch`. The middle column describes the pinned MLX 0.33.0
source before patching.

| Patch | Upstream behavior | Workspace requirement |
| --- | --- | --- |
| `apple-mobile-platforms` | Metal configuration and runtime availability checks cover only part of the Apple platform matrix. MLX also supplies a hash that metal-cpp 27.0.1 defines. | Compile shaders with the target SDK and deployment floor, guard newer GPU APIs on tvOS and visionOS, and use the header's hash. |
| `blas-header-discovery` | The non-Accelerate CPU build searches for CBLAS and LAPACKE headers without covering nested provider layouts. | Resolve the headers from provider metadata, nested paths or explicit overrides. |
| `cuda-jit-include-dirs` | NVRTC's header search assumes a toolkit layout or a known CCCL installation. | Find the toolkit and CCCL headers when a Cargo binary is run outside the MLX build tree. |
| `cuda-jit-cutlass-include` | The JIT searches for CUTLASS in the installation layout. | Locate the headers in build trees and alongside installed executables. |
| `cuda-jit-cache` | Custom kernels include a device signature, but the disk cache has no driver-specific namespace for all modules. | Separate cached binaries by GPU architecture, MLX, NVRTC and driver version and report CUDA load errors. |
| `cuda-affine-group16` | CUDA affine dispatch omits groups of 16. | Support group-of-16 matrix-vector products and dequantization. |
| `cuda-qmm-jit-packed-offset` | Sub-byte weight offsets use a CUDA standard library expression in the JIT source. | Compute the packed byte offset with a compile-time bit width. |
| `cuda-qmm-jit-shared-memory` | The JIT launches quantized matmul with the default dynamic shared memory limit. | Opt in to larger allocations for wide scale groups before the first batch. |
| `embedded-metallib` | Metal loads its default library from a file. | Load the compressed library shipped inside a Rust executable without a separate resource file. |
| `prefix-append-exports` | The strided CPU copy overload and tracing stack lack DLL exports. | Allow mlx-c prefix append and graph replay to call them across the Windows shared-library boundary. |
| `completion-events` | Asynchronous evaluation does not return the completion handle consumed by safemlx. | Poll or wait for submitted work, order a consumer stream after it and preserve failures. |
| `timing-events` | Evaluation does not return paired stream timing markers with its completion. | Obtain CPU or accelerator elapsed time for one asynchronous evaluation. |
| `timing-summary` | A completion has no interval summary. | Report duration sum, union, span, valid intervals and missing timestamps for submitted work. |
| `cpu-submission-progress` | Scheduler task accounting does not expose a recoverable boundary for accepted CPU work. | Drain accepted work and retain its failure when CPU submission stops partway through. |
| `gpu-submission-progress` | GPU encoders do not issue persistent records of accepted work and its resources. | Keep fences, callbacks and native resources alive through partial submission and recovery. |
| `submission-recovery` | An exception during graph submission does not return ownership of the work already accepted by each stream. | Recover its completion boundaries and retain physical allocations until release is safe. |
| `encoding-continuation` | A command-buffer threshold can split a replay primitive from its producer on the same evaluation tape. | Defer the commit across a bounded same-stream interval when memory pressure and fences permit. |
| `variable-all-to-all` | The distributed interface lacks all-to-all with independent peer counts. | Exchange variable-size expert-routing payloads using the selected group and stream. |
| `host-transfer-buffer` | MLX has no public host-transfer buffer with paired storage and completion publication. | Retain transfer storage across CPU/GPU copies and move the handle without throwing after submission. |
| `device-storage-placement` | An ordinary allocation or copy does not establish residency on a requested CUDA device. | Verify physical placement and materialize device-local storage when required. |
| `cache-limit-query` | Setting the cache limit returns its previous value, without identifying who selected it. | Query the effective limit and distinguish an explicit limit from a managed or preserved default. |
| `metal-exact-buffer` | The allocator can round a request or reuse a larger Metal buffer. | Allocate an exact buffer length for capacity-sensitive array storage. |
| `metal-buffer-zero-status` | Allocation does not report whether returned bytes are already zero. | Skip redundant clearing of fresh Metal buffers while clearing reused storage. |
| `prepared-kernel-output` | A custom Metal primitive allocates outputs inside its evaluator. | Encode a kernel into the output storage reserved by graph replay. |
| `metal-shared-program` | Generated source is cached, but each lazy custom primitive stores its own string. | Share immutable program source across repeated graph nodes. |
| `metal-kernel-selection-trace` | Pipeline lookup does not emit the selected kernel name. | The projection baseline checks the kernels used by mixed-storage GEMM, including cache hits. |
| `metal-mixed-storage-gemm` | Wide GEMV reads both operands as the output type. Steel GEMM assumes one input type. | Use Steel for SIMD FP32 matmul with both narrow and preconverted weights. Read FP16 or BF16 weights directly with the same reduction order and split-K workspace. |
| `metal-affine-projection` | Short affine projections can split the reduction across thread groups. | Keep up to 128 FP32 input features in one accumulator. |
| `metal-aligned-projection` | Steel accumulates a partial tile before complete tiles. | Use aligned 16-feature tiles for FP32 projections with a 16-feature tail. |
| `affine-group16` | CPU quantized matmul dispatch and the compiled Metal affine kernels cover groups of 32, 64 and 128. | Execute the group-of-16 affine blocks used for GGUF Q2_K, Q3_K and Q6_K. |
| `cpu-bf16-row-reduction` | BF16 matmul delegates its reduction order to the GEMM implementation. | Accumulate in FP32 with a fixed row reduction for reference parity across prompt lengths. |
| `cpu-strided-gemm` | Matmul copies padded matrices even though the underlying kernel accepts their leading dimensions. | Pass compatible padded row and column views to GEMM directly. |
| `cpu-openblas-projection` | The two halves of an x86 OpenBLAS SGEMM tile can accumulate identical dot products in different orders. | Use eight-row blocks for eligible small FP32 projections. |
| `cpu-cascade-sum` | FP32 row sums, mean and reciprocal square root use different arithmetic from the reference path. | Preserve row-reduction and normalization rounding. |
| `cpu-softmax-reduction` | Softmax and sigmoid depend on host exponential and reduction implementations. | Preserve the FP32 arithmetic used for reduced-precision output. |
| `cpu-argpartition-equal-keys` | Selection breaks equal keys by original index and leaves the lower partition unordered. | Preserve the reference tie and lower-partition behavior used for routing. |
| `cpu-axis-indexing` | Gather and scatter instantiate iterator setup separately for element and index type combinations. | Share setup to reduce native code size while keeping the typed inner loops. |

`mlx-cpu-softmax-reduction.patch` adapts the Float32 exponential
from SLEEF `xexpf` at revision `5a1d179df9cf652951b59010a2d2075372d67f68`.
The patch retains the upstream copyright and complete Boost Software License.
Its explicit fused operations make BF16 softmax and sigmoid rounding independent of the
host's scalar/vector exponential implementations.

The same pinned SLEEF exponential polynomial and Boost license are retained in
`oi-kit-inference-backend-mlx/src/backend/nn/exp_f32.metal` for the native FP32 activation
mechanism. CPU sigmoid uses the same exponential through `exp_f32.h` supplied by
the softmax/reduction patch.

The native patch suite exercises CPU-only and Metal-enabled builds.
The arm64 deployment targets are macOS 14.0, iOS 17.0, tvOS 17.0, and
visionOS 1.0. Mobile checks inspect the executable's minimum OS load command.
Runtime checks on macOS cover group-size-16 affine QMM and mixed-storage
Metal GEMM.
