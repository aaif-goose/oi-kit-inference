# Vendored native sources

The four archives below ship in the Cargo package. CMake verifies their SHA-256
digests before extraction and applies the patches in `src/mlx-c/patches` to a
build-tree copy of MLX. The archive digest and patch contents identify that copy.

| Archive | Upstream revision | SHA-256 |
| --- | --- | --- |
| [mlx-v0.32.5.tar.gz](https://codeload.github.com/ml-explore/mlx/tar.gz/cfc675e9e59cb6ee29a647cf8fe87ef844eff879) | `cfc675e9e59cb6ee29a647cf8fe87ef844eff879` | `932473c50f96f776b60cb75914840c3e472c412558c3c9cb95c8c6fe87a93c44` |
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

The patch stack retains persistent completion diagnostics, accepted-work
frontiers, and physical resource ownership through partial submission failure.
CPU scheduling and GPU receipts use these contracts together; a polling error
alone cannot release submitted resources. Fence dependencies retain MLX's
per-update sequence values. CUDA uses native events for GPU-only fences and
tracked signal work for CPU/GPU dependencies. Global CUDA encoders have process
lifetime, and compiled wrappers retain upstream weak cache identities.

CPU cascade sums, BF16 row reductions, softmax exponential arithmetic, and equal-key
partition ordering retain oi-kit-inference's numerical contracts. Metal group-size-16 affine
quantization and mixed-storage GEMM use the pinned operation signatures.

`mlx-cpu-softmax-reduction.patch` adapts the Float32 exponential
from SLEEF `xexpf` at revision `5a1d179df9cf652951b59010a2d2075372d67f68`.
The patch retains the upstream copyright and complete Boost Software License.
Its explicit fused operations make BF16 softmax and sigmoid rounding independent of the
host's scalar/vector exponential implementations.

The same pinned SLEEF exponential polynomial and Boost license are retained in
`oi-kit-inference-backend-mlx/src/backend/nn/exp_f32.metal` for the native FP32 activation
mechanism. CPU sigmoid uses the same exponential through `exp_f32.h` supplied by
the softmax/reduction patch.

The MLX 0.32.5 patch suite passes in CPU-only and Metal-enabled builds.
With metal-cpp 27.0.1, linked arm64 consumers retain deployment targets of
macOS 14.0, iOS 17.0, tvOS 17.0, and visionOS 1.0. The mobile checks use the
27.2 Apple SDKs and inspect the executable's minimum OS load command. Runtime
checks on macOS cover group-size-16 affine QMM and mixed-storage Metal GEMM.
