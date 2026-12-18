"""Select the non-MKL PyTorch FP32 spectral operators for audio analysis.

The x86 Linux CPU wheel uses MKL for real FFTs. Quiet-bin phase normalization
and log-mel features are sensitive to FFT summation order. Use the same
PocketFFT revision and SLEEF cosine as the non-MKL CPU build. PyTorch still
constructs the periodic window and performs STFT framing. The publisher
computes the features and codes.
"""

from contextlib import contextmanager
import ctypes
import functools
from pathlib import Path
import subprocess
import sys
import tempfile

import publisher_sources
import torch


@functools.cache
def operators():
    if torch.version.git_version != "d0f2af8b66b20da4baa50644c0cd3f887a2eae2e":
        raise RuntimeError("unexpected PyTorch revision for the spectral reference")
    caps = torch.cpu.get_capabilities()
    if not (caps.get("avx2") and caps.get("fma3")):
        raise RuntimeError("Linux x86-64 spectral reference requires AVX2 and FMA")
    # Compile only for an audio analysis request. Use the verified bytes,
    # never a cached or prebuilt local library.
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "pocketfft_hdronly.h").write_bytes(publisher_sources.verified("pocketfft_hdronly.h"))
        bridge = Path(__file__).resolve().with_suffix(".cpp")
        target = root / "spectral.so"
        subprocess.run(
            [
                "clang++", "-std=c++17", "-shared", "-fPIC", "-O2", "-mavx2", "-mfma",
                "-ffp-contract=on", "-I", str(root), str(bridge),
                "-L", str(Path(torch.__file__).parent / "lib"), "-ltorch_cpu",
                "-o", str(target),
            ],
            cwd=directory,
            check=True,
        )
        lib = ctypes.CDLL(str(target))
    lib.cosine.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.cosine.restype = None
    lib.rfft.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
    lib.rfft.restype = ctypes.c_int
    return lib


def check(value):
    if value.dtype != torch.float32 or value.device.type != "cpu" or not value.is_contiguous():
        raise ValueError("the spectral operator requires contiguous FP32 CPU input")


@contextmanager
def analysis(width):
    """Select CPU kernels only for this publisher request, including in inference mode."""
    lib = operators()
    used_cosine = used_fft = False

    def cosine_(value):
        nonlocal used_cosine
        check(value)
        # ATen makes a length + 1 window and crops the repeated endpoint.
        if value.shape != (width + 1,):
            raise ValueError("unexpected in-place cosine outside the periodic window")
        lib.cosine(value.data_ptr(), value.numel())
        used_cosine = True
        return value

    def rfft(frames, axes, normalization, onesided):
        nonlocal used_fft
        check(frames)
        if (
            axes != [frames.ndim - 1]
            or normalization != 0
            or not onesided
            or not frames.numel()
            or frames.shape[-1] != width
        ):
            raise ValueError("expected one-sided, unnormalized CPU STFT frames")
        result = torch.empty((*frames.shape[:-1], width // 2 + 1), dtype=torch.complex64, device=frames.device)
        if lib.rfft(frames.numel() // width, width, frames.data_ptr(), result.data_ptr()):
            raise RuntimeError("PocketFFT failed to transform the STFT frames")
        used_fft = True
        return result

    # ATen registrations are process-wide. The runner serves one request at
    # a time per interpreter and this scope restores both kernels on exit.
    with torch.library._scoped_library("aten", "IMPL", "CPU") as kernels:
        kernels.impl("cos_", cosine_)
        kernels.impl("_fft_r2c", rfft)
        yield
    if not (used_cosine and used_fft):
        raise RuntimeError("publisher did not execute both CPU spectral primitives")
    print("Publisher CPU STFT uses PyTorch PocketFFT and SLEEF", file=sys.stderr)
