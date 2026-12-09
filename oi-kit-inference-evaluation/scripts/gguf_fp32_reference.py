"""Read pinned GGUF weights for independent, eager CPU family references."""

import hashlib

import gguf
import numpy as np


def open_pinned_gguf(path, sha256):
    """Verify one published file (or shard) before reading its tensor directory."""
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != sha256:
        raise ValueError(f"{path}: expected SHA-256 {sha256}, got {actual}")
    return gguf.GGUFReader(str(path))


def decode_fp32(tensor):
    """Decode the stored GGML type into a writable FP32 array in NumPy axis order."""
    decoded = gguf.dequantize(tensor.data, tensor.tensor_type)
    shape = tuple(reversed(tensor.shape))
    if decoded.shape != shape:
        raise ValueError(f"{tensor.name}: decoded shape {decoded.shape}, expected {shape}")
    # Plain F32 can be a read-only view into GGUFReader's memory map. Packed
    # types generally already own a writable array after dequantization.
    return np.require(decoded, dtype=np.float32, requirements=["C", "W"])
