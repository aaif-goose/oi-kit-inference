"""Decode a pinned VoiceChat release into canonical dense weights for NeMo."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np


MANIFEST = Path(__file__).resolve().parents[1] / "fixtures/voicechat/sources.json"
DTYPES = {"F32": "<f4", "I64": "<i8", "F16": "<f2", "BF16": "<u2", "U32": "<u4"}


def safetensors(path):
    with path.open("rb") as source:
        size = struct.unpack("<Q", source.read(8))[0]
        if size > 1 << 20:
            raise ValueError(f"{path}: unexpected VoiceChat header size")
        header = json.loads(source.read(size))
    return {
        name: (path, entry["dtype"], tuple(entry["shape"]), size + 8 + entry["data_offsets"][0])
        for name, entry in header.items() if name != "__metadata__"
    }


def mapped(record):
    path, dtype, shape, offset = record
    return np.memmap(path, dtype=DTYPES[dtype], mode="r", offset=offset, shape=shape)


def floats(array, dtype):
    if dtype == "BF16":
        return (np.asarray(array, dtype=np.uint32) << 16).view(np.float32)
    return np.asarray(array, dtype=np.float32)


def verified(path, digest):
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"{path}: expected SHA-256 {digest}, found {actual}")
    return path


def affine_writer(key, shape, records):
    record = records[key]
    prefix = key.removesuffix("weight")
    scales, biases = (records[prefix + suffix] for suffix in ("scales", "biases"))
    rows, width = shape
    packed_width = record[2][-1]
    bits, remainder = divmod(32 * packed_width, width)
    if (remainder or bits not in (4, 8) or width % 64 or record[2] != (rows, packed_width)
            or scales[2] != (rows, width // 64) or biases[2] != scales[2]
            or scales[1] not in ("F32", "F16", "BF16") or biases[1] != scales[1]):
        raise ValueError(f"{key}: invalid released affine geometry")

    def write(output):
        words, scale, bias = (mapped(item) for item in (record, scales, biases))
        shifts = np.arange(0, 32, bits, dtype=np.uint32)
        for start in range(0, rows, 1024):
            chunk = slice(start, start + 1024)
            codes = (words[chunk, :, None] >> shifts) & ((1 << bits) - 1)
            values = codes.reshape(-1, width // 64, 64).astype(np.float32)
            values *= floats(scale[chunk], scales[1])[..., None]
            values += floats(bias[chunk], biases[1])[..., None]
            values.astype("<f4", copy=False).tofile(output)

    return write


def packed_tensors(root, pin, official):
    records = {}
    for filename, digest in pin["files_sha256"].items():
        if not filename.endswith(".safetensors"):
            continue
        shard = safetensors(verified(root / filename, digest))
        if records.keys() & shard.keys():
            raise ValueError(f"{filename}: duplicate tensor identities")
        records.update(shard)
    companions = {
        key.removesuffix("weight") + suffix
        for key, record in records.items() if record[1] == "U32" and key in official
        for suffix in ("scales", "biases")
    }
    if records.keys() != official.keys() | companions:
        raise ValueError("packed checkpoint tensors and companion identities do not match NeMo")
    tensors = {}
    for key, (_, dtype, shape, _) in official.items():
        record = records[key]
        if record[1] == "U32":
            if dtype != "F32" or not key.endswith(".weight"):
                raise ValueError(f"{key}: unexpected packed tensor")
            tensors[key] = (dtype, shape, affine_writer(key, shape, records))
        elif record[2] == shape and (record[1] == dtype or dtype == "F32" and record[1] == "BF16"):
            def write(output, record=record, dtype=dtype):
                source = mapped(record)
                if record[1] == dtype:
                    source.tofile(output)
                else:
                    for part in np.array_split(source.reshape(-1), max(1, source.size // (1 << 20))):
                        floats(part, record[1]).astype("<f4", copy=False).tofile(output)
            tensors[key] = (dtype, shape, write)
        else:
            raise ValueError(f"{key}: released scalar type or shape differs from NeMo")
    return tensors


def gguf_tensors(root, pin, official):
    from gguf_fp32_reference import decode_fp32, open_pinned_gguf

    filename, digest = next(iter(pin["files_sha256"].items()))
    reader = open_pinned_gguf(root / filename, digest)
    records = {tensor.name: tensor for tensor in reader.tensors}
    if records.keys() != official.keys() or len(records) != len(reader.tensors):
        raise ValueError("complete GGUF and NeMo tensor identities differ")
    tensors = {}
    for key, (_, dtype, shape, _) in official.items():
        tensor = records[key]
        source_shape = tuple(reversed(tensor.shape))
        if source_shape != shape and not (key.endswith(".pad_tensor") and source_shape == (1,)
                                          and shape == ()):
            raise ValueError(f"{key}: GGUF shape {source_shape} differs from NeMo shape {shape}")
        if (tensor.tensor_type.name == "I64") != (dtype == "I64"):
            raise ValueError(f"{key}: integer tensor type differs from NeMo")

        def write(output, tensor=tensor, dtype=dtype):
            values = tensor.data if dtype == "I64" else decode_fp32(tensor)
            np.asarray(values, dtype=DTYPES[dtype]).tofile(output)

        tensors[key] = (dtype, shape, write)
    return tensors


def split_gguf_tensors(root, pin, official):
    from gguf_fp32_reference import decode_fp32, open_pinned_gguf
    import voicechat_split_gguf as split

    mappers = {
        "perception": split.perception,
        "function_head": split.function_head,
        "backbone": split.backbone,
        "tts": split.tts,
    }
    tensors = {}
    source_tables = set()
    for role, filename in pin["roles"].items():
        reader = open_pinned_gguf(root / filename, pin["files_sha256"][filename])
        for tensor in reader.tensors:
            if role == "tts" and tensor.name in split.SUBWORD_TABLES:
                # NeMo derives these tables from the pinned tokenizer.
                source_tables.add(tensor.name)
                continue
            key, transform = mappers[role](tensor.name)
            if key in tensors or key not in official:
                raise ValueError(f"{filename}: unknown or duplicate NeMo destination {key}")
            _, dtype, shape, _ = official[key]
            source_shape = tuple(reversed(tensor.shape))
            if math.prod(source_shape) != math.prod(shape):
                raise ValueError(f"{tensor.name}: {source_shape} cannot occupy {key} {shape}")
            if (tensor.tensor_type.name == "I32") != (dtype == "I64"):
                raise ValueError(f"{tensor.name}: integer tensor type differs from {key}")

            def write(output, tensor=tensor, dtype=dtype, transform=transform):
                values = tensor.data if dtype == "I64" else decode_fp32(tensor)
                if transform == "log-negative":
                    if not np.all(np.isfinite(values) & (values < 0)):
                        raise ValueError(f"{tensor.name}: SSM decay must be finite and negative")
                    values = np.log(-values)
                elif transform == "unit-offset":
                    values = values - np.float32(1)
                np.asarray(values, dtype=DTYPES[dtype]).tofile(output)

            tensors[key] = (dtype, shape, write)
    if source_tables != split.SUBWORD_TABLES:
        raise ValueError("the split TTS checkpoint is missing derived character tables")
    companion = {key for key in official if split.from_dense_companion(key)}
    if tensors.keys() != official.keys() - companion:
        raise ValueError("split GGUF destinations differ from NeMo's published companion boundary")
    for key in sorted(companion):
        record = official[key]

        def copy(output, record=record):
            mapped(record).tofile(output)

        tensors[key] = (record[1], record[2], copy)
    return tensors


def write_safetensors(path, tensors):
    layout = {}
    offset = 0
    for name, (dtype, shape, _) in tensors.items():
        end = offset + math.prod(shape) * np.dtype(DTYPES[dtype]).itemsize
        layout[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, end])
        offset = end
    header = json.dumps(layout, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    with path.open("xb") as output:
        output.write(struct.pack("<Q", len(header)))
        output.write(header)
        for name, (_, _, write) in tensors.items():
            write(output)
            if output.tell() != len(header) + 8 + layout[name]["data_offsets"][1]:
                raise ValueError(f"{name}: wrote an incorrect dense tensor size")


def main():
    manifest = json.loads(MANIFEST.read_text())
    layouts = manifest["dense_reference_layouts"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--layout", choices=layouts, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    official_pin = manifest["streaming_reference"]["checkpoint"]["files_sha256"]
    official = safetensors(verified(args.official / "model.safetensors", official_pin["model.safetensors"]))
    layout = layouts[args.layout]
    pin = manifest[layout] if isinstance(layout, str) else layout
    if args.layout.startswith("affine"):
        load = packed_tensors
    elif args.layout == "gguf-split-q4-0":
        load = split_gguf_tensors
    else:
        load = gguf_tensors
    write_safetensors(args.output, load(args.source, pin, official))


if __name__ == "__main__":
    main()
