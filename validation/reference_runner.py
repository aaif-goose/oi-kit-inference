#!/usr/bin/env python3
"""Run a Transformers reference along an exact oi-kit-inference probe token path."""

import argparse
import json
import os
import pathlib
import platform
import re
import resource
import sys
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence


@dataclass
class PhaseTiming:
    wall_seconds: float
    device_seconds: Optional[float]


@dataclass
class ReferenceRun:
    prefill_logits: object
    decode_logits: object
    greedy_token_ids: List[int]
    prefill_timing: PhaseTiming
    decode_timings: List[PhaseTiming]


def compare_rows(name, actual, ref, vocab_size):
    """Check full-vocabulary prefill and three cached decode rows at default tolerances."""
    import torch

    def rows(trace):
        return torch.cat([trace["prefill.logits"], trace["decode.logits"]]).double()
    a, b = rows(actual), rows(ref)
    if a.shape != b.shape or a.shape != (4, vocab_size) or not torch.isfinite(torch.stack([a, b])).all():
        raise ValueError("invalid logit rows")
    diff = a - b
    rel = diff.norm(dim=-1) / b.norm(dim=-1)
    cosine = torch.nn.functional.cosine_similarity(a, b)
    overlap = [len(set(i) & set(j)) for i, j in zip(a.topk(5).indices.tolist(), b.topk(5).indices.tolist())]
    greedy = actual["output.greedy_token_ids"].long()
    expected = ref["output.greedy_token_ids"]
    if not torch.equal(greedy, a.argmax(-1)) or not torch.equal(expected, b.argmax(-1)):
        raise ValueError("inconsistent greedy token IDs")
    ok = (rel.max() <= 0.02 and cosine.min() >= 0.999 and min(overlap) >= 4
          and torch.equal(greedy, expected))
    print(name, "PASS" if ok else "FAIL", "max absolute", diff.abs().max().item(),
          "max relative L2", rel.max().item(), "min cosine", cosine.min().item(),
          "overlap", overlap, "IDs", greedy.tolist(), "reference", expected.tolist())
    return bool(ok)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=pathlib.Path, required=True)
    parser.add_argument(
        "--model",
        help="Checkpoint directory or Hub repository; defaults to probe model.checkpoint_path",
    )
    parser.add_argument("--revision", help="Immutable Hub commit when --model is a repository")
    parser.add_argument("--expected-model-type", help="Declared model type pinned in the manifest")
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype",
        choices=("auto", "bfloat16", "float16", "float32"),
        default="bfloat16",
    )
    parser.add_argument(
        "--attn-implementation",
        choices=("auto", "eager", "sdpa", "flash_attention_2"),
        default="eager",
    )
    parser.add_argument(
        "--prefill-mode",
        choices=("full", "tokenwise"),
        default="full",
        help="Build the reference cache in one full prefill or one token at a time",
    )
    parser.add_argument(
        "--device-map",
        help="Optional Transformers device_map (for example cuda:0 or auto)",
    )
    parser.add_argument(
        "--max-memory",
        type=pathlib.Path,
        help="JSON file with per-device memory limits for the Transformers device map",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.warmup_runs < 0:
        parser.error("--warmup-runs must be non-negative")
    if args.revision is not None and not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("--revision must be a full lowercase Hub commit SHA")
    if args.max_memory is not None and not args.device_map:
        parser.error("--max-memory requires --device-map")
    if args.model and not pathlib.Path(args.model).exists() and not args.revision:
        parser.error("--revision is required when --model is not a local path")
    return args


def import_runtime():
    try:
        import torch
        import transformers
        from safetensors.torch import save_file
    except ImportError as error:
        raise RuntimeError(
            "missing reference dependency {}; install validation/requirements.txt".format(
                error.name
            )
        ) from error
    return torch, transformers, save_file


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_probe(path: pathlib.Path) -> dict:
    try:
        report = json.loads(path.read_text(), object_pairs_hook=unique_fields)
        input_ids = report["input"]["token_ids"]
        fed_ids = report["output"]["fed_token_ids"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError("invalid checkpoint probe {}: {}".format(path, error)) from error
    for label, values in (("input.token_ids", input_ids), ("output.fed_token_ids", fed_ids)):
        if not isinstance(values, list) or not all(
            type(value) is int and 0 <= value <= 0xFFFFFFFF for value in values
        ):
            raise ValueError("probe {} must be a list of u32 values".format(label))
    if not input_ids:
        raise ValueError("probe input.token_ids must not be empty")
    return report


def dtype_from_name(torch, name: str):
    return {
        "auto": "auto",
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def loader_name(model_type: str) -> str:
    if model_type in ("qwen3_vl", "qwen3_vl_moe", "muse_glimmer", "mistral3"):
        return "AutoModelForImageTextToText"
    return "AutoModelForCausalLM"


def loaded_model_type(declared: str) -> str:
    # The causal loader extracts the text backbone from these outer configs.
    return {
        "qwen3_5": "qwen3_5_text",
        "qwen3_5_moe": "qwen3_5_moe_text",
        "qwen4_exp": "qwen4_exp_text",
    }.get(declared, declared)


def synchronize(torch, device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Timer:
    def __init__(self, torch, device):
        self.torch = torch
        self.device = device
        self.wall_started = None
        self.start_event = None
        self.end_event = None

    def start(self) -> None:
        synchronize(self.torch, self.device)
        if self.device.type == "cuda":
            self.start_event = self.torch.cuda.Event(enable_timing=True)
            self.end_event = self.torch.cuda.Event(enable_timing=True)
            self.start_event.record()
        self.wall_started = time.perf_counter()

    def finish(self) -> PhaseTiming:
        if self.device.type == "cuda":
            self.end_event.record()
            self.end_event.synchronize()
            device_seconds = self.start_event.elapsed_time(self.end_event) / 1000.0
        else:
            device_seconds = None
        synchronize(self.torch, self.device)
        return PhaseTiming(time.perf_counter() - self.wall_started, device_seconds)


def run_sequence(
    torch,
    model,
    device,
    input_ids,
    fed_ids,
    capture: bool,
    prefill_mode: str = "full",
    prefill_kwargs: Optional[dict] = None,
    require_cache_length: bool = False,
    capture_all_prefill: bool = False,
) -> ReferenceRun:
    import transformers

    if capture_all_prefill and (not capture or prefill_mode != "full"):
        raise ValueError("all prefill rows require a captured full-prompt run")
    tokens = torch.tensor([input_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(tokens)
    # A bounded hybrid cache cannot infer absolute positions from its retained
    # sliding history. Reserve the entire probe and advance positions explicitly.
    hybrid = (
        getattr(getattr(model, "generation_config", None), "cache_implementation", None)
        == "hybrid" and hasattr(transformers, "HybridCache")
    )
    past_key_values = None
    if hybrid:
        past_key_values = transformers.HybridCache(
            config=model.config,
            max_batch_size=1,
            # Transformers 4.48's sliding update rotates on the final allocated
            # slot. A spare slot keeps short probes below that storage boundary.
            max_cache_len=len(input_ids) + len(fed_ids) + 1,
            device=device,
            dtype=model.dtype,
        )

    def position_arguments(start, count):
        if not hybrid:
            return {}
        return {"cache_position": torch.arange(start, start + count, device=device)}

    def retained_cache(outputs, previous, consumed):
        cache = getattr(outputs, "past_key_values", None)
        if cache is None:
            cache = getattr(outputs, "cache", None)
        if cache is None and hybrid:
            # HybridCache is allocated by this driver and updated in place.
            cache = previous
        if consumed < len(input_ids) + len(fed_ids) and (
            cache is None or (isinstance(cache, (tuple, list)) and not cache)
        ):
            raise ValueError(f"reference lost its cache after {consumed} tokens")
        if require_cache_length:
            # Generated fixtures use unpadded sequences. A cache object can
            # survive a call that silently restarts from an empty prefix.
            length = (
                cache[0][0].shape[-2] if isinstance(cache, (tuple, list)) else cache.get_seq_length()
            )
            if length != consumed:
                raise ValueError(f"publisher cache covers {length} tokens, expected {consumed}")
        return cache

    timer = Timer(torch, device)
    timer.start()
    if prefill_mode == "full":
        outputs = model(
            input_ids=None if "inputs_embeds" in (prefill_kwargs or {}) else tokens,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
            **position_arguments(0, len(input_ids)),
            **(prefill_kwargs or {}),
        )
        past_key_values = retained_cache(outputs, past_key_values, len(input_ids))
    elif prefill_mode == "tokenwise":
        attention_mask = torch.empty((1, 0), dtype=torch.long, device=device)
        for position, token_id in enumerate(input_ids):
            token = torch.tensor([[token_id]], dtype=torch.long, device=device)
            attention_mask = torch.cat(
                (
                    attention_mask,
                    torch.ones((1, 1), dtype=attention_mask.dtype, device=device),
                ),
                dim=1,
            )
            outputs = model(
                input_ids=token,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
                **position_arguments(position, 1),
            )
            past_key_values = retained_cache(outputs, past_key_values, position + 1)
    else:
        raise ValueError("unsupported prefill mode {!r}".format(prefill_mode))
    prefill_timing = timer.finish()
    if capture_all_prefill:
        if outputs.logits.ndim != 3 or outputs.logits.shape[:2] != (1, len(input_ids)):
            raise ValueError("publisher did not return every prompt position")
        current = outputs.logits[0]
    else:
        current = outputs.logits[:, -1, :]
    vocabulary_size = current.shape[-1]
    greedy_ids = current.argmax(dim=-1).tolist() if capture else []
    prefill_logits = current.float().cpu().contiguous() if capture else None
    decode_rows = []
    decode_timings = []

    for position, token_id in enumerate(fed_ids, start=len(input_ids)):
        token = torch.tensor([[token_id]], dtype=torch.long, device=device)
        attention_mask = torch.cat(
            (attention_mask, torch.ones((1, 1), dtype=attention_mask.dtype, device=device)),
            dim=1,
        )
        timer = Timer(torch, device)
        timer.start()
        outputs = model(
            input_ids=token,
            # Unpadded multimodal decode derives one rotary position from the cache.
            attention_mask=None if prefill_kwargs else attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
            **position_arguments(position, 1),
        )
        decode_timings.append(timer.finish())
        current = outputs.logits[:, -1, :]
        if current.shape[-1] != vocabulary_size:
            raise ValueError("reference vocabulary size changed during cached decode")
        if capture:
            greedy_ids.append(int(current.argmax(dim=-1).item()))
            decode_rows.append(current.float().cpu().contiguous())
        past_key_values = retained_cache(outputs, past_key_values, position + 1)

    if capture:
        decode_logits = (
            torch.cat(decode_rows, dim=0)
            if decode_rows
            else torch.empty((0, vocabulary_size), dtype=torch.float32)
        )
    else:
        decode_logits = None
    return ReferenceRun(
        prefill_logits=prefill_logits,
        decode_logits=decode_logits,
        greedy_token_ids=greedy_ids,
        prefill_timing=prefill_timing,
        decode_timings=decode_timings,
    )


def process_peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def memory_snapshot(torch, device) -> dict:
    snapshot = {"process_peak_rss_bytes": process_peak_rss_bytes()}
    if device.type == "cuda":
        snapshot.update(
            {
                "cuda_allocated_bytes": torch.cuda.memory_allocated(device),
                "cuda_reserved_bytes": torch.cuda.memory_reserved(device),
                "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            }
        )
    return snapshot


def output_paths(prefix: pathlib.Path):
    return prefix.with_suffix(".json"), prefix.with_suffix(".safetensors")


def reference_inputs(args, probe: dict, model: pathlib.Path) -> list[pathlib.Path]:
    inputs = [args.probe]
    if "tensor_file" in probe["output"]:
        inputs.append(args.probe.parent / probe["output"]["tensor_file"])
    if args.max_memory:
        inputs.append(args.max_memory)
    if model.is_dir():
        inputs.extend(model / name for name in (
            "config.json", "generation_config.json", "model.safetensors",
            "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json",
        ))
        for index in model.glob("*.index.json"):
            if index.name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
                shards = json.loads(index.read_text(), object_pairs_hook=unique_fields)["weight_map"]
                inputs.extend(model / name for name in set(shards.values()))
    elif model.is_file():
        inputs.append(model)
    return inputs


def ensure_outputs(json_path: pathlib.Path, tensor_path: pathlib.Path, overwrite: bool,
                   inputs: list[pathlib.Path]) -> None:
    protected = list(inputs)
    for path in (json_path, tensor_path):
        if path.is_symlink() or any(
            path.resolve() == source.resolve()
            or (path.exists() and source.exists() and path.samefile(source))
            for source in protected
        ):
            raise ValueError(f"output aliases an input or another output: {path}")
        if path.exists() and not overwrite:
            raise ValueError("refusing to replace {}; pass --overwrite".format(path))
        protected.append(path)
    for path in (json_path, tensor_path):
        path.parent.mkdir(parents=True, exist_ok=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        probe = read_probe(args.probe)
        model_source = args.model or probe["model"]["checkpoint_path"]
        if not pathlib.Path(model_source).exists() and not args.revision:
            raise ValueError(
                "--revision is required when the reference model is not a local path"
            )
        json_path, tensor_path = output_paths(args.output)
        ensure_outputs(json_path, tensor_path, args.overwrite,
                       reference_inputs(args, probe, pathlib.Path(model_source)))
        torch, transformers, save_file = import_runtime()
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but torch.cuda.is_available() is false")

        # A multimodal checkpoint's nested text model is not its loader type.
        if pathlib.Path(model_source).is_dir():
            model_type = json.loads((pathlib.Path(model_source) / "config.json").read_text(),
                                    object_pairs_hook=unique_fields)["model_type"]
        else:
            model_type = transformers.AutoConfig.from_pretrained(
                model_source, revision=args.revision, local_files_only=args.local_files_only,
                trust_remote_code=args.trust_remote_code,
            ).model_type
        if not isinstance(model_type, str) or not model_type:
            raise ValueError("the reference configuration lacks a model type")
        if args.expected_model_type and (
            model_type != args.expected_model_type
            or probe["model"]["declared_model_type"] != args.expected_model_type
        ):
            raise ValueError("probe or reference model type differs from the manifest")

        load_kwargs = {
            "trust_remote_code": args.trust_remote_code,
            "local_files_only": args.local_files_only,
            "torch_dtype": dtype_from_name(torch, args.dtype),
            "low_cpu_mem_usage": True,
        }
        if args.revision:
            load_kwargs["revision"] = args.revision
        if args.attn_implementation != "auto":
            load_kwargs["attn_implementation"] = args.attn_implementation
        if args.device_map:
            load_kwargs["device_map"] = args.device_map
        limits = None
        if args.max_memory is not None:
            limits = json.loads(args.max_memory.read_text())
            if not isinstance(limits, dict) or not limits:
                raise ValueError("--max-memory requires a nonempty JSON object")
            load_kwargs["max_memory"] = {
                int(device) if device.isdecimal() else device: limit
                for device, limit in limits.items()
            }

        load_started = time.perf_counter()
        model_loader = getattr(transformers, loader_name(model_type))
        model = model_loader.from_pretrained(model_source, **load_kwargs)
        if model.config.model_type != loaded_model_type(model_type):
            raise ValueError("loaded model type differs from the reference configuration")
        model.eval()
        if not args.device_map:
            model.to(device)
        synchronize(torch, device)
        load_wall_seconds = time.perf_counter() - load_started
        after_load_memory = memory_snapshot(torch, device)
        input_ids = probe["input"]["token_ids"]
        fed_ids = probe["output"]["fed_token_ids"]

        with torch.inference_mode():
            warmup_started = time.perf_counter()
            for _ in range(args.warmup_runs):
                run_sequence(
                    torch,
                    model,
                    device,
                    input_ids,
                    fed_ids,
                    capture=False,
                    prefill_mode=args.prefill_mode,
                )
            warmup_wall_seconds = time.perf_counter() - warmup_started
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            before_run_memory = memory_snapshot(torch, device)
            result = run_sequence(
                torch,
                model,
                device,
                input_ids,
                fed_ids,
                capture=True,
                prefill_mode=args.prefill_mode,
            )
            after_run_memory = memory_snapshot(torch, device)

        tensors = {
            "input.token_ids": torch.tensor(input_ids, dtype=torch.int64),
            "output.fed_token_ids": torch.tensor(fed_ids, dtype=torch.int64),
            "output.greedy_token_ids": torch.tensor(
                result.greedy_token_ids, dtype=torch.int64
            ),
            "prefill.logits": result.prefill_logits,
            "decode.logits": result.decode_logits,
        }
        save_file(
            tensors,
            str(tensor_path),
            metadata={
                "schema_version": "1",
                "implementation": "transformers",
                "source_probe": str(args.probe),
            },
        )
        prefill_device = result.prefill_timing.device_seconds
        decode_device = [timing.device_seconds for timing in result.decode_timings]
        decode_device_total = (
            sum(value for value in decode_device if value is not None)
            if all(value is not None for value in decode_device)
            else None
        )
        report = {
            "schema_version": 1,
            "kind": "transformers_checkpoint_reference",
            "source_probe": str(args.probe),
            "model": {
                "checkpoint_path": str(model_source),
                "revision": args.revision,
                "declared_model_type": model_type,
                "model_type": model.config.model_type,
                "class": type(model).__name__,
                "auto_model_class": model_loader.__name__,
            },
            "runtime": {
                "python_version": platform.python_version(),
                "torch_version": torch.__version__,
                "transformers_version": transformers.__version__,
                "device": str(device),
                "dtype": args.dtype,
                "loaded_dtype": str(model.dtype).removeprefix("torch."),
                "attn_implementation": args.attn_implementation,
                "prefill_mode": args.prefill_mode,
                "device_map": args.device_map,
                "max_memory": limits,
                "cuda_version": torch.version.cuda,
                "cuda_device_name": (
                    torch.cuda.get_device_name(device) if device.type == "cuda" else None
                ),
                "cuda_capability": (
                    list(torch.cuda.get_device_capability(device))
                    if device.type == "cuda"
                    else None
                ),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "trust_remote_code": args.trust_remote_code,
            },
            "input": {
                "token_ids": input_ids,
                "token_count": len(input_ids),
            },
            "output": {
                "tensor_file": tensor_path.name,
                "fed_token_ids": fed_ids,
                "greedy_token_ids": result.greedy_token_ids,
            },
            "timings": {
                "load_wall_seconds": load_wall_seconds,
                "warmup_runs": args.warmup_runs,
                "warmup_wall_seconds": warmup_wall_seconds,
                "prefill_wall_seconds": result.prefill_timing.wall_seconds,
                "prefill_device_seconds": prefill_device,
                "decode_wall_seconds": [
                    timing.wall_seconds for timing in result.decode_timings
                ],
                "decode_device_seconds": decode_device,
                "decode_total_wall_seconds": sum(
                    timing.wall_seconds for timing in result.decode_timings
                ),
                "decode_total_device_seconds": decode_device_total,
            },
            "memory": {
                "after_load": after_load_memory,
                "before_measured_run": before_run_memory,
                "after_measured_run": after_run_memory,
            },
        }
        json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    except (KeyError, RuntimeError, ValueError, OSError) as error:
        print("error: {}".format(error), file=sys.stderr)
        return 2
    print("json={}".format(json_path))
    print("safetensors={}".format(tensor_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
