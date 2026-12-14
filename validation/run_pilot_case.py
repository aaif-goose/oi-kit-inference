#!/usr/bin/env python3
"""Run one pinned CUDA checkpoint pilot and persist phase-by-phase evidence."""

import argparse
import hashlib
import json
import math
import os
import pathlib
import platform
import re
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from typing import Optional, Sequence

if __package__:
    from .reference_runner import loaded_model_type, loader_name, unique_fields
else:
    from reference_runner import loaded_model_type, loader_name, unique_fields

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--run-id", help="identifier echoed in the summary for the calling matrix")
    parser.add_argument("--prompt-id", default="short_ascii")
    parser.add_argument(
        "--manifest", type=pathlib.Path, default=SCRIPT_DIR / "models.yaml"
    )
    parser.add_argument("--output-root", type=pathlib.Path, required=True)
    parser.add_argument(
        "--model-root", type=pathlib.Path, default=pathlib.Path("/tmp/oi-kit-inference-models")
    )
    parser.add_argument("--performance-prompt-tokens", type=int, default=128)
    parser.add_argument("--performance-decode-steps", type=int, default=128)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--refresh-model", action="store_true")
    parser.add_argument("--skip-performance", action="store_true")
    args = parser.parse_args(argv)
    if args.performance_prompt_tokens <= 0:
        parser.error("--performance-prompt-tokens must be positive")
    if args.performance_decode_steps <= 0:
        parser.error("--performance-decode-steps must be positive")
    return args


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_case(path: pathlib.Path, case_id: str) -> tuple[dict, dict]:
    import yaml

    manifest = yaml.safe_load(path.read_text())
    matches = [case for case in manifest.get("cases", ()) if case.get("id") == case_id]
    if len(matches) != 1:
        raise ValueError("case {!r} must resolve exactly once".format(case_id))
    case = matches[0]
    if case.get("status") != "enabled":
        raise ValueError("case {!r} is not enabled".format(case_id))
    if not re.fullmatch(r"[0-9a-f]{40}", case["model"]["revision"]):
        raise ValueError("pilot checkpoint revision must be a full lowercase Hub commit SHA")
    return manifest, case


def text_profile(manifest: dict, case: dict, performance: bool) -> dict:
    if (case["reference"]["implementation"] != "transformers"
            or "text_correctness" not in case["inputs"]
            or (performance and "text_performance" not in case["inputs"])):
        raise ValueError(f"{case['id']} needs a dedicated reference or modality driver")
    if case.get("depends_on"):
        raise ValueError(f"{case['id']} needs its target and an assistant validation driver")
    profile = manifest["correctness_profiles"][case["correctness_profile"]]
    steps = profile.get("teacher_forced_decode_steps")
    if type(steps) is not int or steps <= 0:
        raise ValueError("the text pilot requires a positive decode step count")
    if profile["reference_dtype"] not in ("bf16", "checkpoint_native"):
        raise ValueError("unsupported text pilot reference dtype")
    if case["reference"].get("prefill_mode", "full") not in ("full", "tokenwise"):
        raise ValueError("unsupported reference prefill mode")
    for key in ("relative_l2_max", "cosine_similarity_min", "top_k", "top_k_overlap_min",
                "require_unambiguous_argmax_match"):
        if key not in profile:
            raise ValueError(f"missing text comparison setting {key}")
    return profile


def repeat_token_ids(token_ids: Sequence[int], count: int) -> list[int]:
    if not token_ids:
        raise ValueError("cannot construct a performance prompt from zero token IDs")
    return (list(token_ids) * math.ceil(count / len(token_ids)))[:count]


def select_prompt(manifest: dict, prompt_id: str) -> dict:
    prompts = manifest["input_sets"]["text_correctness"]["prompts"]
    matches = [prompt for prompt in prompts if prompt.get("id") == prompt_id]
    if len(matches) != 1:
        raise ValueError("prompt {!r} must resolve exactly once".format(prompt_id))
    prompt = matches[0]
    text = prompt.get("text")
    repeat = prompt.get("repeat", 1)
    if not isinstance(text, str) or not text:
        raise ValueError("prompt {!r} must have non-empty text".format(prompt_id))
    if not isinstance(repeat, int) or repeat <= 0:
        raise ValueError("prompt {!r} repeat must be positive".format(prompt_id))
    return {"id": prompt_id, "text": text * repeat, "repeat": repeat}


def write_json(path: pathlib.Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def command_display(command: Sequence[str]) -> str:
    return " ".join(command)


def run_command(
    command: Sequence[str], phase: dict, log_path: pathlib.Path, allowed=(0,)
) -> int:
    phase.update(
        {
            "status": "running",
            "started_at": utc_now(),
            "command": command_display(command),
            "log": str(log_path),
        }
    )
    started = time.perf_counter()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        process = subprocess.Popen(
            list(command),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
        return_code = process.wait()
    phase.update(
        {
            "finished_at": utc_now(),
            "wall_seconds": time.perf_counter() - started,
            "return_code": return_code,
            "status": "passed" if return_code in allowed else "failed",
        }
    )
    if return_code not in allowed:
        raise subprocess.CalledProcessError(return_code, command)
    return return_code


def gpu_inventory() -> list[dict]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,uuid,compute_cap,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ]
    output = subprocess.check_output(command, text=True)
    fields = ("index", "name", "uuid", "compute_capability", "memory_mib", "driver")
    return [
        dict(zip(fields, (part.strip() for part in line.split(","))))
        for line in output.splitlines()
        if line.strip()
    ]


SNAPSHOT_FILES = ["*.json", "*.jinja", "*.model", "*.py", "*.safetensors", "*.tiktoken", "*.txt"]
SNAPSHOT_EXCLUDES = ["original/**"]


def snapshot_manifest(model: dict, token: str | None) -> dict:
    from huggingface_hub import HfApi
    from huggingface_hub.utils import filter_repo_objects

    info = HfApi().model_info(model["repo"], revision=model["revision"],
                              files_metadata=True, token=token)
    if info.sha != model["revision"] or not info.siblings:
        raise ValueError("Hub did not return the pinned checkpoint inventory")
    files = {}
    for entry in filter_repo_objects(info.siblings, allow_patterns=SNAPSHOT_FILES,
                                     ignore_patterns=SNAPSHOT_EXCLUDES, key=lambda f: f.rfilename):
        files[entry.rfilename] = {
            "size": entry.size,
            "digest": entry.lfs.sha256 if entry.lfs else entry.blob_id,
        }
    return {"repo": model["repo"], "revision": info.sha, "files": files}


def verify_snapshot(directory: pathlib.Path, model: dict, manifest: dict) -> None:
    if manifest["repo"] != model["repo"] or manifest["revision"] != model["revision"]:
        raise ValueError("cached inventory belongs to a different checkpoint")
    files = manifest["files"]
    found = set()
    for path in directory.rglob("*"):
        relative = path.relative_to(directory)
        if path.is_symlink():
            raise ValueError(f"linked checkpoint member {relative}")
        if path.is_dir() or relative.parts[:2] == (".cache", "huggingface"):
            continue
        if not path.is_file():
            raise ValueError(f"invalid checkpoint member {relative}")
        found.add(relative.as_posix())
    if "config.json" not in found or found != set(files):
        raise ValueError("checkpoint files differ from the pinned inventory")
    weight_bytes = sum(files[name]["size"] for name in found
                       if "/" not in name and name.startswith("model") and name.endswith(".safetensors"))
    if not weight_bytes or weight_bytes != model["expected_weight_bytes"]:
        raise ValueError("checkpoint weight bytes differ from the pilot manifest")
    for name in sorted(found):
        path = directory / name
        size = path.stat().st_size
        expected = files[name]["digest"]
        if size != files[name]["size"] or not expected:
            raise ValueError(f"missing digest or incorrect size for {name}")
        # Large files have raw SHA-256 digests. Ordinary Git blobs include
        # their object header in the SHA-1 object ID.
        digest = hashlib.sha256() if len(expected) == 64 else hashlib.sha1(f"blob {size}\0".encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"checkpoint digest mismatch for {name}")


def download_checkpoint(case: dict, model_dir: pathlib.Path, *, refresh: bool = False) -> str:
    from huggingface_hub import snapshot_download

    model = case["model"]
    token = os.environ.get("HF_TOKEN")
    model_dir.parent.mkdir(parents=True, exist_ok=True)
    receipt = model_dir.with_name(model_dir.name + ".inventory.json")
    if model_dir.is_symlink() or receipt.is_symlink():
        raise ValueError("checkpoint directory and inventory must not be links")
    if model_dir.exists() and not model_dir.is_dir():
        raise ValueError(f"checkpoint cache is not a directory: {model_dir}")
    if not refresh and model_dir.is_dir() and any(model_dir.iterdir()):
        # An existing directory alone is not evidence of a complete Hub snapshot.
        manifest = read_report(receipt) if receipt.exists() else snapshot_manifest(model, token)
        verify_snapshot(model_dir, model, manifest)
        if not receipt.exists():
            write_json(receipt, manifest)
        return str(model_dir)

    manifest = snapshot_manifest(model, token)
    with tempfile.TemporaryDirectory(dir=model_dir.parent) as temp:
        staging = pathlib.Path(temp) / "snapshot"
        snapshot_download(repo_id=model["repo"], revision=model["revision"], local_dir=staging,
                          allow_patterns=SNAPSHOT_FILES, ignore_patterns=SNAPSHOT_EXCLUDES, token=token)
        verify_snapshot(staging, model, manifest)
        previous = pathlib.Path(temp) / "previous"
        if model_dir.exists():
            model_dir.rename(previous)
        try:
            staging.rename(model_dir)
        except OSError:
            if previous.exists():
                previous.rename(model_dir)
            raise
        write_json(receipt, manifest)
    return str(model_dir)


def reference_settings(case: dict, profile: dict) -> dict:
    return {
        "device": "cuda:0",
        "dtype": "auto" if profile["reference_dtype"] == "checkpoint_native" else "bfloat16",
        "attn_implementation": "auto" if case["family"] in ("gpt_oss", "nemotron_h", "qwen3_vl") else "eager",
        "prefill_mode": case["reference"].get("prefill_mode", "full"),
        "trust_remote_code": case["reference"].get("trust_remote_code", False),
        "device_map": None,
        "max_memory": None,
    }


def read_report(path: pathlib.Path) -> dict:
    report = json.loads(path.read_text(), object_pairs_hook=unique_fields)
    if not isinstance(report, dict):
        raise ValueError(f"{path} must contain a report object")
    return report


def check_model(report: dict, model_dir: pathlib.Path, expected: str) -> None:
    model = report["model"]
    if (pathlib.Path(model["checkpoint_path"]).resolve() != model_dir.resolve()
            or model["declared_model_type"] != expected):
        raise ValueError("the exported checkpoint path or declared type differs from the pilot request")


def check_reference(case: dict, profile: dict, report: dict) -> None:
    model, runtime = report["model"], report["runtime"]
    expected = case["model"]["model_type"]
    # The loader reads an already pinned local snapshot, without a Hub override.
    if (model["revision"] is not None or model["declared_model_type"] != expected
            or model["model_type"] != loaded_model_type(expected)
            or model["auto_model_class"] != loader_name(expected)):
        raise ValueError("the reference model type or loader differs from the pilot request")
    for key, value in reference_settings(case, profile).items():
        if type(runtime[key]) is not type(value) or runtime[key] != value:
            raise ValueError(f"the reference {key} differs from the pilot request")
    loaded = runtime["loaded_dtype"]
    if (not isinstance(loaded, str) or loaded in ("", "None", "auto")
            or (runtime["dtype"] != "auto" and runtime["dtype"] != loaded)):
        raise ValueError("missing or inconsistent loaded reference dtype")


def artifact_metrics(report: dict) -> dict:
    return {
        "model": report["model"],
        "timings": report.get("timings"),
        "memory": report.get("memory"),
        "runtime": report.get("runtime"),
        "input": report.get("input"),
        "decode_steps": len(report["output"]["fed_token_ids"]),
    }


TOKEN_FIELDS = (("input", "token_ids"), ("output", "fed_token_ids"), ("output", "greedy_token_ids"))


def check_probe_tensors(sidecar: pathlib.Path, report: dict) -> None:
    import numpy as np
    from safetensors import safe_open

    # Decode the already size-checked header strictly. A map reader alone
    # can discard duplicate tensor names before the ID and logit checks.
    with safe_open(sidecar, framework="np") as tensors:
        with sidecar.open("rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            header = json.loads(stream.read(length), object_pairs_hook=unique_fields)
        for name, declared in report["output"].get("tensors", {}).items():
            if (declared["dtype"] != header[name]["dtype"]
                    or not all(type(n) is int for n in declared["shape"])
                    or declared["shape"] != header[name]["shape"]):
                raise ValueError(f"inconsistent tensor declaration for {name}")
        for section, field in TOKEN_FIELDS:
            values = tensors.get_tensor(f"{section}.{field}")
            if values.dtype != np.uint32 or values.tolist() != report[section][field]:
                raise ValueError(f"inconsistent probe {field}")

        greedy = report["output"]["greedy_token_ids"]
        width = None
        for name, choices in (("prefill.logits", greedy[:1]), ("decode.logits", greedy[1:])):
            scores = tensors.get_slice(name)
            shape = scores.get_shape()
            if (scores.get_dtype() != "F32" or len(shape) != 2 or shape[1] < 1
                    or shape[0] != len(choices) or (width is not None and shape[1] != width)):
                raise ValueError(f"invalid probe {name} dtype or dimensions")
            width = shape[1]
            for i, choice in enumerate(choices):
                row = scores[i:i + 1][0]
                if not np.isfinite(row).all() or choice >= width or row[choice] != row.max():
                    raise ValueError(f"invalid scores or greedy choice in {name} row {i}")


def check_text_export(path: pathlib.Path, model_dir: pathlib.Path, prompt: dict | None, steps: int,
                      *, expected: str, probe: pathlib.Path | None = None) -> dict:
    report = read_report(path)
    inputs, output, runtime = report["input"], report["output"], report["runtime"]
    sidecar = path.with_suffix(".safetensors")
    if output["tensor_file"] != sidecar.name:
        raise ValueError(f"{path} does not name this invocation's tensor file")
    for artifact in (path, sidecar):
        if artifact.is_symlink() or not artifact.is_file() or artifact.stat().st_nlink != 1:
            raise ValueError(f"missing or aliased pilot artifact {artifact}")
    check_model(report, model_dir, expected)
    for section, field in TOKEN_FIELDS:
        ids = report[section][field]
        if not isinstance(ids, list) or not all(type(i) is int and 0 <= i <= 0xFFFFFFFF for i in ids):
            raise ValueError(f"invalid {section}.{field}")
    if (not inputs["token_ids"] or type(inputs["token_count"]) is not int
            or inputs["token_count"] != len(inputs["token_ids"])):
        raise ValueError(f"{path} has inconsistent prompt tokens")
    if len(output["fed_token_ids"]) != steps or len(output["greedy_token_ids"]) != steps + 1:
        raise ValueError(f"{path} does not cover the requested {steps} decode steps")
    if probe is None:
        if inputs["prompt"] != (prompt["text"] if prompt else None) or inputs["add_special_tokens"] is not False:
            raise ValueError("the exported prompt differs from the requested text")
        if (runtime["cuda_feature"] is not True or runtime["device_type"] != "gpu"
                or type(runtime["device_index"]) is not int or runtime["device_index"] != 0):
            raise ValueError("the primary probe must run on CUDA device 0")
        if output["fed_token_ids"] != output["greedy_token_ids"][:-1]:
            raise ValueError("the probe did not follow its greedy continuation")
        check_probe_tensors(sidecar, report)
    elif (runtime["device"] != "cuda:0" or report["kind"] != "transformers_checkpoint_reference"
          or pathlib.Path(report["source_probe"]).resolve() != probe.resolve()):
        raise ValueError("the reference did not replay this probe on CUDA device 0")
    return report


def check_performance(path: pathlib.Path, model_dir: pathlib.Path, ids: list[int], steps: int,
                      *, expected: str) -> dict:
    report = check_text_export(path, model_dir, None, steps, expected=expected)
    if report["input"]["token_ids"] != ids:
        raise ValueError("the performance prompt differs from the requested token sequence")
    timings = report["timings"]
    decode = timings["decode_wall_seconds"]
    if (any(type(timings[k]) is not int or timings[k] != 1
            for k in ("warmup_runs", "prefill_invocations"))
            or not isinstance(decode, list) or len(decode) != steps):
        raise ValueError("incorrect performance invocation or timing count")
    for value in [timings["load_wall_seconds"], timings["warmup_wall_seconds"],
                  timings["prefill_wall_seconds"], timings["decode_total_wall_seconds"], *decode]:
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("invalid performance timing")
    if not math.isclose(sum(decode), timings["decode_total_wall_seconds"]):
        raise ValueError("inconsistent performance decode timings")

    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    manifest, case = load_case(args.manifest, args.case)
    prompt = select_prompt(manifest, args.prompt_id)
    output_dir = args.output_root / args.case
    summary_path = output_dir / "pilot-summary.json"
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise ValueError("refusing to replace {}; pass --overwrite".format(output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = args.model_root / args.case / case["model"]["revision"]

    # A summary can be replaced, but each invocation owns fresh evidence.
    output_dir = pathlib.Path(tempfile.mkdtemp(prefix="run-", dir=output_dir))
    summary = {
        "schema_version": 1,
        "kind": "cuda_checkpoint_pilot",
        "run_id": args.run_id or output_dir.name,
        "status": "running",
        "started_at": utc_now(),
        "case": args.case,
        "family": case["family"],
        "branch": case["branch"],
        "model": case["model"],
        "hardware_profile": case["hardware_profile"],
        "container_image": os.environ.get("OI_KIT_INFERENCE_VALIDATION_IMAGE"),
        "job_id": os.environ.get("JOB_ID") or os.environ.get("HF_JOB_ID"),
        "host": {
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "pilot_scope": {
            "correctness_inputs": ["text_correctness." + prompt["id"]],
            "workload": "primary_text_decoder",
            "excluded_inputs": [item for item in case["inputs"]
                                if item not in ("text_correctness", "text_performance")],
            "excluded_companions": [item["role"] for item in case.get("companions", [])],
            "performance_prompt_tokens": args.performance_prompt_tokens,
            "performance_decode_steps": args.performance_decode_steps,
            "measured_runs": 1,
            "qwen3_vl_scope": "text_decoder_only" if case["family"] == "qwen3_vl" else None,
        },
        "phases": {},
        "artifacts": {},
    }
    write_json(summary_path, summary)

    try:
        actual_prefix = output_dir / "correctness-oi-kit-inference"
        actual_json = actual_prefix.with_suffix(".json")
        reference_prefix = output_dir / "correctness-transformers"
        reference_json = reference_prefix.with_suffix(".json")
        comparison_json = output_dir / "correctness-comparison.json"
        performance_prefix = output_dir / (
            f"performance-oi-kit-inference-{args.performance_prompt_tokens}x{args.performance_decode_steps}"
        )
        if args.skip_performance:
            summary["phases"]["oi_kit_inference_performance"] = {"status": "skipped"}
        profile = text_profile(manifest, case, not args.skip_performance)
        steps = profile["teacher_forced_decode_steps"]
        # A pilot compares the last prefill row and cached continuation only.
        summary["pilot_scope"].update({
            "decode_steps": steps,
            "prefill_positions": [-1],
            "unverified_prefill_positions": [
                i for i in profile.get("sampled_prefill_positions", []) if i != -1
            ],
            "unverified_cached_vs_full_recompute": profile.get("require_cached_vs_full_recompute", False),
        })
        summary["host"]["gpu"] = gpu_inventory()
        phase = summary["phases"].setdefault("download", {})
        phase.update({"status": "running", "started_at": utc_now()})
        started = time.perf_counter()
        checkpoint_path = download_checkpoint(case, model_dir, refresh=args.refresh_model)
        phase.update(
            {
                "status": "passed",
                "finished_at": utc_now(),
                "wall_seconds": time.perf_counter() - started,
                "checkpoint_path": checkpoint_path,
            }
        )
        write_json(summary_path, summary)

        run_command(
            [
                "checkpoint_probe",
                "--model",
                str(model_dir),
                "--device",
                "gpu",
                "--prompt",
                prompt["text"],
                "--decode-steps",
                str(steps),
                "--warmup-runs",
                "1",
                "--output",
                str(actual_prefix),
            ],
            summary["phases"].setdefault("oi_kit_inference_correctness", {}),
            output_dir / "oi-kit-inference-correctness.log",
        )
        expected = case["model"]["model_type"]
        actual = check_text_export(actual_json, model_dir, prompt, steps, expected=expected)
        summary["artifacts"]["oi_kit_inference_correctness"] = str(actual_json)
        write_json(summary_path, summary)

        settings = reference_settings(case, profile)
        reference_command = [
            "python",
            str(SCRIPT_DIR / "reference_runner.py"),
            "--expected-model-type",
            case["model"]["model_type"],
            "--probe",
            str(actual_json),
            "--model",
            str(model_dir),
            "--output",
            str(reference_prefix),
            "--device", settings["device"],
            "--dtype", settings["dtype"],
            "--attn-implementation", settings["attn_implementation"],
            "--prefill-mode", settings["prefill_mode"],
            "--warmup-runs",
            "1",
        ]
        if settings["trust_remote_code"]:
            reference_command.append("--trust-remote-code")
        run_command(
            reference_command,
            summary["phases"].setdefault("transformers_correctness", {}),
            output_dir / "transformers-correctness.log",
        )
        reference = check_text_export(reference_json, model_dir, prompt, steps,
                                      expected=expected, probe=actual_json)
        check_reference(case, profile, reference)
        summary["artifacts"]["transformers_correctness"] = str(reference_json)
        write_json(summary_path, summary)

        comparison_status = run_command(
            [
                "oi-kit-inference-parity",
                "--actual",
                str(actual_json),
                "--reference",
                str(reference_json),
                "--output",
                str(comparison_json),
                "--relative-l2-max",
                str(profile["relative_l2_max"]),
                "--cosine-similarity-min",
                str(profile["cosine_similarity_min"]),
                "--top-k",
                str(profile["top_k"]),
                "--top-k-overlap-min",
                str(profile["top_k_overlap_min"]),
                "--require-unambiguous-argmax-match",
                str(profile["require_unambiguous_argmax_match"]).lower(),
                *(["--argmax-margin-min", str(profile["argmax_margin_min"])]
                  if "argmax_margin_min" in profile else []),
            ],
            summary["phases"].setdefault("comparison", {}),
            output_dir / "comparison.log",
            allowed=(0, 1),
        )
        comparison = read_report(comparison_json)
        if (comparison["kind"] != "checkpoint_parity"
                or comparison["passed"] is not (comparison_status == 0)
                or pathlib.Path(comparison["actual"]) != actual_json
                or pathlib.Path(comparison["reference"]) != reference_json):
            raise ValueError("comparison does not match the current pilot exports or exit status")
        summary["artifacts"]["comparison"] = str(comparison_json)
        write_json(summary_path, summary)

        performance = None
        if not args.skip_performance:
            performance_ids = repeat_token_ids(
                actual["input"]["token_ids"], args.performance_prompt_tokens
            )
            performance_json = performance_prefix.with_suffix(".json")
            run_command(
                [
                    "checkpoint_probe",
                    "--model",
                    str(model_dir),
                    "--device",
                    "gpu",
                    "--input-ids",
                    ",".join(str(token) for token in performance_ids),
                    "--decode-steps",
                    str(args.performance_decode_steps),
                    "--warmup-runs",
                    "1",
                    "--output",
                    str(performance_prefix),
                ],
                summary["phases"].setdefault("oi_kit_inference_performance", {}),
                output_dir / "oi-kit-inference-performance.log",
            )
            try:
                performance = check_performance(performance_json, model_dir, performance_ids,
                                                args.performance_decode_steps, expected=expected)
            except Exception:
                summary["phases"]["oi_kit_inference_performance"]["status"] = "failed"
                raise
            summary["artifacts"]["oi_kit_inference_performance"] = str(performance_json)
        summary["evidence"] = {
            "comparison": comparison,
            "oi_kit_inference_correctness": artifact_metrics(actual),
            "transformers_correctness": artifact_metrics(reference),
        }
        if performance is not None:
            summary["evidence"]["oi_kit_inference_performance"] = artifact_metrics(performance)
        summary["status"] = "passed" if comparison_status == 0 else "correctness_failed"
        return_code = 0 if comparison_status == 0 else 1
    except Exception as error:
        summary["status"] = "error"
        summary["error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
        return_code = 2
    finally:
        summary["finished_at"] = utc_now()
        write_json(summary_path, summary)
        print("PILOT_SUMMARY=" + json.dumps(summary, sort_keys=True), flush=True)
    return return_code


if __name__ == "__main__":
    sys.exit(main())
