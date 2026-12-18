#!/usr/bin/env python3
"""Run every planned case on the available runner with bounded concurrency."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path

import reference_worker
from outputs import check_outputs
from plan import FULL_PREFILL_INPUTS, ROOT, parse_document, select, storage_inputs
from shards import partition, with_stress
from supervision import Supervisor

TERMINAL_FAILURE = b"\nGENERATED_CHECKPOINT_FAILED\n"


def await_case(
    supervisor: Supervisor, process: subprocess.Popen, log: Path, deadline: float, timeout: int, ring: bool
) -> str | None:
    while True:
        remaining = deadline - time.monotonic()
        try:
            status = supervisor.wait(process, remaining if ring else min(remaining, 1))
            return f"exit status {status}" if status else None
        except subprocess.TimeoutExpired:
            if time.monotonic() >= deadline:
                return f"exceeded {timeout}s deadline"
        # Ring failure markers belong to the launcher, which reaps its ranks.
        if ring:
            continue
        with log.open("rb") as reader:
            end = reader.seek(0, os.SEEK_END)
            reader.seek(max(0, end - 1024))
            failed = TERMINAL_FAILURE in reader.read()
        if failed:
            # Give a backend finishing teardown after an ordinary mismatch
            # time to exit. Bound cleanup independently of the recipe budget.
            try:
                status = supervisor.wait(process, min(deadline - time.monotonic(), 2))
            except subprocess.TimeoutExpired:
                return "case reported failure and did not exit"
            return f"exit status {status}"


def reference_environment():
    env = dict(os.environ)
    env.pop("OI_REFERENCE_FD", None)
    env.setdefault("MLX_ENABLE_TF32", "0")
    env["OI_REFERENCE_PYTHON"] = sys.executable
    env["HF_HUB_OFFLINE"] = "1"
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[variable] = "1"
    return env


def run_case(
    executable: Path,
    placement: list[str],
    case: dict,
    directory: Path,
    timeout: int,
    *,
    supervisor: Supervisor,
    ring: bool = False,
    reference_fd: int | None = None,
) -> dict:
    supervisor.check()
    started = time.monotonic()
    log = directory / (case["id"] + (".ring.log" if ring else ".log"))
    if case.get("stress_run"):
        placement = [*placement, "--stress"]
    if ring:
        topology = "1x2x1" if "ring-pipeline" in case["tags"] else "2x1x1"
        placement = [*placement, "--ring", topology]
    env = reference_environment()
    if reference_fd is not None:
        env["OI_REFERENCE_FD"] = str(reference_fd)
    if not case.get("exclusive", False):
        env["RAYON_NUM_THREADS"] = "1"
    error = None
    with log.open("wb") as stream:
        try:
            with supervisor.launch(
                [
                    executable,
                    case["recipe"],
                    "--family",
                    case["family"],
                    "--format",
                    case["format"],
                    "--quantization",
                    case["quantization"],
                    "--workload",
                    case["workload"],
                    "--gguf-target",
                    str("gguf-target" in case["tags"]).lower(),
                    "--ring-eligible",
                    str("ring-loopback" in case["tags"]).lower(),
                    *placement,
                ],
                cwd=ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                env=env,
                pass_fds=(reference_fd,) if reference_fd is not None else (),
            ) as process:
                error = await_case(supervisor, process, log, started + timeout, timeout, ring)
        except OSError as exc:
            error = str(exc)
    result = {
        "id": case["id"],
        "workload": case["workload"],
        "family": case["family"],
        "format": case["format"],
        "quantization": case["quantization"],
        "recipe": case["recipe"],
        "profile": case["profile"],
        **({"ring": topology} if ring else {}),
        "seconds": round(time.monotonic() - started, 3),
        "log": log.name,
    }
    if ring:
        return {**result, "passed": error is None, "checks": [], "error": error}
    return {**result, **assess(log, case, error, stress="--stress" in placement)}


def compact_batch(cases, executable, placement, directory, timeout, supervisor, fresh):
    results = []
    with ExitStack() as stack:
        channel = None
        for case in cases:
            supervisor.check()
            reuse = not fresh and case["family"] != "nanbeige"
            if reuse and channel is None:
                channel = stack.enter_context(reference_worker.worker(supervisor, reference_environment()))
            result = run_case(
                executable,
                placement,
                case,
                directory,
                timeout,
                supervisor=supervisor,
                reference_fd=channel if reuse else None,
            )
            results.append(result)
            if not result["native_complete"] or result["publisher"] not in COMPARED:
                # A timeout, partial exchange or exception invalidates this interpreter.
                stack.close()
                channel = None
    return results


CAUSAL = FULL_PREFILL_INPUTS
RNNT_STREAMS = {"speech-rnnt", "frontend-rnnt"}
CAUSAL_STEPS = {role: 6 if role == "voicechat" else 4 for role in CAUSAL}
ACTIVATIONS = {
    "confidence",
    "confidence-live",
    "speech",
    "speech-prepared",
    "codec",
    "feedback",
    "tts",
    "frontend",
    "codec-control",
    "codec-encode",
    "vision-image",
    "vision-video",
    "omni-image",
    "omni-video",
}
# Fixed probe schedules have to survive a partial exchange just as the
# causal prefill and decode sequence does. Draft lengths depend on EOS and
# acceptance, and the categorical stream count comes from the artifact.
FIXED_ROWS = {
    **dict.fromkeys(RNNT_STREAMS, 9),
    **dict.fromkeys(("diffusion", "diffusion-image", "diffusion-video"), 8),
    "masked": 4,
    "confidence": 1,
    "confidence-live": 1,
    "speech": 2,
    "speech-prepared": 2,
    "vision-image": 2,
    "vision-video": 2,
    "omni-image": 2,
    "omni-video": 2,
    "depth": 36,
    "feedback": 1,
    "codec": 1,
    "codec-control": 2,
    "codec-encode": 3,
    "frontend": 1,
    "function": 2,
    "rnnt": 4,
    "tts": 18,
}
EXACT_ROWS = {"codec-control": 0, "codec-encode": 1, "tts": 16}
COMPARED = {"numerical_failure", "passed"}


def verify_calls(family: str, role: str, modules: dict[str, int]) -> None:
    """Check that the pinned implementation executed the subject of this probe.

    A language model can produce a correctly shaped vocabulary row even if it
    never received its media, or if its assistant was bypassed. Require calls
    to the publisher entry points in addition to validating the returned data.
    """

    def count(*names):
        return sum(n for name, n in modules.items() if name.endswith(names))

    def require(*names):
        if not count(*names):
            raise ValueError(f"{role}: no publisher call to {' or '.join(names)}")

    # The standalone NeMo readout and Liquid feedback lookup each call
    # one primitive. A language forward can contain both of those primitives.
    single = {"function": "Linear", "feedback": "Embedding", "frontend": "FilterbankFeatures"}
    if role in single and modules != {single[role]: 1}:
        raise ValueError(f"{role}: expected a standalone {single[role]} call")
    if role in CAUSAL:
        # Nemotron-Labs exposes its causal pass through the encoder directly.
        calls = count("ForCausalLM", "ForConditionalGeneration")
        if family != "mistral3":
            calls += count("Ministral3Model")
        if calls != 1 + CAUSAL_STEPS[role]:
            raise ValueError(f"{role}: incomplete publisher prefill and decode")
    if "image" in role or "video" in role:
        require("VisionModel", "VisionEmbedder")
        # Inkling's vision model includes its projection in the pooled output.
        require(
            "VisionPatchMerger",
            "VisionMerger",
            "MultimodalEmbedder",
            "MultiModalProjector",
            "VisionAdapter",
            "InklingVisionModel",
        )
    if role.startswith("draft") or role == "confidence-live":
        # A separate target probe cannot supply the context for this pass.
        target = ("ForCausalLM", "ForConditionalGeneration", "TextModel")
        if not any(name.endswith(target) and not name.endswith("AssistantForCausalLM") for name in modules):
            raise ValueError(f"{role}: no publisher target context")
    if role == "confidence-live":
        require("DSparkBlock")
        require("DSparkMarkovHead")
        require("DSparkConfidenceHead")
    elif role == "draft-cache":
        require("MtpModel", "MTPBlock")
    elif role.startswith("draft"):
        require(
            "MtpModel",
            "MTPBlock",
            "DSparkBlock",
            "DraftModel",
            "DFlashDecoderLayer",
            "AssistantModel",
            "AssistantForCausalLM",
        )
    if role.startswith("diffusion"):
        require("DiffusionGemmaEncoderModel")
        require("DiffusionGemmaDecoderModel")
        require("DiffusionGemmaSelfConditioning")
    role = role.removesuffix("-prepared").removesuffix("-tail")
    if role == "audio" and count("Gemma4AudioModel"):
        require("Gemma4MultimodalEmbedder")
    if role == "speech":
        require("ConformerEncoder", "Lfm3AudioEncoder")
    if role in {"codec", "codec-control", "codec-encode"}:
        encoder, decoder = {
            "lfm3_audio": ("LiquidCodecFrontEnd", "LiquidCodecDecoder"),
            "nemotron_voicechat": ("Wav2Latent", "Latent2Wav"),
        }[family]
        require(decoder)
        if role == "codec-encode":
            require(encoder)
    if role in RNNT_STREAMS:
        if count("ConformerEncoder") != 5:
            raise ValueError(f"{role}: incomplete streaming encoder history")
        if role == "frontend-rnnt":
            require("FilterbankFeatures")
    if role == "rnnt" or role in RNNT_STREAMS:
        # NeMo exposes joint() separately from RNNTJoint.forward().
        require("Linear")
        if count("LSTMDropout") != (4 if role == "rnnt" else 5):
            raise ValueError(f"{role}: incomplete RNNT predictor history")
    if role == "tts":
        require("T5GemmaEncoder")
        require("Gemma3TextModel")
        require("CharAwareSubwordEncoder")
        require("RVQEARTTSModel")
        require("Latent2Wav")

    components = {
        "audio": ("AudioModel", "UnifiedMultimodalEmbedder"),
        "speech": ("AudioPerceptionModule", "Lfm3AudioProjector"),
        "depth": ("Lfm3AudioDepthDecoder",),
        "confidence": ("DSparkConfidenceHead",),
        "masked": ("Ministral3Model",),
        "categorical": ("MoshiDepthDecoder", "StreamingTransformer"),
    }
    if role in components:
        require(*components[role])


def validate_metrics(score):
    width, metrics = score["width"], score["metrics"]
    if type(width) is not int or width < 1 or metrics["finite"] is not True:
        raise ValueError("invalid publisher observation")
    for name in ("relative_l2", "cosine_similarity", "max_absolute_error", "mean_absolute_error"):
        if type(metrics[name]) not in (float, int) or not math.isfinite(metrics[name]):
            raise ValueError("invalid numerical metrics")
    return width


def validate_tensor(score, width, exact):
    if score["exact"] is not exact:
        raise ValueError("incorrect tensor comparison policy")
    if score["exact"] and not score["passed"]:
        change = score["code_difference"]
        if (
            type(change["count"]) is not int
            or not 1 <= change["count"] <= width
            or type(change["index"]) is not int
            or not 0 <= change["index"] <= width - change["count"]
            or change["native"] == change["publisher"]
            or any(
                type(change[k]) not in (int, float) or not math.isfinite(change[k])
                for k in ("native", "publisher")
            )
        ):
            raise ValueError("invalid code mismatch")


def validate_processor(family, role, processor, tensors):
    expected = {}
    if role in {"audio", "audio-tail"}:
        expected = {
            "inkling": {"InklingProcessor": {"codes", "mask"}},
            "muse_spark": {"MuseSparkFeatureExtractor": {"waveform", "mask"}},
            "gemma4": {
                "Gemma4AudioFeatureExtractor": {"features", "mask"},
                "Gemma4UnifiedAudioFeatureExtractor": {"features", "mask"},
            },
        }[family]
    elif family == "lfm3_audio" and role == "speech":
        expected = {"Lfm3AudioFeatureExtractor": {"features"}}
    elif family == "lfm3_audio" and role in {"vision-image", "vision-video"}:
        # These isolated tower probes accompany the required raw Omni probes.
        expected = {}
    elif "image" in role or "video" in role:
        kind = "Video" if "video" in role else "Image"
        if family in {"gemma4", "diffusion_gemma"}:
            names = ["Gemma4", "Gemma4Unified"] if family == "gemma4" else ["Gemma4"]
            expected = {name + kind + "Processor": {"pixels", "grid", "extent", "positions"} for name in names}
        elif family == "mistral3":
            expected = {"PixtralImageProcessor": {"pixels", "grid", "extent"}}
        elif family == "inkling":
            expected = {"InklingImageProcessor": {"pixels"}}
        elif family == "inkling2_loop":
            expected = {"Inkling2ImageProcessor": {"pixels", "grid"}}
        elif family.startswith("muse_"):
            expected = {"MuseGlimmer" + kind + "Processor": {"pixels", "grid"}}
        elif family.startswith("qwen") or family in {"lfm3_vl", "lfm3_audio"}:
            name = "Qwen3VLVideoProcessor" if kind == "Video" else "Qwen2VLImageProcessor"
            expected = {name: {"pixels", "grid"}}
        else:
            raise ValueError(f"{family}: no {role} processor declared")
    if role in {"video", "video-sampled", "diffusion-video"}:
        for outputs in expected.values():
            outputs.add("video_text")
    if not isinstance(tensors, dict) or (processor is None and (expected or tensors)):
        raise ValueError(f"{role}: missing processor evidence")
    if processor is not None and (processor not in expected or set(tensors) != expected[processor]):
        raise ValueError(f"{role}: unexpected processor or tensor set")
    for name, score in tensors.items():
        width = validate_metrics(score)
        shape = score["shape"]
        if (
            type(score["passed"]) is not bool
            or not re.fullmatch(r"[a-f0-9]{64}", score["native_sha256"])
            or not isinstance(shape, list)
            or not shape
            or any(type(n) is not int or n < 1 for n in shape)
            or math.prod(shape) != width
        ):
            raise ValueError(f"{role}: invalid processor measurement")
        exact = name != "features" or processor == "Gemma4UnifiedAudioFeatureExtractor"
        validate_tensor(score, width, exact)


def measurement(data: dict, row: dict, case: dict) -> dict:
    family = case["family"]
    total, failed, scores = data["rows"], data["failed_rows"], data["scores"]
    role = row["input"]
    execution = data["execution"]
    modules = execution["modules"]
    if (
        not isinstance(modules, dict)
        or not modules
        or any(not name or type(count) is not int or count < 1 for name, count in modules.items())
        or any(not isinstance(execution[k], str) or not execution[k] for k in ("torch", "transformers"))
    ):
        raise ValueError("invalid publisher execution evidence")
    verify_calls(family, role, modules)
    preprocessing = data["preprocessing"]
    validate_processor(family, role, execution.get("processor"), preprocessing)
    if preprocessing and family == "gemma4":
        unified = "Gemma4UnifiedForConditionalGeneration" in modules
        if unified != execution["processor"].startswith("Gemma4Unified"):
            raise ValueError("Gemma processor does not match the model")
    processor_failed = any(not t["passed"] for t in preprocessing.values())
    replay = execution["replay"]
    if not isinstance(replay, dict) or not re.fullmatch(r"[a-f0-9]{64}", replay["sha256"]):
        raise ValueError("invalid publisher input digest")
    if role == "pool-transition" and (
        family != "deepseek_v4"
        or replay["prompt"] != list(range(1, 10))
        or replay["continuation"] != [10, 11, 12, 13]
    ):
        raise ValueError("incomplete pooled selection transition")
    for field in ("prompt", "continuation", "prefill_positions", "positions"):
        ids = replay.get(field, [])
        if not isinstance(ids, list) or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError(f"{role}: invalid replay {field}")
    if role in {"video", "video-sampled", "diffusion-video"}:
        source, count, fps = (6, 4, 1.5) if role == "video-sampled" else (2, 2, 2.0)
        if replay.get("video") != {"source_frames": source, "count": count, "fps": fps}:
            raise ValueError(f"{role}: wrong frame sampling request")
    if role in RNNT_STREAMS and replay.get("labels") != [1, 3, 2, 4]:
        raise ValueError(f"{role}: incomplete teacher-forced RNNT transcript")
    if role == "voicechat" and replay.get("continuation") != [21, 12, 31, 4, 32, 31]:
        raise ValueError("incomplete VoiceChat sparse embedding boundary")
    if role in CAUSAL:
        count = len(replay.get("prompt", []))
        steps = CAUSAL_STEPS[role]
        if not count or len(replay.get("continuation", [])) != steps:
            raise ValueError(f"{role}: missing prefill or cached decode IDs")
        text_count = 129 if family == "deepseek_v4" else 5
        if case["recipe"] in {"muse-glimmer-15-text-int4", "muse-glimmer-15-text-nvfp4"}:
            text_count = 127
        expected = {
            "text": text_count,
            "pool-transition": 9,
            "target": 13,
            "target-accept": 13,
            "voicechat": 5,
        }.get(role)
        # A processor determines the number of media slots. Require
        # complete coverage of its actual prompt, including every slot.
        if expected is not None and count != expected:
            raise ValueError(f"{role}: expected {expected} prompt IDs")
        if replay.get("prefill_positions") != list(range(count)) or total != count + steps:
            raise ValueError(f"{role}: missing prompt positions or cached scores")
    elif "prefill_positions" in replay:
        raise ValueError(f"{role}: unexpected prefill positions")
    if role == "confidence-live" and (
        family != "deepseek_v4"
        or not replay.get("prompt")
        or replay.get("capacity") != 4
        or replay.get("positions") != [1, 2, 3, 4]
        or len(replay.get("continuation", [])) != 5
    ):
        raise ValueError("incomplete DSpark confidence replay")
    if role.startswith("draft") and (
        not replay.get("prompt")
        or not replay.get("continuation")
        or len(replay.get("positions", [])) != total
    ):
        raise ValueError(f"{role}: missing draft replay IDs or positions")
    if (
        role != data["input"]
        or type(total) is not int
        or total < 1
        or type(failed) is not int
        or not 0 <= failed <= total
        or not isinstance(scores, list)
        or len(scores) != total
        or any(type(score["passed"]) is not bool for score in scores)
        or sum(not score["passed"] for score in scores) != failed
        or row["status"] != ("numerical_failure" if failed or processor_failed else "passed")
    ):
        raise ValueError("invalid publisher measurements")
    if role in FIXED_ROWS and total != FIXED_ROWS[role]:
        raise ValueError(f"{role} requires {FIXED_ROWS[role]} observations")
    if role == "tts" and [score["width"] for score in scores[-2:]] != [31, 1764]:
        raise ValueError("incomplete synthesized EAR frame")
    if role == "codec-encode":
        # Four 12-codebook Liquid frames or three 31-codebook EAR frames.
        widths = {"lfm3_audio": [128, 48, 7680], "nemotron_voicechat": [1536, 93, 5292]}
        if [score["width"] for score in scores] != widths[family]:
            raise ValueError(f"{family}: incomplete codec round trip")
    if role in RNNT_STREAMS:
        width = 1025 if role == "frontend-rnnt" else 9
        if any(score["width"] != width for score in scores):
            raise ValueError(f"{role}: incomplete RNNT vocabulary")
    if role in CAUSAL and len({score["width"] for score in scores}) != 1:
        raise ValueError("prefill and cached vocabulary widths differ")
    for index, score in enumerate(scores):
        width = validate_metrics(score)
        if role == "confidence-live" and width != replay["capacity"]:
            raise ValueError("incomplete DSpark confidence scores")
        if role in ACTIVATIONS:
            validate_tensor(score, width, index == EXACT_ROWS.get(role))
        elif (
            any(type(score[k]) is not int or not 0 <= score[k] < width for k in ("native_id", "publisher_id"))
            or type(score["support_matches"]) is not bool
            or type(score["compared"]) is not int
            or not 0 < score["compared"] <= width
            or type(score["top_k_overlap"]) is not int
            or not 0 <= score["top_k_overlap"] <= min(5, score["compared"])
            or not role.startswith("draft")
            and (score["compared"] != width or not score["support_matches"])
            or score["passed"]
            and (score["native_id"] != score["publisher_id"] or not score["support_matches"])
        ):
            raise ValueError("missing or inconsistent vocabulary comparison")
        elif not score["support_matches"]:
            left, right = score["native_only"], score["publisher_only"]
            if (
                not isinstance(left, list)
                or not isinstance(right, list)
                or not left
                or len(left) != len(right)
                or any(type(x) is not int or not 0 <= x < width for x in left + right)
                or len(set(left + right)) != len(left) + len(right)
                or len(left + right) > score["compared"]
            ):
                raise ValueError("invalid selector difference")
    return {
        "rows": total,
        "failed_rows": failed,
        "scores": scores,
        "execution": execution,
        "preprocessing": preprocessing,
    }


def assess(log: Path, case: dict, error: str | None, *, stress=False) -> dict:
    """Keep observation, publisher and native conformance outcomes independent."""
    required = case["reference_inputs"]
    checks, problems = [], []
    complete, active, measured = False, None, None
    matrices = None
    malformed = False
    observed = set()
    with log.open("rb") as stream:
        for line in stream:
            try:
                if line.startswith(b"STRESS_MATRICES "):
                    if (
                        not stress or matrices is not None or complete
                        or not re.fullmatch(rb"STRESS_MATRICES [1-9][0-9]*", line.rstrip())
                    ):
                        raise ValueError("invalid stress distribution evidence")
                    matrices = int(line.split()[1])
                elif line.rstrip() == b"NATIVE_CHECKS_COMPLETE":
                    if complete or active is not None:
                        raise ValueError("invalid completion marker")
                    complete = True
                elif line.startswith(b"PUBLISHER_FP32_START "):
                    if complete or active is not None:
                        raise ValueError("invalid publisher start")
                    active = line.split()[1].decode("ascii")
                elif line.startswith(b"PUBLISHER_FP32_MEASURED "):
                    if measured is not None or not active:
                        raise ValueError("unclaimed measurement")
                    measured = parse_document(line.split(b" ", 1)[1], "measurement")
                elif line.startswith(b"CHECK "):
                    row = parse_document(line[6:], "check")
                    role, status = row["input"], row["status"]
                    if (
                        complete
                        or not isinstance(role, str)
                        or not isinstance(row["name"], str)
                        or type(row["passed"]) is not bool
                        or row["passed"] != (status == "passed")
                    ):
                        raise ValueError("invalid check fields")
                    if row["name"] == "publisher_fp32":
                        if role in observed or role not in required or active not in {None, role}:
                            raise ValueError(f"duplicate or unexpected publisher input {role}")
                        # The probe ended even if its measurement is invalid.
                        # Keep subsequent probes and native completion observable.
                        observed.add(role)
                        payload = measured
                        active, measured = None, None
                        row["measured"] = payload is not None
                        if payload is not None:
                            row.update(measurement(payload, row, case))
                        elif status not in {"native_error", "reference_error", "missing_reference"}:
                            raise ValueError("missing publisher measurement")
                    elif active is not None or status not in {"passed", "conformance_failure"}:
                        raise ValueError("invalid conformance outcome")
                    checks.append(row)
            except (KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
                malformed = True
                problems.append(f"invalid report: {exc}")

    publishers = [row for row in checks if row["name"] == "publisher_fp32"]
    if "confidence-live" in required:
        replays = {
            row["input"]: row["execution"]["replay"]
            for row in publishers if row["measured"]
        }
        if "draft" in replays and "confidence-live" in replays and any(
            replays["draft"].get(key) != replays["confidence-live"].get(key)
            for key in ("prompt", "continuation", "positions", "capacity")
        ):
            malformed = True
            problems.append("DSpark confidence does not follow the observed proposal")
    if stress and not matrices:
        problems.append("missing stress distribution evidence")
    missing = sorted(set(required) - observed)
    if not complete:
        problems.append("native execution did not complete")
    else:
        storage = Counter(row["input"] for row in checks if row["name"] == "storage_equivalence")
        for role in storage_inputs(case):
            if storage[role] != 1:
                problems.append(f"expected one storage comparison for {role}, found {storage[role]}")
                checks.append({
                    "name": "storage_equivalence", "input": role,
                    "status": "conformance_failure", "passed": False,
                })
    if active is not None:
        problems.append(f"publisher interrupted during {active}")
    if missing:
        problems.append("missing publisher inputs " + ", ".join(missing))
    for row in checks:
        if not row["passed"]:
            problems.append(f"{row['input']} {row['name']} {row['status']}")
    if error:
        problems.append(error)

    states = {row["status"] for row in publishers}
    if malformed or active is not None or "reference_error" in states:
        status = "reference_error"
    elif "native_error" in states or (missing and error and not complete):
        status = "native_error"
    elif not required or missing or "missing_reference" in states:
        status = "missing_reference"
    else:
        status = "numerical_failure" if "numerical_failure" in states else "passed"
    return {
        "passed": not problems and status == "passed",
        "checks": checks,
        "error": ", ".join(problems) or None,
        "publisher": status,
        "reference_inputs": required,
        "missing_inputs": missing,
        "native_complete": complete,
        "stress_matrices": matrices,
        "conformance_failures": [row["name"] for row in checks if row["status"] == "conformance_failure"],
    }


def verify_plan(raw: bytes, *, worktree: bool = False) -> dict:
    plan = parse_document(raw, "checkpoint plan")
    selection = plan.get("selection") if isinstance(plan, dict) else None
    if (
        not isinstance(selection, dict)
        or selection.keys() != {"base", "previous", "full", "worktree"}
        or selection["worktree"] is not worktree
        or type(selection["full"]) is not bool
        or (selection["base"] and selection["previous"])
        or any(
            selection[key] is not None and not isinstance(selection[key], str) for key in ("base", "previous")
        )
    ):
        raise ValueError("invalid selection inputs, regenerate the checkpoint plan")
    expected = select(argparse.Namespace(head="HEAD", **selection))
    # Compare JSON types too. Python equality equates true and 1.
    if json.dumps(plan, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("checkpoint plan differs from selection at HEAD, regenerate it")
    return expected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--worktree", action="store_true", help="verify a local --worktree plan")
    parser.add_argument(
        "--case", action="append", default=[], help="run only this planned ID (repeat for an explicit subset)"
    )
    parser.add_argument("--executable", type=Path)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument(
        "--fresh-references",
        action="store_true",
        help="start a fresh Python interpreter for every publisher input",
    )
    parser.add_argument("--shard", type=int, nargs=2, metavar=("INDEX", "COUNT"),
                        help="run a one-based partition of the verified plan")
    distribution = parser.add_mutually_exclusive_group()
    distribution.add_argument("--stress", action="store_true", help="run only the family stress controls")
    distribution.add_argument("--include-stress", action="store_true", help="add stress replays to selected cases")
    parser.add_argument("--verbose", action="store_true", help="print full per-case failure logs")
    parser.add_argument("--backend", default="candle")
    parser.add_argument("--device", help="defaults to gpu:0 for ROCm and cpu:0 otherwise")
    parser.add_argument(
        "--ring-loopback",
        action="store_true",
        help="also run selected Ring fixtures on two local MLX CPU ranks",
    )
    # Defer missing numeric values until the input and result paths are known.
    parser.add_argument("--jobs", nargs="?", const="", default=2)
    parser.add_argument("--timeout", nargs="?", const="", default=120)
    parser.add_argument(
        "--exclusive-timeout",
        nargs="?",
        const="",
        default=900,
        help="seconds allowed per exclusive case, including full-geometry checkpoint preparation",
    )
    args = parser.parse_args()
    if args.device is None:
        args.device = "gpu:0" if args.backend == "rocm" else "cpu:0"
    args.results.mkdir(parents=True, exist_ok=True)
    output = args.results / "results.json"
    inputs = [args.plan] + ([args.executable] if args.executable else [])
    try:
        check_outputs(inputs, [output])
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    try:
        raw = args.plan.read_bytes()
        plan = verify_plan(raw, worktree=args.worktree)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        output.unlink(missing_ok=True)
        parser.error(str(error))
    cases = plan["cases"]
    mode = plan["mode"]
    if args.shard:
        mode = "shard"
        if args.case or args.stress or args.ring_loopback:
            output.unlink(missing_ok=True)
            parser.error("--shard requires a standard plan without other case selection")
        try:
            cases = partition(cases, *args.shard)
        except ValueError as exc:
            output.unlink(missing_ok=True)
            parser.error(str(exc))
    if args.stress:
        mode = "stress"
        cases = [case for case in cases if case["stress"]]
        if not cases:
            output.unlink(missing_ok=True)
            parser.error("plan contains no stress cases, use --full")
    if args.case:
        mode = "subset"
        wanted = set(args.case)
        cases = [case for case in cases if case["id"] in wanted]
        if len(cases) != len(args.case):
            output.unlink(missing_ok=True)
            parser.error("--case requires distinct IDs present in the plan")
    if args.include_stress:
        if args.ring_loopback:
            parser.error("--include-stress requires ordinary single-device execution")
        cases = with_stress(cases)
    logs = [args.results / (case["id"] + ".log") for case in cases]
    if args.ring_loopback:
        logs.extend(
            args.results / (case["id"] + ".ring.log") for case in cases if "ring-loopback" in case["tags"]
        )
    try:
        check_outputs(inputs, [output, *logs])
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    # Invalidate the previous invocation even for invalid numeric options.
    output.unlink(missing_ok=True)
    try:
        args.jobs = int(args.jobs)
        args.timeout = int(args.timeout)
        args.exclusive_timeout = int(args.exclusive_timeout)
    except ValueError as exc:
        parser.error(str(exc))
    run_id = uuid.uuid4().hex
    if min(args.jobs, args.timeout, args.exclusive_timeout) < 1:
        parser.error("--jobs and case timeouts must be positive")
    if args.ring_loopback and (args.backend, args.device) != ("mlx", "cpu:0"):
        parser.error("--ring-loopback requires --backend mlx --device cpu:0")

    if cases and (not args.executable or not args.executable.is_file()):
        parser.error("nonempty plan requires a built runner executable")

    results = []
    ring_cases = []
    missing_families = None
    missing_execution_families = None
    if cases:
        executable = args.executable.resolve()
        placement = ["--backend", args.backend, "--device", args.device]
        supervisor = Supervisor()
        try:
            supervisor.run([executable, "--check-device", *placement], timeout=args.timeout)
        except (subprocess.SubprocessError, OSError) as exc:
            parser.error(f"failed to open {args.backend} device {args.device}: {exc}")
        if args.stress:
            placement.append("--stress")
        catalog_families = set(plan["catalog_families"])
        try:
            listing = supervisor.run([executable, "--list-families"], timeout=args.timeout)
            registered_families = set(json.loads(listing.stdout))
        except (subprocess.SubprocessError, OSError, ValueError) as exc:
            parser.error(f"failed to list registered families: {exc}")
        if unknown := sorted(catalog_families - registered_families):
            parser.error(f"catalog references unregistered families: {', '.join(unknown)}")
        missing_families = sorted(registered_families - catalog_families)
        missing_execution_families = sorted(registered_families - set(plan["execution_families"]))
        if missing_execution_families and plan["inventory_complete"]:
            parser.error(
                "complete inventory lacks execution cases for: " + ", ".join(missing_execution_families)
            )

        def report(result: dict) -> None:
            label = ""
            if "ring" in result:
                ring_cases.append(result)
                label = f" Ring {result['ring']}"
            else:
                results.append(result)
                label = f" publisher={result['publisher']}"
            status = "PASS" if result["passed"] else "FAIL"
            print(f"{status} {result['id']}{label} ({result['seconds']}s)", flush=True)
            if not result["passed"]:
                print(result["error"], flush=True)
                if (
                    args.verbose
                    or result.get("publisher") not in COMPARED
                    or not result.get("native_complete")
                ):
                    print((args.results / result["log"]).read_text(errors="replace"), flush=True)

        with supervisor.listen():
            workers = ThreadPoolExecutor(max_workers=args.jobs)
            try:
                compact = [case for case in cases if not case.get("exclusive", False)]
                # Recycle imports after at most sixteen cases. Never overlap
                # workers with the full-geometry exclusive recipes.
                size = 1 if args.fresh_references else max(1, min(16, math.ceil(len(compact) / args.jobs)))
                futures = [
                    workers.submit(
                        compact_batch,
                        compact[start : start + size],
                        executable,
                        placement,
                        args.results,
                        args.timeout,
                        supervisor,
                        args.fresh_references,
                    )
                    for start in range(0, len(compact), size)
                ]
                for future in as_completed(futures):
                    for result in future.result():
                        report(result)
            finally:
                workers.shutdown(wait=True, cancel_futures=True)
            for case in cases:
                if case.get("exclusive", False):
                    report(
                        run_case(
                            executable,
                            placement,
                            case,
                            args.results,
                            args.exclusive_timeout,
                            supervisor=supervisor,
                        )
                    )
            if args.ring_loopback:
                for case in cases:
                    if "ring-loopback" in case["tags"]:
                        report(
                            run_case(
                                executable,
                                placement,
                                case,
                                args.results,
                                args.exclusive_timeout,
                                supervisor=supervisor,
                                ring=True,
                            )
                        )

    order = {case["id"]: index for index, case in enumerate(cases)}
    results.sort(key=lambda result: order[result["id"]])
    for ring in ring_cases:
        if not ring["passed"]:
            ordinary = results[order[ring["id"]]]
            ordinary["passed"] = False
            ordinary["conformance_failures"].append("ring")
            ordinary["error"] = ", ".join(filter(None, (ordinary["error"], f"Ring {ring['error']}")))
    summary = Counter(row["publisher"] for row in results)
    conformance = Counter(
        row["name"]
        for result in results
        for row in result["checks"]
        if row["status"] == "conformance_failure"
    )
    conformance["ring"] = sum(not result["passed"] for result in ring_cases)
    print("Publisher FP32", dict(summary), flush=True)
    print("Conformance failures", dict(conformance), flush=True)
    temporary = output.with_suffix(f".{run_id}.tmp")
    temporary.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "plan_sha256": hashlib.sha256(raw).hexdigest(),
                "fresh_references": args.fresh_references,
                "worktree": args.worktree,
                "mode": mode,
                "shard": args.shard,
                "distribution": "both" if args.include_stress else "stress" if args.stress else "compact",
                "base": plan["base"],
                "numerical_reference": plan["numerical_reference"],
                "publisher_summary": dict(summary),
                "conformance_failures": dict(conformance),
                "head": plan["head"],
                "inventory_complete": plan["inventory_complete"],
                "execution": {"backend": args.backend, "device": args.device},
                "missing_registry_families": missing_families,
                "missing_execution_families": missing_execution_families,
                "coverage_gaps": plan["coverage_gaps"],
                "cases": results,
                "ring_cases": ring_cases,
            },
            indent=2,
        )
        + "\n"
    )
    temporary.replace(output)
    if github_output := os.environ.get("GITHUB_OUTPUT"):
        with open(github_output, "a") as stream:
            print(f"run_id={run_id}", file=stream)
    print(f"{len(results)} generated checkpoint cases executed", flush=True)
    if ring_cases:
        print(f"{len(ring_cases)} additional Ring loopback cases executed", flush=True)
    return int(any(not row["passed"] for row in results + ring_cases))


if __name__ == "__main__":
    raise SystemExit(main())
