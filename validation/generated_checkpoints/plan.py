#!/usr/bin/env python3
"""Select generated checkpoint cases against a rebase-and-fast-forward history."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = "validation/generated_checkpoints"
CATALOG = f"{DIRECTORY}/catalog.json"
DEPENDENCIES = f"{DIRECTORY}/dependencies.json"
ID = re.compile(r"[a-z0-9][a-z0-9-]*\Z")
FAMILY = re.compile(r"[a-z0-9][a-z0-9_]*\Z")
REVISION = re.compile(r"[a-f0-9]{40}\Z")
PLACEMENT = re.compile(r"(?:candle|mlx)-(?:cpu|metal|cuda)|rocm-gpu")
REFERENCE_INPUTS = {
    "target",
    "target-accept",
    "draft-accept",
    "draft-cache",
    "draft-image",
    "draft-image-accept",
    "draft-video",
    "text",
    "pool-transition",
    "image",
    "video",
    "video-sampled",
    "audio",
    "audio-tail",
    "audio-prepared",
    "draft",
    "categorical",
    "confidence",
    "confidence-live",
    "diffusion",
    "diffusion-image",
    "diffusion-video",
    "masked",
    "voicechat",
    "speech",
    "speech-prepared",
    "depth",
    "codec",
    "feedback",
    "function",
    "rnnt",
    "speech-rnnt",
    "frontend-rnnt",
    "frontend",
    "tts",
    "codec-control",
    "codec-encode",
    "vision-image",
    "vision-video",
    "omni-image",
    "omni-video",
}
PUBLISHERS = {"official", "ggml-org", "unsloth", "mlx-community"}
FULL_PREFILL_INPUTS = {
    "text", "pool-transition", "target", "target-accept", "voicechat",
    "image", "video", "video-sampled", "audio", "audio-tail", "audio-prepared",
}


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.PIPE)


def document(path: str, revision: str, *, baseline_catalog: bool = False) -> dict:
    return parse_document(
        git("show", f"{revision}:{path}"), f"{path} at {revision}", baseline_catalog=baseline_catalog
    )


def parse_document(raw: bytes, source: str, *, baseline_catalog: bool = False) -> dict:
    def unique_object(pairs: list[tuple[str, object]]) -> dict:
        result = {}
        for key, value in pairs:
            # Old publication metadata cannot obscure otherwise unambiguous IDs.
            if key in result and (not baseline_catalog or key in {"schema", "cases", "id"}):
                raise ValueError(f"{source}: duplicate JSON key {key!r}")
            result[key] = value
        return result

    return json.loads(raw, object_pairs_hook=unique_object)


def valid_path(value: str) -> bool:
    return (
        isinstance(value, str)
        and value.strip() == value
        and "\\" not in value
        and "\0" not in value
        and all(part not in {"", ".", ".."} for part in value.split("/"))
    )


def valid_tags(tags: list[str]) -> bool:
    return (
        isinstance(tags, list)
        and all(isinstance(tag, str) and ID.fullmatch(tag) for tag in tags)
        and len(set(tags)) == len(tags)
    )


def storage_inputs(case: dict) -> list[str]:
    return [tag.removeprefix("storage-") for tag in case["tags"] if tag.startswith("storage-")]


def validate_sources(case_id: str, sources: list[dict]) -> None:
    if not isinstance(sources, list):
        raise ValueError(f"{case_id} needs a list of publication sources")
    for source in sources:
        if not isinstance(source, dict):
            raise ValueError(f"{case_id} needs publication source objects")
        publisher = source.get("publisher")
        repository = source.get("repository")
        revision = source.get("revision")
        files = source.get("files")
        if (
            not isinstance(publisher, str)
            or publisher not in PUBLISHERS
            or not valid_path(repository)
            or repository.count("/") != 1
            or any(char.isspace() for char in repository)
            or (publisher != "official" and repository.split("/")[0] != publisher)
            or not isinstance(revision, str)
            or not REVISION.fullmatch(revision)
            or not isinstance(files, list)
            or not files
            or not all(map(valid_path, files))
            or len(set(files)) != len(files)
        ):
            raise ValueError(f"{case_id} has invalid publication evidence")


def catalog_ids(data: dict) -> set[str]:
    # Baseline checks only need unambiguous case IDs.
    if (
        not isinstance(data, dict)
        or type(data.get("schema")) is not int
        or data["schema"] != 1
        or not isinstance(data.get("cases"), list)
        or not data["cases"]
    ):
        raise ValueError("invalid or empty coverage catalog")
    ids = set()
    for case in data["cases"]:
        case_id = case.get("id") if isinstance(case, dict) else None
        if not isinstance(case_id, str) or not ID.fullmatch(case_id) or case_id in ids:
            raise ValueError(f"invalid or duplicate case ID: {case_id}")
        ids.add(case_id)
    return ids


def read_catalog(data: dict) -> dict:
    ids = catalog_ids(data)
    if data.get("numerical_reference") != "publisher-fp32-same-artifact":
        raise ValueError("generated catalog requires independent publisher FP32 acceptance")
    full_prefill = data.get("full_prefill_inputs")
    if not valid_tags(full_prefill) or set(full_prefill) != FULL_PREFILL_INPUTS:
        raise ValueError("generated catalog must declare all full-prompt comparisons")
    video_inputs = data.get("video_context_inputs")
    if not valid_tags(video_inputs) or set(video_inputs) != {"video", "video-sampled"}:
        raise ValueError("generated video contexts require consecutive and sampled clips")
    recipes = set()
    if (
        type(data.get("inventory_complete")) is not bool
        or not isinstance(data.get("retired"), dict)
        or not isinstance(data.get("gaps", []), list)
    ):
        raise ValueError("invalid inventory status, retirements or gaps")
    for case in data["cases"]:
        case_id = case["id"]
        for key in ("profile", "format", "recipe"):
            if not isinstance(case.get(key), str) or not ID.fullmatch(case[key]):
                raise ValueError(f"{case_id} has invalid {key}")
        if re.search(r"-mlx-affine0[0-9]+$", case["recipe"]):
            raise ValueError(f"{case_id} has a noncanonical affine width")
        if case["recipe"] in recipes:
            raise ValueError(f"{case_id} duplicates recipe {case['recipe']}")
        recipes.add(case["recipe"])
        if not isinstance(case.get("family"), str) or not FAMILY.fullmatch(case["family"]):
            raise ValueError(f"{case_id} has invalid registry family")
        if case.get("workload", "execution") not in ("execution", "admission"):
            raise ValueError(f"{case_id} has invalid workload")
        if type(case.get("exclusive", False)) is not bool:
            raise ValueError(f"{case_id} has invalid exclusive resource policy")
        if (
            not isinstance(case.get("quantization"), str)
            or not case["quantization"].strip()
            or not case.get("sources")
        ):
            raise ValueError(f"{case_id} needs a quantization label and publication evidence")
        if not case.get("tags") or not valid_tags(case["tags"]):
            raise ValueError(f"{case_id} needs valid dependency tags")
        inputs = case.get("reference_inputs")
        if not inputs or not valid_tags(inputs) or set(inputs) - REFERENCE_INPUTS:
            raise ValueError(f"{case_id} requires explicit publisher reference inputs")
        if (
            ("draft" in inputs) != ("target" in inputs)
            or ("draft-accept" in inputs) != ("target-accept" in inputs)
            or any(name.startswith("draft-") and "draft" not in inputs for name in inputs)
            or any(
                name.startswith("draft-" + role) and role not in inputs
                for name in inputs
                for role in ("image", "video")
            )
        ):
            raise ValueError(f"{case_id} needs both a target and its draft probes")
        # Component-bearing cases must execute their own publisher equations.
        # Prediction metadata alone is not evidence of stored prediction weights.
        tags = set(case["tags"])
        if ("audio-processor" in tags) != ("audio" in inputs or case["family"] == "lfm3_audio"):
            raise ValueError(f"{case_id} needs consistent raw audio processor coverage")
        if ("visual-processor" in tags) != any("image" in role or "video" in role for role in inputs):
            raise ValueError(f"{case_id} needs consistent raw visual processor coverage")
        required = tags & {"image", "video", "audio"}
        if set(inputs).intersection(video_inputs):
            required.update(video_inputs)
        required.update(storage_inputs(case))
        if "audio" in required and case["family"] in {"gemma4", "inkling"}:
            required.add("audio-tail")
        if case["family"] == "gemma4" and "audio" in required:
            required.add("audio-prepared")
        if tags & {"embedded-prediction", "gemma4-assistant", "speculative", "deepseek-v4-gguf-draft"}:
            required.add("draft")
        if "cached-mtp" in tags:
            required.add("draft-cache")
        if "ring-pipeline" in tags and "ring-loopback" not in tags:
            raise ValueError(f"{case_id} must enable Ring to run pipeline ranks")
        if "attached-gguf-mtp" in tags:
            if not {"ring-loopback", "ring-pipeline"} <= tags:
                raise ValueError(f"{case_id} needs a pipeline run of its attached GGUF predictor")
            if case["format"] != "gguf" or not {"embedded-prediction", "cached-mtp"} <= tags:
                raise ValueError(f"{case_id} needs an attached GGUF predictor and its cached probes")
            required.update({"target", "draft", "draft-cache"})
        if case["family"] == "deepseek_v4" and "draft" in inputs and "cached-mtp" not in tags:
            required.update({"confidence", "confidence-live"})
        if case["family"] == "deepseek_v4" and "text" in inputs:
            required.add("pool-transition")
        if "dflash2-text-commit-rollback" in tags:
            required.add("draft-accept")
            if "image" in tags:
                required.update({"draft-image", "draft-image-accept", "draft-video"})
        if case["family"] == "inkling2_loop":
            required.add("image")
        if case["family"] == "muse_glimmer" and case["format"] == "safetensors":
            required.update({"image", "video"})
        if "qwen-vision" in tags or (
            "image" in inputs
            and (
                case["family"] in {"gemma4", "lfm3_vl"}
                or case["family"] in {"muse_glimmer", "muse_spark"}
                and case["format"] == "safetensors"
            )
        ):
            required.update({"image", "video"})
        if case["family"] == "nemotron_voicechat":
            required.update({"voicechat", "speech", "rnnt", "function", "tts", "codec"})
            if case.get("exclusive"):
                required.update({"frontend", "frontend-rnnt", "codec-control", "codec-encode"})
            else:
                required.add("speech-rnnt")
        if case["family"] == "lfm3_audio":
            required.update({"text", "speech", "speech-prepared", "depth", "feedback", "codec"})
            if case["format"] == "safetensors":
                required.add("codec-encode")
            if "lfm3-omni" in tags:
                required.update({"vision-image", "vision-video", "omni-image", "omni-video"})
        if case["family"] == "moshi":
            required.add("categorical")
        if case["family"] == "diffusion_gemma":
            required.add("diffusion")
            if case["format"] == "safetensors":
                required.update({"diffusion-image", "diffusion-video"})
        if case["family"] == "nemotron_labs_diffusion":
            required.update({"text", "masked"})
        if "image-video" in tags and not set(inputs) & {"image", "vision-image", "diffusion-image"}:
            raise ValueError(f"{case_id} requires independent vision coverage")
        if ("tts" in inputs) != ("tts-codec" in tags):
            raise ValueError(f"{case_id} must declare the waveform handoff for TTS")
        if ("codec-encode" in inputs) != ("codec-roundtrip" in tags):
            raise ValueError(f"{case_id} must declare the encoder and codec round trip together")
        if missing := required - set(inputs):
            raise ValueError(f"{case_id} lacks required publisher inputs {sorted(missing)}")
        validate_sources(case_id, case["sources"])
    stress = data.get("stress_cases")
    if not valid_tags(stress) or set(stress) - ids:
        raise ValueError("stress controls must name distinct published cases")
    families = {c["family"] for c in data["cases"]}
    executions = [c for c in data["cases"] if c.get("workload", "execution") == "execution"]
    if (len(stress) != len(families)
            or {c["family"] for c in executions if c["id"] in stress} != families):
        raise ValueError("select one numerical stress execution per catalog family")
    controls = data.get("bf16_default_cases")
    if not controls or not valid_tags(controls) or set(controls) - set(stress):
        raise ValueError("precision calibration requires distinct family stress controls")
    if any(c["format"] != "safetensors" or c["quantization"] != "BF16"
           for c in executions if c["id"] in controls):
        raise ValueError("BF16 defaults require BF16 SafeTensors controls")
    for case_id, reason in data["retired"].items():
        if case_id in ids or not ID.fullmatch(case_id) or not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"invalid retirement for {case_id}")
    gaps = data.get("gaps", [])
    gap_ids = set()
    for gap in gaps:
        if (
            not isinstance(gap, dict)
            or not isinstance(gap.get("id"), str)
            or not ID.fullmatch(gap["id"])
            or gap["id"] in gap_ids
            or gap["id"] in ids
            or not isinstance(gap.get("family"), str)
            or not FAMILY.fullmatch(gap["family"])
            or not isinstance(gap.get("reason"), str)
            or not gap["reason"].strip()
        ):
            raise ValueError(f"invalid generated coverage gap: {gap}")
        gap_ids.add(gap["id"])
        validate_sources(gap["id"], gap.get("sources", []))
    if gaps and data["inventory_complete"]:
        raise ValueError("complete generated inventory still declares coverage gaps")
    return data


def matches(rule: dict, path: str) -> bool:
    if "path" in rule:
        return rule["path"] == path
    return path.startswith(rule["prefix"])


def read_rules(data: dict) -> list:
    if not isinstance(data, dict) or not isinstance(data.get("rules"), list):
        raise ValueError("expected a list of dependency rules")
    rules = data["rules"]
    for rule in rules:
        if not isinstance(rule, dict):
            raise ValueError(f"invalid dependency rule: {rule}")
        selection = set(rule) & {"tags", "all"}
        selector = set(rule) - selection
        if selector not in ({"path"}, {"prefix"}) or selection not in ({"tags"}, {"all"}):
            raise ValueError(f"invalid dependency rule: {rule}")
        if "all" in rule and rule["all"] is not True:
            raise ValueError(f"invalid full-catalog dependency rule: {rule}")
        if "tags" in rule and not valid_tags(rule["tags"]):
            raise ValueError(f"invalid dependency tags: {rule}")
        if "path" in rule:
            if not valid_path(rule["path"]):
                raise ValueError(f"invalid dependency path: {rule}")
        elif (
            not isinstance(rule["prefix"], str)
            or not rule["prefix"].endswith("/")
            or not valid_path(rule["prefix"][:-1])
        ):
            raise ValueError(f"invalid dependency directory prefix: {rule}")
    return rules


def changed_paths(base: str, head: str) -> list[str]:
    # Report renames as deletion plus addition so both owners participate.
    raw = git("diff", "--no-renames", "--name-only", "-z", base, head, "--")
    return sorted(path.decode(errors="surrogateescape") for path in raw.split(b"\0") if path)


def resolve(revision: str) -> str:
    return git("rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}").decode().strip()


def check_retirements(catalog: dict, previous_ids: set[str]) -> None:
    live = {case["id"] for case in catalog["cases"]}
    if unrecorded := sorted(previous_ids - live - catalog["retired"].keys()):
        raise ValueError(f"removed cases need retirement reasons: {', '.join(unrecorded)}")


def select(args: argparse.Namespace) -> dict:
    head = resolve(args.head)
    worktree = getattr(args, "worktree", False)

    def candidate(path):
        if worktree:
            return parse_document((ROOT / path).read_bytes(), path)
        return document(path, head)

    catalog = read_catalog(candidate(CATALOG))
    rules = read_rules(candidate(DEPENDENCIES))
    cases = catalog["cases"]
    # Validate the entire candidate map, including rules outside this diff.
    for rule in rules:
        for tag in rule.get("tags", ()):
            if PLACEMENT.fullmatch(tag):
                raise ValueError(f"execution placement {tag!r} cannot select cases: {rule}")

    base = None
    paths = []
    full_reason = "working tree" if worktree else "full mode requested" if args.full else None

    if args.base or args.previous:
        try:
            if args.base:
                base = git("merge-base", resolve(args.base), head).decode().strip()
            else:
                base = resolve(args.previous)
                git("merge-base", "--is-ancestor", base, head)
            paths = changed_paths(base, head)
        except subprocess.CalledProcessError:
            base = None
            full_reason = full_reason or "comparison history unavailable"
    else:
        full_reason = full_reason or "no comparison revision supplied"

    # An unchanged catalog has the same live IDs. For edits, compare only
    # the two endpoints, even when full execution was requested explicitly.
    policy_changed = CATALOG in paths or DEPENDENCIES in paths
    if policy_changed:
        full_reason = full_reason or "catalog or dependency map changed"
    if base and CATALOG in paths and git("ls-tree", base, "--", CATALOG):
        try:
            baseline_ids = catalog_ids(document(CATALOG, base, baseline_catalog=True))
        except ValueError as error:
            raise ValueError(f"cannot read comparison catalog at {base}: {error}") from error
        check_retirements(catalog, baseline_ids)

    dependencies = {case["id"]: {*case["tags"], case["profile"], case["format"]} for case in cases}
    known_tags = set().union(*dependencies.values())
    # A full selection would otherwise hide typos in newly submitted policy.
    if worktree or args.full or not base or policy_changed:
        for rule in rules:
            if unknown := set(rule.get("tags", ())) - known_tags:
                raise ValueError(f"unresolved dependency tags {sorted(unknown)} in {rule}")
    reasons = {case["id"]: [] for case in cases}
    for path in paths:
        matching = [rule for rule in rules if matches(rule, path)]
        if not matching:
            full_reason = full_reason or f"unclassified path: {path}"
            continue
        if any(rule.get("all") for rule in matching):
            full_reason = full_reason or f"full-catalog dependency: {path}"
            continue
        tags = {tag for rule in matching for tag in rule["tags"]}
        if tags - known_tags:
            full_reason = full_reason or f"unresolved dependency tag for {path}"
        for case_id, case_tags in dependencies.items():
            if case_tags.intersection(tags):
                reasons[case_id].append(path)

    selected = [
        {
            **{
                field: case[field]
                for field in ("id", "recipe", "family", "profile", "format", "quantization")
            },
            "workload": case.get("workload", "execution"),
            "stress": case["id"] in catalog["stress_cases"],
            "calibration": case["id"] in catalog["bf16_default_cases"],
            "exclusive": case.get("exclusive", False),
            "tags": case["tags"],
            "reference_inputs": case["reference_inputs"],
            "reasons": [full_reason] if full_reason else reasons[case["id"]],
        }
        for case in sorted(cases, key=lambda case: case["id"])
        if full_reason or reasons[case["id"]]
    ]
    return {
        "head": head,
        "base": base,
        "mode": "all" if full_reason else "affected",
        "selection": {"base": args.base, "previous": args.previous, "full": args.full, "worktree": worktree},
        "full_reason": full_reason,
        "changed_paths": paths,
        "numerical_reference": catalog["numerical_reference"],
        "inventory_complete": catalog["inventory_complete"],
        "catalog_families": sorted({case["family"] for case in cases}),
        "execution_families": sorted(
            {case["family"] for case in cases if case.get("workload", "execution") == "execution"}
        ),
        "coverage_gaps": catalog.get("gaps", []),
        "cases": selected,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", default="HEAD")
    parser.add_argument(
        "--worktree",
        action="store_true",
        help="include uncommitted catalog and policy changes in a full local run",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--base", help="target branch tip for a PR merge-base diff")
    group.add_argument("--previous", help="verified ancestor for a fast-forward push")
    parser.add_argument(
        "--full", action="store_true", help="run every case, checking removals against any supplied baseline"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.worktree and args.head != "HEAD":
        parser.error("--worktree uses the current checkout")
    args.output.write_text(json.dumps(select(args), indent=2) + "\n")


if __name__ == "__main__":
    main()
