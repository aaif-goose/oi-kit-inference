#!/usr/bin/env python3
"""Run one checkpoint case across deterministic text prompts in one GPU job."""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import traceback
import uuid
from datetime import datetime, timezone
from typing import Optional, Sequence

if __package__:
    from .run_pilot_case import check_model, check_reference, read_report, select_prompt
else:
    from run_pilot_case import check_model, check_reference, read_report, select_prompt

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--manifest", type=pathlib.Path, default=SCRIPT_DIR / "models.yaml")
    parser.add_argument("--output-root", type=pathlib.Path, required=True)
    parser.add_argument(
        "--model-root", type=pathlib.Path, default=pathlib.Path("/tmp/oi-kit-inference-models")
    )
    parser.add_argument("--prompt-id", action="append", dest="prompt_ids")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def prompt_ids(manifest: dict, selected: list[str] | None) -> list[str]:
    available = [
        prompt["id"]
        for prompt in manifest["input_sets"]["text_correctness"]["prompts"]
    ]
    if not available or any(not isinstance(item, str) or not item.strip() for item in available):
        raise ValueError("the matrix needs nonempty prompt IDs")
    if len(available) != len(set(available)):
        raise ValueError("manifest prompt IDs must be unique")
    if selected is None:
        return available
    if not selected:
        raise ValueError("at least one prompt must be selected")
    unknown = sorted(set(selected) - set(available))
    if unknown:
        raise ValueError("unknown prompt ids: " + ", ".join(unknown))
    if len(selected) != len(set(selected)):
        raise ValueError("prompt ids must be unique")
    return selected


def write_json(path: pathlib.Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    import yaml

    args = parse_args(argv)
    manifest = yaml.safe_load(args.manifest.read_text())
    try:
        selected = prompt_ids(manifest, args.prompt_ids)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    summary_path = args.output_root / "prompt-matrix-summary.json"
    if summary_path.exists() and not args.overwrite:
        print(f"refusing to replace {summary_path} without --overwrite", file=sys.stderr)
        return 2
    summary = {
        "schema_version": 1,
        "kind": "cuda_checkpoint_prompt_matrix",
        "status": "running",
        "started_at": utc_now(),
        "case": args.case,
        "prompt_ids": selected,
        "prompts": {},
    }
    write_json(summary_path, summary)
    any_error = False
    any_failure = False
    for prompt_id in selected:
        prompt_root = args.output_root / "prompts" / prompt_id
        run_id = uuid.uuid4().hex
        command = [
            sys.executable,
            str(SCRIPT_DIR / "run_pilot_case.py"),
            "--case",
            args.case,
            "--run-id",
            run_id,
            "--prompt-id",
            prompt_id,
            "--manifest",
            str(args.manifest),
            "--output-root",
            str(prompt_root),
            "--model-root",
            str(args.model_root),
            "--skip-performance",
        ]
        if args.overwrite:
            command.append("--overwrite")
        pilot_path = prompt_root / args.case / "pilot-summary.json"
        return_code = None
        try:
            return_code = subprocess.run(command, check=False).returncode
            pilot = read_report(pilot_path)
            if (pilot.get("run_id") != run_id or pilot.get("case") != args.case
                    or pilot.get("pilot_scope", {}).get("correctness_inputs")
                    != ["text_correctness." + prompt_id]):
                raise ValueError("pilot summary does not belong to this invocation")
            comparison = pilot.get("evidence", {}).get("comparison")
            if (return_code, pilot.get("status")) not in (
                (0, "passed"), (1, "correctness_failed"), (2, "error")
            ):
                raise ValueError("pilot exit code and final status are inconsistent")
            if return_code != 2 and (
                not isinstance(comparison, dict)
                or comparison.get("kind") != "checkpoint_parity"
                or comparison.get("passed") is not (return_code == 0)
            ):
                raise ValueError("pilot comparison is missing or inconsistent")
            if return_code != 2:
                case, = (c for c in manifest["cases"] if c["id"] == args.case)
                profile = manifest["correctness_profiles"][case["correctness_profile"]]
                steps = profile["teacher_forced_decode_steps"]
                actual = pilot["evidence"]["oi_kit_inference_correctness"]
                reference = pilot["evidence"]["transformers_correctness"]
                model_dir = args.model_root / args.case / case["model"]["revision"]
                for report in (actual, reference):
                    check_model(report, model_dir, case["model"]["model_type"])
                check_reference(case, profile, reference)
                if (pilot["model"] != case["model"]
                        or actual["input"]["prompt"] != select_prompt(manifest, prompt_id)["text"]
                        or actual["decode_steps"] != steps or reference["decode_steps"] != steps
                        or pilot["pilot_scope"]["decode_steps"] != steps):
                    raise ValueError("pilot evidence differs from the requested case, prompt or feed")
            prompt_summary = {
                "return_code": return_code,
                "status": pilot["status"],
                "token_count": pilot.get("evidence", {})
                .get("oi_kit_inference_correctness", {})
                .get("input", {})
                .get("token_count"),
                "comparison": comparison,
                "pilot_scope": pilot["pilot_scope"],
                "pilot_summary": str(pilot_path),
            }
            any_error |= pilot["status"] == "error"
            any_failure |= pilot["status"] == "correctness_failed"
        except Exception as error:
            prompt_summary = {
                "return_code": return_code,
                "status": "error",
                "error": {
                    "type": type(error).__name__,
                    "message": str(error),
                    "traceback": traceback.format_exc(),
                },
                "pilot_summary": str(pilot_path),
            }
            any_error = True
        summary["prompts"][prompt_id] = prompt_summary
        write_json(summary_path, summary)
    summary["status"] = (
        "error" if any_error else "correctness_failed" if any_failure else "passed"
    )
    summary["finished_at"] = utc_now()
    write_json(summary_path, summary)
    print("PROMPT_MATRIX_SUMMARY=" + json.dumps(summary, sort_keys=True), flush=True)
    return 2 if any_error else 1 if any_failure else 0


if __name__ == "__main__":
    sys.exit(main())
