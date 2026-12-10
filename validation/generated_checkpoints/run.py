#!/usr/bin/env python3
"""Run every planned case on the available runner with bounded concurrency."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import time

from plan import ID, ROOT, resolve


TERMINAL_FAILURE = b"\nGENERATED_CHECKPOINT_FAILED\n"


def await_case(process: subprocess.Popen, log: Path, deadline: float, timeout: int) -> str | None:
    while True:
        remaining = deadline - time.monotonic()
        try:
            status = process.wait(timeout=max(0, min(remaining, 1)))
            return f"exit status {status}" if status else None
        except subprocess.TimeoutExpired:
            pass
        with log.open("rb") as reader:
            end = reader.seek(0, os.SEEK_END)
            reader.seek(max(0, end - 1024))
            failed = TERMINAL_FAILURE in reader.read()
        if failed:
            process.kill()
            return "case reported failure and did not exit"
        if remaining <= 0:
            process.kill()
            return f"exceeded {timeout}s deadline"


def run_case(executable: Path, placement: list[str], case: dict, directory: Path, timeout: int) -> dict:
    started = time.monotonic()
    log = directory / f"{case['id']}.log"
    env = dict(os.environ)
    env.setdefault("MLX_ENABLE_TF32", "0")
    if not case.get("exclusive", False):
        env["RAYON_NUM_THREADS"] = "1"
    error = None
    with log.open("wb") as stream:
        try:
            with subprocess.Popen(
                [executable, case["recipe"], "--family", case["family"],
                 "--format", case["format"], "--quantization", case["quantization"], *placement],
                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, env=env,
            ) as process:
                error = await_case(process, log, started + timeout, timeout)
        except OSError as exc:
            error = str(exc)
    return {
        "id": case["id"], "lane": case["lane"], "workload": case["workload"],
        "passed": error is None,
        "error": error, "seconds": round(time.monotonic() - started, 3), "log": log.name,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--executable", type=Path)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--backend", default="candle")
    parser.add_argument("--device", default="cpu:0")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument(
        "--exclusive-timeout", type=int, default=900,
        help="seconds allowed per exclusive case, including full-geometry checkpoint preparation",
    )
    args = parser.parse_args()
    if min(args.jobs, args.timeout, args.exclusive_timeout) < 1:
        parser.error("--jobs and case timeouts must be positive")

    plan = json.loads(args.plan.read_text())
    if plan["head"] != resolve("HEAD"):
        parser.error("plan targets a different commit than the current checkout")
    cases = plan["cases"]
    ids = {case["id"] for case in cases}
    if len(ids) != len(cases) or any(not ID.fullmatch(case_id) for case_id in ids):
        parser.error("plan contains invalid or duplicate case IDs")
    if cases and (not args.executable or not args.executable.is_file()):
        parser.error("nonempty plan requires a built runner executable")

    args.results.mkdir(parents=True, exist_ok=True)
    results = []
    missing_families = None
    missing_execution_families = None
    if cases:
        executable = args.executable.resolve()
        placement = ["--backend", args.backend, "--device", args.device]
        try:
            subprocess.run([executable, "--check-device", *placement], timeout=args.timeout, check=True)
        except (subprocess.SubprocessError, OSError) as exc:
            parser.error(f"failed to open {args.backend} device {args.device}: {exc}")
        catalog_families = set(plan["catalog_families"])
        registered_families = set(json.loads(subprocess.check_output(
            [executable, "--list-families"], timeout=args.timeout,
        )))
        if unknown := sorted(catalog_families - registered_families):
            parser.error(f"catalog references unregistered families: {', '.join(unknown)}")
        missing_families = sorted(registered_families - catalog_families)
        missing_execution_families = sorted(registered_families - set(plan["execution_families"]))
        if missing_execution_families and plan["inventory_complete"]:
            parser.error("complete inventory lacks execution cases for: " + ", ".join(missing_execution_families))

        def report(result: dict) -> None:
            results.append(result)
            status = "PASS" if result["passed"] else "FAIL"
            print(f"{status} {result['id']} ({result['seconds']}s)", flush=True)
            if not result["passed"]:
                print(result["error"], flush=True)
                print((args.results / result["log"]).read_text(errors="replace"), flush=True)

        with ThreadPoolExecutor(max_workers=args.jobs) as workers:
            futures = [
                workers.submit(run_case, executable, placement, case, args.results, args.timeout)
                for case in cases if not case.get("exclusive", False)
            ]
            for future in as_completed(futures):
                report(future.result())
        for case in cases:
            if case.get("exclusive", False):
                report(run_case(executable, placement, case, args.results, args.exclusive_timeout))

    order = {case["id"]: index for index, case in enumerate(cases)}
    results.sort(key=lambda result: order[result["id"]])
    (args.results / "results.json").write_text(json.dumps({
        "head": plan["head"], "inventory_complete": plan["inventory_complete"],
        "execution": {"backend": args.backend, "device": args.device},
        "missing_registry_families": missing_families,
        "missing_execution_families": missing_execution_families,
        "coverage_gaps": plan["coverage_gaps"], "cases": results,
    }, indent=2) + "\n")
    print(f"{len(results)} generated checkpoint cases executed", flush=True)
    return int(any(not row["passed"] for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
