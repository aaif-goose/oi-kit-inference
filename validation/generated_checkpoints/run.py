#!/usr/bin/env python3
"""Run every planned case on the available runner with bounded concurrency."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import uuid

from plan import ROOT, parse_document, select
from supervision import Supervisor


TERMINAL_FAILURE = b"\nGENERATED_CHECKPOINT_FAILED\n"
RING_TOPOLOGY = "2x1x1"


def await_case(supervisor: Supervisor, process: subprocess.Popen, log: Path,
               deadline: float, timeout: int, ring: bool) -> str | None:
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
            return "case reported failure and did not exit"


def run_case(executable: Path, placement: list[str], case: dict, directory: Path, timeout: int,
             *, supervisor: Supervisor, ring: bool = False) -> dict:
    supervisor.check()
    started = time.monotonic()
    log = directory / (case["id"] + (".ring.log" if ring else ".log"))
    if ring:
        placement = [*placement, "--ring", RING_TOPOLOGY]
    env = dict(os.environ)
    env.setdefault("MLX_ENABLE_TF32", "0")
    if not case.get("exclusive", False):
        env["RAYON_NUM_THREADS"] = "1"
    error = None
    with log.open("wb") as stream:
        try:
            with supervisor.launch(
                [executable, case["recipe"], "--family", case["family"],
                 "--format", case["format"], "--quantization", case["quantization"],
                 "--workload", case["workload"],
                 "--gguf-target", str("gguf-target" in case["tags"]).lower(),
                 "--ring-eligible", str("ring-loopback" in case["tags"]).lower(), *placement],
                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, env=env,
            ) as process:
                error = await_case(supervisor, process, log, started + timeout, timeout, ring)
        except OSError as exc:
            error = str(exc)
    return {
        "id": case["id"], "workload": case["workload"],
        **({"ring": RING_TOPOLOGY} if ring else {}),
        "passed": error is None,
        "error": error, "seconds": round(time.monotonic() - started, 3), "log": log.name,
    }


def verify_plan(raw: bytes) -> dict:
    plan = parse_document(raw, "checkpoint plan")
    selection = plan.get("selection") if isinstance(plan, dict) else None
    if (not isinstance(selection, dict)
            or selection.keys() != {"base", "previous", "retirement_base", "full"}
            or type(selection["full"]) is not bool
            or (selection["base"] and selection["previous"])
            or any(selection[key] is not None and not isinstance(selection[key], str)
                   for key in ("base", "previous", "retirement_base"))):
        raise ValueError("invalid selection inputs, regenerate the checkpoint plan")
    expected = select(argparse.Namespace(head="HEAD", **selection))
    # Compare JSON types too. Python equality equates true and 1.
    if json.dumps(plan, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("checkpoint plan differs from selection at HEAD, regenerate it")
    return expected


def check_outputs(inputs: list[Path], outputs: list[Path]) -> None:
    paths = {path.resolve() for path in inputs}
    identities = set()

    def identity(path):
        status = path.stat()
        return status.st_dev, status.st_ino

    for path in inputs:
        if path.exists():
            identities.add(identity(path))
    for path in outputs:
        resolved = path.resolve()
        if path.is_symlink() or resolved in paths:
            raise ValueError(f"unsafe or aliased output path: {path}")
        paths.add(resolved)
        if path.exists():
            key = identity(path)
            if key in identities or not path.is_file():
                raise ValueError(f"unsafe or aliased output file: {path}")
            identities.add(key)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--case", action="append", default=[],
                        help="run only this planned ID (repeat for an explicit subset)")
    parser.add_argument("--executable", type=Path)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--backend", default="candle")
    parser.add_argument("--device", default="cpu:0")
    parser.add_argument("--ring-loopback", action="store_true",
                        help="also run selected Ring fixtures on two local MLX CPU ranks")
    parser.add_argument("--jobs", default=2)
    parser.add_argument("--timeout", default=120)
    parser.add_argument(
        "--exclusive-timeout", default=900,
        help="seconds allowed per exclusive case, including full-geometry checkpoint preparation",
    )
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    output = args.results / "results.json"
    inputs = [args.plan] + ([args.executable] if args.executable else [])
    try:
        check_outputs(inputs, [output])
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    try:
        raw = args.plan.read_bytes()
        plan = verify_plan(raw)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        output.unlink(missing_ok=True)
        parser.error(str(error))
    cases = plan["cases"]
    if args.case:
        wanted = set(args.case)
        cases = [case for case in cases if case["id"] in wanted]
        if len(cases) != len(args.case):
            output.unlink(missing_ok=True)
            parser.error("--case requires distinct IDs present in the plan")
    logs = [args.results / (case["id"] + ".log") for case in cases]
    if args.ring_loopback:
        logs.extend(args.results / (case["id"] + ".ring.log") for case in cases
                    if "ring-loopback" in case["tags"])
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
            parser.error("complete inventory lacks execution cases for: " + ", ".join(missing_execution_families))

        def report(result: dict) -> None:
            label = ""
            if "ring" in result:
                ring_cases.append(result)
                label = f" Ring {result['ring']}"
            else:
                results.append(result)
            status = "PASS" if result["passed"] else "FAIL"
            print(f"{status} {result['id']}{label} ({result['seconds']}s)", flush=True)
            if not result["passed"]:
                print(result["error"], flush=True)
                print((args.results / result["log"]).read_text(errors="replace"), flush=True)

        with supervisor.listen():
            workers = ThreadPoolExecutor(max_workers=args.jobs)
            try:
                futures = []
                for case in cases:
                    supervisor.check()
                    if not case.get("exclusive", False):
                        futures.append(workers.submit(
                            run_case, executable, placement, case, args.results, args.timeout,
                            supervisor=supervisor,
                        ))
                for future in as_completed(futures):
                    report(future.result())
            finally:
                workers.shutdown(wait=True, cancel_futures=True)
            for case in cases:
                if case.get("exclusive", False):
                    report(run_case(executable, placement, case, args.results,
                                    args.exclusive_timeout, supervisor=supervisor))
            if args.ring_loopback:
                for case in cases:
                    if "ring-loopback" in case["tags"]:
                        report(run_case(executable, placement, case, args.results,
                                        args.exclusive_timeout, supervisor=supervisor, ring=True))

    order = {case["id"]: index for index, case in enumerate(cases)}
    results.sort(key=lambda result: order[result["id"]])
    temporary = output.with_suffix(f".{run_id}.tmp")
    temporary.write_text(json.dumps({
        "run_id": run_id, "plan_sha256": hashlib.sha256(raw).hexdigest(),
        "mode": "subset" if args.case else plan["mode"],
        "history_verified": plan["history_verified"],
        "head": plan["head"], "inventory_complete": plan["inventory_complete"],
        "execution": {"backend": args.backend, "device": args.device},
        "missing_registry_families": missing_families,
        "missing_execution_families": missing_execution_families,
        "coverage_gaps": plan["coverage_gaps"], "cases": results, "ring_cases": ring_cases,
    }, indent=2) + "\n")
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
