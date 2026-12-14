#!/usr/bin/env python3
"""Run native Ring integration tests in bounded, fresh libtest processes.

Fresh processes isolate MLX stream workers and allocator state. Process-group
deadlines also bound child Ring workers. Released-checkpoint cases run separately
with the artifacts they require.
"""

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

from generated_checkpoints.outputs import check_outputs
from generated_checkpoints.supervision import Supervisor


def test_names(listing: str) -> list[str]:
    return [line.removesuffix(": test") for line in listing.splitlines()
            if line.endswith(": test")]


# Shared contracts exercised with synthetic fixtures and real local ranks.
RING_TESTS = [
    "partition::ring_two_process_partition_load",
    "partition::ring_two_process_bounded_consensus_transport",
    "realtime::moshi_ring_tp2_synthetic_model_parity",
    "realtime::moshi_ring_tp2_schedule_disagreement_publishes_nothing",
    "row_parallel::native_row_parallel_agreement_tp2_rejects_failures_and_retries",
    "sampling_failure::native_pipeline_sampling_failure_terminates_both_ranks",
]


def select_tests(executable: str, shard: int, shards: int, filters: list[str], *,
                 timeout: float = 600) -> list[str]:
    listing = Supervisor().run(
        [executable, "--list", "--format=terse", "--ignored"], timeout=timeout).stdout
    missing = set(RING_TESTS) - set(test_names(listing))
    if missing:
        raise RuntimeError(f"missing ignored Ring integration tests: {sorted(missing)}")
    names = RING_TESTS
    if filters:
        for pattern in filters:
            if not any(pattern in name for name in names):
                raise RuntimeError(f"test filter matched nothing: {pattern}")
        names = [name for name in names if any(p in name for p in filters)]
    selected = names[shard::shards]
    if not selected:
        raise RuntimeError("no Ring integration tests selected for this shard")
    return selected


def invalidate_results(directory: Path | None, executable: str | None) -> None:
    if directory:
        directory.mkdir(parents=True, exist_ok=True)
        reports = [directory / name for name in ("selected.json", "results.json")]
        # Discovery can only narrow RING_TESTS. Validate every possible batch
        # destination together before removing even the first old report.
        logs = [directory / f"{start:04d}.log" for start in range(len(RING_TESTS))]
        check_outputs([Path(executable)] if executable else [], [*reports, *logs])
        for path in reports:
            path.unlink(missing_ok=True)


def run_batches(executable: str, batch_size: int, *,
                shard: int = 0, shards: int = 1, filters: list[str] = (),
                test_timeout: float = 600, suite_timeout: float = 1800,
                results_dir: Path | None = None, fail_fast: bool = False) -> int:
    deadline = time.monotonic() + suite_timeout
    invalidate_results(results_dir, executable)
    try:
        names = select_tests(executable, shard, shards, filters,
                             timeout=min(test_timeout, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        print("Ring test discovery exceeded its time budget", file=sys.stderr)
        return 1
    environment = dict(os.environ)
    environment.setdefault("MLX_ENABLE_TF32", "0")
    # Unoptimized typed construction needs more than libtest's default stack.
    environment.setdefault("RUST_MIN_STACK", str(16 << 20))
    failed = False
    records = []
    if results_dir:
        (results_dir / "selected.json").write_text(json.dumps(names, indent=2))
        (results_dir / "results.json").write_text("[]\n")
    supervisor = Supervisor()
    for start in range(0, len(names), batch_size):
        batch = names[start:start + batch_size]
        print(f"Ring tests {start + 1}–{start + len(batch)} / {len(names)}: "
              + ", ".join(batch), flush=True)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            print("Suite time budget exhausted; remaining tests were NOT run", flush=True)
            failed = True
            break
        began = time.monotonic()
        timed_out = False
        # Ring workers inherit the process group, so timeout kills the whole tree.
        command = [executable, "--test-threads=1", "--exact", "--nocapture", "--ignored", *batch]
        log_path = results_dir / f"{start:04d}.log" if results_dir else None
        output = log_path.open("w") if log_path else tempfile.TemporaryFile(mode="w+")
        with output, supervisor.listen():
            def relay():
                for line in process.stdout:
                    output.write(line)
                    output.flush()
                    print(line, end="", flush=True)

            reader = None
            try:
                with supervisor.launch(command, env=environment, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, encoding="utf-8",
                                       errors="replace") as process:
                    reader = threading.Thread(target=relay)
                    reader.start()
                    try:
                        supervisor.wait(process, min(test_timeout, remaining))
                    except subprocess.TimeoutExpired:
                        timed_out = True
            finally:
                if reader is not None:
                    reader.join()
                    process.stdout.close()
        elapsed = time.monotonic() - began
        bad = timed_out or process.returncode != 0
        records.append(dict(tests=batch, seconds=round(elapsed, 3),
                            returncode=process.returncode, timed_out=timed_out))
        failed |= bad
        print(f"{'FAIL' if bad else 'PASS'} in {elapsed:.1f}s"
              + (" (test time limit exceeded)" if timed_out else ""), flush=True)
        if results_dir:
            (results_dir / "results.json").write_text(json.dumps(records, indent=2))
        if bad and fail_fast:
            break
    return int(failed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", default="mlx,distributed")
    parser.add_argument("--profile", default="test")
    parser.add_argument("--batch-size", nargs="?", const="", default=1)
    parser.add_argument("--executable", help="reuse an already built test executable")
    parser.add_argument("--shard", nargs="?", const="", default=0)
    parser.add_argument("--shards", nargs="?", const="", default=1)
    parser.add_argument("--filter", action="append", default=[])
    parser.add_argument("--test-timeout", nargs="?", const="", default=600)
    parser.add_argument("--suite-timeout", nargs="?", const="", default=1800)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--export-executable", type=Path,
                        help="build only and copy the executable for isolated CI shards")
    args = parser.parse_args()
    executable = args.executable
    if executable:
        executable = shutil.which(executable) or executable
    try:
        # Validate paths before cleanup, then invalidate before any fallible
        # numeric checks, discovery or build. Export-only runs have no results.
        if not args.export_executable:
            invalidate_results(args.results_dir, executable)
        args.batch_size = int(args.batch_size)
        args.shard = int(args.shard)
        args.shards = int(args.shards)
        args.test_timeout = float(args.test_timeout)
        args.suite_timeout = float(args.suite_timeout)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not 0 <= args.shard < args.shards:
        parser.error("--shard must be in [0, --shards)")
    if not all(math.isfinite(t) and t > 0 for t in (args.test_timeout, args.suite_timeout)):
        parser.error("timeouts must be positive")
    if not executable:
        command = ["cargo", "test", "--locked", "-p", "oi-kit-inference", "--no-default-features", "--test", "native_ring",
                   "--no-run", "--timings", "--message-format=json", "--profile", args.profile]
        if args.features:
            command += ["--features", args.features]
        try:
            result = Supervisor().run(command, cwd=Path(__file__).resolve().parents[1],
                                      timeout=args.suite_timeout, check=False)
        except subprocess.TimeoutExpired:
            print("Ring build exceeded its time budget", file=sys.stderr)
            return 1
        for line in result.stdout.splitlines():
            record = json.loads(line)
            if record.get("reason") == "compiler-message":
                print(record["message"].get("rendered", ""), end="", file=sys.stderr)
            if record.get("reason") == "compiler-artifact" and record.get("executable") and record["target"]["name"] == "native_ring":
                executable = record["executable"]
        if result.returncode:
            return result.returncode
        if not executable:
            raise RuntimeError("Cargo produced no Ring integration test executable")
    if args.export_executable:
        args.export_executable.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(executable, args.export_executable)
        return 0
    return run_batches(executable, args.batch_size,
                       shard=args.shard, shards=args.shards, filters=args.filter,
                       test_timeout=args.test_timeout, suite_timeout=args.suite_timeout,
                       results_dir=args.results_dir, fail_fast=args.fail_fast)


if __name__ == "__main__":
    sys.exit(main())
