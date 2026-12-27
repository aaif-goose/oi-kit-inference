"""Plan isolated CI runners and verify exact coverage and input identity."""

import argparse
import hashlib
import json
from pathlib import Path

from plan import parse_document
from report import input_digest

PLACEMENTS = ("candle-cpu", "mlx-cpu", "candle-metal", "mlx-metal")


def with_stress(cases):
    """Keep both distributions on the same runner, with distinct logs and evidence."""
    # The catalog ID grammar excludes dots. Derived IDs cannot shadow a case.
    replays = []
    for case in cases:
        replays.append(case)
        if case["stress"]:
            replays.append(dict(case, id=case["id"] + ".stress", stress_run=True))
    return replays


def partition(cases, index, count):
    """Stripe the two cost classes independently, in deterministic catalog order."""
    if not 1 <= index <= count <= max(1, len(cases)):
        raise ValueError("invalid checkpoint shard")
    ordinary = [c for c in cases if not c["exclusive"]]
    serial = [c for c in cases if c["exclusive"]]
    # Offset the serial stripe so even small mixed selections have no empty parts.
    return (ordinary + serial)[index - 1 :: count]


def matrix(plan, placement, *, stress=False):
    placements = PLACEMENTS if placement == "all" else (placement,)
    cases = plan["cases"]
    # Don't pay for extra runners on focused PRs. Exclusive cases retain
    # their own interpreter and the entire machine while they run.
    large = not stress and (len(cases) >= 600 or sum(c["exclusive"] for c in cases) >= 6)
    jobs = []
    for name in placements:
        count = (3 if name.endswith("-cpu") else 2) if large else 1
        jobs.extend({"placement": name, "index": i, "count": count} for i in range(1, count + 1))
    return jobs


def verify(plan, sha, jobs, directory, *, stress=False):
    """Reject partial, stale or duplicate partitions before comparing replays."""
    expected = {(j["placement"], j["index"]): j["count"] for j in jobs}
    cases = [c for c in plan["cases"] if c["stress"]] if stress else plan["cases"]
    seen = set()
    merged = {}
    for path in directory.glob("*/results.json"):
        data = parse_document(path.read_bytes(), str(path))
        execution = data["execution"]
        placement = f"{execution['backend']}-{execution['device'].removesuffix(':0')}"
        index, count = (1, 1) if stress else data["shard"]
        key = placement, index
        if (
            type(index) is not int
            or type(count) is not int
            or expected.pop(key, None) != count
            or not execution["device"].endswith(":0")
            or data["mode"] != ("stress" if stress else "shard")
            or data["plan_sha256"] != sha
            or data["head"] != plan["head"]
            or data["distribution"] != ("stress" if stress else "both")
            or data["worktree"] is not plan["selection"]["worktree"]
            or not data["run_id"]
            or data["run_id"] in seen
        ):
            raise ValueError(f"{path}: unexpected or repeated shard")
        seen.add(data["run_id"])
        required = cases if stress else with_stress(partition(cases, index, count))
        actual = data["cases"]
        if [case["id"] for case in actual] != [case["id"] for case in required] or any(
            case["reference_inputs"] != planned["reference_inputs"]
            or not case["native_complete"]
            or case["passed"] is not True
            or bool(case["stress_matrices"]) != (stress or planned.get("stress_run", False))
            for case, planned in zip(actual, required)
        ):
            raise ValueError(f"{path}: failed, missing or unexpected checkpoint case")
        merged.setdefault(placement, []).extend(actual)
    if expected:
        raise ValueError(f"missing shards: {sorted(expected)}")
    digests = {name: input_digest(rows) for name, rows in merged.items()}
    for name, digest in sorted(digests.items()):
        print(f"{name} verified {len(merged[name])} cases, publisher input SHA-256 `{digest}`")
    if len(set(digests.values())) != 1:
        raise ValueError("publisher inputs differ, compare replay hashes in components.tsv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--placement", choices=("all", *PLACEMENTS), required=True)
    parser.add_argument("--stress", action="store_true")
    parser.add_argument("--verify", type=Path, help="directory of downloaded shard result artifacts")
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    plan = parse_document(raw, "plan")
    jobs = matrix(plan, args.placement, stress=args.stress)
    if args.verify:
        verify(plan, hashlib.sha256(raw).hexdigest(), jobs, args.verify, stress=args.stress)
    else:
        print(json.dumps({"include": jobs}, separators=(",", ":")))
