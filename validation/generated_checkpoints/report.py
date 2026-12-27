#!/usr/bin/env python3
"""Summarize complete publisher comparisons and rank mismatches by their effects."""

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


def input_digest(cases):
    """Identify the measured inputs independently of case and worker order."""
    records = []
    for case in cases:
        probes = [check for check in case["checks"] if check["name"] == "publisher_fp32"]
        if not probes or Counter(p["input"] for p in probes) != Counter(case["reference_inputs"]):
            raise ValueError(f"{case['id']}: incomplete publisher input evidence")
        for probe in probes:
            digest = probe.get("execution", {}).get("replay", {}).get("sha256", "")
            if not probe["measured"] or not re.fullmatch(r"[a-f0-9]{64}", digest):
                raise ValueError(f"{case['id']} {probe['input']}: missing or invalid input digest")
            if bool(probe.get("preprocessing")) != bool(probe["execution"].get("processor")):
                raise ValueError(f"{case['id']} {probe['input']}: incomplete processor evidence")
            prepared = []
            for name, tensor in sorted(probe.get("preprocessing", {}).items()):
                native = tensor.get("native_sha256", "")
                if not re.fullmatch(r"[a-f0-9]{64}", native):
                    raise ValueError(f"{case['id']} {probe['input']}: missing prepared {name} digest")
                prepared.append((name, tensor["shape"], native))
            records.append((case["id"], probe["input"], digest, prepared))
    encoded = json.dumps(sorted(records), separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def impact(row):
    if row.get("exact") or row.get("native_id") != row.get("publisher_id"):
        return "decision"
    if not row.get("support_matches", True):
        return "support"
    return "scores"


def issues(case):
    """Distinguish changed decisions and selector masks from score-only differences."""
    failures = []
    for check in case["checks"]:
        if check["name"] != "publisher_fp32" or not check["measured"]:
            continue
        for index, row in enumerate(check["scores"]):
            if row["passed"]:
                continue
            failures.append((impact(row), check["input"], index, row["metrics"]["relative_l2"]))
        for name, tensor in check.get("preprocessing", {}).items():
            if not tensor["passed"]:
                failures.append(("processor", check["input"], name, tensor["metrics"]["relative_l2"]))
    return failures


def priority(case):
    if case["publisher"] != "numerical_failure":
        return case["publisher"]
    problems = {problem for problem, *_ in issues(case)}
    return next(name for name in ("processor", "decision", "support", "scores") if name in problems)


def inventory(cases):
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(
        [
            "case",
            "recipe",
            "workload",
            "family",
            "profile",
            "format",
            "quantization",
            "publisher",
            "priority",
            "inputs",
            "missing_inputs",
            "failed_inputs",
            "failed_processor_tensors",
            "failed_rows",
            "first_failed_row",
            "decision_rows",
            "support_rows",
            "max_failed_rel_l2",
            "native_complete",
            "conformance_failures",
        ]
    )
    priorities = (
        "missing_reference",
        "reference_error",
        "native_error",
        "processor",
        "decision",
        "support",
        "scores",
        "passed",
    )

    def order(case):
        return priorities.index(priority(case)), case["family"], case["format"], case["id"]

    for case in sorted(cases, key=order):
        failures = issues(case)
        rows = [failure for failure in failures if failure[0] != "processor"]
        writer.writerow(
            [
                case["id"],
                case["recipe"],
                case["workload"],
                case["family"],
                case["profile"],
                case["format"],
                case["quantization"],
                case["publisher"],
                priority(case),
                ",".join(case["reference_inputs"]),
                ",".join(
                    sorted(
                        set(case["reference_inputs"])
                        - {
                            check["input"]
                            for check in case["checks"]
                            if check["name"] == "publisher_fp32" and check["measured"]
                        }
                    )
                ),
                ",".join(sorted({name for _, name, *_ in failures})),
                len(failures) - len(rows),
                len(rows),
                f"{rows[0][1]}[{rows[0][2]}]" if rows else "",
                sum(reason == "decision" for reason, *_ in failures),
                sum(
                    score.get("support_matches") is False
                    for check in case["checks"]
                    if check["name"] == "publisher_fp32" and check["measured"]
                    for score in check["scores"]
                ),
                max((error for *_, error in failures), default=""),
                case["native_complete"],
                ",".join(case["conformance_failures"]),
            ]
        )


def components(cases):
    """Emit one record per required input, including absent or interrupted probes."""
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(
        [
            "case",
            "family",
            "format",
            "quantization",
            "input",
            "status",
            "rows",
            "failed_rows",
            "decision_rows",
            "support_rows",
            "priority",
            "row",
            "native_id",
            "publisher_id",
            "max_rel_l2",
            "min_cosine",
            "max_absolute_error",
            "code_mismatches",
            "first_code_index",
            "native_code",
            "publisher_code",
            "candidate_differences",
            "torch",
            "transformers",
            "module_calls",
            "replay",
            "processor",
            "processor_tensors",
        ]
    )
    for case in cases:
        probes = {c["input"]: c for c in case["checks"] if c["name"] == "publisher_fp32"}
        for role in case["reference_inputs"]:
            check = probes.get(role, {})
            observed = check.get("execution", {})
            scores = check.get("scores", [])
            failed = defaultdict(list)
            for name, tensor in check.get("preprocessing", {}).items():
                if not tensor["passed"]:
                    failed["processor"].append((name, tensor))
            for i, score in enumerate(scores):
                if not score["passed"]:
                    failed[impact(score)].append((i, score))
            reason = next((key for key in ("processor", "decision", "support", "scores") if failed[key]), "")
            index, example = failed[reason][0] if reason else ("", {})
            metrics = [s["metrics"] for s in scores]
            code = example.get("code_difference", {})
            candidates = [
                {"row": i, "native_only": s["native_only"], "publisher_only": s["publisher_only"]}
                for i, s in enumerate(scores)
                if s.get("support_matches") is False
            ]
            writer.writerow(
                [
                    case["id"],
                    case["family"],
                    case["format"],
                    case["quantization"],
                    role,
                    check.get("status", case["publisher"]),
                    len(scores),
                    check.get("failed_rows", ""),
                    len(failed["decision"]),
                    len(candidates),
                    reason,
                    index,
                    example.get("native_id", ""),
                    example.get("publisher_id", ""),
                    max((m["relative_l2"] for m in metrics), default=""),
                    min((m["cosine_similarity"] for m in metrics), default=""),
                    max((m["max_absolute_error"] for m in metrics), default=""),
                    code.get("count", ""),
                    code.get("index", ""),
                    code.get("native", ""),
                    code.get("publisher", ""),
                    json.dumps(candidates, separators=(",", ":")) if candidates else "",
                    observed.get("torch", ""),
                    observed.get("transformers", ""),
                    json.dumps(observed.get("modules", {}), sort_keys=True, separators=(",", ":")),
                    json.dumps(observed.get("replay", {}), sort_keys=True, separators=(",", ":")),
                    observed.get("processor", ""),
                    json.dumps(check.get("preprocessing", {}), sort_keys=True, separators=(",", ":")),
                ]
            )


def summarize(data):
    cases = data["cases"]
    counts = Counter(case["publisher"] for case in cases)
    compared = counts["passed"] + counts["numerical_failure"]
    print(f"## Generated checkpoints on {data['execution']['backend']} {data['execution']['device']}\n")
    if data.get("shard"):
        index, count = data["shard"]
        print(f"Plan shard {index} of {count}\n")
    if data.get("distribution") == "stress":
        print("Family stress distribution. Compact catalog coverage is reported separately.\n")
    elif data.get("distribution") == "both":
        count = sum(case["id"].endswith(".stress") for case in cases)
        print(f"Compact catalog cases {len(cases) - count} · Family stress replays {count}\n")
    print(
        f"Publisher FP32 compared **{compared}/{len(cases)}** cases across "
        f"{len({case['family'] for case in cases})} families. "
        f"**{counts['passed']}** passed parity and **{counts['numerical_failure']}** differed.\n"
    )
    print(
        f"Missing references {counts['missing_reference']} · Reference errors {counts['reference_error']} · "
        f"Native observation errors {counts['native_error']} · "
        f"Incomplete native runs {sum(not case['native_complete'] for case in cases)}\n"
    )
    probes = [
        check
        for case in cases
        for check in case["checks"]
        if check["name"] == "publisher_fp32" and check["measured"]
    ]
    total_inputs = sum(len(case["reference_inputs"]) for case in cases)
    prepared = [p for p in probes if p.get("preprocessing")]
    if prepared:
        failures = sum(not t["passed"] for p in prepared for t in p["preprocessing"].values())
        print(f"Compared **{len(prepared)}** raw media inputs. **{failures}** processor tensors failed parity.\n")
    print(
        f"Measured **{len(probes)}/{total_inputs}** required inputs and "
        f"**{sum(check['rows'] for check in probes)}** output rows. "
        "A case needs measurements for every required input to count as compared.\n"
    )
    by_storage = defaultdict(Counter)
    conformance = defaultdict(Counter)
    for case in cases:
        by_storage[case["family"], case["format"]][priority(case)] += 1
        for check in case["checks"]:
            if check["name"] != "publisher_fp32":
                conformance[check["name"]][check["passed"]] += 1
    for ring in data["ring_cases"]:
        conformance["ring"][ring["passed"]] += 1
    if conformance:
        print("| Native conformance | Passed | Failed |")
        print("|---|---:|---:|")
        for name, result in sorted(conformance.items()):
            print(f"| {name} | {result[True]} | {result[False]} |")
        print()
    if by_storage:
        print(
            "Each mismatch is counted once, in priority order from left to right. "
            "Decision changes include greedy tokens and exact codec IDs.\n"
        )
        counts = Counter(priority(case) for case in cases)
        print(
            f"Preprocessing {counts['processor']} · Changed decisions {counts['decision']} · Selector support {counts['support']} · "
            f"Scores only {counts['scores']}\n"
        )
        print("| Family | Format | Parity | Processor | Decision | Selector support | Scores only | Incomplete |")
        print("|---|---|---:|---:|---:|---:|---:|---:|")
        for (family, storage), results in sorted(by_storage.items()):
            compared = sum(results[k] for k in ("passed", "processor", "decision", "support", "scores"))
            print(
                f"| {family} | {storage} | {results['passed']} | {results['processor']} | {results['decision']} | "
                f"{results['support']} | {results['scores']} | {sum(results.values()) - compared} |"
            )
        print()
    if data["missing_registry_families"] is not None:
        print(
            f"Families without cases {len(data['missing_registry_families'])} · "
            f"Families without execution {len(data['missing_execution_families'])} · "
            f"Catalog gaps {len(data['coverage_gaps'])}\n"
        )
    print(f"**{sum(row['passed'] for row in cases)}/{len(cases)}** cases passed all checks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="results.json from run.py")
    formats = parser.add_mutually_exclusive_group()
    formats.add_argument("--tsv", action="store_true", help="print the case inventory in priority order")
    formats.add_argument(
        "--components", action="store_true", help="print a TSV with execution evidence per input"
    )
    formats.add_argument(
        "--input-digest", action="store_true", help="hash the case IDs, probe names and replay digests"
    )
    args = parser.parse_args()
    data = json.loads(args.results.read_text())
    if args.tsv:
        inventory(data["cases"])
    elif args.components:
        components(data["cases"])
    elif args.input_digest:
        print(input_digest(data["cases"]))
    else:
        summarize(data)
