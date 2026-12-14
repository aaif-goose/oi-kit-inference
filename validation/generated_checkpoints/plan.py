#!/usr/bin/env python3
"""Select generated checkpoint cases against a rebase-and-fast-forward history."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = "validation/generated_checkpoints"
CATALOG = f"{DIRECTORY}/catalog.json"
DEPENDENCIES = f"{DIRECTORY}/dependencies.json"
ID = re.compile(r"[a-z0-9][a-z0-9-]*\Z")
FAMILY = re.compile(r"[a-z0-9][a-z0-9_]*\Z")
REVISION = re.compile(r"[a-f0-9]{40}\Z")
PLACEMENT = re.compile(r"(?:candle|mlx)-(?:cpu|metal|cuda)")
PUBLISHERS = {"official", "ggml-org", "unsloth", "mlx-community"}


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.PIPE)


def document(path: str, revision: str) -> dict:
    return json.loads(git("show", f"{revision}:{path}"))


def validate_sources(case_id: str, sources: list[dict]) -> None:
    for source in sources:
        publisher = source["publisher"]
        owner, separator, repo = source["repository"].partition("/")
        files = source["files"]
        if (publisher not in PUBLISHERS or not separator or not owner or not repo
                or (publisher != "official" and owner != publisher)
                or not REVISION.fullmatch(source["revision"])
                or not files or any(
                    not name or Path(name).is_absolute() or ".." in Path(name).parts
                    for name in files
                )):
            raise ValueError(f"{case_id} has invalid publication evidence")


def read_catalog(data: dict) -> dict:
    if data["schema"] != 1 or type(data["inventory_complete"]) is not bool:
        raise ValueError("invalid catalog schema or inventory status")
    ids = set()
    for case in data["cases"]:
        case_id = case["id"]
        if not ID.fullmatch(case_id) or case_id in ids:
            raise ValueError(f"invalid or duplicate case ID: {case_id}")
        ids.add(case_id)
        for key in ("profile", "format", "recipe"):
            if not ID.fullmatch(case[key]):
                raise ValueError(f"{case_id} has invalid {key}")
        if not FAMILY.fullmatch(case["family"]):
            raise ValueError(f"{case_id} has invalid registry family")
        if case.get("workload", "execution") not in {"execution", "admission"}:
            raise ValueError(f"{case_id} has invalid workload")
        if type(case.get("exclusive", False)) is not bool:
            raise ValueError(f"{case_id} has invalid exclusive resource policy")
        if not case["quantization"] or not case["sources"]:
            raise ValueError(f"{case_id} needs a quantization label and publication evidence")
        if not case["tags"] or not all(ID.fullmatch(tag) for tag in case["tags"]):
            raise ValueError(f"{case_id} needs valid dependency tags")
        validate_sources(case_id, case["sources"])
    if not ids:
        raise ValueError("the coverage catalog is empty")
    for case_id, reason in data["retired"].items():
        if case_id in ids or not ID.fullmatch(case_id) or not reason.strip():
            raise ValueError(f"invalid retirement for {case_id}")
    gaps = data.get("gaps", [])
    gap_ids = set()
    for gap in gaps:
        if (not ID.fullmatch(gap["id"]) or gap["id"] in gap_ids or gap["id"] in ids
                or not FAMILY.fullmatch(gap["family"]) or not gap["reason"].strip()):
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
    rules = data["rules"]
    for rule in rules:
        selection = set(rule) & {"tags", "all"}
        selector = set(rule) - selection
        if selector not in ({"path"}, {"prefix"}) or selection not in ({"tags"}, {"all"}):
            raise ValueError(f"invalid dependency rule: {rule}")
        if "all" in rule and rule["all"] is not True:
            raise ValueError(f"invalid full-catalog dependency rule: {rule}")
        if "tags" in rule and (not isinstance(rule["tags"], list)
                               or not all(ID.fullmatch(tag) for tag in rule["tags"])):
            raise ValueError(f"invalid dependency tags: {rule}")
        if "prefix" in rule and not rule["prefix"].endswith("/"):
            raise ValueError(f"dependency prefix needs a trailing slash: {rule}")
    return rules


def changed_paths(base: str, head: str) -> list[str]:
    # Report renames as deletion plus addition so both owners participate.
    raw = git("diff", "--no-renames", "--name-only", "-z", base, head, "--")
    return sorted(path.decode(errors="surrogateescape") for path in raw.split(b"\0") if path)


def resolve(revision: str) -> str:
    return git("rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}").decode().strip()


def check_retirements(catalog: dict, previous: dict) -> None:
    removed = {case["id"] for case in previous["cases"]} - {
        case["id"] for case in catalog["cases"]
    }
    if unrecorded := sorted(removed - catalog["retired"].keys()):
        raise ValueError(f"removed cases need retirement reasons: {', '.join(unrecorded)}")


def select(args: argparse.Namespace) -> dict:
    head = resolve(args.head)
    catalog = read_catalog(document(CATALOG, head))
    rules = read_rules(document(DEPENDENCIES, head))
    cases = catalog["cases"]
    # Validate the entire candidate map, including rules outside this diff.
    # Historical maps still participate in retirement checks.
    for rule in rules:
        for tag in rule.get("tags", ()):
            if PLACEMENT.fullmatch(tag):
                raise ValueError(f"execution placement {tag!r} cannot select cases: {rule}")

    base = None
    paths = []
    full_reason = "full mode requested" if args.full else None

    if args.base or args.previous or args.full:
        try:
            if args.base:
                branch_tip = resolve(args.base)
                base = git("merge-base", branch_tip, head).decode().strip()
            else:
                # Manual and scheduled full runs have no push event to compare.
                base = resolve(args.previous or f"{head}^")
            paths = changed_paths(base, head)
        except subprocess.CalledProcessError:
            full_reason = full_reason or "comparison history unavailable"
    elif not full_reason:
        full_reason = "no comparison revision supplied"

    # A cancelled push may have introduced cases absent at the verified tip.
    if args.retirement_base:
        try:
            pushed_catalog = read_catalog(document(CATALOG, resolve(args.retirement_base)))
        except (subprocess.CalledProcessError, ValueError, KeyError, TypeError):
            full_reason = full_reason or "previous push catalog unavailable"
        else:
            check_retirements(catalog, pushed_catalog)

    if base:
        try:
            previous_catalog = read_catalog(document(CATALOG, base))
        except (subprocess.CalledProcessError, ValueError, KeyError, TypeError):
            full_reason = full_reason or "comparison catalog unavailable"
        else:
            check_retirements(catalog, previous_catalog)
            # Missing historical rules cannot suppress the retirement check.
            try:
                previous_rules = read_rules(document(DEPENDENCIES, base))
            except (subprocess.CalledProcessError, ValueError, KeyError, TypeError):
                full_reason = full_reason or "comparison dependency map unavailable"
            else:
                if previous_rules != rules or previous_catalog != catalog:
                    full_reason = full_reason or "catalog or dependency map changed"

    dependencies = {
        case["id"]: {*case["tags"], case["profile"], case["format"]}
        for case in cases
    }
    known_tags = set().union(*dependencies.values())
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
        {**{field: case[field] for field in ("id", "recipe", "family", "format", "quantization")},
         "workload": case.get("workload", "execution"),
         "exclusive": case.get("exclusive", False),
         "tags": case["tags"],
         "reasons": [full_reason] if full_reason else reasons[case["id"]]}
        for case in sorted(cases, key=lambda case: case["id"])
        if full_reason or reasons[case["id"]]
    ]
    return {"head": head, "base": base, "mode": "all" if full_reason else "affected",
            "full_reason": full_reason, "changed_paths": paths,
            "inventory_complete": catalog["inventory_complete"],
            "catalog_families": sorted({case["family"] for case in cases}),
            "execution_families": sorted({case["family"] for case in cases
                                          if case.get("workload", "execution") == "execution"}),
            "coverage_gaps": catalog.get("gaps", []), "cases": selected}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", default="HEAD")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--base", help="target branch tip for a PR merge-base diff")
    group.add_argument("--previous", help="verified ancestor for a fast-forward push")
    parser.add_argument("--retirement-base", help="additional push tip to check for removed cases")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(select(args), indent=2) + "\n")


if __name__ == "__main__":
    main()
