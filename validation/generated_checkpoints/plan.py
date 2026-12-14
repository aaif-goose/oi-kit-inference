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


def document(path: str, revision: str, *, historical_catalog: bool = False) -> dict:
    return parse_document(git("show", f"{revision}:{path}"), f"{path} at {revision}",
                          historical_catalog=historical_catalog)


def parse_document(raw: bytes, source: str, *, historical_catalog: bool = False) -> dict:
    def unique_object(pairs: list[tuple[str, object]]) -> dict:
        result = {}
        for key, value in pairs:
            # Old publication metadata cannot obscure otherwise unambiguous IDs.
            if key in result and (not historical_catalog or key in {"schema", "cases", "id"}):
                raise ValueError(f"{source}: duplicate JSON key {key!r}")
            result[key] = value
        return result

    return json.loads(raw, object_pairs_hook=unique_object)


def valid_path(value: str) -> bool:
    return (isinstance(value, str) and value.strip() == value
            and "\\" not in value and "\0" not in value
            and all(part not in {"", ".", ".."} for part in value.split("/")))


def valid_tags(tags: list[str]) -> bool:
    return (isinstance(tags, list)
            and all(isinstance(tag, str) and ID.fullmatch(tag) for tag in tags)
            and len(set(tags)) == len(tags))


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
        if (not isinstance(publisher, str) or publisher not in PUBLISHERS
                or not valid_path(repository) or repository.count("/") != 1
                or any(char.isspace() for char in repository)
                or (publisher != "official" and repository.split("/")[0] != publisher)
                or not isinstance(revision, str) or not REVISION.fullmatch(revision)
                or not isinstance(files, list) or not files
                or not all(map(valid_path, files)) or len(set(files)) != len(files)):
            raise ValueError(f"{case_id} has invalid publication evidence")


def catalog_ids(data: dict) -> set[str]:
    # Historical catalogs only need readable identities for retirement checks.
    if (not isinstance(data, dict) or type(data.get("schema")) is not int
            or data["schema"] != 1 or not isinstance(data.get("cases"), list)
            or not data["cases"]):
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
    recipes = set()
    if (type(data.get("inventory_complete")) is not bool
            or not isinstance(data.get("retired"), dict)
            or not isinstance(data.get("gaps", []), list)):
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
        if (not isinstance(case.get("quantization"), str) or not case["quantization"].strip()
                or not case.get("sources")):
            raise ValueError(f"{case_id} needs a quantization label and publication evidence")
        if not case.get("tags") or not valid_tags(case["tags"]):
            raise ValueError(f"{case_id} needs valid dependency tags")
        validate_sources(case_id, case["sources"])
    for case_id, reason in data["retired"].items():
        if (case_id in ids or not ID.fullmatch(case_id)
                or not isinstance(reason, str) or not reason.strip()):
            raise ValueError(f"invalid retirement for {case_id}")
    recoveries = data.get("history_recoveries", {})
    if not isinstance(recoveries, dict):
        raise ValueError("history_recoveries must be a mapping")
    for revision, repair in recoveries.items():
        if (not REVISION.fullmatch(revision) or not isinstance(repair, dict)
                or not isinstance(repair.get("catalog"), str)
                or not REVISION.fullmatch(repair["catalog"]) or repair["catalog"] == revision
                or not isinstance(repair.get("reason"), str) or not repair["reason"].strip()):
            raise ValueError(f"invalid historical catalog recovery for {revision}")
    gaps = data.get("gaps", [])
    gap_ids = set()
    for gap in gaps:
        if (not isinstance(gap, dict) or not isinstance(gap.get("id"), str)
                or not ID.fullmatch(gap["id"]) or gap["id"] in gap_ids or gap["id"] in ids
                or not isinstance(gap.get("family"), str) or not FAMILY.fullmatch(gap["family"])
                or not isinstance(gap.get("reason"), str) or not gap["reason"].strip()):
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
        elif (not isinstance(rule["prefix"], str) or not rule["prefix"].endswith("/")
              or not valid_path(rule["prefix"][:-1])):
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

    # PRs become first-parent history on fast-forward. Check the same range
    # before merge. Without a trusted baseline, visit every catalog version.
    start = base if args.base or args.previous else None
    if start and subprocess.run(
        ["git", "merge-base", "--is-ancestor", start, head], cwd=ROOT,
    ).returncode:
        full_reason = full_reason or "comparison history unavailable"
        start = None
    # A baseline's live IDs omit earlier retirements and unreadable versions.
    # Recheck those obligations whenever the candidate can edit their evidence.
    if CATALOG in paths:
        start = None
    history_verified = bool(start) or git("rev-parse", "--is-shallow-repository").strip() == b"false"
    revisions = git("rev-list", "--first-parent", f"{start}..{head}" if start else head,
                    "--", CATALOG)
    history = set(revisions.decode().splitlines())
    if base:
        history.add(base)
    if args.retirement_base:
        try:
            history.add(resolve(args.retirement_base))
        except subprocess.CalledProcessError:
            full_reason = full_reason or "previous push catalog unavailable"

    previous_catalog = catalog if base == head else None
    for revision in sorted(history - {head}):
        if not git("ls-tree", revision, "--", CATALOG):
            # A deletion has no IDs of its own. Its predecessor still participates.
            continue
        try:
            historical = document(CATALOG, revision, historical_catalog=True)
            historical_ids = catalog_ids(historical)
        except ValueError as error:
            repair = catalog.get("history_recoveries", {}).get(revision)
            if not repair:
                raise ValueError(f"unreadable historical catalog at {revision}: {error}") from error
            historical = document(CATALOG, resolve(repair["catalog"]))
            historical_ids = catalog_ids(historical)
            full_reason = full_reason or "reviewed historical catalog recovery"
        check_retirements(catalog, historical_ids)
        if revision == base:
            previous_catalog = historical

    if base:
        if previous_catalog is None:
            full_reason = full_reason or "comparison catalog unavailable"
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
    # A full selection would otherwise hide typos in newly submitted policy.
    if args.full or not base or CATALOG in paths or DEPENDENCIES in paths:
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
        {**{field: case[field] for field in ("id", "recipe", "family", "format", "quantization")},
         "workload": case.get("workload", "execution"),
         "exclusive": case.get("exclusive", False),
         "tags": case["tags"],
         "reasons": [full_reason] if full_reason else reasons[case["id"]]}
        for case in sorted(cases, key=lambda case: case["id"])
        if full_reason or reasons[case["id"]]
    ]
    return {"head": head, "base": base, "mode": "all" if full_reason else "affected",
            "selection": {"base": args.base, "previous": args.previous,
                          "retirement_base": args.retirement_base, "full": args.full},
            "history_verified": history_verified,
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
