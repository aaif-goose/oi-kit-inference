#!/usr/bin/env python3
"""Checks that drafted Qwen4 runs commit the target-only run's generated IDs.

Each run is given as the driver's standard output, which holds a line
``ids=[...]``, and its row export from ``qwen4_prediction_candle.rs``, whose
target row at ``position`` is the verification row that commits generated
token ``position``. Every drafted run must commit as many IDs as the
target-only run, and the same ones. A difference passes only at the first
differing position, if the target-only row there has a top-two margin below
``--margin`` logits and the drafted run's committed token is the argmax of its
own verification row. Later positions continue from a different context: each
committed token there must be the argmax of its own verification row. Any
other difference, or a missing ID line or row, exits with status 1. A drafted
run also needs its log to report ``drafting=true`` and ``drafts=`` lists that
hold at least one proposed token; otherwise it is not a drafted run and fails
before its IDs are compared.
"""
import argparse
import ast
import sys

from qwen4_prediction_compare import read_rows, top


def read_ids(path):
    ids = None
    with open(path) as file:
        for line in file:
            if line.startswith("ids="):
                ids = ast.literal_eval(line[len("ids="):].strip())
    if ids is None:
        raise ValueError(f"{path}: no ids= line")
    return ids


def drafting_errors(path):
    """Returns why the log does not describe a run that proposed drafts."""
    enabled, proposals = None, None
    with open(path) as file:
        for line in file:
            if " drafting=" in line or line.startswith("drafting="):
                enabled = line.rsplit("drafting=", 1)[1].split()[0]
            elif line.startswith("drafts="):
                rounds = ast.literal_eval(line[len("drafts="):].strip())
                proposals = sum(len(proposed) for proposed in rounds)
    errors = []
    if enabled != "true":
        errors.append(f"drafting not enabled (drafting={enabled})")
    if not proposals:
        errors.append(f"no proposed draft tokens (drafts count {proposals})")
    return errors


def committed_by_own_row(rows, position, token):
    row = rows.get(("target", position))
    if row is None:
        return f"position {position}: no verification row"
    argmax = top(row, 1)[0]
    if argmax != token:
        return f"position {position}: committed {token}, verification row argmax {argmax}"
    return None


def check(target_only, drafted, margin):
    """Returns the drafted run's errors against the target-only run."""
    (expected, expected_rows), (ids, rows) = target_only, drafted
    if len(ids) != len(expected):
        return [f"{len(ids)} IDs, target-only {len(expected)}"]
    first = next((p for p, (a, b) in enumerate(zip(ids, expected)) if a != b), None)
    if first is None:
        return []
    errors = []
    reference = expected_rows.get(("target", first))
    if reference is None:
        errors.append(f"position {first}: no target-only row")
    else:
        best, second = top(reference, 2)
        gap = reference[best] - reference[second]
        if gap >= margin:
            errors.append(
                f"position {first}: committed {ids[first]}, target-only {expected[first]} "
                f"with margin {gap:.3f} (exception requires below {margin})"
            )
    for position in range(first, len(ids)):
        error = committed_by_own_row(rows, position, ids[position])
        if error:
            errors.append(error)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target-only", nargs=2, metavar=("LOG", "ROWS"), required=True)
    parser.add_argument("--drafted", nargs=2, metavar=("LOG", "ROWS"), action="append",
                        required=True)
    parser.add_argument("--margin", type=float, default=0.25,
                        help="target-only top-two margin below which a difference may pass")
    args = parser.parse_args()
    failed = False

    def load(log, export):
        return read_ids(log), read_rows(export)

    try:
        target_only = load(*args.target_only)
    except (OSError, ValueError) as error:
        print(f"target-only: {error}", file=sys.stderr)
        return 1
    print(f"target-only: {len(target_only[0])} IDs")
    for log, export in args.drafted:
        try:
            errors = drafting_errors(log)
            if not errors:
                errors = check(target_only, load(log, export), args.margin)
        except (OSError, ValueError, SyntaxError) as error:
            errors = [str(error)]
        if errors:
            failed = True
            for error in errors:
                print(f"{log}: {error}", file=sys.stderr)
        else:
            print(f"{log}: IDs accepted")
    if failed:
        print("generated IDs: gate failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
