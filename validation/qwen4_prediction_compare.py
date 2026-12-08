#!/usr/bin/env python3
"""Compares Qwen4 prediction-head and target score rows of two exports.

Both files use the row format of ``qwen4_prediction_candle.rs`` and
``qwen4_prediction_reference.cpp``: a line ``role position rows columns``
followed by ``rows * columns`` little-endian F32 values. The last row of a
record at ``position`` predicts generated token ``position``; earlier rows
are prompt rows of a prefill record and are compared only by ``--role
prompt``. Only the first draft record per position is used (the proposal from
the target's state).

Per row: relative L2 (actual - reference over reference), cosine similarity,
top-1 agreement, top-5 overlap, the reference's top-1 margin and KL(reference ||
actual) of the softmax distributions. The profile check is relative L2 <= 0.02,
cosine >= 0.999, top-5 overlap >= 4 and equal argmax where the reference
margin is positive.

Target rows are gated: the expected positions (``--positions``, else every
target position of the reference) must be present in both files with equal
widths and must pass the profile, otherwise the exit status is 1. Draft and
prompt rows are reported only, at the positions both files contain (the
reference drafts at every forced position, the runner at round starts); no
shared row or a width mismatch is still an error. Uses only the standard
library.
"""
import argparse
import array
import json
import math
import sys


def read_rows(path):
    records = {}
    with open(path, "rb") as file:
        while True:
            line = file.readline()
            if not line:
                break
            role, position, rows, columns = line.split()
            position, rows, columns = int(position), int(rows), int(columns)
            payload = file.read(rows * columns * 4)
            if len(payload) != rows * columns * 4:
                raise SystemExit(f"{path}: truncated record {role.decode()} {position}")
            values = array.array("f")
            values.frombytes(payload)
            if sys.byteorder != "little":
                values.byteswap()
            for index in range(rows):
                if index + 1 == rows:
                    key = (role.decode(), position)
                else:
                    key = ("prompt", index)
                if key not in records:
                    records[key] = values[index * columns:(index + 1) * columns]
    return records


def top(values, count):
    return sorted(range(len(values)), key=values.__getitem__, reverse=True)[:count]


def log_softmax(values):
    peak = max(values)
    total = math.log(sum(math.exp(v - peak) for v in values)) + peak
    return [v - total for v in values]


def compare(actual, reference):
    diff = math.sqrt(sum((a - r) ** 2 for a, r in zip(actual, reference)))
    norm_r = math.sqrt(sum(r * r for r in reference))
    norm_a = math.sqrt(sum(a * a for a in actual))
    dot = sum(a * r for a, r in zip(actual, reference))
    top_a, top_r = top(actual, 5), top(reference, 5)
    margin = reference[top_r[0]] - reference[top_r[1]]
    log_a, log_r = log_softmax(actual), log_softmax(reference)
    kl = sum(math.exp(r) * (r - a) for a, r in zip(log_a, log_r))
    row = {
        "relative_l2": diff / norm_r,
        "cosine": dot / (norm_a * norm_r),
        "top1_equal": top_a[0] == top_r[0],
        "top5_overlap": len(set(top_a) & set(top_r)),
        "reference_margin": margin,
        "kl": kl,
        "actual_top1": top_a[0],
        "reference_top1": top_r[0],
    }
    row["profile"] = (
        row["relative_l2"] <= 0.02
        and row["cosine"] >= 0.999
        and row["top5_overlap"] >= 4
        and (row["top1_equal"] or margin <= 0)
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("actual")
    parser.add_argument("reference")
    parser.add_argument("--role", choices=["draft", "target", "prompt"], required=True)
    parser.add_argument(
        "--positions", type=int,
        help="expected target rows: positions 0 to N - 1 (default: the reference's)",
    )
    parser.add_argument("--json", help="write per-row results here")
    args = parser.parse_args()
    actual, reference = read_rows(args.actual), read_rows(args.reference)
    gated = args.role == "target"
    if args.positions is not None:
        if not gated or args.positions <= 0:
            parser.error("--positions takes a positive count and applies to --role target")
        expected = [(args.role, position) for position in range(args.positions)]
    elif gated:
        expected = sorted(k for k in reference if k[0] == args.role)
    else:
        expected = sorted(k for k in reference if k[0] == args.role and k in actual)
    errors = []
    if not expected:
        errors.append(f"{args.role}: no {'reference' if gated else 'shared'} rows")
    missing = [f"{name} {key[1]}" for key in expected
               for name, rows in (("actual", actual), ("reference", reference))
               if key not in rows]
    if missing:
        errors.append(f"{args.role}: missing rows: {', '.join(missing)}")
    keys = [k for k in expected if k in actual and k in reference]
    rows = []
    for key in keys:
        if len(actual[key]) != len(reference[key]):
            errors.append(
                f"{args.role} {key[1]}: row width {len(actual[key])} differs from the "
                f"reference's {len(reference[key])}"
            )
            continue
        row = compare(actual[key], reference[key])
        row["position"] = key[1]
        rows.append(row)
        print(
            f"{args.role} {key[1]:3d} relL2 {row['relative_l2']:.4f} cos {row['cosine']:.5f} "
            f"top1 {'=' if row['top1_equal'] else 'x'} ({row['actual_top1']}/{row['reference_top1']}) "
            f"top5 {row['top5_overlap']} margin {row['reference_margin']:.3f} KL {row['kl']:.4f} "
            f"profile {'pass' if row['profile'] else 'fail'}"
        )
        if gated and not row["profile"]:
            errors.append(f"{args.role} {key[1]}: outside the profile")
    if rows:
        count = len(rows)
        print(
            f"{args.role} rows {count}: mean relL2 {sum(r['relative_l2'] for r in rows) / count:.4f}, "
            f"max relL2 {max(r['relative_l2'] for r in rows):.4f}, "
            f"min cos {min(r['cosine'] for r in rows):.5f}, "
            f"top-1 equal {sum(r['top1_equal'] for r in rows)}/{count}, "
            f"mean top-5 overlap {sum(r['top5_overlap'] for r in rows) / count:.2f}, "
            f"mean KL {sum(r['kl'] for r in rows) / count:.4f}, "
            f"max KL {max(r['kl'] for r in rows):.4f}, "
            f"profile {sum(r['profile'] for r in rows)}/{count}"
        )
    if args.json:
        with open(args.json, "w") as file:
            json.dump(rows, file, indent=1)
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        print(f"{args.role}: {'gate failed' if gated else 'comparison incomplete'}",
              file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
