"""Measure generated and published dense controls with the same native replay."""

import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
import tempfile
import traceback
from pathlib import Path

import torch
import transformers
from outputs import check_outputs
from pins import check_versions
from plan import CATALOG, ROOT, parse_document, read_catalog
from publisher import checked_reference, run_sequence
from safetensors.torch import load_file, save_file

SEED = 173
PROMPT = [1, 17, 7, 4, 17]
CONTINUATION = [21, 12, 31, 4]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def release(case, profile, cache, directory):
    """Expose only the pinned files, even if a local snapshot has extra shards."""
    from huggingface_hub import hf_hub_download

    (source,) = case["sources"]
    for name, expected in profile["sha256"].items():
        if cache:
            path = cache / case["id"] / name
        else:
            path = Path(hf_hub_download(source["repository"], name, revision=source["revision"]))
        destination = directory / name
        shutil.copyfile(path, destination)
        if digest(destination) != expected:
            raise ValueError(f"{path} differs from pinned release")
    if json.loads((directory / "config.json").read_text()) != profile["config"]:
        raise ValueError("calibration geometry differs from pinned configuration")
    if moments(directory) != profile["moments"]:
        raise ValueError("calibration statistics differ from pinned weights")


def parameter_role(key):
    return re.sub(r"layers\.\d+\.", "layers.*.", key)


def moments(directory):
    """Pool layers of the same role, rounding only the compact source statistics."""
    groups = {}
    for key, tensor in load_file(directory / "model.safetensors").items():
        groups.setdefault(parameter_role(key), []).append(tensor)
    stats = {}
    for role, tensors in groups.items():
        std, mean = torch.std_mean(torch.stack(tensors).float(), correction=0)
        stats[role] = [float(f"{value:.5g}") for value in (mean, std)]
    return stats


def geometry(config, shape):
    """Vary depth and reduction width separately. Retain the GQA ratio."""
    cfg = dict(config, vocab_size=512, bos_token_id=1, eos_token_id=2)
    if shape == "deep":
        width = config["hidden_size"] // 8
        cfg.update(hidden_size=width)
        if "head_dim" in cfg:
            cfg["head_dim"] //= 8
        for key in (
            "intermediate_size",
            "block_dim",
            "conv_dim",
            "conv_dim_out",
            "block_ff_dim",
            "block_multiple_of",
        ):
            if key in cfg:
                cfg[key] //= 8
    elif shape == "wide":
        cfg["num_hidden_layers"] = 3
        if "full_attn_idxs" in cfg:
            cfg["full_attn_idxs"] = [i for i in cfg["full_attn_idxs"] if i < 3]
        if "max_window_layers" in cfg:
            cfg["max_window_layers"] = min(3, cfg["max_window_layers"])
    else:
        raise ValueError(shape)
    return cfg


def generate(profile, shape, directory):
    """Draw independent weights from per-role population moments. No tensor slices."""
    from tokenizers import Tokenizer, models

    config = geometry(profile["config"], shape)
    (directory / "config.json").write_text(json.dumps(config))
    vocab = {f"t{i}": i for i in range(config["vocab_size"])}
    Tokenizer(models.WordLevel(vocab, unk_token="t0")).save(str(directory / "tokenizer.json"))
    cfg = transformers.AutoConfig.from_pretrained(directory, local_files_only=True)
    with torch.device("meta"):
        model = transformers.AutoModelForCausalLM.from_config(cfg, attn_implementation="eager")
    generator = torch.Generator().manual_seed(SEED)
    values = {}
    for key, parameter in sorted(model.named_parameters()):
        if key == "lm_head.weight" and config.get("tie_word_embeddings", False):
            continue
        role = parameter_role(key)
        mean, sigma = profile["moments"][role]
        if parameter.ndim == 2 and role != "model.embed_tokens.weight":
            sigma *= math.sqrt(profile["config"]["hidden_size"] / config["hidden_size"])
        values[key] = (
            torch.empty(parameter.shape, dtype=torch.float32)
            .normal_(mean, sigma, generator=generator)
            .bfloat16()
        )
    save_file(values, directory / "model.safetensors", metadata={"format": "pt"})


def widen(source, directory):
    for file in source.glob("*.json"):
        shutil.copyfile(file, directory / file.name)
    tensors = load_file(source / "model.safetensors")
    if not tensors or any(t.dtype != torch.bfloat16 for t in tensors.values()):
        raise ValueError("controls require dense BF16 weights")
    save_file(
        {k: v.float() for k, v in tensors.items()}, directory / "model.safetensors", metadata={"format": "pt"}
    )


def reference_scores(source, family, prompt, continuation):
    # The independent FP32 gate retains all ordinary binding and execution checks.
    with torch.inference_mode():
        fp32 = checked_reference(
            {
                "family": family,
                "input": "text",
                "checkpoint": str(source),
                "prompt": prompt,
                "continuation": continuation,
                "prefill_positions": list(range(len(prompt))),
            }
        )
    return torch.tensor(fp32["rows"]), fp32["execution"]


def publisher_bf16(source, prompt, continuation):
    dtype = torch.bfloat16
    model, loading = transformers.AutoModelForCausalLM.from_pretrained(
        source,
        local_files_only=True,
        use_kernels=False,
        dtype=dtype,
        attn_implementation="eager",
        output_loading_info=True,
    )
    if (
        model.use_kernels
        or any(loading.values())
        or model.config._attn_implementation != "eager"
        or any(p.dtype != dtype or p.device.type != "cpu" for p in model.parameters())
    ):
        raise ValueError(f"incomplete publisher load for {dtype}: {loading}")
    with torch.inference_mode():
        replay = run_sequence(
            torch,
            model.eval(),
            torch.device("cpu"),
            prompt,
            continuation,
            True,
            require_cache_length=True,
            capture_all_prefill=True,
        )
    return torch.cat([replay.prefill_logits, replay.decode_logits])


def probes(args, shape):
    """Cover both short reductions and cached steps on either side of 128 positions."""
    if args.replay:
        yield "replay", args.prompt, args.continuation
        return
    yield "short", PROMPT, CONTINUATION
    if shape != "release":
        rng = random.Random(SEED)
        yield "long", [1] + [rng.randrange(3, 512) for _ in range(125)], CONTINUATION


def run_shape(args, case, profile, shape, root):
    """Share one generated artifact and its exact widening across all prompt lengths."""
    bundle = args.prepare or args.prepared
    directory = bundle / case["id"] / shape if bundle else root
    if args.prepare:
        directory.mkdir(parents=True)
    # A release bundle contains only hashes, provenance and scores.
    source = (root if shape == "release" else directory) / "source"
    if shape == "release":
        source.mkdir()
        release(case, profile, args.local_releases, source)
        names = profile["sha256"]
    else:
        if not args.prepared:
            source.mkdir()
            generate(profile, shape, source)
        names = ("model.safetensors", "config.json", "tokenizer.json")
    if set(p.name for p in source.iterdir()) != set(names):
        raise ValueError("unexpected calibration input files")
    files = {name: digest(source / name) for name in names}
    widened = root / "widened"
    records = []
    for probe, prompt, continuation in probes(args, shape):
        inputs = {
            "case": case["id"],
            "shape": shape,
            "profile": profile,
            "seed": SEED,
            "prompt": prompt,
            "continuation": continuation,
            "torch": torch.__version__.split("+")[0],
            "transformers": transformers.__version__,
            "files": files,
        }
        reference = directory / f"{probe}.safetensors"
        manifest = directory / f"{probe}.json"
        evidence = controls(args, case, inputs, source, reference, manifest)
        label = f"{case['id']} {shape} {probe}"
        if args.prepare:
            print(f"Prepared {label} {evidence['sha256']}", flush=True)
            continue
        if not records:
            widened.mkdir()
            widen(source, widened)
        record = measure(args, case, label, source, widened, reference, evidence, root)
        records.append(dict(probe=probe, prompt=prompt, continuation=continuation, **record))
    return records


def controls(args, case, inputs, source, reference, manifest):
    """Bind each pair of publisher runs to the exact inputs used for native replay."""
    prompt, continuation = inputs["prompt"], inputs["continuation"]
    if args.prepared:
        evidence = parse_document(manifest.read_bytes(), str(manifest))
        if (
            evidence["inputs"] != inputs
            or evidence["publisher"] != ["Darwin", "arm64"]
            or evidence["sha256"] != digest(reference)
        ):
            raise ValueError("calibration bundle differs from pinned inputs or scores")
    else:
        fp32, execution = reference_scores(source, case["family"], prompt, continuation)
        bf16 = publisher_bf16(source, prompt, continuation)
        save_file({"fp32": fp32, "bf16": bf16}, reference)
        evidence = {
            "inputs": inputs,
            "execution": execution,
            "publisher": [platform.system(), platform.machine()],
            "sha256": digest(reference),
        }
        if args.prepare:
            manifest.write_text(json.dumps(evidence, allow_nan=False))
    return evidence


def measure(args, case, label, source, widened, reference, evidence, root):
    prompt, continuation = evidence["inputs"]["prompt"], evidence["inputs"]["continuation"]
    required = {"widened_vs_fp32", "native_vs_fp32", "native_vs_bf16", "publisher_bf16_vs_fp32"}
    request = root / "request.json"
    request.write_text(
        json.dumps(
            {
                "family": case["family"],
                "checkpoint": str(source),
                "widened": str(widened),
                "reference": str(reference),
                "prompt": prompt,
                "continuation": continuation,
            }
        )
    )
    result = subprocess.run(
        [
            args.executable.resolve(),
            "--backend",
            args.backend,
            "--device",
            args.device,
            "--calibration",
            request,
        ],
        stdout=subprocess.PIPE,
        text=True,
        timeout=600,
        check=False,
    )
    reports = [line for line in result.stdout.splitlines() if line.startswith("CALIBRATION ")]
    if len(reports) != 1:
        raise ValueError(f"native probe exited {result.returncode} with {len(reports)} measurements")
    line = reports[0]
    measurements = parse_document(line.split(" ", 1)[1], "calibration report")
    if set(measurements) != required:
        raise ValueError("incomplete controls")
    for test, data in measurements.items():
        rows = data["rows"]
        if len(rows) != len(prompt) + len(continuation):
            raise ValueError("incomplete calibration rows")
        worst = max(r["numeric"]["relative_l2"] for r in rows)
        changes = sum(not r["argmax_match"] for r in rows)
        print(
            f"{label} {test} passed={data['passed']} max_l2={worst:.6%} changed_ids={changes}",
            flush=True,
        )
    passed = result.returncode == 0 and all(
        data["passed"] for key, data in measurements.items() if key != "publisher_bf16_vs_fp32"
    )
    return {
        "passed": passed,
        "measurements": measurements,
        "execution": evidence["execution"],
        "publisher": evidence["publisher"],
        "reference_sha256": evidence["sha256"],
        "sha256": evidence["inputs"]["files"]["model.safetensors"],
    }


def summarize(report, stream):
    print("### Precision calibration", file=stream)
    print("Each native mode uses its matching publisher. Publisher drift is diagnostic.", file=stream)
    print("\n| Case | Shape | Comparison | Passed | Worst relative L2 | Changed IDs |", file=stream)
    print("|---|---|---|---|---:|---:|", file=stream)
    for case in report["cases"]:
        prefix = f"| {case['id']} | {case['shape']} {case.get('probe', '')} |"
        if "error" in case:
            print(f"{prefix} Incomplete | No | — | — |", file=stream)
            continue
        for test, data in case["measurements"].items():
            worst = max(r["numeric"]["relative_l2"] for r in data["rows"])
            changes = sum(not r["argmax_match"] for r in data["rows"])
            print(f"{prefix} {test} | {data['passed']} | {worst:.5%} | {changes} |", file=stream)
    print(file=stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    bundles = parser.add_mutually_exclusive_group()
    bundles.add_argument("--prepare", type=Path, help="publish Apple CPU controls for independent replay")
    bundles.add_argument("--prepared", type=Path, help="replay an exact, precomputed publisher bundle")
    parser.add_argument("--backend")
    parser.add_argument("--device")
    parser.add_argument("--executable", type=Path)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--local-releases", type=Path, help="directory with a subdirectory per catalog ID")
    parser.add_argument("--replay", type=Path, help="override IDs from a checkpoint probe JSON")
    parser.add_argument("--plan", type=Path, help="run generated controls selected by a verified plan")
    parser.add_argument("--worktree", action="store_true", help="verify a local working-tree plan")
    parser.add_argument("--case", action="append", help="select one or more pinned catalog IDs")
    parser.add_argument("--shape", action="append", choices=["deep", "wide", "release"])
    args = parser.parse_args()
    native = (args.backend, args.device, args.executable, args.results)
    if args.prepare:
        if any(native) or (platform.system(), platform.machine()) != ("Darwin", "arm64"):
            parser.error("--prepare requires an Apple silicon CPU and takes no native replay options")
    elif not all(native):
        parser.error("native replay requires --backend, --device, --executable and --results")
    if args.replay:
        from reference_runner import read_probe

        replay = read_probe(args.replay)
        args.prompt = replay["input"]["token_ids"]
        args.continuation = replay["output"]["fed_token_ids"]
        if len(args.continuation) < 3:
            parser.error("calibration requires at least three cached steps")
    if args.worktree and not args.plan:
        parser.error("--worktree requires --plan")
    if args.plan and (args.case or args.shape or args.replay):
        parser.error("--plan runs both generated shapes with fixed inputs and cannot be filtered")
    shapes = ("deep", "wide") if args.plan else args.shape or ("deep", "wide", "release")
    profiles = parse_document(Path(__file__).with_name("calibration.json").read_bytes(), "profiles")
    catalog = read_catalog(parse_document((ROOT / CATALOG).read_bytes(), CATALOG))
    cases = {c["id"]: c for c in catalog["cases"]}
    if (
        not profiles
        or set(profiles) != set(catalog["bf16_default_cases"])
        or any(key not in profiles for key in args.case or [])
    ):
        parser.error("select calibration cases from " + ", ".join(profiles))
    selected = args.case or list(profiles)
    if args.plan:
        from run import verify_plan

        plan = verify_plan(args.plan.read_bytes(), worktree=args.worktree)
        selected = [c["id"] for c in plan["cases"] if c["calibration"]]
        if not selected:
            print("No dense precision controls selected")
            return 0
    os.environ.setdefault("MLX_ENABLE_TF32", "0")
    check_versions()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    if args.prepare:
        for key in selected:
            for shape in shapes:
                with tempfile.TemporaryDirectory() as work:
                    run_shape(args, cases[key], profiles[key], shape, Path(work))
        return 0
    args.results.mkdir(parents=True, exist_ok=True)
    report = {
        "backend": args.backend,
        "device": args.device,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "seed": SEED,
        "activation_precisions": ["fp32", "bf16"],
        "cases": [],
    }
    output = args.results / "calibration.json"
    inputs = [args.executable, Path(__file__).with_name("calibration.json")]
    if args.replay:
        inputs.append(args.replay)
    check_outputs(inputs, [output])
    output.unlink(missing_ok=True)
    report["selected"] = selected
    report["shapes"] = shapes
    for key in selected:
        case = cases[key]
        for shape in shapes:
            with tempfile.TemporaryDirectory() as work:
                try:
                    records = run_shape(args, case, profiles[key], shape, Path(work))
                except Exception as error:  # noqa: BLE001 - record publisher errors and finish other controls
                    traceback.print_exc()
                    records = [{"passed": False, "error": str(error)}]
                for record in records:
                    report["cases"].append(dict(id=key, shape=shape, sources=case["sources"], **record))
    with tempfile.NamedTemporaryFile(mode="w", dir=args.results, delete=False) as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(output)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(summary).open("a") as stream:
            summarize(report, stream)
    return int(not all(item["passed"] for item in report["cases"]))


if __name__ == "__main__":
    raise SystemExit(main())
