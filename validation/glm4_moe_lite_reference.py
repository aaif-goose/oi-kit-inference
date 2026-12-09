"""Compare a pinned GLM-4.7-Flash artifact using the workspace parity runner."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys


FIXTURES = Path(__file__).parent / "fixtures" / "glm-4.7-flash"
PROMPT = [154822, 154824, 9707, 11, 220]
DECODE = "15,16,17"


def verify(root, files):
    for entry in files:
        path = root / entry["file"]
        if path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Incorrect size for {path}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != entry["sha256"]:
            raise ValueError(f"Incorrect SHA-256 for {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Official directory or first GGUF shard")
    parser.add_argument("output", type=Path, help="Fresh output directory outside the checkout")
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--parity", type=Path, required=True)
    parser.add_argument("--prediction-probe", type=Path,
                        help="embedded_prediction_probe for the official checkpoint")
    parser.add_argument("--gguf-reference", type=Path, help="gguf_reference built with llama.cpp b13045")
    parser.add_argument("--reference-device", default="cpu")
    args = parser.parse_args()
    model = args.checkpoint.resolve()
    gguf = model.is_file()
    manifest = json.loads((FIXTURES / ("gguf-sources.json" if gguf else "official-sources.json")).read_text())
    quantized = False
    if gguf:
        if not args.gguf_reference:
            parser.error("GGUF comparisons require --gguf-reference")
        entry = next((row for row in manifest["files"] if Path(row["file"]).name == model.name), None)
        if entry is None:
            parser.error("Filename is absent from the pinned Unsloth release")
        quantized = bool(set(entry["tensor_types"]) - {"BF16", "F16", "F32"})
        relative = Path(entry["file"])
        if relative.parent == Path("."):
            verify(model.parent, [entry])
        else:
            if "00001-of-" not in model.name:
                parser.error("Supply the first shard of a split model")
            shards = [dict(row, file=Path(row["file"]).name) for row in manifest["files"]
                      if Path(row["file"]).parent == relative.parent]
            verify(model.parent, shards)
    else:
        if not args.prediction_probe:
            parser.error("The official checkpoint requires --prediction-probe")
        if version("transformers") != "5.24.1":
            parser.error("The official reference requires transformers==5.24.1")
        verify(model, manifest["files"])
    args.output.mkdir(parents=True, exist_ok=False)
    failures = []
    for name, prompt, forced in [(str(n), PROMPT[:n], DECODE) for n in (1, 3, 5)] + [
        ("greedy", [1, 2, 3], None)
    ]:
        tokens = ",".join(map(str, prompt))
        actual = args.output / f"oi-{name}"
        reference = args.output / f"reference-{name}"
        decode = ["--teacher-forced-ids", forced] if forced else ["--decode-steps", "7"]
        subprocess.run([args.probe, "--model", model, "--input-ids", tokens, *decode,
                        "--warmup-runs", "0", "--output", actual], check=True)
        output = json.loads(actual.with_suffix(".json").read_text())["output"]
        history = ",".join(map(str, output["fed_token_ids"]))
        if gguf:
            subprocess.run([args.gguf_reference, model, reference.with_suffix(".safetensors"),
                            tokens, history, args.reference_device], check=True)
        else:
            subprocess.run([sys.executable, Path(__file__).with_name("reference_runner.py"),
                            "--probe", actual.with_suffix(".json"), "--model", model,
                            "--device", args.reference_device, "--dtype", "bfloat16",
                            "--attn-implementation", "eager", "--output", reference], check=True)
        parity_path = args.output / f"parity-{name}.json"
        result = subprocess.run([args.parity, "--actual", actual.with_suffix(".json"),
                        "--reference", reference.with_suffix(".json"),
                        "--relative-l2-max", "0.05" if quantized else "0.02",
                        "--cosine-similarity-min", "0.995" if quantized else "0.999",
                        "--top-k", "5", "--top-k-overlap-min", "3" if quantized else "4",
                        "--output", parity_path])
        report = json.loads(parity_path.read_text())
        if result.returncode and (result.returncode != 1 or report["passed"]):
            result.check_returncode()
        if not report["passed"]:
            failures.append(f"score comparison failed in case {name}")

        actual_ids = output["greedy_token_ids"]
        expected_ids = json.loads(reference.with_suffix(".json").read_text())["output"]["greedy_token_ids"]
        if actual_ids != expected_ids:
            failures.append(f"greedy IDs differ in case {name}: {actual_ids} != {expected_ids}")

    if not gguf:
        output = args.output / "prediction"
        subprocess.run([args.prediction_probe, model, ",".join(map(str, PROMPT)), output], check=True)
        result = subprocess.run([sys.executable, Path(__file__).with_name("glm4_moe_lite_prediction.py"),
                                 model, output, "--device", args.reference_device])
        prediction = json.loads((output / "prediction-parity.json").read_text())
        if result.returncode and (result.returncode != 1 or prediction["passed"]):
            result.check_returncode()
        if not prediction["passed"]:
            failures.append("embedded prediction comparison failed")
    (args.output / "result.json").write_text(json.dumps({
        "passed": not failures, "failures": failures,
    }, indent=2) + "\n")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
