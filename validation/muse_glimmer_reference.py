"""Compare a released Glimmer 1.5 checkpoint_probe run to eager CPU FP32.

Use the generated-checkpoint reference environment. The model is allocated on
meta and bound by assignment to avoid a second copy of the decoded 30B weights.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForImageTextToText

sys.path.insert(0, str(Path(__file__).parent / "generated_checkpoints"))
import assistant_reference
import gguf_text
import glimmer_packed
import publisher

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "oi-kit-inference-evaluation/scripts"))
from gguf_fp32_reference import decode_fp32, open_pinned_gguf

INVENTORY = json.loads(Path(__file__).with_name("muse_glimmer_inventory.json").read_text())
GGUF_RELEASE = "meta-models/Muse-Glimmer-1.5-30B-GGUF"


def read_gguf(path):
    """Authenticate and densely decode each published target, projector or assistant."""
    digest = INVENTORY[GGUF_RELEASE]["files"][path.name]["sha256"]
    reader = open_pinned_gguf(path, digest)
    tensors = {}
    for tensor in reader.tensors:
        if tensor.name in tensors:
            raise ValueError(f"duplicate GGUF tensor {tensor.name}")
        tensors[tensor.name] = torch.from_numpy(decode_fp32(tensor))
    return reader, tensors


def identify_release(path, *, assistant=False):
    if path.is_file():
        # The shared reader checks the file digest when it opens each GGUF.
        release = INVENTORY[GGUF_RELEASE]
        if path.name not in release["files"] or not path.name.startswith("dflash-" if assistant else "Muse-"):
            raise ValueError(f"unexpected Glimmer GGUF role or filename for {path}")
        print(GGUF_RELEASE, release["revision"], flush=True)
        return GGUF_RELEASE
    for name, release in INVENTORY.items():
        if name == GGUF_RELEASE or name.endswith("-assistant") != assistant:
            continue
        files = {path / key: entry for key, entry in release["files"].items()}
        if not all(file.is_file() and file.stat().st_size == data["bytes"] for file, data in files.items()):
            continue
        for file, data in files.items():
            if "sha256" in data:
                with file.open("rb") as source:
                    valid = hashlib.file_digest(source, "sha256").hexdigest() == data["sha256"]
            else:
                blob = file.read_bytes()
                valid = hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest() == data["git_blob"]
            if not valid:
                raise ValueError(f"release digest mismatch for {file}")
        print(name, release["revision"], flush=True)
        return name.removesuffix("-assistant")
    raise ValueError(f"no complete Glimmer 1.5 artifact in {path}")


def load_target(path, *, media=False):
    release = identify_release(path)
    policy = None
    if path.is_file() and media:
        import gguf_image

        (outer, weights), _ = gguf_image.translate(path, "muse_glimmer", read_gguf)
        config = outer["text_config"]
    elif path.is_file():
        config, weights = gguf_text.translate(*read_gguf(path), "muse_glimmer")
    else:
        outer, raw = publisher.safetensors(path)
        config = outer["text_config"]
        for key in list(raw):
            if not media and key.startswith("model.vision"):
                del raw[key]
        policy = publisher.glimmer_policy("muse_glimmer", raw, outer.get("quantization_config"))
        weights = publisher.convert_weights(raw, config, None)
        if media:
            weights.update({k: v for k, v in raw.items() if k.startswith("model.vision")})
        del raw
        for key in list(weights):
            weights[key] = weights[key].float()
    residuals = publisher.muse_weights(config, weights)
    if media:
        import publisher_sources

        cfg = AutoConfig.for_model("muse_glimmer", **{
            k: outer[k] for k in ("text_config", "vision_config", "image_token_id", "video_token_id",
                                  "out_hidden_size", "projector_hidden_size", "projector_hidden_act") if k in outer
        })
        factory = publisher_sources.glimmer15("modeling").MuseGlimmerForConditionalGeneration._from_config
    else:
        cfg = AutoConfig.for_model("muse_glimmer", text_config=config, out_hidden_size=config["hidden_size"])
        factory = AutoModelForImageTextToText.from_config
    with torch.device("meta"):
        model = factory(cfg, attn_implementation="eager")
    if media:
        for name in ("vision_tower", "vision_adapter", "vision_projection"):
            prefix = f"model.{name}."
            state = {k.removeprefix(prefix): weights.pop(k) for k in list(weights) if k.startswith(prefix)}
            publisher.bindings.load(getattr(model.model, name), state, assign=True)
        tower = model.model.vision_tower
        tower.rotary_emb = type(tower.rotary_emb)(tower.config)
    else:
        model.model.vision_tower = model.model.vision_adapter = model.model.vision_projection = None
    publisher.bindings.load(model.lm_head, {"weight": weights.pop("lm_head.weight")}, assign=True)
    text = model.model.language_model
    publisher.bindings.load(text, {k.removeprefix("model."): v for k, v in weights.items()}, assign=True)
    publisher.muse_residual_inputs(text, residuals)
    # Rotary frequencies are non-persistent buffers, absent from the source.
    text.rotary_emb = type(text.rotary_emb)(text.rotary_emb.config)
    return release, glimmer_packed.bind(model.eval(), policy)


@torch.inference_mode()
def compare(probe, atol, draft, capture):
    report = json.loads(probe.read_text())
    output = report["output"]
    observed = load_file(probe.with_name(output["tensor_file"]))
    prepared = report["input"].get("prepared_reference")
    inputs = {}
    if prepared:
        import muse_glimmer_media

        if draft:
            raise ValueError("the selector comparison requires a text prompt")
        inputs = muse_glimmer_media.replay(
            Path(prepared), report["input"]["token_ids"], output["fed_token_ids"]
        )
    release, model = load_target(Path(report["model"]["checkpoint_path"]), media=bool(prepared))
    run = publisher.run_sequence(
        torch, model, torch.device("cpu"), report["input"]["token_ids"], output["fed_token_ids"],
        capture=True, require_cache_length=True, capture_all_prefill=True, prefill_kwargs=inputs,
    )
    native = torch.cat([observed["prefill.logits"], observed["decode.logits"]]).float()
    reference = torch.cat([run.prefill_logits[-1:], run.decode_logits])
    if native.shape != reference.shape or native.shape[0] < 4:
        raise ValueError(f"expected matching prefill and cached rows, got {native.shape} and {reference.shape}")
    error = native - reference
    print(json.dumps({
        "width": native.shape[1], "native": native.argmax(-1).tolist(),
        "reference": reference.argmax(-1).tolist(), "max_abs": error.abs().amax(-1).tolist(),
        "rmse": error.square().mean(-1).sqrt().tolist(),
    }))
    torch.testing.assert_close(native.argmax(-1), reference.argmax(-1))
    torch.testing.assert_close(native, reference, rtol=0, atol=atol)
    if draft is not None:
        if identify_release(draft, assistant=True) != release:
            raise ValueError("draft and target belong to different releases")
        compare_verification(capture, reference, atol)
        compare_block(model, draft, capture, report["input"]["token_ids"], atol)


def captured(directory, rows):
    return torch.stack([
        torch.frombuffer(bytearray((directory / row["file"]).read_bytes()), dtype=torch.float32)
        for row in rows
    ])


def compare_verification(directory, reference, atol):
    data = json.loads((directory / "predictions.json").read_text())
    rows = [row for row in data["rows"] if row["role"] == "target"][:len(reference)]
    if [row["position"] for row in rows] != list(range(len(reference))):
        raise ValueError("missing target verification positions")
    native = captured(directory, rows)
    if data["committed_ids"][:len(reference)] != reference.argmax(-1).tolist():
        raise ValueError("speculative commitments differ from ordinary greedy IDs")
    print(json.dumps({"verification_max_abs": (native - reference).abs().max().item()}))
    torch.testing.assert_close(native.argmax(-1), reference.argmax(-1))
    torch.testing.assert_close(native, reference, rtol=0, atol=atol)


def compare_block(model, draft, directory, prompt, atol):
    """Check all sixteen selected scores per position of the first three-proposal block."""
    data = json.loads((directory / "predictions.json").read_text())
    if data["prompt_ids"] != prompt:
        raise ValueError("different probe and draft prompts")
    proposals = [row for row in data["rows"] if row["role"] == "draft"][:3]
    if [row["position"] for row in proposals] != [1, 2, 3]:
        raise ValueError("expected three draft predictions after the initial anchor")
    native = captured(directory, proposals)
    if not (torch.isfinite(native).sum(-1) == 16).all():
        raise ValueError("expected 16 candidate scores per row")
    tokens = [data["committed_ids"][0], *native.argmax(-1).tolist()]
    if draft.is_file():
        rows = assistant_reference.dflash(
            model, "muse_glimmer", *read_gguf(draft), prompt, tokens, 3
        )
    else:
        rows = assistant_reference.glimmer_dflash2(
            model, *publisher.safetensors(draft), prompt, tokens, 3
        )
    reference = torch.tensor([[v if v is not None else -torch.inf for v in row] for row in rows])
    finite = reference.isfinite()
    torch.testing.assert_close(native.isfinite(), finite)
    print(json.dumps({
        "anchor": tokens[0], "draft": tokens[1:], "reference": reference.argmax(-1).tolist(),
        "selector_max_abs": (native[finite] - reference[finite]).abs().max().item(),
    }))
    torch.testing.assert_close(native.argmax(-1), reference.argmax(-1))
    torch.testing.assert_close(native, reference, rtol=0, atol=atol)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("--atol", type=float, required=True)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    if (args.draft is None) != (args.capture is None):
        parser.error("--draft and --capture must be supplied together")
    compare(args.probe, args.atol, args.draft, args.capture)
