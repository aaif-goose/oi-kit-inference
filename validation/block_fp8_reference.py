"""FP32 CPU reference of an E4M3 block-FP8 Qwen3.5/3.8 hybrid, and the text-only view ROCm loads.

`run` builds Transformers' `Qwen3_5ForCausalLM` from the checkpoint's text
configuration in FP32 with eager attention and replaces every block-FP8
linear by `F.linear(round_rows(x), e4m3 * scale)` in FP32: the weight decoded
per 128 x 128 block, and the shared block-FP8 activation rounding written
with torch's own `float8_e4m3fn` cast. Every language-model tensor of the
shards the index names is consumed exactly once; vision and MTP tensors are
not executed. Shards are checked against a `sha256sum` file first. The
prefill rows and the teacher-forced cached decode rows are written with
`reference_runner.run_sequence`.

`text-view` writes a text-only view of a conditional-generation release
whose configuration, index and shard names a `sha256sum` file pins:
hard links to its layer shards and tokenizer files, the language-model
tensors of `outside.safetensors` with their bytes unchanged, the text
configuration at top level (`qwen3_5_text`, with the release's
`quantization_config`) and, unless `--keep-mtp`, no MTP layer.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

EDGE = 128


def round_rows(x):
    flat = x.reshape(-1, x.shape[-1]).to(torch.float32)
    if not torch.isfinite(flat).all():
        raise ValueError("block-FP8 activation must be finite")
    out = torch.empty_like(flat)
    for start in range(0, flat.shape[1], EDGE):
        block = flat[:, start:start + EDGE]
        scale = torch.clamp(block.abs().amax(dim=1, keepdim=True), min=1e-4) / 448.0
        code = torch.clamp(block / scale, -448.0, 448.0).to(torch.float8_e4m3fn)
        out[:, start:start + EDGE] = code.to(torch.float32) * scale
    return out.reshape(x.shape)


class BlockFp8Linear(torch.nn.Module):
    def __init__(self, codes, scales, round_inputs):
        super().__init__()
        self.codes, self.scales, self.round_inputs = codes, scales.to(torch.float32), round_inputs

    def forward(self, x):
        rows, columns = self.codes.shape
        scale = self.scales.repeat_interleave(EDGE, 0)[:rows]
        scale = scale.repeat_interleave(EDGE, 1)[:, :columns]
        x = x.to(torch.float32)
        weight = self.codes.to(torch.float32) * scale
        return F.linear(round_rows(x) if self.round_inputs else x, weight)


def manifest(sha256_file):
    pins = {}
    for line in Path(sha256_file).read_text().splitlines():
        digest, name = line.split()
        pins[name.lstrip("*")] = digest
    return pins


def pinned_names(pins, names):
    """`names` (from the checkpoint, untrusted) if each is a plain file name
    the manifest pins; nothing is read or written otherwise."""
    for name in names:
        if Path(name).name != name or name in ("", ".", "..") or name not in pins:
            raise SystemExit(f"{name!r} is not a file name the manifest pins")
    return names


def verified(model, pins, names):
    for name in pinned_names(pins, names):
        digest = hashlib.sha256()
        with open(model / name, "rb") as source:
            for chunk in iter(lambda: source.read(1 << 24), b""):
                digest.update(chunk)
        if pins[name] != digest.hexdigest():
            raise SystemExit(f"SHA-256 mismatch for {name}")
    return {name: pins[name] for name in names}


def run(args):
    import transformers
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    from validation.reference_runner import run_sequence

    model_dir = Path(args.model)
    pins = manifest(args.sha256)
    digests = verified(model_dir, pins, ["config.json", "model.safetensors.index.json"])
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    shards = sorted(set(index.values()))
    digests.update(verified(model_dir, pins, shards))
    config = json.loads((model_dir / "config.json").read_text())
    text = dict(config.get("text_config", config))
    text.pop("quantization_config", None)
    text.update(model_type="qwen3_5_text", mtp_num_hidden_layers=0)
    config = transformers.Qwen3_5TextConfig(**text)
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = qwen.Qwen3_5ForCausalLM(config)

    def target(name):
        if name == "lm_head.weight":
            return name
        if name.startswith("model.language_model."):
            return "model." + name[len("model.language_model."):]
        return None

    handles = {shard: safe_open(model_dir / shard, "pt") for shard in shards}
    state, linears, used = {}, {}, set()
    for name, shard in sorted(index.items()):
        key = target(name)
        if key is None or name.endswith(".weight_scale_inv"):
            continue
        tensor = handles[shard].get_tensor(name)
        used.add(name)
        if tensor.dtype == torch.float8_e4m3fn:
            scale = name + "_scale_inv"
            linears[key[: -len(".weight")]] = (tensor, handles[index[scale]].get_tensor(scale))
            used.add(scale)
        else:
            state[key] = tensor.to(torch.float32)
    expected = {name for name in index if target(name) is not None}
    if used != expected:
        raise SystemExit(f"unconsumed or unexpected tensors: {sorted(expected ^ used)[:8]}")
    for path, (codes, scales) in linears.items():
        parent, child = path.rsplit(".", 1)
        old = getattr(model.get_submodule(parent), child)
        if old.bias is not None or tuple(old.weight.shape) != tuple(codes.shape):
            raise SystemExit(f"{path} differs from the configured linear")
        replacement = BlockFp8Linear(codes, scales, not args.no_round)
        setattr(model.get_submodule(parent), child, replacement)
    model = model.to_empty(device="cpu")
    for path, (codes, scales) in linears.items():
        parent, child = path.rsplit(".", 1)
        module = getattr(model.get_submodule(parent), child)
        module.codes, module.scales = codes, scales.to(torch.float32)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    buffers = {name for name, _ in model.named_buffers()}
    if unexpected or [name for name in missing if name not in buffers]:
        raise SystemExit(f"parameter mismatch: {missing} {unexpected}")
    rotary = model.model.rotary_emb
    rotary.inv_freq, rotary.attention_scaling = rotary.compute_default_rope_parameters(config)
    rotary.original_inv_freq = rotary.inv_freq
    model.eval()
    prompt = [int(token) for token in args.prompt.split(",")]
    fed = [int(token) for token in args.fed.split(",")] if args.fed else []
    torch.set_num_threads(args.threads)
    with torch.inference_mode():
        result = run_sequence(torch, model, torch.device("cpu"), prompt, fed, capture=True)
        prefill = model(
            input_ids=torch.tensor([prompt]),
            attention_mask=torch.ones(1, len(prompt), dtype=torch.long),
        ).logits[0].float().contiguous()
    if not torch.equal(result.prefill_logits[0], prefill[-1]):
        raise SystemExit("run_sequence's prefill row differs from the full forward")
    decode = result.decode_logits.contiguous()
    save_file({"prefill.logits": prefill, "decode.logits": decode}, args.out)
    Path(args.out + ".json").write_text(json.dumps({
        "input": prompt, "fed": fed, "greedy": result.greedy_token_ids,
        "round_activations": not args.no_round, "block_fp8_linears": len(linears),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "sha256": digests,
    }, indent=1))
    print("greedy", result.greedy_token_ids)


def text_view(args):
    from safetensors import safe_open
    from safetensors.torch import save_file

    source, target = Path(args.source), Path(args.target)
    pins = manifest(args.sha256)
    verified(source, pins, ["config.json", "model.safetensors.index.json"])
    config = json.loads((source / "config.json").read_text())
    text = dict(config["text_config"], model_type="qwen3_5_text")
    text["architectures"] = ["Qwen3_5ForCausalLM"]
    if "quantization_config" in config:
        text["quantization_config"] = config["quantization_config"]
    if not args.keep_mtp:
        text["mtp_num_hidden_layers"] = 0
    index = json.loads((source / "model.safetensors.index.json").read_text())
    keep = {
        name: shard for name, shard in index["weight_map"].items()
        if not name.startswith("model.visual") and (args.keep_mtp or not name.startswith("mtp."))
    }
    pinned_names(pins, sorted(set(keep.values())))
    target.mkdir()
    (target / "config.json").write_text(json.dumps(text, indent=2))
    index_text = json.dumps({"weight_map": keep}, indent=2)
    (target / "model.safetensors.index.json").write_text(index_text)
    for shard in sorted(set(keep.values())):
        if shard == "outside.safetensors":
            names = sorted(name for name, member in keep.items() if member == shard)
            with safe_open(source / shard, "pt") as handle:
                save_file({name: handle.get_tensor(name) for name in names}, target / shard)
        else:
            os.link(source / shard, target / shard)
    for entry in source.iterdir():
        if entry.is_file() and entry.suffix != ".safetensors" and entry.name not in (
            "config.json", "model.safetensors.index.json",
            "preprocessor_config.json", "video_preprocessor_config.json",
        ):
            os.link(entry, target / entry.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    reference = commands.add_parser("run")
    reference.add_argument("model")
    reference.add_argument("sha256")
    reference.add_argument("--prompt", required=True)
    reference.add_argument("--fed", default="")
    reference.add_argument("--out", required=True)
    reference.add_argument("--no-round", action="store_true", help="omit the activation rounding")
    reference.add_argument("--threads", type=int, default=16)
    view = commands.add_parser("text-view")
    view.add_argument("source")
    view.add_argument("sha256")
    view.add_argument("target")
    view.add_argument("--keep-mtp", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    run(args) if args.command == "run" else text_view(args)


if __name__ == "__main__":
    main()
