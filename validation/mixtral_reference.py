"""Eager FP32 Mixtral reference with on-demand expert expansion."""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import MixtralConfig, MixtralForCausalLM
from transformers.initialization import no_init_weights

from reference_runner import compare_rows, run_sequence
from streamed_experts import ExpertBank, load_streamed, streamed_gguf_experts


def gguf_model(directory, pool):
    sys.path.insert(0, str(Path(__file__).parent / "generated_checkpoints"))
    sys.path.insert(0, str(Path(__file__).parents[1] / "oi-kit-inference-evaluation/scripts"))
    from gguf_fp32_reference import decode_fp32, open_pinned_gguf
    from gguf_text import translate

    def decode(tensor):
        # Independent GGML blocks can be grouped into longer rows to reduce
        # Python overhead. Keep every original row boundary block-aligned.
        if len(tensor.shape) != 2 or tensor.data.dtype != np.uint8 or tensor.shape[1] % 32:
            return decode_fp32(tensor)
        width, rows = map(int, tensor.shape)
        result = np.empty((rows, width), dtype=np.float32)

        def chunk(start):
            data = tensor.data[start:start + 512]
            grouped = data.reshape(len(data) // 32, -1)
            part = tensor._replace(data=grouped, shape=(width * 32, len(grouped)))
            result[start:start + len(data)] = decode_fp32(part).reshape(len(data), width)

        list(pool.map(chunk, range(0, rows, 512)))
        return result

    releases = json.loads(Path(__file__).with_name("mixtral.json").read_text())
    layouts = (
        entry["files"]
        for release in releases.values()
        for key, entry in release.items()
        if key.endswith("gguf")
    )
    matches = [files for files in layouts if all((directory / f).is_file() for f in files)]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one pinned GGUF release under {directory}")
    raw, experts, metadata = {}, {}, None
    for filename, digest in matches[0].items():
        reader = open_pinned_gguf(directory / filename, digest)
        if metadata is None:
            metadata = reader
        for tensor in reader.tensors:
            if tensor.name in raw or tensor.name in experts:
                raise ValueError(f"duplicate {tensor.name}")
            if tensor.name.endswith("_exps.weight") or tensor.name.startswith("blk.") and any(
                f".ffn_{field}." in tensor.name for field in ("gate", "up", "down")
            ):
                experts[tensor.name] = tensor
            else:
                raw[tensor.name] = torch.from_numpy(decode(tensor))
    config, state = translate(metadata, raw, "mixtral")
    config = MixtralConfig(**config)
    if "blk.0.ffn_gate.0.weight" in experts:
        banks = individual_experts(
            config, experts,
            lambda layer, expert, field: f"blk.{layer}.ffn_{field}.{expert}.weight",
            lambda t: torch.from_numpy(decode(t)),
        )
        if experts:
            raise ValueError(f"unbound GGUF expert weights: {list(experts)[:3]}")
    else:
        banks = streamed_gguf_experts(experts, "model.", decoder=decode)
    return config, state, banks


def safetensors_model(directory, start=0, end=None):
    config = MixtralConfig.from_pretrained(directory, local_files_only=True)
    depth = config.num_hidden_layers
    end = depth if end is None else end
    if not 0 <= start < end <= depth:
        raise ValueError(f"invalid layer range [{start}, {end}) for {depth} layers")
    config.num_hidden_layers = end - start
    state = {}
    for path in sorted(directory.glob("model*.safetensors")):
        for name, value in load_file(path).items():
            key = name.replace(".block_sparse_moe.", ".mlp.")
            if key.startswith("model.layers."):
                layer = int(key.split(".")[2])
                if not 0 <= layer < depth:
                    raise ValueError(f"unexpected layer {layer}")
                if not start <= layer < end:
                    continue
                key = key.replace(f"layers.{layer}.", f"layers.{layer - start}.")
            elif key == "model.embed_tokens.weight":
                if start:
                    continue
            elif end != depth:
                continue
            if key in state:
                raise ValueError(f"duplicate {key}")
            state[key] = value
    names = {"gate": "w1", "down": "w2", "up": "w3"}
    banks = individual_experts(
        config, state,
        lambda layer, expert, field: f"model.layers.{layer}.mlp.experts.{expert}.{names[field]}.weight",
        lambda t: t.float(),
    )
    return config, {k: v.float() for k, v in state.items()}, banks


def individual_experts(config, state, key, decode):
    banks = {}
    for layer in range(config.num_hidden_layers):
        root = f"model.layers.{layer}.mlp.experts"
        for field, names in [("gate_up_proj", ("gate", "up")), ("down_proj", ("down",))]:
            parts = [
                [state.pop(key(layer, j, name)) for name in names]
                for j in range(config.num_local_experts)
            ]
            shape = (config.hidden_size, config.intermediate_size)
            if field == "gate_up_proj":
                shape = shape[::-1]
            for group in parts:
                for t in group:
                    actual = tuple(t.shape) if torch.is_tensor(t) else tuple(reversed(t.shape))
                    if actual != shape:
                        raise ValueError(f"invalid {root} {field} shape {actual}, expected {shape}")
            banks[f"{root}.{field}"] = ExpertBank(
                (len(parts), len(names) * shape[0], shape[1]),
                lambda index, parts=parts: torch.cat([decode(t) for t in parts[index]]),
            )
    return banks


class StageInputs(torch.nn.Module):
    """Replay the preceding stage's full prompt and one hidden row per cached step."""

    def __init__(self, previous):
        super().__init__()
        self.steps = iter([previous.prefill_logits[None], *previous.decode_logits[:, None, None]])

    def forward(self, token_ids):
        hidden = next(self.steps)
        if hidden.shape[:2] != token_ids.shape:
            raise ValueError("stage input and token paths disagree")
        return hidden


def run_stage(weights, ids, continuation, previous=None, final=True):
    config, state, banks = weights
    config._attn_implementation = config._experts_implementation = "eager"
    with no_init_weights():
        model = MixtralForCausalLM(config)
    if previous is not None:
        model.model.embed_tokens = StageInputs(previous)
    if not final:
        # Return the residual stream before final normalization and projection.
        model.model.norm = torch.nn.Identity()
        model.lm_head = torch.nn.Identity()
    load_streamed(model, state, banks)
    return run_sequence(torch, model.eval(), torch.device("cpu"), ids, continuation, True,
                        require_cache_length=True, capture_all_prefill=not final)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--stage-boundaries", type=int, nargs="+", default=[],
                        help="Split the SafeTensors reference before these zero-based layers")
    args = parser.parse_args()
    ids, continuation = [1, 3, 1212, 4242, 4], [1024, 4321, 1234]
    torch.set_num_threads(8)
    if (args.checkpoint / "config.json").is_file() and not list(args.checkpoint.glob("*.gguf")):
        result = None
        start = 0
        for end in [*args.stage_boundaries, None]:
            weights = safetensors_model(args.checkpoint, start, end)
            vocab_size = weights[0].vocab_size
            result = run_stage(weights, ids, continuation, result, final=end is None)
            del weights
            start = end
    else:
        if args.stage_boundaries:
            parser.error("--stage-boundaries requires SafeTensors")
        with ThreadPoolExecutor(12) as pool:
            weights = gguf_model(args.checkpoint, pool)
            vocab_size = weights[0].vocab_size
            result = run_stage(weights, ids, continuation)
    rows = {
        "prefill.logits": result.prefill_logits,
        "decode.logits": result.decode_logits,
        "output.greedy_token_ids": torch.tensor(result.greedy_token_ids),
    }
    save_file(rows, args.output)
    if args.probe:
        actual = load_file(args.probe)
        if actual["input.token_ids"].tolist() != ids or actual["output.fed_token_ids"].tolist() != continuation:
            raise ValueError("probe and reference token paths disagree")
        if not compare_rows("text", actual, rows, vocab_size):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
