"""Replay a Qwen3 checkpoint_probe sequence with eager FP32 publisher equations."""

import argparse
import json
import sys
from pathlib import Path

import torch
import transformers
from safetensors.torch import save_file

from reference_runner import run_sequence


def load_gguf(path, sha256):
    root = Path(__file__).resolve().parent
    sys.path[:0] = [
        str(root / "generated_checkpoints"),
        str(root.parent / "oi-kit-inference-evaluation" / "scripts"),
    ]
    from gguf_fp32_reference import decode_fp32, open_pinned_gguf
    from gguf_text import translate

    reader = open_pinned_gguf(path, sha256)
    if reader.fields["general.architecture"].contents() != "qwen3":
        raise ValueError("expected a dense Qwen3 conversion")
    tensors = {t.name: torch.from_numpy(decode_fp32(t)) for t in reader.tensors}
    if len(tensors) != len(reader.tensors):
        raise ValueError("duplicate tensor name")
    config, state = translate(reader, tensors, "qwen3")
    if config["tie_word_embeddings"]:
        state["lm_head.weight"] = state["model.embed_tokens.weight"]
    model = transformers.AutoModelForCausalLM.from_config(
        transformers.Qwen3Config(**config), attn_implementation="eager", dtype=torch.float32
    )
    model.load_state_dict(state, strict=True, assign=True)
    return model


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gguf-sha256")
    args = parser.parse_args()
    scores = args.output.with_suffix(".safetensors")
    report = args.output.with_suffix(".json")
    if scores.exists() or report.exists():
        parser.error("choose an unused reference output stem")
    if args.gguf_sha256:
        model = load_gguf(args.model, args.gguf_sha256)
    else:
        model = transformers.Qwen3ForCausalLM.from_pretrained(
            args.model, local_files_only=True, attn_implementation="eager", dtype=torch.float32
        )
    if any(t.dtype != torch.float32 for t in model.parameters()):
        raise ValueError("expected FP32 parameters")
    probe = json.loads(args.probe.read_text())
    prompt = probe["input"]["token_ids"]
    fed = probe["output"]["fed_token_ids"]
    result = run_sequence(
        torch, model.eval(), torch.device("cpu"), prompt, fed, True, require_cache_length=True
    )
    manifest = {
        "input": {"token_ids": prompt},
        "output": {
            "tensor_file": scores.name,
            "fed_token_ids": fed,
            "greedy_token_ids": result.greedy_token_ids,
        },
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gguf_sha256": args.gguf_sha256,
    }
    save_file(
        {"prefill.logits": result.prefill_logits, "decode.logits": result.decode_logits},
        scores,
    )
    report.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
