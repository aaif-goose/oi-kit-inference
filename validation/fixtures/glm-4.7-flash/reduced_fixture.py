"""Generate the reduced BF16 target and embedded prediction checkpoint outside the repository."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import shutil

from safetensors.torch import save_file
import torch
from transformers import Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM


def make_fixture(sidecars, output):
    if version("transformers") != "5.24.1":
        raise RuntimeError("The reduced fixture requires transformers==5.24.1")
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads((sidecars / "config.json").read_text())
    config.update(hidden_size=64, intermediate_size=128, moe_intermediate_size=32,
                  num_attention_heads=4, num_key_value_heads=4, q_lora_rank=32,
                  kv_lora_rank=32, qk_nope_head_dim=32, qk_rope_head_dim=32,
                  v_head_dim=64, n_routed_experts=8, num_experts_per_tok=4,
                  num_hidden_layers=2, num_nextn_predict_layers=0, vocab_size=154880,
                  max_position_embeddings=256)
    torch.manual_seed(471)
    target = Glm4MoeLiteForCausalLM(Glm4MoeLiteConfig(**config)).to(torch.bfloat16)
    weights = {}
    for name, value in target.state_dict().items():
        if name.endswith("experts.gate_up_proj"):
            stem = name.removesuffix("gate_up_proj")
            for expert, bank in enumerate(value):
                for label, half in zip(("gate", "up"), bank.chunk(2, dim=0)):
                    weights[f"{stem}{expert}.{label}_proj.weight"] = half.contiguous().clone()
        elif name.endswith("experts.down_proj"):
            stem = name.removesuffix("down_proj")
            for expert, matrix in enumerate(value):
                weights[f"{stem}{expert}.down_proj.weight"] = matrix.contiguous().clone()
        else:
            weights[name] = value

    prefix = "model.layers.2."
    for name, value in list(weights.items()):
        if name.startswith("model.layers.1."):
            weights[prefix + name.removeprefix("model.layers.1.")] = value.clone()
    torch.manual_seed(47)
    weights[prefix + "embed_tokens.weight"] = weights["model.embed_tokens.weight"].roll(1, 0)
    weights[prefix + "shared_head.head.weight"] = weights["lm_head.weight"].roll(-1, 0)
    for name in ("enorm", "hnorm", "shared_head.norm"):
        weights[f"{prefix}{name}.weight"] = torch.ones(64, dtype=torch.bfloat16)
    weights[prefix + "eh_proj.weight"] = torch.randn(64, 128, dtype=torch.bfloat16) * 0.02
    save_file(weights, output / "model.safetensors")
    config["num_nextn_predict_layers"] = 1
    (output / "config.json").write_text(json.dumps(config) + "\n")
    for filename in ("chat_template.jinja", "tokenizer_config.json", "tokenizer.json",
                     "generation_config.json"):
        shutil.copyfile(sidecars / filename, output / filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sidecars", type=Path, help="directory with the pinned official sidecars")
    parser.add_argument("output", type=Path, help="new directory outside the checkout")
    args = parser.parse_args()
    make_fixture(args.sidecars, args.output)
