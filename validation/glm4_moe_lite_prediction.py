"""Score GLM's embedded predictor on the probe's committed token history.

The decoder and rotary implementation come from Transformers 5.24.1. Fusion,
position-zero masking and normalized readout follow Glm4MoeLiteMultiTokenPredictorLayer
in vLLM 0.34.0 (62d4bc3c7). Files, including the independent scores, stay in the probe directory.
"""

import argparse
import copy
from importlib.metadata import version
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import Glm4MoeLiteForCausalLM
from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteDecoderLayer


def prediction_weights(root, prefix):
    index = root / "model.safetensors.index.json"
    if index.exists():
        mapping = json.loads(index.read_text())["weight_map"]
        files = sorted({file for name, file in mapping.items() if name.startswith(prefix)})
    else:
        files = ["model.safetensors"]
    weights = {}
    for file in files:
        with safe_open(root / file, framework="pt", device="cpu") as source:
            for name in source.keys():
                if name.startswith(prefix):
                    weights[name[len(prefix):]] = source.get_tensor(name)
    return weights


def predictor(root, config, device):
    weights = prediction_weights(root, f"model.layers.{config.num_hidden_layers}.")
    auxiliary = {key: weights.pop(key).to(device) for key in (
        "embed_tokens.weight", "enorm.weight", "hnorm.weight", "eh_proj.weight",
        "shared_head.norm.weight", "shared_head.head.weight",
    )}
    config = copy.deepcopy(config)
    config.mlp_layer_types = ["sparse"]
    with torch.device("meta"):
        layer = Glm4MoeLiteDecoderLayer(config, 0)
    banks = []
    down = []
    for expert in range(config.n_routed_experts):
        prefix = f"mlp.experts.{expert}."
        banks.append(torch.cat([weights.pop(prefix + "gate_proj.weight"),
                                weights.pop(prefix + "up_proj.weight")]))
        down.append(weights.pop(prefix + "down_proj.weight"))
    weights["mlp.experts.gate_up_proj"] = torch.stack(banks)
    weights["mlp.experts.down_proj"] = torch.stack(down)
    layer.load_state_dict(weights, strict=True, assign=True)
    return layer.to(device).eval(), auxiliary


@torch.inference_mode()
def compare(checkpoint, directory, device):
    if version("transformers") != "5.24.1":
        raise RuntimeError("The reference requires transformers==5.24.1")
    probe = json.loads((directory / "predictions.json").read_text())
    target = Glm4MoeLiteForCausalLM.from_pretrained(
        checkpoint, dtype=torch.bfloat16, attn_implementation="eager",
        local_files_only=True,
    ).to(device).eval()
    layer, weights = predictor(checkpoint, target.config, device)
    prompt, generated = probe["prompt_ids"], probe["committed_ids"]
    tokens = torch.tensor([prompt + generated], device=device)
    hidden = target.model(tokens, use_cache=False).last_hidden_state[:, :-1]
    embedded = F.embedding(tokens[:, 1:], weights["embed_tokens.weight"])
    embedded[:, 0] = 0

    def norm(x, gain):
        # The Transformers RMSNorm rounds normalized values before multiplying the gain.
        f = x.float()
        return (f * torch.rsqrt(f.square().mean(-1, keepdim=True)
                                + target.config.rms_norm_eps)).to(x.dtype) * weights[gain]

    fused = F.linear(torch.cat([norm(embedded, "enorm.weight"),
                                norm(hidden, "hnorm.weight")], -1), weights["eh_proj.weight"])
    positions = torch.arange(fused.shape[1], device=device).unsqueeze(0)
    mask = torch.full((fused.shape[1], fused.shape[1]), float("-inf"),
                      dtype=fused.dtype, device=device).triu(1)[None, None]
    decoded = layer(fused, attention_mask=mask, position_ids=positions,
                    position_embeddings=target.model.rotary_emb(fused, positions))
    scores = F.linear(norm(decoded, "shared_head.norm.weight"), weights["shared_head.head.weight"])[0]
    comparisons = []
    for row in probe["rows"]:
        if row["role"] != "draft":
            continue
        position = row["position"]
        expected = scores[len(prompt) + position - 2].float().cpu()
        actual = torch.frombuffer(bytearray((directory / row["file"]).read_bytes()),
                                  dtype=torch.float32)
        actual, expected = actual.double(), expected.double()
        relative = ((actual - expected).norm() / expected.norm()).item()
        cosine = F.cosine_similarity(actual, expected, dim=0).item()
        overlap = len(set(actual.topk(5).indices.tolist()) & set(expected.topk(5).indices.tolist()))
        equal = actual.argmax().item() == expected.argmax().item()
        comparisons.append(dict(position=position, relative_l2=relative, cosine=cosine,
                                top5_overlap=overlap, actual_id=actual.argmax().item(),
                                reference_id=expected.argmax().item(),
                                passed=relative <= 0.02 and cosine >= 0.999 and overlap >= 4 and equal))
    passed = len({c["position"] for c in comparisons}) >= 3 and all(c["passed"] for c in comparisons)
    (directory / "prediction-parity.json").write_text(json.dumps(
        {"passed": passed, "rows": comparisons}, indent=2) + "\n")
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    raise SystemExit(0 if compare(args.checkpoint, args.directory, args.device) else 1)
