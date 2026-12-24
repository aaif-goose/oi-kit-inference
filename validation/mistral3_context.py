"""Generate and compare compact one-layer models at the released context limits."""

import argparse
import json
from pathlib import Path

import torch
import transformers
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models
from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb

from mistral3_reference import compare_rows

LIMITS = {"mistral": 131072, "ministral3": 262144}
CONTINUATION = [21, 33, 45]


def configuration(kind, limit):
    text = dict(
        model_type=kind, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=128, rms_norm_eps=1e-5,
        hidden_act="silu", vocab_size=64, tie_word_embeddings=False,
        max_position_embeddings=limit, rope_theta=1e9, sliding_window=None,
    )
    if kind == "ministral3":
        text["rope_parameters"] = dict(
            rope_type="yarn", type="yarn", rope_theta=1e9, factor=16.0,
            original_max_position_embeddings=16384, llama_4_scaling_beta=0.1,
            beta_fast=32.0, beta_slow=1.0, mscale=1.0, mscale_all_dim=1.0,
        )
    return dict(
        model_type="mistral3", architectures=["Mistral3ForConditionalGeneration"],
        text_config=text, tie_word_embeddings=False, image_token_index=10,
        spatial_merge_size=2, projector_hidden_act="gelu", vision_feature_layer=-1,
        multimodal_projector_bias=False,
        vision_config=dict(
            model_type="pixtral", hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, head_dim=8, hidden_act="silu", num_channels=3,
            image_size=32, patch_size=2, rope_theta=10000.0,
        ),
    )


def reference(model, tokens, limit):
    # The only layer's keys and values depend on embeddings alone. Populate
    # its prefix directly to avoid an eager quadratic attention allocation.
    lm = model.model.language_model
    layer, = lm.layers
    cache = transformers.DynamicCache(config=model.config.text_config)
    prefix = tokens.size(1) - 1
    for start in range(0, prefix, 8192):
        end = min(start + 8192, prefix)
        hidden = layer.input_layernorm(lm.embed_tokens(tokens[:, start:end]))
        key = layer.self_attn.k_proj(hidden).unsqueeze(1)
        value = layer.self_attn.v_proj(hidden).unsqueeze(1)
        cos, sin = lm.rotary_emb(hidden, torch.arange(start, end)[None])
        _, key = apply_rotary_pos_emb(key, key, cos, sin)
        cache.update(key, value, 0)
    rows = []
    for token in [tokens[0, -1].item(), *CONTINUATION]:
        result = model(input_ids=torch.tensor([[token]]), past_key_values=cache, use_cache=True)
        cache = result.past_key_values
        rows.append(result.logits[0, -1])
    if cache.get_seq_length() != limit:
        raise ValueError("incorrect final cache position")
    return torch.stack(rows)


def publisher_key(name):
    return (name.replace("model.language_model.", "language_model.model.")
            .replace("model.vision_tower.", "vision_tower.")
            .replace("model.multi_modal_projector.", "multi_modal_projector.")
            .replace("lm_head.weight", "language_model.lm_head.weight"))


def generate(directory, kind, limit):
    directory.mkdir(parents=True, exist_ok=True)
    config = configuration(kind, limit)
    (directory / "config.json").write_text(json.dumps(config))
    vocab = [f"tok{i}" for i in range(64)]
    for i, name in {0: "<unk>", 1: "<s>", 2: "</s>", 10: "[IMG]", 12: "[IMG_BREAK]", 13: "[IMG_END]"}.items():
        vocab[i] = name
    tokenizer = Tokenizer(models.WordLevel({s: i for i, s in enumerate(vocab)}, unk_token="<unk>"))
    tokenizer.save(str(directory / "tokenizer.json"))
    cfg = transformers.Mistral3Config(**config)
    cfg._attn_implementation = "eager"
    model = transformers.Mistral3ForConditionalGeneration(cfg).eval().bfloat16()
    save_file({publisher_key(k): v for k, v in model.state_dict().items()}, directory / "model.safetensors")
    tokens = torch.randint(14, 64, (1, limit - len(CONTINUATION)))
    (directory / "ids.json").write_text(json.dumps(tokens[0].tolist()))
    save_file({"scores": reference(model.float(), tokens, limit)}, directory / "ref.safetensors")


def compare(directory, kind, limit):
    scores = load_file(directory / "ref.safetensors")["scores"]
    ref = {"prefill.logits": scores[:1], "decode.logits": scores[1:],
           "output.greedy_token_ids": scores.argmax(-1)}
    actual = load_file(directory / "out.safetensors")
    ids = json.loads((directory / "ids.json").read_text())
    if (actual["input.token_ids"].tolist() != ids or len(ids) + len(CONTINUATION) != limit
            or actual["output.fed_token_ids"].tolist() != CONTINUATION):
        raise ValueError("incorrect full-context token path")
    return compare_rows(kind, actual, ref, 64)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.manual_seed(20261223)
    passed = True
    for kind, limit in LIMITS.items():
        directory = args.directory / kind
        if args.compare:
            passed &= compare(directory, kind, limit)
        else:
            generate(directory, kind, limit)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
