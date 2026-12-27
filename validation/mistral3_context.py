"""Generate and compare compact one-layer models at the released context limits."""

import argparse
import json
from pathlib import Path

import torch
import transformers
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models
from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb

from mistral3_reference import native_name
from reference_runner import compare_rows

LIMITS = {"mistral": 131072, "ministral3": 262144, "devstral-small2": 393216, "devstral2": 262144, "medium35": 262144}
CONTINUATION = [21, 33, 45]


def configuration(kind, limit):
    text = dict(
        model_type=kind, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=128, rms_norm_eps=1e-5,
        hidden_act="silu", vocab_size=64, tie_word_embeddings=False,
        max_position_embeddings=limit, rope_theta=1e9, sliding_window=None,
    )
    if kind != "mistral":
        large = kind in ("devstral2", "medium35")
        small = kind == "devstral-small2"
        theta = 1e6 if large else 1e8 if small else 1e9
        original = 4096 if large else 8192 if small else 16384
        text.update(model_type="ministral3", rope_theta=theta, rope_parameters=dict(
            rope_type="yarn", type="yarn", rope_theta=theta, factor=limit / original,
            original_max_position_embeddings=original, llama_4_scaling_beta=0.0 if large else 0.1,
            beta_fast=4.0 if large else 32.0, beta_slow=1.0, mscale=1.0, mscale_all_dim=0.0 if large else 1.0,
        ))
    if kind == "devstral2":
        return text
    return dict(
        model_type="mistral3", architectures=["Mistral3ForConditionalGeneration"],
        text_config=text, tie_word_embeddings=False, image_token_index=10,
        spatial_merge_size=2, projector_hidden_act="gelu", vision_feature_layer=-1,
        multimodal_projector_bias=False,
        vision_config=dict(
            model_type="pixtral", hidden_size=208 if kind == "medium35" else 32,
            intermediate_size=64, num_hidden_layers=1, num_attention_heads=2 if kind == "medium35" else 4,
            head_dim=104 if kind == "medium35" else 8, hidden_act="silu", num_channels=3,
            image_size=32, patch_size=2, rope_theta=10000.0,
        ),
    )


def reference(model, tokens, limit):
    # The only layer's keys and values depend on embeddings alone. Populate
    # its prefix directly to avoid an eager quadratic attention allocation.
    lm = getattr(model.model, "language_model", model.model)
    layer, = lm.layers
    cache = transformers.DynamicCache(config=model.config.get_text_config())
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


def indexed_native(directory, config, state):
    """Exercise native Q/K rows and indexed shard lookup with the same model."""
    directory.mkdir(exist_ok=True)
    text, vision = config["text_config"], config["vision_config"]
    rope = text["rope_parameters"]
    params = dict(
        dim=text["hidden_size"], n_layers=text["num_hidden_layers"], head_dim=text["head_dim"],
        hidden_dim=text["intermediate_size"], n_heads=text["num_attention_heads"],
        n_kv_heads=text["num_key_value_heads"], rope_theta=text["rope_theta"], norm_eps=text["rms_norm_eps"],
        vocab_size=text["vocab_size"], max_position_embeddings=text["max_position_embeddings"],
        yarn=dict(original_max_position_embeddings=rope["original_max_position_embeddings"],
                  factor=rope["factor"], apply_scale=not rope["mscale_all_dim"],
                  beta=rope["beta_fast"], alpha=rope["beta_slow"]),
        vision_encoder=dict(**vision, image_token_id=10, image_break_token_id=12, image_end_token_id=13,
                            max_image_size=vision["image_size"], spatial_merge_size=2, adapter_bias=False,
                            mm_projector_id="patch_merge", add_pre_mm_projector_layer_norm=True),
    )
    if rope["llama_4_scaling_beta"]:
        params["llama_4_scaling"] = dict(original_max_position_embeddings=rope["original_max_position_embeddings"],
                                         beta=rope["llama_4_scaling_beta"])
    (directory / "params.json").write_text(json.dumps(params))
    (directory / "tokenizer.json").write_bytes((directory.parent / "tokenizer.json").read_bytes())
    shards = [{}, {}]
    for i, (key, tensor) in enumerate(state.items()):
        name = native_name(key)
        if key.endswith(("q_proj.weight", "k_proj.weight")):
            head = (vision if name.startswith("vision_encoder.") else text)["head_dim"]
            tensor = tensor.reshape(-1, 2, head // 2, tensor.size(1)).transpose(1, 2).reshape_as(tensor)
        shards[i % 2][name] = tensor.contiguous()
    index = {}
    for i, shard in enumerate(shards, 1):
        filename = f"consolidated-{i:05d}-of-00002.safetensors"
        save_file(shard, directory / filename)
        index.update(dict.fromkeys(shard, filename))
    (directory / "consolidated.safetensors.index.json").write_text(json.dumps({"weight_map": index}))


def generate(directory, kind, limit, positions):
    directory.mkdir(parents=True, exist_ok=True)
    config = configuration(kind, limit)
    (directory / "config.json").write_text(json.dumps(config))
    vocab = [f"tok{i}" for i in range(64)]
    for i, name in {0: "<unk>", 1: "<s>", 2: "</s>", 10: "[IMG]", 12: "[IMG_BREAK]", 13: "[IMG_END]"}.items():
        vocab[i] = name
    tokenizer = Tokenizer(models.WordLevel({s: i for i, s in enumerate(vocab)}, unk_token="<unk>"))
    tokenizer.save(str(directory / "tokenizer.json"))
    if kind == "devstral2":
        cfg = transformers.Ministral3Config(**config)
        cls = transformers.Ministral3ForCausalLM
    else:
        cfg = transformers.Mistral3Config(**config)
        cls = transformers.Mistral3ForConditionalGeneration
    cfg._attn_implementation = "eager"
    model = cls(cfg).eval().bfloat16()
    state = model.state_dict()
    if kind != "devstral2":
        state = {publisher_key(k): v for k, v in state.items()}
    save_file(state, directory / "model.safetensors")
    if kind in ("devstral-small2", "medium35"):
        indexed_native(directory / "native", config, state)
    tokens = torch.randint(14, 64, (1, positions - len(CONTINUATION)))
    ids = tokens[0].tolist()
    (directory / "ids.json").write_text(json.dumps(ids))
    scores = reference(model.float(), tokens, positions)
    greedy = scores.argmax(-1)
    # Share the exact prompt, continuation and score rows across both probes.
    report = {"input": {"token_ids": ids},
              "output": {"fed_token_ids": CONTINUATION, "greedy_token_ids": greedy.tolist()}}
    (directory / "ref.json").write_text(json.dumps(report))
    save_file({"prefill.logits": scores[:1], "decode.logits": scores[1:],
               "output.greedy_token_ids": greedy}, directory / "ref.safetensors")


def compare(directory, kind, limit, native):
    ref = load_file(directory / "ref.safetensors")
    actual = load_file(directory / ("native/out.safetensors" if native else "out.safetensors"))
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
    parser.add_argument("--positions", type=int, help="shorter final position, keeping published rotary parameters")
    parser.add_argument("--native", action="store_true", help="compare indexed native probe results")
    parser.add_argument("--profile", action="append", choices=LIMITS)
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.manual_seed(20261223)
    passed = True
    for kind in args.profile or LIMITS:
        # Each additional profile is reproducible in isolation.
        if kind in ("devstral-small2", "devstral2", "medium35"):
            torch.manual_seed(20261223)
        limit = LIMITS[kind]
        positions = limit if args.positions is None else args.positions
        if not len(CONTINUATION) < positions <= limit:
            parser.error("requested positions outside the configured context")
        directory = args.directory / kind
        if args.compare:
            if args.native and kind not in ("devstral-small2", "medium35"):
                parser.error("--native requires a native vision profile")
            passed &= compare(directory, kind, positions, args.native)
        else:
            generate(directory, kind, limit, positions)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
