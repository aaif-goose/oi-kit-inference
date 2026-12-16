"""Teacher-forced temporal and depth decisions with Transformers Moshi and NVIDIA PersonaPlex."""

import os
from functools import partial
from unittest.mock import patch

import publisher_sources
import publisher_weights as bindings
import torch
from transformers import MoshiConfig, MoshiForCausalLM, MoshiForConditionalGeneration
from transformers.models.moshi.modeling_moshi import MoshiDepthDecoder


def personaplex(cfg, weights, decisions, user_audio):
    """Replay the two streams with NVIDIA's temporal and depth ring caches."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with patch.dict(os.environ, {"NO_TORCH_COMPILE": "1"}):
        modules = publisher_sources.package("personaplex", publisher_sources.PERSONAPLEX).modules
    tr = modules.transformer
    scope = dict(
        torch=torch,
        partial=partial,
        StreamingContainer=modules.streaming.StreamingContainer,
        StreamingTransformer=tr.StreamingTransformer,
        create_norm_fn=tr.create_norm_fn,
    )
    publisher_sources.definitions("models.lm.py", {"_delay_sequence", "ScaledEmbedding", "LMModel"}, scope)
    generated = cfg.pop("generated_audio_codebooks")
    # The publisher constructor represents the temporal MLP width as a ratio.
    model = scope["LMModel"](
        hidden_scale=cfg.pop("dim_feedforward") / cfg["dim"],
        depformer_multi_linear=True,
        depformer_weights_per_step=True,
        norm="rms_norm_f32",
        gating="silu",
        device="cpu",
        dtype=torch.float32,
        **cfg,
    )
    bindings.load(
        model, {name: v[None, None] if name.endswith(".alpha") else v for name, v in weights.items()}
    )
    model.float().eval()
    frames = torch.tensor(decisions).reshape(-1, generated + 1)
    first_user = generated + 1
    delays = model.delays[first_user:]
    if len(user_audio) != len(frames) + 1 or any(len(row) != len(delays) for row in user_audio):
        raise ValueError("unmatched PersonaPlex input channels")
    # LMGen consumes one warmup frame. The remaining user codes are forced
    # at their delayed positions, after the generated prefix of each frame.
    previous = model._get_initial_token()
    user = torch.tensor(user_audio[1:]).T[None]
    aligned = scope["_delay_sequence"](delays, user, previous[:, first_user:])
    frames = torch.cat((frames, aligned[0].T), dim=1)
    rows = []
    # The published StreamingTransformer calls PyTorch attention directly.
    # Restrict it to eager FP32 math and disable fused implementations.
    with sdpa_kernel(SDPBackend.MATH), model.streaming(1):
        for frame in frames:
            hidden, text = model.forward_codes(previous)
            rows.append(text[0, 0, 0].tolist())
            with model.depformer.streaming(1):
                for index in range(model.dep_q):
                    logits = model.forward_depformer(index, frame[index].view(1, 1, 1), hidden)
                    rows.append(logits[0, 0, 0].tolist())
            previous = frame[None, :, None]
    return rows


def reference(path, decisions, user_audio, read):
    cfg, weights = read(path)
    if cfg["model_type"] == "personaplex":
        return personaplex(cfg["geometry"], weights, decisions, user_audio)
    if cfg["model_type"] != "moshi" or cfg["dep_q"] != 1:
        raise ValueError("expected single-slice Moshi artifact")
    depth = cfg["dep_q"]
    width = cfg["dim"]
    hidden = cfg["depformer_dim"]
    # Moshi stores twice the gated intermediate width in its fused projection.
    block = "depformer.slices.0.transformer."
    config = MoshiConfig(
        num_hidden_layers=cfg["num_layers"],
        num_attention_heads=cfg["num_heads"],
        hidden_size=width,
        ffn_dim=weights["transformer.layers.0.gating.linear_in.weight"].shape[0],
        vocab_size=cfg["text_card"],
        audio_vocab_size=cfg["card"],
        num_codebooks=depth,
        # The MLX Moshi artifact counts past frames, excluding the current one.
        sliding_window=cfg["context"] + 1,
        rope_parameters={"rope_type": "default", "rope_theta": cfg["max_period"]},
        depth_decoder_config={
            "num_hidden_layers": cfg["depformer_num_layers"],
            "num_attention_heads": cfg["depformer_num_heads"],
            "hidden_size": hidden,
            "ffn_dim": weights[block + "layers.0.gating.linear_in.weight"].shape[0],
            "sliding_window": cfg["depformer_context"],
            "max_position_embeddings": depth,
        },
    )
    config._attn_implementation = "eager"
    config.depth_decoder_config._attn_implementation = "eager"
    temporal = MoshiForCausalLM(config).eval()
    decoder = MoshiDepthDecoder(config.depth_decoder_config).eval()

    def take(name):
        return weights.pop(name).float()

    text = {
        "model.embed_tokens.weight": take("text_emb.weight"),
        "lm_head.weight": take("text_linear.weight"),
        "model.norm.weight": take("out_norm.weight"),
    }
    audio = [take(f"audio_embs.{i}.weight") for i in range(cfg["n_q"])]

    def stack(name):
        return torch.stack([take(name.format(i)) for i in range(depth)])

    dep = {
        "text_embed_tokens.weight": take("depformer.slices.0.emb.weight"),
        "input_projections.weight": stack("depformer.slices.{}.linear_in.weight"),
        "lm_heads.weight": stack("depformer.slices.{}.linear_out.weight"),
    }
    for i in range(depth - 1):
        dep[f"embed_tokens.{i}.weight"] = take(f"depformer_emb.{i}.weight")
    for is_depth, src, dst, state in ((False, "transformer.", "model.", text), (True, block, "", dep)):
        for layer in range(cfg["depformer_num_layers" if is_depth else "num_layers"]):
            s = src + f"layers.{layer}."
            d = dst + f"layers.{layer}."
            state[d + "input_layernorm.weight"] = take(s + "norm1.weight")
            state[d + "post_attention_layernorm.weight"] = take(s + "norm2.weight")
            for key, proj in (("linear_in", "fc1"), ("linear_out", "fc2")):
                state[d + "mlp." + proj + ".weight"] = take(s + "gating." + key + ".weight")
            qkv = take(s + "self_attn.in_proj.weight")
            out = take(s + "self_attn.out_proj.weight")
            if is_depth:
                qkv = qkv.reshape(depth, 3 * hidden, hidden)
                out = out.reshape(depth, hidden, hidden)
            for axis, v in zip("qkv", qkv.chunk(3, -2), strict=True):
                if not is_depth and axis != "v":
                    v = v.reshape(cfg["num_heads"], -1, 2, width).transpose(1, 2).reshape_as(v)
                state[d + f"self_attn.{axis}_proj.linear.weight"] = v
            state[d + "self_attn.o_proj.linear.weight"] = out
    if weights:
        raise ValueError(f"unmapped Moshi parameters: {list(weights)}")
    bindings.load(temporal, text)
    bindings.load(decoder, dep)
    # The fixture contains categorical embeddings, not an audio waveform
    # encoder. Wire the supplied channels to Moshi's own input fusion and
    # cached text decoder.
    model = MoshiForConditionalGeneration.__new__(MoshiForConditionalGeneration)
    super(MoshiForConditionalGeneration, model).__init__(config)
    model.decoder = temporal
    model.depth_decoder = decoder
    model.embed_tokens = torch.nn.ModuleList(bindings.embedding(w) for w in audio)
    model.num_codebooks = depth
    model.float().eval()
    # Transformers uses ordinary Linear for a single depth MLP but its
    # caller still passes a codebook index. The only possible index is 0.
    for layer in decoder.layers:
        layer.mlp.register_forward_pre_hook(lambda module, args: args[:1])
    generated = cfg["generated_audio_codebooks"]
    frames = torch.tensor(decisions).reshape(-1, generated + 1)
    if len(user_audio) != len(frames) or generated != depth:
        raise ValueError("unmatched user audio frames")
    rows = []
    cache = None
    for i, frame in enumerate(frames):
        previous = frames[i - 1] if i else torch.tensor([cfg["text_card"]] + [cfg["card"]] * depth)
        ids = previous[1:].tolist()
        # Moshi consumes user codebooks only in the temporal model,
        # one step after their specified delay.
        for channel, delay in enumerate(cfg["delays"][1 + depth :]):
            index = i - 1 - delay
            ids.append(user_audio[index][channel] if index >= 0 else cfg["card"])
        if len(ids) != len(model.embed_tokens):
            raise ValueError("Moshi audio channel count changed")
        tokens = torch.tensor(ids).reshape(1, -1, 1)
        output = model(
            input_ids=previous[0].reshape(1, 1),
            moshi_audio_codes=tokens[:, :depth],
            user_audio_codes=tokens[:, depth:],
            cache=cache,
            use_cache=True,
        )
        cache = output.cache
        if cache is None or cache.get_seq_length() != i + 1:
            raise ValueError("Moshi lost its temporal prefix")
        last = output.last_hidden_state
        rows.append(output.logits[0, 0].tolist())
        result = decoder(
            input_ids=frame[:-1][None],
            last_hidden_state=last.expand(-1, depth, -1),
            use_cache=False,
        )
        rows.extend(result.logits[0].tolist())
    return rows
