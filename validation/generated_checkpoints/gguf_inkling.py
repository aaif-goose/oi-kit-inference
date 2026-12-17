"""Inkling GGUF layout translation for the Transformers FP32 decoder."""

import torch
from gguf_text import boundary_tokens


def translate(reader, tensors, family):
    arch = reader.fields["general.architecture"].contents()
    meta = {k[len(arch) + 1 :]: v.contents() for k, v in reader.fields.items() if k.startswith(arch + ".")}
    loop = family == "inkling2_loop"
    kv = meta["attention.head_count_kv"]
    pattern = meta["attention.sliding_window_pattern"]
    if loop and arch == "inkling2":
        # The legacy schedule stores one metadata entry per logical visit
        # and a single set of parameters per physical block.
        first, end, passes = meta["loop.core_start"], meta["loop.core_end"], meta["num_loops"]
        extra = (end - first) * (passes - 1)
        meta.update({"loop.start": first, "loop.end": end, "loop.count": passes})
        meta["block_count"] -= extra
        if pattern[first:end] * passes != pattern[first : end + extra]:
            raise ValueError("inconsistent legacy Inkling loop")
        pattern = pattern[:end] + pattern[end + extra :]
        for name in ("attention.head_count", "attention.head_count_kv"):
            values = meta[name]
            if len(set(values)) != 1:
                raise ValueError(f"nonuniform legacy Inkling {name}")
            meta[name] = values[0]
        kv = meta["attention.head_count_kv"]
        q, ff = tensors.pop("loop_res_query.weight").reshape(end - first, 2, -1).unbind(1)
        k, v = tensors.pop("loop_kv_res_query.weight").reshape(end - first, 2, -1).unbind(1)
        for i, rows in enumerate(torch.stack((q, k, v, ff), 1), first):
            tensors[f"blk.{i}.loop_msg_query.weight"] = rows
            for old, new in (("attn", "q"), ("mlp", "ffn"), ("k", "k"), ("v", "v")):
                for part in ("down", "forget", "gain"):
                    tensors[f"blk.{i}.loop_{new}_ctrl_{part}.weight"] = tensors.pop(
                        f"blk.{i}.loop_{old}_{part}.weight"
                    )
    cfg = {
        **boundary_tokens(reader),
        "model_type": family + "_text",
        "hidden_size": meta["embedding_length"],
        "vocab_size": meta["vocab_size"],
        "unpadded_vocab_size": meta["vocab_size_unpadded" if loop else "unpadded_vocab_size"],
        "num_hidden_layers": meta["block_count"],
        "num_attention_heads": meta["attention.head_count"],
        "num_key_value_heads": kv if loop else kv[pattern.index(False)],
        "swa_num_key_value_heads": kv if loop else kv[pattern.index(True)],
        "swa_num_attention_heads": meta["attention.head_count"],
        "head_dim": meta["attention.key_length"],
        "swa_head_dim": meta.get("attention.key_length_swa", meta["attention.key_length"]),
        "sliding_window_size": meta["attention.sliding_window"],
        "rms_norm_eps": meta["attention.layer_norm_rms_epsilon"],
        "max_position_embeddings": meta["context_length"],
        "n_routed_experts": meta["expert_count"],
        "num_experts_per_tok": meta["expert_used_count"],
        "moe_intermediate_size": meta["expert_feed_forward_length"],
        "route_scale": meta["expert_weights_scale"],
        "conv_kernel_size": meta["shortconv.l_cache" if loop else "shortconv_kernel"],
        "d_rel": meta["attention.relative_length" if loop else "d_rel"],
        "rel_extent": meta["attention.relative_extent" if loop else "rel_extent"],
        "log_scaling_n_floor": meta["attention.log_scale_floor" if loop else "log_scaling_n_floor"],
        "log_scaling_alpha": meta["attention.log_scale_alpha" if loop else "log_scaling_alpha"],
    }
    if loop:
        cfg.update(
            layer_types=["hybrid_sliding" if x else "hybrid" for x in pattern],
            loop_layer_index_start=meta["loop.start"],
            loop_layer_index_end=meta["loop.end"],
            loop_num_passes=meta["loop.count"],
            loop_gate_rank=meta["loop.gate_rank"],
            n_layers_per_attn_res_block=meta["attn_res.block_size"],
            qk_l2_clip_threshold=meta["attention.qk_clip"],
            rel_l2_clip_threshold=meta["attention.relative_clip"],
            mlp_gate_softcap=meta["activation.situ_beta"],
            mlp_up_softcap=meta["activation.situ_linear_beta"],
            final_logit_softcapping=meta["final_logit_softcapping"],
        )
    else:
        cfg.update(
            local_layer_ids=[i for i, v in enumerate(pattern) if v],
            dense_mlp_idx=meta["dense_block_count"],
            intermediate_size=meta["feed_forward_length"],
            n_shared_experts=meta["expert_shared_count"],
            logits_mup_width_multiplier=meta["logit_scale_denom"],
        )

    def take(name):
        weight = tensors.pop(name + ".weight")
        if name.endswith("_exps") and name + ".scale" in tensors:
            weight = weight * tensors.pop(name + ".scale")[:, None, None]
        return weight

    out = {
        "model.embed_tokens.weight": take("token_embd"),
        "model.embed_tokens.embed_norm.weight": take("token_embd_norm"),
        "model.norm.weight": take("output_norm"),
        "lm_head.weight": take("output"),
    }
    if loop:
        out["lm_head.weight"] = out["lm_head.weight"][: cfg["unpadded_vocab_size"]]
        out["model.final_input.query"] = take("output_res_query")
    messages = []
    for i in range(cfg["num_hidden_layers"]):
        src, dst = f"blk.{i}.", f"model.layers.{i}."

        def get(name, src=src):
            return take(src + name)

        def put(name, value, dst=dst):
            out[dst + name] = value

        def attn(name, value):
            put("self_attn." + name, value)

        for axis in "qkvo":
            attn(
                axis + "_proj." + ("linear." if loop else "") + "weight",
                get("attn_" + ("output" if axis == "o" else axis)),
            )
        if src + "attn_norm.weight" in tensors:
            put("input_layernorm.weight", get("attn_norm"))
        else:
            for axis in "qkv":
                put(axis + "_input_layernorm.weight", get("attn_" + axis + "_inp_norm"))
        put("post_attention_layernorm.weight", get("ffn_norm"))
        if loop:
            attn("o_proj.gate_proj.weight", get("attn_gate"))
            attn("sink_proj.weight", get("attn_sink_proj"))
            attn("relative_position_bias.linear.weight", get("attn_rel"))
            attn("relative_position_bias.proj", get("attn_rel_bias").T)
            attn("relative_position_bias.norm.scale", get("attn_rel_clip"))
            attn("q_proj.norm.scale", get("attn_q_clip"))
            put("mlp_input.query", get("ffn_res_query"))
            if i:
                put("attention_input.query", get("attn_res_query"))
            for axis in "kv":
                value = get("attn_" + axis + "_conv")
                if src + "attn_" + axis + "_conv_proj.weight" in tensors:
                    # The converter stores dynamic base taps in chronological
                    # order by channel. Transformers indexes backward from now.
                    attn(axis + "_proj.sconv.static_weight", value.T.flip(0))
                    attn(axis + "_proj.sconv.weight_proj.weight", get("attn_" + axis + "_conv_proj"))
                else:
                    attn(axis + "_proj.sconv.conv1d.weight", value[:, None])
            if src + "loop_msg_query.weight" in tensors:
                messages.append(get("loop_msg_query"))
                for axis in ("q", "k", "v", "ffn"):
                    role = "mlp" if axis == "ffn" else axis
                    for key, target in (
                        ("down", "down"),
                        ("forget", "forget_gate"),
                        ("gain", "message_gate"),
                    ):
                        put(
                            role + "_message_gate." + target + "_proj.weight",
                            get(f"loop_{axis}_ctrl_{key}"),
                        )
            put("post_attention_convolution.conv1d.weight", get("attn_post_conv")[:, None])
            put("post_mlp_convolution.conv1d.weight", get("ffn_post_conv")[:, None])
        else:
            for axis in "qk":
                attn(axis + "_norm.weight", get("attn_" + axis + "_norm"))
            for axis in "kv":
                attn(axis + "_sconv.conv1d.weight", get("shortconv_" + axis)[:, None])
            attn("r_proj.weight", get("attn_r"))
            attn("rel_logits_proj.proj", get("attn_rel_proj"))
            for axis in ("attn", "mlp"):
                put(axis + "_sconv.conv1d.weight", get("shortconv_" + axis)[:, None])
            dense = i < meta["dense_block_count"]
            put("mlp.global_scale" if dense else "mlp.gate.global_scale", tensors.pop(src + "ffn_gscale"))
            for proj in ("gate", "up", "down"):
                put(
                    "mlp."
                    + ("" if dense else "shared_experts.")
                    + proj
                    + "_proj"
                    + (".weight" if dense else ""),
                    get("ffn_" + proj + ("" if dense else "_shexp")),
                )
            if dense:
                continue
        put("mlp.gate.weight", get("ffn_gate_inp"))
        put("mlp.gate.e_score_correction_bias", tensors.pop(src + "exp_probs_b.bias"))
        put("mlp.experts.down_proj", get("ffn_down_exps"))
        put(
            "mlp.experts.gate_up_proj",
            get("ffn_gate_up_exps") if loop else torch.cat((get("ffn_gate_exps"), get("ffn_up_exps")), 1),
        )
    if messages:
        out["model.message_input.query"] = torch.stack(messages)
    if tensors:
        raise ValueError(f"unmapped Inkling weights: {list(tensors)[:6]}")
    return cfg, out
