"""Translate the generated qwen4exp GGUF layout to Transformers text parameters."""

import torch


def configuration(reader):
    fields = reader.fields

    def get(key):
        return fields["qwen4exp." + key].contents()

    recurrent = get("attention.recurrent_layers")
    layer = get("ple.layers")[0]
    width = get("embedding_length")
    head = get("attention.key_length")
    (ratio,) = set(get("attention.compress_ratios")) - {0}
    return {
        "model_type": "qwen4_exp_text",
        "hidden_size": width,
        "vocab_size": len(fields["tokenizer.ggml.tokens"].data),
        "eos_token_id": get("ple.eos_token_id"),
        "max_position_embeddings": get("context_length"),
        "num_hidden_layers": get("block_count"),
        "layer_types": ["linear_attention" if r else "full_attention" for r in recurrent],
        "rms_norm_eps": get("attention.layer_norm_rms_epsilon"),
        "output_gate_type": "sigmoid",
        "hc_count": get("hyper_connection.count"),
        "hc_lowrank": get("hyper_connection.low_rank"),
        "head_dim": head,
        "num_attention_heads": get("attention.head_count"),
        "num_key_value_heads": get("attention.head_count_kv"),
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": get("rope.freq_base"),
            "partial_rotary_factor": get("rope.dimension_count") / head,
            "mrope_interleaved": True,
            "mrope_section": get("rope.dimension_sections")[:3],
        },
        "indexer_n_heads": get("attention.indexer.head_count"),
        "indexer_kv_heads": 1,
        "indexer_head_dim": get("attention.indexer.key_length"),
        "indexer_budget": get("attention.indexer.top_k"),
        "indexer_compress_ratio": ratio,
        "linear_num_key_heads": get("ssm.group_count"),
        "linear_num_value_heads": get("ssm.time_step_rank"),
        "linear_key_head_dim": get("ssm.state_size"),
        "linear_value_head_dim": get("ssm.inner_size") // get("ssm.time_step_rank"),
        "linear_conv_kernel_dim": get("ssm.conv_kernel"),
        "num_experts": get("expert_count"),
        "num_experts_per_tok": get("expert_used_count"),
        "moe_intermediate_size": get("expert_feed_forward_length"),
        "shared_expert_intermediate_size": get("expert_shared_feed_forward_length"),
        "ple_layer_ids": [layer + 1],
        "ngram_size": get("ple.ngram_size"),
        "heads_per_ngram": get("ple.heads_per_ngram"),
        "ngram_vocab_size_base": 16,
        "make_ngram_vocab_size_divisible_by": 8,
        "split_ngram_parts": 1,
        "ple_embed_dim": width,
        "ple_conv_kernel_size": get("ple.conv_kernel"),
    }


def translate(reader, tensors, config, prediction=False):
    """Undo merged projections, recurrent head ordering and the transition transform."""

    def field(name):
        return reader.fields["qwen4exp.ple." + name].contents()

    result = {}
    if not prediction:
        result["model.embed_tokens.weight"] = tensors.pop("token_embd.weight")
        result["lm_head.weight"] = tensors.pop("output.weight")

    def residual(src, dst, inject=True):
        merged = src + "_down_inject.weight"
        if merged in tensors:
            down, injection = tensors.pop(merged).split([config["hc_lowrank"], config["hc_count"]])
            tensors[src + "_down.weight"] = down
            tensors[src + "_inject.weight"] = injection
        result[dst + ".hc_norm.weight"] = tensors.pop(src + "_norm.weight") - 1.0
        for projection in ("up", "down"):
            result[dst + ".input_mix_weight_" + projection + ".weight"] = tensors.pop(
                src + "_" + projection + ".weight"
            )
        if inject:
            result[dst + ".block_inject_weight.weight"] = tensors.pop(src + "_inject.weight")

    if not prediction:
        residual("output_hc", "model.hyper_connection_mixer", False)
    layers = (
        [(config["num_hidden_layers"], "full_attention")] if prediction else enumerate(config["layer_types"])
    )
    for i, layer in layers:
        src, dst = f"blk.{i}.", f"model.layers.{i}."
        residual(src + "hc_attn", dst + "attn_hyper_connection")
        residual(src + "hc_ffn", dst + "mlp_hyper_connection")

        def take(name, src=src):
            value = tensors.pop(src + name + ".weight")
            if name.endswith("_exps") and src + name + ".scale" in tensors:
                # The input scale is only used with quantized activations.
                tensors.pop(src + name + ".input_scale")
                value = value * tensors.pop(src + name + ".scale")[:, None, None]
            return value

        def put(name, value, dst=dst):
            result[dst + name + ".weight"] = value

        if not prediction and i + 1 in config["ple_layer_ids"]:
            base = dst + "ple.ple_embedding."
            for key, name in (
                ("layer_multipliers", "layer_multipliers"),
                ("head_offsets", "ngram_heads_offsets"),
                ("head_vocab_sizes", "ngram_heads_vocab_sizes"),
            ):
                result[base + name] = torch.tensor(field(key), dtype=torch.long)
            result[base + "ngram_embedding.weight"] = tensors.pop(
                "per_layer_token_embd.weight"
            ) * tensors.pop("per_layer_token_embd.scale", 1.0)
            for key in ("key", "value"):
                put("ple." + key + "_proj", take("ple_" + key))
            for key in ("norm_key", "norm_query", "norm_conv"):
                put("ple." + key, take("ple_" + key) - 1.0)
            put("ple.conv1d", take("ple_conv1d").unsqueeze(1))

        if layer == "linear_attention":
            linear_attention(config, src, dst, tensors, result)
        else:
            for axis in ("q", "k", "v"):
                put("self_attn." + axis + "_proj", take("attn_" + axis))
            put("self_attn.o_proj", take("attn_output"))
            for axis in ("q", "k"):
                put("self_attn." + axis + "_norm", take("attn_" + axis + "_norm") - 1.0)
                put("self_attn.indexer." + axis + "_layernorm", take("indexer." + axis + "_norm") - 1.0)
            put(
                "self_attn.indexer.index_qk_proj",
                torch.cat((take("indexer.q_proj"), take("indexer.k_proj"))),
            )
        put("mlp.gate", take("ffn_gate_inp"))
        put("mlp.shared_expert_gate", take("ffn_gate_inp_shexp").reshape(1, -1))
        for proj in ("gate", "up", "down"):
            put("mlp.shared_expert." + proj + "_proj", take("ffn_" + proj + "_shexp"))
        result[dst + "mlp.experts.gate_up_proj"] = torch.cat((take("ffn_gate_exps"), take("ffn_up_exps")), 1)
        result[dst + "mlp.experts.down_proj"] = take("ffn_down_exps")
    if tensors:
        raise ValueError(f"unmapped GGUF tensors: {list(tensors)}")
    return result


def linear_attention(config, src, dst, tensors, result):
    def take(name):
        return tensors.pop(src + name + ".weight")

    def put(name, value):
        result[dst + name + ".weight"] = value

    keys = config["linear_num_key_heads"]
    values = config["linear_num_value_heads"]
    prefix = 2 * keys * config["linear_key_head_dim"]

    def reorder(value):
        return value.unflatten(0, (values // keys, keys, -1)).transpose(0, 1).reshape_as(value)

    def qkv(value):
        return torch.cat((value[:prefix], reorder(value[prefix:])))

    if src + "attn_qkv_gate.weight" in tensors:
        inputs, gate = take("attn_qkv_gate").split(
            [prefix + values * config["linear_value_head_dim"], values * config["linear_value_head_dim"]]
        )
    else:
        inputs, gate = take("attn_qkv"), take("attn_gate")
    if src + "ssm_beta_alpha.weight" in tensors:
        beta, alpha = take("ssm_beta_alpha").chunk(2)
    else:
        beta, alpha = take("ssm_beta"), take("ssm_alpha")
    put("linear_attn.in_proj_qkv", qkv(inputs))
    put("linear_attn.in_proj_z", reorder(gate))
    put("linear_attn.in_proj_a", reorder(alpha))
    put("linear_attn.in_proj_b", reorder(beta))
    put("linear_attn.out_proj", reorder(take("ssm_out").T).T)
    put("linear_attn.conv1d", qkv(take("ssm_conv1d")).unsqueeze(1))
    put("linear_attn.norm", take("ssm_norm"))
    result[dst + "linear_attn.dt_bias"] = reorder(tensors.pop(src + "ssm_dt.bias"))
    result[dst + "linear_attn.A_log"] = (-reorder(tensors.pop(src + "ssm_a"))).log()
