"""Dense Transformers inputs from generated text GGUF shards."""

import torch
from publisher_sources import MissingReference


def boundary_tokens(reader):
    """Use the tokenizer in the fixture, including the absence of BOS/EOS."""
    return {
        name: field.contents() if (field := reader.fields.get("tokenizer.ggml." + name)) else None
        for name in ("bos_token_id", "eos_token_id")
    }


def undo_adjacent_pairs(weight, heads):
    """Restore the publisher's rotate-half channel order on a converter Q or K."""
    width, tail = weight.shape[0], weight.shape[1:]
    if width % (heads * 2):
        raise ValueError(f"invalid rotary packing {weight.shape}, {heads} heads")
    return weight.reshape(heads, width // heads // 2, 2, *tail).transpose(1, 2).reshape_as(weight)


def lfm3_rope(text):
    # The checkpoint's default progression plus partial_rotary_factor
    # maps to Transformers' proportional kernel. Its default kernel rotates
    # every channel, even with partial_rotary_factor in the configuration.
    full = text["rope_parameters"]["full_attention"]
    if full.get("partial_rotary_factor", 1.0) < 1 and full["rope_type"] == "default":
        full["rope_type"] = "proportional"


def translate(reader, tensors, family):
    arch = reader.fields["general.architecture"].contents()
    meta = {k[len(arch) + 1 :]: v.contents() for k, v in reader.fields.items() if k.startswith(arch + ".")}
    heads, kv = meta["attention.head_count"], meta["attention.head_count_kv"]
    width, layers = meta["embedding_length"], meta["block_count"]
    vocab = tensors["token_embd.weight"].shape[0]
    experts = meta.get("expert_count", 0)
    config = {
        **boundary_tokens(reader),
        "model_type": family,
        "hidden_size": width,
        "vocab_size": vocab,
        "tie_word_embeddings": "output.weight" not in tensors,
        "num_hidden_layers": layers,
        "max_position_embeddings": meta["context_length"],
        "num_attention_heads": heads,
        "num_key_value_heads": max(kv) if isinstance(kv, list) else kv,
        "rms_norm_eps": meta["attention.layer_norm_rms_epsilon"],
        "intermediate_size": meta.get("feed_forward_length", width),
    }
    names = {
        "attn_q": "self_attn.q_proj",
        "attn_k": "self_attn.k_proj",
        "attn_v": "self_attn.v_proj",
        "attn_output": "self_attn.o_proj",
        "attn_k_norm": "self_attn.k_norm",
        "attn_q_norm": "self_attn.q_norm",
        "attn_norm": "input_layernorm",
        "ffn_norm": "post_attention_layernorm",
        "ffn_down": "mlp.down_proj",
        "ffn_up": "mlp.up_proj",
        "ffn_gate": "mlp.gate_proj",
        "ffn_gate_inp": "mlp.gate",
    }
    top = {"token_embd": "model.embed_tokens", "output": "lm_head", "output_norm": "model.norm"}
    if family in {"qwen3", "llama", "mixtral"}:
        head_dim = meta.get("attention.key_length", width // heads)
        rope = {
            "rope_type": meta.get("rope.scaling.type", "default"),
            "rope_theta": meta.get("rope.freq_base", 1000000.0),
        }
        if rope["rope_type"] == "yarn":
            rope.update(
                factor=meta["rope.scaling.factor"],
                original_max_position_embeddings=meta["rope.scaling.original_context_length"],
            )
        config.update(head_dim=head_dim, rope_parameters=rope)
        if family == "mixtral":
            config.update(num_local_experts=experts, num_experts_per_tok=meta["expert_used_count"], sliding_window=None)
        elif experts:
            config.update(
                model_type="qwen3_moe",
                num_experts=experts,
                norm_topk_prob=True,
                num_experts_per_tok=meta["expert_used_count"],
                moe_intermediate_size=meta["expert_feed_forward_length"],
            )
        if family in {"llama", "mixtral"}:
            # The Llama converter interleaves adjacent real/imaginary rotary pairs.
            for layer in range(layers):
                for axis, count in (("q", heads), ("k", kv)):
                    name = f"blk.{layer}.attn_{axis}.weight"
                    w = tensors[name]
                    tensors[name] = w.reshape(count, head_dim // 2, 2, width).transpose(1, 2).reshape_as(w)
    elif family == "gemma4":
        pattern = meta["attention.sliding_window_pattern"]
        if pattern[-1]:
            raise ValueError("the final Gemma 4 layer must use full attention")
        if isinstance(kv, int):
            kv = [kv] * layers
        shared = meta.get("attention.shared_kv_layers", 0)
        full = pattern.index(False)
        config.update(
            model_type="gemma4_text",
            final_logit_softcapping=meta.get("final_logit_softcapping"),
            rope_parameters={
                "sliding_attention": {
                    "rope_type": "default",
                    "rope_theta": meta.get("rope.freq_base_swa", 10000.0),
                },
                "full_attention": {
                    "rope_type": "proportional",
                    "rope_theta": meta.get("rope.freq_base", 1000000.0),
                    "partial_rotary_factor": 0.25,
                },
            },
            head_dim=meta["attention.key_length_swa"],
            global_head_dim=meta["attention.key_length"],
            num_key_value_heads=kv[pattern.index(True)],
            num_global_key_value_heads=kv[full],
            num_kv_shared_layers=shared,
            attention_k_eq_v=f"blk.{full}.attn_v.weight" not in tensors,
            hidden_size_per_layer_input=meta.get("embedding_length_per_layer_input", 0),
            vocab_size_per_layer_input=vocab,
            sliding_window=meta["attention.sliding_window"],
            layer_types=["sliding_attention" if x else "full_attention" for x in pattern],
            enable_moe_block=bool(experts),
            num_experts=experts or None,
            top_k_experts=meta.get("expert_used_count"),
            moe_intermediate_size=meta.get("expert_feed_forward_length"),
        )
        names.update(
            ffn_norm="pre_feedforward_layernorm",
            post_attention_norm="post_attention_layernorm",
            post_ffw_norm="post_feedforward_layernorm",
            inp_gate="per_layer_input_gate",
            proj="per_layer_projection",
            post_norm="post_per_layer_input_norm",
            post_ffw_norm_1="post_feedforward_layernorm_1",
            post_ffw_norm_2="post_feedforward_layernorm_2",
            pre_ffw_norm_2="pre_feedforward_layernorm_2",
            ffn_gate_inp="router.proj",
        )
        top.update(
            per_layer_model_proj="model.per_layer_model_projection",
            per_layer_proj_norm="model.per_layer_projection_norm",
            per_layer_token_embd="model.embed_tokens_per_layer",
        )
    elif family in ("lfm2", "lfm3"):
        config.update(
            conv_L_cache=meta["shortconv.l_cache"], conv_bias=False, norm_eps=config["rms_norm_eps"]
        )
        names.update(
            attn_norm="operator_norm",
            ffn_norm="ffn_norm",
            ffn_down="feed_forward.w2",
            ffn_gate="feed_forward.w1",
            ffn_up="feed_forward.w3",
            attn_gate="self_attn.g_proj",
            post_attention_norm="post_operator_norm",
            post_ffw_norm="post_ffn_norm",
            ffn_gate_inp="feed_forward.gate",
        )
        top.update(output_norm="model.embedding_norm", token_embd_norm="model.embedding_norm")
        if family == "lfm2":
            names.update(
                attn_output="self_attn.out_proj",
                attn_q_norm="self_attn.q_layernorm",
                attn_k_norm="self_attn.k_layernorm",
            )
            dense = meta["leading_dense_block_count"]
            config.update(
                layer_types=["full_attention" if n else "conv" for n in kv],
                block_auto_adjust_ff_dim=False,
                rope_theta=meta["rope.freq_base"],
                full_attn_idxs=[i for i, count in enumerate(kv) if count],
            )
            if dense < layers:
                config.update(
                    model_type="lfm2_moe",
                    num_dense_layers=dense,
                    num_experts=experts,
                    num_experts_per_tok=meta["expert_used_count"],
                    norm_topk_prob=True,
                    moe_intermediate_size=meta["expert_feed_forward_length"],
                    use_expert_bias=True,
                    routed_scaling_factor=1.0,
                )
        else:
            config.update(
                head_dim=width // heads,
                use_sandwich_norm=True,
                sliding_window=meta["attention.sliding_window"],
                layer_types=[
                    "conv" if not count else "sliding_attention" if swa else "full_attention"
                    for count, swa in zip(kv, meta["attention.sliding_window_pattern"], strict=True)
                ],
                rope_parameters={
                    "full_attention": {
                        "rope_type": "proportional",
                        "rope_theta": meta["rope.freq_base"],
                        "partial_rotary_factor": 0.5,
                    },
                    "sliding_attention": {"rope_type": "default", "rope_theta": meta["rope.freq_base_swa"]},
                },
            )
    elif family in ("deepseek_v3", "glm4_moe_lite", "mistral4"):
        rope = meta["rope.dimension_count"]
        config.update(
            num_key_value_heads=heads,
            q_lora_rank=meta["attention.q_lora_rank"],
            kv_lora_rank=meta["attention.kv_lora_rank"],
            qk_rope_head_dim=rope,
            qk_nope_head_dim=meta.get("attention.key_length_mla", meta["attention.key_length"]) - rope,
            v_head_dim=meta.get("attention.value_length_mla", meta["attention.value_length"]),
            n_routed_experts=experts,
            n_shared_experts=meta["expert_shared_count"],
            num_experts_per_tok=meta["expert_used_count"],
            n_group=1,
            topk_group=1,
            routed_scaling_factor=meta["expert_weights_scale"],
            norm_topk_prob=meta["expert_weights_norm"],
            moe_intermediate_size=meta["expert_feed_forward_length"],
            first_k_dense_replace=meta["leading_dense_block_count"],
            rope_parameters={"rope_type": "default", "rope_theta": meta["rope.freq_base"]},
        )
        if meta.get("rope.scaling.type") == "yarn":
            config["rope_parameters"].update(
                rope_type="yarn",
                factor=meta["rope.scaling.factor"],
                original_max_position_embeddings=meta["rope.scaling.original_context_length"],
                mscale=1.0,
                mscale_all_dim=1.0,
                beta_fast=32.0,
                beta_slow=1.0,
            )
        names.update(
            attn_q_a="self_attn.q_a_proj",
            attn_q_b="self_attn.q_b_proj",
            attn_kv_a_mqa="self_attn.kv_a_proj_with_mqa",
            attn_kv_b="self_attn.kv_b_proj",
            attn_q_a_norm="self_attn.q_a_layernorm",
            attn_kv_a_norm="self_attn.kv_a_layernorm",
            ffn_gate_shexp="mlp.shared_experts.gate_proj",
            ffn_up_shexp="mlp.shared_experts.up_proj",
            ffn_down_shexp="mlp.shared_experts.down_proj",
        )
        if family == "mistral4":
            config["rope_parameters"]["llama_4_scaling_beta"] = meta.get("attention.temperature_scale", 0.1)
    elif family == "nemotron_h":
        pattern = "".join(
            "M"
            if f"blk.{i}.ssm_a" in tensors
            else "*"
            if kv[i]
            else "E"
            if f"blk.{i}.ffn_up_exps.weight" in tensors
            else "-"
            for i in range(layers)
        )
        inner, rank = meta["ssm.inner_size"], meta["ssm.time_step_rank"]
        config.update(
            hybrid_override_pattern=pattern,
            intermediate_size=max(meta["feed_forward_length"]),
            head_dim=meta["attention.key_length"],
            ssm_state_size=meta["ssm.state_size"],
            mamba_num_heads=rank,
            mamba_head_dim=inner // rank,
            n_groups=meta["ssm.group_count"],
            conv_kernel=meta["ssm.conv_kernel"],
            expand=inner // width,
            use_conv_bias=True,
        )
        if experts:
            config.update(
                n_routed_experts=experts,
                num_experts_per_tok=meta["expert_used_count"],
                n_shared_experts=meta["expert_shared_count"],
                routed_scaling_factor=meta["expert_weights_scale"],
                moe_intermediate_size=meta["expert_feed_forward_length"],
                moe_shared_expert_intermediate_size=meta["expert_shared_feed_forward_length"],
            )
        top.update(token_embd="model.embeddings", output_norm="model.norm_f")
        names = {
            "attn_norm": "norm",
            "attn_q": "mixer.q_proj",
            "attn_k": "mixer.k_proj",
            "attn_v": "mixer.v_proj",
            "attn_output": "mixer.o_proj",
            "ssm_in": "mixer.in_proj",
            "ssm_out": "mixer.out_proj",
            "ffn_up": "mixer.up_proj",
            "ffn_down": "mixer.down_proj",
            "ffn_gate_inp": "mixer.gate",
            "ffn_up_shexp": "mixer.shared_experts.up_proj",
            "ffn_down_shexp": "mixer.shared_experts.down_proj",
        }
    elif family in {"muse_glimmer", "muse_spark"}:
        pattern = meta["attention.sliding_window_pattern"]
        if isinstance(pattern, int):
            pattern = [(i + 1) % pattern != 0 for i in range(layers)]
        theta = meta.get("rope.freq_base_swa", meta.get("rope.freq_base"))
        config.update(
            model_type=family + "_text",
            head_dim=meta["attention.key_length"],
            post_norm_eps=meta.get("post_norm_epsilon", 1e-8),
            sliding_window=meta["attention.sliding_window"],
            layer_types=["sliding_attention" if x else "full_attention" for x in pattern],
            layer_rope_theta=[theta if x else 0.0 for x in pattern],
            rope_parameters={"rope_type": "default", "rope_theta": theta},
            output_multiplier=meta["logit_scale"],
            final_logit_softcapping=meta["final_logit_softcapping"],
        )
        names.update(
            attn_gate="self_attn.gate_proj",
            ffn_norm="pre_feedforward_layernorm",
            post_attention_norm="post_attention_layernorm",
            post_ffw_norm="post_feedforward_layernorm",
        )
        if family == "muse_spark":
            config.update(
                num_local_experts=experts,
                num_experts_per_tok=meta["expert_used_count"],
                num_shared_experts=0,
                moe_hidden_size=meta["moe_latent_size"],
                moe_intermediate_size=meta["expert_feed_forward_length"],
                mlp_layer_types=["sparse"] * layers,
                residual_gate_temperature=0.3,
                routed_scaling_factor=meta["expert_weights_scale"],
            )
            names.update(
                ffn_latent_down="mlp.pre_expert_proj",
                ffn_latent_up="mlp.post_expert_proj",
                ffn_pre_exp_norm="mlp.pre_expert_norm",
                ffn_post_exp_norm="mlp.experts.post_expert_norm",
            )
    elif family == "deepseek_v4":
        config.pop("intermediate_size")  # aliases moe_intermediate_size
        config.update(
            head_dim=meta["attention.key_length"],
            qk_rope_head_dim=meta["rope.dimension_count"],
            q_lora_rank=meta["attention.q_lora_rank"],
            o_lora_rank=meta["attention.output_lora_rank"],
            o_groups=meta["attention.output_group_count"],
            index_n_heads=meta["attention.indexer.head_count"],
            index_head_dim=meta["attention.indexer.key_length"],
            index_topk=meta["attention.indexer.top_k"],
            sliding_window=meta["attention.sliding_window"],
            compress_ratios=meta["attention.compress_ratios"],
            rope_theta=meta["rope.freq_base"],
            compress_rope_theta=meta["attention.compress_rope_freq_base"],
            rope_scaling={
                "type": "yarn",
                "factor": meta["rope.scaling.factor"],
                "original_max_position_embeddings": meta["rope.scaling.original_context_length"],
                "beta_fast": 32.0,
                "beta_slow": 1.0,
            },
            hc_mult=meta["hyper_connection.count"],
            hc_sinkhorn_iters=meta["hyper_connection.sinkhorn_iterations"],
            hc_eps=meta["hyper_connection.epsilon"],
            n_routed_experts=experts,
            n_shared_experts=meta["expert_shared_count"],
            num_experts_per_tok=meta["expert_used_count"],
            num_hash_layers=meta["hash_layer_count"],
            moe_intermediate_size=meta["expert_feed_forward_length"],
            routed_scaling_factor=meta["expert_weights_scale"],
            swiglu_limit=meta["swiglu_clamp_exp"][0],
        )
        names.update(
            attn_q_a="self_attn.q_a_proj",
            attn_q_a_norm="self_attn.q_a_norm",
            attn_q_b="self_attn.q_b_proj",
            attn_kv="self_attn.kv_proj",
            attn_kv_a_norm="self_attn.kv_norm",
            attn_output_a="self_attn.o_a_proj",
            attn_output_b="self_attn.o_b_proj",
            ffn_down_shexp="mlp.shared_experts.down_proj",
            ffn_up_shexp="mlp.shared_experts.up_proj",
            ffn_gate_shexp="mlp.shared_experts.gate_proj",
        )
        for key, dst in (
            ("attn_compressor_", "self_attn.compressor."),
            ("indexer_compressor_", "self_attn.compressor.indexer."),
        ):
            for stem, target in (("gate", "gate_proj"), ("kv", "kv_proj"), ("norm", "kv_norm")):
                names[key + stem] = dst + target
        names["indexer.attn_q_b"] = "self_attn.compressor.indexer.q_b_proj"
        names["indexer.proj"] = "self_attn.compressor.indexer.scorer.weights_proj"
    elif family == "gpt_oss":
        # GGUF without a scaling record denotes ordinary RoPE. The HF
        # default for the released long-context model is 32x YaRN.
        rope = {
            "rope_type": meta.get("rope.scaling.type", "default"),
            "rope_theta": meta.get("rope.freq_base", 150000.0),
        }
        if rope["rope_type"] == "yarn":
            rope.update(
                factor=meta["rope.scaling.factor"],
                original_max_position_embeddings=meta["rope.scaling.original_context_length"],
                beta_fast=meta.get("rope.scaling.yarn_beta_fast", 32.0),
                beta_slow=meta.get("rope.scaling.yarn_beta_slow", 1.0),
                truncate=False,
            )
        elif rope["rope_type"] != "default":
            raise ValueError(f"unknown GPT-OSS rotary scaling: {rope}")
        config.update(
            rope_parameters=rope,
            num_local_experts=experts,
            num_experts_per_tok=meta["expert_used_count"],
            head_dim=tensors["blk.0.attn_q.weight"].shape[0] // heads,
            sliding_window=meta["attention.sliding_window"],
            intermediate_size=meta["expert_feed_forward_length"],
            layer_types=["sliding_attention" if i % 2 == 0 else "full_attention" for i in range(layers)],
        )
        names.update(
            attn_post_norm="post_attention_layernorm",
            post_attention_norm="post_attention_layernorm",
            ffn_gate_inp="mlp.router",
        )
    else:
        raise MissingReference(f"unknown GGUF converter for {family}")

    weights = {}
    if family == "deepseek_v4":
        for key in ("base", "fn", "scale"):
            weights["model.hc_head.hc_" + key] = tensors.pop("output_hc_" + key + ".weight")
    if "rope_freqs.weight" in tensors:
        factors = tensors.pop("rope_freqs.weight")
        # These converters store a divisor per rotary pair. The inactive
        # suffix encodes the publisher's proportional (unrotated) channels.
        if family not in {"gemma4", "lfm3"}:
            raise ValueError(f"unhandled {family} rotary factors")
        pairs = config.get("global_head_dim", config["head_dim"]) // 2
        rope = config["rope_parameters"]["full_attention"]
        count = int(pairs * rope["partial_rotary_factor"])
        if (
            factors.shape != (pairs,)
            or rope["rope_type"] != "proportional"
            or not torch.all(factors[:count] == 1)
            or not torch.all(factors[count:] == 1e30)
        ):
            raise ValueError("unexpected rotary frequency factors")
    for src, dst in top.items():
        if src + ".weight" in tensors:
            weights[dst + ".weight"] = tensors.pop(src + ".weight")
    for layer in range(layers):
        src, dst = f"blk.{layer}.", f"model.layers.{layer}."
        if family == "deepseek_v4":
            for key in ("base", "fn", "scale"):
                for block in ("attn", "ffn"):
                    weights[dst + block + "_hc." + key] = tensors.pop(
                        src + "hc_" + block + "_" + key + ".weight"
                    )
            for key, name in (
                ("attn_compressor_ape", "self_attn.compressor.position_bias"),
                ("indexer_compressor_ape", "self_attn.compressor.indexer.position_bias"),
                ("ffn_gate_tid2eid", "mlp.gate.tid2eid"),
            ):
                if src + key + ".weight" in tensors:
                    weights[dst + name] = tensors.pop(src + key + ".weight")
        if family in {"muse_glimmer", "muse_spark"}:
            q = tensors.pop(src + "attn_q_norm.weight")
            k = tensors.pop(src + "attn_k_norm.weight")
            scale = config.setdefault("qk_scale_factor", float(q[0]))
            if not torch.all(q == scale) or not torch.all(k == 1):
                raise ValueError("Muse attention scale has no publisher equivalent")
            if family == "muse_spark":
                for prefix, target in (("attn", "attention"), ("ffn", "feedforward")):
                    alpha = tensors.pop(src + prefix + "_resid_alpha.weight")
                    beta = tensors.pop(src + prefix + "_resid_beta.weight")
                    if not torch.equal(alpha, (1 - beta.square()).sqrt()):
                        raise ValueError("inconsistent Muse residual coefficients")
                    weights[dst + "post_" + target + "_residual_gate.gate"] = (
                        torch.logit(beta) * config["residual_gate_temperature"]
                    )
        # Shared Gemma layers read an earlier layer's cache, even when the
        # conversion includes unused copies of the key and value projections.
        if family == "gemma4" and layer >= layers - shared:
            for unused in ("attn_k.weight", "attn_v.weight", "attn_k_norm.weight"):
                tensors.pop(src + unused, None)
        for key, name in names.items():
            for suffix in (".weight", ".bias"):
                if src + key + suffix in tensors:
                    tensor = tensors.pop(src + key + suffix)
                    if family == "lfm3" and suffix == ".weight" and src + key + ".scale" in tensors:
                        # gguf decodes the E4M3 block scale. The matrix multiplier
                        # applies to weights, the input scale only to packed activations.
                        tensor *= tensors.pop(src + key + ".scale").reshape(())
                        tensors.pop(src + key + ".input_scale").reshape(())
                    weights[dst + name + suffix] = tensor
        if family in {"muse_glimmer", "muse_spark"}:
            # GGUF stores adjacent RoPE pairs. The publisher rotates the
            # two channel halves. NoPE blocks need no channel permutation.
            if pattern[layer]:
                for axis, count in (("q", heads), ("k", kv)):
                    name = dst + "self_attn." + axis + "_proj.weight"
                    w = weights[name]
                    weights[name] = undo_adjacent_pairs(w, count)
            for name in (
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
                "mlp.pre_expert_norm",
                "mlp.experts.post_expert_norm",
            ):
                key = dst + name + ".weight"
                if key in weights:
                    weights[key] -= 1
            if family == "muse_spark":
                weights[dst + "mlp.gate.weight"] /= config["output_multiplier"]
        if family == "nemotron_h":
            if src + "ssm_a" in tensors:
                weights[dst + "mixer.A_log"] = (-tensors.pop(src + "ssm_a").flatten()).log()
                for key, name in (
                    ("ssm_d", "D"),
                    ("ssm_dt.bias", "dt_bias"),
                    ("ssm_norm.weight", "norm.weight"),
                    ("ssm_conv1d.bias", "conv1d.bias"),
                ):
                    weights[dst + "mixer." + name] = tensors.pop(src + key).flatten()
                weights[dst + "mixer.conv1d.weight"] = tensors.pop(src + "ssm_conv1d.weight").unsqueeze(1)
            if src + "ffn_down_exps.weight" in tensors:
                for proj in ("up", "down"):
                    weights[dst + "mixer.experts." + proj + "_proj"] = tensors.pop(
                        src + "ffn_" + proj + "_exps.weight"
                    )
                weights[dst + "mixer.gate.e_score_correction_bias"] = tensors.pop(src + "exp_probs_b.bias")
            continue
        for key, name in (
            ("layer_output_scale.weight", "layer_scalar"),
            ("ffn_gate_inp.scale", "router.scale"),
            ("ffn_down_exps.scale", "router.per_expert_scale"),
            ("attn_sinks.weight", "self_attn.sinks"),
            (
                "exp_probs_b.bias",
                "feed_forward.expert_bias" if family == "lfm2" else "mlp.gate.e_score_correction_bias",
            ),
        ):
            if src + key in tensors:
                weights[dst + name] = tensors.pop(src + key)
        if src + "shortconv.conv.weight" in tensors:
            for proj in ("conv", "in_proj", "out_proj"):
                value = tensors.pop(src + "shortconv." + proj + ".weight")
                weights[dst + "conv." + proj + ".weight"] = value.unsqueeze(1) if proj == "conv" else value
        if src + "attn_k_b.weight" in tensors:
            k = tensors.pop(src + "attn_k_b.weight").transpose(1, 2)
            v = tensors.pop(src + "attn_v_b.weight")
            weights[dst + "self_attn.kv_b_proj.weight"] = torch.cat((k, v), 1).flatten(0, 1)
        if family == "mixtral" and src + "ffn_gate.0.weight" in tensors:
            for field in ("gate", "up", "down"):
                tensors[src + f"ffn_{field}_exps.weight"] = torch.stack(
                    [tensors.pop(src + f"ffn_{field}.{i}.weight") for i in range(experts)]
                )
        if src + "ffn_down_exps.weight" in tensors:
            base = dst + {"gemma4": "", "lfm2": "feed_forward."}.get(family, "mlp.") + "experts."
            for suffix in ["weight", "bias"] if family == "gpt_oss" else ["weight"]:
                down = tensors.pop(src + "ffn_down_exps." + suffix)
                if src + "ffn_gate_up_exps." + suffix in tensors:
                    fused = tensors.pop(src + "ffn_gate_up_exps." + suffix)
                else:
                    gate = tensors.pop(src + "ffn_gate_exps." + suffix)
                    up = tensors.pop(src + "ffn_up_exps." + suffix)
                    fused = (
                        torch.stack((gate, up), 2).flatten(1, 2)
                        if family == "gpt_oss"
                        else torch.cat((gate, up), 1)
                    )
                if family == "gpt_oss" and suffix == "weight":
                    down, fused = down.mT, fused.mT
                end = "_bias" if suffix == "bias" else ""
                weights[base + "gate_up_proj" + end] = fused
                weights[base + "down_proj" + end] = down
    basename = reader.fields.get("general.basename")
    if family == "llama" and basename is not None and basename.contents() == "Phi-4":
        # The converter splits Phi-4's fused projections and interleaves
        # rotary pairs in Q and K. The loop above restores those pairs.
        config.update(model_type="phi3", original_max_position_embeddings=config["max_position_embeddings"])
        for layer in range(layers):
            for block, axes, fused in (
                ("self_attn", ("q", "k", "v"), "qkv"),
                ("mlp", ("gate", "up"), "gate_up"),
            ):
                root = f"model.layers.{layer}.{block}."
                weights[root + fused + "_proj.weight"] = torch.cat(
                    [weights.pop(root + axis + "_proj.weight") for axis in axes]
                )
    if tensors:
        raise ValueError(f"unmapped GGUF tensors: {list(tensors)[:6]}")
    return config, weights
