"""Reconstruct publisher vision and text parameters from GGUF companion pairs."""

import gguf_text
import qwen4_reference
import torch


def qwen_text(reader, tensors, family, *, prediction=False):
    if family == "qwen4_exp":
        cfg = qwen4_reference.configuration(reader)
        return cfg, qwen4_reference.translate(reader, tensors, cfg)
    arch = reader.fields["general.architecture"].contents()
    meta = {k[len(arch) + 1 :]: v.contents() for k, v in reader.fields.items() if k.startswith(arch + ".")}
    hybrid = family == "qwen3_5"
    layers = meta["block_count"] - meta.get("nextn_predict_layers", 0)
    head = meta["attention.key_length"]
    experts = meta.get("expert_count")
    kind = family + ("_moe" if hybrid and experts else "")
    cfg = {
        "model_type": kind + "_text",
        "hidden_size": meta["embedding_length"],
        "num_hidden_layers": layers,
        "max_position_embeddings": meta["context_length"],
        "intermediate_size": meta["feed_forward_length"],
        "vocab_size": tensors["token_embd.weight"].shape[0],
        "head_dim": head,
        "num_attention_heads": meta["attention.head_count"],
        "num_key_value_heads": meta["attention.head_count_kv"],
        "rms_norm_eps": meta["attention.layer_norm_rms_epsilon"],
        "tie_word_embeddings": "output.weight" not in tensors,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": meta["rope.freq_base"],
            "partial_rotary_factor": meta.get("rope.dimension_count", head) / head,
            "mrope_interleaved": True,
            "mrope_section": meta["rope.dimension_sections"][:3],
        },
    }
    if experts:
        cfg.update(
            num_experts=experts,
            num_experts_per_tok=meta["expert_used_count"],
            moe_intermediate_size=meta["expert_feed_forward_length"],
            shared_expert_intermediate_size=meta.get("expert_shared_feed_forward_length", 0),
        )
    if hybrid:
        cfg.update(
            linear_conv_kernel_dim=meta["ssm.conv_kernel"],
            linear_num_key_heads=meta["ssm.group_count"],
            linear_num_value_heads=meta["ssm.time_step_rank"],
            linear_key_head_dim=meta["ssm.state_size"],
            linear_value_head_dim=meta["ssm.inner_size"] // meta["ssm.time_step_rank"],
            layer_types=[
                "linear_attention" if f"blk.{i}.ssm_a" in tensors else "full_attention" for i in range(layers)
            ],
        )
    out = {"model.embed_tokens.weight": tensors.pop("token_embd.weight")}
    if not cfg["tie_word_embeddings"]:
        out["lm_head.weight"] = tensors.pop("output.weight")

    def norm(key):
        value = tensors.pop(key + ".weight")
        return value - 1 if hybrid else value

    out["model.norm.weight"] = norm("output_norm")
    for i in range(layers + int(prediction)):
        src, dst = f"blk.{i}.", f"model.layers.{i}."
        if i == layers:
            out["mtp.fc.weight"] = tensors.pop(src + "nextn.eh_proj.weight")
            for key, name in (
                ("enorm", "pre_fc_norm_embedding"),
                ("hnorm", "pre_fc_norm_hidden"),
                ("shared_head_norm", "norm"),
            ):
                out["mtp." + name + ".weight"] = norm(src + "nextn." + key)
            dst = "mtp.layers.0."

        def take(key, src=src):
            return tensors.pop(src + key + ".weight")

        out[dst + "input_layernorm.weight"] = norm(src + "attn_norm")
        out[dst + "post_attention_layernorm.weight"] = norm(
            src + ("post_attention_norm" if hybrid else "ffn_norm")
        )
        if src + "ssm_a" in tensors:
            qwen4_reference.linear_attention(cfg, src, dst, tensors, out)
        else:
            for axis in "qkv":
                out[dst + f"self_attn.{axis}_proj.weight"] = take("attn_" + axis)
            for axis in "qk":
                out[dst + f"self_attn.{axis}_norm.weight"] = norm(src + "attn_" + axis + "_norm")
            out[dst + "self_attn.o_proj.weight"] = take("attn_output")
        if experts:
            out[dst + "mlp.gate.weight"] = take("ffn_gate_inp")
            out[dst + "mlp.experts.gate_up_proj"] = torch.cat((take("ffn_gate_exps"), take("ffn_up_exps")), 1)
            out[dst + "mlp.experts.down_proj"] = take("ffn_down_exps")
            if hybrid:
                out[dst + "mlp.shared_expert_gate.weight"] = take("ffn_gate_inp_shexp").reshape(1, -1)
                for key in ("gate", "up", "down"):
                    out[dst + f"mlp.shared_expert.{key}_proj.weight"] = take("ffn_" + key + "_shexp")
        else:
            for key in ("gate", "up", "down"):
                out[dst + f"mlp.{key}_proj.weight"] = take("ffn_" + key)
    if prediction and tensors:
        raise ValueError(f"unmapped Qwen prediction tensors: {list(tensors)[:6]}")
    # nextn prediction layers are not invoked by ordinary image generation.
    if any(not (meta.get("nextn_predict_layers") and k.startswith(f"blk.{layers}.")) for k in tensors):
        raise ValueError(f"unmapped text weights: {list(tensors)[:6]}")
    return cfg, out


def translate(path, family, read):
    (projector,) = path.parent.glob("mmproj-*.gguf")
    reader, vision = read(projector)
    meta = {
        k.removeprefix("clip.vision."): v.contents()
        for k, v in reader.fields.items()
        if k.startswith("clip.vision.")
    }
    audio = {
        k.removeprefix("clip.audio."): v.contents()
        for k, v in reader.fields.items()
        if k.startswith("clip.audio.")
    }
    return model(path, family, read, meta, vision, audio), meta


def model(path, family, read, meta, vision, audio):
    if family in {"muse_glimmer", "muse_spark"}:
        return muse(*read(path), meta, vision, family, audio)
    if family == "inkling":
        import gguf_inkling

        reader, tensors = read(path)
        text, state = gguf_inkling.translate(reader, tensors, family)
        tokens = reader.fields["tokenizer.ggml.tokens"].contents()
        cfg = {
            "model_type": "inkling_mm_model",
            "text_config": text,
            "image_bos_token_id": tokens.index("<|content_image|>"),
            "audio_bos_token_id": tokens.index("<|content_audio_input|>"),
            "image_token_id": tokens.index("<|unused_200054|>"),
            "audio_token_id": tokens.index("<|unused_200053|>"),
            "vision_config": {
                "text_hidden_size": text["hidden_size"],
                "num_hidden_layers": 4,
                "patch_size": 40,
                "temporal_patch_size": 2,
            },
            "audio_config": {
                "text_hidden_size": text["hidden_size"],
                "num_codebooks": 80,
                "codebook_size": 16,
            },
        }
        state["audio_tower.embed_audio_tokens.weight"] = vision.pop("a.dmel.embedding.weight")
        state["audio_tower.norm.weight"] = vision.pop("a.dmel.final_norm.weight")
        for i in range(4):
            dst = f"vision_tower.encoder_layers.{i}."
            state[dst + "projection.weight"] = vision.pop(f"v.hmlp.{i}.linear.weight")
            if i < 3:
                state[dst + "layer_norm.weight"] = vision.pop(f"v.hmlp.{i}.norm.weight")
        state["vision_tower.final_norm.weight"] = vision.pop("v.hmlp.final_norm.weight")
        if vision:
            raise ValueError(f"unmapped Inkling media weights: {list(vision)}")
        return cfg, state
    if family == "inkling2_loop":
        return inkling2(*read(path), meta, vision)
    if family == "lfm3_vl":
        return lfm3(*read(path), meta, vision)
    if family == "gemma4":
        return gemma(*read(path), meta, vision, audio)
    text, out = qwen_text(*read(path), family)
    cfg = {
        "model_type": text["model_type"].removesuffix("_text"),
        "text_config": text,
        "image_token_id": 60,
        "video_token_id": 61,
        "vision_start_token_id": 62,
        "vision_end_token_id": 63,
        "vision_config": {
            "depth": meta["block_count"],
            "hidden_size": meta["embedding_length"],
            "intermediate_size": meta["feed_forward_length"],
            "num_heads": meta["attention.head_count"],
            "num_position_embeddings": vision["v.position_embd.weight"].shape[0],
            "patch_size": meta["patch_size"],
            "temporal_patch_size": 2,
            "spatial_merge_size": meta["spatial_merge_size"],
            "out_hidden_size": meta["projection_dim"],
            "deepstack_visual_indexes": [i for i, x in enumerate(meta["is_deepstack_layers"]) if x],
        },
    }

    def pair(src, dst):
        for suffix in (".bias", ".weight"):
            out["model.visual." + dst + suffix] = vision.pop(src + suffix)

    out["model.visual.patch_embed.proj.weight"] = torch.stack(
        (vision.pop("v.patch_embd.weight"), vision.pop("v.patch_embd.weight.1")), 2
    )
    out["model.visual.patch_embed.proj.bias"] = vision.pop("v.patch_embd.bias")
    out["model.visual.pos_embed.weight"] = vision.pop("v.position_embd.weight")
    for i in range(meta["block_count"]):
        for src, dst in (
            ("ln1", "norm1"),
            ("ln2", "norm2"),
            ("attn_qkv", "attn.qkv"),
            ("attn_out", "attn.proj"),
            ("ffn_up", "mlp.linear_fc1"),
            ("ffn_down", "mlp.linear_fc2"),
        ):
            pair(f"v.blk.{i}." + src, f"blocks.{i}." + dst)
    for i in range(sum(meta["is_deepstack_layers"])):
        for src, dst in (("norm", "norm"), ("fc1", "linear_fc1"), ("fc2", "linear_fc2")):
            pair(f"v.deepstack.{i}." + src, f"deepstack_merger_list.{i}." + dst)
    for src, dst in (("v.post_ln", "norm"), ("mm.0", "linear_fc1"), ("mm.2", "linear_fc2")):
        pair(src, "merger." + dst)
    if vision:
        raise ValueError(f"unmapped vision weights: {list(vision)}")
    return cfg, out


def gemma_audio(meta, params, out):
    base = "model.audio_tower."
    out["model.embed_audio.embedding_projection.weight"] = params.pop("mm.a.input_projection.weight")
    if meta["projector_type"] == "gemma4ua":
        width = meta["embedding_length"]
        return {
            "model_type": "gemma4_unified_audio",
            "audio_samples_per_token": width,
            "audio_embed_dim": width,
            "hidden_size": width,
            "output_proj_dims": width,
            "rms_norm_eps": meta["attention.layer_norm_epsilon"],
        }
    config = {
        "model_type": "gemma4_audio",
        "hidden_size": meta["embedding_length"],
        "num_hidden_layers": meta["block_count"],
        "num_attention_heads": meta["attention.head_count"],
        "output_proj_dims": params["a.pre_encode.out.weight"].shape[0],
        "conv_kernel_size": meta["conv_kernel_size"],
        "residual_weight": meta["residual_weight"],
        "subsampling_conv_channels": meta["subsampling_conv_channels"],
        "rms_norm_eps": meta["attention.layer_norm_rms_epsilon"],
        "use_clipped_linears": "a.blk.0.attn_q.input_max" in params,
    }
    for field in ("chunk_size", "context_left", "context_right", "invalid_logits_value", "logit_cap"):
        config["attention_" + field] = meta["attention." + field]
    sub = base + "subsample_conv_projection."
    for i in range(2):
        out[sub + f"layer{i}.conv.weight"] = params.pop(f"a.conv1d.{i}.weight")
        out[sub + f"layer{i}.norm.weight"] = params.pop(f"a.conv1d.{i}.norm.weight")
    out[sub + "input_proj_linear.weight"] = params.pop("a.input_projection.weight")
    for suffix in ("weight", "bias"):
        if "a.pre_encode.out." + suffix in params:
            out[base + "output_proj." + suffix] = params.pop("a.pre_encode.out." + suffix)
    names = {
        "attn_pre_norm": "norm_pre_attn",
        "attn_post_norm": "norm_post_attn",
        "attn_k_rel": "self_attn.relative_k_proj",
        "attn_out": "self_attn.post.linear",
        "conv_norm": "lconv1d.pre_layer_norm",
        "norm_conv": "lconv1d.conv_norm",
        "conv_pw1": "lconv1d.linear_start.linear",
        "conv_pw2": "lconv1d.linear_end.linear",
        "conv_dw": "lconv1d.depthwise_conv1d",
        "ln2": "norm_out",
    }
    for axis in "qkv":
        names["attn_" + axis] = f"self_attn.{axis}_proj.linear"
    for idx, suffix in enumerate(("", "_1"), 1):
        for field, role in (
            ("norm", "pre_layer_norm"),
            ("post_norm", "post_layer_norm"),
            ("up", "ffw_layer_1.linear"),
            ("down", "ffw_layer_2.linear"),
        ):
            names["ffn_" + field + suffix] = f"feed_forward{idx}." + role
    for i in range(meta["block_count"]):
        src, dst = f"a.blk.{i}.", base + f"layers.{i}."
        # ggml-org conversion/gemma.py (53b9ff20f9a869f04674c1466262959a17570999)
        # stores softplus(per_dim_scale). Transformers applies softplus in attention.
        scale = params.pop(src + "per_dim_scale.weight")
        if not (torch.isfinite(scale) & (scale > 0)).all():
            raise ValueError(f"{src}per_dim_scale.weight must be finite and positive")
        out[dst + "self_attn.per_dim_scale"] = scale + (-torch.expm1(-scale)).log()
        for key, name in names.items():
            value = params.pop(src + key + ".weight")
            out[dst + name + ".weight"] = value[:, None] if key == "conv_dw" else value
            if name.endswith(".linear") and config["use_clipped_linears"]:
                for limit in ("input_min", "output_min", "input_max", "output_max"):
                    out[dst + name.removesuffix("linear") + limit] = params.pop(
                        src + key + "." + limit
                    ).reshape(())
    return config


def gemma(reader, tensors, meta, vision, audio):
    text, out = gguf_text.translate(reader, tensors, "gemma4")
    # Gemma 4 E2B and E4B use a causal image span. The larger and
    # unified variants use the vision-only bidirectional mask.
    if not text["hidden_size_per_layer_input"]:
        text["use_bidirectional_attention"] = "vision"
    if meta["projector_type"] == "gemma4uv":
        text["model_type"] = "gemma4_unified_text"
        cfg = {
            "model_type": "gemma4_unified",
            "text_config": text,
            "image_token_id": reader.fields["gemma4.image_token_id"].contents(),
            "video_token_id": reader.fields["gemma4.video_token_id"].contents(),
            "boi_token_id": reader.fields["gemma4.boi_token_id"].contents(),
            "eoi_token_id": reader.fields["gemma4.eoi_token_id"].contents(),
            "audio_token_id": reader.fields["gemma4.audio_token_id"].contents(),
            "boa_token_id": reader.fields["gemma4.boa_token_id"].contents(),
            "eoa_token_id": reader.fields["gemma4.eoa_token_id"].contents(),
            "vision_soft_tokens_per_image": meta["max_soft_tokens"],
            "audio_config": gemma_audio(audio, vision, out),
            "vision_config": {
                "model_type": "gemma4_unified_vision",
                "patch_size": meta["patch_size"],
                "model_patch_size": 3 * meta["patch_size"],
                "pooling_kernel_size": 3,
                "mm_embed_dim": meta["embedding_length"],
                "output_proj_dims": meta["embedding_length"],
                "mm_posemb_size": vision["v.position_embd.weight"].shape[1],
                "rms_norm_eps": meta["attention.layer_norm_epsilon"],
            },
        }
        out["model.embed_vision.embedding_projection.weight"] = vision.pop("mm.input_projection.weight")
        base = "model.vision_embedder."
        out[base + "pos_embedding"] = vision.pop("v.position_embd.weight").transpose(0, 1)
        for key, target in (
            ("patch_embd", "patch_dense"),
            ("patch_norm.1", "patch_ln1"),
            ("patch_norm.2", "patch_ln2"),
            ("patch_norm.3", "pos_norm"),
        ):
            for suffix in (".bias", ".weight"):
                value = vision.pop("v." + key + suffix)
                # The converter packs each patch in CHW order. Reverse the
                # permutation of both affine vectors and the input columns
                # before calling the publisher on its interleaved RGB patches.
                if key == "patch_norm.1" or (key == "patch_embd" and suffix == ".weight"):
                    side = cfg["vision_config"]["model_patch_size"]
                    value = value.unflatten(-1, (3, side, side)).movedim(-3, -1).flatten(-3)
                out[base + target + suffix] = value
        if vision:
            raise ValueError(f"unmapped Gemma unified weights: {list(vision)}")
        return cfg, out
    cfg = {
        "model_type": "gemma4",
        "text_config": text,
        "image_token_id": reader.fields["gemma4.image_token_id"].contents(),
        "video_token_id": reader.fields["gemma4.video_token_id"].contents(),
        "boi_token_id": reader.fields["gemma4.boi_token_id"].contents(),
        "eoi_token_id": reader.fields["gemma4.eoi_token_id"].contents(),
        "vision_soft_tokens_per_image": meta["max_soft_tokens"],
        "vision_config": {
            "model_type": "gemma4_vision",
            "num_hidden_layers": meta["block_count"],
            "hidden_size": meta["embedding_length"],
            "intermediate_size": meta["feed_forward_length"],
            "num_attention_heads": meta["attention.head_count"],
            "num_key_value_heads": meta["attention.head_count"],
            "head_dim": meta["embedding_length"] // meta["attention.head_count"],
            "patch_size": meta["patch_size"],
            "pooling_kernel_size": meta["pooling_kernel_size"],
            "position_embedding_size": meta["position_embedding_size"],
            "use_clipped_linears": "v.blk.0.attn_q.input_max" in vision,
            "standardize": "v.std_bias" in vision,
        },
    }
    if audio:
        cfg.update(
            audio_token_id=reader.fields["gemma4.audio_token_id"].contents(),
            boa_token_id=reader.fields["gemma4.boa_token_id"].contents(),
            eoa_token_id=reader.fields["gemma4.eoa_token_id"].contents(),
            audio_config=gemma_audio(audio, vision, out),
        )
    base = "model.vision_tower."
    out["model.embed_vision.embedding_projection.weight"] = vision.pop("mm.input_projection.weight")
    out[base + "patch_embedder.input_proj.weight"] = (
        vision.pop("v.patch_embd.weight").permute(0, 2, 3, 1).flatten(1)
    )
    out[base + "patch_embedder.position_embedding_table"] = vision.pop("v.position_embd.weight")
    for key in ("std_bias", "std_scale"):
        if "v." + key in vision:
            out[base + key] = vision.pop("v." + key)
    for i in range(meta["block_count"]):
        for src, dst in (
            ("ln1", "input_layernorm"),
            ("ln2", "pre_feedforward_layernorm"),
            ("attn_post_norm", "post_attention_layernorm"),
            ("ffn_post_norm", "post_feedforward_layernorm"),
            ("attn_k_norm", "self_attn.k_norm"),
            ("attn_q_norm", "self_attn.q_norm"),
            ("attn_q", "self_attn.q_proj.linear"),
            ("attn_k", "self_attn.k_proj.linear"),
            ("attn_v", "self_attn.v_proj.linear"),
            ("attn_out", "self_attn.o_proj.linear"),
            ("ffn_gate", "mlp.gate_proj.linear"),
            ("ffn_up", "mlp.up_proj.linear"),
            ("ffn_down", "mlp.down_proj.linear"),
        ):
            if dst.endswith(".linear") and cfg["vision_config"]["use_clipped_linears"]:
                for limit in ("input_min", "output_min", "input_max", "output_max"):
                    key = base + f"encoder.layers.{i}." + dst.removesuffix("linear") + limit
                    out[key] = vision.pop(f"v.blk.{i}.{src}.{limit}").reshape(())
            out[base + f"encoder.layers.{i}." + dst + ".weight"] = vision.pop(f"v.blk.{i}." + src + ".weight")
    if vision:
        raise ValueError(f"unmapped Gemma vision weights: {list(vision)}")
    return cfg, out


def lfm3(reader, tensors, meta, vision):
    text, out = gguf_text.translate(reader, tensors, "lfm3")
    vc = {
        "model_type": "lfm3_vl_vision",
        "hidden_size": meta["embedding_length"],
        "intermediate_size": meta["feed_forward_length"],
        "num_hidden_layers": meta["block_count"],
        "num_attention_heads": meta["attention.head_count"],
        "num_key_value_heads": meta["attention.head_count_kv"],
        "layer_types": ["conv", "full_attention"],
        "in_channels": 3,
        "patch_size": meta["patch_size"],
        "spatial_merge_size": meta["spatial_merge_size"],
        "temporal_patch_size": 2,
        "conv_kernel_size": 3,
        "norm_eps": meta["attention.layer_norm_epsilon"],
        "rope_parameters": {"rope_type": "axial", "rope_theta": 1000000.0},
    }
    cfg = {
        "model_type": "lfm3_vl",
        "tie_word_embeddings": True,
        "image_token_id": 60,
        "video_token_id": 61,
        "vision_start_token_id": 62,
        "vision_end_token_id": 63,
        "downsample_factor": 2,
        "projector_hidden_size": vision["mm.0.weight"].shape[0],
        "projector_bias": True,
        "projector_hidden_act": "gelu",
        "projector_layer_norm_eps": 1e-6,
        "text_config": text,
        "vision_config": vc,
    }
    out.update(lfm3_vision(vision))
    return cfg, out


def lfm3_vision(vision):
    out = {}
    for src, dst in (("mm.input_norm", "layer_norm"), ("mm.0", "linear_1"), ("mm.2", "linear_2")):
        for suffix in (".bias", ".weight"):
            out["model.multi_modal_projector." + dst + suffix] = vision.pop(src + suffix)
    base = "model.vision_tower."
    out[base + "patch_embed.weight"] = torch.stack(
        (vision.pop("v.patch_embd.weight"), vision.pop("v.patch_embd.weight.1")), 2
    ).flatten(1)
    out[base + "embedding_norm.weight"] = vision.pop("v.embedding_norm.weight")
    names = {
        "ln1": "operator_norm",
        "ln2": "ffn_norm",
        "ffn_gate": "feed_forward.w1",
        "ffn_up": "feed_forward.w3",
        "ffn_down": "feed_forward.w2",
        "conv2d_in_proj": "conv.in_proj",
        "conv2d_out_proj": "conv.out_proj",
        "conv2d_spatial": "conv.spatial_conv",
        "attn_q": "self_attn.q_proj",
        "attn_k": "self_attn.k_proj",
        "attn_v": "self_attn.v_proj",
        "attn_out": "self_attn.out_proj",
        "attn_k_norm": "self_attn.k_norm",
        "attn_q_norm": "self_attn.q_norm",
    }
    for key, value in vision.items():
        _, _, layer, name, suffix = key.split(".")
        out[base + f"layers.{layer}." + names[name] + "." + suffix] = value
    return out


def inkling2(reader, tensors, meta, vision):
    import gguf_inkling

    text, out = gguf_inkling.translate(reader, tensors, "inkling2_loop")
    cfg = {
        "model_type": "inkling2_loop",
        "text_config": text,
        "image_token_id": 60,
        "vision_config": {
            "model_type": "inkling2_vision",
            "text_hidden_size": text["hidden_size"],
            "native_patch_size": meta["patch_size"],
            "adapter_merge_size": meta["spatial_merge_size"],
            "projection_hidden_dim": vision["mm.1.weight"].shape[0],
            "projector_bias": False,
            "hidden_size": meta["embedding_length"],
            "num_hidden_layers": meta["block_count"],
            "num_attention_heads": meta["attention.head_count"],
            "mlp_ratio": meta["feed_forward_length"] / meta["embedding_length"],
            "posemb_grid_size": meta["image_size"] // meta["patch_size"],
            "layer_norm_eps": meta["attention.layer_norm_epsilon"],
        },
    }
    vision["v.patch_embd.weight"] = vision["v.patch_embd.weight"].permute(0, 2, 3, 1).flatten(1)
    prefix = "model.vision_tower."
    for src, dst in {
        "mm.1.weight": "merger.linear_1.weight",
        "mm.2.weight": "merger.linear_2.weight",
        "v.class_embd": "embeddings.class_embedding",
        "v.class_position_embd.weight": "embeddings.cls_position_embedding",
        "v.patch_embd.weight": "embeddings.patch_embedding.weight",
        "v.position_embd.weight": "embeddings.position_embedding.weight",
        "v.pre_ln.weight": "pre_layernorm.weight",
        "v.pre_ln.bias": "pre_layernorm.bias",
    }.items():
        out[prefix + dst] = vision.pop(src)
    for i in range(meta["block_count"]):
        src = f"v.blk.{i}."
        dst = prefix + f"layers.{i}."
        for k in (1, 2):
            out[dst + f"lambda_{k}"] = vision.pop(src + f"ls{k}.weight")
        for a, b in {
            "ln1": "layernorm_before",
            "ln2": "layernorm_after",
            "attn_q": "self_attn.q_proj",
            "attn_k": "self_attn.k_proj",
            "attn_v": "self_attn.v_proj",
            "attn_out": "self_attn.out_proj",
            "ffn_up": "mlp.fc1",
            "ffn_down": "mlp.fc2",
        }.items():
            for suffix in (".bias", ".weight"):
                out[dst + b + suffix] = vision.pop(src + a + suffix)
    if vision:
        raise ValueError(f"unmapped Inkling projector: {list(vision)}")
    return cfg, out


def muse(reader, tensors, meta, vision, family, audio):
    text, out = gguf_text.translate(reader, tensors, family)
    arch = reader.fields["general.architecture"].contents()
    tokens = None

    def token_id(key, spelling):
        nonlocal tokens
        if field := reader.fields.get(f"{arch}.{key}"):
            return field.contents()
        # The released 1.5 bundle identifies the two placeholders only
        # through the tokenizer. The still-image slot is the patch token.
        if tokens is None:
            tokens = reader.fields["tokenizer.ggml.tokens"].contents()
        return tokens.index(spelling)

    cfg = {
        "model_type": family,
        "text_config": text,
        "image_token_id": token_id("image_token_id", "<|patch|>"),
        "video_token_id": token_id("video_token_id", "<|video|>"),
        "out_hidden_size": vision["mm.0.weight"].shape[1],
        "projector_hidden_size": vision["mm.1.weight"].shape[0],
        "vision_config": {
            "patch_temporal": 1,
            "patch_size": meta["patch_size"],
            "merge_size": meta["spatial_merge_size"],
            "hidden_size": meta["embedding_length"],
            "num_hidden_layers": meta["block_count"],
            "num_attention_heads": meta["attention.head_count"],
            "intermediate_size": meta["feed_forward_length"],
            "layer_norm_eps": meta["attention.layer_norm_epsilon"],
        },
    }
    for i, name in enumerate(("vision_adapter.fc1", "vision_adapter.fc2", "vision_projection")):
        out["model." + name + ".weight"] = vision.pop(f"mm.{i}.weight")
    prefix = "model.vision_tower."
    patch = vision.pop("v.patch_embd.weight").flatten(1)
    if meta.get("projector_type") == "muse-glimmer-1.5":
        cfg["vision_config"].update(patch_temporal=2, use_ij_pos_encoding=True, video_compression_ratio=4)
        patch = torch.cat([patch, vision.pop("v.patch_embd.weight.1").flatten(1)], dim=1)
    out[prefix + "patch_embedder.patch_embedding.weight"] = patch
    out[prefix + "patch_embedder.position_embedding_table.weight"] = vision.pop("v.position_embd.weight")

    def pair(src, dst):
        for suffix in (".bias", ".weight"):
            out[prefix + dst + suffix] = vision.pop(src + suffix)

    pair("v.pre_ln", "ln_pre")
    pair("v.post_ln", "ln_post")
    for i in range(meta["block_count"]):
        for a, b in {
            "ln1": "norm1",
            "ln2": "norm2",
            "attn_q": "attn.q_proj",
            "attn_k": "attn.k_proj",
            "attn_v": "attn.v_proj",
            "attn_out": "attn.proj",
            "ffn_up": "mlp.fc1",
            "ffn_down": "mlp.fc2",
        }.items():
            pair(f"v.blk.{i}." + a, f"layers.{i}." + b)
    if family == "muse_spark":
        cfg["audio_token_id"] = reader.fields["tokenizer.ggml.tokens"].contents().index("<|audio|>")
        cfg["audio_config"] = {
            "model_type": "muse_spark_audio",
            "hidden_sizes": audio["hidden_sizes"],
            "depths": audio["depths"],
            "patch_sizes": audio["patch_sizes"],
            "num_hidden_layers": len(audio["depths"]),
            "conv_kernel_size": audio["conv_kernel_size"],
            "mlp_ratio": audio["feed_forward_length"] / audio["embedding_length"],
            "rms_norm_eps": audio["attention.layer_norm_epsilon"],
            "out_hidden_size": audio["projection_dim"],
        }
        prefix = "model.audio_tower."
        out[prefix + "norm.weight"] = vision.pop("a.pre_ln.weight")
        out[prefix + "post_proj_norm.weight"] = vision.pop("a.post_ln.weight")
        pair("mm.a.fc", "proj")
        i = 0
        for stage, depth in enumerate(audio["depths"]):
            base = f"layers.{stage}."
            pair(f"a.patch.{stage}", base + "patch_embedder.proj")
            out[prefix + base + "patch_embedder.norm.weight"] = vision.pop(f"a.patch.{stage}.norm.weight")
            for block in range(depth):
                dst = base + f"conv_blocks.{block}."
                pair(f"a.conv1d.{i}", dst + "conv")
                out[prefix + dst + "norm.weight"] = vision.pop(f"a.conv1d.{i}.norm.weight")
                pair(f"a.blk.{i}.ffn_up", dst + "mlp.fc1")
                pair(f"a.blk.{i}.ffn_down", dst + "mlp.fc2")
                i += 1
    if vision:
        raise ValueError(f"unmapped Muse projector: {list(vision)}")
    return cfg, out
