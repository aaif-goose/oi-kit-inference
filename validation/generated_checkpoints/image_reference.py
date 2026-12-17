"""Publisher towers consume the exact host-prepared inputs of each media probe."""

import re
from pathlib import Path

import publisher_weights as bindings
import torch
from transformers import AutoConfig, AutoModelForImageTextToText


def build(publisher, path, family, prompt, modality, media, companion):
    if path.is_file():
        import gguf_image

        config, raw = gguf_image.translate(path, family, publisher.read_gguf)
    else:
        config, raw = publisher.safetensors(path)
        if "optiq_vision" in config:
            # The sidecar is included in the shard index with unprefixed keys.
            raw = {
                ("model." + k if k.startswith(("vision_tower.", "multi_modal_projector.")) else k): v
                for k, v in raw.items()
            }
        if companion:
            media_cfg, params = publisher.safetensors(Path(companion))
            for attr in ("vision_config", "audio_config"):
                if attr in media_cfg:
                    config[attr] = media_cfg[attr]
            # An independently selected tower must never replace base-model weights.
            for key, value in params.items():
                if key.startswith(("model.vision_", "model.audio_")):
                    raw[key] = value
    kind = config.pop("model_type")
    quant = config.pop("quantization_config", None)
    quant = config.pop("quantization", quant)
    text = config["text_config"]
    if family == "lfm3_vl":
        from gguf_text import lfm3_rope

        lfm3_rope(text)
    if family == "inkling":
        text["model_type"] = "inkling_text"
    if family == "muse_glimmer":
        raw = {
            (
                "model." + k
                if k.startswith(("vision_tower.", "vision_adapter.", "vision_projection."))
                else k
            ): v
            for k, v in raw.items()
        }
    if "lm_head.weight" in raw or "language_model.lm_head.weight" in raw:
        config["tie_word_embeddings"] = text["tie_word_embeddings"] = False
    if family == "muse_spark" and "audio_config" in config:
        config["audio_config"].pop("samples_per_token", None)
    if family == "inkling2_loop":
        publisher.inkling2_vocabulary(raw, text, quant)
    if family == "inkling2_loop" and "local_layer_ids" in text:
        text["layer_types"] = [
            "hybrid_sliding" if i in text["local_layer_ids"] else "hybrid"
            for i in range(text["num_hidden_layers"])
        ]
    text.setdefault("pad_token_id", 0)
    if kind == "gemma4":
        text.setdefault("hidden_size_per_layer_input", 0)
        text.setdefault("global_head_dim", text["head_dim"])
    cfg = AutoConfig.for_model(kind, **config)
    if family == "inkling2_loop" and "model.llm.embed.weight" in raw:
        cls = AutoModelForImageTextToText._model_mapping[type(cfg)]
        model = bindings.converted(cls, cfg, raw)
        return model, inputs(model, family, prompt, modality, media)
    model = AutoModelForImageTextToText.from_config(
        cfg, attn_implementation="eager", experts_implementation="eager", dtype=torch.float32
    )
    if family == "inkling":
        weights = raw if path.is_file() else publisher.inkling(raw, text, quant)
    else:
        weights = publisher.convert_weights(raw, text, quant)
    if family.startswith("muse_"):
        residuals = publisher.muse_weights(text, weights)
    if family == "inkling2_loop" and not path.is_file():
        weights = publisher.inkling2_mlx(weights, text)
    state = {}
    for key, tensor in weights.items():
        if family == "gemma4" and key.startswith(
            ("audio_tower.", "embed_audio.", "embed_vision.", "vision_embedder.")
        ):
            key = "model." + key
        name = key.replace("model.vision_embedder.", "model.embed_vision.")
        if name.startswith("model.") and not name.startswith(
            ("model.vision", "model.embed_vision", "model.multi_modal", "model.audio", "model.embed_audio")
        ):
            name = "model.language_model." + key.removeprefix("model.")
        if kind == "gemma4_unified":
            name = name.replace(
                "embed_vision.embedding_projection.",
                "embed_vision.multimodal_embedder.embedding_projection.",
            )
        state[name] = tensor
    for key, tensor in raw.items():
        if family == "inkling":
            if key.startswith(("audio_tower.", "vision_tower.")):
                state["model." + key] = tensor
                state.pop(key, None)
            if key.startswith("model.visual."):
                name = key.replace("model.visual.", "model.vision_tower.")
                for src, dst in (("norm", "layer_norm"), ("linear", "projection")):
                    name = re.sub(r"layers\." + src + r"_(\d+)", r"encoder_layers.\1." + dst, name)
                state[name] = tensor
            if key.startswith("model.audio."):
                state[
                    key.replace("model.audio.encoder.", "model.audio_tower.embed_audio_tokens.").replace(
                        "model.audio.final_norm.", "model.audio_tower.norm."
                    )
                ] = tensor
            continue
        if key.startswith("model.vision_tower.") and ".attn.qkv_proj." in key:
            for axis, v in zip("qkv", tensor.chunk(3), strict=True):
                if family == "muse_spark" and axis in ("q", "k"):
                    from gguf_text import undo_adjacent_pairs

                    v = undo_adjacent_pairs(v, config["vision_config"]["num_attention_heads"])
                state[key.replace("qkv_proj", axis + "_proj")] = v
            continue
        if key.startswith("vision_tower.") and family == "inkling2_loop":
            target = key.replace("vision_tower.backbone.", "model.vision_tower.")
            for src, dst in (
                ("ln_pre.", "pre_layernorm."),
                ("ls_1.gamma", "lambda_1"),
                ("ls_2.gamma", "lambda_2"),
                ("ln_1.", "layernorm_before."),
                ("ln_2.", "layernorm_after."),
                ("mlp.c_fc.", "mlp.fc1."),
                ("mlp.c_proj.", "mlp.fc2."),
                ("vision_tower.proj_in.", "model.vision_tower.merger.linear_1."),
                ("vision_tower.proj_out.", "model.vision_tower.merger.linear_2."),
            ):
                target = target.replace(src, dst)
            if target.endswith("embeddings.position_embedding"):
                target += ".weight"
            state[target] = tensor
            continue
        if key.startswith("vision_tower.") and family == "gemma4":
            state["model." + key] = tensor
            continue
        if key.startswith("vision_tower."):
            if key.endswith("patch_embed.proj.weight"):
                tensor = tensor.permute(0, 4, 1, 2, 3)
            state[key.replace("vision_tower.", "model.visual.")] = tensor
        if key.startswith(("model.visual.", "model.vision_tower.")):
            if family == "lfm3_vl":
                if key.endswith(".spatial_conv.weight") and tensor.shape[-1] == 1:
                    tensor = tensor.permute(0, 3, 1, 2)
                key = (
                    key.replace(".patchifier.", ".patch_embed.")
                    .replace(".k_layernorm.", ".k_norm.")
                    .replace(".q_layernorm.", ".q_norm.")
                )
            state[key] = tensor
    if text.get("tie_word_embeddings") and "lm_head.weight" not in state:
        state["lm_head.weight"] = state["model.language_model.embed_tokens.weight"]
    if family == "inkling":
        state["model.audio_tower.embed_audio_tokens.embed_audio_tokens.weight"] = state.pop(
            "model.audio_tower.embed_audio_tokens.weight"
        )
    if family == "muse_spark" and not any(k.startswith("model.audio_tower.") for k in state):
        if modality == "audio":
            raise ValueError("missing Muse audio parameters")
        model.model.audio_tower = None
    if kind == "gemma4" and config.get("audio_config"):
        tower = model.model.audio_tower
        # The projection bias is optional in the published layouts.
        if "model.audio_tower.output_proj.bias" not in state:
            tower.output_proj.register_parameter("bias", None)
        if not path.is_file() and any(key.startswith("audio_tower.") for key in raw):
            # MLX publishes unprefixed channels-last kernels. The Google
            # checkpoint has model.audio_tower names and channels first.
            for name in list(state):
                if ".subsample_conv_projection." in name and name.endswith(".conv.weight"):
                    state[name] = state[name].permute(0, 3, 1, 2)
                if name.endswith(".depthwise_conv1d.weight"):
                    state[name] = state[name].transpose(1, 2)
    bindings.load(model, state)
    model.float().eval()
    if family.startswith("muse_"):
        publisher.muse_residual_inputs(model.model.language_model, residuals)
    return model, inputs(model, family, prompt, modality, media)


def host_tensor(value, dtype=torch.float32):
    data = torch.tensor(value["values"], dtype=torch.float32).reshape(value["shape"])
    converted = data.to(dtype)
    if not torch.equal(data, converted.float()):
        raise ValueError("lossy host tensor conversion")
    return converted


def inputs(model, family, prompt, modality, media):
    if not media:
        raise ValueError(f"missing prepared {modality} inputs")
    values = torch.cat([host_tensor(item["value"]) for item in media])
    metadata = media[0]["metadata"]
    token = getattr(model.config, modality + "_token_id")
    ids = torch.tensor([prompt])
    slots = ids == token
    if not slots.any():
        raise ValueError(f"missing {modality} placeholders for token {token}")

    if family == "inkling":
        # The opening marker and payload share an ID. Keep the opening
        # embedding, then insert exactly one publisher feature per content slot.
        if modality == "image":
            features = model.model.get_image_features(pixel_values=values).pooler_output
        else:
            features = model.model.get_audio_features(
                audio_input_ids=host_tensor(media[0]["value"], torch.long),
                audio_input_ids_mask=host_tensor(metadata["AudioMask"], torch.bool),
            ).last_hidden_state
        slots[0, slots[0].nonzero()[0]] = False
        embedded = model.get_input_embeddings()(ids)
        features = features.reshape(-1, embedded.shape[-1])
        if features.shape != embedded[slots].shape:
            raise ValueError("Inkling encoder length differs from the media span")
        embedded[slots] = features
        return {"inputs_embeds": embedded}

    if modality == "audio":
        if family == "muse_spark":
            count = media[0]["extents"][0]["audio_valid_samples"]
            return {"input_values": values, "input_values_mask": torch.arange(values.shape[-1])[None] < count}
        return {
            "input_features": values,
            "input_features_mask": host_tensor(metadata["AudioMask"], torch.bool),
            "mm_token_type_ids": slots.long() * 3,
        }

    video = modality == "video"
    kwargs = {"pixel_values_videos" if video else "pixel_values": values}
    if family == "gemma4":
        kwargs[modality + "_position_ids"] = torch.cat(
            [host_tensor(item["metadata"]["PatchPositions"], torch.long) for item in media]
        )
        if video:
            kwargs["num_frames_per_video"] = torch.tensor([values.shape[0]])
    else:
        if family == "inkling2_loop":
            grid = media[0]["extents"][0]["patch_grid"]
            shape = torch.tensor([[grid["time"], grid["height"], grid["width"]]])
        else:
            shape = host_tensor(metadata["PatchGrid"], torch.long)
        kwargs[modality + "_grid_thw"] = shape
    if family.startswith("qwen") or family == "gemma4":
        kwargs["mm_token_type_ids"] = slots.long() * (2 if video else 1)
    return kwargs
