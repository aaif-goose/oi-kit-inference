"""Offline publisher-equation acceptance for one generated checkpoint probe."""

import hashlib
import json
import os
import sys
from collections import Counter
from contextlib import nullcontext
from functools import partial
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import reference_worker

# The relay exits before importing either torch or Transformers. Nanbeige's
# pinned legacy Transformers release always runs in a fresh interpreter.
worker = __name__ == "__main__" and sys.argv[1] == "--worker"
legacy = False
if __name__ == "__main__" and not worker:
    if fd := os.environ.get("OI_REFERENCE_FD"):
        sys.exit(reference_worker.relay(int(fd), sys.argv[1:]))
    legacy = json.loads(Path(sys.argv[1]).read_text())["family"] == "nanbeige"
    if legacy:
        sys.path.insert(0, str(Path(sys.prefix) / "nanbeige"))

import publisher_weights as bindings
import torch
from publisher_sources import MissingReference
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference_runner import run_sequence


def safetensors(path, *, index_only=False):
    config = json.loads((path / "config.json").read_text())
    # Some compact layouts keep BOS/EOS only on the outer model or omit
    # them altogether. Do not inherit IDs from a much larger vocabulary.
    if config.get("model_type") in {"inkling2_loop", "lfm3", "lfm3_vl", "muse_glimmer", "muse_spark"}:
        text = config.get("text_config", config)
        for name in ("bos_token_id", "eos_token_id"):
            text.setdefault(name, config.get(name))
    index = path / "model.safetensors.index.json"
    if index.exists():
        locations = json.loads(index.read_text())["weight_map"]
        files = sorted(set(locations.values()))
    else:
        locations = None
        files = ["model.safetensors"]
    weights = {}
    # A sparse full-geometry shard can exceed the host's virtual memory
    # commit limit. Reading its index never needs a mapping of the payload.
    backend = "pread" if index_only else "mmap"
    for file in files:
        with safe_open(path / file, framework="pt", device="cpu", backend=backend) as source:
            for name in source.keys():
                if name in weights or (locations is not None and locations.get(name) != file):
                    raise ValueError(f"duplicate or misindexed tensor {name}")
                weights[name] = path / file if index_only else source.get_tensor(name)
    if locations is not None and weights.keys() != locations.keys():
        raise ValueError("incomplete shard set")
    return config, weights


def glimmer_policy(family, weights, quant):
    if family == "muse_glimmer" and quant and (
        quant.get("quant_method") == "fractional_q4" or quant.get("quant_algo") == "MIXED_PRECISION"
    ):
        import glimmer_packed

        return glimmer_packed.unpack(weights, quant)


def unpack_mlx(weights, quant, family):
    for key in list(weights):
        if not key.endswith(".scales"):
            continue
        base = key.removesuffix(".scales")
        options = quant.get(base, quant)
        if options is True:
            options = quant
        mode = options.get("mode", "affine")
        if base + ".biases" not in weights and weights[key].dtype == torch.uint8:
            if family == "deepseek_v4" and ".switch_mlp." in base:
                mode = "mxfp4"
            if family == "inkling2_loop_text" and ".experts." in base:
                mode = "nvfp4" if base + ".global_scale" in weights else "mxfp8"
        if mode not in ("affine", "mxfp4", "nvfp4", "mxfp8"):
            raise ValueError(f"unsupported MLX encoding for {base}")
        bits, group = options["bits"], options["group_size"]
        packed = weights[base + ".weight"]
        raw_scale = weights.pop(key)
        scales = raw_scale.float()
        if mode != "affine":
            bits, group = {"mxfp4": (4, 32), "nvfp4": (4, 16), "mxfp8": (8, 32)}[mode]
            if raw_scale.dtype != torch.uint8:
                raise ValueError(f"invalid packed scales at {base}")
        biases = weights.pop(base + ".biases").float() if mode == "affine" else None
        columns = scales.shape[-1] * group
        if (
            packed.dtype != torch.uint32
            or packed.shape[:-1] != scales.shape[:-1]
            or (biases is not None and scales.shape != biases.shape)
            or packed.shape[-1] * 32 != columns * bits
        ):
            raise ValueError(f"invalid affine companions for {base}")
        # MLX packs little-endian codes continuously, including across word boundaries.
        words = torch.nn.functional.pad(packed.long(), (0, 1))
        offsets = torch.arange(columns) * bits
        indices = offsets // 32
        pairs = words[..., indices] | (words[..., indices + 1] << 32)
        codes = ((pairs >> (offsets % 32)) & ((1 << bits) - 1)).float()
        if mode != "affine":
            from transformers.core_model_loading import Inkling2LoopDequantizeExperts

            if mode == "mxfp8":
                values = codes.byte().view(torch.float8_e4m3fn).float()
            else:
                values = torch.tensor(Inkling2LoopDequantizeExperts.E2M1_VALUES)[codes.long()]
            if mode == "nvfp4":
                outer = weights.pop(base + ".global_scale", torch.tensor(1.0)).float()
                if family == "inkling2_loop_text":
                    outer = outer / (448 * 6)
                factors = raw_scale.view(torch.float8_e4m3fn).float() * outer.reshape(
                    (-1, 1, 1) if outer.numel() > 1 else ()
                )
            else:
                factors = torch.exp2(scales - 127)
            weights[base + ".weight"] = values * factors.repeat_interleave(group, -1)
            continue
        weights[base + ".weight"] = (
            codes.unflatten(-1, (-1, group)) * scales[..., None] + biases[..., None]
        ).flatten(-2)


def unpack_compressed(weights):
    """Compressed-tensors mixed channel FP8 and grouped NVFP4."""
    from transformers.core_model_loading import Inkling2LoopDequantizeExperts

    for name in list(weights):
        if name.endswith(".weight_packed"):
            base = name.removesuffix("_packed")
            packed = weights.pop(name)
            scales = weights.pop(base + "_scale").float()
            scales = scales / weights.pop(base + "_global_scale").float()
            codes = torch.stack((packed & 15, packed >> 4), -1).flatten(-2)
            weights[base] = torch.tensor(Inkling2LoopDequantizeExperts.E2M1_VALUES)[
                codes.long()
            ] * scales.repeat_interleave(16, -1)
        elif name.endswith(".weight") and name + "_scale" in weights:
            weights[name] = weights[name].float() * weights.pop(name + "_scale").float()
        elif name.endswith((".input_global_scale", ".k_scale", ".v_scale")):
            # Activations and KV cache stay FP32.
            weights.pop(name)


def unpack_modelopt(weights, group):
    """ModelOpt packs the low nibble first and stores an outer scale per projection."""
    from transformers.core_model_loading import Inkling2LoopDequantizeExperts

    for key in list(weights):
        if not key.endswith("_weight_scale_2"):
            continue
        name = key.removesuffix("_weight_scale_2")
        outer = weights.pop(key).float()
        packed = weights[name]
        scales = weights.pop(name + "_weight_scale").float()
        # The input scale calibrates quantized activations only.
        inputs = weights.pop(name + "_input_scale")
        if (
            group != 16
            or packed.dtype != torch.uint8
            or inputs.shape != outer.shape
            or scales.shape[:-1] != packed.shape[:-1]
            or scales.shape[-1] * group != 2 * packed.shape[-1]
        ):
            raise ValueError(f"invalid ModelOpt scale layout at {name}")
        codes = torch.stack((packed & 15, packed >> 4), -1).flatten(-2)
        dense = torch.tensor(Inkling2LoopDequantizeExperts.E2M1_VALUES)[codes.long()]
        outer = outer.reshape(packed.shape[0], -1, 1)
        factors = scales * outer.repeat_interleave(scales.shape[1] // outer.shape[1], dim=1)
        weights[name] = dense * factors.repeat_interleave(group, -1)


def convert_weights(weights, config, quant, *, prediction=False):
    if quant and quant.get("quant_method") == "modelopt":
        unpack_modelopt(weights, quant["group_size"])
    if quant and quant.get("quant_method") == "compressed-tensors":
        unpack_compressed(weights)
    if quant and "bits" in quant:
        unpack_mlx(weights, quant, config["model_type"])
    elif any(".ngram_embedding.shards." in k and k.endswith(".scales") for k in weights):
        # Standalone affine lexical tables carry their packing in the
        # shapes, without a model-wide MLX quantization declaration.
        policy = {}
        for name, scales in weights.items():
            if name.endswith(".scales"):
                base = name.removesuffix(".scales")
                if ".ngram_embedding.shards." not in base:
                    raise ValueError(f"unrecognized packed table {base}")
                width = config["ple_embed_dim"] // ((config["ngram_size"] - 1) * config["heads_per_ngram"])
                bits = weights[base + ".weight"].shape[-1] * 32 // width
                policy[base] = {"bits": bits, "group_size": width // scales.shape[-1]}
        unpack_mlx(weights, policy, config["model_type"])
    # MLX-LM / MLX-VLM export the effective RMS scale for these centered
    # publisher norms. Recurrent gated norms already store the direct scale.
    kind = config["model_type"]
    qwen_offset = (
        kind == "qwen3_next"
        and any(".switch_mlp." in k for k in weights)
        or kind.startswith("qwen3_5")
        and any(k.startswith("language_model.model.") for k in weights)
    )
    mapped = {}
    for name in list(weights):
        if name.startswith(("model.visual.", "vision_tower.", "model.vision_tower.")) or (
            not prediction and name.startswith("mtp.")
        ):
            continue
        if (
            not prediction
            and config["model_type"] in ("deepseek_v3", "glm4_moe_lite")
            and name.startswith(f"model.layers.{config['num_hidden_layers']}.")
        ):
            continue  # separate prediction head
        if name.endswith(("_blocks", "_scales")) and quant and quant.get("quant_method") == "mxfp4":
            if name.endswith("_scales"):
                continue
            from transformers.integrations.mxfp4 import convert_moe_packed_tensors

            base = name.removesuffix("_blocks")
            mapped[base] = convert_moe_packed_tensors(
                weights[name], weights[base + "_scales"], dtype=torch.float32
            )
            continue
        if name.endswith(".weight_scale_inv"):
            continue
        value = weights[name]
        if name + "_scale_inv" in weights:
            scale = weights[name + "_scale_inv"].float()
            height, width = quant["weight_block_size"]
            scale = scale.repeat_interleave(height, -2).repeat_interleave(width, -1)
            value = value.float() * scale[..., : value.shape[-2], : value.shape[-1]]
        name = name.removeprefix("language_model.").replace("model.language_model.", "model.")
        if config["model_type"] == "nemotron_labs_diffusion" and name.startswith("model."):
            name = "encoder." + name.removeprefix("model.")
        if qwen_offset and (
            name == "model.norm.weight"
            or name.endswith(
                (
                    ".input_layernorm.weight",
                    ".post_attention_layernorm.weight",
                    ".self_attn.q_norm.weight",
                    ".self_attn.k_norm.weight",
                )
            )
        ):
            value = value.float() - 1
        if config["model_type"] == "nemotron_h":
            name = name.replace("backbone.", "model.")
        if config["model_type"] == "lfm3":
            name = name.replace(".self_attn.gate_proj.", ".self_attn.g_proj.")
        if config["model_type"] == "kimi_linear":
            name = name.replace("_conv.conv.", "_conv1d.").replace(".kv_a_proj.", ".kv_a_proj_with_mqa.")
            name = name.replace(".kv_a_norm.", ".kv_a_layernorm.").replace(
                ".mlp.e_score_", ".mlp.gate.e_score_"
            )
            if name.endswith(".A_log"):
                value = value.reshape(1, 1, -1, 1)
            for old, new in (("w1", "gate_proj"), ("w2", "down_proj"), ("w3", "up_proj")):
                name = name.replace(f".{old}.", f".{new}.")
            for key in ("A_log", "dt_bias", "f_a_proj", "f_b_proj"):
                name = name.replace("self_attn." + key, "self_attn.forget_gate." + key)
        if config["model_type"] in ("lfm2", "lfm2_moe"):
            for proj, target in (("down", "w2"), ("gate", "w1"), ("up", "w3")):
                name = name.replace(".feed_forward." + proj + "_proj.", ".feed_forward." + target + ".")
            if ".experts." in name:
                name = (
                    name.replace(".w1.", ".gate_proj.")
                    .replace(".w2.", ".down_proj.")
                    .replace(".w3.", ".up_proj.")
                )
        if config["model_type"].startswith("gemma4"):
            if ".experts.switch_glu." in name:
                name = name.replace(".experts.switch_glu.", ".switch_mlp.")
            if ".self_attn." in name and name.endswith(
                (".k_proj.weight", ".v_proj.weight", ".k_norm.weight")
            ):
                layer = int(name.split(".layers.")[1].split(".")[0])
                if layer >= config["num_hidden_layers"] - config.get("num_kv_shared_layers", 0):
                    # These layers use another layer's K/V. Some conversions
                    # retain unused projection replicas for these layers.
                    continue
        if name.endswith((".conv1d.weight", ".conv.conv.weight")) and value.shape[-1] == 1:
            value = value.transpose(1, 2)
        if name in mapped:
            raise ValueError(f"duplicate parameter {name}")
        mapped[name] = value
    for name in list(mapped):
        if name.endswith((".mixer.experts.0.up_proj.weight", ".mixer.switch_mlp.fc1.weight")):
            base = name.split(".mixer.")[0] + ".mixer."
            for slot, proj in (("fc1", "up_proj"), ("fc2", "down_proj")):
                if ".switch_mlp." in name:
                    bank = mapped.pop(base + "switch_mlp." + slot + ".weight")
                else:
                    bank = torch.stack(
                        [
                            mapped.pop(base + f"experts.{i}.{proj}.weight")
                            for i in range(config["n_routed_experts"])
                        ]
                    )
                mapped[base + "experts." + proj] = bank
        if name.endswith(".self_attn.embed_q.weight"):
            # MLX-LM absorbs K into the query and applies V to the result.
            # Restore [heads, non-RoPE K + V, latent] for Transformers MLA.
            base = name.removesuffix("embed_q.weight")
            keys = mapped.pop(name).transpose(1, 2)
            values = mapped.pop(base + "unembed_out.weight")
            mapped[base + "kv_b_proj.weight"] = torch.cat((keys, values), dim=1).flatten(0, 1)
        if name.endswith(".q_conv1d.weight"):
            base = name.removesuffix("q_conv1d.weight")
            mapped[base + "conv1d.weight"] = torch.cat(
                [mapped.pop(base + axis + "_conv1d.weight") for axis in "qkv"]
            )
        if name.endswith((".ngram_embedding.shard_0.weight", ".ngram_embedding.shards.0.weight")):
            base = name.split(".shard")[0]
            prefix = ".shard_" if ".shard_" in name else ".shards."
            table = torch.cat(
                [mapped.pop(f"{base}{prefix}{i}.weight").float() for i in range(config["split_ngram_parts"])]
            )
            mapped[base + ".weight"] = table * mapped.pop(base + ".weight_scale", 1.0)
        if name.endswith((".experts.0.gate_proj.weight", ".switch_mlp.gate_proj.weight")):
            base = name.rsplit(".", 4 if ".experts." in name else 3)[0]

            def bank(projection, name=name, base=base):
                if ".switch_mlp." in name:
                    return mapped.pop(f"{base}.switch_mlp.{projection}_proj.weight")
                count = config.get("num_experts") or config["n_routed_experts"]
                return torch.stack(
                    [mapped.pop(f"{base}.experts.{i}.{projection}_proj.weight") for i in range(count)]
                )

            mapped[base + ".experts.gate_up_proj"] = torch.cat((bank("gate"), bank("up")), dim=1)
            mapped[base + ".experts.down_proj"] = bank("down")
    return mapped


def load_mistral_mlx(model, weights, quant, *, stream):
    """Bind the MLX-VLM routed decoder and Pixtral companion to eager FP32."""
    from mistral3_weights import ExpertBank, load_streamed

    banks = {}
    for layer in range(model.config.text_config.num_hidden_layers):
        root = f"model.language_model.layers.{layer}.mlp"
        for field, names in [("gate_up_proj", ("gate_proj", "up_proj")), ("down_proj", ("down_proj",))]:
            stems = [f"{root}.switch_mlp.{name}" for name in names]
            packed = {f"{stem}.{suffix}": weights.pop(f"{stem}.{suffix}")
                      for stem in stems for suffix in ("weight", "scales", "biases")}
            (count, rows, groups), = {tuple(packed[stem + ".scales"].shape) for stem in stems}

            def decode(index, packed=packed, stems=stems):
                selected = {name: tensor[index] for name, tensor in packed.items()}
                unpack_mlx(selected, quant, "mistral3")
                return torch.cat([selected[stem + ".weight"] for stem in stems], dim=0)

            shape = (count, rows * len(stems), groups * quant["group_size"])
            banks[f"{root}.experts.{field}"] = ExpertBank(shape, decode)
    unpack_mlx(weights, quant, "mistral3")
    patch = "model.vision_tower.patch_conv.weight"
    weights[patch] = weights[patch].permute(0, 3, 1, 2).contiguous()
    state = {key: value.float() for key, value in weights.items()}
    if stream:
        load_streamed(model, state, banks)
    else:
        for key, bank in banks.items():
            state[key] = torch.stack([bank[i] for i in range(bank.shape[0])])
        bindings.load(model, state)


def mistral3_model(config, weights):
    import transformers

    if "moe" in config and "vision_encoder" in config:
        from mistral3_weights import native_model

        return native_model(config, weights, bindings.load)
    if config["model_type"] == "ministral3":
        from mistral3_weights import apply_static_fp8

        cfg = transformers.Ministral3Config(**config)
        cfg._attn_implementation = "eager"
        model = transformers.Ministral3ForCausalLM(cfg)
        apply_static_fp8(model, weights, dequantize=config["quantization_config"].get("dequantize", False))
        bindings.load(model, weights)
        return model.float().eval()
    original = config["model_type"] == "llava"
    cfg = (transformers.LlavaConfig if original else transformers.Mistral3Config)(**config)
    cfg._attn_implementation = "eager"
    if "vision_config" not in config:
        from transformers import MistralForCausalLM

        cfg.text_config._attn_implementation = "eager"
        model = MistralForCausalLM(cfg.text_config)
        unpack_mlx(weights, config["quantization"], "mistral3")
        bindings.load(model, {k.removeprefix("language_model."): v for k, v in weights.items()})
        return model.float().eval()
    model = (transformers.LlavaForConditionalGeneration if original else transformers.Mistral3ForConditionalGeneration)(cfg)
    mapped = {}
    for key, tensor in weights.items():
        if key.startswith("language_model.model."):
            key = "model.language_model." + key.removeprefix("language_model.model.")
        elif key.startswith("language_model.lm_head."):
            key = key.removeprefix("language_model.")
        elif key.startswith(("vision_tower.", "multi_modal_projector.")):
            key = "model." + key
        mapped[key.replace("vision_tower.vision_model.", "vision_tower.")] = tensor
    if "quantization" in config and cfg.text_config.model_type == "mistral4":
        load_mistral_mlx(model, mapped, config["quantization"], stream=False)
        return model.eval()
    if config.get("quantization_config", {}).get("quant_method") == "fp8":
        from mistral3_weights import apply_static_fp8

        apply_static_fp8(model, mapped, dequantize=config["quantization_config"].get("dequantize", False))
    if cfg.text_config.tie_word_embeddings:
        mapped["lm_head.weight"] = mapped["model.language_model.embed_tokens.weight"]
    bindings.load(model, mapped)
    return model.float().eval()


def construct(config):
    config = dict(config)
    kind = config.pop("model_type")
    config.setdefault("pad_token_id", None)
    if kind == "lfm2_moe" and not config.get("layer_types"):
        config["layer_types"] = [
            "full_attention" if i in config["full_attn_idxs"] else "conv"
            for i in range(config["num_hidden_layers"])
        ]
    if kind == "lfm3":
        from gguf_text import lfm3_rope

        lfm3_rope(config)
    if kind == "k2_horizon":
        config.setdefault("num_experts", 0)
        config.setdefault("query_key_norm", False)
    if kind == "deepseek_v3":
        config.setdefault("num_key_value_heads", config["num_attention_heads"])
    if kind == "gemma4_text":
        config.setdefault("hidden_size_per_layer_input", 0)
        config.setdefault("global_head_dim", config["head_dim"])
    import publisher_sources

    if kind in publisher_sources.SOURCES:
        return publisher_sources.construct(kind, config)
    cfg = AutoConfig.for_model(kind, **config)
    if kind == "mistral4":
        from transformers.models.mistral4.modeling_mistral4 import Mistral4ForCausalLM

        cfg._attn_implementation = "eager"
        cfg._experts_implementation = "eager"
        return Mistral4ForCausalLM(cfg)
    return AutoModelForCausalLM.from_config(
        cfg, attn_implementation="eager", experts_implementation="eager", dtype=torch.float32
    )


def read_gguf(path, include=None, *, sparse_rows=False):
    import re

    import gguf

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "oi-kit-inference-evaluation/scripts"))
    from gguf_fp32_reference import decode_fp32

    class GeneratedReader(gguf.GGUFReader):
        # The pinned package predates Q2_0 and E4M3. Ask its offset and
        # bounds machinery for byte views without modifying the source.
        def _build_tensors(self, start_offs, fields):
            self.extensions = {}
            views = []
            for field in fields:
                parts = list(field.parts)
                code = int(parts[4][0])
                if code in (42, 43):
                    dims = parts[3].copy()
                    self.extensions[bytes(parts[1]).decode()] = (code, tuple(reversed(dims.tolist())))
                    if code == 42:
                        if dims[0] % 64:
                            raise ValueError("partial Q2_0 block")
                        dims[0] = dims[0] // 64 * 18
                    parts[3] = dims
                    parts[4] = parts[4].copy()
                    parts[4][0] = gguf.GGMLQuantizationType.I8
                    field = field._replace(parts=parts)
                views.append(field)
            super()._build_tensors(start_offs, views)

    reader = GeneratedReader(str(path))
    shards = [reader]
    if "split.count" in reader.fields:
        count = reader.fields["split.count"].contents()
        for number in range(2, count + 1):
            name = re.sub(r"-00001-of-", f"-{number:05}-of-", path.name)
            shard = GeneratedReader(str(path.with_name(name)))
            if shard.fields["split.no"].contents() != number - 1:
                raise ValueError(f"wrong shard {name}")
            shards.append(shard)
    tensors = {}
    for shard in shards:
        for tensor in shard.tensors:
            if include is not None and not include(tensor.name):
                continue
            if tensor.name in tensors:
                raise ValueError(f"duplicate GGUF tensor {tensor.name}")
            if tensor.name in shard.extensions:
                code, shape = shard.extensions[tensor.name]
                data = torch.from_numpy(tensor.data.copy()).byte()
                if code == 43:
                    value = data.view(torch.float8_e4m3fn).float()
                else:
                    blocks = data.reshape(-1, 18)
                    scales = blocks[:, :2].contiguous().view(torch.float16).float()
                    codes = (blocks[:, 2:, None] >> torch.arange(0, 8, 2)) & 3
                    value = (codes.flatten(1).float() - 1) * scales
                tensors[tensor.name] = value.reshape(shape)
            elif tensor.tensor_type == gguf.GGMLQuantizationType.I32:
                tensors[tensor.name] = torch.from_numpy(tensor.data.copy()).long()
            elif sparse_rows and len(tensor.shape) == 2 and tensor.n_elements >= 1 << 20:
                from gguf_sparse import decoded_rows

                tensors[tensor.name] = decoded_rows(tensor, decode_fp32)
            else:
                tensors[tensor.name] = torch.from_numpy(decode_fp32(tensor))
    return reader, tensors


def inkling(weights, config, quant=None):
    if quant:
        weights = convert_weights(weights, config, quant)
        result = {}
        for name, value in weights.items():
            if not name.startswith(("model.layers.", "model.embed", "model.norm", "lm_head.")):
                continue
            if name.endswith((".switch_mlp.gate_scale", ".switch_mlp.out_scale")):
                if not torch.all(value == 1):
                    raise ValueError(f"{name}: nonidentity expert correction")
                continue
            if name.endswith("_sconv.conv.weight"):
                value = value.transpose(1, 2)
            if ".shared_experts." in name:
                name = name.removesuffix(".weight")
            if (
                name.endswith(".mlp.global_scale")
                and name.removesuffix("global_scale") + "gate_weight" in weights
            ):
                name = name.replace(".mlp.global_scale", ".mlp.gate.global_scale")
            name = name.replace("model.embed_norm.", "model.embed_tokens.embed_norm.").replace(
                "_sconv.conv.", "_sconv.conv1d."
            )
            name = (
                name.replace(".rel_proj", ".rel_logits_proj.proj")
                .replace(".gate_weight", ".gate.weight")
                .replace(".mlp.e_score_", ".mlp.gate.e_score_")
            )
            result[name] = value
        return result
    from transformers.core_model_loading import Inkling2LoopDequantizeExperts

    for name in list(weights):
        if name.endswith(".scale2"):
            base = name.removesuffix(".scale2")
            packed = weights[base]
            scales = weights.pop(base + ".scale").float() * weights.pop(name)[:, None, None]
            codes = torch.stack((packed & 15, packed >> 4), -1).flatten(-2)
            if list(codes.shape) != weights.pop(base + ".original_shape").tolist():
                raise ValueError(f"{base}: invalid NVFP4 shape")
            weights.pop(base + ".input_amax")
            weights[base] = torch.tensor(Inkling2LoopDequantizeExperts.E2M1_VALUES)[
                codes.long()
            ] * scales.repeat_interleave(16, -1)
    from transformers.core_model_loading import Interleave

    result = {}
    for key, value in weights.items():
        if not key.startswith("model.llm."):
            continue
        key = key.replace("model.llm.", "model.")
        for source, target in (
            ("model.embed.", "model.embed_tokens."),
            ("model.embed_norm.", "model.embed_tokens.embed_norm."),
            ("model.unembed.", "lm_head."),
            (".attn.", ".self_attn."),
            (".wq_du.", ".q_proj."),
            (".wk_dv.", ".k_proj."),
            (".wv_dv.", ".v_proj."),
            (".wr_du.", ".r_proj."),
            (".wo_ud.", ".o_proj."),
            ("_sconv.weight", "_sconv.conv1d.weight"),
            (".attn_norm.", ".input_layernorm."),
            (".mlp_norm.", ".post_attention_layernorm."),
            ("mlp.gate.bias", "mlp.gate.e_score_correction_bias"),
            ("mlp.w2_md.weight", "mlp.down_proj.weight"),
            ("shared_w2_weight", "down_proj"),
            ("experts.w2_weight", "experts.down_proj"),
        ):
            key = key.replace(source, target)
        if key.endswith(("w13_dn.weight", "w13_weight")):
            dim = value.ndim - 2
            value = Interleave(dim).convert({key: value}, [key], [key])[key]
            if key.endswith("experts.w13_weight"):
                key = key.replace("w13_weight", "gate_up_proj")
            else:
                source, suffix = ("w13_dn.weight", ".weight") if dim == 0 else ("shared_w13_weight", "")
                for proj, part in zip(("gate_proj", "up_proj"), value.chunk(2, dim), strict=True):
                    result[key.replace(source, proj + suffix)] = part
                continue
        result[key] = value
    return result


def inkling2_fused(weights, config):
    """Expand the fused MLX query, convolution and loop controller banks."""
    result = {
        "model.embed_tokens.weight": weights.pop("model.embed.weight"),
        "model.embed_tokens.embed_norm.weight": weights.pop("model.embed_norm.weight"),
        "model.norm.weight": weights.pop("model.norm.weight"),
        "model.final_input.query": weights.pop("model.final_input.query").flatten(),
        "lm_head.weight": weights.pop("lm_head.weight")[: config["unpadded_vocab_size"]],
    }
    messages = []
    for layer in range(config["num_hidden_layers"]):
        base = f"model.layers.{layer}."
        sliding = layer in config["local_layer_ids"]
        prefix = "swa_" if sliding else ""
        heads, kv = (config[prefix + k] for k in ("num_attention_heads", "num_key_value_heads"))
        dim = config[prefix + "head_dim"]
        q, k = heads * dim, kv * dim

        def take(name, base=base):
            return weights.pop(base + name)

        def put(name, value, base=base):
            result[base + name] = value

        def attn(name, value):
            put("self_attn." + name, value)

        fused = take("attn.in_proj.weight" if sliding else "attn.q_proj.weight")
        qkv, r, gate, sink = fused.split((q + (2 * k if sliding else 0), heads * config["d_rel"], q, heads))
        attn("q_proj.linear.weight", qkv[:q])
        attn("relative_position_bias.linear.weight", r)
        attn("o_proj.gate_proj.weight", gate)
        attn("sink_proj.weight", sink)
        for i, axis in enumerate("kv"):
            if sliding:
                value = qkv[q + i * k : q + (i + 1) * k]
                attn(axis + "_proj.sconv.conv1d.weight", take(f"attn.{axis}_conv")[:, None])
            else:
                value, taps = take(f"attn.{axis}_proj.weight").split((k, kv * config["sconv_kernel_size"]))
                attn(axis + "_proj.sconv.weight_proj.weight", taps)
                attn(axis + "_proj.sconv.static_weight", take(f"attn.{axis}_static"))
            attn(axis + "_proj.linear.weight", value)
        attn("o_proj.linear.weight", take("attn.o_proj.weight"))
        attn("q_proj.norm.scale", take("attn.q_scale"))
        attn("relative_position_bias.norm.scale", take("attn.r_scale"))
        attn("relative_position_bias.proj", take("attn.rel_proj"))
        if sliding:
            put("input_layernorm.weight", take("attn_norm.weight"))
        else:
            for axis in "qkv":
                put(axis + "_input_layernorm.weight", take(axis + "_input_norm.weight"))
        put("post_attention_layernorm.weight", take("mlp_norm.weight"))
        put("post_attention_convolution.conv1d.weight", take("attn_conv")[:, None])
        put("post_mlp_convolution.conv1d.weight", take("mlp_conv")[:, None])
        put("mlp.gate.weight", take("mlp.router_weight"))
        put("mlp.gate.e_score_correction_bias", take("mlp.router_bias"))
        put("mlp.experts.down_proj", take("mlp.experts.w2.weight"))
        bank = take("mlp.experts.w13.weight")
        put("mlp.experts.gate_up_proj", torch.cat((bank[:, ::2], bank[:, 1::2]), 1))
        put("mlp_input.query", take("mlp_input.query").squeeze(0))
        if layer:
            put("attention_input.query", take("attn_input.query").squeeze(0))
        if base + "loop_message.query" in weights:
            messages.append(take("loop_message.query"))
            down, up = take("loop_down"), take("loop_gain_forget")
            for axis, d, u in zip(("q", "k", "v", "mlp"), down, up, strict=True):
                put(axis + "_message_gate.down_proj.weight", d.flatten(0, 1).T)
                gain, forget = u.chunk(2, 1)
                put(axis + "_message_gate.message_gate_proj.weight", gain.T)
                put(axis + "_message_gate.forget_gate_proj.weight", forget.T)
    result["model.message_input.query"] = torch.stack(messages)
    if weights:
        raise ValueError(f"unmapped Inkling layer parameters {list(weights)[:6]}")
    return result


def inkling2_vocabulary(weights, config, quant):
    """Restore the MLX vocabulary paired with the original ModelOpt expert banks."""
    if not quant or "bits" not in quant or not any(k.startswith("model.llm.layers.") for k in weights):
        return False
    unpack_mlx(weights, quant, config["model_type"])
    weights["model.llm.unembed.weight"] = weights.pop("lm_head.weight")
    names = ("model.embed.weight", "model.language_model.embed_tokens.weight")
    (embedding,) = [name for name in names if name in weights]
    weights["model.llm.embed.weight"] = weights.pop(embedding)
    return True


def inkling2_mlx(weights, config):
    if "model.embed.weight" in weights:
        return inkling2_fused(weights, config)
    result = {}
    for name, value in weights.items():
        for src, dst in (
            ("model.embed_norm.", "model.embed_tokens.embed_norm."),
            (".gate_proj.", ".o_proj.gate_proj."),
            (".q_l2_clip.", ".q_proj.norm."),
            (".rel_l2_clip.", ".relative_position_bias.norm."),
            (".rel_logits_proj.", ".relative_position_bias."),
            (".r_proj.", ".relative_position_bias.linear."),
            ("_sconv.", "_proj.sconv."),
        ):
            name = name.replace(src, dst)
        for axis in "qkvo":
            if name.endswith(f".{axis}_proj.weight"):
                name = name.removesuffix("weight") + "linear.weight"
        if name.endswith((".experts.gate_up_proj.weight", ".experts.down_proj.weight")):
            name = name.removesuffix(".weight")
            if name.endswith(".gate_up_proj"):
                value = torch.cat((value[:, ::2], value[:, 1::2]), 1)
        if name == "lm_head.weight":
            value = value[: config["unpadded_vocab_size"]]
        result[name] = value
    return result


def mlx_v4(weights):
    result = {}
    if "embed.weight" in weights:
        # Legacy MLX checkpoints use the original publisher namespace with
        # per-group output projections and stacked expert banks.
        for key in list(weights):
            if key.endswith(".attn.wo_a.0.weight"):
                prefix = key.removesuffix("0.weight")
                parts = []
                while prefix + f"{len(parts)}.weight" in weights:
                    parts.append(weights.pop(prefix + f"{len(parts)}.weight"))
                weights[prefix + "weight"] = torch.cat(parts)
            if key.endswith(".experts.w1.weight"):
                base = key.removesuffix("w1.weight")
                weights[base + "gate_up_proj"] = torch.cat(
                    (weights.pop(key), weights.pop(base + "w3.weight")), 1
                )
                weights[base + "down_proj"] = weights.pop(base + "w2.weight")
        renamed = {}
        for key, value in weights.items():
            name = "model." + key
            if key == "head.weight":
                name = "lm_head.weight"
            name = name.replace("model.embed.", "model.embed_tokens.").replace(
                "model.hc_head_", "model.hc_head."
            )
            name = name.replace(".hc_attn_", ".attn_hc.").replace(".hc_ffn_", ".ffn_hc.")
            for i, proj in enumerate(("gate", "down", "up"), 1):
                name = name.replace(f".shared_experts.w{i}.", f".shared_experts.{proj}_proj.")
            renamed[name] = value
        weights = renamed
    for name, value in weights.items():
        name = name.replace("model.hc_head.", "model.hc_head.hc_")
        for a, b in (
            (".attn_norm.", ".input_layernorm."),
            (".ffn_norm.", ".post_attention_layernorm."),
            (".ffn.", ".mlp."),
            (".gate.bias", ".gate.e_score_correction_bias"),
            (".attn.indexer.compressor.", ".self_attn.compressor.indexer."),
            (".attn.indexer.weights_proj.", ".self_attn.compressor.indexer.scorer.weights_proj."),
            (".attn.indexer.", ".self_attn.compressor.indexer."),
            (".attn.", ".self_attn."),
            (".wq_a.", ".q_a_proj."),
            (".wq_b.", ".q_b_proj."),
            (".q_norm.", ".q_a_norm."),
            (".wo_a.", ".o_a_proj."),
            (".wo_b.", ".o_b_proj."),
            (".wkv.", ".kv_proj."),
            (".wgate.", ".gate_proj."),
            (".compressor.norm.", ".compressor.kv_norm."),
            (".indexer.norm.", ".indexer.kv_norm."),
            (".ape", ".position_bias"),
            (".attn_sink", ".sinks"),
        ):
            name = name.replace(a, b)
        if name.endswith(".o_a_proj.weight") and value.ndim == 3:
            value = value.flatten(0, 1)
        result[name] = value
    return result


def decode_v4(weights):
    # DeepSeek stores signed E2M1 pairs with E8M0 scales per 32 values.
    from transformers.core_model_loading import Inkling2LoopDequantizeExperts

    values = torch.tensor(Inkling2LoopDequantizeExperts.E2M1_VALUES)
    for name in list(weights):
        if not name.endswith(".scale"):
            continue
        key = name.removesuffix(".scale") + ".weight"
        scale, source = weights.pop(name).float(), weights[key]
        if source.dtype == torch.int8:
            codes = torch.stack((source & 15, (source >> 4) & 15), -1).flatten(-2)
            weights[key] = values[codes.long()] * scale.repeat_interleave(32, -1)
        elif source.dtype == torch.float8_e4m3fn:
            block = scale.repeat_interleave(128, -2).repeat_interleave(128, -1)
            weights[key] = source.float() * block[: source.shape[0], : source.shape[1]]
        else:
            raise ValueError(f"unknown DeepSeek encoding {name}")


def converted_model(config, weights):
    """Use the publisher's checkpoint transforms and reject partial loading."""
    config = dict(config)
    kind = config.pop("model_type")
    if kind == "deepseek_v4":
        decode_v4(weights)
    if kind == "inkling2_loop_text":
        config["layer_types"] = [
            "hybrid_sliding" if i in config["local_layer_ids"] else "hybrid"
            for i in range(config["num_hidden_layers"])
        ]
        weights = {k: v for k, v in weights.items() if k.startswith("model.llm.")}
    cfg = AutoConfig.for_model(kind, **config)
    cls = AutoModelForCausalLM._model_mapping[type(cfg)]
    return bindings.converted(cls, cfg, weights)


def muse_weights(text_config, weights):
    residuals = {}
    fused = any(k.endswith(".self_attn.qkvg_proj.weight") for k in weights)
    for key in list(weights):
        if (
            fused
            and key.startswith("model.layers.")
            and key.endswith(
                (
                    ".input_layernorm.weight",
                    ".pre_feedforward_layernorm.weight",
                    ".post_feedforward_layernorm.weight",
                    ".mlp.pre_expert_norm.weight",
                    ".mlp.experts.post_expert_norm.weight",
                )
            )
        ):
            weights[key] = weights[key].float() - 1
        if key.endswith(".self_attn.qkvg_proj.weight"):
            q = text_config["num_attention_heads"] * text_config["head_dim"]
            k = text_config["num_key_value_heads"] * text_config["head_dim"]
            for axis, part in zip(("q", "k", "v", "gate"), weights.pop(key).split([q, k, k, q]), strict=True):
                if axis in ("q", "k"):
                    from gguf_text import undo_adjacent_pairs

                    heads = text_config["num_attention_heads" if axis == "q" else "num_key_value_heads"]
                    part = undo_adjacent_pairs(part, heads)
                weights[key.replace("qkvg_proj", axis + "_proj")] = part
        if key.endswith(".mlp.experts.gate_proj.weight"):
            base = key.removesuffix("gate_proj.weight")
            weights[base + "gate_up_proj"] = torch.cat(
                (weights.pop(key), weights.pop(base + "up_proj.weight")), 1
            )
            weights[base + "down_proj"] = weights.pop(base + "down_proj.weight")
        if key.endswith((".add_attn_alpha", ".add_ffn_alpha")):
            alpha = weights.pop(key)
            beta = weights.pop(key.removesuffix("alpha") + "beta").float()
            field = "attention" if "add_attn" in key else "feedforward"
            name = key.rsplit(".", 1)[0] + f".post_{field}_residual_gate"
            if not name.startswith("model.layers.") or name + ".gate" in weights:
                raise ValueError(f"{name}: ambiguous Muse gate")
            weights[name + ".gate"] = torch.logit(beta) * text_config["residual_gate_temperature"]
            residuals[name.removeprefix("model.")] = (alpha, beta)
    return residuals


def muse_residual_inputs(language_model, residuals):
    """Preserve both stored MLX coefficients in the publisher's one-gate parameterization."""
    for name, (alpha, beta) in residuals.items():
        gate = language_model.get_submodule(name)
        # Measure the two gains with basis inputs to the bound Transformers gate.
        # The converter rounds alpha separately. Inverting beta alone loses that
        # rounding even for a zero gate. Fold only the ratio into the skip input.
        ones, zeros = torch.ones_like(beta), torch.zeros_like(beta)
        skip, branch = gate(torch.stack((ones, zeros)), torch.stack((zeros, ones))).unbind()
        if (
            not torch.equal(branch, beta)
            or not torch.equal(skip.to(alpha.dtype), alpha)
            or not torch.all(torch.isfinite(skip) & (skip > 0))
        ):
            raise ValueError(f"{name}: inconsistent residual coefficients")

        def scale_skip(module, args, ratio=alpha.float() / skip):
            residual, hidden = args
            return residual * ratio, hidden

        gate.register_forward_pre_hook(scale_skip)


def muse(config, weights):
    from transformers import AutoModel, AutoModelForImageTextToText

    # The causal probe never invokes vision/audio. Construct those towers on meta.
    config = dict(config)
    kind = config.pop("model_type")
    residuals = muse_weights(config["text_config"], weights)
    if kind == "muse_spark":
        config["audio_config"] = {"out_hidden_size": config["text_config"]["hidden_size"]}
    cfg = AutoConfig.for_model(kind, **config)
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(cfg, attn_implementation="eager")
    # Remove the unbound towers before generation queries the target's
    # device. Media requests use the full, strictly bound multimodal model.
    model.model.vision_tower = model.model.vision_adapter = model.model.vision_projection = None
    if kind == "muse_spark":
        model.model.audio_tower = None
    text = AutoModel.from_config(cfg.text_config, attn_implementation="eager", experts_implementation="eager")
    bindings.load(
        text,
        {
            k.removeprefix("model."): v
            for k, v in weights.items()
            if k.startswith("model.") and not k.startswith(("model.vision", "model.audio"))
        },
    )
    muse_residual_inputs(text.eval(), residuals)
    model.model.language_model = text
    head = torch.nn.Linear(cfg.text_config.hidden_size, cfg.text_config.vocab_size, bias=False)
    bindings.load(head, {"weight": weights["lm_head.weight"]})
    model.lm_head = head
    return model.eval()


def voicechat_backbone(path):
    """Assemble independently stored VoiceChat resident units by parameter identity."""
    config = json.loads((path / "backbone.json").read_text())
    weights = {}
    for unit in sorted(path.glob("voicechat-backbone*")):
        _, tensors = safetensors(unit)
        for key, tensor in tensors.items():
            name = key.replace(".mamba.", ".mixer.").replace(".attention.", ".mixer.")
            if name in weights:
                raise ValueError(f"duplicate VoiceChat parameter {name}")
            weights[name] = tensor
    return config, weights


def load_model(path, family):
    if path.is_file() and family == "qwen3_5":
        import gguf_image

        config, weights = gguf_image.qwen_text(*read_gguf(path), family)
        model = construct(config)
    elif path.is_file() and family == "qwen4_exp":
        import qwen4_reference

        reader, tensors = read_gguf(path)
        config = qwen4_reference.configuration(reader)
        weights = qwen4_reference.translate(reader, tensors, config)
        model = construct(config)
    elif path.is_file() and family in {"inkling", "inkling2_loop"}:
        import gguf_inkling

        config, weights = gguf_inkling.translate(*read_gguf(path), family)
        model = construct(config)
    elif path.is_file() and family in {
        "deepseek_v4",
        "qwen3",
        "llama",
        "muse_glimmer",
        "muse_spark",
        "gemma4",
        "nemotron_h",
        "lfm2",
        "lfm3",
        "deepseek_v3",
        "glm4_moe_lite",
        "mistral3",
        "gpt_oss",
    }:
        import gguf_text

        reader, tensors = read_gguf(path, sparse_rows=family == "lfm3")
        factors = tensors.pop("rope_freqs.weight", None) if family == "llama" else None
        decoder = "mistral4" if family == "mistral3" else family
        config, weights = gguf_text.translate(reader, tensors, decoder)
        if family in {"muse_glimmer", "muse_spark"}:
            return muse(
                {"model_type": family, "text_config": config, "out_hidden_size": config["hidden_size"]},
                weights,
            )
        if family == "lfm3":
            # The audio backbone uses full release geometry. Bind decoded
            # matrices directly to avoid retaining a second multi-GB copy.
            from gguf_sparse import bind
            from transformers.initialization import no_init_weights

            with no_init_weights():
                model = construct(config)
            if config["tie_word_embeddings"]:
                weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
            bindings.load(model, weights, assign=True)
            bind(model)
            return model.float().eval()
        model = construct(config)
        if factors is not None:
            rotary = model.model.rotary_emb
            if factors.shape != rotary.inv_freq.shape or not torch.all(factors > 0):
                raise ValueError("invalid GGUF rotary factors")
            rotary.inv_freq = rotary.inv_freq / factors
            rotary.original_inv_freq = rotary.inv_freq.clone()
    elif path.is_file():
        raise MissingReference(f"no GGUF reference converter for {family}")
    else:
        if (path / "backbone.json").is_file() and family == "nemotron_h":
            config, weights = voicechat_backbone(path)
        else:
            config, weights = safetensors(path)
        if family == "mistral3":
            return mistral3_model(config, weights)
        if family == "gemma4":
            weights = {
                k: v
                for k, v in weights.items()
                if not k.startswith(
                    (
                        "model.embed_vision.",
                        "model.embed_audio.",
                        "model.audio_tower.",
                        "audio_tower.",
                        "embed_audio.",
                        "embed_vision.",
                    )
                )
            }
        if config["model_type"] == "lfm3_audio":
            config = config["lfm"]
            weights = {k.removeprefix("lfm."): v for k, v in weights.items() if k.startswith("lfm.")}
        quant = config.pop("quantization", None) or config.pop("quantization_config", None)
        policy = glimmer_policy(family, weights, quant)
        if policy:
            quant = None
        outer = config
        config = config.get("text_config", config)
        if family == "inkling2_loop" and quant and "bits" in quant:
            if inkling2_vocabulary(weights, config, quant):
                return converted_model(config, weights)
            config["layer_types"] = [
                "hybrid_sliding" if i in config["local_layer_ids"] else "hybrid"
                for i in range(config["num_hidden_layers"])
            ]
            weights = inkling2_mlx(convert_weights(weights, config, quant), config)
            model = construct(config)
            bindings.load(model, weights)
            return model.float().eval()
        if family == "deepseek_v4" and quant and "bits" in quant:
            weights = convert_weights(weights, config, quant)
            weights = mlx_v4(weights)
            model = construct(config)
            bindings.load(model, weights)
            return model.float().eval()
        if family in {"deepseek_v4", "inkling2_loop"}:
            return converted_model(config, weights)
        if family == "inkling":
            config["model_type"] = "inkling_text"
            weights = inkling(weights, config, quant)
        else:
            weights = convert_weights(weights, config, quant)
        if family in {"muse_spark", "muse_glimmer"}:
            model = muse(outer, weights)
            if policy:
                import glimmer_packed

                glimmer_packed.bind(model, policy)
            return model
        # A separately stored output projection must not overwrite the input table.
        if "lm_head.weight" in weights:
            config["tie_word_embeddings"] = False
        model = construct(config)
    if getattr(model.config, "tie_word_embeddings", False) and "lm_head.weight" not in weights:
        weights["lm_head.weight"] = weights[
            "model.embeddings.weight" if family == "nemotron_h" else "model.embed_tokens.weight"
        ]
    bindings.load(model, weights)
    return model.float().eval()


@torch.inference_mode()
def is_dflash(path):
    if path.suffix != ".gguf":
        return False
    import gguf

    return gguf.GGUFReader(str(path)).fields["general.architecture"].contents() == "dflash"


def load_media(path, family, prompt, modality, media, companion=None):
    import image_reference

    return image_reference.build(sys.modules[__name__], path, family, prompt, modality, media, companion)


def reference(request):
    path = Path(request["checkpoint"])
    family, modality = request["family"], request["input"]
    if modality.endswith("-prepared"):
        modality = modality.removesuffix("-prepared")
        request = {**request, "input": modality}
    if modality == "video-sampled":
        modality = "video"
    if modality == "audio-tail":
        modality = "audio"
    prompt, continuation = request.get("prompt", []), request.get("continuation", [])
    all_prefill = "prefill_positions" in request
    if all_prefill and request["prefill_positions"] != list(range(len(prompt))):
        raise ValueError("full prefill requires consecutive prompt positions")
    companion, media = request.get("companion"), request.get("media")
    kwargs = {}
    if family == "nemotron_voicechat":
        import voice_reference

        return voice_reference.reference(sys.modules[__name__], path, request)
    if family == "lfm3_audio":
        import liquid_reference

        return liquid_reference.reference(path, request, read_gguf)
    if family == "deepseek_v4" and modality in {"confidence", "confidence-live"}:
        import deepseek_prediction

        if modality == "confidence-live":
            return deepseek_prediction.reference(sys.modules[__name__], path, Path(companion), request)
        return deepseek_prediction.confidence(sys.modules[__name__], path, request)
    if modality in {"target", "target-accept"}:
        modality = "text"
    if modality in {"draft-image", "draft-image-accept", "draft-video"}:
        import assistant_reference

        if family != "qwen4_exp" or not is_dflash(Path(companion)):
            raise ValueError(f"unrecognized media assistant for {family}")
        target, inputs = load_media(path, family, prompt, modality.split("-")[1], media)
        return assistant_reference.dflash(
            target,
            family,
            *read_gguf(Path(companion)),
            prompt,
            continuation,
            request["capacity"],
            inputs=inputs,
        )
    if modality in {"draft", "draft-cache", "draft-accept"}:
        if family == "inkling2_loop":
            import inkling_prediction

            return inkling_prediction.reference(
                sys.modules[__name__], path, Path(companion), prompt, continuation
            )
        if family == "deepseek_v4":
            import deepseek_prediction

            return deepseek_prediction.reference(sys.modules[__name__], path, Path(companion), request)
        if family in {
            "qwen4_exp",
            "qwen3_5",
            "qwen3_5_text",
            "qwen3_next",
            "deepseek_v3",
            "glm4_moe_lite",
            "inkling",
        } and not is_dflash(Path(companion)):
            import mtp_reference

            return mtp_reference.reference(
                sys.modules[__name__], path, Path(companion), family.removesuffix("_text"), request
            )
        import assistant_reference

        return assistant_reference.reference(
            family,
            path,
            Path(companion),
            prompt,
            continuation,
            load_model,
            construct,
            safetensors,
            read_gguf,
            convert_weights,
            request.get("capacity"),
        )
    if modality == "categorical":
        import moshi_reference

        return moshi_reference.reference(path, continuation, request["user_audio"], safetensors)
    if modality in {"diffusion", "diffusion-image", "diffusion-video"}:
        import diffusion_reference

        if modality != "diffusion" and (not media or media.is_video != (modality == "diffusion-video")):
            raise ValueError("missing or incorrect raw diffusion input")
        return diffusion_reference.reference(
            path, prompt, continuation, safetensors, read_gguf, unpack_mlx, media
        )
    if modality in {"image", "video", "audio"}:
        model, kwargs = load_media(path, family, prompt, modality, media, companion)
        if modality == "video":
            context = model.config.get_text_config().max_position_embeddings
            positions = len(prompt) + len(continuation)
            if positions > context:
                raise ValueError(f"{family} video replay needs {positions} positions in a {context}-position model")
    elif modality in ("text", "pool-transition", "voicechat", "masked"):
        model = load_model(path, family)
    else:
        raise MissingReference(f"unknown reference input {modality}")
    for name, param in model.named_parameters():
        if param.device.type != "cpu" or param.dtype != torch.float32:
            raise ValueError(f"{name}: publisher parameter is not CPU FP32")
    print(f"Publisher reference: {type(model).__name__} CPU FP32 eager", flush=True)
    if family == "nemotron_labs_diffusion":
        for layer in model.encoder.layers:
            layer.self_attn.diffusion_lm = False
        rows, cache, consumed = [], None, 0
        for ids in [prompt] if modality == "masked" else [prompt, *([token] for token in continuation)]:
            encoded = model.encoder(
                input_ids=torch.tensor([ids]), past_key_values=cache, use_cache=True, use_causal_mask=True
            )
            cache = encoded.past_key_values
            consumed += len(ids)
            if cache is None or cache.get_seq_length() != consumed:
                raise ValueError("publisher encoder lost its causal prefix")
            hidden = encoded.last_hidden_state
            rows.extend(model.diffusion_head(hidden if all_prefill else hidden[:, -1:])[0])
        if modality == "masked":
            if len(continuation) != model.config.block_size or model.config.mask_token_id not in continuation:
                raise ValueError("expected a full masked block")
            for layer in model.encoder.layers:
                layer.self_attn.diffusion_lm = True
            frontier = cache.get_seq_length()
            refined = model.encoder(
                input_ids=torch.tensor([continuation]),
                past_key_values=cache,
                use_cache=False,
                use_causal_mask=False,
            )
            if cache.get_seq_length() != frontier:
                raise ValueError("masked reference committed the transient block")
            return model.diffusion_head(refined.last_hidden_state)[0].tolist()
        return torch.stack(rows).tolist()
    run = run_sequence(
        torch,
        model,
        torch.device("cpu"),
        prompt,
        continuation,
        capture=True,
        prefill_kwargs=kwargs,
        require_cache_length=True,
        capture_all_prefill=all_prefill,
    )
    return torch.cat((run.prefill_logits, run.decode_logits)).tolist()


def replay_inputs(request):
    """Retain the actual forced IDs and identify the remaining inputs without storing payloads."""
    fields = {k: v for k, v in request.items() if k not in ("checkpoint", "companion") and v is not None}
    encoded = json.dumps(fields, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    keys = ("prompt", "continuation", "prefill_positions", "positions", "capacity", "selector_top_k")
    if request["input"] in {"speech-rnnt", "frontend-rnnt"}:
        keys += ("labels",)
    replay = {"sha256": hashlib.sha256(encoded).hexdigest(), **{k: fields[k] for k in keys if k in fields}}
    if request["input"] in {"video", "video-sampled", "diffusion-video"}:
        raw = request["raw_media"]
        replay["video"] = {"source_frames": len(raw["frames"]), **raw["sampling"]}
    return replay


def deterministic_indexer(family):
    """Select the pinned Transformers indexer's stable order for equal keys.

    Both models expose deterministic selection on the indexer but omit
    the flag in select_compression_indices. ReLU can leave several valid
    groups at exactly zero. The default topk breaks these ties differently
    across CPU libraries and even across widths of the masked prefix.
    """
    if family == "deepseek_v4":
        from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf
    elif family == "qwen4_exp":
        from transformers.models.qwen4_exp import modeling_qwen4_exp as hf
    else:
        return nullcontext()
    return patch.object(hf, "select_topk_indices", partial(hf.select_topk_indices, deterministic=True))


def checked_reference(request):
    """Enforce the execution contract for every component, including lazy layers."""
    if (
        torch.is_grad_enabled()
        or torch.get_default_dtype() != torch.float32
        or torch.is_autocast_enabled("cpu")
    ):
        raise ValueError("publisher requires FP32 inference with autocast disabled")
    replay = replay_inputs(request)
    processor = None
    if "media" in request:
        raise ValueError("only the publisher may construct model media inputs")
    if "prepared_features" in request or request["input"].endswith("-prepared"):
        from processors import PreparedFeatures

        isolated = {("gemma4", "audio-prepared"), ("lfm3_audio", "speech-prepared")}
        if "raw_media" in request or (request["family"], request["input"]) not in isolated:
            raise ValueError("prepared features require a separate learned-tower replay")
        media = PreparedFeatures(request["prepared_features"], request["family"])
        request = {**request, "media": media}
    elif "raw_media" in request:
        from processors import Media

        capture_text = request["input"] in {"video", "video-sampled", "diffusion-video"}
        processor = Media(request["raw_media"], capture_video_text=capture_text)
        request = {**request, "media": processor}
    bindings.reset()
    executed = Counter()

    def validate(module, args, kwargs, output):
        # Global forward hooks run after lazy binding and before local release
        # hooks. A meta/sparse placeholder must never reach actual computation.
        name = type(module).__name__
        impl = getattr(getattr(module, "config", None), "_attn_implementation", None)
        if impl not in {None, "eager"}:
            raise ValueError(f"{name}: non-eager attention {impl}")
        parameters = tuple(module.parameters(recurse=False))
        for parameter in parameters:
            bindings.require(parameter, name)
        buffers = tuple(module.buffers(recurse=False))
        # Some publishers instantiate stateless activations inside forward.
        if module.training and (parameters or buffers or impl or isinstance(module, torch.nn.Dropout)):
            raise ValueError(f"{name}: publisher module in training mode")
        for value in (*parameters, *buffers, *args, *kwargs.values(), output):
            if torch.is_tensor(value) and (
                value.device.type != "cpu"
                or value.is_sparse
                or value.is_floating_point()
                and value.dtype != torch.float32
            ):
                raise ValueError(
                    f"{name}: expected dense CPU FP32, got {value.layout} {value.device} {value.dtype}"
                )
        executed[name] += 1

    with (
        torch.nn.modules.module.register_module_forward_hook(validate, with_kwargs=True),
        deterministic_indexer(request["family"]),
    ):
        rows = reference(request)
    if not executed:
        raise ValueError("publisher did not execute a model")
    if processor is not None and not processor.tensors:
        raise ValueError("publisher did not process the raw input")
    # Select independently in PyTorch. Sparse selector slots use JSON null
    # for negative infinity. Never substitute a zero score for a masked ID.
    greedy_ids = []
    if request.get("measurement") != "tensor":
        for row in rows:
            if request.get("selector_top_k") is not None:
                row = [value if value is not None else -torch.inf for value in row]
            greedy_ids.append(torch.tensor(row, dtype=torch.float32).argmax().item())
    return {
        "input": request["input"],
        "preprocessing": processor.tensors if processor else {},
        "execution": {
            "processor": processor.implementation if processor else None,
            "greedy_ids": greedy_ids,
            "torch": version("torch"),
            "transformers": version("transformers"),
            "modules": executed,
            "replay": replay,
        },
        "rows": rows,
    }


def evaluate(source, destination):
    payload = Path(source).read_bytes()
    receipt = hashlib.sha256(payload).digest()
    request = json.loads(payload)
    del payload
    if legacy != (request["family"] == "nanbeige"):
        raise ValueError("incorrect Transformers release for publisher model")
    try:
        output = checked_reference(request)
    except MissingReference as error:
        print(error, file=sys.stderr)
        return 3
    output["request_sha256"] = list(receipt)
    Path(destination).write_text(json.dumps(output, allow_nan=False))
    return 0


if __name__ == "__main__":
    pins = dict(
        requirement.split("==")
        for requirement in Path(__file__).with_name("requirements.txt").read_text().splitlines()
    )
    if legacy:
        pins.update({"transformers": "4.48.3", "tokenizers": "0.21.4", "huggingface-hub": "0.36.0"})
    for package, pin in pins.items():
        if version(package).split("+")[0] != pin:
            raise RuntimeError(f"requires {package}=={pin}")
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("highest")
    if worker:
        reference_worker.serve(int(sys.argv[2]), evaluate)
    else:
        sys.exit(evaluate(*sys.argv[1:]))
