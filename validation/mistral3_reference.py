"""Generate text and two-image Mistral 3 and Pixtral acceptance inputs and eager score rows."""
import argparse
import json
import sys
from pathlib import Path

import torch
import transformers
from safetensors.torch import save_file

from reference_runner import run_sequence


def inputs(directory, images, *, patch=14, merge=2, line=12):
    # A portrait and landscape pair exercises grid resets and marker placement.
    ids, parts, tensors = [], [], {}
    pixels, sizes = [], []
    for i, span in enumerate([[1, 3], [1212], [4242, 4]]):
        ids.extend(span)
        name = f"text{i}"
        tensors[name] = torch.tensor([span], dtype=torch.int32)
        parts.append(dict(modality="text", kind="token_ids", tensor=name))
        if not images or i == 2:
            continue
        h, w = [(4, 2), (2, 4)][i]
        grid, patches = f"grid{i}", f"patches{i}"
        sizes.append([patch * h, patch * w])
        image = torch.arange(3 * h * w * patch**2).reshape(3, h * patch, w * patch)
        image = ((image + 17 * i) % 256).float() / 127.5 - 1
        pixels.append(torch.nn.functional.pad(image, (0, (4-w)*patch, 0, (4-h)*patch)))
        tensors[grid] = torch.tensor([[1, h, w]], dtype=torch.int32)
        tensors[patches] = image.unfold(1, patch, patch).unfold(2, patch, patch).permute(
            1, 2, 0, 3, 4
        ).reshape(h*w, -1).contiguous()
        parts.append(dict(modality="image", kind="tensor", tensor=patches,
                          metadata={"patch_grid": grid},
                          extents=[{"patch_grid": dict(time=1, height=h, width=w)}]))
        for row in range(h//merge):
            ids.extend([10] * (w//merge) + [line + 1 if row == h//merge-1 else line])
    forced = [1024, 4321, 1234]
    kwargs = {}
    if images:
        kwargs = dict(pixel_values=torch.stack(pixels), image_sizes=torch.tensor(sizes))
        save_file(tensors, directory / "images.safetensors")
        manifest = dict(parts=parts, token_ids=ids, fed_token_ids=forced,
                        tensor_file="images.safetensors")
        (directory / "images.json").write_text(json.dumps(manifest))
    return ids, forced, kwargs


def pixtral_config(params):
    """Expand the original publisher layout into the Transformers LLaVA wrapper."""
    v = params["vision_encoder"]
    text = dict(model_type="mistral", hidden_size=params["dim"], intermediate_size=params["hidden_dim"],
                num_hidden_layers=params["n_layers"], num_attention_heads=params["n_heads"],
                num_key_value_heads=params["n_kv_heads"], head_dim=params["head_dim"],
                vocab_size=params["vocab_size"], rms_norm_eps=params["norm_eps"], sliding_window=None,
                rope_theta=params["rope_theta"], max_position_embeddings=params["max_position_embeddings"])
    vision = dict(v, model_type="pixtral", hidden_act="silu", head_dim=v["hidden_size"] // v["num_attention_heads"])
    config = transformers.LlavaConfig(text_config=text, vision_config=vision, image_token_index=v["image_token_id"],
                                      vision_feature_select_strategy="full", vision_feature_layer=-1,
                                      multimodal_projector_bias=v.get("adapter_bias", True))
    config._attn_implementation = "eager"
    return config


def model_class(config):
    if config.model_type == "llava":
        return transformers.LlavaForConditionalGeneration
    if config.model_type == "ministral3":
        return transformers.Ministral3ForCausalLM
    return transformers.Mistral3ForConditionalGeneration


def reference_config(checkpoint):
    if not (checkpoint / "config.json").exists():
        from generated_checkpoints.mistral3_weights import native_config

        params = json.loads((checkpoint / "params.json").read_text())
        if (params.get("vision_encoder") or {}).get("patch_size") == 16:
            return pixtral_config(params), False
        config = transformers.Mistral3Config(**native_config(params))
        config._attn_implementation = "eager"
        return config, False
    metadata = json.loads((checkpoint / "config.json").read_text())
    standalone = metadata["model_type"] == "ministral3"
    cls = transformers.Ministral3Config if standalone else transformers.Mistral3Config
    if metadata["model_type"] == "llava":
        text = metadata["text_config"]
        if text.get("sliding_window") == "null":
            text["sliding_window"] = None
        if "norm_eps" in text:
            text.setdefault("rms_norm_eps", text.pop("norm_eps"))
        config = transformers.LlavaConfig(**metadata)
    else:
        config = cls.from_pretrained(checkpoint)
    # Older Small exports omit the flag but supply distinct readout weights.
    if not standalone:
        config.text_config.tie_word_embeddings = metadata["text_config"].get(
            "tie_word_embeddings", metadata.get("tie_word_embeddings", False)
        )
    config._attn_implementation = "eager"
    return config, standalone


def dense_model(checkpoint):
    config, standalone = reference_config(checkpoint)
    cls = model_class(config)
    model, report = cls.from_pretrained(
        checkpoint, config=config, local_files_only=True, attn_implementation="eager",
        dtype=torch.float32, output_loading_info=True,
    )
    if any(report.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(report)
    return model


def streamed_weight(model, key, decode):
    """Keep the original Transformers linear, binding one CPU FP32 weight per call."""
    layer = model.get_submodule(key.removesuffix(".weight"))
    if not isinstance(layer, torch.nn.Linear) or layer.bias is not None:
        raise ValueError(f"expected a bias-free projection at {key}")
    placeholder = torch.empty_like(layer.weight, device="meta", dtype=torch.float32)

    def load(module, _):
        weight = decode()
        if weight.dtype != torch.float32 or weight.device.type != "cpu":
            raise ValueError(f"expected CPU FP32 at {key}")
        module.load_state_dict({"weight": weight}, strict=True, assign=True)

    def release(module, args, output):
        module.to_empty(device="meta")

    layer.register_forward_pre_hook(load)
    layer.register_forward_hook(release)
    return placeholder


def encoded_model(checkpoint, *, language_only=False, stream=False):
    from safetensors.torch import load_file
    from transformers.initialization import no_init_weights
    from transformers import MistralForCausalLM

    config, standalone = reference_config(checkpoint)
    with no_init_weights():
        if standalone:
            model = transformers.Ministral3ForCausalLM(config)
        elif language_only:
            config.text_config._attn_implementation = "eager"
            model = MistralForCausalLM(config.text_config)
        else:
            model = transformers.Mistral3ForConditionalGeneration(config)
    index = checkpoint / "model.safetensors.index.json"
    files = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    state = {}
    for filename in files:
        for key, value in load_file(checkpoint / filename).items():
            if key.startswith(("vision_tower.", "multi_modal_projector.")):
                key = "model." + key
            key = key.replace("language_model.model.", "model.language_model.").replace("language_model.lm_head.", "lm_head.")
            key = key.replace("vision_tower.vision_model.", "vision_tower.")
            if language_only:
                key = key.replace("model.language_model.", "model.")
            if key in state:
                raise ValueError(f"duplicate parameter {key}")
            state[key] = value
    if hasattr(config, "quantization"):
        sys.path.insert(0, str(Path(__file__).parent / "generated_checkpoints"))
        from publisher import load_mistral_mlx, unpack_mlx

        if not standalone and config.text_config.model_type == "mistral4":
            load_mistral_mlx(model, state, config.quantization, stream=stream)
            return model
        if stream:
            for name in list(state):
                if not name.endswith(".scales") or ".layers." not in name:
                    continue
                base = name.removesuffix(".scales")
                packed = {base + suffix: state.pop(base + suffix)
                          for suffix in (".weight", ".scales", ".biases")}
                key = base + ".weight"

                def decode(packed=packed, key=key):
                    weights = packed.copy()
                    unpack_mlx(weights, config.quantization, "mistral3")
                    return weights[key]

                state[key] = streamed_weight(model, key, decode)
        unpack_mlx(state, config.quantization, "mistral3")
        if not language_only:
            patch = "model.vision_tower.patch_conv.weight"
            state[patch] = state[patch].permute(0, 3, 1, 2).contiguous()
    elif config.quantization_config.get("quant_method") == "fp8":
        from generated_checkpoints.mistral3_weights import apply_static_fp8

        apply_static_fp8(model, state, dequantize=config.quantization_config.get("dequantize", False), stream=stream)
    else:
        raise ValueError("unrecognized encoded Mistral checkpoint")
    state = {key: value if stream and value.dtype == torch.float8_e4m3fn else value.float()
             for key, value in state.items()}
    if not standalone and config.text_config.tie_word_embeddings and "lm_head.weight" not in state:
        state["lm_head.weight"] = state["model.language_model.embed_tokens.weight"]
    model.load_state_dict(state, strict=True, assign=True)
    return model


def native_checkpoint(checkpoint, params, *, stream=False):
    from generated_checkpoints.mistral3_weights import native_model
    from safetensors.torch import load_file

    index = checkpoint / "consolidated.safetensors.index.json"
    files = json.loads(index.read_text())["weight_map"] if index.exists() else None
    state = {}
    for filename in sorted(set(files.values())) if files else ["consolidated.safetensors"]:
        for key, tensor in load_file(checkpoint / filename).items():
            if key in state or (files and files.get(key) != filename):
                raise ValueError(f"duplicate or misindexed tensor {key}")
            state[key] = tensor
    if files and files.keys() != state.keys():
        raise ValueError("incomplete native checkpoint")
    if (params.get("vision_encoder") or {}).get("patch_size") == 16:
        from transformers.initialization import no_init_weights
        config = pixtral_config(params)
        with no_init_weights():
            model = model_class(config)(config)
        weights = {}
        for key in model.state_dict():
            name = native_name(key)
            tensor = state.pop(name)
            width = (config.vision_config if name.startswith("vision_encoder.") else config.text_config).head_dim

            def decode(tensor=tensor, key=key, width=width):
                if key.endswith(("q_proj.weight", "k_proj.weight")):
                    return tensor.reshape(-1, width//2, 2, tensor.shape[-1]).transpose(1, 2).reshape_as(tensor).float()
                return tensor.float()

            if stream and name.startswith("layers.") and tensor.ndim == 2:
                weights[key] = streamed_weight(model, key, decode)
            else:
                weights[key] = decode()
        if state:
            raise ValueError(f"unbound Pixtral parameters {state.keys()}")
        model.load_state_dict(weights, assign=True, strict=True)
        return model
    return native_model(params, state, stream=stream)


def routed_gguf_text(reader, tensors, root):
    # The shared converter restores absorbed KV projections and concatenates
    # split expert banks in the publisher's gate/up order.
    sys.path.insert(0, str(Path(__file__).parent / "generated_checkpoints"))
    from gguf_text import translate

    _, weights = translate(reader, tensors, "mistral4")
    return {key.replace("model.", root, 1): value for key, value in weights.items()}


def streamed_gguf_experts(tensors, root):
    """Map fused or separate GGUF expert banks without expanding inactive experts."""
    from generated_checkpoints.mistral3_weights import ExpertBank
    from gguf_fp32_reference import decode_fp32

    def decode(parts, index):
        rows = []
        for tensor in parts:
            view = tensor._replace(shape=tensor.shape[:-1], data=tensor.data[index])
            rows.append(torch.from_numpy(decode_fp32(view)))
        return torch.cat(rows) if len(rows) > 1 else rows[0]

    banks = {}
    for key in list(tensors):
        if not key.endswith(".ffn_down_exps.weight"):
            continue
        prefix, layer, _ = key.split(".", 2)
        if prefix != "blk" or not layer.isdecimal():
            raise ValueError(f"invalid GGUF expert key {key}")
        source = f"blk.{layer}.ffn_"
        gate = ["gate_up"] if source + "gate_up_exps.weight" in tensors else ["gate", "up"]
        for field, names in [("gate_up_proj", gate), ("down_proj", ["down"])]:
            parts = [tensors.pop(source + name + "_exps.weight") for name in names]
            (width, height, count), = {tuple(map(int, t.shape)) for t in parts}
            dest = f"{root}layers.{layer}.mlp.experts.{field}"
            banks[dest] = ExpertBank((count, height * len(parts), width),
                                     lambda index, parts=parts: decode(parts, index))
    if tensors:
        raise ValueError(f"unbound GGUF expert tensors: {list(tensors)[:4]}")
    return banks


def gguf_files(directory):
    pins = json.loads(Path(__file__).with_name("mistral3_gguf.json").read_text())
    matches = [pin["files"] for pin in pins.values() if all((directory / f).is_file() for f in pin["files"])]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one complete pinned GGUF release in {directory}")
    return matches[0]


def converted_model(checkpoint, directory, files, *, stream=False):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "oi-kit-inference-evaluation/scripts"))
    from gguf_fp32_reference import decode_fp32, open_pinned_gguf
    from nemotron_vlm_gguf_ancestry import source_name

    config, standalone = reference_config(checkpoint)
    routed = not standalone and config.text_config.model_type == "mistral4"
    # A decoder-only conversion of a multimodal release has no vision
    # parameters. Bind its entire causal LM strictly, including all experts.
    decoder_only = routed and not any("mmproj" in f for f in files)
    text_root = "model." if decoder_only else "model.language_model."
    from transformers.initialization import no_init_weights
    with no_init_weights():
        if decoder_only:
            config.text_config._attn_implementation = "eager"
            model = transformers.Mistral4ForCausalLM(config.text_config)
        else:
            cls = model_class(config)
            model = cls(config)
    weights = {}
    raw, experts, metadata_reader = {}, {}, None
    for filename, digest in files.items():
        vision = "mmproj" in filename
        reader = open_pinned_gguf(directory / filename, digest)
        if routed and not vision:
            if metadata_reader is None:
                metadata_reader = reader
            for tensor in reader.tensors:
                if tensor.name in raw or tensor.name in experts:
                    raise ValueError(f"duplicate tensor {tensor.name}")
                if stream and tensor.name.endswith("_exps.weight"):
                    experts[tensor.name] = tensor
                else:
                    raw[tensor.name] = torch.from_numpy(decode_fp32(tensor))
            continue
        for tensor in reader.tensors:
            if tensor.name == "v.token_embd.img_break":
                continue  # redundant marker vector, looked up in token_embd
            if vision and tensor.name in {"mm.1.bias", "mm.2.bias"}:
                source = source_name(tensor.name.replace(".bias", ".weight"), True).replace(".weight", ".bias")
            else:
                source = source_name(tensor.name, vision)
            root = "model." if vision or standalone else "model.language_model."
            key = source.replace("encoder.", root).replace("diffusion_head.", "lm_head.")
            if key in weights:
                raise ValueError(f"duplicate parameter {key}")

            def decode(tensor=tensor, key=key, vision=vision):
                value = torch.from_numpy(decode_fp32(tensor))
                if key.endswith(("q_proj.weight", "k_proj.weight")):
                    width = (config if standalone else config.vision_config if vision else config.text_config).head_dim
                    value = value.reshape(-1, width//2, 2, value.shape[-1]).transpose(1, 2).reshape_as(value)
                return value

            if stream and tensor.name.startswith("blk.") and len(tensor.shape) == 2:
                weights[key] = streamed_weight(model, key, decode)
            else:
                weights[key] = decode()
    if routed:
        weights.update(routed_gguf_text(metadata_reader, raw, text_root))
    if not standalone and config.text_config.tie_word_embeddings and "lm_head.weight" not in weights:
        weights["lm_head.weight"] = weights[text_root + "embed_tokens.weight"]
    if experts:
        from generated_checkpoints.mistral3_weights import load_streamed

        load_streamed(model, weights, streamed_gguf_experts(experts, text_root))
    else:
        model.load_state_dict(weights, assign=True, strict=True)
    # Nonpersistent rotary buffers must be initialized on CPU.
    for module in model.modules():
        if hasattr(module, "inv_freq") and module.inv_freq.is_meta:
            raise ValueError("uninitialized rotary tables")
    return model


def native_name(key, *, routed=False):
    """Map a Transformers parameter to its publisher-native spelling."""
    names = {
        "embed_tokens.weight": "tok_embeddings.weight",
        "norm.weight": "norm.weight",
        "lm_head.weight": "output.weight",
        "multi_modal_projector.norm.weight": "pre_mm_projector_norm.weight",
        "multi_modal_projector.linear_1.bias": "vision_language_adapter.w_in.bias",
        "multi_modal_projector.linear_2.bias": "vision_language_adapter.w_out.bias",
        "multi_modal_projector.linear_1.weight": "vision_language_adapter.w_in.weight",
        "multi_modal_projector.linear_2.weight": "vision_language_adapter.w_out.weight",
        "multi_modal_projector.patch_merger.merging_layer.weight": "patch_merger.merging_layer.weight",
    }
    fields = {
        "q_proj": "wq", "k_proj": "wk", "v_proj": "wv", "o_proj": "wo",
        "gate_proj": "w1", "down_proj": "w2", "up_proj": "w3",
        "self_attn": "attention", "mlp": "feed_forward",
        "input_layernorm": "attention_norm", "post_attention_layernorm": "ffn_norm",
        "activation_scale": "qscale_act", "weight_scale_inv": "qscale_weight",
        "vision_tower": "vision_encoder",
    }
    path = key.removeprefix("model.").removeprefix("language_model.").removeprefix("model.")
    if routed:
        fields.update(q_a_proj="wq_a", q_b_proj="wq_b", kv_a_proj_with_mqa="wkv_a_with_mqa",
                      kv_b_proj="wkv_b", q_a_layernorm="q_a_norm", kv_a_layernorm="kv_a_norm")
        for group in ("shared_experts", "gate"):
            path = path.replace(f".mlp.{group}.", f".{group}.")
    return names.get(path, ".".join(fields.get(part, part) for part in path.split(".")))


def native_views(config, key, value):
    """Expose native projection views of a Transformers weight or calibration tensor."""
    text = config.get("text_config", config)
    if ".mlp.experts." in key:
        prefix, bank = key.split(".mlp.experts.")
        root = prefix.removeprefix("language_model.model.") + ".experts"
        suffix = "weight"
        for ending, field in [("_activation_scale", "qscale_act"), ("_scale_inv", "qscale_weight")]:
            if bank.endswith(ending):
                bank, suffix = bank.removesuffix(ending), field
                break
        parts = {"gate_up_proj": ("w1", "w3"), "down_proj": ("w2",)}[bank]
        if value.shape[0] != text["n_routed_experts"]:
            raise ValueError(f"{key} has an unexpected number of experts")
        for i, expert in enumerate(value):
            views = expert.chunk(len(parts), 0) if suffix == "weight" else [expert.reshape(())] * len(parts)
            for name, view in zip(parts, views, strict=True):
                yield f"{root}.{i}.{name}.{suffix}", view
        return
    name = native_name(key, routed=text["model_type"] == "mistral4")
    if key.endswith(("q_proj.weight", "k_proj.weight")):
        block = config["vision_config"] if name.startswith("vision_encoder.") else text
        head = block.get("head_dim") or block["hidden_size"] // block["num_attention_heads"]
        value = value.reshape(-1, 2, head // 2, value.shape[-1]).transpose(1, 2).reshape_as(value)
    yield name, value


def verify_native(checkpoint, directory):
    """Verify every executed native tensor against the corresponding HF publication."""
    from safetensors.torch import load_file

    def tensors(path, stem):
        index = path / f"{stem}.safetensors.index.json"
        locations = json.loads(index.read_text())["weight_map"] if index.exists() else None
        values = {}
        for file in sorted(set(locations.values())) if locations else [f"{stem}.safetensors"]:
            for name, value in load_file(path / file).items():
                if name in values or (locations and locations.get(name) != file):
                    raise ValueError(f"invalid index for {name}")
                values[name] = value
        if locations and values.keys() != locations.keys():
            raise ValueError("incomplete shard index")
        return values

    config = json.loads((checkpoint / "config.json").read_text())
    text = config.get("text_config", config)
    native = tensors(directory, "consolidated")
    hf = tensors(checkpoint, "model")
    for key, tensor in hf.items():
        for source, target in native_views(config, key, tensor):
            value = native.pop(source)
            if value.shape != target.shape or value.dtype != target.dtype or not torch.equal(
                value.flatten().view(torch.uint8), target.contiguous().flatten().view(torch.uint8)
            ):
                raise ValueError(f"{source} differs from {key}")
    calibration = {
        f"layers.{i}.attention.{field}_fake_quantizer.qscale_act"
        for i in range(text["num_hidden_layers"]) for field in "qkv"
    }
    if native and ("quantization_config" not in config or native.keys() != calibration):
        raise ValueError("unexpected native calibration set")
    print("Matched", len(hf), "parameters and scales")


def compare_rows(name, actual, ref, vocab_size):
    def rows(trace):
        return torch.cat([trace["prefill.logits"], trace["decode.logits"]]).double()
    a, b = rows(actual), rows(ref)
    if a.shape != b.shape or a.shape != (4, vocab_size) or not torch.isfinite(torch.stack([a, b])).all():
        raise ValueError("invalid logit rows")
    diff = a - b
    rel = diff.norm(dim=-1) / b.norm(dim=-1)
    cosine = torch.nn.functional.cosine_similarity(a, b)
    overlap = [len(set(i) & set(j)) for i, j in zip(a.topk(5).indices.tolist(), b.topk(5).indices.tolist())]
    greedy = actual["output.greedy_token_ids"].long()
    expected = ref["output.greedy_token_ids"]
    if not torch.equal(greedy, a.argmax(-1)) or not torch.equal(expected, b.argmax(-1)):
        raise ValueError("inconsistent greedy token IDs")
    ok = (rel.max() <= 0.02 and cosine.min() >= 0.999 and min(overlap) >= 4
          and torch.equal(greedy, expected))
    print(name, "PASS" if ok else "FAIL", "max absolute", diff.abs().max().item(),
          "max relative L2", rel.max().item(), "min cosine", cosine.min().item(),
          "overlap", overlap, "IDs", greedy.tolist(), "reference", expected.tolist())
    return bool(ok)


def compare(directory, probe, cases, vocab_size=131072):
    """Report each full-vocabulary row using the shared default logit criteria."""
    from safetensors.torch import load_file

    passed = True
    for name in cases:
        ref = load_file(directory / f"{name}-reference.safetensors")
        actual = load_file(probe / ("textgpu.safetensors" if name == "text" else "image-actual.safetensors"))
        ids = [1, 3, 1212, 4242, 4]
        if name == "images":
            ids = json.loads((directory / "images.json").read_text())["token_ids"]
        if actual["input.token_ids"].tolist() != ids or actual["output.fed_token_ids"].tolist() != [1024, 4321, 1234]:
            raise ValueError(f"{name} probe and reference token paths disagree")
        passed &= compare_rows(name, actual, ref, vocab_size)
    return passed


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--stream-fp8", action="store_true", help="widen one static FP8 projection at a time")
    parser.add_argument("--stream-packed", action="store_true", help="decode selected native or GGUF experts, or one dense GGUF or MLX projection at a time")
    parser.add_argument("--compare", type=Path, help="directory containing both checkpoint_probe runs")
    parser.add_argument("--native", type=Path, help="verify the equivalent native export")
    args = parser.parse_args()
    native = not (args.checkpoint / "config.json").exists()
    metadata = json.loads((args.checkpoint / ("params.json" if native else "config.json")).read_text())
    language_only = not native and metadata.get("vision_config") is None
    if args.gguf:
        files = gguf_files(args.gguf)
        language_only = not any("mmproj" in f for f in files)
    cases = ("text",) if language_only else ("text", "images")
    if args.native:
        verify_native(args.checkpoint, args.native)
    vocab = metadata.get("text_config", metadata).get("vocab_size", 131072)
    if args.compare:
        raise SystemExit(0 if compare(args.output, args.compare, cases, vocab) else 1)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    quant = metadata.get("quantization_config") or {}
    if args.stream_fp8 and (args.gguf or quant.get("quant_method") != "fp8" or quant.get("dequantize")):
        parser.error("--stream-fp8 requires a static FP8 checkpoint")
    if args.stream_packed and not (args.gguf or native or "quantization" in metadata):
        parser.error("--stream-packed requires GGUF, native or affine MLX weights")
    if args.gguf:
        model = converted_model(args.checkpoint, args.gguf, files, stream=args.stream_packed)
    elif native:
        model = native_checkpoint(args.checkpoint, metadata, stream=args.stream_packed)
    elif "quantization_config" in metadata or "quantization" in metadata:
        model = encoded_model(args.checkpoint, language_only=language_only, stream=args.stream_fp8 or args.stream_packed)
    else:
        model = dense_model(args.checkpoint)
    model.eval()
    for name in cases:
        original = model.config.model_type == "llava"
        geometry = dict(patch=16, merge=1, line=14 if vocab == 32768 else 12) if original else {}
        ids, forced, kwargs = inputs(args.output, name == "images", **geometry)
        rows = run_sequence(torch, model, torch.device("cpu"), ids, forced, True,
                            prefill_kwargs=kwargs, require_cache_length=True)
        save_file({"prefill.logits": rows.prefill_logits, "decode.logits": rows.decode_logits,
                   "output.greedy_token_ids": torch.tensor(rows.greedy_token_ids)},
                  args.output / f"{name}-reference.safetensors")
        print(name, rows.greedy_token_ids)


if __name__ == "__main__":
    main()
