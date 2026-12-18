"""LFM3 speech, LiquidCodec and Omni vision using Liquid's released modules."""

import json
from types import SimpleNamespace

import publisher_sources
import publisher_weights as bindings
import torch
from safetensors.torch import load_file


def loaded(module, state):
    module.float().eval()
    bindings.load(module, state)
    return module


def outputs(*values):
    rows = []
    for value in values:
        value = value.flatten()
        if not value.isfinite().all() or value.max() == value.min():
            raise ValueError("nonfinite or constant Liquid component output")
        rows.append(value.tolist())
    return rows


def block(name, value, *, encoder=False):
    _, layer, field, suffix = name.split(".")
    mapping = {
        "ln1": "operator_norm",
        "ln2": "ffn_norm",
        "ffn_gate": "feed_forward.w1",
        "ffn_down": "feed_forward.w2",
        "ffn_up": "feed_forward.w3",
        "attn_q": "self_attn.q_proj",
        "attn_k": "self_attn.k_proj",
        "attn_v": "self_attn.v_proj",
        "attn_out": "self_attn.out_proj" if encoder else "self_attn.o_proj",
        "attn_q_norm": "self_attn.q_layernorm" if encoder else "self_attn.q_norm",
        "attn_k_norm": "self_attn.k_layernorm" if encoder else "self_attn.k_norm",
        "attn_gate": "self_attn.gate_proj",
        "attn_post_norm": "post_operator_norm",
        "ffn_post_norm": "post_ffn_norm",
        "conv_dw": "conv.conv",
        "conv_pw1": "conv.in_proj",
        "conv_pw2": "conv.out_proj",
    }
    if field == "conv_dw":
        value = value.unsqueeze(1)
    return f"layers.{layer}.{mapping[field]}.{suffix}", value


def speech(lib, config, weights, request):
    encoder, projector = {}, {}
    for key, value in weights.items():
        if key.startswith("encoder."):
            encoder[key.removeprefix("encoder.").replace("lfm.lfm.", "lfm.")] = value
        elif key.startswith(("mm.a.mlp.", "mlp.model.")):
            index, field = key.split(".")[-2:]
            name = {"0": "layer_norm", "1": "linear_1", "3": "linear_2"}[index]
            projector[f"{name}.{field}"] = value
        elif key.startswith("a.conv1d."):
            _, _, index, suffix = key.split(".")
            name = {"0": "conv_in", "2": "conv_mid", "3": "lin_mid", "5": "conv_end", "6": "lin_end"}[index]
            encoder[f"downsample.{name}.{suffix}"] = value.flatten() if suffix == "bias" else value
        elif key.startswith("a.pre_encode.out."):
            suffix = key.split(".")[-1]
            encoder["downsample.lin_out." + suffix] = value.unsqueeze(-1) if suffix == "weight" else value
        elif key == "a.post_ln.weight":
            encoder["lfm.embedding_norm.weight"] = value
        elif key.startswith("a.blk."):
            name, value = block(key[2:], value, encoder=True)
            encoder["lfm." + name] = value
        else:
            raise ValueError(key)
    features = request["media"].speech()
    model = loaded(lib.Lfm3AudioEncoder(config.audio_encoder_config), encoder)
    hidden, lengths = model(features, torch.tensor([features.shape[-1]]))
    if lengths.item() != hidden.shape[1]:
        raise ValueError("padded speech frames")
    return outputs(hidden, loaded(lib.Lfm3AudioProjector(config), projector)(hidden))


def depth(lib, config, weights, request):
    state = {}
    for key, value in weights.items():
        if not key.startswith("a.gen.code."):
            state[key.removeprefix("depthformer.")] = value
            continue
        name = key.removeprefix("a.gen.code.")
        if name.startswith("blk."):
            dst, value = block(name, value)
            state["model." + dst] = value
        elif name in ("embd.weight", "head_norm.weight"):
            field = "embedding" if name == "embd.weight" else "embedding_norm"
            for book, row in enumerate(value):
                state[f"depth_embeddings.{book}.{field}.weight"] = row
        else:
            field = {
                "mask_embd": "mask_embedding",
                "proj_in.bias": "depth_linear.bias",
                "proj_in.weight": "depth_linear.weight",
                "output_norm.weight": "model.embedding_norm.weight",
            }[name]
            state[field] = value
    model = loaded(lib.Lfm3AudioDepthDecoder(config), state)
    hidden = torch.tensor([request["hidden"]])
    forced = torch.tensor([request["codes"]])
    codes = torch.zeros_like(forced)
    masked = torch.ones_like(codes, dtype=torch.bool)
    rows = []
    for i in range(0, config.num_codebooks, 4):
        rows.extend(outputs(*model(hidden, codes, masked)[0]))
        slots = request["order"][i : i + 4]
        codes[:, slots] = forced[:, slots]
        masked[:, slots] = False
    return rows


def decoder_weights(model, weights):
    # The GGUF publishes only synthesis.
    for field in ("frontend", "encoder", "to_quantizer"):
        model.register_module(field, None)
    model.quantizer.register_module("project_in", None)
    state = {"decoder.istft.window": torch.hann_window(model.config.stft_win_length)}
    for key, value in weights.items():
        name = key.removeprefix("a.gen.wav.")
        if name.startswith("tfm.blk."):
            dst, value = block(name[4:], value)
            state["decoder.lfm." + dst] = value
        else:
            op, suffix = name.rsplit(".", 1)
            dst = {
                "quant.first.out_proj": "quantizer.project_out",
                "tfm.in_proj": "from_quantizer",
                "tfm.out_proj": "decoder.lin",
                "tfm.output_norm": "decoder.lfm.embedding_norm",
            }[op]
            state[dst + "." + suffix] = value
    return state


def verify_codebook(model, codebook):
    # The converter materializes the publisher's FSQ codebook. Capture the
    # decoded latents at the input of the already-bound output projection.
    captured = []
    ids = torch.arange(model.config.codebook_size)[None, None].expand(1, model.config.n_q, -1)
    with model.quantizer.project_out.register_forward_pre_hook(lambda module, args: captured.append(args[0])):
        model.quantizer.decode(ids)
    (latents,) = captured
    expected = latents.view(model.config.codebook_size, model.config.n_q, -1)
    if not torch.equal(expected, codebook[:, None, :].expand_as(expected)):
        raise ValueError("LiquidCodec codebook disagrees with publisher FSQ")


def codec(lib, directory, request, weights):
    path = directory / "audio_tokenizer"
    config = lib.LiquidCodecConfig(**json.loads((path / "config.json").read_text()))
    config._attn_implementation = "eager"
    if request["input"] == "codec-encode" and publisher_sources.LINUX_X86_64:
        import pytorch_spectral

        with pytorch_spectral.analysis(config.stft_n_fft):
            return run_codec(lib, config, path, request, weights)
    return run_codec(lib, config, path, request, weights)


def run_codec(lib, config, path, request, weights):
    model = lib.LiquidCodecModel(config).float().eval()
    if weights is None:
        loaded(model, load_file(path / "model.safetensors"))
    else:
        if request["input"] == "codec-encode":
            raise ValueError("the LiquidCodec GGUF companion contains only the decoder")
        codebook = weights.pop("a.gen.wav.quant.first.codebook.weight")
        loaded(model, decoder_weights(model, weights))
        verify_codebook(model, codebook)
    if request["input"] == "codec-encode":
        values = []
        hook = model.to_quantizer.register_forward_hook(lambda module, args, output: values.append(output.mT))
        codes = model.encode(torch.tensor([request["pcm"]])).audio_codes
        hook.remove()
        return outputs(values[0], codes, model.decode(codes).audio_values)
    return outputs(model.decode(torch.tensor([request["codes"]])).audio_values)


def vision(config, tensors, request, path):
    from gguf_image import lfm3_vision
    from transformers.models.lfm3_vl import modeling_lfm3_vl as vl

    cfg = vl.Lfm3VlConfig(
        **{
            key: config[key]
            for key in (
                "vision_config",
                "text_config",
                "projector_hidden_size",
                "projector_bias",
                "projector_hidden_act",
            )
        }
    )
    cfg.vision_config._attn_implementation = "eager"
    state = lfm3_vision(tensors)

    def component(prefix):
        return {key.removeprefix(prefix): val for key, val in state.items() if key.startswith(prefix)}

    tower = loaded(vl.Lfm3VlVisionModel(cfg.vision_config), component("model.vision_tower."))
    projector = loaded(vl.Lfm3VlMultiModalProjector(cfg), component("model.multi_modal_projector."))
    if request["input"].startswith("omni-"):
        modality = request["input"].split("-")[1]
        data = request["media"].visual("lfm3_audio", cfg, path)
        pixels = data["pixel_values_videos" if modality == "video" else "pixel_values"]
        grid = data[modality + "_grid_thw"]
    else:
        pixels = torch.tensor(request["pixels"]).reshape(-1, 1536)
        grid = torch.tensor(request["grid"])
    hidden = tower(pixels, grid).last_hidden_state
    return outputs(hidden, projector(hidden))


def reference(path, request, read_gguf):
    kind = request["input"]
    directory = path.parent if path.is_file() else path
    config = json.loads((directory / "config.json").read_text())
    if kind.startswith(("vision-", "omni-")):
        _, tensors = read_gguf(path, lambda k: k.startswith(("v.", "mm.")) and not k.startswith("mm.a."))
        return vision(config, tensors, request, path)
    package = publisher_sources.package("liquid", publisher_sources.LIQUID)
    if kind.startswith("codec"):
        weights = read_gguf(path, lambda k: k.startswith("a.gen.wav."))[1] if path.is_file() else None
        return codec(package.modeling_liquid_codec, directory, request, weights)
    lib = package.modeling_lfm3_audio
    config.pop("model_type")
    text = config["text_config"] if "text_config" in config else config["lfm"]
    text.setdefault("vocab_size", 128000)
    text["pad_token_id"] = None
    cfg = lib.Lfm3AudioConfig(**config)
    for sub in (cfg, cfg.text_config, cfg.audio_encoder_config.text_config, cfg.depth_config):
        sub._attn_implementation = "eager"

    def include(key):
        if kind == "speech":
            return key.startswith(("a.", "mm.a.", "encoder.", "mlp.")) and not key.startswith("a.gen.")
        if kind == "feedback":
            return key in ("a.gen.code.out_embd.weight", "codebook_embedding.weight")
        if kind == "depth":
            return (
                key.startswith(("a.gen.code.", "depth", "mask_embedding"))
                and key != "a.gen.code.out_embd.weight"
            )
        raise ValueError(kind)

    if path.is_file():
        _, weights = read_gguf(path, include)
    else:
        weights = {k: v.float() for k, v in load_file(path / "model.safetensors").items() if include(k)}
    if kind == "speech":
        return speech(lib, cfg, weights, request)
    if kind == "depth":
        return depth(lib, cfg, weights, request)
    (table,) = weights.values()
    embedding = bindings.embedding(table).eval()
    owner = SimpleNamespace(config=cfg, codebook_embedding=embedding)
    return outputs(lib.Lfm3AudioModel.get_audio_out_embeds(owner, torch.tensor(request["codes"])))
