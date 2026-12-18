"""DiffusionGemma fixed-canvas and feedback passes with retained publisher state."""

import publisher_weights as bindings
import torch
from transformers import DiffusionGemmaConfig, DiffusionGemmaForBlockDiffusion


def reference(path, prompt, canvas, read_safe, read_gguf, unpack, media):
    if path.is_file():
        import gguf_text

        reader, tensors = read_gguf(path)
        # The decoder and encoder share all text weights except layer scalars.
        extra = {}
        for key in list(tensors):
            if key.endswith(".enc_layer_output_scale.weight"):
                extra[f"model.encoder.language_model.layers.{key.split('.')[1]}.layer_scalar"] = tensors.pop(
                    key
                )
            elif key.startswith("self_cond_"):
                stem = key.removeprefix("self_cond_").removesuffix(".weight")
                extra[
                    "model.decoder.self_conditioning."
                    + stem
                    + ("" if stem == "pre_norm" else "_proj")
                    + ".weight"
                ] = tensors.pop(key)
        text, decoded = gguf_text.translate(reader, tensors, "gemma4")
        text["model_type"] = "diffusion_gemma_text"
        if reader.fields["diffusion.canvas_length"].contents() != len(canvas):
            raise ValueError("GGUF diffusion canvas length mismatch")
        cfg = {
            "text_config": text,
            "tie_word_embeddings": text["tie_word_embeddings"],
            "canvas_length": len(canvas),
            "vision_config": {
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "head_dim": 8,
            },
        }
        state = {k.replace("model.", "model.decoder."): v for k, v in decoded.items()}
        state.update(extra)
    else:
        cfg, state = read_safe(path)
        if (path / "optiq_metadata.json").is_file():
            from safetensors.torch import load_file

            for alias, value in load_file(path / "optiq/optiq_vision.safetensors").items():
                name = "model." + alias
                if not alias.startswith(("encoder.vision_tower.", "encoder.embed_vision.")) or name in state:
                    raise ValueError(f"invalid diffusion vision sidecar tensor {alias}")
                state[name] = value
        quant = cfg.pop("quantization", None) or cfg.pop("quantization_config", None)
        if quant:
            unpack(state, quant, "diffusion_gemma_text")
        for key in list(state):
            if key.endswith((".experts.gate_up_proj.weight", ".experts.down_proj.weight")):
                state[key.removesuffix(".weight")] = state.pop(key)
    config = DiffusionGemmaConfig(**cfg)
    model = DiffusionGemmaForBlockDiffusion._from_config(
        config, attn_implementation="eager", experts_implementation="eager", dtype=torch.float32
    )
    if config.canvas_length != len(canvas):
        raise ValueError("diffusion canvas length mismatch")
    # Text-only GGUF has no image encoder.
    if path.is_file():
        model.model.encoder.vision_tower = None
        model.model.encoder.embed_vision = None
    # Resolve only aliases actually declared by the publisher model. Encoder
    # layer scalars, for example, have their own storage and must be present.
    aliases = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        aliases.setdefault(id(parameter), []).append(name)
    for group in aliases.values():
        stored = [state[name] for name in group if name in state]
        if stored:
            if any(not torch.equal(value, stored[0]) for value in stored[1:]):
                raise ValueError(f"conflicting diffusion parameters for {group}")
            for name in group:
                state[name] = stored[0]
    bindings.load(model, state)
    model.float().eval()
    kwargs = {}
    if media:
        from image_reference import inputs

        kwargs = inputs(model, "gemma4", prompt, "image", media, path)
    encoded = model.model.encoder(input_ids=torch.tensor([prompt]), use_cache=True, **kwargs)
    if encoded.past_key_values is None:
        raise ValueError("encoder returned no retained state")
    tokens = torch.tensor([canvas])
    result = model(past_key_values=encoded.past_key_values, decoder_input_ids=tokens)
    # Pinned positions admit exactly one token. The second pass uses that
    # independently specified distribution as the conditioning input.
    prior = torch.full_like(result.logits, -torch.inf).scatter_(-1, tokens[..., None], 0.0)
    conditioned = model(
        past_key_values=encoded.past_key_values, decoder_input_ids=tokens, self_conditioning_logits=prior
    )
    return torch.cat([result.logits[0], conditioned.logits[0]]).tolist()
