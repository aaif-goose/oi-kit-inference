"""First teacher-forced Gemma and DFlash assistant blocks with publisher target state."""

import publisher_weights as bindings
import torch
from publisher_sources import MissingReference


def reference(
    family, path, assistant, prompt, tokens, load, construct, read_safe, read_gguf, convert, capacity
):
    if assistant.is_file():
        reader, tensors = read_gguf(assistant)
        if reader.fields["general.architecture"].contents() == "dflash":
            return dflash(load(path, family), family, reader, tensors, prompt, tokens, capacity)
        cfg, state = gguf(reader, tensors)
    else:
        cfg, state = read_safe(assistant)
        if family == "muse_glimmer" and cfg.get("architectures") == ["DFlash2DraftModel"]:
            return glimmer_dflash2(load(path, family), cfg, state, prompt, tokens, capacity)
        if cfg["model_type"] not in ("gemma4_assistant", "gemma4_unified_assistant"):
            raise MissingReference(f"no FP32 adapter for {cfg['model_type']}")
        text = cfg["text_config"]
        text.setdefault("hidden_size_per_layer_input", 0)
        text.setdefault("vocab_size_per_layer_input", 0)
        quant = cfg.pop("quantization_config", None)
        quant = cfg.pop("quantization", quant)
        state = convert(state, text, quant)
    if "lm_head.weight" in state:
        cfg["tie_word_embeddings"] = cfg["text_config"]["tie_word_embeddings"] = False
    model = construct(cfg)
    if "lm_head.weight" not in state:
        if model.lm_head.weight is not model.model.embed_tokens.weight:
            raise ValueError("untied Gemma assistant has no output weight")
        state["lm_head.weight"] = state["model.embed_tokens.weight"]
    bindings.load(model, state)
    model.float().eval()
    target = load(path, "gemma4")
    context = target(
        input_ids=torch.tensor([prompt]),
        use_cache=True,
        output_hidden_states=True,
        return_shared_kv_states=True,
    )
    from transformers import GenerationConfig
    from transformers.generation.candidate_generator import SinglePositionMultiTokenCandidateGenerator

    # The publisher owns the draft loop, target taps, positions and shared KV
    # state. Feed the verified anchor and then the native proposal prefix to
    # its target embedding lookup, without feeding any native logits.
    count = len(tokens) - 1
    if not 0 < count <= capacity:
        raise ValueError("invalid teacher-forced Gemma draft length")
    forced = iter(tokens[:-1])

    def embed(_suggestion):
        return target.get_input_embeddings()(torch.tensor([[next(forced)]]))

    generator = SinglePositionMultiTokenCandidateGenerator(
        model, embed, GenerationConfig(max_length=len(prompt) + count + 2, do_sample=False)
    )
    generator.num_assistant_tokens = count
    _, logits = generator.get_candidates(
        torch.tensor([prompt + tokens[:1]]),
        model_kwargs={},
        model_outputs=context,
        is_first_iteration=False,
        n_last_matches=0,
    )
    if next(forced, None) is not None or logits is None or logits.shape[1] != count:
        raise ValueError("incomplete Gemma assistant predictions")
    return logits[0].tolist()


def gguf(reader, tensors):
    from gguf_text import translate

    if reader.fields["general.architecture"].contents() != "gemma4-assistant":
        raise ValueError("unsupported GGUF assistant architecture")
    prefix = "mtp." if "mtp.pre_projection.weight" in tensors else "nextn."
    extra = {name: tensors.pop(prefix + name) for name in ("pre_projection.weight", "post_projection.weight")}
    ordered = prefix + "centroids.weight" in tensors
    if ordered:
        extra["masked_embedding.centroids.weight"] = tensors.pop(prefix + "centroids.weight")
        extra["masked_embedding.token_ordering"] = tensors.pop(prefix + "token_ordering.weight").long()
    text, state = translate(reader, tensors, "gemma4")
    text.update(
        vocab_size_per_layer_input=0,
        attention_k_eq_v=text["num_global_key_value_heads"] != text["num_key_value_heads"],
    )
    state.update(extra)
    return {
        "model_type": "gemma4_assistant",
        "backbone_hidden_size": reader.fields["gemma4-assistant.embedding_length_out"].contents(),
        "block_size": reader.fields["gemma4-assistant.nextn_predict_layers"].contents() + 1,
        "use_ordered_embeddings": ordered,
        "tie_word_embeddings": True,
        "text_config": text,
    }, state


def dflash(target, family, reader, tensors, prompt, tokens, capacity, *, inputs=None):
    from transformers import (
        GenerationConfig,
        MuseGlimmerAssistantConfig,
        MuseGlimmerAssistantModel,
    )
    from transformers.generation.candidate_generator import (
        DFlashTokenCandidateGenerator,
    )

    meta = {
        k.removeprefix("dflash."): v.contents() for k, v in reader.fields.items() if k.startswith("dflash.")
    }
    taps = [index - 1 for index in meta["target_layers"]]
    if min(taps) < 0:
        raise ValueError("GGUF target layers must be one-based")
    settings = dict(
        hidden_size=meta["embedding_length"],
        intermediate_size=meta["feed_forward_length"],
        num_hidden_layers=meta["block_count"],
        num_attention_heads=meta["attention.head_count"],
        num_key_value_heads=meta["attention.head_count_kv"],
        head_dim=meta["attention.key_length"],
        rms_norm_eps=meta["attention.layer_norm_rms_epsilon"],
        sliding_window=meta["attention.sliding_window"],
        max_position_embeddings=meta["context_length"],
        target_layer_ids=taps,
        mask_token_id=reader.fields["tokenizer.ggml.mask_token_id"].contents(),
        block_size=meta["block_size"],
        rope_parameters={"rope_type": "default", "rope_theta": meta["rope.freq_base"]},
    )
    selector = "selector_rank" in meta
    glimmer = family == "muse_glimmer" and not selector
    if glimmer:
        # The generated request can use a shorter window than the maximum
        # in the artifact. Include the anchor in the publisher's block size.
        if len(tokens) - 1 > capacity or capacity >= settings["block_size"]:
            raise ValueError("invalid Glimmer DFlash window")
        settings["block_size"] = capacity + 1
        text = target.config.get_text_config()
        config = MuseGlimmerAssistantConfig(
            **settings,
            bos_token_id=text.bos_token_id,
            eos_token_id=text.eos_token_id,
            pad_token_id=text.pad_token_id,
            layer_types=[
                "sliding_attention" if flag else "full_attention"
                for flag in meta["attention.sliding_window_pattern"]
            ],
        )
        config._attn_implementation = "eager"
        model = MuseGlimmerAssistantModel(config)
    else:
        library, model = zlab(target, family, meta, settings, selector)
        config = model.config
    state = {
        "encoder.fc.weight": tensors.pop("fc.weight"),
        "encoder.output_norm_enc.weight": tensors.pop("enc.output_norm.weight"),
        "norm.weight": tensors.pop("output_norm.weight"),
    }
    mapping = {
        "attn_norm": "input_layernorm",
        "ffn_norm": "post_attention_layernorm",
        "attn_output": "self_attn.o_proj",
        "attn_q_norm": "self_attn.q_norm",
        "attn_k_norm": "self_attn.k_norm",
        **{"attn_" + k: "self_attn." + k + "_proj" for k in "qkv"},
        **{"ffn_" + k: "mlp." + k + "_proj" for k in ("gate", "up", "down")},
    }
    if not glimmer:
        state["fc.weight"] = state.pop("encoder.fc.weight")
        state["hidden_norm.weight"] = state.pop("encoder.output_norm_enc.weight")
    if selector:
        for src, dst in (
            ("hidden", "hidden_projection"),
            ("predecessor", "predecessor_codebook"),
            ("successor", "successor_codebook"),
        ):
            state[f"candidate_selector.{dst}.weight"] = tensors.pop(f"selector_{src}.weight")
    for i in range(config.num_hidden_layers):
        if selector:
            for src, dst in (("attn", "attention"), ("ffn", "mlp")):
                layer = f"layers.{i}.{dst}_conv."
                source = f"blk.{i}.{src}_conv_"
                state[layer + "base_kernel"] = tensors.pop(source + "base")
                state[layer + "kernel_projection.weight"] = tensors.pop(source + "proj.weight")
        for src, dst in mapping.items():
            state[f"layers.{i}.{dst}.weight"] = tensors.pop(f"blk.{i}.{src}.weight")
    if tensors:
        raise ValueError(f"unmapped DFlash weights: {list(tensors)}")
    bindings.load(model, state)
    model.float().eval()
    masks = min(config.block_size - 1, capacity)
    ids = torch.tensor([[tokens[0]] + [config.mask_token_id] * masks])
    if not glimmer:
        return zlab_rows(target, family, library, model, taps, prompt, tokens, ids, selector, inputs)
    context = target.model.language_model(input_ids=torch.tensor([prompt]), output_hidden_states=True)
    generator = DFlashTokenCandidateGenerator(
        model,
        target.get_input_embeddings(),
        target.get_output_embeddings(),
        GenerationConfig(max_length=config.max_position_embeddings, do_sample=False),
    )
    accepted = torch.tensor([prompt + tokens[:1]])
    _, scores = generator.get_candidates(
        accepted,
        {"position_ids": torch.arange(accepted.shape[-1])[None], "attention_mask": torch.ones_like(accepted)},
        context,
        is_first_iteration=False,
        n_last_matches=0,
    )
    return scores[0, : len(tokens) - 1].tolist()


def glimmer_dflash2(target, cfg, state, prompt, tokens, capacity):
    if quant := cfg.get("quantization_config"):
        import glimmer_packed

        glimmer_packed.unpack(state, quant)
    for table in ("predecessor_codebook", "successor_codebook"):
        key = f"candidate_selector.{table}"
        state[key + ".weight"] = state.pop(key)
    draft = cfg["dflash_config"]
    settings = {key: cfg[key] for key in (
        "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
        "num_key_value_heads", "head_dim", "rms_norm_eps", "sliding_window",
        "max_position_embeddings", "rope_parameters",
    )}
    settings.update({key: draft[key] for key in ("target_layer_ids", "mask_token_id", "block_size")})
    meta = {
        **draft,
        "attention.causal": cfg["is_causal"],
        "attention.sliding_window_pattern": [kind == "sliding_attention" for kind in cfg["layer_types"]],
    }
    library, model = zlab(target, "muse_glimmer", meta, settings, True)
    bindings.load(model, state)
    model.float().eval()
    masks = min(draft["block_size"] - 1, capacity)
    ids = torch.tensor([[tokens[0]] + [draft["mask_token_id"]] * masks])
    return zlab_rows(target, "muse_glimmer", library, model, draft["target_layer_ids"], prompt, tokens, ids, True, None)


def zlab_rows(target, family, library, model, taps, prompt, tokens, ids, selector, inputs):
    config = model.config
    context = target(
        input_ids=torch.tensor([prompt]),
        output_hidden_states=True,
        **({"tie_last_hidden_states": False} if family == "qwen4_exp" else {}),
        **(inputs or {}),
    )
    states = context.hidden_states
    if family == "qwen4_exp":
        # The publisher's Qwen3.8 capture patch specifies completed layers averaged over HC streams.
        from publisher_sources import verified
        verified("qwen38-dflash2-capture.patch")
        states = [
            x.unflatten(-1, (target.config.get_text_config().hc_count, config.hidden_size)).mean(-2)
            for x in states
        ]
    hidden = model(
        target_hidden=library.extract_context_feature(states, taps),
        noise_embedding=library._raw_input_embeddings(target, ids),
        position_ids=torch.arange(len(prompt) + ids.shape[1])[None],
    )[:, 1 : len(tokens)]
    if selector:
        return selected_rows(model, hidden, target.lm_head, tokens)
    return model.compute_logits(hidden, target.lm_head)[0].tolist()


def zlab(target, family, meta, settings, selector):
    from publisher_sources import module
    from transformers.models.qwen3.modeling_qwen3 import (
        Qwen3Config,
        eager_attention_forward,
    )

    if (family, selector) not in {("qwen4_exp", True), ("gemma4", False), ("muse_glimmer", True)}:
        raise ValueError(f"unrecognized DFlash target {family}")
    library = module("dflash.py")

    # The upstream attention module explicitly requests the SDPA dispatch
    # entry. Bind that entry locally to Transformers' eager CPU primitive.
    def attention(layer, q, k, v, mask, **kwargs):
        if mask is not None and mask.dtype == torch.bool:
            mask = torch.zeros_like(mask, dtype=q.dtype).masked_fill_(~mask, -torch.inf)
        return eager_attention_forward(layer, q, k, v, mask, **kwargs)

    library.ALL_ATTENTION_FUNCTIONS = {"sdpa": attention}
    if selector:
        for name in ("selector_rank", "selector_top_k", "conv_group_size", "conv_kernel_size"):
            settings[name] = meta[name]
        settings["is_causal"] = meta["attention.causal"]
    else:
        settings["final_logit_softcapping"] = 30.0
    config = Qwen3Config(
        **settings,
        num_target_layers=target.config.get_text_config().num_hidden_layers,
        vocab_size=target.config.get_text_config().vocab_size,
        use_sliding_window=True,
        layer_types=[
            "sliding_attention" if flag else "full_attention"
            for flag in meta["attention.sliding_window_pattern"]
        ],
    )
    config._attn_implementation = "eager"
    cls = library.DFlash2DraftModel if selector else library.DFlashDraftModel
    return library, cls(config)


def selected_rows(model, hidden, head, tokens):
    # The publisher returns only selected IDs and candidate indices at zero
    # temperature. Observe its scores at the actual greedy decision. Use one
    # batch item per position so each row has the native teacher-forced prefix.
    scores = []

    class ObserveGreedy(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is torch.topk:
                # DFlash2 requests unsorted top-k. Keep the publisher's exact
                # values in their original slots, resolving only equal logits
                # in vocabulary order before the publisher scores transitions.
                logits, k = args
                if kwargs != {"dim": -1, "sorted": False} or k != model.candidate_selector.top_k:
                    raise ValueError("unexpected DFlash2 candidate selection")
                values, indices = func(*args, **kwargs)
                order = values.argsort(dim=-1, descending=True, stable=True)
                stable = logits.argsort(dim=-1, descending=True, stable=True)[..., :k]
                ids = torch.empty_like(indices).scatter_(-1, order, stable)
                if not torch.equal(logits.gather(-1, ids), values):
                    raise ValueError("DFlash2 tie ordering changed candidate scores")
                return values, ids
            if func is torch.argmax:
                scores.append(args[0])
            return func(*args, **(kwargs or {}))

    with ObserveGreedy():
        path, candidates, _ = model.propose(hidden.transpose(0, 1), torch.tensor(tokens[:-1]), head, 0.0)
    candidates = candidates[:, 0]
    if len(scores) != 1 or scores[0].shape != candidates.shape or not torch.isfinite(scores[0]).all():
        raise ValueError("missing or nonfinite DFlash2 candidate scores")
    if not torch.equal(path, candidates.gather(1, scores[0].argmax(1, keepdim=True))):
        raise ValueError("selector observation differs from publisher decision")
    rows = []
    for ids, values in zip(candidates.tolist(), scores[0].tolist(), strict=True):
        row = [None] * model.config.vocab_size
        for index, value in zip(ids, values, strict=True):
            row[index] = value
        rows.append(row)
    return rows
