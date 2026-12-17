"""DeepSeek V4 prediction using the publisher's MTPBlock and DSparkBlock.

The publisher imports TileLang for low-precision matrix products, simulated
activation quantization, sparse attention and Sinkhorn routing. Matrix products
use the dense upstream path. The other CPU operators come from Transformers.
"""

import sys
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import publisher_sources
import publisher_weights as bindings
import torch
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf


def deterministic_indexer():
    """Use the publisher's stable top-k option for the compressed-key index.

    Transformers 5.27 exposes this on the selector but does not forward the
    argument through select_compression_indices. A score of exactly zero is
    common after ReLU. The default torch.topk can change which equal score
    wins when padding or a future masked key changes the allocated width.
    """
    return patch.object(
        hf, "select_topk_indices", partial(hf.select_topk_indices, deterministic=True)
    )


def sparse_attention(q, kv, sink, indices, scale):
    # Expand the publisher's per-query key indices to a dense additive mask.
    visible = (indices[..., None] == torch.arange(kv.size(1))).any(-2)
    mask = torch.zeros_like(visible, dtype=q.dtype).masked_fill_(~visible, -torch.inf)
    layer = SimpleNamespace(sinks=sink, num_key_value_groups=q.shape[2], training=False)
    return hf.eager_attention_forward(
        layer, q.transpose(1, 2), kv[:, None], kv[:, None], mask[:, None], scaling=scale
    )[0]


def hyper_connection(block, streams, fn, scale, base):
    owner = SimpleNamespace(
        hc_mult=block.hc_mult,
        hc_eps=block.hc_eps,
        hc_sinkhorn_iters=block.hc_sinkhorn_iters,
        input_norm=hf.DeepseekV4UnweightedRMSNorm(eps=block.norm_eps).eval(),
        fn=fn,
        base=base,
        scale=scale,
    )
    post, residual, collapsed = hf.DeepseekV4HyperConnection.forward(owner, streams)
    return collapsed, post, residual


def dense_kv(x, size, fmt, dtype, inplace):
    # Only the published in-place QAT simulation is disabled for dense FP32.
    if not inplace or x.dtype != torch.float32:
        raise ValueError("unexpected low-precision activation path")
    return x


def publisher(dspark):
    kernel = SimpleNamespace(
        act_quant=dense_kv,
        fp4_act_quant=None,
        fp8_gemm=None,
        fp4_gemm=None,
        sparse_attn=sparse_attention,
        hc_split_sinkhorn=None,
    )
    with patch.dict(sys.modules, {"kernel": kernel}):
        lib = publisher_sources.module("deepseek_dspark.py" if dspark else "deepseek_mtp.py")
    lib.default_dtype = torch.float32
    lib.Block.hc_pre = hyper_connection
    return lib


def gguf(p, path, layers):
    (companion,) = [file for file in path.parent.glob("*.gguf") if file.name.startswith(("dspark-", "mtp-"))]
    reader, src = p.read_gguf(companion)
    fields = reader.fields
    dspark = fields["general.architecture"].contents() == "dflash"
    state, shared, options = {}, {}, {}
    if dspark:
        depth = fields["dflash.block_count"].contents()
        options = dict(
            dspark_target_layer_ids=[i - 1 for i in fields["dflash.target_layers"].contents()],
            dspark_markov_rank=src["markov_w1.weight"].size(1),
            dspark_block_size=fields["dflash.block_size"].contents(),
            dspark_noise_token_id=fields["tokenizer.ggml.mask_token_id"].contents(),
        )
        state["0.main_proj.weight"] = src.pop("fc.weight")
        state["0.main_norm.weight"] = src.pop("enc.output_norm.weight")
        for i in (1, 2):
            name = f"markov_w{i}.weight"
            state[f"{depth - 1}.markov_head.{name}"] = src.pop(name)
        state[f"{depth - 1}.confidence_head.proj.weight"] = src.pop("conf_proj.weight").reshape(1, -1)
        state[f"{depth - 1}.norm.weight"] = src.pop("output_norm.weight")
    else:
        depth = fields["deepseek4.nextn_predict_layers"].contents()
        root = f"blk.{layers}.nextn."
        shared["embed"] = src.pop("token_embd.weight")
        shared["head"] = src.pop("output.weight")
        # This is the target readout norm. The prediction readout has its own norm.
        if src.pop("output_norm.weight").shape != (shared["head"].size(1),):
            raise ValueError("wrong companion target geometry")
        state["0.e_proj.weight"], state["0.h_proj.weight"] = src.pop(root + "eh_proj.weight").chunk(2, 1)
        for name in ("enorm.weight", "hnorm.weight"):
            state["0." + name] = src.pop(root + name)
        state["0.norm.weight"] = src.pop(root + "shared_head_norm.weight")
    for field in ("base", "fn", "scale"):
        state[f"{depth - 1}.hc_head_{field}"] = src.pop(f"output_hc_{field}.weight")
    for i in range(depth):
        root = f"blk.{i if dspark else layers + i}."
        for pair in ("attn", "ffn"):
            for field in ("base", "fn", "scale"):
                name = f"hc_{pair}_{field}"
                state[f"{i}.{name}"] = src.pop(root + name + ".weight")
        for key, name in {
            "attn_kv": "attn.wkv",
            "attn_kv_a_norm": "attn.kv_norm",
            "attn_q_a": "attn.wq_a",
            "attn_q_a_norm": "attn.q_norm",
            "attn_q_b": "attn.wq_b",
            "attn_output_a": "attn.wo_a",
            "attn_output_b": "attn.wo_b",
            "attn_norm": "attn_norm",
            "ffn_norm": "ffn_norm",
            "ffn_gate_inp": "ffn.gate",
        }.items():
            state[f"{i}.{name}.weight"] = src.pop(root + key + ".weight")
        state[f"{i}.attn.attn_sink"] = src.pop(root + "attn_sinks.weight")
        state[f"{i}.ffn.gate.bias"] = src.pop(root + "exp_probs_b.bias")
        for j, proj in enumerate(("gate", "down", "up"), 1):
            state[f"{i}.ffn.shared_experts.w{j}.weight"] = src.pop(root + f"ffn_{proj}_shexp.weight")
            for expert, value in enumerate(src.pop(root + f"ffn_{proj}_exps.weight")):
                state[f"{i}.ffn.experts.{expert}.w{j}.weight"] = value
    if src:
        raise ValueError(f"unmapped GGUF prediction weights: {list(src)}")
    return options, state, shared, depth


def safetensors(p, path, source):
    config, src = p.safetensors(source)
    if source == path:
        src = {k: v for k, v in src.items() if k.startswith("mtp.")}
    options = {k: v for k, v in config.items() if k.startswith("dspark_")}
    quant = config.get("quantization") or config.get("quantization_config")
    if quant and "bits" in quant:
        p.unpack_mlx(src, quant, "deepseek_v4")
    else:
        p.decode_v4(src)
    state = {}
    for key, value in src.items():
        name = key.removeprefix("mtp.") if source == path else "0." + key.removeprefix("decoder.")
        for side in ("attn", "ffn", "head"):
            name = name.replace(f".{side}_hc.", f".hc_{side}_").replace(f".hc_{side}.", f".hc_{side}_")
        name = name.replace(".gate.e_score_correction_bias", ".gate.bias")
        if name.endswith(".wo_a.weight") and value.ndim == 3:
            value = value.flatten(0, 1)
        for j, proj in enumerate(("gate", "down", "up"), 1):
            name = name.replace(f".shared_experts.{proj}_proj.", f".shared_experts.w{j}.")
            bank = f".switch_mlp.{proj}_proj."
            if bank in name:
                for i, expert in enumerate(value):
                    state[name.replace(bank, f".experts.{i}.w{j}.")] = expert
                break
        else:
            state[name] = value
    depth = len({int(k.split(".")[0]) for k in state})
    return options, state, {}, depth


def confidence(p, path, request):
    """The auxiliary DSpark head is evaluated independently of token selection."""
    if path.is_file():
        options, state, _, depth = gguf(p, path, None)
    else:
        options, state, _, depth = safetensors(p, path, path)
    rank = options["dspark_markov_rank"]
    weight = state[f"{depth - 1}.confidence_head.proj.weight"]
    head = publisher(True).DSparkConfidenceHead(weight.shape[1]).float().eval()
    bindings.load(head, {"proj.weight": weight})
    hidden = torch.tensor(request["hidden"]).view(1, -1, weight.shape[1] - rank)
    markov = torch.tensor(request["markov"]).view(1, -1, rank)
    if hidden.size(1) != 8 or markov.size(1) != 8:
        raise ValueError("invalid DSpark confidence inputs")
    return head(hidden, markov).tolist()


def reference(p, path, source, request):
    prompt, tokens, capacity = request["prompt"], request["continuation"], request["capacity"]
    target = p.load_model(path, "deepseek_v4")
    cfg = target.config
    layers = cfg.num_hidden_layers
    options, state, shared, depth = gguf(p, path, layers) if path.is_file() else safetensors(p, path, source)
    dspark = bool(options)
    lib = publisher(dspark)
    if dspark:
        if not len(tokens) - 1 <= capacity <= options["dspark_block_size"]:
            raise ValueError("invalid DSpark proposal capacity")
        options.update(dspark_block_size=capacity, temperature=0.0)
    args = lib.ModelArgs(
        max_batch_size=1,
        max_seq_len=cfg.max_position_embeddings,
        vocab_size=cfg.vocab_size,
        dim=cfg.hidden_size,
        moe_inter_dim=cfg.moe_intermediate_size,
        n_layers=layers,
        n_mtp_layers=depth,
        n_heads=cfg.num_attention_heads,
        n_routed_experts=cfg.n_routed_experts,
        n_shared_experts=cfg.n_shared_experts,
        n_activated_experts=cfg.num_experts_per_tok,
        score_func=cfg.scoring_func,
        route_scale=cfg.routed_scaling_factor,
        swiglu_limit=cfg.swiglu_limit,
        q_lora_rank=cfg.q_lora_rank,
        head_dim=cfg.head_dim,
        rope_head_dim=round(cfg.rope_parameters["main"]["partial_rotary_factor"] * cfg.head_dim),
        norm_eps=cfg.rms_norm_eps,
        o_groups=cfg.o_groups,
        o_lora_rank=cfg.o_lora_rank,
        window_size=cfg.sliding_window,
        compress_ratios=(0,) * (layers + depth),
        rope_theta=cfg.rope_parameters["main"]["rope_theta"],
        hc_mult=cfg.hc_mult,
        hc_sinkhorn_iters=cfg.hc_sinkhorn_iters,
        hc_eps=cfg.hc_eps,
        **options,
    )
    cls = lib.DSparkBlock if dspark else lib.MTPBlock
    blocks = torch.nn.ModuleList(cls(layers + i, args) for i in range(depth)).float().eval()
    bindings.load(blocks, state)
    embed = lib.ParallelEmbedding(args.vocab_size, args.dim).float().eval()
    head = lib.ParallelHead(args.vocab_size, args.dim, args.norm_eps, args.hc_eps).float().eval()
    bindings.load(embed, {"weight": shared.get("embed", target.get_input_embeddings().weight)})
    bindings.load(head, {"weight": shared.get("head", target.lm_head.weight)})
    for block in blocks:
        block.embed, block.head = embed, head
    if not dspark:
        from mtp_reference import verified_prefixes

        (block,) = blocks
        rows = []
        for start, ids, hidden, observed in verified_prefixes(target, request, hyper_connections=True):
            scores = block(hidden, start, ids)
            if observed:
                rows.append(scores[0].tolist())
        return rows
    states = target(
        input_ids=torch.tensor([prompt]),
        use_cache=True,
        output_hidden_states=True,
        tie_last_hidden_states=False,
    ).hidden_states
    # Publisher Transformer.forward exports completed layers averaged over HC streams.
    hidden = torch.cat([states[i + 1].mean(2) for i in options["dspark_target_layer_ids"]], -1)
    anchor = torch.tensor(tokens[:1])
    owner = SimpleNamespace(mtp=blocks)
    lib.Transformer.forward_spec(owner, anchor, hidden[:, :-1], 0)
    # Force each published Markov transition to start with the actual predecessor.
    forced = iter(tokens[1:])
    choose = lib.sample
    lib.sample = lambda scores, temperature: (
        torch.tensor([v]) if (v := next(forced, None)) is not None else choose(scores, temperature)
    )
    _, scores, confidence = lib.Transformer.forward_spec(owner, anchor, hidden[:, -1:], len(prompt) - 1)
    if not torch.isfinite(confidence).all():
        raise ValueError("nonfinite publisher confidence")
    return scores[0, : len(tokens) - 1].tolist()
