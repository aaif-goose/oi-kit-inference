"""Inkling 2 DSpark through the Thinking Machines co-authored SGLang model.

Bind the publisher's loop, fusion, Markov state and score kernels to eager
Transformers attention, rotary, MLP and CPU tensor storage. No server, tokenizer,
accelerator runtime or remote model loader participates.
"""

from types import SimpleNamespace

import eager_kernels
import publisher_weights as bindings
import torch
from publisher_sources import definitions
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3 import modeling_qwen3 as qwen


def upstream():
    scope = dict(
        torch=torch,
        nn=nn,
        RMSNorm=qwen.Qwen3RMSNorm,
        BaseDSparkMarkovHead=nn.Module,
        DFlashAttention=qwen.Qwen3Attention,
        DraftParallelSpec=SimpleNamespace,
        DraftTPExecution=SimpleNamespace(SINGLE_GROUP=1),
        keeps_no_quant_config=lambda: None,
        LogitsProcessorOutput=SimpleNamespace,
        SWAKVPool=type(None),
        KVWriteLoc=lambda loc, **options: loc,
        layer_window_locs=lambda *args: None,
        gather_and_crop_vocab=lambda logits, head: logits,
        project_through_lm_head=lambda hidden, head: head(hidden),
    )
    eager_kernels.bind(scope)
    definitions("sg_dflash.py", {"DFlashDecoderLayer", "DFlashDraftModel"}, scope)
    scope["DSparkDraftModel"] = scope["DFlashDraftModel"]
    definitions("inkling2_mtp.py", {"Inkling2MTPHead", "Inkling2ForConditionalGenerationMTP"}, scope)
    return scope


def gguf(p, source):
    reader, src = p.read_gguf(source)
    m = {k[7:]: v.contents() for k, v in reader.fields.items() if k.startswith("dflash.")}
    folded = "markov_w2.weight" in src
    if m["sample_from_anchor"] or m["has_confidence_head"] or not m.get("has_markov_context", not folded):
        raise ValueError("unexpected Inkling DSpark metadata")
    config = dict(
        hidden_size=m["embedding_length"],
        intermediate_size=m["feed_forward_length"],
        num_hidden_layers=m["block_count"],
        num_attention_heads=m["attention.head_count"],
        num_key_value_heads=m["attention.head_count_kv"],
        head_dim=m["attention.key_length"],
        rope_theta=m["rope.freq_base"],
        max_position_embeddings=m["context_length"],
        rms_norm_eps=m["attention.layer_norm_rms_epsilon"],
        block_size=m["block_size"],
        local_layer_ids=[i for i, local in enumerate(m["attention.sliding_window_pattern"]) if local],
        # Mainline counts the anchor in the stored window width.
        sliding_window_size=m["attention.sliding_window"] - int(folded),
        markov_rank=src["markov_w1.weight"].size(1),
        target_layer_ids=m["target_layers"],
    )
    state = {
        "mask_embed": src.pop("mask_embd.weight"),
        "norm.weight": src.pop("output_norm.weight"),
        "markov_head.markov_w1.weight": src.pop("markov_w1.weight"),
        "markov_head.dflare_norm.weight": src.pop(
            "markov_ctx_norm.weight" if folded else "dspark_norm.weight"
        ),
    }
    for key in ("weight", "bias"):
        state["markov_head.rnn_proj." + key] = src.pop("joint_proj." + key)
        if folded:
            state["fold." + key] = src.pop("markov_w2." + key)
        else:
            state["markov_head.hidden_out." + key] = src.pop("dspark_hidden_out." + key)
    if folded:
        state["anchor_norm.weight"] = src.pop("token_embd_norm.weight")
        state["mix"] = torch.stack(
            [src.pop(f"blk.{i}.ctx_mix.weight") for i in range(m["block_count"])]
            + [src.pop("markov_ctx_mix.weight")]
        )
    else:
        state["fuse_weight"] = src.pop("dspark_fuse.weight")
    for i in range(m["block_count"]):
        mapping = {
            ("ctx_norm" if folded else "dflare_norm"): "dflare_norm",
            "attn_norm": "input_layernorm",
            "ffn_norm": "post_attention_layernorm",
            "attn_output": "self_attn.o_proj",
            "attn_q_norm": "self_attn.q_norm",
            "attn_k_norm": "self_attn.k_norm",
            "attn_k_ctx_norm": "self_attn.k_norm_ctx",
            **{"attn_" + q: "self_attn." + q + "_proj" for q in "qkv"},
            **{"attn_" + q + "_ctx": "self_attn." + q + "_proj_ctx" for q in "kv"},
            **{"ffn_" + q: "mlp." + q + "_proj" for q in ("gate", "up", "down")},
        }
        for physical, name in mapping.items():
            state[f"layers.{i}.{name}.weight"] = src.pop(f"blk.{i}.{physical}.weight")
    if src:
        raise ValueError(f"unmapped Inkling DSpark weights: {list(src)}")
    return config, state


class ResidualNorm(qwen.Qwen3RMSNorm):
    """SGLang's add-and-normalize primitive using the eager RMSNorm."""

    def forward(self, x, residual=None):
        if residual is None:
            return super().forward(x)
        summed = x + residual
        return super().forward(summed), summed


class ContextProjection(nn.Linear):
    def forward(self, x):
        return super().forward(x), None


class Attention(qwen.Qwen3Attention):
    def __init__(self, config, i, rope):
        super().__init__(config, i)
        self.rope = rope
        self.num_kv_heads = config.num_key_value_heads
        self.kv_size = self.num_kv_heads * config.head_dim
        self.kv_proj_ctx = ContextProjection(config.hidden_size, self.kv_size * 2, bias=False)
        self.k_norm_ctx = qwen.Qwen3RMSNorm(config.head_dim, config.rms_norm_eps)
        self.attn = SimpleNamespace(layer_id=i, k_scale=None, v_scale=None)

    def apply_k_rope(self, positions, k):
        keys = k.reshape(1, -1, self.num_kv_heads, self.head_dim).transpose(1, 2)
        _, rotated = qwen.apply_rotary_pos_emb(keys, keys, *self.rope(k, positions[None]))
        return rotated.transpose(1, 2).reshape_as(k)

    def forward(self, positions, hidden_states, forward_batch):
        return super().forward(
            hidden_states[None],
            position_embeddings=self.rope(hidden_states, positions[None]),
            attention_mask=None,
            cache=forward_batch.cache,
        )[0][0]


class ContextPool:
    """One batch. Local windows anchor at the start of the bidirectional block."""

    def __init__(self, cache, cfg):
        self.cache, self.cfg = cache, cfg
        self.layer_router = SimpleNamespace(layer=lambda index: self)

    def store(self, layer, location, k, v, *scales):
        if layer.layer_id in self.cfg.local_layer_ids:
            k, v = k[-self.cfg.sliding_window_size :], v[-self.cfg.sliding_window_size :]
        self.cache.update(k.transpose(0, 1)[None], v.transpose(0, 1)[None], layer.layer_id)


def uninitialized(cls):
    # The server constructor allocates device pools. Bind the CPU operators
    # directly and require full strict loading before any forward call.
    obj = cls.__new__(cls)
    nn.Module.__init__(obj)
    return obj


def construct(scope, config, state, embedding, readout):
    cfg = qwen.Qwen3Config(
        **config,
        vocab_size=embedding.weight.size(0),
        rope_parameters={"rope_type": "default", "rope_theta": config["rope_theta"]},
        layer_types=["full_attention"] * config["num_hidden_layers"],
    )
    cfg._attn_implementation = "eager"
    model = uninitialized(scope["Inkling2ForConditionalGenerationMTP"])
    model.config = cfg
    model.block_size = cfg.block_size
    model.num_context_features = len(cfg.target_layer_ids)
    model.draft_config = SimpleNamespace(is_mla=False)
    model.logits_mup_width_multiplier = None
    model.layers = nn.ModuleList()
    model.norm = ResidualNorm(cfg.hidden_size, cfg.rms_norm_eps)
    rotary = qwen.Qwen3RotaryEmbedding(cfg)
    for i in range(cfg.num_hidden_layers):
        layer = uninitialized(scope["DFlashDecoderLayer"])
        layer.input_layernorm = ResidualNorm(cfg.hidden_size, cfg.rms_norm_eps)
        layer.post_attention_layernorm = ResidualNorm(cfg.hidden_size, cfg.rms_norm_eps)
        layer.post_self_attn_layernorm = layer.post_feedforward_layernorm = None
        layer.mlp_conv = layer.attention_conv = None
        layer.mlp = qwen.Qwen3MLP(cfg)
        layer.self_attn = Attention(cfg, i, rotary)
        layer.dflare_norm = qwen.Qwen3RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        root = f"layers.{i}.self_attn."
        state[root + "kv_proj_ctx.weight"] = torch.cat(
            [state.pop(root + q + "_proj_ctx.weight") for q in "kv"]
        )
        model.layers.append(layer)
    head = model.markov_head = scope["Inkling2MTPHead"](
        state["markov_head.markov_w1.weight"].size(0), cfg.markov_rank, cfg.hidden_size, cfg.rms_norm_eps
    )
    head.vocab_shard = None
    head._gather_logits = model._gather_logits
    head._get_staged_f = lambda: model._f_rnn_rows
    model.mask_embed = state.pop("mask_embed").float()
    folded = "fold.weight" in state
    if folded:
        head.hidden_out = None
        head._fold_weight = state.pop("fold.weight").float()
        head._fold_bias = state.pop("fold.bias").float()
        model._fuse_alpha = state.pop("mix").float()
        # Mainline stores post-softmax coefficients and one replicated
        # mask embedding. Check the physical rows before reversing the export.
        mixture = model._fuse_alpha
        if (
            mixture.ndim != 2
            or not torch.isfinite(mixture).all()
            or (mixture < 0).any()
            or (mixture.sum(-1) - 1).abs().max() > mixture.size(-1) * torch.finfo(torch.float32).eps
        ):
            raise ValueError("invalid mainline DSpark fusion probabilities")
        anchor = type(embedding)(embedding.weight.size(0), cfg.hidden_size, None, cfg.rms_norm_eps)
        bindings.load(
            anchor, {"weight": embedding.weight, "embed_norm.weight": state.pop("anchor_norm.weight")}
        )
        embedding = anchor
        if model.mask_embed.shape != (cfg.block_size - 1, cfg.hidden_size):
            raise ValueError("invalid mask bank")
        mask = model.mask_embed[0]
        if not torch.equal(model.mask_embed, mask.expand_as(model.mask_embed)):
            raise ValueError("mainline DSpark mask copies disagree")
        model.mask_embed = mask
    else:
        model._fuse_alpha = torch.softmax(state.pop("fuse_weight").float(), dim=-1)
    if model._fuse_alpha.shape != (cfg.num_hidden_layers + 1, model.num_context_features):
        raise ValueError("invalid target fusion shape")
    bindings.load(model, state)
    model.embed_tokens, model.lm_head = embedding, readout
    if not folded:
        head.attach_fold(readout.weight, None)
    if head._fold_weight.shape != (readout.weight.size(0), cfg.markov_rank):
        raise ValueError("invalid folded DSpark readout")
    return model.float().eval()


def sidecar_readout(p, root, target):
    """External SafeTensors drafts share the readout in the sidecar's own release.

    With a GGUF target, the target states and anchor come from that GGUF.
    Only the draft readout comes from the adjacent SafeTensors shards.
    """
    config, index = p.safetensors(root, index_only=True)
    head = "model.llm.unembed.weight"
    packed = {"lm_head." + suffix for suffix in ("weight", "scales", "biases")}
    if head in index:
        if packed.intersection(index):
            raise ValueError("ambiguous Inkling 2 sidecar readout")
        with safe_open(index[head], framework="pt", device="cpu") as source:
            matrix = source.get_tensor(head)
        if matrix.dtype != torch.bfloat16:
            raise ValueError("expected the publisher's BF16 readout")
    else:
        if index.keys() != packed:
            raise ValueError("missing or incomplete auxiliary MLX readout")
        weights = {}
        for key, file in index.items():
            with safe_open(file, framework="pt", device="cpu") as source:
                weights[key] = source.get_tensor(key)
        p.unpack_mlx(weights, config["quantization"], "inkling2_loop_text")
        matrix = weights.pop("lm_head.weight")
        if weights:
            raise ValueError("unexpected auxiliary vocabulary weights")
    cfg = target.config
    if tuple(matrix.shape) != (cfg.vocab_size, cfg.hidden_size):
        raise ValueError("invalid padded readout")
    readout = nn.Linear(cfg.hidden_size, cfg.unpadded_vocab_size, bias=False)
    bindings.load(readout, {"weight": matrix[: cfg.unpadded_vocab_size].float()})
    return readout


def reference(p, path, source, prompt, tokens):
    target = p.load_model(path, "inkling2_loop")
    readout = target.lm_head
    if source.suffix == ".safetensors":
        import json

        root = source.parent
        config = json.loads((root / "config.json").read_text())["mtp_config"]
        state = load_file(source)
        if path != root:
            readout = sidecar_readout(p, root, target)
    else:
        config, state = gguf(p, source)

    # Capture the partial residual at the entrance to each logical visit.
    # A new pass starts from the prelude, not the previous pass's final row.
    visits = []

    def capture(layer, args):
        visits.append(args[0])

    hooks = [layer.register_forward_pre_hook(capture) for layer in target.model.layers]
    try:
        last = target.model(input_ids=torch.tensor([prompt]), use_cache=True).last_hidden_state
    finally:
        for hook in hooks:
            hook.remove()
    taps = config["target_layer_ids"]
    if taps != sorted(set(taps)) or taps[-1] != len(visits):
        raise ValueError(f"invalid DSpark target visits {taps} for depth {len(visits)}")
    visits.append(last)
    features = torch.cat([visits[i][0] for i in taps], -1).contiguous()
    scope = upstream()
    model = construct(scope, config, state, target.get_input_embeddings(), readout)
    cache = DynamicCache()
    model.write_target_hidden_kv(
        target_hidden=features,
        pool=ContextPool(cache, model.config),
        positions=torch.arange(len(prompt)),
        cache_loc=None,
    )
    model._f_rnn_buf = model.compute_f_rnn(features[-1:])
    batch = SimpleNamespace(req_pool_indices=torch.tensor([0]), cache=cache)
    ids = torch.full((model.block_size,), tokens[0])
    pos = len(prompt) + torch.arange(model.block_size)
    hidden = model(ids, pos, batch).hidden_states[1 : len(tokens)]
    base, _ = model.compute_base_logits(hidden)
    recurrent = model.markov_head.init_state(hidden[None])
    rows = []
    for i, token in enumerate(tokens[:-1]):
        bias, recurrent = model.markov_head.step_bias(
            torch.tensor([token]), hidden_states=hidden[i : i + 1], state=recurrent
        )
        scores = eager_kernels.markov_scores(
            scope, base[i : i + 1], bias, target.config.final_logit_softcapping
        )
        rows.append(scores[0].tolist())
    return rows
