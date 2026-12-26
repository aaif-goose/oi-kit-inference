"""Static E4M3 equations shared by compact and released Mistral checkpoints."""

from functools import partial

import torch


def _static_linear(layer, activation, weight_scale, inputs):
    """CPU equivalent of kernels-community/finegrained-fp8 tensor-scale matmul.

    Revision 0fc209e04af4db8fb02cc9416d44a9a28d4b2c71 accumulates 128-wide
    FP32 products before multiplying once by each scalar.
    """
    codes = (inputs.float() / activation).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    output = None
    # Streaming keeps the encoded file mapping and widens one projection
    # at a time. Both paths use the same FP32 operands and reduction order.
    weight = (layer if isinstance(layer, torch.Tensor) else layer.weight).float()
    for x, w in zip(codes.split(128, -1), weight.split(128, -1), strict=True):
        product = torch.nn.functional.linear(x, w)
        output = product if output is None else output + product
    return output * activation * weight_scale


def _expert_forward(layer, scales, hidden, indices, weights):
    output = torch.zeros_like(hidden)
    for expert in indices.unique(sorted=True).tolist():
        rows, slots = torch.where(indices == expert)

        def project(inputs, field):
            activation, weight = scales[field]
            return _static_linear(getattr(layer, field)[expert], activation[expert], weight[expert], inputs)

        if "gate_proj" in scales:
            gate, up = layer.gate_up_proj[expert].chunk(2, 0)
            gate, up = (
                _static_linear(matrix, scales[field][0][expert], scales[field][1][expert], hidden[rows])
                for matrix, field in ((gate, "gate_proj"), (up, "up_proj"))
            )
        else:
            gate, up = project(hidden[rows], "gate_up_proj").chunk(2, -1)
        down = project(layer.act_fn(gate) * up, "down_proj")
        output.index_add_(0, rows, down * weights[rows, slots, None])
    return output


def _validated_scales(key, activation, weight, count):
    if activation.shape != (count,) or weight.shape != (count,):
        raise ValueError(f"{key} requires one scale pair per expert")
    if not all(torch.isfinite(x).all() and (x > 0).all() for x in (activation, weight)):
        raise ValueError(f"{key} has invalid calibration")
    return activation, weight


def _expert_scales(layer, name, state, stream):
    scales = {}
    for field in ("gate_up_proj", "down_proj"):
        key = f"{name}.{field}"
        if state[key].dtype != torch.float8_e4m3fn:
            raise ValueError(f"{key} must have E4M3FN codes")
        count = state[key].shape[0]
        activation = state.pop(key + "_activation_scale").float()
        weight = state.pop(key + "_scale_inv").float()
        if weight.shape != (count, 1, 1):
            raise ValueError(f"{key} requires one scale pair per expert")
        scales[field] = _validated_scales(key, activation, weight.flatten(), count)
        if not stream:
            state[key] = state[key].float()
    layer.forward = partial(_expert_forward, layer, scales)


def apply_static_fp8(model, state, *, dequantize=False, stream=False):
    """Install the static tensor-scale operator or explicitly expand dense weights."""
    for name, layer in model.named_modules():
        if name.endswith(".mlp.experts") and name + ".gate_up_proj_activation_scale" in state:
            _expert_scales(layer, name, state, stream)
            continue
        if name.endswith(".mlp.gate") and name + ".weight" in state:
            continue
        if not name.startswith(("model.language_model.layers.", "model.layers.")) or not isinstance(layer, torch.nn.Linear):
            continue
        key = name + ".weight"
        if layer.bias is not None or state[key].dtype != torch.float8_e4m3fn:
            raise ValueError(f"{name} must be a bias-free E4M3FN projection")
        activation = state.pop(name + ".activation_scale").float()
        weight_scale = state.pop(name + ".weight_scale_inv").float()
        scales = (weight_scale,) if dequantize else (activation, weight_scale)
        for scale in scales:
            if scale.ndim != 0 or not torch.isfinite(scale) or scale <= 0:
                raise ValueError(f"{name} requires positive finite scalar calibration")
        if not stream or dequantize:
            state[key] = state[key].float()
        if dequantize:
            state[key] = state[key] * weight_scale
        else:
            layer.forward = partial(_static_linear, layer, activation, weight_scale)

def native_config(params):
    """Build the publisher's eager Mistral4 decoder and Pixtral configuration."""
    moe, yarn = params["moe"], params["yarn"]
    vision = dict(params["vision_encoder"])
    vision.update(model_type="pixtral", hidden_act="silu",
                  head_dim=vision["hidden_size"] // vision["num_attention_heads"],
                  rope_parameters={"rope_type": "default", "rope_theta": vision.pop("rope_theta")})
    text = {key: params[key] for key in (
        "head_dim", "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim",
        "v_head_dim", "vocab_size", "max_position_embeddings",
    )}
    text.update(
        model_type="mistral4", hidden_size=params["dim"], intermediate_size=params["hidden_dim"],
        num_hidden_layers=params["n_layers"], num_attention_heads=params["n_heads"],
        num_key_value_heads=params["n_kv_heads"], rms_norm_eps=params["norm_eps"],
        moe_intermediate_size=moe["expert_hidden_dim"], n_routed_experts=moe["num_experts"],
        n_shared_experts=moe["num_shared_experts"], num_experts_per_tok=moe["num_experts_per_tok"],
        first_k_dense_replace=moe["first_k_dense_replace"], routed_scaling_factor=moe["routed_scale"],
        n_group=moe["num_expert_groups"], topk_group=moe["num_expert_groups_per_tok"],
        norm_topk_prob=True, tie_word_embeddings=False, rope_interleave=True,
        rope_parameters=dict(rope_type="yarn", rope_theta=params["rope_theta"], factor=float(yarn["factor"]),
                             original_max_position_embeddings=yarn["original_max_position_embeddings"],
                             beta_fast=float(yarn["beta"]), beta_slow=float(yarn["alpha"]),
                             llama_4_scaling_beta=params["llama_4_scaling"]["beta"],
                             mscale=1.0, mscale_all_dim=1.0),
    )
    return dict(model_type="mistral3", text_config=text, vision_config=vision,
                image_token_index=10, spatial_merge_size=vision["spatial_merge_size"],
                projector_hidden_act="gelu", multimodal_projector_bias=False,
                tie_word_embeddings=False, vision_feature_layer=-1)


class ExpertBank:
    """Keep the publisher's eager expert forward and decode just the indexed matrix."""

    def __init__(self, shape, decode):
        self.shape = shape
        self.decode = decode

    def __getitem__(self, expert):
        matrix = self.decode(int(expert))
        if matrix.shape != self.shape[1:] or matrix.dtype != torch.float32 or matrix.device.type != "cpu":
            raise ValueError(f"invalid FP32 expert {expert} for bank {self.shape}")
        return matrix


def load_streamed(model, state, banks):
    """Strictly bind all keys, including the geometry of every mapped expert bank."""
    # The eager publisher forward indexes one expert at a time. Automatic
    # dispatch can choose a batched matmul that expects a dense bank.
    model.config.get_text_config()._experts_implementation = "eager"
    for key, bank in banks.items():
        if key in state or model.get_parameter(key).shape != bank.shape:
            raise ValueError(f"unexpected expert bank {key} {bank.shape}")
        state[key] = torch.empty(bank.shape, device="meta")
    model.load_state_dict(state, strict=True, assign=True)
    for key, bank in banks.items():
        path, field = key.rsplit(".", 1)
        layer = model.get_submodule(path)
        delattr(layer, field)
        setattr(layer, field, bank)


def native_model(params, weights, bind=None, *, stream=False):
    """Read each native projection once and reverse the publisher's layout transforms."""
    import transformers
    from transformers.initialization import no_init_weights

    config = transformers.Mistral3Config(**native_config(params))
    config._attn_implementation = "eager"
    with no_init_weights():
        model = transformers.Mistral3ForConditionalGeneration(config)
    static = "quantization" in params
    fields = {
        "q_proj": "wq", "k_proj": "wk", "v_proj": "wv", "o_proj": "wo",
        "q_a_proj": "wq_a", "q_b_proj": "wq_b", "kv_a_proj_with_mqa": "wkv_a_with_mqa",
        "kv_b_proj": "wkv_b", "q_a_layernorm": "q_a_norm", "kv_a_layernorm": "kv_a_norm",
        "gate_proj": "w1", "down_proj": "w2", "up_proj": "w3",
        "self_attn": "attention", "mlp": "feed_forward", "embed_tokens": "tok_embeddings",
        "input_layernorm": "attention_norm", "post_attention_layernorm": "ffn_norm",
        "vision_tower": "vision_encoder", "lm_head": "output",
    }

    def take(key):
        value = weights.pop(key)
        scale = None
        if value.dtype == torch.float8_e4m3fn and not static:
            scale = weights.pop(key.removesuffix(".weight") + ".weight_scale").float()
            if scale.shape != tuple((n + 127) // 128 for n in value.shape):
                raise ValueError(f"{key} has inconsistent block scales")
        return value, scale

    def expand(value, scale):
        if scale is not None:
            rows, cols = value.shape
            value = value.float() * scale.repeat_interleave(128, 0).repeat_interleave(128, 1)[:rows, :cols]
        return value

    def decode(parts, index):
        rows = [expand(*part[index]).float() for part in parts]
        return torch.cat(rows) if len(rows) > 1 else rows[0]

    state = {}
    banks = {}
    for key in model.state_dict():
        name = key.removeprefix("model.").removeprefix("language_model.")
        name = name.replace("multi_modal_projector.norm.", "pre_mm_projector_norm.")
        name = name.replace("multi_modal_projector.linear_1.", "vision_language_adapter.w_in.")
        name = name.replace("multi_modal_projector.linear_2.", "vision_language_adapter.w_out.")
        name = name.removeprefix("multi_modal_projector.")
        for group in ("experts", "shared_experts", "gate"):
            name = name.replace(f".mlp.{group}.", f".{group}.")
        src = ".".join(fields.get(part, part) for part in name.split("."))
        if ".experts." in src:
            root, field = src.rsplit(".", 1)
            rows = []
            module = model.get_submodule(key.rsplit(".", 1)[0])
            if static and not hasattr(module, "static_scales"):
                module.static_scales = {}
                module.forward = partial(_expert_forward, module, module.static_scales)
            for proj in (["w1", "w3"] if field == "gate_up_proj" else ["w2"]):
                keys = [f"{root}.{i}.{proj}" for i in range(params["moe"]["num_experts"])]
                part = [take(k + ".weight") for k in keys]
                if any(value.shape != part[0][0].shape for value, _ in part):
                    raise ValueError(f"inconsistent expert bank at {root}.{proj}")
                rows.append(part)
                if static:
                    label = {"w1": "gate_proj", "w2": "down_proj", "w3": "up_proj"}[proj]
                    if any(value.dtype != torch.float8_e4m3fn for value, _ in part):
                        raise ValueError(f"{root}.{proj} must have E4M3FN codes")
                    activation, weight = (
                        torch.stack([weights.pop(k + suffix).float() for k in keys])
                        for suffix in (".qscale_act", ".qscale_weight")
                    )
                    module.static_scales[label] = _validated_scales(
                        f"{root}.{proj}", activation, weight, len(keys)
                    )
            (height, width), = {part[0][0].shape for part in rows}
            shape = (len(rows[0]), height * len(rows), width)
            if stream:
                banks[key] = ExpertBank(shape, partial(decode, rows))
            else:
                state[key] = torch.stack([decode(rows, i) for i in range(shape[0])])
            continue
        value = expand(*take(src))
        if static and value.dtype == torch.float8_e4m3fn:
            prefix = src.removesuffix(".weight")
            dest = key.removesuffix(".weight")
            state[dest + ".activation_scale"] = weights.pop(prefix + ".qscale_act")
            state[dest + ".weight_scale_inv"] = weights.pop(prefix + ".qscale_weight")
        elif src.startswith("vision_encoder.") and src.endswith((".wq.weight", ".wk.weight")):
            head = config.vision_config.head_dim
            value = value.reshape(-1, head // 2, 2, value.shape[-1]).transpose(1, 2).reshape_as(value)
        state[key] = value
    if weights:
        raise ValueError(f"unbound native parameters: {list(weights)[:4]}")
    if static:
        apply_static_fp8(model, state)
    if stream:
        if bind is not None:
            raise ValueError("streamed native weights require independent binding")
        load_streamed(model, state, banks)
    elif bind is None:
        model.load_state_dict(state, strict=True)
    else:
        bind(model, state)
    return model.float().eval()
