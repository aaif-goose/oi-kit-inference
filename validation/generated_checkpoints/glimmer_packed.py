"""Glimmer 1.5 serving equations from the pinned packed and QAT sidecars."""

import torch


def unpack(weights, quant):
    fractional = quant["quant_method"] == "fractional_q4"
    calibration = {}
    for key in list(weights):
        if key.endswith(".input_scale"):
            calibration[key.removesuffix(".input_scale")] = weights.pop(key).float()
        elif key.endswith(".weight_scale_inv"):
            base = key.removesuffix("_scale_inv")
            scale = torch.exp2(weights.pop(key).float() - 127)
            weights[base] = (weights[base].float() * scale.repeat_interleave(32, -1)).bfloat16()
        elif key.endswith(".weight_scale"):
            base = key.removesuffix("_scale")
            scale = weights.pop(key).float()
            if fractional and base in weights:
                value = weights[base].float() * scale.repeat_interleave(32, -1)
            else:
                data = weights.pop(base + "_packed" if fractional else base)
                codes = torch.stack((data & 15, data >> 4), -1).flatten(-2)
                if base + "_offset" in weights:
                    value = (codes.float() + weights.pop(base + "_offset").float().repeat_interleave(256, -1))
                    value *= scale.repeat_interleave(256, -1)
                elif base + "_min" in weights:
                    value = codes.float() * scale.repeat_interleave(32, -1)
                    value += weights.pop(base + "_min").float().repeat_interleave(32, -1)
                else:
                    levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6])
                    value = torch.cat((levels, -levels))[codes.long()]
                    value *= (scale * weights.pop(base + "_scale_2")).repeat_interleave(16, -1)
            weights[base] = value.bfloat16()
    return fractional, calibration


def int8(x):
    scale = (x.abs().amax(-1, keepdim=True) / 127).clamp_min(2**-24).half().float()
    return (x / scale).round().clamp(-127, 127) * scale


def kv(x):
    groups = x.unflatten(-1, (-1, 32))
    lo, hi = torch.aminmax(groups, dim=-1, keepdim=True)
    span = torch.where(hi > lo, hi - lo, hi.abs())
    scale = (span / 15).clamp_min(2**-24).half().float()
    offset = (lo / scale).half().float()
    return (((groups / scale - offset).round().clamp(0, 15) + offset) * scale).reshape_as(x)


def nvfp4(x, global_scale):
    groups = x.unflatten(-1, (-1, 16))
    raw = groups.abs().amax(-1, keepdim=True) / (6 * global_scale)
    scale = raw.clamp_max(448).to(torch.float8_e4m3fn).float() * global_scale
    normalized = (groups.abs() / scale.clamp_min(1e-30)).clamp_max(6)
    # Exact half-way values round to the level with an even encoding.
    boundaries = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.])
    indices = torch.bucketize(normalized, boundaries)
    for tie in (.75, 1.75, 3.5):
        indices += normalized == tie
    levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6])
    return (levels[indices] * groups.sign() * scale).reshape_as(x)


def bind(model, policy):
    if policy is None:
        return model
    fractional, calibration = policy
    if not fractional:
        for name, scale in calibration.items():
            model.get_submodule(name).register_forward_pre_hook(
                lambda module, args, scale=scale: (nvfp4(args[0], scale),)
            )
        return model
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and (name == "lm_head" or name.startswith("model.language_model.layers.")):
            module.register_forward_pre_hook(lambda module, args: (int8(args[0]),))
    text = model.model.language_model
    for kind, layer in zip(text.config.layer_types, text.layers, strict=True):
        if kind == "full_attention":
            # Q and K share the norm. Only the second call in each attention is K.
            def norm(module, args, output):
                module.key_call = not getattr(module, "key_call", True)
                return kv(output) if module.key_call else output

            layer.self_attn.qk_norm.register_forward_hook(norm)
            layer.self_attn.v_proj.register_forward_hook(lambda module, args, output: kv(output))
    return model
