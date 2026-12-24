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
    weight = layer.weight.float()
    for x, w in zip(codes.split(128, -1), weight.split(128, -1), strict=True):
        product = torch.nn.functional.linear(x, w)
        output = product if output is None else output + product
    return output * activation * weight_scale


def apply_static_fp8(model, state, *, dequantize=False, stream=False):
    """Install the static tensor-scale operator or explicitly expand dense weights."""
    for name, layer in model.named_modules():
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
