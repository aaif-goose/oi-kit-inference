"""Strict CPU FP32 binding for eager expert models with lazily expanded weights."""

import torch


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


def streamed_gguf_experts(tensors, root, *, decoder=None):
    """Map fused or separate GGUF expert banks without expanding inactive experts."""
    from gguf_fp32_reference import decode_fp32

    def decode(parts, index):
        rows = []
        for tensor in parts:
            view = tensor._replace(shape=tensor.shape[:-1], data=tensor.data[index])
            rows.append(torch.from_numpy((decoder or decode_fp32)(view)))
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
