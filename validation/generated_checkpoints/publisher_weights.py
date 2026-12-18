"""Verify publisher parameter bindings for each generated checkpoint probe.

One interpreter serves one request at a time. Weak references retain the
identity of loaded parameters without keeping streamed layers alive.
"""

from weakref import WeakValueDictionary

import torch
from torch import nn

_bound = WeakValueDictionary()


def reset():
    _bound.clear()


def _record(value):
    _bound[id(value)] = value
    return value


def require(parameter, name):
    if _bound.get(id(parameter)) is not parameter:
        raise ValueError(f"{name}: publisher parameter used before binding")


def _same(actual, source):
    if actual.shape != source.shape or actual.device.type != "cpu" or source.device.type != "cpu":
        return False
    if actual.is_sparse or source.is_sparse:
        return (
            actual.is_sparse
            and source.is_sparse
            and torch.equal(actual.indices(), source.indices())
            and torch.equal(actual.values(), source.values())
        )
    return actual.is_set_to(source) or torch.equal(actual, source)


def load(module, state, *, assign=False):
    # NeMo's training override retries partial state loading. Use PyTorch's
    # strict loader, then check every alias against the submitted tensor.
    nn.Module.load_state_dict(module, state, strict=True, assign=assign)
    for name, value in module.named_parameters(remove_duplicate=False):
        if name not in state or not _same(value, state[name]):
            raise ValueError(f"{type(module).__name__}.{name}: missing or overwritten publisher weight")
        _record(value)


def converted(cls, cfg, state):
    """Use Transformers' own conversion rules for the publisher's packed layout."""
    model, info = cls.from_pretrained(
        None,
        state_dict=state,
        config=cfg,
        dtype=torch.float32,
        attn_implementation="eager",
        experts_implementation="eager",
        # A local state dict still opts into Hub kernel replacement by
        # default. Keep the publisher's ordinary PyTorch modules.
        use_kernels=False,
        local_files_only=True,
        output_loading_info=True,
    )
    if model.use_kernels:
        raise ValueError("publisher conversion enabled external kernels")
    if any(info.values()):
        raise ValueError(f"publisher conversion incomplete: {info}")
    for name, value in model.named_parameters():
        if value.device.type != "cpu" or value.is_floating_point() and value.dtype != torch.float32:
            raise ValueError(f"{name}: expected converted CPU FP32 weights")
        _record(value)
    return model.eval()


def embedding(table):
    module = nn.Embedding.from_pretrained(table)
    if not _same(module.weight, table):
        raise ValueError("unbound publisher embedding")
    _record(module.weight)
    return module


def materialize(matrix):
    require(matrix, "sparse row storage")
    return _record(nn.Parameter(matrix.to_dense(), requires_grad=False))
