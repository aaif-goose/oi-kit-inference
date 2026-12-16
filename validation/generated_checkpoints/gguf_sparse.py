"""Bound memory for full-geometry GGUF matrices with sparse generated rows.

Decode *all* stored blocks, including the zero-filled extents. Keep only the
nonzero FP32 rows between invocations. Each publisher Linear or Embedding
receives its original full-size dense FP32 weight before executing.
"""

import numpy as np
import publisher_weights as bindings
import torch


def decoded_rows(tensor, decode):
    rows, cols = reversed(tensor.shape.tolist())
    indices, values = [], []
    for start in range(0, rows, 1024):
        data = tensor.data[start : start + 1024]
        block = tensor._replace(data=data, shape=np.array([cols, len(data)]))
        array = decode(block)
        live = np.flatnonzero(array.any(axis=1))
        indices.append(torch.from_numpy(live + start))
        values.append(torch.from_numpy(array[live]))
    return torch.sparse_coo_tensor(
        torch.cat(indices)[None],
        torch.cat(values),
        size=(rows, cols),
        is_coalesced=True,
        check_invariants=True,
    )


def bind(model):
    def attach(module, matrix):
        if not isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
            raise ValueError(f"unsupported row storage in {type(module)}")

        def load(layer, args):
            layer.weight = bindings.materialize(matrix)

        def release(layer, args, output):
            layer.weight = matrix

        module.register_forward_pre_hook(load)
        module.register_forward_hook(release, always_call=True)

    for name, weight in model.named_parameters(remove_duplicate=False):
        if weight.is_sparse:
            if not name.endswith(".weight"):
                raise ValueError(f"unsupported sparse parameter {name}")
            attach(model.get_submodule(name.removesuffix(".weight")), weight)
