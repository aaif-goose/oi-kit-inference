"""Eager PyTorch bindings for the pinned Inkling publisher's small Triton kernels.

Only the one- and two-dimensional grids used by the CPU probe are needed.
Pointer arithmetic uses element offsets into contiguous storage. Computation,
including explicit training-precision casts, stays in dense FP32.
"""

from itertools import product
from types import SimpleNamespace

import torch
from publisher_sources import definitions


class Pointer:
    def __init__(self, tensor, offset=0):
        self.tensor = tensor
        self.offset = offset
        self.dtype = SimpleNamespace(element_ty=tensor.dtype)

    def __add__(self, offset):
        return Pointer(self.tensor, self.offset + offset)

    def indices(self, mask):
        index = torch.as_tensor(self.offset, dtype=torch.long)
        if mask is not None:
            index = torch.where(mask, index, 0)
        if (index < 0).any() or (index >= self.tensor.numel()).any():
            raise IndexError("publisher kernel access out of range")
        return index


def load(ptr, mask=None, other=0):
    value = ptr.tensor[ptr.indices(mask)]
    return value if mask is None else torch.where(mask, value, other)


def store(ptr, value, mask=None):
    idx = ptr.indices(mask)
    if mask is None:
        ptr.tensor[idx] = value
    else:
        ptr.tensor[idx[mask]] = value[mask]


def bind(scope):
    grid_index = ()

    class Kernel:
        def __init__(self, function):
            self.function = function

        def __call__(self, *args, **kwargs):
            return self.function(*args, **kwargs)

        def __getitem__(self, grid):
            def launch(*args, num_warps=None, enable_fp_fusion=None, **options):
                nonlocal grid_index
                params = [Pointer(arg.view(-1)) if isinstance(arg, torch.Tensor) else arg for arg in args]
                for grid_index in product(*(range(n) for n in grid)):
                    self.function(*params, **options)

            return launch

    scope.update(
        triton=SimpleNamespace(jit=Kernel, next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
        tl=SimpleNamespace(
            program_id=lambda axis: torch.tensor(grid_index[axis]),
            arange=torch.arange,
            static_range=range,
            full=lambda shape, fill, dtype: torch.full(shape, fill, dtype=dtype),
            sum=torch.sum,
            rsqrt=torch.rsqrt,
            div_rn=torch.div,
            float32=torch.float32,
            bfloat16=torch.float32,
            int64=torch.int64,
            load=load,
            store=store,
        ),
        libdevice=torch,
    )
    definitions(
        "inkling2_kernels.py",
        {
            "_mix_rmsnorm_row",
            "_mix_rmsnorm",
            "mix_rmsnorm",
            "_bf16",
            "_rnn_gates",
            "rnn_gates",
            "_rnn_inputs",
            "rnn_inputs",
        },
        scope,
    )
    # The CPU sampler needs the unsharded int32 sentinel and the FP32
    # entry of the publisher's dtype table. Greedy selection needs no RNG.
    scope.update(
        _NO_INDEX=SimpleNamespace(value=torch.iinfo(torch.int32).max), _ROUND_CODE={torch.float32: 0}
    )
    definitions("sg_markov.py", {"MarkovSampleStep"}, scope)


def markov_scores(scope, base, bias, softcap):
    """Observe the scores returned by the publisher's greedy PyTorch sampler."""
    if base.shape != bias.shape or base.ndim != 2 or base.dtype != torch.float32:
        raise ValueError("invalid Markov readout")
    scores = torch.empty_like(base)
    chosen = scope["MarkovSampleStep"].torch(
        base_logits=base,
        bias=bias,
        temperatures=torch.zeros(len(base)),
        key=0,
        offset=torch.zeros(1, dtype=torch.long),
        step=0,
        step_dtype=torch.float32,
        logits_out=scores,
        has_sampled_rows=False,
        softcap=softcap or None,
    )
    if not torch.equal(chosen, scores.argmax(dim=-1)):
        raise ValueError("publisher Markov selection disagrees with returned scores")
    return scores
