# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""All-reduce backends for ROCm GPU groups."""

from typing import TYPE_CHECKING

import torch

from .backend import CollectiveBackend, CollectiveOp

if TYPE_CHECKING:
    from ..aiter_custom_all_reduce import AiterCustomAllreduce
    from ..quick_all_reduce import QuickAllReduce

ALL_REDUCE = CollectiveOp.ALL_REDUCE


class QuickReduceAllReduce(CollectiveBackend):
    """ROCm QuickReduce, quantized as `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION`
    sets."""

    name = "quick_reduce"
    deterministic = False
    upstream = True

    def __init__(self, comm: "QuickAllReduce") -> None:
        self.comm = comm

    def feasible(self, op, inp, regime) -> bool:
        return (
            op is ALL_REDUCE
            and not self.comm.disabled
            and self.comm.should_quick_allreduce(inp)
        )

    def run(self, op, inp) -> torch.Tensor:
        out = self.comm.quick_all_reduce(inp)
        assert out is not None
        return out


class AiterAllReduce(CollectiveBackend):
    """AITER custom all-reduce, including the gfx950 TP8 Lamport window."""

    name = "aiter_custom"
    deterministic = False
    upstream = True

    def __init__(self, comm: "AiterCustomAllreduce") -> None:
        self.comm = comm

    def feasible(self, op, inp, regime) -> bool:
        return (
            op is ALL_REDUCE
            and not self.comm.disabled
            and self.comm.should_custom_ar(inp)
        )

    def run(self, op, inp) -> torch.Tensor:
        out = self.comm.custom_all_reduce(inp)
        assert out is not None
        return out
