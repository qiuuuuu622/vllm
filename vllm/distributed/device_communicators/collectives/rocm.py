# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""All-reduce backends for ROCm GPU groups."""

from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING

import torch
from torch.distributed import ProcessGroup

from .backend import CollectiveBackend, CollectiveOp

if TYPE_CHECKING:
    from ..aiter_custom_all_reduce import AiterCustomAllreduce
    from ..quick_all_reduce import QuickAllReduce

ALL_REDUCE = CollectiveOp.ALL_REDUCE


class QuickReduceAllReduce(CollectiveBackend):
    """ROCm QuickReduce, quantized unless its regime is FP."""

    name = "quick_reduce"
    deterministic = False

    def __init__(self, comm: "QuickAllReduce") -> None:
        self.comm = comm
        self.lossy = comm.qr_quant_level.name != "FP"

    def feasible(self, op, inp, regime) -> bool:
        return op is ALL_REDUCE and self.comm.should_quick_allreduce(inp)

    def run(self, op, inp) -> torch.Tensor:
        return self.comm.quick_all_reduce(inp)


class AiterAllReduce(CollectiveBackend):
    """AITER custom all-reduce, including the gfx950 TP8 Lamport window."""

    name = "aiter_custom"
    lossy = False
    deterministic = False

    def __init__(self, comm: "AiterCustomAllreduce", *, owner: bool) -> None:
        self.comm = comm
        self.owner = owner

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

    def capture(self) -> AbstractContextManager[None]:
        return self.comm.capture() if self.owner else nullcontext()

    def destroy(self) -> None:
        if self.owner:
            self.comm.close()


class RocmBatchInvariantAllReduce(CollectiveBackend):
    """Fixed-order floating-point all-reduce for batch-invariant ROCm runs;
    integer sums are exact in any order and stay on RCCL."""

    name = "rocm_batch_invariant"
    lossy = False
    deterministic = True

    def __init__(self, group: ProcessGroup | None) -> None:
        self.group = group

    def feasible(self, op, inp, regime) -> bool:
        return op is ALL_REDUCE and inp.is_floating_point()

    def run(self, op, inp) -> torch.Tensor:
        from vllm.model_executor.determinism.batch_invariant import (
            all_reduce_batch_invariant,
        )

        return all_reduce_batch_invariant(inp, self.group)
