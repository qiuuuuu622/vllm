# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""All-reduce backends over the resources a `CudaCommunicator` creates.

The adapters for upstream's backends gate and run through the upstream
objects' own checks and calls, so they track upstream changes unmodified.
"""

from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.config.comm import CommConfig
from vllm.distributed.device_communicators.all_reduce_utils import (
    should_nccl_symm_mem_ag_rs,
)

from .backend import ALL_REDUCE, CollectiveBackend
from .pcie import PcieDmaAllReduce, PcieDmaShardedAllReduce, PcieIpcAllReduce
from .rocm import AiterAllReduce, QuickReduceAllReduce
from .selector import CollectiveSelector

if TYPE_CHECKING:
    from ..cuda_communicator import CudaCommunicator
    from ..custom_all_reduce import CustomAllreduce
    from ..flashinfer_all_reduce import FlashInferAllReduce as FlashInferComm
    from ..pynccl import PyNcclCommunicator
    from ..symm_mem import SymmMemCommunicator


class NcclAllReduce(CollectiveBackend):
    """PyNCCL all-reduce."""

    name = "nccl"
    deterministic = False
    upstream = True

    def __init__(self, comm: "PyNcclCommunicator") -> None:
        self.comm = comm

    def feasible(self, op, inp, regime) -> bool:
        return op is ALL_REDUCE and not self.comm.disabled

    def run(self, op, inp) -> torch.Tensor:
        out = self.comm.all_reduce(inp)
        assert out is not None
        return out


class NcclSymmMemAllReduce(CollectiveBackend):
    """NCCL all-reduce on symmetric (NVLS) memory, through staging copies."""

    name = "nccl_symm_mem"
    deterministic = False
    upstream = True

    def __init__(self, comm: "PyNcclCommunicator") -> None:
        self.comm = comm

    def feasible(self, op, inp, regime) -> bool:
        return (
            op is ALL_REDUCE and not self.comm.disabled and should_nccl_symm_mem_ag_rs()
        )

    def run(self, op, inp) -> torch.Tensor:
        return torch.ops.vllm.all_reduce_symmetric_with_copy(inp)


class FlashInferAllReduce(CollectiveBackend):
    """FlashInfer's standalone all-reduce (MNNVL or TRT-LLM Lamport kernels,
    one-shot or two-shot by size as FlashInfer decides)."""

    name = "flashinfer"
    deterministic = False
    upstream = True

    def __init__(self, comm: "FlashInferComm") -> None:
        self.comm = comm

    def feasible(self, op, inp, regime) -> bool:
        # The first accepted shape creates the workspace, collectively.
        return (
            op is ALL_REDUCE
            and not self.comm.disabled
            and self.comm.should_use_fi_ar(inp)
        )

    def run(self, op, inp) -> torch.Tensor:
        return self.comm.all_reduce(inp)


class CustomAllReduce(CollectiveBackend):
    """vLLM's custom IPC all-reduce; one-stage below the kernel's size
    switch, two-stage above it. Sums in rank order at every size."""

    name = "custom"
    deterministic = True
    upstream = True

    def __init__(self, comm: "CustomAllreduce") -> None:
        self.comm = comm

    def feasible(self, op, inp, regime) -> bool:
        return (
            op is ALL_REDUCE
            and not self.comm.disabled
            and self.comm.should_custom_ar(inp)
        )

    def breakpoints(self, op) -> tuple[int, ...]:
        # `CustomAllreduce::allreduce` in csrc/custom_all_reduce.cuh.
        comm = self.comm
        if comm.disabled or comm.world_size == 2 or not comm.fully_connected:
            return ()
        return (512 << 10,) if comm.world_size <= 4 else (256 << 10,)

    def run(self, op, inp) -> torch.Tensor:
        out = self.comm.custom_all_reduce(inp)
        assert out is not None
        return out


class TorchSymmMemAllReduce(CollectiveBackend):
    """PyTorch symmetric-memory all-reduce (multimem or two-shot)."""

    name = "torch_symm_mem"
    deterministic = False
    upstream = True

    def __init__(self, comm: "SymmMemCommunicator") -> None:
        self.comm = comm

    def feasible(self, op, inp, regime) -> bool:
        return op is ALL_REDUCE and self.comm.should_use_symm_mem(inp)

    def run(self, op, inp) -> torch.Tensor:
        out = self.comm.all_reduce(inp)
        assert out is not None
        return out


def build_all_reduce_selector(
    comm: "CudaCommunicator", config: CommConfig
) -> CollectiveSelector:
    """The all-reduce backends over `comm`'s resources, in the priority order
    of upstream's dispatch chain with the PCIe DMA ring where the fork runs it.

    The communicator builds them before warmup sets up the PCIe IPC workspace
    and resolves its codec, so the INT8 IPC codec is registered wherever
    `config.lossy_all_reduce` requests it and becomes feasible once the
    workspace codec resolves to `"int8"` or `"auto"`."""
    backends: list[CollectiveBackend] = []
    pynccl = comm.pynccl_comm
    if pynccl is not None:
        backends.append(NcclSymmMemAllReduce(pynccl))
    if comm.qr_comm is not None and not comm.qr_comm.disabled:
        backends.append(QuickReduceAllReduce(comm.qr_comm))
    ipc = comm.fi_pcie_ipc_ar_comm
    if ipc is not None and not ipc.disabled:
        if config.lossy_all_reduce:
            backends.append(PcieIpcAllReduce(ipc, "int8"))
        backends.append(PcieIpcAllReduce(ipc, "bf16"))
    if comm.fi_ar_comm is not None:
        backends.append(FlashInferAllReduce(comm.fi_ar_comm))
    if comm.use_aiter_allreduce and comm.aiter_ar_comm is not None:
        backends.append(AiterAllReduce(comm.aiter_ar_comm))
    if comm.ca_comm is not None:
        backends.append(CustomAllReduce(comm.ca_comm))
    if comm.symm_mem_comm is not None:
        backends.append(TorchSymmMemAllReduce(comm.symm_mem_comm))
    ring = comm.pcie.dma_ring
    if ring is not None and not ring.disabled:
        if comm._owns_pcie_dma_ring and ring.all_reduce_min_bytes > 0:
            backends.append(PcieDmaAllReduce(comm.pcie))
        if ring.sharded_min_bytes > 0:
            backends.append(PcieDmaShardedAllReduce(comm.pcie))
    if pynccl is not None:
        backends.append(NcclAllReduce(pynccl))
    return CollectiveSelector(backends, require_deterministic=envs.VLLM_BATCH_INVARIANT)
