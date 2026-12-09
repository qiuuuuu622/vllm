# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""All-reduce backends over the resources a `CudaCommunicator` creates."""

from contextlib import AbstractContextManager
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

import vllm.envs as envs
from vllm.config.comm import CommConfig
from vllm.distributed.device_communicators.all_reduce_utils import (
    NCCL_SYMM_MEM_ALL_REDUCE_CONFIG,
    should_nccl_symm_mem_allreduce,
)
from vllm.distributed.device_communicators.pynccl_allocator import (
    is_symmetric_memory_enabled,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform

from .backend import CollectiveBackend, CollectiveOp
from .pcie import PcieDmaAllReduce, PcieDmaShardedAllReduce, PcieIpcAllReduce
from .rocm import AiterAllReduce, QuickReduceAllReduce, RocmBatchInvariantAllReduce
from .selector import CollectiveSelector

if TYPE_CHECKING:
    from ..cuda_communicator import CudaCommunicator
    from ..custom_all_reduce import CustomAllreduce
    from ..flashinfer_all_reduce import FlashInferAllReduce as FlashInferComm
    from ..pynccl import PyNcclCommunicator
    from ..symm_mem import SymmMemCommunicator

logger = init_logger(__name__)

ALL_REDUCE = CollectiveOp.ALL_REDUCE


class NcclAllReduce(CollectiveBackend):
    """PyNCCL all-reduce; owns the PyNCCL communicator's lifecycle."""

    name = "nccl"
    lossy = False
    deterministic = False

    def __init__(self, comm: "PyNcclCommunicator") -> None:
        self.comm = comm

    def feasible(self, op, inp, regime) -> bool:
        return op is ALL_REDUCE and not self.comm.disabled

    def run(self, op, inp) -> torch.Tensor:
        out = self.comm.all_reduce(inp)
        assert out is not None
        return out

    def suspend(self) -> None:
        self.comm.suspend()

    def resume(self) -> None:
        self.comm.resume()

    def destroy(self) -> None:
        self.comm.destroy()


class TorchDistributedAllReduce(CollectiveBackend):
    """`torch.distributed` all-reduce, for groups without PyNCCL."""

    name = "torch_distributed"
    lossy = False
    deterministic = False

    def __init__(self, group: ProcessGroup | None) -> None:
        self.group = group

    def feasible(self, op, inp, regime) -> bool:
        return op is ALL_REDUCE

    def run(self, op, inp) -> torch.Tensor:
        out = inp.clone()
        dist.all_reduce(out, group=self.group)
        return out


def nccl_symm_mem_all_reduce_enabled(world_size: int) -> bool:
    """The size-independent conditions of `should_nccl_symm_mem_allreduce`."""
    config = NCCL_SYMM_MEM_ALL_REDUCE_CONFIG
    return (
        is_symmetric_memory_enabled()
        and not envs.VLLM_BATCH_INVARIANT
        and world_size >= config["min_world_size"]
        and (
            world_size in config["custom_ar_preferred_ranges"]
            or world_size > config["always_use_above_world_size"]
        )
    )


class NcclSymmMemAllReduce(CollectiveBackend):
    """NCCL all-reduce on symmetric (NVLS) memory, through staging copies."""

    name = "nccl_symm_mem"
    lossy = False
    deterministic = False

    def __init__(
        self, comm: "PyNcclCommunicator", flashinfer: "FlashInferAllReduce | None"
    ) -> None:
        self.comm = comm
        self.flashinfer = flashinfer

    def feasible(self, op, inp, regime) -> bool:
        return op is ALL_REDUCE and not self.comm.disabled

    def preferred_by_tables(self, op, inp, regime) -> bool:
        # The tables leave every size FlashInfer accepts to FlashInfer.
        if self.flashinfer is not None and self.flashinfer.feasible(op, inp, regime):
            return False
        return should_nccl_symm_mem_allreduce(self.comm.world_size, inp)

    def run(self, op, inp) -> torch.Tensor:
        return torch.ops.vllm.all_reduce_symmetric_with_copy(inp)


class FlashInferAllReduce(CollectiveBackend):
    """FlashInfer's standalone all-reduce (MNNVL or TRT-LLM Lamport kernels,
    one-shot or two-shot by size as FlashInfer decides)."""

    name = "flashinfer"
    lossy = False
    deterministic = False

    def __init__(self, comm: "FlashInferComm") -> None:
        self.comm = comm

    def feasible(self, op, inp, regime) -> bool:
        # The first accepted shape creates the workspace, collectively.
        return op is ALL_REDUCE and self.comm.should_use_fi_ar(inp)

    def run(self, op, inp) -> torch.Tensor:
        return self.comm.all_reduce(inp)

    def destroy(self) -> None:
        self.comm.destroy()


class CustomAllReduce(CollectiveBackend):
    """vLLM's custom IPC all-reduce; one-stage below the kernel's size
    switch, two-stage above it. Sums in rank order at every size."""

    name = "custom"
    lossy = False
    deterministic = True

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

    def capture(self) -> AbstractContextManager[None]:
        return self.comm.capture()


class TorchSymmMemAllReduce(CollectiveBackend):
    """PyTorch symmetric-memory all-reduce (multimem or two-shot)."""

    name = "torch_symm_mem"
    lossy = False
    deterministic = False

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
    of the tuned tables, with the policy `config` sets."""
    backends: list[CollectiveBackend] = []
    pynccl = comm.pynccl_comm
    flashinfer = (
        FlashInferAllReduce(comm.fi_ar_comm) if comm.fi_ar_comm is not None else None
    )
    if pynccl is not None and nccl_symm_mem_all_reduce_enabled(comm.world_size):
        backends.append(NcclSymmMemAllReduce(pynccl, flashinfer))
    if comm.qr_comm is not None and not comm.qr_comm.disabled:
        backends.append(QuickReduceAllReduce(comm.qr_comm))
    ipc = comm.fi_pcie_ipc_ar_comm
    if ipc is not None and not ipc.disabled:
        if config.lossy_all_reduce:
            backends.append(PcieIpcAllReduce(ipc, "int8", owner=False))
        owner = comm._owns_fi_pcie_ipc_comms
        backends.append(PcieIpcAllReduce(ipc, "bf16", owner=owner))
    if flashinfer is not None:
        backends.append(flashinfer)
    if comm.use_aiter_allreduce and comm.aiter_ar_comm is not None:
        owner = comm._owns_aiter_ar_comm
        backends.append(AiterAllReduce(comm.aiter_ar_comm, owner=owner))
    if comm.ca_comm is not None:
        backends.append(CustomAllReduce(comm.ca_comm))
    if envs.VLLM_BATCH_INVARIANT and current_platform.is_rocm():
        backends.append(RocmBatchInvariantAllReduce(comm.device_group))
    if comm.symm_mem_comm is not None:
        backends.append(TorchSymmMemAllReduce(comm.symm_mem_comm))
    ring = comm.pcie.dma_ring
    if ring is not None and not ring.disabled:
        owns_ring = comm._owns_pcie_dma_ring
        if owns_ring and ring.all_reduce_min_bytes > 0:
            backends.append(PcieDmaAllReduce(comm.pcie, owner=True))
            owns_ring = False
        if ring.sharded_min_bytes > 0:
            backends.append(PcieDmaShardedAllReduce(comm.pcie, owner=owns_ring))
    fallback: CollectiveBackend
    if pynccl is not None:
        fallback = NcclAllReduce(pynccl)
        backends.append(fallback)
        if pynccl.disabled:
            fallback = TorchDistributedAllReduce(comm.device_group)
    else:
        fallback = TorchDistributedAllReduce(comm.device_group)
    selector = CollectiveSelector(
        backends,
        fallback,
        allow_lossy=config.lossy_all_reduce,
        require_deterministic=envs.VLLM_BATCH_INVARIANT,
    )
    if comm.world_size > 1:
        logger.info_once(
            "All-reduce backends of group '%s' in table priority: %s (selection: %s).",
            comm.unique_name or "<unnamed>",
            ", ".join(b.name for b in selector.candidates),
            config.all_reduce_selection,
            scope="global",
        )
    return selector
