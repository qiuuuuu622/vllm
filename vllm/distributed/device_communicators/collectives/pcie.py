# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""All-reduce backends for PCIe-only GPU groups: FlashInfer CUDA IPC and the
FlashInfer B12X copy-engine ring."""

from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING

import torch

from vllm.distributed.device_communicators.pcie_transport import (
    PcieCollectiveRouter,
    TransportContext,
)

from .backend import CollectiveBackend, CollectiveOp

if TYPE_CHECKING:
    from ..flashinfer_pcie_ipc_all_reduce import FlashInferPcieIpcAllReduce

ALL_REDUCE = CollectiveOp.ALL_REDUCE
# The smallest all-reduce the PCIe DMA ring prepares for. Below it the
# copy-engine launch loses to NCCL LL on PRO 6000 TP8 decode, where it was
# tuned; the calibration curve or the cost model decides above it.
PCIE_DMA_ALL_REDUCE_MIN_BYTES = 512 << 10


class PcieIpcAllReduce(CollectiveBackend):
    """FlashInfer PCIe CUDA-IPC all-reduce with one wire codec.

    The BF16 and INT8 codecs share one workspace, which the BF16 backend owns
    in the group that created it. The workspace serves one stream at a time,
    so dual-batch-overlap steps never take it.
    """

    deterministic = False

    def __init__(
        self, comm: "FlashInferPcieIpcAllReduce", codec: str, *, owner: bool
    ) -> None:
        # Deferred: the module imports flashinfer.comm, which initializes CUDA.
        from .. import flashinfer_pcie_ipc_all_reduce as pcie_ipc

        self.comm = comm
        self.codec = codec
        self.owner = owner
        self.lossy = codec != "bf16"
        self.name = "pcie_ipc" if codec == "bf16" else f"pcie_ipc_{codec}"
        self._stream_compatible = pcie_ipc._stream_compatible
        # FlashInfer's TP8 UNSTAGED -> STAGED -> STAGED_RING switches.
        self._breakpoints = (
            (
                pcie_ipc._PCIE_IPC_TP8_UNSTAGED_MAX_BYTES,
                pcie_ipc._PCIE_IPC_TP8_STAGED_RING_ONLY_BYTES,
            )
            if comm.world_size == 8
            else ()
        )

    def feasible(self, op, inp, regime) -> bool:
        comm = self.comm
        workspace = comm.workspace
        if (
            op is not ALL_REDUCE
            or regime.sm_contended
            or comm.disabled
            or workspace is None
            or not inp.is_cuda
            or not inp.is_contiguous()
            or inp.dim() != 2
            or inp.dtype != comm.dtype
            or inp.shape[0] <= 0
            or inp.shape[1] not in comm.widths
            or not self._stream_compatible(workspace, comm.device)
        ):
            return False
        if comm.ar_codec == "bf16":
            return self.codec == "bf16" and bool(workspace.supports(inp))
        return bool(workspace.supports(inp, codec=self.codec))

    def preferred_by_tables(self, op, inp, regime) -> bool:
        comm = self.comm
        return (
            comm.should_use(inp, context=regime.transport_context)
            and comm._resolve_dispatch_codec(inp) == self.codec
        )

    def breakpoints(self, op) -> tuple[int, ...]:
        return self._breakpoints

    def run(self, op, inp) -> torch.Tensor:
        workspace = self.comm.workspace
        assert workspace is not None
        if self.comm.ar_codec == "bf16":
            return workspace.all_reduce(inp)
        return workspace.all_reduce(inp, codec=self.codec)

    def prepare(self, op, sample) -> None:
        if self.owner:
            self.comm.prepare_for_cudagraph_capture(sample.shape[0], None)

    def capture(self) -> AbstractContextManager[None]:
        return self.comm.capture() if self.owner else nullcontext()

    def destroy(self) -> None:
        if self.owner:
            self.comm.destroy()


class PcieDmaAllReduce(CollectiveBackend):
    """All-reduce on the FlashInfer B12X PCIe copy-engine ring, with a BF16
    or INT8 all-gather leg."""

    deterministic = False

    def __init__(self, router: PcieCollectiveRouter, *, owner: bool) -> None:
        assert router.dma_ring is not None
        self.router = router
        self.ring = router.dma_ring
        self.owner = owner
        self.lossy = self.ring.ar_codec != "bf16"
        self.name = f"pcie_dma_{self.ring.ar_codec}" if self.lossy else "pcie_dma"

    def feasible(self, op, inp, regime) -> bool:
        return op is ALL_REDUCE and self.ring.should_use(inp)

    def preferred_by_tables(self, op, inp, regime) -> bool:
        return self.router.use_dma_all_reduce(inp, regime.transport_context)

    def run(self, op, inp) -> torch.Tensor:
        eager_replay = (
            TransportContext.current() is TransportContext.SM_CONTENDED_DBO
            or self.ring.should_use_eager_replay(inp)
        )
        return self.ring.all_reduce(inp, use_eager_replay=eager_replay)

    def destroy(self) -> None:
        if self.owner:
            self.ring.destroy()


class PcieDmaShardedAllReduce(CollectiveBackend):
    """Eager all-reduce as a copy-engine ring reduce-scatter and all-gather of
    BF16 words."""

    name = "pcie_dma_rs_ag"
    deterministic = False

    def __init__(self, router: PcieCollectiveRouter, *, owner: bool) -> None:
        assert router.dma_ring is not None
        self.router = router
        self.ring = router.dma_ring
        self.owner = owner
        self.lossy = bool(self.ring.rs_codec)

    def feasible(self, op, inp, regime) -> bool:
        return (
            op is ALL_REDUCE
            and not regime.graph
            and self.ring.supports_sharded(inp, inp.numel(), min_bytes=1)
        )

    def preferred_by_tables(self, op, inp, regime) -> bool:
        context = regime.transport_context
        return all(
            self.router.use_dma(inp, inp.numel(), sharded_op, context)
            for sharded_op in ("all_gather", "reduce_scatter")
        )

    def run(self, op, inp) -> torch.Tensor:
        shard = self.ring.reduce_scatter(inp.reshape(-1))
        return self.ring.all_gather(shard).view(inp.shape)

    def destroy(self) -> None:
        if self.owner:
            self.ring.destroy()
