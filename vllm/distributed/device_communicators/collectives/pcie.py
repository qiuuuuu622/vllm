# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""All-reduce backends for PCIe-only GPU groups: FlashInfer CUDA IPC and the
FlashInfer B12X copy-engine ring."""

from typing import TYPE_CHECKING

import torch

from vllm.distributed.device_communicators.pcie_transport import (
    PcieCollectiveRouter,
    TransportContext,
)
from vllm.logger import init_logger

from .backend import ALL_REDUCE, CollectiveBackend

if TYPE_CHECKING:
    from ..flashinfer_pcie_ipc_all_reduce import FlashInferPcieIpcAllReduce

logger = init_logger(__name__)

# The smallest all-reduce the PCIe DMA ring prepares for. Below it the
# copy-engine launch loses to NCCL LL on PRO 6000 TP8 decode, where it was
# tuned; the calibration curve or the cost model decides above it.
PCIE_DMA_ALL_REDUCE_MIN_BYTES = 512 << 10


class PcieIpcAllReduce(CollectiveBackend):
    """FlashInfer PCIe CUDA-IPC all-reduce with one wire codec.

    The BF16 and INT8 codecs share one workspace, which serves one stream at a
    time, so dual-batch-overlap steps never take it. The workspace and its
    codec come from warmup, after the selector was built, so feasibility reads
    the resolved codec on every call. Upstream's chain reaches it through
    `FlashInferPcieIpcAllReduce.should_use`, whose startup envelope picks the
    codec.
    """

    deterministic = False
    upstream = True

    def __init__(self, comm: "FlashInferPcieIpcAllReduce", codec: str) -> None:
        # Deferred: the module imports flashinfer.comm, which initializes CUDA.
        from .. import flashinfer_pcie_ipc_all_reduce as pcie_ipc

        self.comm = comm
        self.codec = codec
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

    def breakpoints(self, op) -> tuple[int, ...]:
        return self._breakpoints

    def run(self, op, inp) -> torch.Tensor:
        workspace = self.comm.workspace
        assert workspace is not None
        if self.comm.ar_codec == "bf16":
            return workspace.all_reduce(inp)
        return workspace.all_reduce(inp, codec=self.codec)

    def prepare(self, op, sample) -> None:
        self.comm.prepare_for_cudagraph_capture(sample.shape[0], None)


class PcieDmaAllReduce(CollectiveBackend):
    """All-reduce on the FlashInfer B12X PCIe copy-engine ring, with a BF16
    or INT8 all-gather leg. A ring that fails leaves the call to NCCL."""

    deterministic = False
    upstream = False

    def __init__(self, router: PcieCollectiveRouter) -> None:
        assert router.dma_ring is not None
        self.router = router
        self.ring = router.dma_ring
        codec = self.ring.ar_codec
        self.name = "pcie_dma" if codec == "bf16" else f"pcie_dma_{codec}"

    def feasible(self, op, inp, regime) -> bool:
        return op is ALL_REDUCE and self.ring.should_use(inp)

    def preferred_by_tables(self, op, inp, regime) -> bool:
        return self.router.use_dma_all_reduce(inp, regime.transport_context)

    def run(self, op, inp) -> torch.Tensor | None:
        eager_replay = (
            TransportContext.current() is TransportContext.SM_CONTENDED_DBO
            or self.ring.should_use_eager_replay(inp)
        )
        try:
            return self.ring.all_reduce(inp, use_eager_replay=eager_replay)
        except (RuntimeError, ValueError) as exc:
            logger.warning_once(
                "PCIe DMA all_reduce failed for shape=%s dtype=%s (%s); "
                "falling back to NCCL.",
                tuple(inp.shape),
                inp.dtype,
                exc,
            )
            return None


class PcieDmaShardedAllReduce(CollectiveBackend):
    """Eager all-reduce as a copy-engine ring reduce-scatter and all-gather of
    BF16 words. A ring that fails leaves the call to NCCL."""

    name = "pcie_dma_rs_ag"
    deterministic = False
    upstream = False

    def __init__(self, router: PcieCollectiveRouter) -> None:
        assert router.dma_ring is not None
        self.router = router
        self.ring = router.dma_ring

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

    def run(self, op, inp) -> torch.Tensor | None:
        try:
            shard = self.ring.reduce_scatter(inp.reshape(-1))
            return self.ring.all_gather(shard).view(inp.shape)
        except (RuntimeError, ValueError) as exc:
            logger.warning_once(
                "PCIe DMA sharded all_reduce failed for shape=%s dtype=%s "
                "(%s); falling back to NCCL.",
                tuple(inp.shape),
                inp.dtype,
                exc,
            )
            return None
