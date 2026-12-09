# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PCIe collective routing for idle and compute-contended SMs."""

from collections.abc import Mapping
from enum import Enum, auto
from types import ModuleType
from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform

from .pcie_ipc_envelope import StrategyCurve

logger = init_logger(__name__)
_DMA_BYTE_ALIGN = 16


def _is_dma_aligned_bytes(
    tensor: torch.Tensor, *, align: int = _DMA_BYTE_ALIGN
) -> bool:
    """Whether a tensor's raw storage satisfies PCIe DMA alignment and dtype."""
    return bool(
        not tensor.dtype.is_complex
        and tensor.is_contiguous()
        and tensor.nbytes > 0
        and tensor.nbytes % align == 0
        and (tensor.storage_offset() * tensor.element_size()) % align == 0
        and tensor.data_ptr() % align == 0
    )


if TYPE_CHECKING:
    from .flashinfer_pcie_ipc_all_reduce import (
        FlashInferPcieIpcAllGather,
        FlashInferPcieIpcAllReduce,
    )
    from .pcie_dma_ring import PcieDmaRing

_ubatching_mod: ModuleType | None = None
_TORCH_IS_CAPTURING = torch.cuda.is_current_stream_capturing


def _is_stream_capturing(inp: torch.Tensor) -> bool:
    fn = torch.cuda.is_current_stream_capturing
    if inp.is_cuda or fn is not _TORCH_IS_CAPTURING:
        return bool(fn())
    return False


class TransportContext(Enum):
    SM_FREE = auto()
    SM_CONTENDED_DBO = auto()

    @classmethod
    def current(cls) -> "TransportContext":
        global _ubatching_mod
        mod = _ubatching_mod
        if mod is None:
            from vllm.v1.worker import ubatching

            _ubatching_mod = ubatching
            mod = ubatching
        return cls.SM_CONTENDED_DBO if mod.dbo_enabled() else cls.SM_FREE


def dma_ring_wins(
    full_bytes: int,
    minimum_bytes: int,
    curve: StrategyCurve[str] | None,
    context: TransportContext,
    *,
    allow_subfloor: bool = False,
    subfloor_bytes: int = 256 << 10,
) -> bool:
    """Apply the idle calibration or the compute-contended DMA floor."""
    floor = min(minimum_bytes, subfloor_bytes) if allow_subfloor else minimum_bytes
    if minimum_bytes <= 0 or full_bytes < floor:
        return False
    return (
        context is TransportContext.SM_CONTENDED_DBO
        or curve is None
        or curve.lookup(max(full_bytes, minimum_bytes)) == "dma_ring"
    )


def dma_shard_capacities(
    hidden: int, tokens: int, world_size: int, min_bytes: int, max_bytes: int
) -> tuple[int, ...]:
    """BF16 replay capacities with bounded padding on every ring hop."""
    rows = -(-tokens // world_size)
    top = min(hidden * rows, max_bytes // (2 * world_size))
    floor = max(256, min_bytes // (2 * world_size))
    capacities = {hidden * n for n in range(64, rows + 64, 64)}
    for step, limit in ((64 << 10, 2 << 20), (128 << 10, 4 << 20), (256 << 10, top)):
        lo = max(step, -(-floor // step) * step)
        capacities.update(range(lo, min(limit, top) + 1, step))
    return tuple(sorted(n for n in capacities if n <= top))


class PcieCollectiveRouter:
    """Select IPC or copy-engine DMA; callers own the generic fallback/lifecycle."""

    def __init__(
        self,
        world_size: int,
        dma_ring: "PcieDmaRing | None" = None,
        ipc_all_reduce: "FlashInferPcieIpcAllReduce | None" = None,
        ipc_all_gather: "FlashInferPcieIpcAllGather | None" = None,
        *,
        dbo_small_all_gather: Any = None,
        dbo_ag_subfloor_bytes: int = 0,
    ) -> None:
        self.world_size = world_size
        self.dma_ring = dma_ring
        self.ipc_all_reduce = ipc_all_reduce
        self.ipc_all_gather = ipc_all_gather
        self.dbo_small_all_gather = dbo_small_all_gather
        self.dbo_ag_subfloor_bytes = max(0, int(dbo_ag_subfloor_bytes))

    @property
    def has_ipc(self) -> bool:
        return (
            self.ipc_all_reduce is not None or self.ipc_all_gather is not None
        ) and not current_platform.is_rocm()

    @property
    def enabled(self) -> bool:
        return (
            self.dma_ring is not None
            or self.has_ipc
            or (
                self.dbo_small_all_gather is not None and not current_platform.is_rocm()
            )
        )

    @staticmethod
    def _curve_for(ring: "PcieDmaRing", op: str) -> StrategyCurve[str] | None:
        curves = getattr(ring, "curves", None)
        return curves.get(op) if isinstance(curves, Mapping) else None

    def use_dma(
        self,
        inp: torch.Tensor,
        full_numel: int,
        op: str,
        context: TransportContext,
        *,
        allow_subfloor: bool = False,
        subfloor_bytes: int = 256 << 10,
    ) -> bool:
        ring = self.dma_ring
        if ring is None:
            return False
        subfloor = (
            allow_subfloor and op == "all_gather" and not _is_stream_capturing(inp)
        )
        return ring.supports_sharded(inp, full_numel, min_bytes=1) and dma_ring_wins(
            full_numel * 2,
            ring.sharded_min_bytes,
            self._curve_for(ring, op),
            context,
            allow_subfloor=subfloor,
            subfloor_bytes=subfloor_bytes,
        )

    def use_dma_all_reduce(self, inp: torch.Tensor, context: TransportContext) -> bool:
        """Whether `PcieDmaRing.all_reduce` should handle `inp` under `context`."""
        ring = self.dma_ring
        if ring is None:
            return False
        return ring.should_use(inp) and dma_ring_wins(
            inp.nbytes,
            ring.all_reduce_min_bytes,
            self._curve_for(ring, "all_reduce"),
            context,
        )

    def ipc_gather(
        self,
        inp: torch.Tensor,
        context: TransportContext,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if (
            not self.has_ipc
            or context is TransportContext.SM_CONTENDED_DBO
            or not inp.is_contiguous()
            or inp.numel() == 0
            or inp.dim() < 2
        ):
            return None
        shape = (inp.shape[0] * self.world_size, *inp.shape[1:])
        if out is not None and (
            not out.is_contiguous()
            or out.shape != shape
            or out.dtype != inp.dtype
            or out.device != inp.device
        ):
            return None
        shard = inp.view(inp.shape[0], -1)
        target = None if out is None else out.view(out.shape[0], -1)
        ar, ag = self.ipc_all_reduce, self.ipc_all_gather
        if ar is not None and ar.should_use_all_gather(shard, target, context=context):
            return ar.all_gather(shard, target).view(shape)
        if ag is not None and ag.should_use(shard, target, context=context):
            return ag.all_gather(shard, target).view(shape)
        return None

    def dbo_small_gather(
        self,
        inp: torch.Tensor,
        context: TransportContext,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Route small DBO all-gathers through a pluggable DBO-friendly
        transport (e.g. FlashInfer small-AG workspace) without affecting SM_FREE."""
        hook = self.dbo_small_all_gather
        if (
            hook is None
            or context is not TransportContext.SM_CONTENDED_DBO
            or current_platform.is_rocm()
            or not inp.is_contiguous()
            or inp.numel() == 0
            or inp.dim() < 1
        ):
            return None
        shape = (inp.shape[0] * self.world_size, *inp.shape[1:])
        if out is not None and (
            not out.is_contiguous()
            or out.shape != shape
            or out.dtype != inp.dtype
            or out.device != inp.device
        ):
            return None
        shard = inp.view(inp.shape[0], -1) if inp.dim() >= 2 else inp.unsqueeze(-1)
        target = (
            None
            if out is None
            else (out.view(out.shape[0], -1) if out.dim() >= 2 else out.unsqueeze(-1))
        )
        if hook.should_use(shard, target, context=context):
            return hook.all_gather(shard, target).view(shape)
        return None

    def _effective_ag_subfloor(
        self,
        context: TransportContext,
        allow_subfloor: bool,
        subfloor_bytes: int,
    ) -> tuple[bool, int]:
        dbo_subfloor = (
            context is TransportContext.SM_CONTENDED_DBO
            and self.dbo_ag_subfloor_bytes > 0
        )
        if allow_subfloor and dbo_subfloor:
            return True, min(subfloor_bytes, self.dbo_ag_subfloor_bytes)
        if dbo_subfloor:
            return True, self.dbo_ag_subfloor_bytes
        return allow_subfloor, subfloor_bytes

    def effective_ag_min_bytes(self, context: TransportContext) -> int:
        ring = self.dma_ring
        if ring is None or ring.sharded_min_bytes <= 0:
            return 0
        allow_subfloor, subfloor_bytes = self._effective_ag_subfloor(
            context, False, 256 << 10
        )
        if allow_subfloor:
            return min(ring.sharded_min_bytes, subfloor_bytes)
        return ring.sharded_min_bytes

    def can_dma_gather(
        self,
        inp: torch.Tensor,
        context: TransportContext,
        *,
        allow_subfloor: bool = False,
        subfloor_bytes: int = 256 << 10,
    ) -> bool:
        if self.dma_ring is None or inp.dim() == 0 or not _is_dma_aligned_bytes(inp):
            return False
        eff_allow, eff_subfloor = self._effective_ag_subfloor(
            context, allow_subfloor, subfloor_bytes
        )
        words = inp.reshape(-1).view(torch.uint8).view(torch.bfloat16)
        return self.use_dma(
            words,
            words.numel() * self.world_size,
            "all_gather",
            context,
            allow_subfloor=eff_allow,
            subfloor_bytes=eff_subfloor,
        )

    def _dma_gather_unchecked(
        self,
        inp: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if self.dma_ring is None or inp.dim() == 0 or not _is_dma_aligned_bytes(inp):
            return None
        shape = (inp.shape[0] * self.world_size, *inp.shape[1:])
        if out is None:
            out = inp.new_empty(shape)
        elif (
            out.shape != shape
            or out.dtype != inp.dtype
            or out.device != inp.device
            or not _is_dma_aligned_bytes(out)
        ):
            logger.warning_once(
                "Skipping PCIe DMA all_gather for unsupported/unaligned output "
                "buffer (shape=%s, dtype=%s, ptr=%#x); falling back to NCCL.",
                tuple(out.shape),
                out.dtype,
                out.data_ptr(),
            )
            return None
        try:
            self.dma_ring.all_gather(
                inp.reshape(-1).view(torch.uint8).view(torch.bfloat16),
                out=out.reshape(-1).view(torch.uint8).view(torch.bfloat16),
            )
        except (RuntimeError, ValueError) as exc:
            logger.warning_once(
                "PCIe DMA all_gather failed for shape=%s dtype=%s (%s); "
                "falling back to NCCL.",
                tuple(inp.shape),
                inp.dtype,
                exc,
            )
            return None
        return out

    def dma_gather(
        self,
        inp: torch.Tensor,
        context: TransportContext,
        out: torch.Tensor | None = None,
        *,
        allow_subfloor: bool = False,
        subfloor_bytes: int = 256 << 10,
    ) -> torch.Tensor | None:
        if not self.can_dma_gather(
            inp,
            context,
            allow_subfloor=allow_subfloor,
            subfloor_bytes=subfloor_bytes,
        ):
            return None
        return self._dma_gather_unchecked(inp, out)

    def all_gather(
        self,
        inp: torch.Tensor,
        context: TransportContext,
        out: torch.Tensor | None = None,
        *,
        allow_subfloor: bool = False,
    ) -> torch.Tensor | None:
        result = self.ipc_gather(inp, context, out)
        if result is not None:
            return result
        if (
            context is TransportContext.SM_CONTENDED_DBO
            and self.dbo_small_all_gather is not None
        ):
            full_bytes = inp.nbytes * self.world_size
            dma_floor = (
                self.dma_ring.sharded_min_bytes if self.dma_ring is not None else 0
            )
            if dma_floor <= 0 or full_bytes < dma_floor:
                result = self.dbo_small_gather(inp, context, out)
                if result is not None:
                    return result
        return self.dma_gather(
            inp,
            context,
            out,
            allow_subfloor=allow_subfloor,
        )

    def reduce_scatter(
        self, inp: torch.Tensor, context: TransportContext
    ) -> torch.Tensor | None:
        ar = self.ipc_all_reduce
        if (
            ar is not None
            and not envs.VLLM_BATCH_INVARIANT
            and not current_platform.is_rocm()
            and context is TransportContext.SM_FREE
            and inp.numel() > 0
            and inp.dim() >= 2
        ):
            shard = (
                inp if inp.dim() == 2 else inp.view(self.world_size * inp.shape[1], -1)
            )
            if ar.should_use_reduce_scatter(shard, context=context):
                return ar.reduce_scatter(shard).view(
                    (inp.shape[0] // self.world_size, *inp.shape[1:])
                )
        return self.dma_scatter(inp, context)

    def dma_scatter(
        self,
        inp: torch.Tensor,
        context: TransportContext,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if (
            inp.dim() == 0
            or inp.shape[0] % self.world_size != 0
            or not _is_dma_aligned_bytes(inp)
        ):
            return None
        expected_out_shape = (inp.shape[0] // self.world_size, *inp.shape[1:])
        if out is not None and (
            out.shape != expected_out_shape
            or out.dtype != inp.dtype
            or out.device != inp.device
            or not _is_dma_aligned_bytes(out)
        ):
            logger.warning_once(
                "Skipping PCIe DMA reduce_scatter for unsupported/unaligned "
                "output buffer (shape=%s, dtype=%s, ptr=%#x); falling back to "
                "NCCL.",
                tuple(out.shape),
                out.dtype,
                out.data_ptr(),
            )
            return None
        if self.use_dma(inp, inp.numel(), "reduce_scatter", context):
            assert self.dma_ring is not None
            try:
                return self.dma_ring.reduce_scatter(inp, out=out)
            except (RuntimeError, ValueError) as exc:
                logger.warning_once(
                    "PCIe DMA reduce_scatter failed for shape=%s dtype=%s (%s); "
                    "falling back to NCCL.",
                    tuple(inp.shape),
                    inp.dtype,
                    exc,
                )
                return None
        return None

    def all_reduce(
        self, inp: torch.Tensor, context: TransportContext, *, allow_quantized: bool
    ) -> torch.Tensor | None:
        ring = self.dma_ring
        if ring is None:
            return None
        if allow_quantized and self.use_dma_all_reduce(inp, context):
            try:
                return ring.all_reduce(
                    inp,
                    use_eager_replay=(
                        context is TransportContext.SM_CONTENDED_DBO
                        or ring.should_use_eager_replay(inp)
                    ),
                )
            except (RuntimeError, ValueError) as exc:
                logger.warning_once(
                    "PCIe DMA all_reduce failed for shape=%s dtype=%s (%s); "
                    "falling back to NCCL.",
                    tuple(inp.shape),
                    inp.dtype,
                    exc,
                )
                return None
        if _is_stream_capturing(inp):
            return None
        if all(
            self.use_dma(inp, inp.numel(), op, context)
            for op in ("all_gather", "reduce_scatter")
        ):
            try:
                shard = ring.reduce_scatter(inp.reshape(-1))
                return ring.all_gather(shard).view(inp.shape)
            except (RuntimeError, ValueError) as exc:
                logger.warning_once(
                    "PCIe DMA sharded all_reduce failed for shape=%s dtype=%s "
                    "(%s); falling back to NCCL.",
                    tuple(inp.shape),
                    inp.dtype,
                    exc,
                )
                return None
        return None
