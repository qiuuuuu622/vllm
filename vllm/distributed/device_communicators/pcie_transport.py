# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PCIe collective routing for idle and compute-contended SMs."""

import math
from collections.abc import Mapping, Sequence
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
_NONUNIFORM_AG_PACK_DMA_MAX_BYTES = 32 << 20
_COMPRESSED_RS_SHARD_ALIGN = 128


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
    ignore_curve: bool = False,
) -> bool:
    """Apply the idle calibration or the compute-contended DMA floor."""
    floor = min(minimum_bytes, subfloor_bytes) if allow_subfloor else minimum_bytes
    if minimum_bytes <= 0 or full_bytes < floor:
        return False
    return (
        ignore_curve
        or context is TransportContext.SM_CONTENDED_DBO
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
    steps: tuple[tuple[int, int], ...] = (
        (64 << 10, 2 << 20),
        (128 << 10, 4 << 20),
        (256 << 10, top),
    )
    if floor < (64 << 10):
        steps = ((16 << 10, 64 << 10), *steps)
    for step, limit in steps:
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
        ignore_curve: bool = False,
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
            ignore_curve=ignore_curve,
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
        # When a lossy BF16 AG codec (e.g. mxfp8_ring / fp4_ring) is active,
        # `curves["all_gather"]` was calibrated against that codec (including
        # quantize/dequantize overhead), whereas non-BF16 tensors (e.g. uint8
        # DCP indexer KV/topk gathers) run byte-exact uncompressed DMA via
        # `compressed=False`. Bypass the lossy codec curve so lossless raw-byte
        # gathers do not erroneously fall back to NCCL RING.
        is_raw_uncompressed = (
            bool(getattr(self.dma_ring, "ag_codec", ""))
            and inp.dtype != torch.bfloat16
        )
        words = inp.reshape(-1).view(torch.uint8).view(torch.bfloat16)
        return self.use_dma(
            words,
            words.numel() * self.world_size,
            "all_gather",
            context,
            allow_subfloor=eff_allow,
            subfloor_bytes=eff_subfloor,
            ignore_curve=is_raw_uncompressed,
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
        ag_codec = getattr(self.dma_ring, "ag_codec", "")
        is_bf16 = inp.dtype == torch.bfloat16
        try:
            if ag_codec:
                # Only genuine BF16 tensors may use compressed AG codecs;
                # reinterpreted FP8/INT32/UINT8 buffers MUST stay byte-exact.
                if is_bf16:
                    self.dma_ring.all_gather(inp, out=out, compressed=True)
                else:
                    self.dma_ring.all_gather(
                        inp.reshape(-1).view(torch.uint8).view(torch.bfloat16),
                        out=out.reshape(-1).view(torch.uint8).view(torch.bfloat16),
                        compressed=False,
                    )
            else:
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

    def ipc_scatter(
        self,
        inp: torch.Tensor,
        context: TransportContext,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        ar = self.ipc_all_reduce
        if (
            ar is None
            or envs.VLLM_BATCH_INVARIANT
            or current_platform.is_rocm()
            or context is not TransportContext.SM_FREE
            or not inp.is_contiguous()
            or inp.numel() == 0
            or inp.dim() < 2
            or inp.shape[0] % self.world_size != 0
        ):
            return None
        out_shape = (inp.shape[0] // self.world_size, *inp.shape[1:])
        if out is not None and (
            not out.is_contiguous()
            or out.shape != out_shape
            or out.dtype != inp.dtype
            or out.device != inp.device
        ):
            return None
        shard = inp if inp.dim() == 2 else inp.view(inp.shape[0], -1)
        if not ar.should_use_reduce_scatter(shard, context=context):
            return None
        if out is None:
            return ar.reduce_scatter(shard).view(out_shape)
        target = out if out.dim() == 2 else out.view(out.shape[0], -1)
        ar.reduce_scatter(shard, target)
        return out

    def reduce_scatter(
        self,
        inp: torch.Tensor,
        context: TransportContext,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        result = self.ipc_scatter(inp, context, out)
        if result is not None:
            return result
        return self.dma_scatter(inp, context, out)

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

    def _ipc_allows_gather_row_bytes(
        self, row_bytes: int, rows: int, device: torch.device
    ) -> bool:
        if not self.has_ipc or row_bytes <= 0 or rows <= 0:
            return False
        ag = self.ipc_all_gather
        if ag is not None and getattr(ag, "device", None) == device:
            allows_fn = getattr(ag, "allows_gather_row_bytes", None)
            if callable(allows_fn) and allows_fn(row_bytes, rows):
                return True
        return False

    def pad_nonuniform_gather_rows(
        self,
        tensors: Sequence[torch.Tensor],
        sizes: Sequence[int],
        context: TransportContext,
    ) -> int | None:
        """Collective-deterministic decision returning uniform `pad_rows` for
        padded PCIe IPC / DMA `all_gatherv`, or `None` to fall back.

        Depends strictly on collective-identical metadata (`sizes`, per-tensor
        `dtype`/`shape[1:]`/`device`, `context`, and backend limits) — never
        on rank-local `shape[0]` or storage layout — so all ranks agree.
        """
        ring = self.dma_ring
        dma_ready = (
            ring is not None and not ring.disabled and ring.sharded_min_bytes > 0
        )
        ipc_ready = (
            self.has_ipc
            and context is TransportContext.SM_FREE
            and self.ipc_all_gather is not None
            and not getattr(self.ipc_all_gather, "disabled", True)
            and getattr(self.ipc_all_gather, "workspace", None) is not None
        )
        if (
            not envs.VLLM_PCIE_DMA_PAD_NONUNIFORM_AG_RS
            or envs.VLLM_BATCH_INVARIANT
            or (not dma_ready and not ipc_ready)
            or not tensors
            or len(sizes) != self.world_size
            or any(s < 0 for s in sizes)
        ):
            return None
        total_rows = sum(sizes)
        max_s = max(sizes, default=0)
        if total_rows <= 0 or max_s <= 0:
            return None

        target_device = (
            ring.device
            if dma_ready and ring is not None
            else getattr(self.ipc_all_gather, "device", None)
        )
        row_bytes_list: list[int] = []
        row_align = 1
        for t in tensors:
            if t.dim() < 1 or t.device != target_device or t.dtype.is_complex:
                return None
            rb = math.prod(t.shape[1:]) * t.element_size()
            if rb <= 0:
                return None
            row_bytes_list.append(rb)
            row_align = math.lcm(
                row_align, _DMA_BYTE_ALIGN // math.gcd(rb, _DMA_BYTE_ALIGN)
            )

        pad_rows = ((max_s + row_align - 1) // row_align) * row_align
        max_ratio = envs.VLLM_PCIE_DMA_PAD_NONUNIFORM_MAX_RATIO
        if max_ratio > 0.0 and pad_rows * self.world_size > max_ratio * total_rows:
            return None

        packed_rb = (
            sum((rb + _DMA_BYTE_ALIGN - 1) & -_DMA_BYTE_ALIGN for rb in row_bytes_list)
            if len(tensors) > 1
            else row_bytes_list[0]
        )
        if ipc_ready and (
            any(
                self._ipc_allows_gather_row_bytes(rb, pad_rows, target_device)
                for rb in row_bytes_list
            )
            or (
                len(tensors) > 1
                and self._ipc_allows_gather_row_bytes(
                    packed_rb, pad_rows, target_device
                )
            )
        ):
            return pad_rows

        if not dma_ready or ring is None:
            return None
        max_bytes = ring.max_numel * 2
        curve = self._curve_for(ring, "all_gather")
        eff_allow, eff_subfloor = self._effective_ag_subfloor(context, False, 256 << 10)
        allow_sub = eff_allow and not _is_stream_capturing(tensors[0])

        any_dma = any(
            (full_b := pad_rows * rb * self.world_size) <= max_bytes
            and dma_ring_wins(
                full_b,
                ring.sharded_min_bytes,
                curve,
                context,
                allow_subfloor=allow_sub,
                subfloor_bytes=eff_subfloor,
            )
            for rb in row_bytes_list
        )
        if not any_dma and len(tensors) > 1:
            packed_bytes = pad_rows * packed_rb * self.world_size
            any_dma = (
                packed_bytes <= _NONUNIFORM_AG_PACK_DMA_MAX_BYTES
                and packed_bytes <= max_bytes
                and dma_ring_wins(
                    packed_bytes,
                    ring.sharded_min_bytes,
                    curve,
                    context,
                    allow_subfloor=allow_sub,
                    subfloor_bytes=eff_subfloor,
                )
            )
        return pad_rows if any_dma else None

    def pad_nonuniform_scatter_rows(
        self,
        inp: torch.Tensor,
        sizes: Sequence[int],
        context: TransportContext,
    ) -> int | None:
        """Collective-deterministic decision returning uniform `pad_rows` for
        zero-padded PCIe IPC / DMA `reduce_scatterv`, or `None` to fall back."""
        ring = self.dma_ring
        dma_ready = (
            ring is not None and not ring.disabled and ring.sharded_min_bytes > 0
        )
        ar = self.ipc_all_reduce
        ipc_ready = (
            ar is not None
            and not current_platform.is_rocm()
            and context is TransportContext.SM_FREE
            and not getattr(ar, "disabled", True)
            and getattr(ar, "rs_workspace", None) is not None
        )
        if (
            not envs.VLLM_PCIE_DMA_PAD_NONUNIFORM_AG_RS
            or envs.VLLM_BATCH_INVARIANT
            or (not dma_ready and not ipc_ready)
            or inp.dim() < 1
            or inp.dtype != torch.bfloat16
            or len(sizes) != self.world_size
            or any(s < 0 for s in sizes)
        ):
            return None
        target_device = (
            ring.device
            if dma_ready and ring is not None
            else getattr(ar, "device", None)
        )
        if inp.device != target_device:
            return None
        total_rows = sum(sizes)
        max_s = max(sizes, default=0)
        if total_rows <= 0 or max_s <= 0:
            return None
        row_elems = math.prod(inp.shape[1:])
        if row_elems <= 0:
            return None

        shard_align = 8
        if dma_ready and ring is not None and getattr(ring, "rs_codec", ""):
            shard_align = _COMPRESSED_RS_SHARD_ALIGN
        if ipc_ready and ar is not None and getattr(ar, "rs_codec", "") == "int8":
            shard_align = math.lcm(shard_align, _COMPRESSED_RS_SHARD_ALIGN)
        row_align = shard_align // math.gcd(row_elems, shard_align)
        pad_rows = ((max_s + row_align - 1) // row_align) * row_align

        max_ratio = envs.VLLM_PCIE_DMA_PAD_NONUNIFORM_MAX_RATIO
        if max_ratio > 0.0 and pad_rows * self.world_size > max_ratio * total_rows:
            return None

        if ipc_ready and ar is not None:
            allows_rs = getattr(ar, "allows_reduce_scatter_shape", None)
            if callable(allows_rs) and allows_rs(pad_rows, row_elems):
                return pad_rows

        if not dma_ready or ring is None:
            return None
        padded_full_bytes = pad_rows * self.world_size * row_elems * 2
        if padded_full_bytes > ring.max_numel * 2:
            return None
        if not dma_ring_wins(
            padded_full_bytes,
            ring.sharded_min_bytes,
            self._curve_for(ring, "reduce_scatter"),
            context,
        ):
            return None
        return pad_rows

    def can_dma_gatherv(
        self,
        row_bytes: int,
        sizes: Sequence[int],
        context: TransportContext,
        device: torch.device,
    ) -> bool:
        """Collective-deterministic gate for native ragged PCIe CE-DMA
        `all_gatherv`. Depends strictly on collective metadata (`row_bytes`,
        `sizes`, `context`, `device`, and ring limits)."""
        ring = self.dma_ring
        if (
            ring is None
            or not ring.supports_ragged_sharded()
            or ring.sharded_min_bytes <= 0
            or envs.VLLM_BATCH_INVARIANT
            or device != ring.device
            or row_bytes <= 0
            or len(sizes) != self.world_size
            or any(s < 0 for s in sizes)
        ):
            return False
        shard_bytes = [int(s) * row_bytes for s in sizes]
        total_bytes = sum(shard_bytes)
        max_shard_bytes = max(shard_bytes, default=0)
        if (
            total_bytes <= 0
            or max_shard_bytes <= 0
            or any(sb % _DMA_BYTE_ALIGN != 0 for sb in shard_bytes)
            or total_bytes > ring.max_numel * 2
        ):
            return False
        cap = int(getattr(ring, "shard_capacity", 0))
        if cap > 0:
            if max_shard_bytes > cap:
                return False
        elif max_shard_bytes * self.world_size > ring.max_numel * 2:
            return False
        eff_allow, eff_subfloor = self._effective_ag_subfloor(context, False, 256 << 10)
        return dma_ring_wins(
            total_bytes,
            ring.sharded_min_bytes,
            self._curve_for(ring, "all_gather"),
            context,
            allow_subfloor=eff_allow,
            subfloor_bytes=eff_subfloor,
        )

    def dma_gatherv(
        self,
        inp: torch.Tensor,
        sizes: Sequence[int],
        context: TransportContext,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute native ragged PCIe CE-DMA `all_gatherv` on `[r_rank, *tail]`."""
        if inp.dim() < 1 or inp.dtype.is_complex:
            return None
        row_bytes = math.prod(inp.shape[1:]) * inp.element_size()
        if not self.can_dma_gatherv(row_bytes, sizes, context, inp.device):
            return None
        assert self.dma_ring is not None
        shard_bytes = [int(s) * row_bytes for s in sizes]
        total_rows = sum(int(s) for s in sizes)
        out_shape = (total_rows, *inp.shape[1:])

        src = inp if inp.is_contiguous() else inp.contiguous()
        if src.numel() > 0 and not _is_dma_aligned_bytes(src):
            src = src.clone()
        copy_back = False
        if out is None:
            target = src.new_empty(out_shape)
        elif (
            out.shape != out_shape
            or out.dtype != src.dtype
            or out.device != src.device
            or not _is_dma_aligned_bytes(out)
        ):
            target = src.new_empty(out_shape)
            copy_back = True
        else:
            target = out

        ag_codec = getattr(self.dma_ring, "ag_codec", "")
        use_bf16_compressed = bool(ag_codec) and src.dtype == torch.bfloat16
        try:
            if use_bf16_compressed:
                self.dma_ring.all_gatherv(
                    src, shard_bytes, out=target, compressed=True
                )
            else:
                src_u8 = (
                    src.reshape(-1).view(torch.uint8)
                    if src.numel() > 0
                    else torch.empty((0,), dtype=torch.uint8, device=src.device)
                )
                out_u8 = target.reshape(-1).view(torch.uint8)
                if ag_codec:
                    self.dma_ring.all_gatherv(
                        src_u8, shard_bytes, out=out_u8, compressed=False
                    )
                else:
                    self.dma_ring.all_gatherv(src_u8, shard_bytes, out=out_u8)
        except (RuntimeError, ValueError) as exc:
            logger.warning_once(
                "PCIe DMA ragged all_gatherv failed for sizes=%s dtype=%s (%s); "
                "falling back.",
                list(sizes),
                inp.dtype,
                exc,
            )
            return None
        if copy_back and out is not None:
            out.copy_(target)
            return out
        return target

    def can_dma_scatterv(
        self,
        inp: torch.Tensor,
        sizes: Sequence[int],
        context: TransportContext,
    ) -> bool:
        """Collective-deterministic gate for native ragged PCIe CE-DMA
        `reduce_scatterv`."""
        ring = self.dma_ring
        if (
            ring is None
            or not ring.supports_ragged_sharded()
            or ring.sharded_min_bytes <= 0
            or envs.VLLM_BATCH_INVARIANT
            or inp.dim() < 1
            or inp.dtype != torch.bfloat16
            or inp.device != ring.device
            or len(sizes) != self.world_size
            or any(s < 0 for s in sizes)
        ):
            return False
        row_elems = math.prod(inp.shape[1:])
        if row_elems <= 0:
            return False
        shard_elems = [int(s) * row_elems for s in sizes]
        total_elems = sum(shard_elems)
        max_elems = max(shard_elems, default=0)
        if total_elems <= 0 or max_elems <= 0:
            return False
        rs_codec = str(getattr(ring, "rs_codec", ""))
        rs_compressed = bool(rs_codec)
        elem_align = _COMPRESSED_RS_SHARD_ALIGN if rs_compressed else 8
        if any(e % elem_align != 0 for e in shard_elems):
            return False
        total_bytes = total_elems * 2
        if total_bytes > ring.max_numel * 2:
            return False
        cap = int(getattr(ring, "shard_capacity", 0))
        stage_stride = int(getattr(ring, "fp8_stage_stride", 0))
        if rs_compressed:
            if rs_codec.startswith("fp4"):
                max_wire_bytes = (max_elems // 2) + (
                    max_elems // _COMPRESSED_RS_SHARD_ALIGN
                ) * 16
            else:
                max_wire_bytes = (
                    max_elems + (max_elems // _COMPRESSED_RS_SHARD_ALIGN) * 4
                )
            if stage_stride > 0 and max_wire_bytes > stage_stride:
                return False
            if cap > 0 and max_wire_bytes > cap:
                return False
            if (
                stage_stride <= 0
                and cap <= 0
                and max_elems * 2 * self.world_size > ring.max_numel * 2
            ):
                return False
        else:
            max_bytes = max_elems * 2
            if cap > 0:
                if max_bytes > cap:
                    return False
            elif max_bytes * self.world_size > ring.max_numel * 2:
                return False
        return dma_ring_wins(
            total_bytes,
            ring.sharded_min_bytes,
            self._curve_for(ring, "reduce_scatter"),
            context,
        )

    def dma_scatterv(
        self,
        inp: torch.Tensor,
        sizes: Sequence[int],
        context: TransportContext,
        out: torch.Tensor | None = None,
        *,
        rank: int | None = None,
    ) -> torch.Tensor | None:
        """Execute native ragged PCIe CE-DMA `reduce_scatterv`."""
        if not self.can_dma_scatterv(inp, sizes, context):
            return None
        assert self.dma_ring is not None
        row_elems = math.prod(inp.shape[1:])
        shard_elems = [int(s) * row_elems for s in sizes]
        local_rank = (
            int(getattr(self.dma_ring.runtime, "rank", 0)) if rank is None else rank
        )
        local_rows = int(sizes[local_rank])
        out_shape = (local_rows, *inp.shape[1:])

        src = inp if inp.is_contiguous() else inp.contiguous()
        if not _is_dma_aligned_bytes(src):
            src = src.clone()
        copy_back = False
        if out is None:
            target = src.new_empty(out_shape)
        elif local_rows > 0 and (
            out.shape != out_shape
            or out.dtype != src.dtype
            or out.device != src.device
            or not _is_dma_aligned_bytes(out)
        ):
            target = src.new_empty(out_shape)
            copy_back = True
        else:
            target = out

        try:
            self.dma_ring.reduce_scatterv(
                src.reshape(-1), shard_elems, out=target.reshape(-1)
            )
        except (RuntimeError, ValueError) as exc:
            logger.warning_once(
                "PCIe DMA ragged reduce_scatterv failed for sizes=%s dtype=%s (%s); "
                "falling back.",
                list(sizes),
                inp.dtype,
                exc,
            )
            return None
        if copy_back and out is not None:
            if local_rows > 0:
                out.copy_(target)
            return out
        return target
