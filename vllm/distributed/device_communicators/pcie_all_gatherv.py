# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Byte-preserving uniform all-gather packing and scatter-back."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, overload

import torch

from .pcie_transport import (
    PcieCollectiveRouter,
    TransportContext,
    _is_dma_aligned_bytes,
)

_ALL_GATHERV_PACK_ALIGN_BYTES = 16
_ALL_GATHERV_PACK_NCCL_MIN_BYTES = 512 << 10
_ALL_GATHERV_PACK_DMA_MAX_BYTES = 32 << 20


class GatherFallback(Protocol):
    @overload
    def __call__(self, inputs: list[torch.Tensor], /) -> list[torch.Tensor]: ...
    @overload
    def __call__(self, inputs: torch.Tensor, /) -> torch.Tensor: ...


class UniformAllGather:
    """Pack compatible tensors when the saved launch outweighs byte copies."""

    def __init__(
        self,
        router: PcieCollectiveRouter,
        fallback: GatherFallback,
        *,
        world_size: int | None = None,
    ) -> None:
        self.router = router
        self.world_size = router.world_size if world_size is None else world_size
        self.fallback = fallback

    def gather(
        self, inputs: list[torch.Tensor], context: TransportContext
    ) -> list[torch.Tensor]:
        has_ipc = self.router.has_ipc and context is TransportContext.SM_FREE
        if has_ipc:
            outputs: list[torch.Tensor | None] = [
                self.router.ipc_gather(t, context) for t in inputs
            ]
            indices = [i for i, out in enumerate(outputs) if out is None]
            remaining = [inputs[i] for i in indices]
            if not remaining:
                return [out for out in outputs if out is not None]
        else:
            outputs = [None] * len(inputs)
            indices = list(range(len(inputs)))
            remaining = inputs

        if len(remaining) == 1:
            t = remaining[0]
            out = self.router.dma_gather(t, context)
            if out is None:
                out = self.fallback(t)
            outputs[indices[0]] = out
            return [o for o in outputs if o is not None]

        eligible = (
            [self.router.can_dma_gather(t, context) for t in remaining]
            if self.router.dma_ring is not None
            else [False] * len(remaining)
        )
        num_dma = sum(eligible)
        pack = (
            self._should_pack_non_dma(
                remaining, context, allow_dma=True, has_ipc=has_ipc
            )
            if num_dma == 0
            else (
                (num_dma >= 2 or context is TransportContext.SM_CONTENDED_DBO)
                and self._can_pack_all_gather(remaining)
                and self._packed_all_gather_total_bytes(remaining)
                <= _ALL_GATHERV_PACK_DMA_MAX_BYTES
            )
        )
        if pack:
            gathered = self._packed_all_gather_dim0(remaining, context, allow_dma=True)
            for i, out in zip(indices, gathered):
                outputs[i] = out
        else:
            fallback_indices = []
            for i, tensor, use_dma in zip(indices, remaining, eligible):
                if use_dma:
                    outputs[i] = self.router._dma_gather_unchecked(tensor)
                if outputs[i] is None:
                    fallback_indices.append(i)
            tensors = [inputs[i] for i in fallback_indices]
            if self._should_pack_non_dma(
                tensors, context, allow_dma=False, has_ipc=has_ipc
            ):
                gathered = self._packed_all_gather_dim0(
                    tensors, context, allow_dma=False
                )
            elif len(tensors) == 1:
                gathered = [self.fallback(tensors[0])]
            else:
                gathered = self.fallback(tensors) if tensors else []
            for i, out in zip(fallback_indices, gathered):
                outputs[i] = out
        assert all(out is not None for out in outputs)
        return [out for out in outputs if out is not None]

    @staticmethod
    def _can_pack_all_gather(inputs: list[torch.Tensor]) -> bool:
        """Whether uniform-dim-0 tensors can be row-packed into one byte buffer."""
        if len(inputs) <= 1:
            return False
        first = inputs[0]
        if first.dim() < 1 or first.shape[0] <= 0:
            return False
        rows = first.shape[0]
        device = first.device
        return all(
            t.device == device
            and t.dim() >= 1
            and t.shape[0] == rows
            and t.numel() > 0
            and not t.dtype.is_complex
            for t in inputs
        )

    def _packed_all_gather_total_bytes(self, inputs: list[torch.Tensor]) -> int:
        rows = inputs[0].shape[0]
        align = _ALL_GATHERV_PACK_ALIGN_BYTES
        row_bytes = sum(
            (((t.numel() // rows) * t.element_size() + align - 1) & -align)
            for t in inputs
        )
        return rows * self.world_size * row_bytes

    def _should_pack_non_dma(
        self,
        inputs: list[torch.Tensor],
        context: TransportContext,
        *,
        allow_dma: bool,
        has_ipc: bool,
    ) -> bool:
        if not self._can_pack_all_gather(inputs):
            return False
        if has_ipc:
            return True
        packed_bytes = self._packed_all_gather_total_bytes(inputs)
        if packed_bytes >= _ALL_GATHERV_PACK_NCCL_MIN_BYTES:
            return True
        if allow_dma and self.router.dma_ring is not None:
            min_bytes = self.router.effective_ag_min_bytes(context)
            if min_bytes > 0 and packed_bytes >= min_bytes:
                return True
        return False

    def _packed_all_gather_dim0(
        self,
        inputs: list[torch.Tensor],
        context: TransportContext,
        *,
        allow_dma: bool,
    ) -> list[torch.Tensor]:
        """Pack uniform-row tensors with 16-byte row-slice alignment, run one
        all-gather via (PCIe IPC -> DMA ring -> PyNccl), and unpack back into
        contiguous tensors of the original shapes and dtypes."""
        rows = inputs[0].shape[0]
        device = inputs[0].device
        align = _ALL_GATHERV_PACK_ALIGN_BYTES
        row_views: list[torch.Tensor] = []
        row_bytes: list[int] = []
        offsets: list[int] = []
        packed_row_bytes = 0
        all_aligned = True
        for t in inputs:
            src = t if t.is_contiguous() else t.contiguous()
            view_u8 = src.reshape(rows, -1).view(torch.uint8)
            rb = view_u8.shape[1]
            row_views.append(view_u8)
            row_bytes.append(rb)
            offsets.append(packed_row_bytes)
            if rb % align != 0:
                all_aligned = False
            packed_row_bytes += (rb + align - 1) & -align

        if all_aligned:
            # 16-byte aligned rows allow 8-byte word cat/unpack instead of
            # 1-byte uint8 elementwise copies (which stall on 8 DBO comm SMs).
            packed = torch.cat([v.view(torch.int64) for v in row_views], dim=1).view(
                torch.uint8
            )
        else:
            packed = torch.empty(
                (rows, packed_row_bytes), dtype=torch.uint8, device=device
            )
            for view_u8, off, rb in zip(row_views, offsets, row_bytes):
                packed[:, off : off + rb].copy_(view_u8)

        gathered = self.router.ipc_gather(packed, context)
        if gathered is None and allow_dma:
            gathered = self.router.dma_gather(packed, context)
        if gathered is None:
            gathered = self.fallback(packed)

        out_rows = rows * self.world_size
        gathered_i64 = gathered.view(torch.int64) if all_aligned else None
        outputs: list[torch.Tensor] = []
        for t, off, rb in zip(inputs, offsets, row_bytes):
            if gathered_i64 is not None:
                out_u8 = (
                    gathered_i64[:, off // 8 : (off + rb) // 8]
                    .contiguous()
                    .view(torch.uint8)
                )
            else:
                out_u8 = gathered[:, off : off + rb].contiguous()
            outputs.append(out_u8.view(t.dtype).view((out_rows, *t.shape[1:])))
        return outputs


def contiguous_padded_runs(
    sizes: Sequence[int], pad_rows: int
) -> list[tuple[int, int, int]]:
    """Coalesced `(padded_start, compact_start, length)` row runs mapping
    `[world_size * pad_rows]` <-> `[sum(sizes)]`."""
    runs: list[tuple[int, int, int]] = []
    compact_off = 0
    for r, s in enumerate(sizes):
        if s <= 0:
            continue
        padded_off = r * pad_rows
        if runs and runs[-1][0] + runs[-1][2] == padded_off:
            prev_pad, prev_cmp, prev_len = runs[-1]
            runs[-1] = (prev_pad, prev_cmp, prev_len + s)
        else:
            runs.append((padded_off, compact_off, s))
        compact_off += s
    return runs


def pad_tensor_for_gather(
    tensor: torch.Tensor, local_rows: int, pad_rows: int
) -> torch.Tensor:
    """Pad dim-0 of `tensor` from `local_rows` to `pad_rows` for uniform DMA
    all-gather; zero-copy on full-size aligned ranks."""
    assert tensor.shape[0] == local_rows, f"{tensor.shape[0]} != {local_rows}"
    if local_rows == pad_rows and _is_dma_aligned_bytes(tensor):
        return tensor
    padded = torch.empty(
        (pad_rows, *tensor.shape[1:]), dtype=tensor.dtype, device=tensor.device
    )
    if local_rows > 0:
        padded[:local_rows].copy_(tensor)
    return padded


def unpack_padded_gathered(
    gathered: torch.Tensor, sizes: Sequence[int], pad_rows: int
) -> torch.Tensor:
    """Compact `[world_size * pad_rows, *tail]` back to `[sum(sizes), *tail]`."""
    total_rows = sum(sizes)
    out = torch.empty(
        (total_rows, *gathered.shape[1:]), dtype=gathered.dtype, device=gathered.device
    )
    for padded_off, compact_off, length in contiguous_padded_runs(sizes, pad_rows):
        out[compact_off : compact_off + length].copy_(
            gathered[padded_off : padded_off + length]
        )
    return out


def pack_zero_padded_scatter(
    input_tensor: torch.Tensor, sizes: Sequence[int], pad_rows: int
) -> torch.Tensor:
    """Expand compact `[sum(sizes), *tail]` to `[world_size * pad_rows, *tail]`
    with all unused padding tails zero-filled (prevents NaN/Inf from corrupting
    reductions or per-block INT8 quantization scales)."""
    padded_in = torch.empty(
        (len(sizes) * pad_rows, *input_tensor.shape[1:]),
        dtype=input_tensor.dtype,
        device=input_tensor.device,
    )
    for padded_off, compact_off, length in contiguous_padded_runs(sizes, pad_rows):
        padded_in[padded_off : padded_off + length].copy_(
            input_tensor[compact_off : compact_off + length]
        )
    for r, s in enumerate(sizes):
        if s < pad_rows:
            padded_in[r * pad_rows + s : (r + 1) * pad_rows].zero_()
    return padded_in


@dataclass(frozen=True)
class RaggedRowTensorSpec:
    dtype: torch.dtype
    tail_shape: tuple[int, ...]
    offset: int
    row_bytes: int


@dataclass(frozen=True)
class RaggedRowPackMeta:
    specs: tuple[RaggedRowTensorSpec, ...]
    packed_row_bytes: int
    use_int64: bool


def packed_ragged_row_bytes(inputs: Sequence[torch.Tensor]) -> int | None:
    """Collective-deterministic packed row byte width for ragged `all_gatherv`.

    Returns `sum(row_bytes)` (zero inter-tensor padding) when every tensor's
    row width is a multiple of 8 bytes and the combined width is a multiple of
    16 bytes (matching DSv4.1 `[5120, 24, 24, 160] = 5328` B/row); otherwise
    aligns each tensor's row slice up to a 16-byte boundary.
    """
    if not inputs:
        return None
    row_bytes: list[int] = []
    for t in inputs:
        if t.dim() < 1 or t.dtype.is_complex:
            return None
        rb = math.prod(t.shape[1:]) * t.element_size()
        if rb <= 0:
            return None
        row_bytes.append(rb)
    total = sum(row_bytes)
    if (
        all(rb % 8 == 0 for rb in row_bytes)
        and total % _ALL_GATHERV_PACK_ALIGN_BYTES == 0
    ):
        return total
    align = _ALL_GATHERV_PACK_ALIGN_BYTES
    return sum((rb + align - 1) & -align for rb in row_bytes)


def pack_ragged_row_tensors(
    inputs: list[torch.Tensor],
) -> tuple[torch.Tensor, RaggedRowPackMeta]:
    """Pack a list of same-dim-0 tensors into `[r_rank, packed_row_bytes]` uint8.

    Uses a single 8-byte `torch.cat` with zero inter-tensor padding whenever
    every tensor has `row_bytes % 8 == 0` and `sum(row_bytes) % 16 == 0`;
    otherwise pads each tensor's slice up to 16-byte alignment. Handles
    `r_rank == 0` cleanly without `-1` reshapes.
    """
    if not inputs:
        raise ValueError("pack_ragged_row_tensors requires at least one tensor")
    rows = int(inputs[0].shape[0])
    device = inputs[0].device
    row_bytes: list[int] = []
    for t in inputs:
        if (
            t.dim() < 1
            or t.shape[0] != rows
            or t.device != device
            or t.dtype.is_complex
        ):
            raise ValueError(
                f"Incompatible tensor for ragged row packing: shape={tuple(t.shape)}, "
                f"dtype={t.dtype}, device={t.device} "
                f"(expected rows={rows}, device={device})"
            )
        rb = math.prod(t.shape[1:]) * t.element_size()
        if rb <= 0:
            raise ValueError(
                f"Zero-width tensor in ragged row packing: {tuple(t.shape)}"
            )
        row_bytes.append(rb)

    align = _ALL_GATHERV_PACK_ALIGN_BYTES
    total_raw = sum(row_bytes)
    use_int64 = all(rb % 8 == 0 for rb in row_bytes) and total_raw % align == 0

    specs: list[RaggedRowTensorSpec] = []
    offset = 0
    for t, rb in zip(inputs, row_bytes):
        specs.append(
            RaggedRowTensorSpec(
                dtype=t.dtype,
                tail_shape=tuple(t.shape[1:]),
                offset=offset,
                row_bytes=rb,
            )
        )
        offset += rb if use_int64 else ((rb + align - 1) & -align)
    packed_row_bytes = offset
    meta = RaggedRowPackMeta(
        specs=tuple(specs),
        packed_row_bytes=packed_row_bytes,
        use_int64=use_int64,
    )

    if rows == 0:
        return (
            torch.empty((0, packed_row_bytes), dtype=torch.uint8, device=device),
            meta,
        )

    if use_int64:
        i64_views = [
            (t if t.is_contiguous() else t.contiguous())
            .reshape(-1)
            .view(torch.uint8)
            .reshape(rows, rb)
            .view(torch.int64)
            for t, rb in zip(inputs, row_bytes)
        ]
        packed = torch.cat(i64_views, dim=1).view(torch.uint8)
        return packed, meta

    packed = torch.empty((rows, packed_row_bytes), dtype=torch.uint8, device=device)
    for t, spec in zip(inputs, specs):
        src = t if t.is_contiguous() else t.contiguous()
        view_u8 = src.reshape(-1).view(torch.uint8).reshape(rows, spec.row_bytes)
        packed[:, spec.offset : spec.offset + spec.row_bytes].copy_(view_u8)
    return packed, meta


def unpack_ragged_row_tensors(
    gathered: torch.Tensor,
    meta: RaggedRowPackMeta,
    total_rows: int,
) -> list[torch.Tensor]:
    """Unpack `[total_rows, packed_row_bytes]` (or flat) uint8 back into
    contiguous tensors matching each original dtype and tail shape."""
    if total_rows == 0:
        return [
            torch.empty((0, *spec.tail_shape), dtype=spec.dtype, device=gathered.device)
            for spec in meta.specs
        ]
    gathered_2d = (
        gathered.reshape(-1)
        .view(torch.uint8)
        .reshape(total_rows, meta.packed_row_bytes)
    )
    gathered_i64 = gathered_2d.view(torch.int64) if meta.use_int64 else None
    outputs: list[torch.Tensor] = []
    for spec in meta.specs:
        if gathered_i64 is not None:
            out_u8 = (
                gathered_i64[
                    :, spec.offset // 8 : (spec.offset + spec.row_bytes) // 8
                ]
                .contiguous()
                .view(torch.uint8)
            )
        else:
            out_u8 = gathered_2d[
                :, spec.offset : spec.offset + spec.row_bytes
            ].contiguous()
        outputs.append(
            out_u8.reshape(-1)
            .view(spec.dtype)
            .reshape((total_rows, *spec.tail_shape))
        )
    return outputs
