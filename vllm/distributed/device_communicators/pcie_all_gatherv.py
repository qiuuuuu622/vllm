# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Byte-preserving uniform all-gather packing and scatter-back."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, overload

import torch

import vllm.envs as envs
from vllm.triton_utils import HAS_TRITON, tl, triton

from .pcie_transport import (
    PcieCollectiveRouter,
    TransportContext,
    _is_dma_aligned_bytes,
)

_ALL_GATHERV_PACK_ALIGN_BYTES = 16
_ALL_GATHERV_PACK_NCCL_MIN_BYTES = 512 << 10
_ALL_GATHERV_PACK_DMA_MAX_BYTES = 32 << 20
_FUSED_I64_MAX_TENSORS = 4
_FUSED_I64_WARMED_KEYS: set[tuple[int, bool, int]] = set()


def _is_word_viewable(view_u8: torch.Tensor, align: int) -> bool:
    """Whether a contiguous uint8 tensor can be viewed as `align`-byte words."""
    return (
        view_u8.storage_offset() % align == 0 and view_u8.data_ptr() % align == 0
    )


if HAS_TRITON:

    @triton.jit(
        do_not_specialize=[
            "rows",
            "packed_i64",
            "off0",
            "n0",
            "off1",
            "n1",
            "off2",
            "n2",
            "off3",
            "n3",
        ]
    )
    def _fused_pack_unpack_i64_kernel(
        packed_ptr,
        t0_ptr,
        t1_ptr,
        t2_ptr,
        t3_ptr,
        rows,
        packed_i64,
        off0,
        n0,
        off1,
        n1,
        off2,
        n2,
        off3,
        n3,
        IS_UNPACK: tl.constexpr,
        BLOCK_I64: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= rows:
            return
        col_start = tl.program_id(1) * BLOCK_I64
        cols = col_start + tl.arange(0, BLOCK_I64)
        packed_row = packed_ptr + row * packed_i64

        if (n0 > 0) & (col_start < off0 + n0) & (col_start + BLOCK_I64 > off0):
            m0 = (cols >= off0) & (cols < off0 + n0)
            idx0 = row * n0 + (cols - off0)
            if IS_UNPACK:
                tl.store(t0_ptr + idx0, tl.load(packed_row + cols, mask=m0), mask=m0)
            else:
                tl.store(packed_row + cols, tl.load(t0_ptr + idx0, mask=m0), mask=m0)

        if (n1 > 0) & (col_start < off1 + n1) & (col_start + BLOCK_I64 > off1):
            m1 = (cols >= off1) & (cols < off1 + n1)
            idx1 = row * n1 + (cols - off1)
            if IS_UNPACK:
                tl.store(t1_ptr + idx1, tl.load(packed_row + cols, mask=m1), mask=m1)
            else:
                tl.store(packed_row + cols, tl.load(t1_ptr + idx1, mask=m1), mask=m1)

        if (n2 > 0) & (col_start < off2 + n2) & (col_start + BLOCK_I64 > off2):
            m2 = (cols >= off2) & (cols < off2 + n2)
            idx2 = row * n2 + (cols - off2)
            if IS_UNPACK:
                tl.store(t2_ptr + idx2, tl.load(packed_row + cols, mask=m2), mask=m2)
            else:
                tl.store(packed_row + cols, tl.load(t2_ptr + idx2, mask=m2), mask=m2)

        if (n3 > 0) & (col_start < off3 + n3) & (col_start + BLOCK_I64 > off3):
            m3 = (cols >= off3) & (cols < off3 + n3)
            idx3 = row * n3 + (cols - off3)
            if IS_UNPACK:
                tl.store(t3_ptr + idx3, tl.load(packed_row + cols, mask=m3), mask=m3)
            else:
                tl.store(packed_row + cols, tl.load(t3_ptr + idx3, mask=m3), mask=m3)


def _can_launch_fused_i64_triton(
    device: torch.device,
    num_tensors: int,
    rows: int,
    max_end_i64: int,
    *,
    is_unpack: bool,
) -> tuple[bool, int, tuple[int, bool, int]]:
    block_i64 = 64 if max_end_i64 <= 64 else 256
    dev_idx = device.index if device.index is not None else 0
    key = (dev_idx, is_unpack, block_i64)
    if (
        not HAS_TRITON
        or not envs.VLLM_PCIE_AG_FUSED_PACK
        or device.type != "cuda"
        or rows <= 0
        or max_end_i64 <= 0
        or not (2 <= num_tensors <= _FUSED_I64_MAX_TENSORS)
    ):
        return False, block_i64, key
    if torch.cuda.is_current_stream_capturing() and key not in _FUSED_I64_WARMED_KEYS:
        return False, block_i64, key
    return True, block_i64, key


def _try_triton_pack_i64(
    row_views: list[torch.Tensor],
    offsets: list[int],
    row_bytes: list[int],
    packed_row_bytes: int,
) -> torch.Tensor | None:
    """Single-launch vectorized int64 pack for 2..4 8-byte-aligned tensors."""
    rows = int(row_views[0].shape[0])
    device = row_views[0].device
    packed_i64 = packed_row_bytes // 8
    max_end_i64 = max((off + rb) // 8 for off, rb in zip(offsets, row_bytes))
    ok, block_i64, warm_key = _can_launch_fused_i64_triton(
        device, len(row_views), rows, max_end_i64, is_unpack=False
    )
    if not ok:
        return None
    packed = torch.empty((rows, packed_row_bytes), dtype=torch.uint8, device=device)
    packed_view = packed.view(torch.int64)
    i64_srcs = [v.view(torch.int64) for v in row_views]
    dummy = i64_srcs[0]
    ptrs = [i64_srcs[k] if k < len(i64_srcs) else dummy for k in range(4)]
    offs = [offsets[k] // 8 if k < len(offsets) else 0 for k in range(4)]
    lens = [row_bytes[k] // 8 if k < len(row_bytes) else 0 for k in range(4)]
    grid = (rows, triton.cdiv(max_end_i64, block_i64))
    _fused_pack_unpack_i64_kernel[grid](
        packed_view,
        ptrs[0],
        ptrs[1],
        ptrs[2],
        ptrs[3],
        rows,
        packed_i64,
        offs[0],
        lens[0],
        offs[1],
        lens[1],
        offs[2],
        lens[2],
        offs[3],
        lens[3],
        IS_UNPACK=False,
        BLOCK_I64=block_i64,
        num_warps=2 if block_i64 == 64 else 4,
    )
    _FUSED_I64_WARMED_KEYS.add(warm_key)
    return packed


def _try_triton_unpack_i64(
    gathered_u8: torch.Tensor,
    offsets: Sequence[int],
    row_bytes: Sequence[int],
    dtypes: Sequence[torch.dtype],
    tail_shapes: Sequence[tuple[int, ...]],
    packed_row_bytes: int,
    out_rows: int,
) -> list[torch.Tensor] | None:
    """Single-launch vectorized int64 unpack for 2..4 8-byte-aligned tensors."""
    device = gathered_u8.device
    packed_i64 = packed_row_bytes // 8
    max_end_i64 = max((off + rb) // 8 for off, rb in zip(offsets, row_bytes))
    ok, block_i64, warm_key = _can_launch_fused_i64_triton(
        device, len(offsets), out_rows, max_end_i64, is_unpack=True
    )
    if not ok:
        return None
    gathered_i64 = (
        gathered_u8.reshape(-1)
        .view(torch.uint8)
        .reshape(out_rows, packed_row_bytes)
        .view(torch.int64)
    )
    out_i64s = [
        torch.empty((out_rows, rb // 8), dtype=torch.int64, device=device)
        for rb in row_bytes
    ]
    dummy = out_i64s[0]
    ptrs = [out_i64s[k] if k < len(out_i64s) else dummy for k in range(4)]
    offs = [offsets[k] // 8 if k < len(offsets) else 0 for k in range(4)]
    lens = [row_bytes[k] // 8 if k < len(row_bytes) else 0 for k in range(4)]
    grid = (out_rows, triton.cdiv(max_end_i64, block_i64))
    _fused_pack_unpack_i64_kernel[grid](
        gathered_i64,
        ptrs[0],
        ptrs[1],
        ptrs[2],
        ptrs[3],
        out_rows,
        packed_i64,
        offs[0],
        lens[0],
        offs[1],
        lens[1],
        offs[2],
        lens[2],
        offs[3],
        lens[3],
        IS_UNPACK=True,
        BLOCK_I64=block_i64,
        num_warps=2 if block_i64 == 64 else 4,
    )
    _FUSED_I64_WARMED_KEYS.add(warm_key)
    return [
        buf.view(torch.uint8).reshape(-1).view(dtype).reshape((out_rows, *tail))
        for buf, dtype, tail in zip(out_i64s, dtypes, tail_shapes)
    ]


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
        all_16b_aligned = True
        all_8b_aligned = True
        for t in inputs:
            src = t if t.is_contiguous() else t.contiguous()
            view_u8 = src.reshape(rows, -1).view(torch.uint8)
            rb = view_u8.shape[1]
            row_views.append(view_u8)
            row_bytes.append(rb)
            offsets.append(packed_row_bytes)
            if rb % align != 0 or not _is_word_viewable(view_u8, 8):
                all_16b_aligned = False
            if rb % 8 != 0 or not _is_word_viewable(view_u8, 8):
                all_8b_aligned = False
            packed_row_bytes += (rb + align - 1) & -align

        if all_16b_aligned:
            # 16-byte aligned rows allow 8-byte word cat/unpack instead of
            # 1-byte uint8 elementwise copies (which stall on 8 DBO comm SMs).
            packed = torch.cat([v.view(torch.int64) for v in row_views], dim=1).view(
                torch.uint8
            )
        else:
            packed = (
                _try_triton_pack_i64(row_views, offsets, row_bytes, packed_row_bytes)
                if all_8b_aligned
                else None
            )
            if packed is None:
                packed = torch.empty(
                    (rows, packed_row_bytes), dtype=torch.uint8, device=device
                )
                packed_i64 = packed.view(torch.int64)
                packed_i32 = packed.view(torch.int32)
                for view_u8, off, rb in zip(row_views, offsets, row_bytes):
                    if off % 8 == 0 and rb % 8 == 0 and _is_word_viewable(view_u8, 8):
                        packed_i64[:, off // 8 : (off + rb) // 8].copy_(
                            view_u8.view(torch.int64)
                        )
                    elif off % 4 == 0 and rb % 4 == 0 and _is_word_viewable(view_u8, 4):
                        packed_i32[:, off // 4 : (off + rb) // 4].copy_(
                            view_u8.view(torch.int32)
                        )
                    else:
                        packed[:, off : off + rb].copy_(view_u8)

        gathered = self.router.ipc_gather(packed, context)
        if gathered is None and allow_dma:
            gathered = self.router.dma_gather(packed, context)
        if gathered is None:
            gathered = self.fallback(packed)
        if not gathered.is_contiguous():
            gathered = gathered.contiguous()

        out_rows = rows * self.world_size
        gathered_i64_ok = _is_word_viewable(gathered, 8)
        gathered_i32_ok = _is_word_viewable(gathered, 4)
        if all_8b_aligned and gathered_i64_ok:
            fused_outs = _try_triton_unpack_i64(
                gathered,
                offsets,
                row_bytes,
                [t.dtype for t in inputs],
                [tuple(t.shape[1:]) for t in inputs],
                packed_row_bytes,
                out_rows,
            )
            if fused_outs is not None:
                return fused_outs

        gathered_i64 = gathered.view(torch.int64) if gathered_i64_ok else None
        gathered_i32 = gathered.view(torch.int32) if gathered_i32_ok else None
        outputs: list[torch.Tensor] = []
        for t, off, rb in zip(inputs, offsets, row_bytes):
            if gathered_i64 is not None and off % 8 == 0 and rb % 8 == 0:
                out_u8 = (
                    gathered_i64[:, off // 8 : (off + rb) // 8]
                    .contiguous()
                    .view(torch.uint8)
                )
            elif gathered_i32 is not None and off % 4 == 0 and rb % 4 == 0:
                out_u8 = (
                    gathered_i32[:, off // 4 : (off + rb) // 4]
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
    packed_i64 = packed.view(torch.int64)
    packed_i32 = packed.view(torch.int32)
    for t, spec in zip(inputs, specs):
        src = t if t.is_contiguous() else t.contiguous()
        view_u8 = src.reshape(-1).view(torch.uint8).reshape(rows, spec.row_bytes)
        if (
            spec.offset % 8 == 0
            and spec.row_bytes % 8 == 0
            and _is_word_viewable(view_u8, 8)
        ):
            packed_i64[:, spec.offset // 8 : (spec.offset + spec.row_bytes) // 8].copy_(
                view_u8.view(torch.int64)
            )
        elif (
            spec.offset % 4 == 0
            and spec.row_bytes % 4 == 0
            and _is_word_viewable(view_u8, 4)
        ):
            packed_i32[:, spec.offset // 4 : (spec.offset + spec.row_bytes) // 4].copy_(
                view_u8.view(torch.int32)
            )
        else:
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
    if not gathered_2d.is_contiguous():
        gathered_2d = gathered_2d.contiguous()
    gathered_i64_ok = _is_word_viewable(gathered_2d, 8)
    gathered_i32_ok = _is_word_viewable(gathered_2d, 4)
    if meta.use_int64 and gathered_i64_ok:
        fused_outs = _try_triton_unpack_i64(
            gathered_2d,
            [s.offset for s in meta.specs],
            [s.row_bytes for s in meta.specs],
            [s.dtype for s in meta.specs],
            [s.tail_shape for s in meta.specs],
            meta.packed_row_bytes,
            total_rows,
        )
        if fused_outs is not None:
            return fused_outs
    gathered_i64 = gathered_2d.view(torch.int64) if gathered_i64_ok else None
    gathered_i32 = gathered_2d.view(torch.int32) if gathered_i32_ok else None
    outputs: list[torch.Tensor] = []
    for spec in meta.specs:
        if (
            gathered_i64 is not None
            and spec.offset % 8 == 0
            and spec.row_bytes % 8 == 0
        ):
            out_u8 = (
                gathered_i64[:, spec.offset // 8 : (spec.offset + spec.row_bytes) // 8]
                .contiguous()
                .view(torch.uint8)
            )
        elif (
            gathered_i32 is not None
            and spec.offset % 4 == 0
            and spec.row_bytes % 4 == 0
        ):
            out_u8 = (
                gathered_i32[:, spec.offset // 4 : (spec.offset + spec.row_bytes) // 4]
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
