# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compact winning-ID wire codecs (`u16` / `u20` / `i32`) for DCP top-k gather."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch

from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    LaunchSpec,
    TritonWarmupTensor,
    VllmTritonJitKernel,
)
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.ubatching import dbo_comm_handoff

# Sentinels encoding invalid (-1) token/pool IDs on the wire:
# - u16: valid IDs 0..65534 (num_positions <= 65535), sentinel 0xFFFF (2.0 B/idx)
# - u20: valid IDs 0..1048574 (num_positions <= 1048575), sentinel 0xFFFFF (2.5 B/idx)
# - i32: unbounded fallback (4.0 B/idx)
DCP_TOPK_U16_SENTINEL = 0xFFFF
DCP_TOPK_U20_SENTINEL = 0xFFFFF
_U20_BLOCK_GROUPS = 64
# Below `dma_ring.sharded_min_bytes` (e.g. 8 MiB), when PCIe IPC is unavailable
# (e.g. DBO or `cudagraph_mode=NONE`) and the calibrated DMA ring beats NCCL at
# its floor, route >= 256 KiB indexer KV / winning-ID gathers over the DMA ring
# to avoid falling back to slow PCIe host-SHM NCCL.
_DMA_RING_SUBFLOOR_MIN_BYTES = 256 << 10

WireFormat = Literal["u16", "u20", "i32"]


def dcp_topk_wire_format(num_positions: int | None) -> WireFormat:
    """Select the narrowest lossless winning-ID wire format for `num_positions`."""
    if num_positions is not None and 0 <= num_positions <= DCP_TOPK_U16_SENTINEL:
        return "u16"
    if (
        num_positions is not None
        and DCP_TOPK_U16_SENTINEL < num_positions <= DCP_TOPK_U20_SENTINEL
    ):
        return "u20"
    return "i32"


def dcp_topk_u20_packed_cols(cols: int) -> int:
    """Number of `int32` wire words per row for `cols` 20-bit bitpacked IDs."""
    return cdiv(cols, 8) * 5


class PackTopkU20Kernel(VllmTritonJitKernel["PackTopkU20Kernel.CompileKey"]):
    """Pack 8 x 20-bit token IDs (sentinel 0xFFFFF for -1) into 5 x uint32."""

    @dataclass(frozen=True, slots=True)
    class CompileKey:
        block_groups: int

    @staticmethod
    @triton.jit(
        do_not_specialize=[
            "src_stride0",
            "dst_stride0",
            "cols",
            "num_groups",
        ]
    )
    def kernel(
        src_ptr,
        dst_ptr,
        src_stride0,
        dst_stride0,
        cols,
        num_groups,
        BLOCK_GROUPS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1) * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
        mask_g = g < num_groups
        src_row = src_ptr + row * src_stride0
        dst_row = dst_ptr + row * dst_stride0
        base_col = g * 8
        base_word = g * 5

        m20 = tl.cast(0xFFFFF, tl.uint32)
        m16 = tl.cast(0xFFFF, tl.uint32)
        m12 = tl.cast(0xFFF, tl.uint32)
        m8 = tl.cast(0xFF, tl.uint32)
        m4 = tl.cast(0xF, tl.uint32)
        s4 = tl.cast(4, tl.uint32)
        s8 = tl.cast(8, tl.uint32)
        s12 = tl.cast(12, tl.uint32)
        s16 = tl.cast(16, tl.uint32)
        s20 = tl.cast(20, tl.uint32)
        s24 = tl.cast(24, tl.uint32)
        s28 = tl.cast(28, tl.uint32)

        x0 = tl.load(
            src_row + base_col + 0, mask=mask_g & (base_col + 0 < cols), other=-1
        )
        x1 = tl.load(
            src_row + base_col + 1, mask=mask_g & (base_col + 1 < cols), other=-1
        )
        x2 = tl.load(
            src_row + base_col + 2, mask=mask_g & (base_col + 2 < cols), other=-1
        )
        x3 = tl.load(
            src_row + base_col + 3, mask=mask_g & (base_col + 3 < cols), other=-1
        )
        x4 = tl.load(
            src_row + base_col + 4, mask=mask_g & (base_col + 4 < cols), other=-1
        )
        x5 = tl.load(
            src_row + base_col + 5, mask=mask_g & (base_col + 5 < cols), other=-1
        )
        x6 = tl.load(
            src_row + base_col + 6, mask=mask_g & (base_col + 6 < cols), other=-1
        )
        x7 = tl.load(
            src_row + base_col + 7, mask=mask_g & (base_col + 7 < cols), other=-1
        )

        v0 = tl.where(x0 < 0, m20, x0.to(tl.uint32) & m20)
        v1 = tl.where(x1 < 0, m20, x1.to(tl.uint32) & m20)
        v2 = tl.where(x2 < 0, m20, x2.to(tl.uint32) & m20)
        v3 = tl.where(x3 < 0, m20, x3.to(tl.uint32) & m20)
        v4 = tl.where(x4 < 0, m20, x4.to(tl.uint32) & m20)
        v5 = tl.where(x5 < 0, m20, x5.to(tl.uint32) & m20)
        v6 = tl.where(x6 < 0, m20, x6.to(tl.uint32) & m20)
        v7 = tl.where(x7 < 0, m20, x7.to(tl.uint32) & m20)

        w0 = v0 | ((v1 & m12) << s20)
        w1 = (v1 >> s12) | (v2 << s8) | ((v3 & m4) << s28)
        w2 = (v3 >> s4) | ((v4 & m16) << s16)
        w3 = (v4 >> s16) | (v5 << s4) | ((v6 & m8) << s24)
        w4 = (v6 >> s8) | (v7 << s12)

        tl.store(dst_row + base_word + 0, w0.to(tl.int32, bitcast=True), mask=mask_g)
        tl.store(dst_row + base_word + 1, w1.to(tl.int32, bitcast=True), mask=mask_g)
        tl.store(dst_row + base_word + 2, w2.to(tl.int32, bitcast=True), mask=mask_g)
        tl.store(dst_row + base_word + 3, w3.to(tl.int32, bitcast=True), mask=mask_g)
        tl.store(dst_row + base_word + 4, w4.to(tl.int32, bitcast=True), mask=mask_g)

    def dispatch(self, *, block_groups: int) -> CompileKey:
        return self.CompileKey(block_groups=block_groups)

    def get_warmup_keys(self) -> list[CompileKey]:
        return [self.CompileKey(block_groups=_U20_BLOCK_GROUPS)]

    def warmup_inputs(self, key: CompileKey) -> dict[str, Any]:
        return dict(
            src=TritonWarmupTensor(torch.int32, shape=(1, 8)),
            dst=TritonWarmupTensor(torch.int32, shape=(1, 5)),
            rows=1,
            cols=8,
            num_groups=1,
            block_groups=key.block_groups,
        )

    @kernel_launcher
    def __call__(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        *,
        rows: int,
        cols: int,
        num_groups: int,
        block_groups: int = _U20_BLOCK_GROUPS,
    ) -> LaunchSpec:
        grid = (rows, triton.cdiv(num_groups, block_groups))
        return grid, dict(
            src_stride0=src.stride(0),
            dst_stride0=dst.stride(0),
            cols=cols,
            num_groups=num_groups,
            BLOCK_GROUPS=block_groups,
            num_warps=4,
        )


class UnpackTopkU20Kernel(VllmTritonJitKernel["UnpackTopkU20Kernel.CompileKey"]):
    """Unpack 5 x uint32 words into 8 x int32 token IDs (0xFFFFF -> -1)."""

    @dataclass(frozen=True, slots=True)
    class CompileKey:
        block_groups: int

    @staticmethod
    @triton.jit(
        do_not_specialize=[
            "src_stride0",
            "dst_stride0",
            "cols",
            "num_groups",
        ]
    )
    def kernel(
        src_ptr,
        dst_ptr,
        src_stride0,
        dst_stride0,
        cols,
        num_groups,
        BLOCK_GROUPS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1) * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
        mask_g = g < num_groups
        src_row = src_ptr + row * src_stride0
        dst_row = dst_ptr + row * dst_stride0
        base_word = g * 5
        base_col = g * 8

        m20 = tl.cast(0xFFFFF, tl.uint32)
        m16 = tl.cast(0xFFFF, tl.uint32)
        m12 = tl.cast(0xFFF, tl.uint32)
        m8 = tl.cast(0xFF, tl.uint32)
        m4 = tl.cast(0xF, tl.uint32)
        s4 = tl.cast(4, tl.uint32)
        s8 = tl.cast(8, tl.uint32)
        s12 = tl.cast(12, tl.uint32)
        s16 = tl.cast(16, tl.uint32)
        s20 = tl.cast(20, tl.uint32)
        s24 = tl.cast(24, tl.uint32)
        s28 = tl.cast(28, tl.uint32)

        w0 = tl.load(src_row + base_word + 0, mask=mask_g, other=0).to(
            tl.uint32, bitcast=True
        )
        w1 = tl.load(src_row + base_word + 1, mask=mask_g, other=0).to(
            tl.uint32, bitcast=True
        )
        w2 = tl.load(src_row + base_word + 2, mask=mask_g, other=0).to(
            tl.uint32, bitcast=True
        )
        w3 = tl.load(src_row + base_word + 3, mask=mask_g, other=0).to(
            tl.uint32, bitcast=True
        )
        w4 = tl.load(src_row + base_word + 4, mask=mask_g, other=0).to(
            tl.uint32, bitcast=True
        )

        v0 = w0 & m20
        v1 = (w0 >> s20) | ((w1 & m8) << s12)
        v2 = (w1 >> s8) & m20
        v3 = (w1 >> s28) | ((w2 & m16) << s4)
        v4 = (w2 >> s16) | ((w3 & m4) << s16)
        v5 = (w3 >> s4) & m20
        v6 = (w3 >> s24) | ((w4 & m12) << s8)
        v7 = w4 >> s12

        tl.store(
            dst_row + base_col + 0,
            tl.where(v0 == m20, -1, v0.to(tl.int32)),
            mask=mask_g & (base_col + 0 < cols),
        )
        tl.store(
            dst_row + base_col + 1,
            tl.where(v1 == m20, -1, v1.to(tl.int32)),
            mask=mask_g & (base_col + 1 < cols),
        )
        tl.store(
            dst_row + base_col + 2,
            tl.where(v2 == m20, -1, v2.to(tl.int32)),
            mask=mask_g & (base_col + 2 < cols),
        )
        tl.store(
            dst_row + base_col + 3,
            tl.where(v3 == m20, -1, v3.to(tl.int32)),
            mask=mask_g & (base_col + 3 < cols),
        )
        tl.store(
            dst_row + base_col + 4,
            tl.where(v4 == m20, -1, v4.to(tl.int32)),
            mask=mask_g & (base_col + 4 < cols),
        )
        tl.store(
            dst_row + base_col + 5,
            tl.where(v5 == m20, -1, v5.to(tl.int32)),
            mask=mask_g & (base_col + 5 < cols),
        )
        tl.store(
            dst_row + base_col + 6,
            tl.where(v6 == m20, -1, v6.to(tl.int32)),
            mask=mask_g & (base_col + 6 < cols),
        )
        tl.store(
            dst_row + base_col + 7,
            tl.where(v7 == m20, -1, v7.to(tl.int32)),
            mask=mask_g & (base_col + 7 < cols),
        )

    def dispatch(self, *, block_groups: int) -> CompileKey:
        return self.CompileKey(block_groups=block_groups)

    def get_warmup_keys(self) -> list[CompileKey]:
        return [self.CompileKey(block_groups=_U20_BLOCK_GROUPS)]

    def warmup_inputs(self, key: CompileKey) -> dict[str, Any]:
        return dict(
            src=TritonWarmupTensor(torch.int32, shape=(1, 5)),
            dst=TritonWarmupTensor(torch.int32, shape=(1, 8)),
            rows=1,
            cols=8,
            num_groups=1,
            block_groups=key.block_groups,
        )

    @kernel_launcher
    def __call__(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        *,
        rows: int,
        cols: int,
        num_groups: int,
        block_groups: int = _U20_BLOCK_GROUPS,
    ) -> LaunchSpec:
        grid = (rows, triton.cdiv(num_groups, block_groups))
        return grid, dict(
            src_stride0=src.stride(0),
            dst_stride0=dst.stride(0),
            cols=cols,
            num_groups=num_groups,
            BLOCK_GROUPS=block_groups,
            num_warps=4,
        )


_PACK_TOPK_U20_KERNEL = PackTopkU20Kernel()
_UNPACK_TOPK_U20_KERNEL = UnpackTopkU20Kernel()


def register_dcp_topk_wire_warmup() -> None:
    """Register `u20` pack/unpack Triton kernels for startup JIT warmup."""
    _PACK_TOPK_U20_KERNEL.register_warmup()
    _UNPACK_TOPK_U20_KERNEL.register_warmup()


def pack_topk_u20(
    indices: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bitpack `[rows, cols]` int32 IDs into `[rows, cdiv(cols, 8) * 5]` int32.

    Valid IDs in `[0, 1048574]` are stored verbatim in 20 bits; negative entries
    (`-1`) map to the reserved sentinel `0xFFFFF`.
    """
    assert indices.ndim == 2 and indices.dtype == torch.int32
    rows, cols = indices.shape
    num_groups = cdiv(cols, 8)
    packed_cols = num_groups * 5
    if out is None:
        out = torch.empty((rows, packed_cols), dtype=torch.int32, device=indices.device)
    else:
        assert out.shape == (rows, packed_cols) and out.dtype == torch.int32
    if rows == 0 or cols == 0:
        return out
    if indices.is_cuda and indices.stride(1) == 1 and out.stride(1) == 1:
        _PACK_TOPK_U20_KERNEL(
            indices,
            out,
            rows=rows,
            cols=cols,
            num_groups=num_groups,
        )
        return out
    # Vectorized CPU fallback (exact bit-for-bit mirror of the Triton kernel).
    pad_cols = num_groups * 8
    vals = torch.where(
        indices < 0,
        torch.full_like(indices, DCP_TOPK_U20_SENTINEL),
        indices & DCP_TOPK_U20_SENTINEL,
    ).to(torch.int64)
    if pad_cols > cols:
        pad = torch.full(
            (rows, pad_cols - cols),
            DCP_TOPK_U20_SENTINEL,
            dtype=torch.int64,
            device=indices.device,
        )
        vals = torch.cat((vals, pad), dim=1)
    v = vals.view(rows, num_groups, 8)
    w0 = v[..., 0] | ((v[..., 1] & 0xFFF) << 20)
    w1 = (v[..., 1] >> 12) | (v[..., 2] << 8) | ((v[..., 3] & 0xF) << 28)
    w2 = (v[..., 3] >> 4) | ((v[..., 4] & 0xFFFF) << 16)
    w3 = (v[..., 4] >> 16) | (v[..., 5] << 4) | ((v[..., 6] & 0xFF) << 24)
    w4 = (v[..., 6] >> 8) | (v[..., 7] << 12)
    packed = torch.stack((w0, w1, w2, w3, w4), dim=-1).reshape(rows, packed_cols)
    out.copy_((packed & 0xFFFFFFFF).to(torch.uint32).view(torch.int32))
    return out


def unpack_topk_u20(
    packed: torch.Tensor,
    cols: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unpack `[rows, cdiv(cols, 8) * 5]` bitpacked words into `[rows, cols]` int32."""
    assert packed.ndim == 2 and packed.dtype == torch.int32
    rows, packed_cols = packed.shape
    num_groups = cdiv(cols, 8)
    assert packed_cols == num_groups * 5
    if out is None:
        out = torch.empty((rows, cols), dtype=torch.int32, device=packed.device)
    else:
        assert out.shape == (rows, cols) and out.dtype == torch.int32
    if rows == 0 or cols == 0:
        return out
    if packed.is_cuda and packed.stride(1) == 1 and out.stride(1) == 1:
        _UNPACK_TOPK_U20_KERNEL(
            packed,
            out,
            rows=rows,
            cols=cols,
            num_groups=num_groups,
        )
        return out
    # Vectorized CPU fallback.
    w = (packed.to(torch.int64) & 0xFFFFFFFF).view(rows, num_groups, 5)
    w0, w1, w2, w3, w4 = w[..., 0], w[..., 1], w[..., 2], w[..., 3], w[..., 4]
    v0 = w0 & 0xFFFFF
    v1 = (w0 >> 20) | ((w1 & 0xFF) << 12)
    v2 = (w1 >> 8) & 0xFFFFF
    v3 = (w1 >> 28) | ((w2 & 0xFFFF) << 4)
    v4 = (w2 >> 16) | ((w3 & 0xF) << 16)
    v5 = (w3 >> 4) & 0xFFFFF
    v6 = (w3 >> 24) | ((w4 & 0xFFF) << 8)
    v7 = w4 >> 12
    vals = torch.stack((v0, v1, v2, v3, v4, v5, v6, v7), dim=-1).reshape(
        rows, num_groups * 8
    )[:, :cols]
    out.copy_(torch.where(vals == DCP_TOPK_U20_SENTINEL, -1, vals).to(torch.int32))
    return out


def _pcie_ipc_accepts_ag(comm: Any, inp: torch.Tensor, out: torch.Tensor) -> bool:
    if inp.dim() < 2 or out.dim() < 2:
        return False
    inp_2d = inp.view(inp.shape[0], -1)
    out_2d = out.view(out.shape[0], -1)
    sp_comm = getattr(comm, "fi_pcie_ipc_ar_comm", None)
    if sp_comm is not None and sp_comm.should_use_all_gather(inp_2d, out_2d):
        return True
    ag_comm = getattr(comm, "fi_pcie_ipc_ag_comm", None)
    return bool(ag_comm is not None and ag_comm.should_use(inp_2d, out_2d))


def _subfloor_dma_ring_all_gather(
    dcp_group: Any,
    out: torch.Tensor,
    inp: torch.Tensor,
) -> tuple[Any, torch.Tensor, torch.Tensor] | None:
    """Return `(dma_ring.all_gather, inp_bf16, out_bf16)` for 256 KiB..floor
    indexer gathers when PCIe IPC does not apply and the DMA ring beats NCCL."""
    if (
        not inp.is_cuda
        or not out.is_cuda
        or not inp.is_contiguous()
        or not out.is_contiguous()
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    comm = getattr(dcp_group, "device_communicator", None)
    if comm is None:
        return None
    dma_ring = getattr(comm, "pcie_dma_ring", None)
    if dma_ring is None or getattr(dma_ring, "disabled", True):
        return None
    sharded_min = int(getattr(dma_ring, "sharded_min_bytes", 0))
    world_size = int(getattr(dma_ring, "world_size", 0))
    full_bytes = out.nbytes
    if (
        sharded_min <= 0
        or world_size <= 1
        or not (_DMA_RING_SUBFLOOR_MIN_BYTES <= full_bytes < sharded_min)
        or full_bytes > int(getattr(dma_ring, "max_numel", 0)) * 2
        or full_bytes != inp.nbytes * world_size
        or full_bytes % (world_size * 16) != 0
        or (inp.storage_offset() * inp.element_size()) % 2 != 0
        or (out.storage_offset() * out.element_size()) % 2 != 0
    ):
        return None
    if _pcie_ipc_accepts_ag(comm, inp, out):
        return None
    from vllm.v1.worker.ubatching import dbo_enabled

    if not dbo_enabled():
        curves = getattr(dma_ring, "curves", None)
        curve = curves.get("all_gather") if isinstance(curves, dict) else None
        if curve is not None and curve.lookup(sharded_min) != "dma_ring":
            return None
    inp_words = inp.reshape(-1).view(torch.uint8).view(torch.bfloat16)
    out_words = out.reshape(-1).view(torch.uint8).view(torch.bfloat16)
    return dma_ring.all_gather, inp_words, out_words


def dcp_all_gather_into(
    dcp_group: Any,
    out: torch.Tensor,
    inp: torch.Tensor,
    *,
    use_handoff: bool = False,
) -> None:
    """Dim-0 `all_gather_into` over PCIe IPC, DMA ring (incl. sub-floor), or NCCL."""
    subfloor = _subfloor_dma_ring_all_gather(dcp_group, out, inp)
    if subfloor is not None:
        ring_ag, inp_words, out_words = subfloor
        if use_handoff:
            dbo_comm_handoff(ring_ag, inp_words, out=out_words)
        else:
            ring_ag(inp_words, out=out_words)
        return
    if use_handoff:
        dbo_comm_handoff(dcp_group.all_gather_into, out, inp)
    else:
        dcp_group.all_gather_into(out, inp)


def _all_gather_dim0(
    dcp_group: Any,
    wire: torch.Tensor,
    *,
    use_handoff: bool,
) -> torch.Tensor:
    """Dim-0 all-gather via `all_gather_into` when available, else `all_gather`."""
    all_gather_into = getattr(dcp_group, "all_gather_into", None)
    world_size = getattr(dcp_group, "world_size", None)
    if callable(all_gather_into) and isinstance(world_size, int) and world_size > 1:
        gathered = wire.new_empty((world_size * wire.shape[0], *wire.shape[1:]))
        dcp_all_gather_into(dcp_group, gathered, wire, use_handoff=use_handoff)
        return gathered
    if use_handoff:
        return dbo_comm_handoff(dcp_group.all_gather, wire, dim=0)
    return dcp_group.all_gather(wire, dim=0)


def all_gather_topk_indices(
    local_topk: torch.Tensor,
    out: torch.Tensor,
    num_positions: int | None,
    dcp_group: Any,
    *,
    use_handoff: bool = False,
) -> None:
    """All-gather owner-sharded `[shard_rows, k]` int32 IDs into `[rows, k]`.

    Uses `u16` (2.0 B/idx) when `num_positions <= 65535`, `u20` bitpack
    (2.5 B/idx) when `num_positions <= 1048575`, and `int32` (4.0 B/idx) above.
    """
    rows, cols = out.shape
    if rows == 0 or cols == 0:
        return
    fmt = dcp_topk_wire_format(num_positions)
    if fmt == "u16":
        # View as BF16 so PCIe IPC, PcieDmaRing, and PyNccl transfer 2-byte
        # words verbatim without requiring native uint16 NCCL types.
        wire = (
            torch.where(local_topk < 0, DCP_TOPK_U16_SENTINEL, local_topk)
            .to(torch.uint16)
            .view(torch.bfloat16)
        )
        gathered_wire = _all_gather_dim0(dcp_group, wire, use_handoff=use_handoff)
        out.copy_(gathered_wire[:rows].view(torch.uint16))
        out.masked_fill_(out == DCP_TOPK_U16_SENTINEL, -1)
    elif fmt == "u20":
        wire = pack_topk_u20(local_topk)
        gathered_wire = _all_gather_dim0(dcp_group, wire, use_handoff=use_handoff)
        unpack_topk_u20(gathered_wire[:rows], cols, out=out)
    else:
        gathered_ids = _all_gather_dim0(
            dcp_group, local_topk.contiguous(), use_handoff=use_handoff
        )
        out.copy_(gathered_ids[:rows])
