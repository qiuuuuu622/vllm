# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Indexer KV AllGather workspace, pack/deinterleave kernels, and sharded dispatch.

Under pure-prefill DCP (`dcp_world_size > 1`, no PCP), each rank packs its local
indexer K cache shard (`val_bytes + scale_bytes` per token, e.g. 132 B for FP8),
all-gathers the full K context via `get_dcp_group().all_gather_into`
(`PcieDmaRing` / PCIe IPC), deinterleaves into contiguous global `(k_quant,
k_scale)`, scores only its local `ceil(M / dcp_world_size)` query slice against
the full context (100% exact top-k recall), and all-gathers winning IDs with the
compact `u16` / `u20` / `i32` codec.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from vllm import envs
from vllm.config import VllmConfig
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    LaunchSpec,
    TritonWarmupTensor,
    VllmTritonJitKernel,
)
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import round_up

# Minimum query rows in a prefill chunk to use Indexer KV AllGather + M/W
# sharded scoring instead of local scoring + DCP top-k merge.
DCP_INDEXER_KV_GATHER_MIN_ROWS = 256
# Pack 4 rows per wire row (4 * 132 = 528 B, 4 * 68 = 272 B -> 16-byte aligned)
# so both PcieDmaRing and FlashInfer PCIe IPC AllGather accept the shard.
DCP_INDEXER_GATHER_ROW_GROUP = 4
_GATHER_WORKSPACE_ALIGN = 64


@dataclass(frozen=True, slots=True)
class DCPIndexerKVGatherMetadata:
    """Per-chunk metadata for pure-prefill DCP KV AllGather + M/W sharded scoring."""

    # [num_reqs + 1] int32: cumulative max-rank local KV rows per request.
    shard_req_starts: torch.Tensor
    num_shard_rows: int
    # Padded to a multiple of DCP_INDEXER_GATHER_ROW_GROUP (16B-aligned wire).
    shard_rows: int
    # This DCP rank's local query slice within the chunk [0, M).
    local_q_start: int
    local_q_end: int
    # Uniform padded query rows per rank: ceil(M / dcp_world_size).
    shard_q_rows: int
    # [local_m] int32: global K bounds in the deinterleaved buffer for dense scoring.
    local_cu_seqlen_ks: torch.Tensor
    local_cu_seqlen_ke: torch.Tensor
    # Per-request segment bounds for FlashInfer SM120 fused ragged prefill.
    local_cu_seqlens_q: torch.Tensor | None
    local_q_causal_offsets: torch.Tensor | None
    compress_ratio: int
    # DCP interleave size in units of compressed states.
    cp_interleave: int


def dcp_indexer_gather_shard_rows(
    vllm_config: VllmConfig,
    compress_ratio: int = 1,
    *,
    apply_token_cap: bool = True,
) -> int:
    """Max rank-local KV rows sized for the shared Indexer DCP gather workspace.

    When `apply_token_cap=True` (default), caps initial pre-allocation by
    `VLLM_DCP_GATHER_MAX_TOKENS` (when > 0). Pass `apply_token_cap=False` for
    the uncapped `max_model_len` eligibility ceiling used with on-demand
    workspace growth.
    """
    parallel_config = vllm_config.parallel_config
    interleave = VllmConfig.estimated_cp_kv_cache_interleave_size(vllm_config)
    dcp_size = parallel_config.decode_context_parallel_size
    if compress_ratio > 1 and interleave % compress_ratio == 0:
        interleave //= compress_ratio
    raw_max_len = vllm_config.model_config.max_model_len
    if apply_token_cap:
        cap = envs.VLLM_DCP_GATHER_MAX_TOKENS
        if cap > 0:
            raw_max_len = min(raw_max_len, cap)
    max_len = raw_max_len // max(1, compress_ratio)
    group = interleave * max(1, dcp_size)
    rows = math.ceil(max_len / group) * interleave + 16 * interleave
    return round_up(rows, _GATHER_WORKSPACE_ALIGN)


def indexer_head_dim_from_config(cfg: Any) -> int:
    """Resolve the indexer head dimension from top-level or nested `dsa_config`."""
    if cfg is None:
        return 0
    return int(
        getattr(cfg, "index_head_dim", 0)
        or getattr(getattr(cfg, "dsa_config", None), "index_head_dim", 0)
        or 0
    )


def indexer_num_heads_from_config(cfg: Any) -> int:
    """Resolve the indexer head count from top-level or nested `dsa_config`."""
    if cfg is None:
        return 0
    dsa_cfg = getattr(cfg, "dsa_config", None)
    return int(
        getattr(cfg, "index_n_heads", 0)
        or getattr(cfg, "index_num_heads", 0)
        or getattr(dsa_cfg, "index_n_heads", 0)
        or getattr(dsa_cfg, "index_num_heads", 0)
        or 0
    )


def indexer_topk_from_config(cfg: Any) -> int:
    """Resolve the indexer top-k count from top-level or nested `dsa_config`."""
    if cfg is None:
        return 0
    return int(
        getattr(cfg, "index_topk", 0)
        or getattr(getattr(cfg, "dsa_config", None), "index_topk", 0)
        or 0
    )


def indexer_kv_row_layout(
    head_dim: int, quant_block_size: int, use_fp4_cache: bool
) -> tuple[int, int, int]:
    """Return `(val_bytes, scale_bytes, row_bytes)` for one indexer KV row."""
    if use_fp4_cache:
        val_bytes = head_dim // 2
        scale_bytes = head_dim // 32
    else:
        val_bytes = head_dim
        scale_bytes = (head_dim // quant_block_size) * 4
    return val_bytes, scale_bytes, val_bytes + scale_bytes


class IndexerDCPGatherWorkspace:
    """Shared per-microbatch `(shard, gathered)` byte buffers across all layers."""

    _exclude_from_weight_snapshot = True

    def __init__(
        self,
        shard_rows: int,
        world_size: int,
        row_bytes: int,
        slots: int,
        device: int | torch.device,
    ) -> None:
        self.world_size = world_size
        self.row_bytes = row_bytes
        self.device = torch.device(device)
        self.slots: list[tuple[torch.Tensor, torch.Tensor]] = [
            self._alloc(shard_rows) for _ in range(slots)
        ]

    def _alloc(self, shard_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.empty(
                (shard_rows, self.row_bytes), dtype=torch.uint8, device=self.device
            ),
            torch.empty(
                (self.world_size * shard_rows, self.row_bytes),
                dtype=torch.uint8,
                device=self.device,
            ),
        )

    def ensure_capacity(self, shard_rows: int, slots: int = 1) -> None:
        cap = max(shard_rows, self.slots[0][0].shape[0] if self.slots else shard_rows)
        while len(self.slots) < slots:
            self.slots.append(self._alloc(cap))
        for slot, (shard, _) in enumerate(self.slots):
            if shard_rows > shard.shape[0]:
                self.slots[slot] = self._alloc(shard_rows)

    def get_slot(self, slot: int, shard_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        if slot >= len(self.slots):
            self.ensure_capacity(shard_rows, slots=slot + 1)
        shard, gathered = self.slots[slot]
        if shard_rows > shard.shape[0]:
            shard, gathered = self._alloc(shard_rows)
            self.slots[slot] = (shard, gathered)
        return shard[:shard_rows], gathered[: self.world_size * shard_rows]


_INDEXER_DCP_GATHER_WORKSPACES: dict[
    tuple[str, int, int, int | None], IndexerDCPGatherWorkspace
] = {}


def get_indexer_dcp_gather_workspace(
    group: Any,
    shard_rows: int,
    row_bytes: int,
    slots: int,
    device: int | torch.device,
) -> IndexerDCPGatherWorkspace:
    """Return the shared per-microbatch Indexer DCP gather workspace."""
    dev = torch.device(device)
    key = (
        getattr(group, "unique_name", ""),
        int(group.world_size),
        int(row_bytes),
        dev.index,
    )
    ws = _INDEXER_DCP_GATHER_WORKSPACES.get(key)
    if ws is None:
        ws = IndexerDCPGatherWorkspace(
            shard_rows, int(group.world_size), row_bytes, slots, dev
        )
        _INDEXER_DCP_GATHER_WORKSPACES[key] = ws
    else:
        ws.ensure_capacity(shard_rows, slots=slots)
    return ws


def close_indexer_dcp_gather_workspaces(group_name: str | None = None) -> None:
    """Release cached Indexer DCP gather workspaces."""
    for key in [
        k for k in _INDEXER_DCP_GATHER_WORKSPACES if group_name in (None, k[0])
    ]:
        _INDEXER_DCP_GATHER_WORKSPACES.pop(key, None)


class PackLocalIndexerKVKernel(
    VllmTritonJitKernel["PackLocalIndexerKVKernel.CompileKey"]
):
    """Pack paged local indexer K values + scales into contiguous shard rows."""

    @dataclass(frozen=True, slots=True)
    class CompileKey:
        block_size: int
        val_bytes: int
        scale_bytes: int

    @staticmethod
    @triton.jit(
        do_not_specialize=[
            "cache_block_stride",
            "bt_stride0",
            "num_reqs",
        ]
    )
    def kernel(
        kv_cache_ptr,
        shard_ptr,
        block_table_ptr,
        local_cu_seq_lens_ptr,
        shard_req_starts_ptr,
        cache_block_stride,
        bt_stride0,
        num_reqs,
        BLOCK_SIZE: tl.constexpr,
        VAL_BYTES: tl.constexpr,
        SCALE_BYTES: tl.constexpr,
    ):
        row = tl.program_id(0)
        lo = 0
        hi = num_reqs
        while lo + 1 < hi:
            mid = (lo + hi) >> 1
            if tl.load(shard_req_starts_ptr + mid) <= row:
                lo = mid
            else:
                hi = mid
        req = lo
        loc = row - tl.load(shard_req_starts_ptr + req)
        local_len = tl.load(local_cu_seq_lens_ptr + req + 1) - tl.load(
            local_cu_seq_lens_ptr + req
        )
        if loc < local_len:
            block_idx = tl.load(
                block_table_ptr
                + tl.cast(req, tl.int64) * bt_stride0
                + (loc // BLOCK_SIZE).to(tl.int64)
            ).to(tl.int64)
            in_block = (loc % BLOCK_SIZE).to(tl.int64)
            src_block_base = block_idx * cache_block_stride
            row_bytes: tl.constexpr = VAL_BYTES + SCALE_BYTES
            dst_row_base = row.to(tl.int64) * row_bytes

            val_offs = tl.arange(0, VAL_BYTES)
            vals = tl.load(
                kv_cache_ptr + src_block_base + in_block * VAL_BYTES + val_offs
            )
            tl.store(shard_ptr + dst_row_base + val_offs, vals)

            scale_offs = tl.arange(0, SCALE_BYTES)
            scales = tl.load(
                kv_cache_ptr
                + src_block_base
                + BLOCK_SIZE * VAL_BYTES
                + in_block * SCALE_BYTES
                + scale_offs
            )
            tl.store(shard_ptr + dst_row_base + VAL_BYTES + scale_offs, scales)

    def dispatch(
        self, *, block_size: int, val_bytes: int, scale_bytes: int
    ) -> CompileKey:
        return self.CompileKey(
            block_size=block_size, val_bytes=val_bytes, scale_bytes=scale_bytes
        )

    def get_warmup_keys(self, vllm_config: VllmConfig) -> list[CompileKey]:
        if vllm_config.parallel_config.decode_context_parallel_size <= 1:
            return []
        cfg = vllm_config.model_config.hf_text_config
        head_dim = indexer_head_dim_from_config(cfg)
        if head_dim <= 0 or (head_dim & (head_dim - 1)) != 0:
            return []
        use_fp4 = (
            vllm_config.attention_config.resolve_indexer_kv_dtype("fp8") == "mxfp4"
        )
        val_bytes, scale_bytes, _ = indexer_kv_row_layout(head_dim, head_dim, use_fp4)
        return [
            self.CompileKey(block_size=64, val_bytes=val_bytes, scale_bytes=scale_bytes)
        ]

    def warmup_inputs(self, key: CompileKey) -> dict[str, Any]:
        row_bytes = key.val_bytes + key.scale_bytes
        return dict(
            kv_cache=TritonWarmupTensor(
                torch.uint8, shape=(1, key.block_size, row_bytes)
            ),
            shard=TritonWarmupTensor(torch.uint8, shape=(1, row_bytes)),
            block_table=TritonWarmupTensor(torch.int32, shape=(1, 1)),
            local_cu_seq_lens=TritonWarmupTensor(torch.int32, shape=(2,)),
            shard_req_starts=TritonWarmupTensor(torch.int32, shape=(2,)),
            num_shard_rows=1,
            num_reqs=1,
            block_size=key.block_size,
            val_bytes=key.val_bytes,
            scale_bytes=key.scale_bytes,
        )

    @kernel_launcher
    def __call__(
        self,
        kv_cache: torch.Tensor,
        shard: torch.Tensor,
        block_table: torch.Tensor,
        local_cu_seq_lens: torch.Tensor,
        shard_req_starts: torch.Tensor,
        *,
        num_shard_rows: int,
        num_reqs: int,
        block_size: int,
        val_bytes: int,
        scale_bytes: int,
    ) -> LaunchSpec:
        return (num_shard_rows,), dict(
            cache_block_stride=kv_cache.stride(0),
            bt_stride0=block_table.stride(0),
            num_reqs=num_reqs,
            BLOCK_SIZE=block_size,
            VAL_BYTES=val_bytes,
            SCALE_BYTES=scale_bytes,
            num_warps=1,
        )


class DeinterleaveIndexerKVKernel(
    VllmTritonJitKernel["DeinterleaveIndexerKVKernel.CompileKey"]
):
    """Deinterleave rank-major gathered KV rows into global `(k_quant, k_scale)`."""

    @dataclass(frozen=True, slots=True)
    class CompileKey:
        dcp_world: int
        cp_interleave: int
        val_bytes: int
        scale_bytes: int

    @staticmethod
    @triton.jit(
        do_not_specialize=[
            "shard_rows",
            "num_reqs",
        ]
    )
    def kernel(
        gathered_ptr,
        k_quant_ptr,
        k_scale_ptr,
        cu_seq_lens_ptr,
        shard_req_starts_ptr,
        shard_rows,
        num_reqs,
        DCP_WORLD: tl.constexpr,
        CP_INTERLEAVE: tl.constexpr,
        VAL_BYTES: tl.constexpr,
        SCALE_BYTES: tl.constexpr,
    ):
        gid = tl.program_id(0)
        lo = 0
        hi = num_reqs
        while lo + 1 < hi:
            mid = (lo + hi) >> 1
            if tl.load(cu_seq_lens_ptr + mid) <= gid:
                lo = mid
            else:
                hi = mid
        req = lo
        t = gid - tl.load(cu_seq_lens_ptr + req)
        group_size: tl.constexpr = DCP_WORLD * CP_INTERLEAVE
        cycle = t // group_size
        rem = t - cycle * group_size
        owner = rem // CP_INTERLEAVE
        in_grp = rem - owner * CP_INTERLEAVE
        loc = cycle * CP_INTERLEAVE + in_grp

        req_shard_start = tl.load(shard_req_starts_ptr + req)
        src_row = owner.to(tl.int64) * shard_rows + (req_shard_start + loc).to(tl.int64)
        row_bytes: tl.constexpr = VAL_BYTES + SCALE_BYTES
        src_base = src_row * row_bytes

        val_offs = tl.arange(0, VAL_BYTES)
        vals = tl.load(gathered_ptr + src_base + val_offs)
        tl.store(k_quant_ptr + gid.to(tl.int64) * VAL_BYTES + val_offs, vals)

        scale_offs = tl.arange(0, SCALE_BYTES)
        scales = tl.load(gathered_ptr + src_base + VAL_BYTES + scale_offs)
        tl.store(k_scale_ptr + gid.to(tl.int64) * SCALE_BYTES + scale_offs, scales)

    def dispatch(
        self,
        *,
        dcp_world: int,
        cp_interleave: int,
        val_bytes: int,
        scale_bytes: int,
    ) -> CompileKey:
        return self.CompileKey(
            dcp_world=dcp_world,
            cp_interleave=cp_interleave,
            val_bytes=val_bytes,
            scale_bytes=scale_bytes,
        )

    def get_warmup_keys(self, vllm_config: VllmConfig) -> list[CompileKey]:
        pc = vllm_config.parallel_config
        if pc.decode_context_parallel_size <= 1:
            return []
        cfg = vllm_config.model_config.hf_text_config
        head_dim = indexer_head_dim_from_config(cfg)
        if head_dim <= 0 or (head_dim & (head_dim - 1)) != 0:
            return []
        use_fp4 = (
            vllm_config.attention_config.resolve_indexer_kv_dtype("fp8") == "mxfp4"
        )
        val_bytes, scale_bytes, _ = indexer_kv_row_layout(head_dim, head_dim, use_fp4)
        interleave = VllmConfig.estimated_cp_kv_cache_interleave_size(vllm_config)
        return [
            self.CompileKey(
                dcp_world=pc.decode_context_parallel_size,
                cp_interleave=interleave,
                val_bytes=val_bytes,
                scale_bytes=scale_bytes,
            )
        ]

    def warmup_inputs(self, key: CompileKey) -> dict[str, Any]:
        row_bytes = key.val_bytes + key.scale_bytes
        return dict(
            gathered=TritonWarmupTensor(torch.uint8, shape=(key.dcp_world, row_bytes)),
            k_quant=TritonWarmupTensor(torch.uint8, shape=(1, key.val_bytes)),
            k_scale=TritonWarmupTensor(torch.uint8, shape=(1, key.scale_bytes)),
            cu_seq_lens=TritonWarmupTensor(torch.int32, shape=(2,)),
            shard_req_starts=TritonWarmupTensor(torch.int32, shape=(2,)),
            total_seq_lens=1,
            shard_rows=1,
            num_reqs=1,
            dcp_world=key.dcp_world,
            cp_interleave=key.cp_interleave,
            val_bytes=key.val_bytes,
            scale_bytes=key.scale_bytes,
        )

    @kernel_launcher
    def __call__(
        self,
        gathered: torch.Tensor,
        k_quant: torch.Tensor,
        k_scale: torch.Tensor,
        cu_seq_lens: torch.Tensor,
        shard_req_starts: torch.Tensor,
        *,
        total_seq_lens: int,
        shard_rows: int,
        num_reqs: int,
        dcp_world: int,
        cp_interleave: int,
        val_bytes: int,
        scale_bytes: int,
    ) -> LaunchSpec:
        return (total_seq_lens,), dict(
            shard_rows=shard_rows,
            num_reqs=num_reqs,
            DCP_WORLD=dcp_world,
            CP_INTERLEAVE=cp_interleave,
            VAL_BYTES=val_bytes,
            SCALE_BYTES=scale_bytes,
            num_warps=1,
        )


_PACK_LOCAL_INDEXER_KV_KERNEL = PackLocalIndexerKVKernel()
_DEINTERLEAVE_INDEXER_KV_KERNEL = DeinterleaveIndexerKVKernel()


def register_dcp_indexer_kv_gather_warmup() -> None:
    """Register pack/deinterleave Triton kernels for startup JIT warmup."""
    _PACK_LOCAL_INDEXER_KV_KERNEL.register_warmup()
    _DEINTERLEAVE_INDEXER_KV_KERNEL.register_warmup()


def pack_local_indexer_kv(
    kv_cache: torch.Tensor,
    shard: torch.Tensor,
    block_table: torch.Tensor,
    local_cu_seq_lens: torch.Tensor,
    shard_req_starts: torch.Tensor,
    num_shard_rows: int,
    val_bytes: int,
    scale_bytes: int,
) -> None:
    """Pack paged local indexer K values + scales into `shard[:num_shard_rows]`."""
    num_reqs = block_table.shape[0]
    if num_shard_rows == 0 or num_reqs == 0:
        return
    block_size = kv_cache.shape[1]
    assert block_table.stride(1) == 1
    if kv_cache.is_cuda:
        _PACK_LOCAL_INDEXER_KV_KERNEL(
            kv_cache.view(torch.uint8),
            shard,
            block_table,
            local_cu_seq_lens,
            shard_req_starts,
            num_shard_rows=num_shard_rows,
            num_reqs=num_reqs,
            block_size=block_size,
            val_bytes=val_bytes,
            scale_bytes=scale_bytes,
        )
        return
    # CPU fallback for unit tests.
    raw = kv_cache.view(torch.uint8)
    starts = shard_req_starts.tolist()
    local_cu = local_cu_seq_lens.tolist()
    for r in range(num_reqs):
        local_len = local_cu[r + 1] - local_cu[r]
        base = starts[r]
        for loc in range(local_len):
            blk = int(block_table[r, loc // block_size].item())
            off = loc % block_size
            blk_flat = raw[blk].reshape(-1)
            v0 = off * val_bytes
            s0 = block_size * val_bytes + off * scale_bytes
            shard[base + loc, :val_bytes] = blk_flat[v0 : v0 + val_bytes]
            shard[base + loc, val_bytes : val_bytes + scale_bytes] = blk_flat[
                s0 : s0 + scale_bytes
            ]


def deinterleave_indexer_kv(
    gathered: torch.Tensor,
    k_quant: torch.Tensor,
    k_scale: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    shard_req_starts: torch.Tensor,
    total_seq_lens: int,
    shard_rows: int,
    dcp_world: int,
    cp_interleave: int,
    val_bytes: int,
    scale_bytes: int,
) -> None:
    """Deinterleave rank-major `gathered` into contiguous `(k_quant, k_scale)`."""
    num_reqs = cu_seq_lens.shape[0] - 1
    if total_seq_lens == 0 or num_reqs == 0:
        return
    if gathered.is_cuda:
        _DEINTERLEAVE_INDEXER_KV_KERNEL(
            gathered,
            k_quant.view(torch.uint8),
            k_scale.view(torch.uint8),
            cu_seq_lens,
            shard_req_starts,
            total_seq_lens=total_seq_lens,
            shard_rows=shard_rows,
            num_reqs=num_reqs,
            dcp_world=dcp_world,
            cp_interleave=cp_interleave,
            val_bytes=val_bytes,
            scale_bytes=scale_bytes,
        )
        return
    # CPU fallback for unit tests.
    cu = cu_seq_lens.tolist()
    starts = shard_req_starts.tolist()
    kq_u8 = k_quant.view(torch.uint8)
    ks_u8 = k_scale.view(torch.uint8)
    group = dcp_world * cp_interleave
    for r in range(num_reqs):
        seq_start, seq_end = cu[r], cu[r + 1]
        req_shard_start = starts[r]
        for t in range(seq_end - seq_start):
            cycle, rem = divmod(t, group)
            owner, in_grp = divmod(rem, cp_interleave)
            loc = cycle * cp_interleave + in_grp
            src_row = owner * shard_rows + req_shard_start + loc
            kq_u8[seq_start + t] = gathered[src_row, :val_bytes]
            ks_u8[seq_start + t] = gathered[
                src_row, val_bytes : val_bytes + scale_bytes
            ]
