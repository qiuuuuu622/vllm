# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels for CUDA-Graph-safe PCIe IPC sharded DCP top-k merge."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    LaunchSpec,
    TritonWarmupTensor,
    VllmTritonJitKernel,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

_DEFAULT_BLOCK_SIZE = 512


def _merge_topk_and_interleave(vllm_config: Any) -> tuple[int, int]:
    hf_cfg = vllm_config.model_config.hf_text_config
    topk = hf_cfg.index_topk
    interleave = vllm_config.parallel_config.cp_kv_cache_interleave_size
    kpool = getattr(hf_cfg, "index_kpool", None) or 1
    return (topk // kpool, interleave // kpool) if kpool > 1 else (topk, interleave)


def _current_dcp_rank() -> int:
    try:
        from vllm.distributed.parallel_state import get_dcp_group

        return int(get_dcp_group().rank_in_group)
    except Exception:
        return 0


class PackScatterDCPTopkKernel(
    VllmTritonJitKernel["PackScatterDCPTopkKernel.CompileKey"]
):
    """Fused pack + owner-targeted PCIe IPC scatter (4B compact & 8B fallback)."""

    @dataclass(frozen=True, slots=True)
    class CompileKey:
        my_rank: int
        world_size: int
        compact: bool
        wire_score_bits: int
        local_id_bits: int
        cp_interleave: int
        has_row_starts: bool
        topk: int
        block_size: int
        launch_pdl: bool

    @staticmethod
    @triton.jit(
        do_not_specialize=[
            "logits_stride0",
            "logits_stride1",
            "topk_indices_stride0",
            "topk_indices_stride1",
            "num_cols",
            "num_rows",
            "shard_rows",
            "max_shard_rows",
        ]
    )
    def kernel(
        logits,
        topk_indices,
        row_starts,
        peer_inbox_ptrs,
        write_seq,
        logits_stride0,
        logits_stride1,
        topk_indices_stride0,
        topk_indices_stride1,
        num_cols,
        num_rows,
        shard_rows,
        max_shard_rows,
        MY_RANK: tl.constexpr,
        WORLD_SIZE: tl.constexpr,
        COMPACT: tl.constexpr,
        WIRE_SCORE_BITS: tl.constexpr,
        LOCAL_ID_BITS: tl.constexpr,
        CP_INTERLEAVE: tl.constexpr,
        HAS_ROW_STARTS: tl.constexpr,
        TOPK: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        launch_pdl: tl.constexpr,
    ):
        pid0 = tl.program_id(0)
        owner_idx = pid0 // shard_rows
        local_r = pid0 - owner_idx * shard_rows
        # Rotate destination rank per sender to avoid N-to-1 PCIe RX incast.
        is_pow2: tl.constexpr = (WORLD_SIZE & (WORLD_SIZE - 1)) == 0
        owner = owner_idx ^ MY_RANK if is_pow2 else (owner_idx + MY_RANK) % WORLD_SIZE
        row = owner * shard_rows + local_r
        cols = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = cols < TOPK
        slot = (tl.load(write_seq) & 1).to(tl.int64)
        peer_ptr_u64 = tl.load(peer_inbox_ptrs.to(tl.pointer_type(tl.uint64)) + owner)
        dst_row_idx = (slot * WORLD_SIZE + MY_RANK) * max_shard_rows + local_r
        if launch_pdl:
            tl.extra.cuda.gdc_wait()

        in_bounds = row < num_rows
        safe_row = tl.minimum(row, tl.maximum(num_rows - 1, 0))
        safe_row_i64, cols_i64 = safe_row.to(tl.int64), cols.to(tl.int64)
        local_idx = tl.load(
            topk_indices
            + safe_row_i64 * topk_indices_stride0
            + cols_i64 * topk_indices_stride1,
            mask=mask & in_bounds,
            other=-1,
        )
        valid = local_idx >= 0
        safe_local_idx = tl.maximum(local_idx, 0)
        row_start = tl.load(row_starts + safe_row) if HAS_ROW_STARTS else 0
        score_col = tl.minimum(safe_local_idx + row_start, tl.maximum(num_cols - 1, 0))
        score = tl.load(
            logits
            + safe_row_i64 * logits_stride0
            + score_col.to(tl.int64) * logits_stride1,
            mask=mask & valid,
            other=-float("inf"),
        )

        if COMPACT:
            bits_i32 = score.to(tl.int32, bitcast=True)
            bits_u32 = bits_i32.to(tl.uint32, bitcast=True)
            one_u32, zero_u32 = tl.cast(1, tl.uint32), tl.cast(0, tl.uint32)
            sign_mask = tl.where(bits_i32 < 0, zero_u32 - one_u32, one_u32 << 31)
            shift_u32 = tl.cast(32 - WIRE_SCORE_BITS, tl.uint32)
            sf = (bits_u32 ^ sign_mask) >> shift_u32
            sf = tl.where(sf == zero_u32, one_u32, sf)
            lid_u32 = safe_local_idx.to(tl.uint32) & tl.cast(
                (1 << LOCAL_ID_BITS) - 1, tl.uint32
            )
            word = tl.where(valid, (sf << shift_u32) | lid_u32, zero_u32)
            peer_base = peer_ptr_u64.to(tl.pointer_type(tl.int32))
            tl.store(
                peer_base + dst_row_idx * TOPK + cols_i64,
                word.to(tl.int32, bitcast=True),
                mask=mask,
            )
        else:
            gid = (
                (safe_local_idx // CP_INTERLEAVE) * (WORLD_SIZE * CP_INTERLEAVE)
                + MY_RANK * CP_INTERLEAVE
                + safe_local_idx % CP_INTERLEAVE
            )
            gid = tl.where(valid, gid, -1)
            peer_base = peer_ptr_u64.to(tl.pointer_type(tl.float32))
            dst_base = peer_base + (dst_row_idx * TOPK + cols_i64) * 2
            tl.store(dst_base, score, mask=mask)
            tl.store(dst_base + 1, gid.to(tl.float32), mask=mask)

        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()

    def dispatch(
        self,
        *,
        compact: bool,
        has_row_starts: bool,
        launch_pdl: bool,
        **fields: int,
    ) -> CompileKey:
        return self.CompileKey(
            **fields,
            compact=compact,
            has_row_starts=has_row_starts,
            launch_pdl=launch_pdl,
        )

    def get_warmup_keys(self, vllm_config: Any) -> list[CompileKey]:
        from vllm.model_executor.kernels.attention.dsa.dcp_topk_pcie_sharded import (
            dcp_topk_pcie_sharded_enabled,
        )
        from vllm.model_executor.kernels.attention.dsa.dcp_topk_plan import (
            dcp_topk_compact_wire_spec,
        )

        w = vllm_config.parallel_config.decode_context_parallel_size
        if w <= 1 or not dcp_topk_pcie_sharded_enabled():
            return []
        topk, interleave = _merge_topk_and_interleave(vllm_config)
        if topk <= 0:
            return []
        mcfg = vllm_config.model_config
        kpool = getattr(mcfg.hf_text_config, "index_kpool", None) or 1
        num_pos = mcfg.max_model_len // kpool
        logits_dt = getattr(
            torch,
            vllm_config.attention_config.resolve_indexer_logits_dtype("float32"),
        )
        spec = dcp_topk_compact_wire_spec(num_pos, w, interleave, logits_dt)
        common = dict(
            my_rank=_current_dcp_rank(),
            world_size=w,
            has_row_starts=(False, True),
            topk=topk,
            block_size=_DEFAULT_BLOCK_SIZE,
            launch_pdl=current_platform.is_arch_support_pdl(),
        )
        if spec is not None:
            return self._trace_dispatch(self.dispatch)(
                **common,
                compact=True,
                wire_score_bits=spec.wire_score_bits,
                local_id_bits=spec.local_id_bits,
                cp_interleave=1,
            )
        return self._trace_dispatch(self.dispatch)(
            **common,
            compact=False,
            wire_score_bits=0,
            local_id_bits=0,
            cp_interleave=interleave,
        )

    def warmup_inputs(self, key: CompileKey) -> dict[str, Any]:
        return dict(
            logits=TritonWarmupTensor(torch.float32, shape=(1, 1)),
            topk_indices=TritonWarmupTensor(torch.int32, shape=(1, key.topk)),
            row_starts_arg=TritonWarmupTensor(torch.int32),
            peer_inbox_ptrs=TritonWarmupTensor(torch.int64, shape=(key.world_size,)),
            write_seq=TritonWarmupTensor(torch.int64, shape=(1,)),
            num_cols=1,
            num_rows=1,
            shard_rows=1,
            max_shard_rows=1,
            my_rank=key.my_rank,
            world_size=key.world_size,
            compact=key.compact,
            wire_score_bits=key.wire_score_bits,
            local_id_bits=key.local_id_bits,
            cp_interleave=key.cp_interleave,
            has_row_starts=key.has_row_starts,
            topk=key.topk,
            block_size=key.block_size,
            launch_pdl=key.launch_pdl,
        )

    @kernel_launcher
    def __call__(
        self,
        logits: torch.Tensor,
        topk_indices: torch.Tensor,
        row_starts_arg: torch.Tensor,
        peer_inbox_ptrs: torch.Tensor,
        write_seq: torch.Tensor,
        *,
        num_cols: int,
        num_rows: int,
        shard_rows: int,
        max_shard_rows: int,
        my_rank: int,
        world_size: int,
        compact: bool,
        wire_score_bits: int,
        local_id_bits: int,
        cp_interleave: int,
        has_row_starts: bool,
        topk: int,
        block_size: int,
        launch_pdl: bool,
    ) -> LaunchSpec:
        grid = (world_size * shard_rows, triton.cdiv(topk, block_size))
        return grid, dict(
            row_starts=row_starts_arg,
            MY_RANK=my_rank,
            WORLD_SIZE=world_size,
            COMPACT=compact,
            WIRE_SCORE_BITS=wire_score_bits if compact else 0,
            LOCAL_ID_BITS=local_id_bits if compact else 0,
            CP_INTERLEAVE=1 if compact else cp_interleave,
            HAS_ROW_STARTS=has_row_starts,
            TOPK=topk,
            BLOCK_SIZE=block_size,
            launch_pdl=launch_pdl,
            num_warps=8,
        )


_PACK_SCATTER_DCP_TOPK_KERNEL = PackScatterDCPTopkKernel()
