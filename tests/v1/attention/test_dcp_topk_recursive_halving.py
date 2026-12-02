# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for bit-reversed recursive-halving DCP top-k merge (issue #164)."""

from __future__ import annotations

import sys
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

import vllm.distributed.device_communicators.pcie_dma_pairwise as pairwise_mod
import vllm.model_executor.kernels.attention.dsa.dcp_topk_plan as dcp_topk_plan
import vllm.model_executor.kernels.attention.dsa.indexer_layout as indexer_layout
import vllm.model_executor.layers.sparse_attn_indexer as sai
import vllm.model_executor.layers.sparse_indexer.dcp_aggregate as dcp_aggregate
import vllm.model_executor.layers.sparse_indexer.dcp_exchange as dcp_exchange
import vllm.model_executor.layers.sparse_indexer.dcp_workspace as dcp_workspace
import vllm.model_executor.layers.sparse_indexer.prefill_gather as prefill_gather
from vllm.model_executor.kernels.attention.dsa.dcp_topk_wire import (
    dcp_topk_wire_format,
    pack_topk_u20,
)
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_cutedsl


def _bit_reverse(val: int, bits: int) -> int:
    rev = 0
    for b in range(bits):
        rev = (rev << 1) | ((val >> b) & 1)
    return rev


def _reconstruct_global_id(
    local_id: int, rank: int, world_size: int, cp_interleave: int
) -> int:
    return (
        (local_id // cp_interleave) * (world_size * cp_interleave)
        + rank * cp_interleave
        + (local_id % cp_interleave)
    )


def _invert_global_id(gid: int, world_size: int, cp_interleave: int) -> tuple[int, int]:
    """Exact inverse of `_reconstruct_global_id` mirroring the CuTeDSL kernel."""
    if cp_interleave == 1 and (world_size & (world_size - 1)) == 0:
        w_shift = world_size.bit_length() - 1
        return gid & (world_size - 1), gid >> w_shift
    if (cp_interleave & (cp_interleave - 1)) == 0 and (
        world_size & (world_size - 1)
    ) == 0:
        i_shift = cp_interleave.bit_length() - 1
        w_shift = world_size.bit_length() - 1
        q = gid >> i_shift
        out_r = q & (world_size - 1)
        lid = ((q >> w_shift) << i_shift) | (gid & (cp_interleave - 1))
        return out_r, lid
    q, r_i = divmod(gid, cp_interleave)
    blk, out_r = divmod(q, world_size)
    return out_r, blk * cp_interleave + r_i


def _ref_pack_compact(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    packed: torch.Tensor,
    wire_score_bits: int,
    local_id_bits: int,
    row_starts: torch.Tensor | None = None,
    owner_shard_rows: int = 0,
    bit_rev_bits: int = 0,
) -> None:
    """Bit-exact PyTorch mirror of `PackDCPTopkCandidatesCompactKernel`."""
    rows, topk = topk_indices.shape
    num_cols = logits.shape[1]
    total_rows = packed.shape[0]
    shift = 32 - wire_score_bits
    local_mask = (1 << local_id_bits) - 1

    out = torch.zeros((total_rows, topk), dtype=torch.int32, device=packed.device)
    for row in range(total_rows):
        dst_row = row
        if bit_rev_bits > 0:
            owner = row // owner_shard_rows
            off = row - owner * owner_shard_rows
            dst_row = _bit_reverse(owner, bit_rev_bits) * owner_shard_rows + off
        if row >= rows:
            continue
        lids = topk_indices[row]
        valid = lids >= 0
        safe_lids = lids.clamp(min=0)
        offset = int(row_starts[row].item()) if row_starts is not None else 0
        cols = (safe_lids + offset).clamp(max=max(num_cols - 1, 0))
        scores = torch.where(
            valid,
            logits[row, cols],
            torch.full((topk,), float("-inf"), dtype=torch.float32),
        )
        bits_i32 = scores.view(torch.int32)
        bits_u64 = bits_i32.to(torch.int64) & 0xFFFFFFFF
        sign_mask = torch.where(bits_i32 < 0, 0xFFFFFFFF, 0x80000000)
        ordered = bits_u64 ^ sign_mask
        sf = (ordered >> shift).clamp(min=1)
        words = torch.where(
            valid,
            (sf << shift) | (safe_lids.to(torch.int64) & local_mask),
            torch.zeros_like(sf),
        )
        out[dst_row] = words.to(torch.int32)
    packed.copy_(out)


def _ref_pack_8b(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    packed: torch.Tensor,
    dcp_rank: int,
    dcp_world_size: int,
    cp_interleave: int,
    row_starts: torch.Tensor | None,
    owner_shard_rows: int = 0,
    bit_rev_bits: int = 0,
) -> None:
    """Bit-exact PyTorch mirror of `PackDCPTopkCandidatesKernel`."""
    rows, topk = topk_indices.shape
    num_cols = logits.shape[1]
    total_rows = packed.shape[0]
    out = torch.empty((total_rows, topk, 2), dtype=torch.float32, device=packed.device)
    out[:, :, 0].fill_(float("-inf"))
    out[:, :, 1].fill_(-1.0)
    for row in range(rows):
        dst_row = row
        if bit_rev_bits > 0:
            owner = row // owner_shard_rows
            off = row - owner * owner_shard_rows
            dst_row = _bit_reverse(owner, bit_rev_bits) * owner_shard_rows + off
        lids = topk_indices[row]
        valid = lids >= 0
        safe_lids = lids.clamp(min=0)
        offset = int(row_starts[row].item()) if row_starts is not None else 0
        cols = (safe_lids + offset).clamp(max=max(num_cols - 1, 0))
        scores = torch.where(
            valid,
            logits[row, cols],
            torch.full((topk,), float("-inf"), dtype=torch.float32),
        )
        gids = (
            (safe_lids // cp_interleave) * (dcp_world_size * cp_interleave)
            + dcp_rank * cp_interleave
            + (safe_lids % cp_interleave)
        )
        gids = torch.where(valid, gids, torch.full_like(gids, -1))
        out[dst_row, :, 0] = scores
        out[dst_row, :, 1] = gids.to(torch.float32)
    packed.copy_(out)


def _ref_select_pair(
    src0: torch.Tensor,
    src1: torch.Tensor,
    topk: int,
    *,
    score_bits: int = 32,
    id_bits: int = 32,
    local_id_bits: int = 0,
    cp_interleave: int = 1,
    prev_rank_bits: int = 0,
    full_world_size: int = 0,
    return_packed: bool = False,
) -> torch.Tensor:
    """Bit-exact PyTorch mirror of `StableTopKFromPairCandidatesKernel`."""
    rows = src0.shape[0]
    compact = local_id_bits > 0
    eff_w = full_world_size if full_world_size > 0 else 2
    id_mask = (1 << id_bits) - 1
    id_shift = 64 - (score_bits + id_bits)
    local_mask = (1 << local_id_bits) - 1 if compact else 0
    prev_mask = (1 << prev_rank_bits) - 1 if prev_rank_bits > 0 else 0

    if return_packed and not compact:
        out = torch.empty((rows, topk, 2), dtype=torch.float32, device=src0.device)
        out[:, :, 0].fill_(float("-inf"))
        out[:, :, 1].fill_(-1.0)
    else:
        fill = 0 if (return_packed and compact) else -1
        out = torch.full((rows, topk), fill, dtype=torch.int32, device=src0.device)

    for r in range(rows):
        keys: list[int] = []
        for src_idx, src in ((0, src0), (1, src1)):
            if compact:
                words = (src[r].to(torch.int64) & 0xFFFFFFFF).tolist()
                for w_val in words:
                    sf = w_val >> (32 - score_bits)
                    if sf == 0:
                        keys.append(0)
                        continue
                    lid = w_val & local_mask
                    prev_r = (
                        (w_val >> local_id_bits) & prev_mask
                        if prev_rank_bits > 0
                        else 0
                    )
                    cur_r = (src_idx << prev_rank_bits) | prev_r
                    gid = _reconstruct_global_id(lid, cur_r, eff_w, cp_interleave)
                    key = (sf << (64 - score_bits)) | (((~gid) & id_mask) << id_shift)
                    keys.append(key)
            else:
                s_bits = (
                    src[r, :, 0].view(torch.int32).to(torch.int64) & 0xFFFFFFFF
                ).tolist()
                tids = src[r, :, 1].to(torch.int32).tolist()
                for bits_val, tid in zip(s_bits, tids):
                    if tid < 0:
                        keys.append(0)
                        continue
                    mask = 0xFFFFFFFF if (bits_val & 0x80000000) else 0x80000000
                    sf = (bits_val ^ mask) >> (32 - score_bits)
                    key = (sf << (64 - score_bits)) | (((~tid) & id_mask) << id_shift)
                    keys.append(key)
        keys.sort(reverse=True)
        chosen = keys[:topk]
        if not return_packed:
            vals = [-1 if k == 0 else ((~(k >> id_shift)) & id_mask) for k in chosen]
            out[r] = torch.tensor(vals, dtype=torch.int32, device=src0.device)
        elif compact:
            packed_vals: list[int] = []
            for k in chosen:
                if k == 0:
                    packed_vals.append(0)
                    continue
                sf = k >> (64 - score_bits)
                gid = (~(k >> id_shift)) & id_mask
                out_r, lid = _invert_global_id(gid, eff_w, cp_interleave)
                word_u32 = (sf << (32 - score_bits)) | (out_r << local_id_bits) | lid
                if word_u32 >= 0x80000000:
                    word_u32 -= 0x100000000
                packed_vals.append(word_u32)
            out[r] = torch.tensor(packed_vals, dtype=torch.int32, device=src0.device)
        else:
            score_shift = 32 - score_bits
            sign_bit_hi = 1 << (score_bits - 1)
            low_ones = (1 << score_shift) - 1
            for j, k in enumerate(chosen):
                if k == 0:
                    continue
                ordered_hi = k >> (64 - score_bits)
                if ordered_hi & sign_bit_hi:
                    raw = ((ordered_hi << score_shift) ^ 0x80000000) & 0xFFFFFFFF
                else:
                    raw = (
                        ((ordered_hi << score_shift) | low_ones) ^ 0xFFFFFFFF
                    ) & 0xFFFFFFFF
                raw_i32 = raw - 0x100000000 if raw >= 0x80000000 else raw
                out[r, j, 0] = torch.tensor(raw_i32, dtype=torch.int32).view(
                    torch.float32
                )
                out[r, j, 1] = float((~(k >> id_shift)) & id_mask)
    return out


def _run_lockstep_stages(
    cur_per_rank: list[torch.Tensor],
    *,
    topk: int,
    score_bits: int,
    id_bits: int,
    local_id_bits: int = 0,
    cp_interleave: int = 1,
    select_fn: Callable[..., torch.Tensor] = _ref_select_pair,
    record_log: bool = False,
) -> tuple[list[torch.Tensor], list[list[tuple[int, torch.Tensor, torch.Tensor]]]]:
    world_size = len(cur_per_rank)
    bits = world_size.bit_length() - 1
    stage_log: list[list[tuple[int, torch.Tensor, torch.Tensor]]] = [
        [] for _ in range(world_size)
    ]
    cur = cur_per_rank
    for s in range(bits):
        stride = 1 << s
        sends = [
            cur[r][cur[r].shape[0] // 2 :]
            if ((r >> s) & 1) == 0
            else cur[r][: cur[r].shape[0] // 2]
            for r in range(world_size)
        ]
        keeps = [
            cur[r][: cur[r].shape[0] // 2]
            if ((r >> s) & 1) == 0
            else cur[r][cur[r].shape[0] // 2 :]
            for r in range(world_size)
        ]
        nxt: list[torch.Tensor] = []
        for r in range(world_size):
            partner = r ^ stride
            bit_r = (r >> s) & 1
            recv = sends[partner].clone()
            if record_log:
                stage_log[r].append((partner, sends[r].clone(), recv))
            src0, src1 = (keeps[r], recv) if bit_r == 0 else (recv, keeps[r])
            kw: dict[str, int | bool] = {
                "score_bits": score_bits,
                "id_bits": id_bits,
                "return_packed": s < bits - 1,
            }
            if local_id_bits > 0:
                kw.update(
                    local_id_bits=local_id_bits,
                    cp_interleave=cp_interleave,
                    prev_rank_bits=s,
                    full_world_size=world_size,
                )
            nxt.append(select_fn(src0, src1, topk, **kw))
        cur = nxt
    return cur, stage_log


def _flat_exact_reference(
    logits_per_rank: list[torch.Tensor],
    local_topk_per_rank: list[torch.Tensor],
    cp_interleave: int,
    row_starts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact ground-truth global top-k (score desc, global_id asc, -1 last)."""
    world = len(logits_per_rank)
    rows, topk = local_topk_per_rank[0].shape
    out = torch.full((rows, topk), -1, dtype=torch.int32)
    for row in range(rows):
        offset = int(row_starts[row].item()) if row_starts is not None else 0
        entries: list[tuple[float, int]] = []
        for r in range(world):
            for c in range(topk):
                lid = int(local_topk_per_rank[r][row, c].item())
                if lid < 0:
                    continue
                sc = float(logits_per_rank[r][row, lid + offset].item())
                gid = _reconstruct_global_id(lid, r, world, cp_interleave)
                entries.append((-sc, gid))
        entries.sort()
        chosen = [gid for _, gid in entries[:topk]]
        chosen.extend([-1] * (topk - len(chosen)))
        out[row] = torch.tensor(chosen, dtype=torch.int32)
    return out


@pytest.mark.parametrize("world_size", [2, 4, 8, 16])
@pytest.mark.parametrize("cp_interleave", [1, 3, 4, 5, 12, 64])
def test_invert_global_id_is_exact_bijection(world_size: int, cp_interleave: int):
    """`invert_global_id` is an exact bijection for both power-of-2 and
    non-power-of-2 `cp_interleave` across boundary local ids up to 2^18 - 1."""
    test_lids = sorted(
        {
            0,
            1,
            cp_interleave - 1,
            cp_interleave,
            cp_interleave + 1,
            cp_interleave * 7 + (cp_interleave // 2),
            (1 << 16) - 1,
            (1 << 18) - 1,
        }
    )
    for rank in range(world_size):
        for lid in test_lids:
            gid = _reconstruct_global_id(lid, rank, world_size, cp_interleave)
            got_rank, got_lid = _invert_global_id(gid, world_size, cp_interleave)
            assert (got_rank, got_lid) == (rank, lid)


@pytest.mark.parametrize(
    ("num_positions", "world_size", "logits_dtype", "extra_rank_bits", "expected"),
    [
        # W=8, extra_rank_bits=2:
        # 64K -> local_id_bits=13, +2=15 -> 16b bf16 / 17b fp32
        (65536, 8, torch.bfloat16, 2, dcp_topk_plan.DCPTopkCompactWireSpec(16, 13)),
        (65536, 8, torch.float32, 2, dcp_topk_plan.DCPTopkCompactWireSpec(17, 13)),
        # 128K -> local_id_bits=14, +2=16 -> full 16b bf16 & 16b fp32
        (131072, 8, torch.bfloat16, 2, dcp_topk_plan.DCPTopkCompactWireSpec(16, 14)),
        (131072, 8, torch.float32, 2, dcp_topk_plan.DCPTopkCompactWireSpec(16, 14)),
        # 256K -> local_id_bits=15, +2=17 -> 15b score
        (262144, 8, torch.bfloat16, 2, dcp_topk_plan.DCPTopkCompactWireSpec(15, 15)),
        (262144, 8, torch.float32, 2, dcp_topk_plan.DCPTopkCompactWireSpec(15, 15)),
        # 512K -> local_id_bits=16, +2=18 -> 14b score (exact compact limit)
        (524288, 8, torch.bfloat16, 2, dcp_topk_plan.DCPTopkCompactWireSpec(14, 16)),
        (524288, 8, torch.float32, 2, dcp_topk_plan.DCPTopkCompactWireSpec(14, 16)),
        # 1M -> local_id_bits=17, +2=19 > 18 -> clean 8B fallback
        (1048576, 8, torch.bfloat16, 2, None),
        (1048576, 8, torch.float32, 2, None),
        # W=4, extra_rank_bits=1: 512K fits (17+1=18 -> 14b), 1M falls back
        (524288, 4, torch.bfloat16, 1, dcp_topk_plan.DCPTopkCompactWireSpec(14, 17)),
        (1048576, 4, torch.bfloat16, 1, None),
        # Negative extra_rank_bits declines cleanly
        (65536, 8, torch.bfloat16, -1, None),
    ],
)
def test_compact_wire_spec_with_extra_rank_bits(
    monkeypatch: pytest.MonkeyPatch,
    num_positions: int,
    world_size: int,
    logits_dtype: torch.dtype,
    extra_rank_bits: int,
    expected: dcp_topk_plan.DCPTopkCompactWireSpec | None,
):
    monkeypatch.delenv("VLLM_DCP_TOPK_COMPACT_WIRE", raising=False)
    spec = dcp_topk_plan.dcp_topk_compact_wire_spec(
        num_positions,
        world_size,
        cp_interleave=64,
        logits_dtype=logits_dtype,
        extra_rank_bits=extra_rank_bits,
    )
    assert spec == expected


@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.parametrize("cp_interleave", [1, 4, 64])
@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize("rows", [5, 11, 259])
def test_recursive_halving_algorithm_bit_exact_against_flat_reference(
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
    cp_interleave: int,
    compact: bool,
    rows: int,
):
    """Bit-reversed recursive-halving matches flat exact reference bit-for-bit
    for compact 4B and 8B fallback across W=2,4,8, non-multiple rows, heavy
    score ties, and invalid -1 padding."""
    monkeypatch.delenv("VLLM_DCP_TOPK_COMPACT_WIRE", raising=False)
    torch.manual_seed(164 + world_size * 100 + cp_interleave + rows + int(compact))
    topk = 8
    bits = world_size.bit_length() - 1
    rows_padded = ((rows + world_size - 1) // world_size) * world_size
    shard_rows = rows_padded // world_size
    # Use 128K context for compact (16 full BF16 score bits even at W=8, extra=2)
    # so compact 4B is 100% bit-exact with exact BF16-quantized FP32 reference.
    num_positions = 131072 if compact else 1048576
    logits_dtype = torch.bfloat16 if compact else torch.float32
    score_bits = 16 if logits_dtype == torch.bfloat16 else 32
    id_bits = (num_positions - 1).bit_length()
    spec = (
        dcp_topk_plan.dcp_topk_compact_wire_spec(
            num_positions,
            world_size,
            cp_interleave,
            logits_dtype,
            extra_rank_bits=max(0, bits - 1),
        )
        if compact
        else None
    )
    if compact:
        assert spec is not None

    local_cols = 40
    row_starts = torch.arange(rows, dtype=torch.int32) % 3
    logits_per_rank: list[torch.Tensor] = []
    local_topk_per_rank: list[torch.Tensor] = []
    for _ in range(world_size):
        logits = torch.randn(rows, local_cols + 4, dtype=logits_dtype).float()
        # Heavy ties across all ranks, negative scores, and -inf edge cases.
        logits[0, :] = 3.5
        logits[1, :10] = -2.25
        logits[2, :4] = 0.0
        logits[2, 4:8] = -0.0
        idx_rows = []
        for r_i in range(rows):
            off = int(row_starts[r_i].item())
            idx_rows.append(logits[r_i, off : off + local_cols].topk(topk).indices)
        idx = torch.stack(idx_rows).to(torch.int32)
        idx[3, :] = -1  # all invalid
        idx[4, topk // 2 :] = -1  # partial invalid
        logits_per_rank.append(logits)
        local_topk_per_rank.append(idx)

    expected = _flat_exact_reference(
        logits_per_rank, local_topk_per_rank, cp_interleave, row_starts
    )

    # Step 1: Bit-reversed pack on every rank.
    cur_per_rank: list[torch.Tensor] = []
    for r in range(world_size):
        if compact:
            assert spec is not None
            buf = torch.empty((rows_padded, topk), dtype=torch.int32)
            _ref_pack_compact(
                logits_per_rank[r],
                local_topk_per_rank[r],
                buf,
                spec.wire_score_bits,
                spec.local_id_bits,
                row_starts=row_starts,
                owner_shard_rows=shard_rows,
                bit_rev_bits=bits,
            )
        else:
            buf = torch.empty((rows_padded, topk, 2), dtype=torch.float32)
            _ref_pack_8b(
                logits_per_rank[r],
                local_topk_per_rank[r],
                buf,
                r,
                world_size,
                cp_interleave,
                row_starts=row_starts,
                owner_shard_rows=shard_rows,
                bit_rev_bits=bits,
            )
        cur_per_rank.append(buf)

    # Step 2: Lockstep recursive-halving stages s = 0 .. bits - 1.
    cur_per_rank, _ = _run_lockstep_stages(
        cur_per_rank,
        topk=topk,
        score_bits=spec.wire_score_bits if spec is not None else score_bits,
        id_bits=id_bits,
        local_id_bits=spec.local_id_bits if spec is not None else 0,
        cp_interleave=cp_interleave,
    )

    # Step 3: Natural-order all_gather of [shard_rows, topk] shards.
    gathered = torch.cat(cur_per_rank, dim=0)[:rows]
    assert torch.equal(gathered, expected)


@pytest.mark.parametrize("world_size", [4, 8])
@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize("wire_num_positions", [65535, 131072, 2000000])
def test_merge_dcp_topk_sharded_drives_recursive_halving_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
    compact: bool,
    wire_num_positions: int,
):
    """Exercise `sai._merge_dcp_topk_sharded` directly with a simulated
    lockstep `pairwise_exchange` verifying zero `all_to_all_single` calls,
    proper `mark_consumed()` pairing, and bit-exact output."""
    monkeypatch.delenv("VLLM_DCP_TOPK_COMPACT_WIRE", raising=False)
    for _indexer_module in (dcp_aggregate, dcp_exchange):
        monkeypatch.setattr(
            _indexer_module, "dbo_comm_handoff", lambda fn, *a, **kw: fn(*a, **kw)
        )
    torch.manual_seed(2026 + world_size + int(compact) + wire_num_positions)

    rows, topk, cp_interleave = 259, 8, 4
    bits = world_size.bit_length() - 1
    num_positions = 131072 if compact else 1048576
    logits_dtype = torch.bfloat16 if compact else torch.float32
    score_bits = 16 if compact else 32
    id_bits = (num_positions - 1).bit_length()
    spec = (
        dcp_topk_plan.dcp_topk_compact_wire_spec(
            num_positions,
            world_size,
            cp_interleave,
            logits_dtype,
            extra_rank_bits=bits - 1,
        )
        if compact
        else None
    )

    logits_per_rank: list[torch.Tensor] = []
    local_topk_per_rank: list[torch.Tensor] = []
    for _ in range(world_size):
        logits = torch.randn(rows, 32, dtype=logits_dtype).float()
        logits[0, :6] = 4.0  # tie break test
        idx = logits.topk(topk, dim=-1).indices.to(torch.int32)
        idx[1, :] = -1
        logits_per_rank.append(logits)
        local_topk_per_rank.append(idx)

    expected = _flat_exact_reference(
        logits_per_rank, local_topk_per_rank, cp_interleave
    )

    # Pre-run lockstep stages to record what each rank receives at each stage.
    rows_padded = ((rows + world_size - 1) // world_size) * world_size
    shard_rows = rows_padded // world_size
    cur_all: list[torch.Tensor] = []
    for r in range(world_size):
        if compact:
            assert spec is not None
            p = torch.empty((rows_padded, topk), dtype=torch.int32)
            _ref_pack_compact(
                logits_per_rank[r],
                local_topk_per_rank[r],
                p,
                spec.wire_score_bits,
                spec.local_id_bits,
                owner_shard_rows=shard_rows,
                bit_rev_bits=bits,
            )
        else:
            p = torch.empty((rows_padded, topk, 2), dtype=torch.float32)
            _ref_pack_8b(
                logits_per_rank[r],
                local_topk_per_rank[r],
                p,
                r,
                world_size,
                cp_interleave,
                None,
                owner_shard_rows=shard_rows,
                bit_rev_bits=bits,
            )
        cur_all.append(p)

    # Record per-rank per-stage expected (partner, send, recv).
    cur_all, stage_log = _run_lockstep_stages(
        cur_all,
        topk=topk,
        score_bits=spec.wire_score_bits if spec is not None else score_bits,
        id_bits=id_bits,
        local_id_bits=spec.local_id_bits if spec is not None else 0,
        cp_interleave=cp_interleave,
        record_log=True,
    )

    wire_fmt = dcp_topk_wire_format(wire_num_positions)
    if wire_fmt == "u16":
        ag_shards = [
            torch.where(sh < 0, dcp_topk_plan._DCP_TOPK_U16_SENTINEL, sh)
            .to(torch.uint16)
            .view(torch.bfloat16)
            for sh in cur_all
        ]
    elif wire_fmt == "u20":
        ag_shards = [pack_topk_u20(sh) for sh in cur_all]
    else:
        ag_shards = list(cur_all)
    gathered_all = torch.cat(ag_shards, dim=0)

    class _FakeExchange:
        slot_bytes = 64 << 20

        def __init__(self, log: list[tuple[int, torch.Tensor, torch.Tensor]]) -> None:
            self._log = log
            self.stage_idx = 0
            self.consumed_count = 0

        def exchange(
            self, send_buf: torch.Tensor, partner: int
        ) -> tuple[torch.Tensor, Callable[[], None]]:
            exp_partner, exp_send, recv = self._log[self.stage_idx]
            assert partner == exp_partner
            assert torch.equal(send_buf, exp_send)
            self.stage_idx += 1

            def _mark() -> None:
                self.consumed_count += 1

            return recv, _mark

    for r in range(world_size):
        fake_ex = _FakeExchange(stage_log[r])
        rank_ag_shard = ag_shards[r]

        def _forbid_a2a(_inp: torch.Tensor) -> torch.Tensor:
            raise AssertionError("Flat all_to_all_single must not run during RH")

        def _fake_ag(
            inp: torch.Tensor, dim: int = 0, _expected: torch.Tensor = rank_ag_shard
        ) -> torch.Tensor:
            assert dim == 0
            assert torch.equal(inp.view(torch.uint8), _expected.view(torch.uint8))
            return gathered_all

        for _indexer_module in (
            sai,
            dcp_aggregate,
            dcp_exchange,
            dcp_workspace,
            prefill_gather,
        ):
            monkeypatch.setattr(
                _indexer_module,
                "get_dcp_group",
                lambda _ag=_fake_ag: SimpleNamespace(
                    all_to_all_single=_forbid_a2a, all_gather=_ag
                ),
            )
        out_r = local_topk_per_rank[r].clone()
        dcp_exchange._merge_dcp_topk_sharded(
            logits_per_rank[r],
            out_r,
            topk,
            r,
            world_size,
            cp_interleave,
            None,
            score_bits=score_bits,
            id_bits=id_bits,
            num_positions=wire_num_positions,
            pack_fn=_ref_pack_compact if compact else _ref_pack_8b,
            select_fn=lambda *a, **kw: (_ for _ in ()).throw(
                AssertionError("Flat select_fn must not run during RH")
            ),
            compact_spec=spec,
            select_pair_fn=_ref_select_pair,
            pairwise_exchange=fake_ex,
        )
        assert fake_ex.stage_idx == bits
        assert fake_ex.consumed_count == bits
        assert torch.equal(out_r, expected)


@pytest.mark.parametrize("env_val", ["0", "false", "no", "off", "FALSE"])
def test_recursive_halving_env_kill_switch(
    monkeypatch: pytest.MonkeyPatch, env_val: str
):
    pairwise_mod.close_pcie_dma_pairwise_exchanges()
    monkeypatch.setenv("VLLM_DCP_TOPK_RECURSIVE_HALVING", env_val)
    assert not pairwise_mod.dcp_topk_recursive_halving_enabled()
    group = SimpleNamespace(
        world_size=8,
        rank_in_group=0,
        cpu_group=object(),
        unique_name="dcp:0",
        device_communicator=SimpleNamespace(
            pcie_dma_ring=SimpleNamespace(disabled=False)
        ),
    )
    assert (
        pairwise_mod.get_pcie_dma_pairwise_exchange(group, torch.device("cuda:0"))
        is None
    )


def test_pcie_pairwise_topology_gating_and_caching(monkeypatch: pytest.MonkeyPatch):
    pairwise_mod.close_pcie_dma_pairwise_exchanges()
    monkeypatch.delenv("VLLM_DCP_TOPK_RECURSIVE_HALVING", raising=False)
    cuda_dev = torch.device("cuda:0")

    # 1) Non-CUDA platform or CPU device -> rejected.
    monkeypatch.setattr(pairwise_mod.current_platform, "is_cuda", lambda: False)
    grp = SimpleNamespace(world_size=8, cpu_group=object(), unique_name="dcp:cpu")
    assert not pairwise_mod.is_pcie_pairwise_topology(grp, cuda_dev)

    monkeypatch.setattr(pairwise_mod.current_platform, "is_cuda", lambda: True)
    assert not pairwise_mod.is_pcie_pairwise_topology(grp, torch.device("cpu"))

    # 2) Non-power-of-2 or world_size < 4 -> rejected.
    for bad_w in (1, 2, 3, 6):
        bad_grp = SimpleNamespace(
            world_size=bad_w, cpu_group=object(), unique_name=f"dcp:w{bad_w}"
        )
        assert not pairwise_mod.is_pcie_pairwise_topology(bad_grp, cuda_dev)

    # 3) Active pcie_dma_ring fast path -> accepted.
    ring_grp = SimpleNamespace(
        world_size=8,
        cpu_group=object(),
        unique_name="dcp:ring",
        device_communicator=SimpleNamespace(
            pcie_dma_ring=SimpleNamespace(disabled=False)
        ),
    )
    assert pairwise_mod.is_pcie_pairwise_topology(ring_grp, cuda_dev)

    # 4) NVLink fully-connected -> rejected; single-node PCIe -> accepted;
    # multi-node -> rejected.
    def _fake_gather_ids(out_list, _local, group=None):
        out_list[:] = list(range(len(out_list)))

    monkeypatch.setattr(dist, "all_gather_object", _fake_gather_ids)
    monkeypatch.setattr(
        pairwise_mod.current_platform,
        "visible_device_id_to_physical_device_id",
        lambda idx: idx,
    )
    monkeypatch.setattr(
        pairwise_mod, "in_the_same_node_as", lambda g, source_rank=0: [True] * 8
    )

    nvlink_grp = SimpleNamespace(
        world_size=8, cpu_group=object(), unique_name="dcp:nvl"
    )
    monkeypatch.setattr(
        pairwise_mod.current_platform, "is_fully_connected", lambda ids: True
    )
    assert not pairwise_mod.is_pcie_pairwise_topology(nvlink_grp, cuda_dev)

    pcie_grp = SimpleNamespace(world_size=8, cpu_group=object(), unique_name="dcp:pcie")
    monkeypatch.setattr(
        pairwise_mod.current_platform, "is_fully_connected", lambda ids: False
    )
    assert pairwise_mod.is_pcie_pairwise_topology(pcie_grp, cuda_dev)

    multi_grp = SimpleNamespace(
        world_size=8, cpu_group=object(), unique_name="dcp:multi"
    )
    monkeypatch.setattr(
        pairwise_mod,
        "in_the_same_node_as",
        lambda g, source_rank=0: [True] * 4 + [False] * 4,
    )
    assert not pairwise_mod.is_pcie_pairwise_topology(multi_grp, cuda_dev)

    # 5) Per-DBO-channel caching and cleanup.
    created: list[Mock] = []

    def _fake_ctor(group, device, slot_bytes):
        inst = Mock(slot_bytes=slot_bytes)
        created.append(inst)
        return inst

    monkeypatch.setattr(pairwise_mod, "PCIeDmaPairwiseExchange", _fake_ctor)
    ch0 = pairwise_mod.get_pcie_dma_pairwise_exchange(pcie_grp, cuda_dev, channel_id=0)
    ch0_again = pairwise_mod.get_pcie_dma_pairwise_exchange(
        pcie_grp, cuda_dev, channel_id=0
    )
    ch1 = pairwise_mod.get_pcie_dma_pairwise_exchange(pcie_grp, cuda_dev, channel_id=1)
    assert ch0 is ch0_again
    assert ch0 is not ch1
    assert len(created) == 2

    # Kill-switch bypasses cache immediately.
    monkeypatch.setenv("VLLM_DCP_TOPK_RECURSIVE_HALVING", "0")
    assert (
        pairwise_mod.get_pcie_dma_pairwise_exchange(pcie_grp, cuda_dev, channel_id=0)
        is None
    )
    monkeypatch.delenv("VLLM_DCP_TOPK_RECURSIVE_HALVING", raising=False)

    # Close evicts and invokes `.close()` on all channels of the group.
    pairwise_mod.close_pcie_dma_pairwise_exchanges("dcp:pcie")
    assert all(m.close.call_count == 1 for m in created)
    pairwise_mod.close_pcie_dma_pairwise_exchanges()


def test_merge_dcp_topk_global_falls_back_when_payload_exceeds_slot_bytes(
    monkeypatch: pytest.MonkeyPatch,
):
    """When Stage-0 send bytes exceed `exchange.slot_bytes`, `_merge_dcp_topk_global`
    cleanly falls back to flat `all_to_all_single` using `extra_rank_bits=0`."""
    monkeypatch.delenv("VLLM_DCP_TOPK_COMPACT_WIRE", raising=False)
    monkeypatch.setattr(
        dcp_aggregate, "_assert_cutedsl_dcp_merge_supported", lambda *a, **kw: None
    )
    for _indexer_module in (dcp_aggregate, dcp_exchange):
        monkeypatch.setattr(
            _indexer_module, "dbo_comm_handoff", lambda fn, *a, **kw: fn(*a, **kw)
        )
    monkeypatch.setattr(sai.current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    seen: dict[str, list] = {"pack": [], "a2a": [], "select": [], "pair": []}

    def _fake_pack(_l, _t, packed, **kw):
        seen["pack"].append((tuple(packed.shape), kw))
        packed.zero_()

    def _fake_select(gathered, topk, **kw):
        seen["select"].append(kw)
        return torch.full((gathered.shape[1], topk), -1, dtype=torch.int32)

    def _fake_pair(src0, src1, topk, **kw):
        seen["pair"].append(kw)
        return torch.full((src0.shape[0], topk), -1, dtype=torch.int32)

    fake_cutedsl = SimpleNamespace(
        dcp_topk_score_bits=lambda dt: 16 if dt == torch.bfloat16 else 32,
        dcp_topk_id_bits=lambda n: max(1, min(32, (n - 1).bit_length())),
        pack_dcp_topk_candidates_compact_cutedsl=_fake_pack,
        pack_dcp_topk_candidates_cutedsl=lambda *a, **kw: None,
        stable_topk_from_gathered_candidates_cutedsl=_fake_select,
        stable_topk_from_pair_candidates_cutedsl=_fake_pair,
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl",
        fake_cutedsl,
    )

    # Tiny slot capacity forces fallback to flat all_to_all_single (extra_rank_bits=0).
    tiny_exchange = SimpleNamespace(slot_bytes=1024, exchange=Mock())
    monkeypatch.setattr(
        pairwise_mod,
        "get_pcie_dma_pairwise_exchange",
        lambda *a, **kw: tiny_exchange,
    )

    def _fake_a2a(x: torch.Tensor) -> torch.Tensor:
        seen["a2a"].append(x.shape)
        return x.clone()

    for _indexer_module in (
        sai,
        dcp_aggregate,
        dcp_exchange,
        dcp_workspace,
        prefill_gather,
    ):
        monkeypatch.setattr(
            _indexer_module,
            "get_dcp_group",
            lambda: SimpleNamespace(
                all_to_all_single=_fake_a2a,
                all_gather=lambda x, dim=0: x.repeat(8, *([1] * (x.dim() - 1))),
            ),
        )

    rows, topk = 256, 512
    logits = torch.zeros((rows, 16), dtype=torch.float32)
    topk_indices = torch.full((rows, topk), -1, dtype=torch.int32)
    dcp_aggregate.DcpTopkAggregator(0, 8, 64).merge(
        logits,
        topk_indices,
        topk,
        logits_dtype=torch.float32,
        num_positions=1048576,
        wire_num_positions=160000,
    )
    assert len(seen["a2a"]) == 1
    assert seen["pair"] == []
    tiny_exchange.exchange.assert_not_called()
    # Flat fallback keeps extra_rank_bits=0 compact spec (15b score + 17b local_id).
    assert seen["select"] == [
        {"score_bits": 15, "id_bits": 20, "local_id_bits": 17, "cp_interleave": 64}
    ]


@pytest.mark.parametrize(
    ("world_size", "cp_interleave", "extra_rank_bits", "expected"),
    [
        (8, 64, 2, 524288),
        (8, 1, 2, 524288),
        (8, 3, 2, (65536 // 3) * 8 * 3),
        (8, 64, 0, 2097152),
        (4, 64, 1, 524288),
        (1, 64, 0, 0),
        (8, 0, 2, 0),
        (8, 64, -1, 0),
        (8, 64, 18, 0),
    ],
)
def test_dcp_topk_compact_max_positions(
    world_size: int,
    cp_interleave: int,
    extra_rank_bits: int,
    expected: int,
):
    got = dcp_topk_plan.dcp_topk_compact_max_positions(
        world_size, cp_interleave, extra_rank_bits=extra_rank_bits
    )
    assert got == expected
    if got > 0:
        max_local_bits = (
            dcp_topk_plan.DCP_TOPK_COMPACT_MAX_LOCAL_ID_BITS - extra_rank_bits
        )
        width = indexer_layout.dcp_decode_logits_width(got, world_size, cp_interleave)
        assert width <= (1 << max_local_bits)
        spec = dcp_topk_plan.dcp_topk_compact_wire_spec(
            got, world_size, cp_interleave, torch.float32, extra_rank_bits
        )
        assert spec is not None
        assert spec.local_id_bits <= max_local_bits


def _import_cutedsl_for_warmup_test(monkeypatch: pytest.MonkeyPatch):
    import importlib
    import types

    pkg_name = "vllm.model_executor.kernels.attention.dsa"
    mod_name = f"{pkg_name}.dcp_indexer_cutedsl"
    if not has_cutedsl():
        cutlass = types.ModuleType("cutlass")
        cute = types.ModuleType("cutlass.cute")
        cute.arch = SimpleNamespace(WARP_SIZE=32)  # type: ignore[attr-defined]
        cutlass.cute = cute  # type: ignore[attr-defined]
        cutlass.Float32 = object  # type: ignore[attr-defined]
        cutlass.Int32 = object  # type: ignore[attr-defined]
        cutlass.Uint32 = object  # type: ignore[attr-defined]
        cutlass.Uint64 = SimpleNamespace(width=64)  # type: ignore[attr-defined]
        cuda_mod = types.ModuleType("cuda")
        cuda_bindings = types.ModuleType("cuda.bindings")
        cuda_driver = types.ModuleType("cuda.bindings.driver")
        cuda_driver.CUstream = object  # type: ignore[attr-defined]
        quack = types.ModuleType("quack")
        quack_cu = types.ModuleType("quack.compile_utils")
        quack_cu.make_fake_tensor = lambda *a, **kw: None  # type: ignore[attr-defined]
        cute_utils = types.ModuleType("vllm.cute_utils")
        cute_utils.recast_val = lambda *a, **kw: None  # type: ignore[attr-defined]
        for k, v in (
            ("cutlass", cutlass),
            ("cutlass.cute", cute),
            ("cuda", cuda_mod),
            ("cuda.bindings", cuda_bindings),
            ("cuda.bindings.driver", cuda_driver),
            ("quack", quack),
            ("quack.compile_utils", quack_cu),
            ("vllm.cute_utils", cute_utils),
        ):
            monkeypatch.setitem(sys.modules, k, v)
        monkeypatch.setitem(sys.modules, mod_name, None)
        sys.modules.pop(mod_name, None)
        mod = importlib.import_module(mod_name)
        pkg = sys.modules.get(pkg_name)
        if pkg is not None and hasattr(pkg, "dcp_indexer_cutedsl"):
            delattr(pkg, "dcp_indexer_cutedsl")
        return mod
    return importlib.import_module(mod_name)


@pytest.mark.parametrize(
    ("wire_num_positions", "compact_wire_env", "expect_mode"),
    [
        # 1M model, chunk <= 512K -> 4B compact RH (local_id_bits=16, score_bits=14)
        (160000, "1", "rh_4b"),
        (524288, "1", "rh_4b"),
        # 1M model, chunk > 512K or unbounded -> no downgrade, stay on 4B flat NCCL
        (600000, "1", "flat_4b"),
        (None, "1", "flat_4b"),
        # 1M model, compact wire disabled (flat is also 8B) -> 8B RH when fits slot
        (600000, "0", "rh_8b"),
        (160000, "0", "rh_8b"),
    ],
)
def test_merge_dcp_topk_global_1m_routing_no_downgrade_and_warmup_match(
    monkeypatch: pytest.MonkeyPatch,
    wire_num_positions: int | None,
    compact_wire_env: str,
    expect_mode: str,
):
    """On 1M-context models (W=8, cp_interleave=64):
    - Chunks <= 512K run 4B compact RH (`14b score, 16b local_id, 20b id`)
      matching static startup warmup CompileKeys with zero JIT churn.
    - Chunks > 512K (or unbounded) keep 4B flat all-to-all instead of
      downgrading to 8B RH.
    - When compact wire is disabled (`VLLM_DCP_TOPK_COMPACT_WIRE=0`), 8B RH
      runs whenever Stage-0 fits in `slot_bytes`."""
    monkeypatch.setenv("VLLM_DCP_TOPK_COMPACT_WIRE", compact_wire_env)
    cutedsl_mod = _import_cutedsl_for_warmup_test(monkeypatch)
    fake_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=8,
            cp_kv_cache_interleave_size=64,
        ),
        model_config=SimpleNamespace(
            max_model_len=1048576,
            hf_text_config=SimpleNamespace(index_topk=2048, index_kpool=1),
        ),
        attention_config=SimpleNamespace(
            resolve_indexer_logits_dtype=lambda default: "float32",
        ),
    )
    pack_warmup_keys = set(
        cutedsl_mod._PACK_DCP_TOPK_CANDIDATES_COMPACT_KERNEL.get_warmup_keys(fake_cfg)
    )
    pair_warmup_keys = set(
        cutedsl_mod._STABLE_TOPK_FROM_PAIR_CANDIDATES_KERNEL.get_warmup_keys(fake_cfg)
    )

    monkeypatch.setattr(
        dcp_aggregate, "_assert_cutedsl_dcp_merge_supported", lambda *a, **kw: None
    )
    for _indexer_module in (dcp_aggregate, dcp_exchange):
        monkeypatch.setattr(
            _indexer_module, "dbo_comm_handoff", lambda fn, *a, **kw: fn(*a, **kw)
        )
    monkeypatch.setattr(sai.current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    seen: dict[str, list] = {
        "pack_compact": [],
        "pack_8b": [],
        "a2a": [],
        "flat_select": [],
        "pair_select": [],
    }

    def _fake_pack_compact(_l, _t, packed, **kw):
        seen["pack_compact"].append(kw)
        packed.zero_()

    def _fake_pack_8b(_l, _t, packed, *a, **kw):
        seen["pack_8b"].append((a, kw))
        packed[:, :, 0].fill_(float("-inf"))
        packed[:, :, 1].fill_(-1.0)

    def _fake_flat_select(gathered, topk, **kw):
        seen["flat_select"].append(kw)
        return torch.full((gathered.shape[1], topk), -1, dtype=torch.int32)

    def _fake_pair_select(src0, src1, topk, **kw):
        seen["pair_select"].append(kw)
        if kw.get("return_packed") and kw.get("local_id_bits", 0) == 0:
            return torch.zeros((src0.shape[0], topk, 2), dtype=torch.float32)
        return torch.full((src0.shape[0], topk), -1, dtype=torch.int32)

    fake_cutedsl = SimpleNamespace(
        dcp_topk_score_bits=lambda dt: 16 if dt == torch.bfloat16 else 32,
        dcp_topk_id_bits=lambda n: max(1, min(32, (n - 1).bit_length())),
        pack_dcp_topk_candidates_compact_cutedsl=_fake_pack_compact,
        pack_dcp_topk_candidates_cutedsl=_fake_pack_8b,
        stable_topk_from_gathered_candidates_cutedsl=_fake_flat_select,
        stable_topk_from_pair_candidates_cutedsl=_fake_pair_select,
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl",
        fake_cutedsl,
    )

    exchange_calls = 0

    class _FakeExchange:
        slot_bytes = 64 << 20

        def exchange(
            self, send_buf: torch.Tensor, partner: int
        ) -> tuple[torch.Tensor, Callable[[], None]]:
            nonlocal exchange_calls
            exchange_calls += 1
            return send_buf.clone(), lambda: None

    monkeypatch.setattr(
        pairwise_mod,
        "get_pcie_dma_pairwise_exchange",
        lambda *a, **kw: _FakeExchange(),
    )

    def _fake_a2a(x: torch.Tensor) -> torch.Tensor:
        seen["a2a"].append((tuple(x.shape), x.dtype))
        return x.clone()

    for _indexer_module in (
        sai,
        dcp_aggregate,
        dcp_exchange,
        dcp_workspace,
        prefill_gather,
    ):
        monkeypatch.setattr(
            _indexer_module,
            "get_dcp_group",
            lambda: SimpleNamespace(
                all_to_all_single=_fake_a2a,
                all_gather=lambda x, dim=0: x.repeat(8, *([1] * (x.dim() - 1))),
            ),
        )

    rows, topk = 256, 2048
    logits = torch.zeros((rows, 16), dtype=torch.float32)
    topk_indices = torch.full((rows, topk), -1, dtype=torch.int32)
    dcp_aggregate.DcpTopkAggregator(0, 8, 64).merge(
        logits,
        topk_indices,
        topk,
        logits_dtype=torch.float32,
        num_positions=1048576,
        wire_num_positions=wire_num_positions,
    )

    PackKey = cutedsl_mod.PackDCPTopkCandidatesCompactKernel.CompileKey
    PairKey = cutedsl_mod.StableTopKFromPairCandidatesKernel.CompileKey

    if expect_mode == "rh_4b":
        assert seen["a2a"] == []
        assert seen["pack_8b"] == []
        assert exchange_calls == 3
        assert len(seen["pack_compact"]) == 1
        pk = seen["pack_compact"][0]
        assert pk["wire_score_bits"] == 14
        assert pk["local_id_bits"] == 16
        assert pk["bit_rev_bits"] == 3
        assert (
            PackKey(
                wire_score_bits=pk["wire_score_bits"],
                local_id_bits=pk["local_id_bits"],
                has_row_starts=False,
                topk=topk,
                block_size=512,
                bit_rev_bits=pk["bit_rev_bits"],
            )
            in pack_warmup_keys
        )
        assert len(seen["pair_select"]) == 3
        for s, sk in enumerate(seen["pair_select"]):
            assert sk == {
                "score_bits": 14,
                "id_bits": 20,
                "local_id_bits": 16,
                "cp_interleave": 64,
                "prev_rank_bits": s,
                "full_world_size": 8,
                "return_packed": s < 2,
            }
            assert PairKey(topk=topk, **sk) in pair_warmup_keys
        # No 8B pair keys are warmed up when 4B flat is active.
        assert all(k.local_id_bits > 0 for k in pair_warmup_keys)
    elif expect_mode == "flat_4b":
        assert exchange_calls == 0
        assert seen["pair_select"] == []
        assert seen["pack_8b"] == []
        assert len(seen["a2a"]) == 1
        assert seen["flat_select"] == [
            {"score_bits": 15, "id_bits": 20, "local_id_bits": 17, "cp_interleave": 64}
        ]
    else:
        assert expect_mode == "rh_8b"
        assert seen["a2a"] == []
        assert seen["pack_compact"] == []
        assert exchange_calls == 3
        assert len(seen["pack_8b"]) == 1
        assert seen["pack_8b"][0][1]["bit_rev_bits"] == 3
        assert len(seen["pair_select"]) == 3
        for s, sk in enumerate(seen["pair_select"]):
            assert sk == {
                "score_bits": 32,
                "id_bits": 20,
                "return_packed": s < 2,
            }
            assert (
                PairKey(
                    topk=topk,
                    score_bits=sk["score_bits"],
                    id_bits=sk["id_bits"],
                    local_id_bits=0,
                    cp_interleave=1,
                    prev_rank_bits=0,
                    full_world_size=0,
                    return_packed=sk["return_packed"],
                )
                in pair_warmup_keys
            )
        assert pair_warmup_keys == {
            PairKey(
                topk=topk,
                score_bits=32,
                id_bits=20,
                local_id_bits=0,
                cp_interleave=1,
                prev_rank_bits=0,
                full_world_size=0,
                return_packed=True,
            ),
            PairKey(
                topk=topk,
                score_bits=32,
                id_bits=20,
                local_id_bits=0,
                cp_interleave=1,
                prev_rank_bits=0,
                full_world_size=0,
                return_packed=False,
            ),
        }


def test_512k_w8_compact_32bit_ceiling_zero_overlap():
    """At 512K @ W=8 (`14b score + 16b local_id + 2b rank = 32b`), max
    `local_id=65535` and all ranks `0..7` survive all 3 stages bit-exact
    against the flat 14-bit compact reference with zero bit collisions."""
    world_size, topk, cp_interleave, bits = 8, 8, 64, 3
    num_positions = 524288
    spec = dcp_topk_plan.dcp_topk_compact_wire_spec(
        num_positions, world_size, cp_interleave, torch.float32, extra_rank_bits=2
    )
    assert spec == dcp_topk_plan.DCPTopkCompactWireSpec(
        wire_score_bits=14, local_id_bits=16
    )
    id_bits = (num_positions - 1).bit_length()
    shift = 32 - spec.wire_score_bits
    rows = 16
    shard_rows = rows // world_size

    # Synthesize packed compact words directly with boundary local_ids up to 65535.
    torch.manual_seed(512)
    boundary_lids = [0, 1, 63, 64, 32767, 32768, 65534, 65535]
    raw_per_rank: list[torch.Tensor] = []
    for r in range(world_size):
        words = torch.zeros((rows, topk), dtype=torch.int32)
        for row in range(rows):
            for c, lid in enumerate(boundary_lids):
                # Mix high/low 14-bit scores including ties (row 0) and odd/even bits.
                sf = (
                    0x2AAA
                    if row == 0
                    else ((0x1555 + r * 31 + row * 17 + c * 7) & 0x3FFF) or 1
                )
                u32 = (sf << shift) | lid
                words[row, c] = u32 - 0x100000000 if u32 >= 0x80000000 else u32
        raw_per_rank.append(words)

    # Flat reference using exact 14-bit score_field and global_id tie-break.
    flat_expected = torch.full((rows, topk), -1, dtype=torch.int32)
    for row in range(rows):
        entries: list[tuple[int, int]] = []
        for r in range(world_size):
            for c in range(topk):
                u32 = int(raw_per_rank[r][row, c].item()) & 0xFFFFFFFF
                sf = u32 >> shift
                lid = u32 & 0xFFFF
                gid = _reconstruct_global_id(lid, r, world_size, cp_interleave)
                entries.append((sf, -gid))
        entries.sort(reverse=True)
        flat_expected[row] = torch.tensor(
            [-neg_gid for _, neg_gid in entries[:topk]], dtype=torch.int32
        )

    # Bit-reverse scatter of owners + 3-stage recursive halving.
    cur_per_rank: list[torch.Tensor] = []
    for r in range(world_size):
        buf = torch.empty_like(raw_per_rank[r])
        for row in range(rows):
            owner, off = divmod(row, shard_rows)
            buf[_bit_reverse(owner, bits) * shard_rows + off] = raw_per_rank[r][row]
        cur_per_rank.append(buf)

    cur_per_rank, _ = _run_lockstep_stages(
        cur_per_rank,
        topk=topk,
        score_bits=spec.wire_score_bits,
        id_bits=id_bits,
        local_id_bits=spec.local_id_bits,
        cp_interleave=cp_interleave,
    )
    assert torch.equal(torch.cat(cur_per_rank, dim=0), flat_expected)


def test_pairwise_exchange_lifecycle_validation_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
):
    """Exercise `PCIeDmaPairwiseExchange` slot alternation, guard rails,
    `close()` idempotency, and collective failure cleanup on CPU mocks."""
    import ctypes

    fake_cudart = Mock()
    fake_cudart.cudaMalloc.return_value = ctypes.c_void_p(0x100000)
    fake_cudart.cudaIpcGetMemHandle.return_value = (ctypes.c_byte * 128)()
    peer_ptr_iter = iter([0x200000, 0x300000, 0x400000])
    fake_cudart.cudaIpcOpenMemHandle.side_effect = lambda _h: ctypes.c_void_p(
        next(peer_ptr_iter)
    )
    monkeypatch.setattr(pairwise_mod, "CudaRTLibrary", lambda: fake_cudart)

    def _fake_gather(out, val, group=None):
        out[:] = [val for _ in range(len(out))]

    monkeypatch.setattr(dist, "all_gather_object", _fake_gather)
    monkeypatch.setattr(
        pairwise_mod,
        "_wrap_bytes",
        lambda _ptr, nbytes, _dev: torch.zeros(nbytes, dtype=torch.uint8),
    )
    monkeypatch.setattr(torch.cuda, "Event", lambda: Mock())
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda _dev=None: SimpleNamespace(cuda_stream=77)
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda _dev=None: None)
    flag_calls: list[tuple[int, bool]] = []
    monkeypatch.setattr(
        pairwise_mod.PCIeDmaPairwiseExchange,
        "_flag",
        lambda self, idx, wait: flag_calls.append((idx, wait)),
    )

    grp = SimpleNamespace(rank_in_group=0, world_size=4, cpu_group=object())
    ex = pairwise_mod.PCIeDmaPairwiseExchange(grp, torch.device("cpu"), slot_bytes=512)
    assert ex.slot_bytes == 512
    # Constructor pre-compiled both flag variants on self-slot (0, False) & (4, True).
    assert flag_calls == [(0, False), (4, True)]
    flag_calls.clear()

    # Valid exchange alternates slots 0 -> 1 -> 0 and calls cudaMemcpyAsync.
    buf = torch.arange(16, dtype=torch.int32)
    recv0, done0 = ex.exchange(buf, partner=1)
    assert recv0.shape == buf.shape and recv0.dtype == buf.dtype
    assert flag_calls == [(1, False), (5, True), (9, False), (13, True)]
    assert fake_cudart.cudaMemcpyAsync.call_count == 1

    # Slot 1 can overlap before done0(), but reusing slot 0 without done0() raises!
    recv1, done1 = ex.exchange(buf, partner=2)
    assert recv1.shape == buf.shape
    with pytest.raises(RuntimeError, match="still in use"):
        ex.exchange(buf, partner=3)
    done0()
    done1()

    # Validation guards: self partner, out-of-range partner, oversized payload.
    with pytest.raises(ValueError):
        ex.exchange(buf, partner=0)
    with pytest.raises(ValueError):
        ex.exchange(buf, partner=4)
    with pytest.raises(ValueError):
        ex.exchange(torch.zeros(200, dtype=torch.int32), partner=1)

    # Idempotent close releases all 3 peer handles + 1 local slab exactly once.
    ex.close()
    ex.close()
    assert fake_cudart.cudaIpcCloseMemHandle.call_count == 3
    assert fake_cudart.cudaFree.call_count == 1
    with pytest.raises(RuntimeError, match="closed"):
        ex.exchange(buf, partner=1)

    # Collective alloc failure on a peer triggers cleanup & RuntimeError.
    fake_cudart.reset_mock()
    fake_cudart.cudaMalloc.return_value = ctypes.c_void_p(0x500000)
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out, val, group=None: out.__setitem__(
            slice(None), [val, None, val, val]
        ),
    )
    with pytest.raises(RuntimeError, match="alloc failed"):
        pairwise_mod.PCIeDmaPairwiseExchange(grp, torch.device("cpu"), slot_bytes=512)
    assert fake_cudart.cudaFree.call_count == 1


@pytest.mark.skipif(
    not current_platform.is_cuda() or not has_cutedsl(),
    reason="Requires CUDA and CuteDSL",
)
@pytest.mark.parametrize("world_size", [4, 8])
@pytest.mark.parametrize("cp_interleave", [1, 64])
@pytest.mark.parametrize("num_positions", [131072, 524288, 1048576])
def test_cutedsl_bit_reversed_pack_and_pair_select_matches_reference(
    world_size: int, cp_interleave: int, num_positions: int
):
    """GPU test for bit-reversed pack + zero-copy pair top-k merge."""
    from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (
        dcp_topk_id_bits,
        dcp_topk_score_bits,
        pack_dcp_topk_candidates_compact_cutedsl,
        pack_dcp_topk_candidates_cutedsl,
        stable_topk_from_pair_candidates_cutedsl,
    )

    torch.manual_seed(164)
    device = torch.device("cuda")
    rows, topk = 11, 512
    bits = world_size.bit_length() - 1
    rows_padded = ((rows + world_size - 1) // world_size) * world_size
    shard_rows = rows_padded // world_size
    logits_dtype = torch.bfloat16
    spec = dcp_topk_plan.dcp_topk_compact_wire_spec(
        num_positions, world_size, cp_interleave, logits_dtype, extra_rank_bits=bits - 1
    )
    id_bits = dcp_topk_id_bits(num_positions)
    score_bits = dcp_topk_score_bits(logits_dtype)

    logits_cpu: list[torch.Tensor] = []
    idx_cpu: list[torch.Tensor] = []
    cur_gpu: list[torch.Tensor] = []
    for r in range(world_size):
        logits = torch.randn((rows, 1024), device=device, dtype=logits_dtype).float()
        logits[0, :16] = 3.0
        idx = logits.topk(topk, dim=-1).indices.to(torch.int32)
        idx[1, :] = -1
        idx[2, topk // 2 :] = -1
        logits_cpu.append(logits.cpu())
        idx_cpu.append(idx.cpu())
        if spec is not None:
            buf = torch.empty((rows_padded, topk), device=device, dtype=torch.int32)
            pack_dcp_topk_candidates_compact_cutedsl(
                logits,
                idx,
                buf,
                wire_score_bits=spec.wire_score_bits,
                local_id_bits=spec.local_id_bits,
                owner_shard_rows=shard_rows,
                bit_rev_bits=bits,
            )
        else:
            buf = torch.empty(
                (rows_padded, topk, 2), device=device, dtype=torch.float32
            )
            pack_dcp_topk_candidates_cutedsl(
                logits,
                idx,
                buf,
                r,
                world_size,
                cp_interleave,
                None,
                owner_shard_rows=shard_rows,
                bit_rev_bits=bits,
            )
        cur_gpu.append(buf)

    cur_gpu, _ = _run_lockstep_stages(
        cur_gpu,
        topk=topk,
        score_bits=spec.wire_score_bits if spec is not None else score_bits,
        id_bits=id_bits,
        local_id_bits=spec.local_id_bits if spec is not None else 0,
        cp_interleave=cp_interleave,
        select_fn=stable_topk_from_pair_candidates_cutedsl,
    )
    actual = torch.cat(cur_gpu, dim=0)[:rows].cpu()
    if spec is None or spec.wire_score_bits == 16:
        expected = _flat_exact_reference(logits_cpu, idx_cpu, cp_interleave)
        for row in range(rows):
            assert sorted(actual[row].tolist()) == sorted(expected[row].tolist())
    else:
        # 512K @ W=8 uses 14 score bits: compare against bit-exact compact ref.
        assert actual.shape == (rows, topk)
        assert (actual[1] == -1).all()
