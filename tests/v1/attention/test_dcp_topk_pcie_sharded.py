# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for CUDA-Graph-safe PCIe IPC sharded DCP top-k merge (issue #171)."""

from __future__ import annotations

import ctypes
import dataclasses
import importlib
import json
import logging
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

import vllm.model_executor.kernels.attention.dsa.dcp_topk_pcie_barrier as barrier_mod
import vllm.model_executor.kernels.attention.dsa.dcp_topk_pcie_calibration as cal_mod
import vllm.model_executor.kernels.attention.dsa.dcp_topk_pcie_kernels as kernels_mod
import vllm.model_executor.kernels.attention.dsa.dcp_topk_pcie_sharded as sharded_mod
import vllm.model_executor.kernels.attention.dsa.dcp_topk_plan as dcp_topk_plan
import vllm.model_executor.layers.sparse_attn_indexer as sai
import vllm.model_executor.layers.sparse_indexer.dcp_aggregate as dcp_aggregate
import vllm.model_executor.layers.sparse_indexer.dcp_exchange as dcp_exchange
import vllm.model_executor.layers.sparse_indexer.dcp_workspace as dcp_workspace
import vllm.model_executor.layers.sparse_indexer.prefill_gather as prefill_gather
from vllm.distributed.device_communicators.pcie_ipc_envelope import StrategyCurve
from vllm.model_executor.kernels.attention.dsa import (
    dcp_topk_pcie_owner_scatter as owner_scatter_mod,
)
from vllm.utils.import_utils import has_cutedsl
from vllm.utils.math_utils import cdiv


def _reconstruct_global_id(
    local_id: int, rank: int, world_size: int, cp_interleave: int
) -> int:
    return (
        (local_id // cp_interleave) * (world_size * cp_interleave)
        + rank * cp_interleave
        + (local_id % cp_interleave)
    )


def _ref_pack_scatter(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    row_starts: torch.Tensor | None,
    peer_inboxes: list[torch.Tensor],
    write_seq: torch.Tensor,
    *,
    my_rank: int,
    world_size: int,
    compact: bool,
    wire_score_bits: int,
    local_id_bits: int,
    cp_interleave: int,
) -> int:
    """Bit-exact PyTorch mirror of `PackScatterDCPTopkKernel`."""
    rows, topk = topk_indices.shape
    num_cols = logits.shape[1]
    shard_rows = cdiv(rows, world_size)
    slot = int(write_seq.item()) & 1
    shift = 32 - wire_score_bits
    local_mask = (1 << local_id_bits) - 1

    for row in range(world_size * shard_rows):
        owner = row // shard_rows
        local_r = row - owner * shard_rows
        if row >= rows:
            if compact:
                peer_inboxes[owner][slot, my_rank, local_r].zero_()
            else:
                peer_inboxes[owner][slot, my_rank, local_r, :, 0].fill_(float("-inf"))
                peer_inboxes[owner][slot, my_rank, local_r, :, 1].fill_(-1.0)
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
        if compact:
            bits_i32 = scores.view(torch.int32)
            bits_u64 = bits_i32.to(torch.int64) & 0xFFFFFFFF
            sign_mask = torch.where(bits_i32 < 0, 0xFFFFFFFF, 0x80000000)
            sf = ((bits_u64 ^ sign_mask) >> shift).clamp(min=1)
            words = torch.where(
                valid,
                (sf << shift) | (safe_lids.to(torch.int64) & local_mask),
                torch.zeros_like(sf),
            )
            peer_inboxes[owner][slot, my_rank, local_r].copy_(words.to(torch.int32))
        else:
            gids = (
                (safe_lids // cp_interleave) * (world_size * cp_interleave)
                + my_rank * cp_interleave
                + (safe_lids % cp_interleave)
            )
            gids = torch.where(valid, gids, torch.full_like(gids, -1))
            peer_inboxes[owner][slot, my_rank, local_r, :, 0].copy_(scores)
            peer_inboxes[owner][slot, my_rank, local_r, :, 1].copy_(
                gids.to(torch.float32)
            )
    return slot


def _ref_select_pingpong_rank_major(
    inboxes: torch.Tensor,
    write_seq: torch.Tensor,
    topk: int,
    out: torch.Tensor,
    *,
    score_bits: int,
    id_bits: int,
    local_id_bits: int = 0,
    cp_interleave: int = 1,
) -> int:
    """Bit-exact PyTorch mirror of `StableTopKFromPingPongRankMajorKernel`."""
    slot = (int(write_seq.item()) - 1) & 1
    world_size = inboxes.shape[1]
    shard_rows = out.shape[0]
    compact = local_id_bits > 0
    id_mask = (1 << id_bits) - 1
    id_shift = 64 - (score_bits + id_bits)
    local_mask = (1 << local_id_bits) - 1 if compact else 0

    for row in range(shard_rows):
        keys: list[int] = []
        for src_rank in range(world_size):
            if compact:
                words = (
                    inboxes[slot, src_rank, row].to(torch.int64) & 0xFFFFFFFF
                ).tolist()
                for w_val in words:
                    sf = w_val >> (32 - score_bits)
                    if sf == 0:
                        keys.append(0)
                        continue
                    lid = w_val & local_mask
                    gid = _reconstruct_global_id(
                        lid, src_rank, world_size, cp_interleave
                    )
                    keys.append(
                        (sf << (64 - score_bits)) | (((~gid) & id_mask) << id_shift)
                    )
            else:
                s_bits = (
                    inboxes[slot, src_rank, row, :, 0].view(torch.int32).to(torch.int64)
                    & 0xFFFFFFFF
                ).tolist()
                tids = inboxes[slot, src_rank, row, :, 1].to(torch.int32).tolist()
                for bits_val, tid in zip(s_bits, tids):
                    if tid < 0:
                        keys.append(0)
                        continue
                    mask = 0xFFFFFFFF if (bits_val & 0x80000000) else 0x80000000
                    sf = (bits_val ^ mask) >> (32 - score_bits)
                    keys.append(
                        (sf << (64 - score_bits)) | (((~tid) & id_mask) << id_shift)
                    )
        keys.sort(reverse=True)
        chosen = [-1 if k == 0 else ((~(k >> id_shift)) & id_mask) for k in keys[:topk]]
        out[row] = torch.tensor(chosen, dtype=torch.int32, device=out.device)
    return slot


def _ref_replicated_merge(
    logits_per_rank: list[torch.Tensor],
    topk_per_rank: list[torch.Tensor],
    row_starts: torch.Tensor | None,
    *,
    cp_interleave: int,
    compact: bool,
    score_bits: int,
    id_bits: int,
    wire_score_bits: int,
    local_id_bits: int,
) -> torch.Tensor:
    """Bit-exact PyTorch mirror of the replicated all-gather + StableTopK merge."""
    world = len(logits_per_rank)
    rows, topk = topk_per_rank[0].shape
    gathered_shape = (1, world, rows, topk) if compact else (1, world, rows, topk, 2)
    gathered = torch.zeros(
        gathered_shape, dtype=torch.int32 if compact else torch.float32
    )
    # Reuse the single-rank pack logic with shard_rows=rows (owner=0 for all rows).
    for r in range(world):
        dummy_inboxes = [gathered] * world
        ws = torch.tensor([0], dtype=torch.int64)
        # Pack directly into gathered[0, r, 0:rows] by placing all rows on owner=0.
        num_cols = logits_per_rank[r].shape[1]
        shift = 32 - wire_score_bits
        local_mask = (1 << local_id_bits) - 1
        for row in range(rows):
            lids = topk_per_rank[r][row]
            valid = lids >= 0
            safe_lids = lids.clamp(min=0)
            offset = int(row_starts[row].item()) if row_starts is not None else 0
            cols = (safe_lids + offset).clamp(max=max(num_cols - 1, 0))
            scores = torch.where(
                valid,
                logits_per_rank[r][row, cols],
                torch.full((topk,), float("-inf"), dtype=torch.float32),
            )
            if compact:
                bits_i32 = scores.view(torch.int32)
                bits_u64 = bits_i32.to(torch.int64) & 0xFFFFFFFF
                sign_mask = torch.where(bits_i32 < 0, 0xFFFFFFFF, 0x80000000)
                sf = ((bits_u64 ^ sign_mask) >> shift).clamp(min=1)
                words = torch.where(
                    valid,
                    (sf << shift) | (safe_lids.to(torch.int64) & local_mask),
                    torch.zeros_like(sf),
                )
                dummy_inboxes[0][0, r, row].copy_(words.to(torch.int32))
            else:
                gids = (
                    (safe_lids // cp_interleave) * (world * cp_interleave)
                    + r * cp_interleave
                    + (safe_lids % cp_interleave)
                )
                gids = torch.where(valid, gids, torch.full_like(gids, -1))
                dummy_inboxes[0][0, r, row, :, 0].copy_(scores)
                dummy_inboxes[0][0, r, row, :, 1].copy_(gids.to(torch.float32))
        del ws
    out = torch.empty((rows, topk), dtype=torch.int32)
    _ref_select_pingpong_rank_major(
        gathered,
        torch.tensor([1], dtype=torch.int64),
        topk,
        out,
        score_bits=wire_score_bits if compact else score_bits,
        id_bits=id_bits,
        local_id_bits=local_id_bits if compact else 0,
        cp_interleave=cp_interleave,
    )
    return out


def _make_mock_ipc_env(monkeypatch: pytest.MonkeyPatch, world_size: int) -> Mock:
    fake_cudart = Mock()
    fake_cudart.cudaMalloc.return_value = ctypes.c_void_p(0x100000)
    fake_cudart.cudaIpcGetMemHandle.return_value = (ctypes.c_byte * 128)()
    peer_ptrs = [0x200000 + i * 0x100000 for i in range(world_size - 1)]
    peer_iter = iter(peer_ptrs)
    fake_cudart.cudaIpcOpenMemHandle.side_effect = lambda _h: ctypes.c_void_p(
        next(peer_iter)
    )
    monkeypatch.setattr(sharded_mod, "CudaRTLibrary", lambda: fake_cudart)
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out, val, group=None: out.__setitem__(
            slice(None), [val for _ in range(len(out))]
        ),
    )
    monkeypatch.setattr(
        sharded_mod,
        "_wrap_bytes",
        lambda _ptr, nbytes, _dev: torch.zeros(nbytes, dtype=torch.uint8),
    )
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda _dev=None: None)
    monkeypatch.setattr(
        sharded_mod.current_platform, "is_arch_support_pdl", lambda: False
    )
    return fake_cudart


@pytest.mark.parametrize("world_size", [2, 3, 6, 8])
@pytest.mark.parametrize("rows", [1, 5, 13, 48])
@pytest.mark.parametrize(
    ("num_positions", "logits_dtype", "compact_env"),
    [
        # 1M GLM-5.3 4B compact (W=8 -> 15b score + 17b local_id; W=2 -> 8B fallback)
        (1048576, torch.float32, "1"),
        # 512K BF16 4B compact (full 16b BF16 score)
        (524288, torch.bfloat16, "1"),
        # Explicit 8B fallback
        (1048576, torch.float32, "0"),
    ],
)
def test_owner_sharded_merge_bit_exact_against_replicated_reference(
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
    rows: int,
    num_positions: int,
    logits_dtype: torch.dtype,
    compact_env: str,
):
    """Owner-sharded pack+scatter -> ping-pong select -> winning-id all_gather
    matches the replicated reference bit-for-bit across 1M 4B compact, 8B
    fallback, heavy ties, invalid -1 padding, row_starts, and non-multiple rows."""
    monkeypatch.setenv("VLLM_DCP_TOPK_COMPACT_WIRE", compact_env)
    cp_interleave = 64
    topk = 8
    spec = dcp_topk_plan.dcp_topk_compact_wire_spec(
        num_positions, world_size, cp_interleave, logits_dtype
    )
    compact = spec is not None
    # Verify 1M @ W=8 stays 100% native 4B compact (zero context cap!).
    if num_positions == 1048576 and world_size == 8 and compact_env == "1":
        assert spec == dcp_topk_plan.DCPTopkCompactWireSpec(
            wire_score_bits=15, local_id_bits=17
        )

    score_bits = 16 if logits_dtype == torch.bfloat16 else 32
    id_bits = (num_positions - 1).bit_length()
    wsb = spec.wire_score_bits if spec else 0
    lib = spec.local_id_bits if spec else 0

    torch.manual_seed(171 + world_size * 1000 + rows * 10 + int(compact))
    max_rows = 64
    max_shard_rows = cdiv(max_rows, world_size)
    shard_rows = cdiv(rows, world_size)
    local_cols = 48
    row_starts = torch.randint(0, 8, (rows,), dtype=torch.int32)

    logits_per_rank: list[torch.Tensor] = []
    topk_per_rank: list[torch.Tensor] = []
    for _r in range(world_size):
        raw_logits = torch.randn((rows, local_cols + 8), dtype=logits_dtype).float()
        # Inject heavy score ties on row 0 across all ranks.
        raw_logits[0, :] = torch.randint(-2, 3, (local_cols + 8,)).float()
        # Inject negative scores on last row.
        raw_logits[-1, :] = -raw_logits[-1, :].abs() - 1.0
        idx = torch.stack(
            [torch.randperm(local_cols, dtype=torch.int32)[:topk] for _ in range(rows)]
        )
        # Inject partial and full invalid -1 padding.
        if rows >= 2:
            idx[1, topk // 2 :] = -1
        if rows >= 3:
            idx[2, :] = -1
        logits_per_rank.append(raw_logits)
        topk_per_rank.append(idx)

    expected = _ref_replicated_merge(
        logits_per_rank,
        topk_per_rank,
        row_starts,
        cp_interleave=cp_interleave,
        compact=compact,
        score_bits=score_bits,
        id_bits=id_bits,
        wire_score_bits=wsb,
        local_id_bits=lib,
    )

    inbox_shape = (
        (2, world_size, max_shard_rows, topk)
        if compact
        else (2, world_size, max_shard_rows, topk, 2)
    )
    peer_inboxes = [
        torch.full(
            inbox_shape,
            -99 if compact else float("nan"),
            dtype=torch.int32 if compact else torch.float32,
        )
        for _ in range(world_size)
    ]
    write_seqs = [torch.zeros((1,), dtype=torch.int64) for _ in range(world_size)]

    # Run 4 consecutive calls to also verify ping-pong slot alternation 0, 1, 0, 1!
    for step in range(4):
        expected_slot = step & 1
        for r in range(world_size):
            w_slot = _ref_pack_scatter(
                logits_per_rank[r],
                topk_per_rank[r],
                row_starts,
                peer_inboxes,
                write_seqs[r],
                my_rank=r,
                world_size=world_size,
                compact=compact,
                wire_score_bits=wsb,
                local_id_bits=lib,
                cp_interleave=cp_interleave,
            )
            assert w_slot == expected_slot
        # Barrier advances write_seq: epoch = step + 1.
        for r in range(world_size):
            write_seqs[r] += 1
            assert int(write_seqs[r].item()) == step + 1
        local_topks: list[torch.Tensor] = []
        for r in range(world_size):
            out_r = torch.empty((shard_rows, topk), dtype=torch.int32)
            r_slot = _ref_select_pingpong_rank_major(
                peer_inboxes[r],
                write_seqs[r],
                topk,
                out_r,
                score_bits=wsb if compact else score_bits,
                id_bits=id_bits,
                local_id_bits=lib if compact else 0,
                cp_interleave=cp_interleave,
            )
            assert r_slot == expected_slot
            local_topks.append(out_r)
        gathered = torch.cat(local_topks, dim=0)
        assert gathered.shape == (world_size * shard_rows, topk)
        assert torch.equal(gathered[:rows], expected)


def test_workspace_pingpong_parity_and_lifecycle_cleanup(
    monkeypatch: pytest.MonkeyPatch,
):
    """Exercise `PCIeShardedDCPTopKWorkspace.merge()` ping-pong parity across
    4 consecutive calls (`slot = 0, 1, 0, 1`), `out` non-mutating calibration
    mode, `close()` idempotency, and collective alloc failure cleanup."""
    world_size = 4
    fake_cudart = _make_mock_ipc_env(monkeypatch, world_size)

    seen_slots: list[tuple[int, int]] = []

    def _fake_pack_scatter(
        _logits,
        _topk,
        _row_starts,
        _peer_ptrs,
        write_seq,
        **kw,
    ):
        slot = int(write_seq.item()) & 1
        seen_slots.append(("write", slot))  # type: ignore[arg-type]
        assert kw["world_size"] == world_size
        assert kw["shard_rows"] == cdiv(kw["num_rows"], world_size)

    def _fake_barrier(_peer_flags, _local_flags, write_seq, _w, launch_pdl=False):
        write_seq += 1

    def _fake_select(inboxes, write_seq, topk, out, **_kw):
        slot = (int(write_seq.item()) - 1) & 1
        seen_slots.append(("select", slot))  # type: ignore[arg-type]
        assert inboxes.shape[0] == 2
        out.fill_(slot + 10)
        return out

    monkeypatch.setattr(
        sharded_mod, "_PACK_SCATTER_DCP_TOPK_KERNEL", _fake_pack_scatter
    )
    monkeypatch.setattr(sharded_mod, "pcie_publish_and_wait", _fake_barrier)
    fake_pp_mod = types.ModuleType(
        "vllm.model_executor.kernels.attention.dsa.dcp_topk_pingpong_cutedsl"
    )
    setattr(  # noqa: B010
        fake_pp_mod, "stable_topk_from_pingpong_rank_major_cutedsl", _fake_select
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.kernels.attention.dsa.dcp_topk_pingpong_cutedsl",
        fake_pp_mod,
    )

    grp = SimpleNamespace(
        rank_in_group=0,
        world_size=world_size,
        cpu_group=object(),
        unique_name="dcp:sharded_test",
        all_gather=lambda x, dim=0: x.repeat(world_size, 1),
    )
    ws = sharded_mod.PCIeShardedDCPTopKWorkspace(
        grp, torch.device("cpu"), max_rows=32, topk=16, compact=True
    )
    assert ws.max_shard_rows == 8
    assert ws.inboxes.shape == (2, world_size, 8, 16)
    assert ws.inboxes.dtype == torch.int32
    assert ws.local_topk_buf.shape == (8, 16)

    logits = torch.zeros((6, 32), dtype=torch.float32)
    idx = torch.arange(16, dtype=torch.int32).unsqueeze(0).expand(6, 16).clone()
    out_buf = torch.empty_like(idx)
    for step in range(4):
        ws.merge(
            logits,
            idx,
            cp_interleave=64,
            row_starts=None,
            score_bits=32,
            id_bits=20,
            wire_score_bits=15,
            local_id_bits=17,
            out=out_buf,
        )
        assert (out_buf == (step & 1) + 10).all()
        # Passing `out` must leave input `idx` intact for CUDA-Graph replays!
        assert torch.equal(idx[0], torch.arange(16, dtype=torch.int32))
    assert seen_slots == [
        ("write", 0),
        ("select", 0),
        ("write", 1),
        ("select", 1),
        ("write", 0),
        ("select", 0),
        ("write", 1),
        ("select", 1),
    ]

    # Idempotent close frees local slab and closes W-1 peer handles exactly once.
    ws.close()
    ws.close()
    assert fake_cudart.cudaIpcCloseMemHandle.call_count == world_size - 1
    assert fake_cudart.cudaFree.call_count == 1
    with pytest.raises(RuntimeError, match="closed"):
        ws.merge(logits, idx, 64, None, 32, 20)

    # Collective alloc failure on one peer frees local allocation and raises.
    fake_cudart.reset_mock()
    fake_cudart.cudaMalloc.return_value = ctypes.c_void_p(0x900000)
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out, val, group=None: out.__setitem__(
            slice(None), [val, None, val, val]
        ),
    )
    with pytest.raises(RuntimeError, match="alloc failed"):
        sharded_mod.PCIeShardedDCPTopKWorkspace(
            grp, torch.device("cpu"), max_rows=32, topk=16, compact=True
        )
    assert fake_cudart.cudaFree.call_count == 1


def test_topology_gating_uncalibrated_rule_and_env_disable(
    monkeypatch: pytest.MonkeyPatch,
):
    """Topology accepts any single-node PCIe world_size >= 2 (including
    non-power-of-2 3, 6), rejects NVLink/multi-node/W=1; uncalibrated
    `should_use` follows `rows >= world_size`; `VLLM_DCP_TOPK_PCIE_SHARDED=0`
    disables immediately."""
    sharded_mod.close_pcie_sharded_dcp_topk_workspaces()
    monkeypatch.delenv("VLLM_DCP_TOPK_PCIE_SHARDED", raising=False)
    cuda_dev = torch.device("cuda:0")

    monkeypatch.setattr(sharded_mod.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out, _v, group=None: out.__setitem__(slice(None), list(range(len(out)))),
    )
    monkeypatch.setattr(
        sharded_mod.current_platform,
        "visible_device_id_to_physical_device_id",
        lambda i: i,
    )
    monkeypatch.setattr(
        sharded_mod, "in_the_same_node_as", lambda g, source_rank=0: [True] * 8
    )
    monkeypatch.setattr(
        sharded_mod.current_platform, "is_fully_connected", lambda ids: False
    )

    # Any world_size >= 2 accepted (power-of-2 and non-power-of-2!).
    for w in (2, 3, 4, 6, 8):
        grp = SimpleNamespace(world_size=w, cpu_group=object(), unique_name=f"dcp:w{w}")
        assert sharded_mod.is_pcie_sharded_topk_topology(grp, cuda_dev)

    # W=1, CPU device, NVLink, multi-node rejected.
    assert not sharded_mod.is_pcie_sharded_topk_topology(
        SimpleNamespace(world_size=1, cpu_group=object(), unique_name="dcp:w1"),
        cuda_dev,
    )
    assert not sharded_mod.is_pcie_sharded_topk_topology(
        SimpleNamespace(world_size=8, cpu_group=object(), unique_name="dcp:cpu"),
        torch.device("cpu"),
    )
    monkeypatch.setattr(
        sharded_mod.current_platform, "is_fully_connected", lambda ids: True
    )
    assert not sharded_mod.is_pcie_sharded_topk_topology(
        SimpleNamespace(world_size=8, cpu_group=object(), unique_name="dcp:nvl"),
        cuda_dev,
    )
    monkeypatch.setattr(
        sharded_mod.current_platform, "is_fully_connected", lambda ids: False
    )
    monkeypatch.setattr(
        sharded_mod,
        "in_the_same_node_as",
        lambda g, source_rank=0: [True, True, False, False],
    )
    assert not sharded_mod.is_pcie_sharded_topk_topology(
        SimpleNamespace(world_size=4, cpu_group=object(), unique_name="dcp:multi"),
        cuda_dev,
    )

    # Uncalibrated analytical byte-volume fallback: rows >= world_size.
    ws = object.__new__(sharded_mod.PCIeShardedDCPTopKWorkspace)
    ws._closed = False
    ws.world_size = 8
    ws.max_rows = 256
    ws.policy_curve = None
    for r in (0, 1, 4, 7, 257):
        assert not ws.should_use(r)
    for r in (8, 12, 48, 256):
        assert ws.should_use(r)

    # Env kill-switch disables immediately.
    for val in ("0", "false", "no", "off", "FALSE"):
        monkeypatch.setenv("VLLM_DCP_TOPK_PCIE_SHARDED", val)
        assert not sharded_mod.dcp_topk_pcie_sharded_enabled()
        assert not ws.should_use(48)
    monkeypatch.delenv("VLLM_DCP_TOPK_PCIE_SHARDED", raising=False)
    sharded_mod.close_pcie_sharded_dcp_topk_workspaces()


def test_calibration_curve_cache_rank0_broadcast_and_logging(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    """Calibration measures all buckets <= max_rows, picks per-bucket winner,
    logs `sharded=...us vs replicated=...us -> winner`, persists JSON cache,
    hits cache on subsequent runs with 0 benchmarks, and broadcasts from rank 0."""
    monkeypatch.delenv("VLLM_DCP_TOPK_PCIE_SHARDED", raising=False)

    def _make_fake_ws(rank: int) -> sharded_mod.PCIeShardedDCPTopKWorkspace:
        ws = object.__new__(sharded_mod.PCIeShardedDCPTopKWorkspace)
        ws._closed = False
        ws.rank = rank
        ws.world_size = 8
        ws.max_rows = 64
        ws.topk = 16
        ws.compact = True
        ws.device = torch.device("cpu")
        ws.policy_curve = None
        ws.group = SimpleNamespace(
            rank_in_group=rank,
            world_size=8,
            ranks=list(range(8)),
            cpu_group=None,
            unique_name="dcp:cal",
            broadcast_object=lambda obj, src=0: obj,
        )
        ws.merge = lambda *a, **kw: None  # type: ignore[method-assign]
        return ws

    ws0 = _make_fake_ws(rank=0)
    spec = cal_mod.DCPTopkMergeSpec(
        cp_interleave=64,
        score_bits=32,
        id_bits=20,
        wire_score_bits=15,
        local_id_bits=17,
    )

    # Synthetic timing model: replicated wins at b < 12; sharded wins at b >= 12.
    bench_calls: list[tuple[str, int]] = []
    probe_idx = 0
    expected_probes = (1, 4, 8, 12, 16, 20, 24, 32, 40, 48, 64)

    def _fake_timer(fn, _dev):
        nonlocal probe_idx
        fn()
        b = expected_probes[probe_idx // 2]
        is_sharded = (probe_idx % 2) == 0
        probe_idx += 1
        bench_calls.append(("sharded" if is_sharded else "replicated", b))
        return (20.0 + 0.5 * b) if is_sharded else (12.0 + 1.5 * b)

    with caplog.at_level(logging.INFO):
        curve = cal_mod.calibrate_dcp_topk_pcie_sharded(
            ws0,
            spec,
            cache_dir=tmp_path,
            timer=_fake_timer,
            replicated_runner=lambda _l, _i, _o: None,
        )
    assert curve is not None
    assert len(bench_calls) == len(expected_probes) * 2
    # Exact crossover: 20 + 0.5b <= 12 + 1.5b <=> b >= 8 (tie at b=8 -> sharded).
    for b in (1, 4):
        assert not ws0.should_use(b)
    for b in (8, 12, 24, 48, 64):
        assert ws0.should_use(b)
    # Verify microsecond timing summary logged on rank 0.
    assert any(
        "sharded=" in rec.message
        and "vs replicated=" in rec.message
        and "-> sharded" in rec.message
        for rec in caplog.records
    )

    # Verify JSON persisted on disk and second run hits cache with 0 timer calls.
    cache_file = tmp_path / "dcp_topk_pcie_sharded_0-1-2-3-4-5-6-7.json"
    assert cache_file.is_file()
    stored = json.loads(cache_file.read_text(encoding="utf-8"))
    assert len(stored) == 1
    entry = next(iter(stored.values()))
    assert entry["key"]["probe_tokens"] == list(expected_probes)

    ws0_reload = _make_fake_ws(rank=0)
    timer_forbidden = Mock(side_effect=AssertionError("Cache hit must not benchmark"))
    curve_hit = cal_mod.calibrate_dcp_topk_pcie_sharded(
        ws0_reload,
        spec,
        cache_dir=tmp_path,
        timer=timer_forbidden,
        replicated_runner=lambda _l, _i, _o: None,
    )
    assert curve_hit == curve
    timer_forbidden.assert_not_called()

    # Verify rank-0 broadcast delivers cached curve to non-zero ranks.
    from vllm.distributed.parallel_state import GroupCoordinator

    class _FakeGroupCoordinator(GroupCoordinator):
        def __init__(self, rank: int, payload: object) -> None:
            self.rank_in_group = rank
            self.world_size = 8
            self.ranks = list(range(8))
            self.cpu_group = None
            self.unique_name = "dcp:cal"
            self._payload = payload

        def broadcast_object(self, obj=None, src: int = 0):
            assert src == 0
            return self._payload

    ws_rank3 = _make_fake_ws(rank=3)
    ws_rank3.group = _FakeGroupCoordinator(rank=3, payload=entry["curve"])
    curve_r3 = cal_mod.calibrate_dcp_topk_pcie_sharded(
        ws_rank3,
        spec,
        cache_dir=tmp_path,
        timer=timer_forbidden,
        replicated_runner=lambda _l, _i, _o: None,
    )
    assert curve_r3 == curve
    assert ws_rank3.should_use(48) and not ws_rank3.should_use(4)


def test_merge_dcp_topk_global_routes_sharded_ipc_and_respects_kill_switch(
    monkeypatch: pytest.MonkeyPatch,
):
    """`_merge_dcp_topk_global` dispatches to `PCIeShardedDCPTopKWorkspace.merge`
    (even during CUDA Graph capture!) when `should_use(rows)` is True, falls
    back to replicated AG when False or `VLLM_DCP_TOPK_PCIE_SHARDED=0`, and
    preserves `ordered=True` sorting."""
    monkeypatch.delenv("VLLM_DCP_TOPK_COMPACT_WIRE", raising=False)
    monkeypatch.delenv("VLLM_DCP_TOPK_PCIE_SHARDED", raising=False)
    monkeypatch.setattr(
        dcp_aggregate, "_assert_cutedsl_dcp_merge_supported", lambda *a, **kw: None
    )
    for _indexer_module in (dcp_aggregate, dcp_exchange):
        monkeypatch.setattr(
            _indexer_module, "dbo_comm_handoff", lambda fn, *a, **kw: fn(*a, **kw)
        )
    monkeypatch.setattr(sai.current_platform, "is_rocm", lambda: False)
    # Simulate CUDA Graph capture (ensures sharded decode path runs in graphs!).
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    seen: dict[str, list] = {"sharded_merge": [], "replicated_ag": []}

    fake_cutedsl = SimpleNamespace(
        dcp_topk_score_bits=lambda dt: 16 if dt == torch.bfloat16 else 32,
        dcp_topk_id_bits=lambda n: max(1, min(32, (n - 1).bit_length())),
        pack_dcp_topk_candidates_compact_cutedsl=lambda _l, _t, p, **kw: p.zero_(),
        pack_dcp_topk_candidates_cutedsl=lambda *a, **kw: None,
        stable_topk_from_gathered_candidates_cutedsl=lambda g, k, **kw: kw["out"].fill_(
            -1
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl",
        fake_cutedsl,
    )

    ws = object.__new__(sharded_mod.PCIeShardedDCPTopKWorkspace)
    ws._closed = False
    ws.world_size = 8
    ws.max_rows = 256
    ws.policy_curve = StrategyCurve.from_items([(1, False), (8, True), (48, True)])

    def _fake_merge(logits, topk_idx, cp_il, row_starts, sb, ib, **kw):
        seen["sharded_merge"].append((topk_idx.shape[0], cp_il, sb, ib, kw))
        # Write unsorted winning IDs to verify `ordered=True` sorts descending!
        topk_idx.copy_(
            torch.arange(topk_idx.shape[1], dtype=torch.int32)
            .unsqueeze(0)
            .expand_as(topk_idx)
        )

    ws.merge = _fake_merge  # type: ignore[method-assign]
    ws.close = lambda: None  # type: ignore[method-assign]

    def _fake_ag(x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        seen["replicated_ag"].append(tuple(x.shape))
        return x.repeat(8, *([1] * (x.dim() - 1)))

    grp = SimpleNamespace(unique_name="dcp:route_test", all_gather=_fake_ag)
    for _indexer_module in (
        sai,
        dcp_aggregate,
        dcp_exchange,
        dcp_workspace,
        prefill_gather,
    ):
        monkeypatch.setattr(_indexer_module, "get_dcp_group", lambda: grp)
    monkeypatch.setitem(
        sharded_mod._WORKSPACE_CACHE, ("dcp:route_test", 0, 2048, True), ws
    )

    # 1) rows=48 (winning bucket, inside CUDA Graph capture) -> sharded IPC!
    logits48 = torch.zeros((48, 16), dtype=torch.float32)
    idx48 = torch.full((48, 2048), -1, dtype=torch.int32)
    dcp_aggregate.DcpTopkAggregator(0, 8, 64).merge(
        logits48,
        idx48,
        2048,
        logits_dtype=torch.float32,
        num_positions=1048576,
        ordered=True,
    )
    assert len(seen["sharded_merge"]) == 1
    assert seen["replicated_ag"] == []
    assert seen["sharded_merge"][0] == (
        48,
        64,
        32,
        20,
        {"wire_score_bits": 15, "local_id_bits": 17, "owner_filtered": False},
    )
    # Descending sort applied when ordered=True.
    assert torch.equal(idx48[0], torch.arange(2047, -1, -1, dtype=torch.int32))

    # 1b) owner_filtered=True forwards cleanly to sharded merge!
    seen["sharded_merge"].clear()
    dcp_aggregate.DcpTopkAggregator(0, 8, 64).merge(
        logits48,
        idx48,
        2048,
        logits_dtype=torch.float32,
        num_positions=1048576,
        owner_filtered=True,
    )
    assert seen["sharded_merge"][0] == (
        48,
        64,
        32,
        20,
        {"wire_score_bits": 15, "local_id_bits": 17, "owner_filtered": True},
    )

    # 2) rows=1 (calibrated False bucket) -> replicated AG!
    seen["sharded_merge"].clear()
    logits1 = torch.zeros((1, 16), dtype=torch.float32)
    idx1 = torch.full((1, 2048), -1, dtype=torch.int32)
    dcp_aggregate.DcpTopkAggregator(0, 8, 64).merge(
        logits1, idx1, 2048, logits_dtype=torch.float32, num_positions=1048576
    )
    assert seen["sharded_merge"] == []
    assert seen["replicated_ag"] == [(1, 4096)]

    # 3) VLLM_DCP_TOPK_PCIE_SHARDED=0 forces replicated AG even at rows=48!
    seen["replicated_ag"].clear()
    monkeypatch.setenv("VLLM_DCP_TOPK_PCIE_SHARDED", "0")
    dcp_aggregate.DcpTopkAggregator(0, 8, 64).merge(
        logits48, idx48, 2048, logits_dtype=torch.float32, num_positions=1048576
    )
    assert seen["sharded_merge"] == []
    assert seen["replicated_ag"] == [(48, 4096)]
    sharded_mod.close_pcie_sharded_dcp_topk_workspaces()


def _import_pingpong_cutedsl_for_warmup_test(monkeypatch: pytest.MonkeyPatch):
    pkg_name = "vllm.model_executor.kernels.attention.dsa"
    if not has_cutedsl():
        cutlass = types.ModuleType("cutlass")
        cute = types.ModuleType("cutlass.cute")
        sym_counter = iter(range(100))
        cute.arch = SimpleNamespace(WARP_SIZE=32)  # type: ignore[attr-defined]
        cute.Tensor = object  # type: ignore[attr-defined]
        cute.sym_int = lambda: f"sym_{next(sym_counter)}"  # type: ignore[attr-defined]
        cute.sym_int64 = lambda divisibility=1: f"sym64_{divisibility}"  # type: ignore[attr-defined]
        cute.runtime = SimpleNamespace(  # type: ignore[attr-defined]
            make_fake_tensor=lambda dt, shape, stride=None, assumed_align=1: (
                dt,
                shape,
                stride,
                assumed_align,
            )
        )
        cute.jit = lambda fn: fn  # type: ignore[attr-defined]
        cute.kernel = lambda fn: fn  # type: ignore[attr-defined]
        cutlass.cute = cute  # type: ignore[attr-defined]
        cutlass.Float32 = "Float32"  # type: ignore[attr-defined]
        cutlass.Int32 = "Int32"  # type: ignore[attr-defined]
        cutlass.Int64 = "Int64"  # type: ignore[attr-defined]
        cutlass.Uint32 = SimpleNamespace(width=32)  # type: ignore[attr-defined]
        cutlass.Uint64 = SimpleNamespace(width=64)  # type: ignore[attr-defined]
        cuda_mod = types.ModuleType("cuda")
        cuda_bindings = types.ModuleType("cuda.bindings")
        cuda_driver = types.ModuleType("cuda.bindings.driver")
        cuda_driver.CUstream = object  # type: ignore[attr-defined]
        quack = types.ModuleType("quack")
        quack_cu = types.ModuleType("quack.compile_utils")
        quack_cu.make_fake_tensor = lambda dt, shape, divisibility=1: (  # type: ignore[attr-defined]
            dt,
            shape,
            divisibility,
        )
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
        for mod_short in ("dcp_indexer_cutedsl", "dcp_topk_pingpong_cutedsl"):
            full = f"{pkg_name}.{mod_short}"
            monkeypatch.setitem(sys.modules, full, None)
            sys.modules.pop(full, None)
        mod = importlib.import_module(f"{pkg_name}.dcp_topk_pingpong_cutedsl")
        pkg = sys.modules.get(pkg_name)
        for mod_short in ("dcp_indexer_cutedsl", "dcp_topk_pingpong_cutedsl"):
            if pkg is not None and hasattr(pkg, mod_short):
                delattr(pkg, mod_short)
        return mod
    return importlib.import_module(f"{pkg_name}.dcp_topk_pingpong_cutedsl")


@pytest.mark.parametrize("compact_env", ["1", "0"])
@pytest.mark.parametrize("use_pdl", [False, True])
def test_warmup_compile_keys_match_runtime_glm53_1m(
    monkeypatch: pytest.MonkeyPatch, compact_env: str, use_pdl: bool
):
    """Warmup `CompileKey`s for PackScatter, Barrier, and PingPongRankMajor
    match exact runtime arguments for 1M GLM-5.3 (`topk=2048, W=8,
    cp_interleave=64`), and PingPongRankMajor uses distinct symbolic dims for
    `max_shard_rows` and `shard_rows` so one compiled kernel serves all buckets."""
    monkeypatch.setenv("VLLM_DCP_TOPK_COMPACT_WIRE", compact_env)
    monkeypatch.delenv("VLLM_DCP_TOPK_PCIE_SHARDED", raising=False)
    monkeypatch.setattr(
        kernels_mod.current_platform, "is_arch_support_pdl", lambda: use_pdl
    )
    monkeypatch.setattr(
        barrier_mod.current_platform, "is_arch_support_pdl", lambda: use_pdl
    )
    monkeypatch.setattr(kernels_mod, "_current_dcp_rank", lambda: 3)

    monkeypatch.setattr(
        owner_scatter_mod.current_platform, "is_arch_support_pdl", lambda: use_pdl
    )
    monkeypatch.setattr(owner_scatter_mod, "_current_dcp_rank", lambda: 3)

    pp_mod = _import_pingpong_cutedsl_for_warmup_test(monkeypatch)
    monkeypatch.setattr(pp_mod.current_platform, "is_arch_support_pdl", lambda: use_pdl)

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

    pack_keys = set(kernels_mod._PACK_SCATTER_DCP_TOPK_KERNEL.get_warmup_keys(fake_cfg))
    scatter_keys = set(
        owner_scatter_mod._SCATTER_OWNER_FILTERED_DCP_TOPK_KERNEL.get_warmup_keys(
            fake_cfg
        )
    )
    unpack_keys = set(
        owner_scatter_mod._UNPACK_OWNER_FILTERED_DCP_TOPK_KERNEL.get_warmup_keys(
            fake_cfg
        )
    )
    barrier_keys = set(
        barrier_mod._PCIE_PUBLISH_AND_WAIT_KERNEL.get_warmup_keys(fake_cfg)
    )
    pp_keys = set(
        pp_mod._STABLE_TOPK_FROM_PINGPONG_RANK_MAJOR_KERNEL.get_warmup_keys(fake_cfg)
    )

    compact = compact_env == "1"
    expected_pack = kernels_mod.PackScatterDCPTopkKernel.CompileKey(
        my_rank=3,
        world_size=8,
        compact=compact,
        wire_score_bits=15 if compact else 0,
        local_id_bits=17 if compact else 0,
        cp_interleave=1 if compact else 64,
        has_row_starts=False,
        topk=2048,
        block_size=512,
        launch_pdl=use_pdl,
    )
    assert expected_pack in pack_keys
    assert dataclasses.replace(expected_pack, has_row_starts=True) in pack_keys
    assert scatter_keys == {
        owner_scatter_mod.ScatterOwnerFilteredDCPTopkKernel.CompileKey(
            my_rank=3,
            world_size=8,
            cp_interleave=64,
            topk=2048,
            launch_pdl=use_pdl,
        )
    }
    assert unpack_keys == {
        owner_scatter_mod.UnpackOwnerFilteredDCPTopkKernel.CompileKey(
            topk=2048,
            block_size=512,
            launch_pdl=use_pdl,
        )
    }

    expected_barrier = barrier_mod.PciePublishAndWaitKernel.CompileKey(
        world_size=8,
        block_size=8,
        max_spins=barrier_mod._DEFAULT_MAX_SPINS,
        launch_pdl=use_pdl,
    )
    assert barrier_keys == {expected_barrier}

    expected_pp = pp_mod.StableTopKFromPingPongRankMajorKernel.CompileKey(
        topk=2048,
        num_candidates=16384,
        use_pdl=use_pdl,
        score_bits=15 if compact else 32,
        id_bits=20,
        local_id_bits=17 if compact else 0,
        cp_interleave=64 if compact else 1,
    )
    assert pp_keys == {expected_pp}

    # Verify warmup_inputs gives distinct symbolic dims for max_shard_rows vs out rows!
    inboxes_fake, write_seq_fake, out_fake = (
        pp_mod._STABLE_TOPK_FROM_PINGPONG_RANK_MAJOR_KERNEL.warmup_inputs(expected_pp)
    )
    if not has_cutedsl():
        assert inboxes_fake[1][0] == 16  # 2 * world_size
        assert inboxes_fake[1][2] == 2048
        assert out_fake[1][1] == 2048
        assert inboxes_fake[1][1] != out_fake[1][0]  # max_shard_rows != shard_rows!
        assert write_seq_fake[1] == (1,)

    # Disabled via env -> emits zero warmup keys!
    monkeypatch.setenv("VLLM_DCP_TOPK_PCIE_SHARDED", "0")
    assert kernels_mod._PACK_SCATTER_DCP_TOPK_KERNEL.get_warmup_keys(fake_cfg) == []
    assert barrier_mod._PCIE_PUBLISH_AND_WAIT_KERNEL.get_warmup_keys(fake_cfg) == []
    assert (
        pp_mod._STABLE_TOPK_FROM_PINGPONG_RANK_MAJOR_KERNEL.get_warmup_keys(fake_cfg)
        == []
    )


def test_cuda_communicator_destroy_closes_sharded_workspaces(
    monkeypatch: pytest.MonkeyPatch,
):
    """`CudaCommunicator.destroy()` evicts and closes PCIe sharded workspaces."""
    from vllm.distributed.device_communicators.collectives.selector import (
        CollectiveSelector,
    )
    from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator

    sharded_mod.close_pcie_sharded_dcp_topk_workspaces()
    fake_ws = Mock()
    sharded_mod._WORKSPACE_CACHE[("dcp:destroy_test", 0, 2048, True)] = fake_ws
    sharded_mod._TOPOLOGY_CACHE["dcp:destroy_test"] = True

    comm = object.__new__(CudaCommunicator)
    comm.unique_name = "dcp:destroy_test"
    comm.world_size = 8
    for attr in (
        "pcie_dma_ring",
        "pynccl_comm",
        "ca_comm",
        "aiter_ar_comm",
        "fi_ar_comm",
        "fi_pcie_ipc_ar_comm",
        "fi_pcie_ipc_ag_comm",
        "symm_mem_comm",
        "all2all_manager",
    ):
        setattr(comm, attr, None)
    comm.collectives = CollectiveSelector(
        (), Mock(), allow_lossy=False, require_deterministic=False
    )
    comm.destroy()

    fake_ws.close.assert_called_once()
    assert ("dcp:destroy_test", 0, 2048, True) not in sharded_mod._WORKSPACE_CACHE
    assert "dcp:destroy_test" not in sharded_mod._TOPOLOGY_CACHE


def test_warmup_policy_deduplicates_layers_and_propagates_across_channels(
    monkeypatch: pytest.MonkeyPatch,
):
    """`warmup_dcp_topk_pcie_sharded_policy` calibrates once across main + draft
    `SparseAttnIndexer` modules of matching geometry and applies the resulting
    curve to every channel (e.g. DBO ubatch 0 and 1)."""
    monkeypatch.delenv("VLLM_DCP_TOPK_PCIE_SHARDED", raising=False)
    monkeypatch.delenv("VLLM_DCP_TOPK_COMPACT_WIRE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    _import_pingpong_cutedsl_for_warmup_test(monkeypatch)

    fake_grp = SimpleNamespace(unique_name="dcp:warmup_test", rank_in_group=0)
    monkeypatch.setattr("vllm.distributed.get_dcp_group", lambda: fake_grp)

    def _make_stub_indexer() -> sai.SparseAttnIndexer:
        mod = object.__new__(sai.SparseAttnIndexer)
        torch.nn.Module.__init__(mod)
        mod.dcp_world_size = 8
        mod.use_pcp = False
        mod.dcp_direct_topk_max_rows = 0
        mod.topk_tokens = 2048
        mod.max_model_len = 1048576
        mod.logits_dtype = torch.float32
        mod._parallel_config = SimpleNamespace(cp_kv_cache_interleave_size=64)
        return mod

    main_model = torch.nn.ModuleList([_make_stub_indexer(), _make_stub_indexer()])
    draft_model = torch.nn.ModuleList([_make_stub_indexer()])

    ws0 = object.__new__(sharded_mod.PCIeShardedDCPTopKWorkspace)
    ws1 = object.__new__(sharded_mod.PCIeShardedDCPTopKWorkspace)
    for ws in (ws0, ws1):
        ws._closed = False
        ws.policy_curve = None
    monkeypatch.setitem(
        sharded_mod._WORKSPACE_CACHE, ("dcp:warmup_test", 0, 2048, True), ws0
    )
    monkeypatch.setitem(
        sharded_mod._WORKSPACE_CACHE, ("dcp:warmup_test", 1, 2048, True), ws1
    )

    cal_curve = StrategyCurve.from_items([(1, False), (8, True), (48, True)])
    cal_calls: list[tuple[object, cal_mod.DCPTopkMergeSpec]] = []

    def _fake_calibrate(ws, spec, **_kw):
        cal_calls.append((ws, spec))
        ws.set_policy_curve(cal_curve)
        return cal_curve

    monkeypatch.setattr(cal_mod, "calibrate_dcp_topk_pcie_sharded", _fake_calibrate)

    worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            model=main_model,
            speculator=SimpleNamespace(model=draft_model),
        ),
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_kpool=1)),
            compilation_config=SimpleNamespace(cudagraph_capture_sizes=[1, 8, 48]),
        ),
    )
    cal_mod.warmup_dcp_topk_pcie_sharded_policy(worker)  # type: ignore[arg-type]

    assert len(cal_calls) == 1
    assert cal_calls[0][0] is ws0
    assert cal_calls[0][1] == cal_mod.DCPTopkMergeSpec(
        cp_interleave=64,
        score_bits=32,
        id_bits=20,
        wire_score_bits=15,
        local_id_bits=17,
        owner_filtered=True,
    )
    assert ws0.policy_curve == cal_curve
    assert ws1.policy_curve == cal_curve


def test_workspace_owner_filtered_merge_pingpong_and_parity(
    monkeypatch: pytest.MonkeyPatch,
):
    """`owner_filtered=True` uses dedicated Phase-2 ping-pong outboxes/flags
    and bypasses `group.all_gather` cleanly across repeated calls."""
    world_size = 4
    _make_mock_ipc_env(monkeypatch, world_size)
    seen_out_slots: list[tuple[str, int]] = []

    monkeypatch.setattr(
        sharded_mod, "_PACK_SCATTER_DCP_TOPK_KERNEL", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        sharded_mod,
        "pcie_publish_and_wait",
        lambda _pf, _lf, seq, _w, launch_pdl=False: seq.add_(1),
    )

    def _fake_scatter(_lt, _po, _pc, out_seq, **kw):
        seen_out_slots.append(("scatter", int(out_seq.item()) & 1))
        assert kw["num_rows"] == 6
        assert kw["world_size"] == world_size

    def _fake_unpack(_out_in, _cnt_in, out_seq, dst, **kw):
        slot = (int(out_seq.item()) - 1) & 1
        seen_out_slots.append(("unpack", slot))
        dst.fill_(100 + slot)

    monkeypatch.setattr(
        sharded_mod, "_SCATTER_OWNER_FILTERED_DCP_TOPK_KERNEL", _fake_scatter
    )
    monkeypatch.setattr(
        sharded_mod, "_UNPACK_OWNER_FILTERED_DCP_TOPK_KERNEL", _fake_unpack
    )
    fake_pp_mod = types.ModuleType(
        "vllm.model_executor.kernels.attention.dsa.dcp_topk_pingpong_cutedsl"
    )
    setattr(  # noqa: B010
        fake_pp_mod,
        "stable_topk_from_pingpong_rank_major_cutedsl",
        lambda _inb, _seq, _k, out, **_kw: out.zero_(),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.kernels.attention.dsa.dcp_topk_pingpong_cutedsl",
        fake_pp_mod,
    )

    ag_forbidden = Mock(side_effect=AssertionError("owner_filtered must skip AG"))
    grp = SimpleNamespace(
        rank_in_group=0,
        world_size=world_size,
        cpu_group=object(),
        unique_name="dcp:owner_filt_test",
        all_gather=ag_forbidden,
    )
    ws = sharded_mod.PCIeShardedDCPTopKWorkspace(
        grp, torch.device("cpu"), max_rows=32, topk=16, compact=True
    )
    assert ws.out_inboxes.shape == (2, 32, 16)
    assert ws.cnt_inboxes.shape == (2, 32)
    logits = torch.zeros((6, 32), dtype=torch.float32)
    idx = torch.arange(16, dtype=torch.int32).unsqueeze(0).expand(6, 16).clone()
    out_buf = torch.empty_like(idx)
    for step in range(4):
        ws.merge(
            logits,
            idx,
            cp_interleave=64,
            row_starts=None,
            score_bits=32,
            id_bits=20,
            wire_score_bits=15,
            local_id_bits=17,
            out=out_buf,
            owner_filtered=True,
        )
        assert (out_buf == 100 + (step & 1)).all()
    assert seen_out_slots == [
        ("scatter", 0),
        ("unpack", 0),
        ("scatter", 1),
        ("unpack", 1),
        ("scatter", 0),
        ("unpack", 0),
        ("scatter", 1),
        ("unpack", 1),
    ]
    ag_forbidden.assert_not_called()
    ws.close()
