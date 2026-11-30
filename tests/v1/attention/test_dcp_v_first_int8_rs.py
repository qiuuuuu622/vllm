# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for fused LSE-weighted INT8 PCIe IPC ReduceScatter (issue #174)."""

from __future__ import annotations

import ctypes
import json
import logging
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

import vllm.v1.attention.ops.dcp as dcp
import vllm.v1.attention.ops.dcp_comm_calibration as cal_mod
import vllm.v1.attention.ops.dcp_v_first_int8_rs as rs_mod
import vllm.v1.attention.ops.dcp_v_first_int8_rs_barrier as barrier_mod
import vllm.v1.attention.ops.dcp_v_first_int8_rs_kernels as kernels_mod
import vllm.v1.attention.ops.dcp_v_first_int8_rs_lse as lse_mod
import vllm.v1.attention.ops.dcp_v_first_int8_rs_reduce as reduce_mod
import vllm.v1.attention.ops.dcp_v_first_int8_rs_topology as topo_mod
from vllm.distributed.device_communicators.pcie_ipc_envelope import StrategyCurve
from vllm.v1.attention.ops.dcp_combine_policy import DCPCombinePolicy


def _ref_lse_factor_tile(
    lses: torch.Tensor,
    my_rank: int,
    b: int,
    h_start: int,
    h_count: int,
    is_base_e: bool,
) -> torch.Tensor:
    """Exact 2D tile mirror of `_lse_weight_tile` over `[W, h_count]`."""
    lse_w = lses[:, b, h_start : h_start + h_count].float()
    lse_w = torch.where(
        torch.isnan(lse_w) | (lse_w == float("inf")),
        torch.full_like(lse_w, float("-inf")),
        lse_w,
    )
    raw_max = lse_w.max(dim=0).values
    lse_max = torch.where(raw_max == float("-inf"), torch.zeros_like(raw_max), raw_max)
    shifted = lse_w - lse_max[None, :]
    if is_base_e:
        global_lse = torch.log(torch.exp(shifted).sum(dim=0)) + lse_max
    else:
        global_lse = torch.log2(torch.exp2(shifted).sum(dim=0)) + lse_max
    lse_my = lse_w[my_rank]
    diff = lse_my - global_lse
    diff = torch.where(
        torch.isnan(diff) | (diff == float("inf")),
        torch.full_like(diff, float("-inf")),
        diff,
    )
    factor = torch.exp(diff) if is_base_e else torch.exp2(diff)
    return torch.where(lse_my == float("-inf"), torch.zeros_like(factor), factor)


def _ref_quantize_rows_int8(val: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 2D row-wise mirror of `_quantize_rows_int8` (`axis=1`)."""
    absmax = val.abs().amax(dim=1)
    has_nz = (absmax > 1e-35) & (absmax < float("inf"))
    scale = torch.where(has_nz, absmax / 127.0, torch.zeros_like(absmax))
    inv_scale = torch.where(has_nz, 127.0 / absmax, torch.zeros_like(absmax))
    scaled = torch.where(
        has_nz[:, None], val * inv_scale[:, None], torch.zeros_like(val)
    )
    q = torch.round(scaled).clamp(-127.0, 127.0).to(torch.int8)
    return q, scale


def _ref_quantize_row_int8(val: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Exact 1D mirror of `_quantize_row_int8`."""
    q, scale = _ref_quantize_rows_int8(val.unsqueeze(0))
    return q[0], float(scale[0].item())


def _simulate_lse_direct_ag(
    lses: torch.Tensor,
    *,
    max_tokens: int,
    lse_write_seqs: list[torch.Tensor],
    lse_data_peers: list[torch.Tensor],
) -> None:
    """Exact CPU mirror of `LseDirectAllGatherScatterKernel` + W-peer barrier."""
    world_size, num_tokens, total_h = lses.shape
    for r in range(world_size):
        lse_slot = int(lse_write_seqs[r].item()) & 1
        for b in range(num_tokens):
            dst_off = ((lse_slot * world_size + r) * max_tokens + b) * total_h
            row_vals = lses[r, b].float()
            for step in range(world_size):
                peer = (r + 1 + step) % world_size
                lse_data_peers[peer][dst_off : dst_off + total_h] = row_vals
    for r in range(world_size):
        lse_write_seqs[r] += 1


def _read_ipc_lse_slot(
    lse_data: torch.Tensor,
    lse_write_seq: torch.Tensor,
    world_size: int,
    max_tokens: int,
    num_tokens: int,
    total_h: int,
) -> torch.Tensor:
    lse_slot = (int(lse_write_seq.item()) - 1) & 1
    view = lse_data.view(2, world_size, max_tokens, total_h)
    return view[lse_slot, :, :num_tokens, :]


def _simulate_4plus4_int8_rs(
    v_per_rank: list[torch.Tensor],
    lses: torch.Tensor,
    *,
    max_tokens: int,
    is_base_e: bool,
    out_dtype: torch.dtype,
    write_seqs: list[torch.Tensor],
    s1_data_peers: list[torch.Tensor],
    s1_scale_peers: list[torch.Tensor],
    s2_data_peers: list[torch.Tensor],
    s2_scale_peers: list[torch.Tensor],
    lse_write_seqs: list[torch.Tensor] | None = None,
    lse_data_peers: list[torch.Tensor] | None = None,
) -> tuple[list[torch.Tensor], list[tuple[int, int]]]:
    """Exact CPU mirror of 1-shot LSE AG + 3-kernel 4+4 INT8 RS pipeline."""
    world_size = 8
    total_h, num_tokens, head_dim = v_per_rank[0].shape
    h_local = total_h // world_size
    h_tile = kernels_mod._scatter_h_tile(h_local)
    s1_writes: list[tuple[int, int]] = []

    if lse_write_seqs is not None and lse_data_peers is not None:
        _simulate_lse_direct_ag(
            lses,
            max_tokens=max_tokens,
            lse_write_seqs=lse_write_seqs,
            lse_data_peers=lse_data_peers,
        )

    # Stage 1: Multi-head tiled LSE weighting + INT8 quant + intra-socket scatter.
    for r in range(world_size):
        slot = int(write_seqs[r].item()) & 1
        src_local = r & 3
        r_lses = (
            _read_ipc_lse_slot(
                lse_data_peers[r],
                lse_write_seqs[r],
                world_size,
                max_tokens,
                num_tokens,
                total_h,
            )
            if (lse_write_seqs is not None and lse_data_peers is not None)
            else lses
        )
        for owner in range(world_size):
            p_target = (r & 4) + (owner & 3)
            half = int((owner >> 2) != (r >> 2))
            s1_writes.append((r, p_target))
            for b in range(num_tokens):
                row_base = (
                    ((slot * 4 + src_local) * 2 + half) * max_tokens + b
                ) * h_local
                for hl_base in range(0, h_local, h_tile):
                    cnt = min(h_tile, h_local - hl_base)
                    h_start = owner * h_local + hl_base
                    factors = _ref_lse_factor_tile(
                        r_lses, r, b, h_start, cnt, is_base_e
                    )
                    v_tile = v_per_rank[r][h_start : h_start + cnt, b].float()
                    val = torch.where(
                        factors[:, None] == 0.0,
                        torch.zeros_like(v_tile),
                        v_tile * factors[:, None],
                    )
                    q, scale = _ref_quantize_rows_int8(val)
                    r0 = row_base + hl_base
                    s1_data_peers[p_target][r0 * head_dim : (r0 + cnt) * head_dim] = (
                        q.reshape(-1)
                    )
                    s1_scale_peers[p_target][r0 : r0 + cnt] = scale

    # Barrier 1: intra-socket subgroup barrier (advance_seq=True).
    for r in range(world_size):
        write_seqs[r] += 1

    # Stage 2: Local 4-shard FP32 reduce + 1 cross-socket partner INT8 send.
    local_partials = [
        torch.zeros((max_tokens, h_local, head_dim), dtype=torch.float32)
        for _ in range(world_size)
    ]
    for r in range(world_size):
        slot = (int(write_seqs[r].item()) - 1) & 1
        partner = r ^ 4
        for half in (0, 1):
            for hl in range(h_local):
                for b in range(num_tokens):
                    acc = torch.zeros((head_dim,), dtype=torch.float32)
                    for src_local in range(4):
                        row = (
                            ((slot * 4 + src_local) * 2 + half) * max_tokens + b
                        ) * h_local + hl
                        q_r = s1_data_peers[r][
                            row * head_dim : (row + 1) * head_dim
                        ].float()
                        acc += q_r * float(s1_scale_peers[r][row].item())
                    if half == 0:
                        local_partials[r][b, hl] = acc
                    else:
                        q, scale = _ref_quantize_row_int8(acc)
                        dst = (slot * max_tokens + b) * h_local + hl
                        s2_data_peers[partner][
                            dst * head_dim : (dst + 1) * head_dim
                        ] = q
                        s2_scale_peers[partner][dst] = scale

    # Barrier 2: 1-peer cross-socket barrier (advance_seq=False -> write_seq unchanged).

    # Stage 3: Local FP32 add + cast + direct [B, H_local, V] transpose output.
    outputs: list[torch.Tensor] = []
    for r in range(world_size):
        slot = (int(write_seqs[r].item()) - 1) & 1
        out_bhv = torch.empty((num_tokens, h_local, head_dim), dtype=out_dtype)
        for hl in range(h_local):
            for b in range(num_tokens):
                dst = (slot * max_tokens + b) * h_local + hl
                q2 = s2_data_peers[r][dst * head_dim : (dst + 1) * head_dim].float()
                s2 = float(s2_scale_peers[r][dst].item())
                res = local_partials[r][b, hl] + q2 * s2
                out_bhv[b, hl] = res.to(out_dtype)
        outputs.append(out_bhv)
    return outputs, s1_writes


def _simulate_direct_int8_rs(
    v_per_rank: list[torch.Tensor],
    lses: torch.Tensor,
    *,
    max_tokens: int,
    is_base_e: bool,
    out_dtype: torch.dtype,
    write_seqs: list[torch.Tensor],
    data_peers: list[torch.Tensor],
    scale_peers: list[torch.Tensor],
    lse_write_seqs: list[torch.Tensor] | None = None,
    lse_data_peers: list[torch.Tensor] | None = None,
) -> list[torch.Tensor]:
    """Exact CPU mirror of 1-shot LSE AG + direct 1-stage INT8 RS fallback."""
    world_size = len(v_per_rank)
    total_h, num_tokens, head_dim = v_per_rank[0].shape
    h_local = total_h // world_size
    h_tile = kernels_mod._scatter_h_tile(h_local)

    if lse_write_seqs is not None and lse_data_peers is not None:
        _simulate_lse_direct_ag(
            lses,
            max_tokens=max_tokens,
            lse_write_seqs=lse_write_seqs,
            lse_data_peers=lse_data_peers,
        )

    for r in range(world_size):
        slot = int(write_seqs[r].item()) & 1
        r_lses = (
            _read_ipc_lse_slot(
                lse_data_peers[r],
                lse_write_seqs[r],
                world_size,
                max_tokens,
                num_tokens,
                total_h,
            )
            if (lse_write_seqs is not None and lse_data_peers is not None)
            else lses
        )
        for owner in range(world_size):
            for b in range(num_tokens):
                row_base = ((slot * world_size + r) * max_tokens + b) * h_local
                for hl_base in range(0, h_local, h_tile):
                    cnt = min(h_tile, h_local - hl_base)
                    h_start = owner * h_local + hl_base
                    factors = _ref_lse_factor_tile(
                        r_lses, r, b, h_start, cnt, is_base_e
                    )
                    v_tile = v_per_rank[r][h_start : h_start + cnt, b].float()
                    val = torch.where(
                        factors[:, None] == 0.0,
                        torch.zeros_like(v_tile),
                        v_tile * factors[:, None],
                    )
                    q, scale = _ref_quantize_rows_int8(val)
                    r0 = row_base + hl_base
                    data_peers[owner][r0 * head_dim : (r0 + cnt) * head_dim] = (
                        q.reshape(-1)
                    )
                    scale_peers[owner][r0 : r0 + cnt] = scale

    for r in range(world_size):
        write_seqs[r] += 1

    outputs: list[torch.Tensor] = []
    for r in range(world_size):
        slot = (int(write_seqs[r].item()) - 1) & 1
        out_bhv = torch.empty((num_tokens, h_local, head_dim), dtype=out_dtype)
        for hl in range(h_local):
            for b in range(num_tokens):
                acc = torch.zeros((head_dim,), dtype=torch.float32)
                for src in range(world_size):
                    row = ((slot * world_size + src) * max_tokens + b) * h_local + hl
                    q_s = data_peers[r][row * head_dim : (row + 1) * head_dim].float()
                    acc += q_s * float(scale_peers[r][row].item())
                out_bhv[b, hl] = acc.to(out_dtype)
        outputs.append(out_bhv)
    return outputs


def _make_challenging_inputs(
    world_size: int, num_tokens: int, h_local: int, head_dim: int, dtype: torch.dtype
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Build multi-rank inputs covering edge cases: -inf/NaN/+inf LSE, NaN empty
    shards, zero rows, subnormals, and wide dynamic range."""
    total_h = world_size * h_local
    gen = torch.Generator().manual_seed(174 + world_size * 31 + num_tokens)
    v_per_rank: list[torch.Tensor] = []
    for _r in range(world_size):
        v = torch.randn((total_h, num_tokens, head_dim), generator=gen, dtype=dtype)
        # Wide dynamic range across heads (0.01x .. 100x).
        scales = torch.logspace(-2, 2, total_h, dtype=torch.float32).view(-1, 1, 1)
        v = (v.float() * scales).to(dtype)
        v_per_rank.append(v)
    lses = torch.randn((world_size, num_tokens, total_h), generator=gen) * 3.0

    # Inject edge cases into token 0 across distinct heads:
    # - head 0: all ranks -inf (all empty shards) + NaN payload in v!
    lses[:, 0, 0] = float("-inf")
    for r in range(world_size):
        v_per_rank[r][0, 0, :] = float("nan")
    # - head 1: NaN and +inf LSE on subset of ranks + NaN payload on those ranks!
    lses[0, 0, 1] = float("nan")
    lses[-1, 0, 1] = float("inf")
    v_per_rank[0][1, 0, :] = float("nan")
    v_per_rank[-1][1, 0, :] = float("nan")
    # - head 2: exact zero rows on all ranks.
    for r in range(world_size):
        v_per_rank[r][2, 0, :] = 0.0
    # - head 3: single surviving rank (only rank 1 finite, rest -inf).
    lses[:, 0, 3] = float("-inf")
    lses[1, 0, 3] = 2.5
    return v_per_rank, lses


def _exact_fp32_reference(
    v_per_rank: list[torch.Tensor], lses: torch.Tensor, is_base_e: bool
) -> list[torch.Tensor]:
    world_size = len(v_per_rank)
    total_h, num_tokens, _ = v_per_rank[0].shape
    h_local = total_h // world_size
    # _lse_weighted_combine expects [N, B, H, D] and [N, B, H].
    stacked = torch.stack([v.transpose(0, 1).float() for v in v_per_rank], dim=0)
    combined = dcp._lse_weighted_combine(stacked, lses, is_lse_base_on_e=is_base_e)
    assert isinstance(combined, torch.Tensor)
    return [
        combined[:, r * h_local : (r + 1) * h_local, :].contiguous()
        for r in range(world_size)
    ]


@pytest.mark.parametrize("is_base_e", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [1, 7, 24])
@pytest.mark.parametrize("h_local", [1, 3, 8, 12])
@pytest.mark.parametrize("use_ipc_lse", [True, False])
def test_4plus4_hierarchical_int8_rs_numerical_parity_and_intra_socket_locality(
    is_base_e: bool,
    dtype: torch.dtype,
    num_tokens: int,
    h_local: int,
    use_ipc_lse: bool,
) -> None:
    """4+4 hierarchical INT8 RS matches FP32 reference across edge cases,
    multi-head tiling (`H_LOCAL=1,3,8,12`), 1-shot double-buffered IPC LSE AG,
    issues ZERO cross-socket writes in Stage 1, and alternates slots 0->1->0."""
    world_size, head_dim, max_tokens = 8, 32, 32
    total_h = world_size * h_local
    v_per_rank, lses = _make_challenging_inputs(
        world_size, num_tokens, h_local, head_dim, dtype
    )
    refs = _exact_fp32_reference(v_per_rank, lses, is_base_e)

    s1_rows = 16 * h_local * max_tokens
    s2_rows = 2 * h_local * max_tokens
    s1_data = [
        torch.full((s1_rows * head_dim,), -77, dtype=torch.int8) for _ in range(8)
    ]
    s1_scale = [torch.full((s1_rows,), float("nan")) for _ in range(8)]
    s2_data = [
        torch.full((s2_rows * head_dim,), -55, dtype=torch.int8) for _ in range(8)
    ]
    s2_scale = [torch.full((s2_rows,), float("nan")) for _ in range(8)]
    write_seqs = [torch.zeros((1,), dtype=torch.int64) for _ in range(8)]
    lse_write_seqs = (
        [torch.zeros((1,), dtype=torch.int64) for _ in range(8)]
        if use_ipc_lse
        else None
    )
    lse_data_peers = (
        [
            torch.full((2 * world_size * max_tokens * total_h,), float("nan"))
            for _ in range(8)
        ]
        if use_ipc_lse
        else None
    )

    for step in range(3):
        outs, s1_writes = _simulate_4plus4_int8_rs(
            v_per_rank,
            lses,
            max_tokens=max_tokens,
            is_base_e=is_base_e,
            out_dtype=dtype,
            write_seqs=write_seqs,
            s1_data_peers=s1_data,
            s1_scale_peers=s1_scale,
            s2_data_peers=s2_data,
            s2_scale_peers=s2_scale,
            lse_write_seqs=lse_write_seqs,
            lse_data_peers=lse_data_peers,
        )
        # ZERO cross-socket writes in Stage 1!
        assert all((src >> 2) == (dst >> 2) for src, dst in s1_writes)
        assert all(int(ws.item()) == step + 1 for ws in write_seqs)
        if lse_write_seqs is not None:
            assert all(int(ls.item()) == step + 1 for ls in lse_write_seqs)
        for r in range(world_size):
            assert outs[r].shape == (num_tokens, h_local, head_dim)
            assert outs[r].is_contiguous()
            assert outs[r].dtype == dtype
            assert not torch.isnan(outs[r]).any()
            assert not torch.isinf(outs[r]).any()
            # Per-row INT8 has 7-bit mantissa (~1/127), plus 1 re-quant on half=1.
            diff = (outs[r].float() - refs[r]).abs()
            row_scale = refs[r].abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
            assert (diff <= 0.025 * row_scale + 1e-3).all()


@pytest.mark.parametrize("world_size", [2, 3, 4, 8])
@pytest.mark.parametrize("is_base_e", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("use_ipc_lse", [True, False])
def test_direct_1stage_int8_rs_numerical_parity(
    world_size: int, is_base_e: bool, dtype: torch.dtype, use_ipc_lse: bool
) -> None:
    """Direct 1-stage INT8 RS fallback matches FP32 reference for W >= 2
    (including non-power-of-2 W=3), edge-case LSEs, and ping-pong slots."""
    num_tokens, h_local, head_dim, max_tokens = 5, 3, 32, 16
    total_h = world_size * h_local
    v_per_rank, lses = _make_challenging_inputs(
        world_size, num_tokens, h_local, head_dim, dtype
    )
    refs = _exact_fp32_reference(v_per_rank, lses, is_base_e)

    rows = 2 * world_size * h_local * max_tokens
    data_peers = [
        torch.full((rows * head_dim,), -77, dtype=torch.int8) for _ in range(world_size)
    ]
    scale_peers = [torch.full((rows,), float("nan")) for _ in range(world_size)]
    write_seqs = [torch.zeros((1,), dtype=torch.int64) for _ in range(world_size)]
    lse_write_seqs = (
        [torch.zeros((1,), dtype=torch.int64) for _ in range(world_size)]
        if use_ipc_lse
        else None
    )
    lse_data_peers = (
        [
            torch.full((2 * world_size * max_tokens * total_h,), float("nan"))
            for _ in range(world_size)
        ]
        if use_ipc_lse
        else None
    )

    for step in range(3):
        outs = _simulate_direct_int8_rs(
            v_per_rank,
            lses,
            max_tokens=max_tokens,
            is_base_e=is_base_e,
            out_dtype=dtype,
            write_seqs=write_seqs,
            data_peers=data_peers,
            scale_peers=scale_peers,
            lse_write_seqs=lse_write_seqs,
            lse_data_peers=lse_data_peers,
        )
        assert all(int(ws.item()) == step + 1 for ws in write_seqs)
        if lse_write_seqs is not None:
            assert all(int(ls.item()) == step + 1 for ls in lse_write_seqs)
        for r in range(world_size):
            assert outs[r].shape == (num_tokens, h_local, head_dim)
            assert not torch.isnan(outs[r]).any()
            diff = (outs[r].float() - refs[r]).abs()
            row_scale = refs[r].abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
            assert (diff <= 0.02 * row_scale + 1e-3).all()


def _make_mock_ipc_env(monkeypatch: pytest.MonkeyPatch, world_size: int) -> Mock:
    fake_cudart = Mock()
    fake_cudart.cudaMalloc.return_value = ctypes.c_void_p(0x100000)
    fake_cudart.cudaIpcGetMemHandle.return_value = (ctypes.c_byte * 128)()
    peer_iter = iter([0x200000 + i * 0x100000 for i in range(world_size - 1)])
    fake_cudart.cudaIpcOpenMemHandle.side_effect = lambda _h: ctypes.c_void_p(
        next(peer_iter)
    )
    monkeypatch.setattr(rs_mod, "CudaRTLibrary", lambda: fake_cudart)
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out, val, group=None: out.__setitem__(
            slice(None), [val for _ in range(len(out))]
        ),
    )
    monkeypatch.setattr(
        rs_mod,
        "_wrap_bytes",
        lambda _ptr, nbytes, _dev: torch.zeros(nbytes, dtype=torch.uint8),
    )
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda _dev=None: None)
    monkeypatch.setattr(rs_mod.current_platform, "is_arch_support_pdl", lambda: False)
    return fake_cudart


@pytest.mark.parametrize("ordered_4plus4", [True, False])
def test_workspace_pingpong_slots_alignment_and_lifecycle(
    monkeypatch: pytest.MonkeyPatch, ordered_4plus4: bool
) -> None:
    """Verify ping-pong slot alternation (0->1->0->1) for both LSE AG and RS,
    barrier epoch/peer counts, 256B slab alignment, external-LSE fallback,
    close() idempotency, and alloc-failure cleanup."""
    world_size = 8 if ordered_4plus4 else 4
    rank = 5 if ordered_4plus4 else 2
    fake_cudart = _make_mock_ipc_env(monkeypatch, world_size)

    trace: list[tuple[str, Any, Any]] = []

    def _fake_lse_ag(*args, **kw):
        lse_write_seq = args[2]
        trace.append(("lse_ag", int(lse_write_seq.item()) & 1, kw["total_h"]))

    def _fake_scatter(*args, **kw):
        write_seq, lse_write_seq = args[4], args[5]
        lse_slot = (int(lse_write_seq.item()) - 1) & 1 if kw["use_ipc_lse"] else -1
        trace.append(
            ("scatter", (int(write_seq.item()) & 1, lse_slot), kw["world_size"])
        )

    def _fake_barrier(
        peer_flags, local_flags, write_seq, num_peers, *, advance_seq, **_kw
    ):
        assert peer_flags.shape == (num_peers,)
        assert local_flags.shape == (num_peers,)
        if advance_seq:
            write_seq += 1
        trace.append(
            (
                f"barrier_{num_peers}_{int(advance_seq)}",
                int(write_seq.item()),
                num_peers,
            )
        )

    def _fake_intra(*args, **kw):
        write_seq = args[5]
        trace.append(("intra", (int(write_seq.item()) - 1) & 1, kw["num_tokens"]))

    def _fake_final(*args, **kw):
        write_seq = args[4]
        trace.append(("final", (int(write_seq.item()) - 1) & 1, kw["world_size"]))

    def _fake_direct_reduce(*args, **kw):
        write_seq = args[4]
        trace.append(
            ("direct_reduce", (int(write_seq.item()) - 1) & 1, kw["world_size"])
        )

    monkeypatch.setattr(rs_mod, "_LSE_DIRECT_AG_SCATTER_KERNEL", _fake_lse_ag)
    monkeypatch.setattr(rs_mod, "_FUSED_LSE_INT8_SCATTER_STAGE1_KERNEL", _fake_scatter)
    monkeypatch.setattr(rs_mod, "_FUSED_LSE_INT8_DIRECT_SCATTER_KERNEL", _fake_scatter)
    monkeypatch.setattr(rs_mod, "pcie_subgroup_barrier", _fake_barrier)
    monkeypatch.setattr(
        rs_mod, "_FUSED_INT8_INTRA_REDUCE_CROSS_SEND_KERNEL", _fake_intra
    )
    monkeypatch.setattr(rs_mod, "_FUSED_INT8_FINAL_ADD_TRANSPOSE_KERNEL", _fake_final)
    monkeypatch.setattr(
        rs_mod, "_FUSED_INT8_DIRECT_REDUCE_TRANSPOSE_KERNEL", _fake_direct_reduce
    )

    grp = SimpleNamespace(
        rank_in_group=rank,
        world_size=world_size,
        cpu_group=object(),
        unique_name=f"dcp:int8_test_{ordered_4plus4}",
    )
    ws = rs_mod.PcieVFirstInt8RSWorkspace(
        grp,
        torch.device("cpu"),
        max_tokens=32,
        heads_per_rank=4,
        head_dim=64,
        ordered_4plus4=ordered_4plus4,
    )
    assert ws.ordered_4plus4 is ordered_4plus4
    # Every data & scale base address is 256-byte aligned and non-overlapping!
    assert all(p % 256 == 0 for p in ws.peer_lse_data_ptrs.tolist())
    assert all(p % 8 == 0 for p in ws.peer_lse_flag_ptrs.tolist())
    assert ws.peer_lse_flag_ptrs.shape == (world_size,)
    assert ws.local_lse_flags.shape == (world_size,)
    assert all(
        a != b
        for a, b in zip(
            ws.peer_lse_flag_ptrs.tolist(), ws.peer_s1_flag_ptrs.tolist(), strict=False
        )
    )
    assert all(p % 256 == 0 for p in ws.peer_s1_data_ptrs.tolist())
    assert all(p % 256 == 0 for p in ws.peer_s1_scale_ptrs.tolist())
    if ordered_4plus4:
        assert int(ws.partner_s2_data_ptr.item()) % 256 == 0
        assert int(ws.partner_s2_scale_ptr.item()) % 256 == 0
        assert int(ws.peer_s2_flag_ptrs.item()) % 256 == 0
        assert ws.local_partial_fp32 is not None
        assert ws.local_partial_fp32.shape == (32, 4, 64)

    total_h = world_size * 4
    v = torch.zeros((total_h, 6, 64), dtype=torch.bfloat16)
    lse_bh = torch.zeros((6, total_h), dtype=torch.float32)
    lses = torch.zeros((world_size, 6, total_h), dtype=torch.float32)
    out = torch.empty((6, 4 * 64), dtype=torch.bfloat16)

    # Zero-token calls are no-ops and never advance sequence counters.
    ws.all_gather_lse_into_slot(torch.zeros((0, total_h), dtype=torch.float32))
    assert int(ws.lse_write_seq.item()) == 0

    for step in range(4):
        trace.clear()
        ws.all_gather_lse_into_slot(lse_bh)
        ws.reduce_scatter_lse_weighted(v, None, out, is_lse_base_on_e=True)
        slot = step & 1
        epoch = step + 1
        if ordered_4plus4:
            assert trace == [
                ("lse_ag", slot, total_h),
                ("barrier_8_1", epoch, 8),
                ("scatter", (slot, slot), 8),
                ("barrier_4_1", epoch, 4),
                ("intra", slot, 6),
                ("barrier_1_0", epoch, 1),
                ("final", slot, 8),
            ]
        else:
            assert trace == [
                ("lse_ag", slot, total_h),
                (f"barrier_{world_size}_1", epoch, world_size),
                ("scatter", (slot, slot), world_size),
                (f"barrier_{world_size}_1", epoch, world_size),
                ("direct_reduce", slot, world_size),
            ]

    # Backward-compatible external `lses` path does not touch `lse_write_seq`.
    trace.clear()
    ws.reduce_scatter_lse_weighted(v, lses, out, is_lse_base_on_e=True)
    assert trace[0] == ("scatter", (0, -1), world_size)
    assert int(ws.lse_write_seq.item()) == 4
    assert int(ws.write_seq.item()) == 5

    # Idempotent close frees local slab and closes W-1 peer handles once.
    ws.close()
    ws.close()
    assert fake_cudart.cudaIpcCloseMemHandle.call_count == world_size - 1
    assert fake_cudart.cudaFree.call_count == 1
    with pytest.raises(RuntimeError, match="closed"):
        ws.all_gather_lse_into_slot(lse_bh)
    with pytest.raises(RuntimeError, match="closed"):
        ws.reduce_scatter_lse_weighted(v, None, out)

    # Collective alloc failure on one peer frees local slab and raises.
    fake_cudart.reset_mock()
    fake_cudart.cudaMalloc.return_value = ctypes.c_void_p(0x900000)
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out, val, group=None: out.__setitem__(
            slice(None), [None if i == 1 else val for i in range(len(out))]
        ),
    )
    with pytest.raises(RuntimeError, match="alloc failed"):
        rs_mod.PcieVFirstInt8RSWorkspace(
            grp,
            torch.device("cpu"),
            max_tokens=32,
            heads_per_rank=4,
            head_dim=64,
            ordered_4plus4=ordered_4plus4,
        )
    assert fake_cudart.cudaFree.call_count == 1


def test_topology_and_ordered_4plus4_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify topology gating and ordered_4plus4 detection via FlashInfer
    rs_workspace, collective topology resolver, and safe False fallback."""
    rs_mod.close_pcie_v_first_int8_rs_workspaces()
    cuda_dev = torch.device("cuda:0")
    monkeypatch.setattr(topo_mod.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out, _v, group=None: out.__setitem__(slice(None), list(range(len(out)))),
    )
    monkeypatch.setattr(
        topo_mod.current_platform,
        "visible_device_id_to_physical_device_id",
        lambda i: i,
    )
    monkeypatch.setattr(
        topo_mod, "in_the_same_node_as", lambda g, source_rank=0: [True] * 8
    )
    monkeypatch.setattr(
        topo_mod.current_platform, "is_fully_connected", lambda ids: False
    )

    for w in (2, 4, 8):
        grp = SimpleNamespace(world_size=w, cpu_group=object(), unique_name=f"dcp:t{w}")
        assert topo_mod.is_pcie_v_first_int8_rs_topology(grp, cuda_dev)

    # Rejects NVLink, CPU, and W=1.
    monkeypatch.setattr(
        topo_mod.current_platform, "is_fully_connected", lambda ids: True
    )
    assert not topo_mod.is_pcie_v_first_int8_rs_topology(
        SimpleNamespace(world_size=8, cpu_group=object(), unique_name="dcp:nvl"),
        cuda_dev,
    )
    assert not topo_mod.is_pcie_v_first_int8_rs_topology(
        SimpleNamespace(world_size=8, cpu_group=object(), unique_name="dcp:cpu"),
        torch.device("cpu"),
    )

    # 1) ordered_4plus4 from fi_pcie_ipc_ar_comm.rs_workspace
    grp_ws = SimpleNamespace(
        world_size=8,
        unique_name="dcp:fi_ws",
        device_communicator=SimpleNamespace(
            fi_pcie_ipc_ar_comm=SimpleNamespace(
                rs_workspace=SimpleNamespace(ordered_4plus4=True)
            )
        ),
    )
    assert topo_mod._detect_ordered_4plus4(grp_ws, cuda_dev) is True

    # 2) ordered_4plus4 from FlashInfer collective resolver when rs_workspace is None
    fake_ag_rs_topo = types.ModuleType(
        "flashinfer.comm.pcie_ipc_collectives._ag_rs_topology"
    )
    fake_ag_rs_topo.resolve_pcie_ipc_ag_rs_topology = lambda pg, dev: SimpleNamespace(  # type: ignore[attr-defined]
        ordered_4plus4=True
    )
    for mod_name in (
        "flashinfer",
        "flashinfer.comm",
        "flashinfer.comm.pcie_ipc_collectives",
    ):
        monkeypatch.setitem(sys.modules, mod_name, types.ModuleType(mod_name))
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.comm.pcie_ipc_collectives._ag_rs_topology",
        fake_ag_rs_topo,
    )
    grp_probe = SimpleNamespace(
        world_size=8,
        unique_name="dcp:fi_probe",
        device_group=object(),
        device_communicator=None,
    )
    assert topo_mod._detect_ordered_4plus4(grp_probe, cuda_dev) is True

    # 3) Safe fallback to False if resolver raises or world_size != 8
    fake_ag_rs_topo.resolve_pcie_ipc_ag_rs_topology = (  # type: ignore[attr-defined]
        lambda pg, dev: (_ for _ in ()).throw(RuntimeError("no nvml"))
    )
    grp_fail = SimpleNamespace(
        world_size=8,
        unique_name="dcp:fi_fail",
        device_group=object(),
        device_communicator=None,
    )
    assert topo_mod._detect_ordered_4plus4(grp_fail, cuda_dev) is False
    assert (
        topo_mod._detect_ordered_4plus4(
            SimpleNamespace(world_size=4, unique_name="dcp:w4"), cuda_dev
        )
        is False
    )
    rs_mod.close_pcie_v_first_int8_rs_workspaces()


def test_policy_calibration_cache_kill_switch_and_routing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify calibration benchmarks ag_rs_v_first_int8, logs v_first_int8=...us,
    persists & invalidates disk cache on VLLM_DCP_V_FIRST_INT8_RS toggle,
    routes cp_lse_ag_out_rs_v_up_proj while preserving #172 overlap, and
    respects VLLM_DCP_V_FIRST_INT8_RS=0 kill switch."""
    rs_mod.close_pcie_v_first_int8_rs_workspaces()
    monkeypatch.delenv("VLLM_DCP_V_FIRST_INT8_RS", raising=False)
    monkeypatch.delenv("NCCL_P2P_LEVEL", raising=False)
    monkeypatch.setattr(
        dcp, "dbo_comm_handoff", lambda fn, *args, **kwargs: fn(*args, **kwargs)
    )
    monkeypatch.setattr(dcp, "dbo_enabled", lambda _s=None: False)
    monkeypatch.setattr(
        dcp,
        "correct_attn_out",
        lambda out, lses, rank, ctx, is_lse_base_on_e=True: (
            out,
            torch.zeros((out.shape[0], out.shape[1])),
        ),
    )

    world_size, h_local, dim_l, dim_v = 8, 2, 32, 16
    total_h = world_size * h_local
    events: list[tuple[str, int]] = []

    class _FakeInt8Ws:
        max_tokens = 64
        ordered_4plus4 = True
        _closed = False

        def all_gather_lse_into_slot(self, lse_bh):
            events.append(("lse_ag_ipc", lse_bh.shape[0]))

        def reduce_scatter_lse_weighted(
            self, v_hbv, lses, out, *, is_lse_base_on_e=True
        ):
            assert lses is None
            events.append(("v_first_int8", v_hbv.shape[1]))
            out.view(v_hbv.shape[1], h_local, dim_v).fill_(7.0)

        def close(self):
            self._closed = True

    def _fake_reduce_scatter(t: torch.Tensor, dim: int = 1) -> torch.Tensor:
        events.append((f"rs_d{dim}_w{t.shape[-1]}", t.shape[1 if dim == 0 else 0]))
        return t.narrow(dim, 0, t.shape[dim] // world_size).contiguous()

    fake_ws = _FakeInt8Ws()
    group = SimpleNamespace(
        world_size=world_size,
        rank_in_group=0,
        ranks=list(range(world_size)),
        cpu_group=None,
        device_group=object(),
        unique_name="dcp:cal_int8",
        device_communicator=None,
        all_gather=lambda t, dim=0: t.repeat(world_size, *([1] * (t.ndim - 1))),
        reduce_scatter=_fake_reduce_scatter,
    )
    monkeypatch.setitem(
        rs_mod._WORKSPACE_CACHE,
        ("dcp:cal_int8", 0, h_local, dim_v),
        fake_ws,  # type: ignore[arg-type]
    )
    monkeypatch.setattr(dcp, "get_dcp_group", lambda: group)
    monkeypatch.setattr(dcp, "get_direct_dcp_q_gather_workspace", lambda *a, **k: None)
    monkeypatch.setattr(dcp, "get_b12x_pcie_dcp_a2a", lambda *a, **k: None)
    monkeypatch.setattr(
        dcp, "get_pcie_v_first_int8_rs_workspace", lambda *a, **k: fake_ws
    )

    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            dcp_comm_backend="ag_rs", num_ubatches=1, decode_context_parallel_size=8
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=64, max_num_seqs=16),
        num_speculative_tokens=0,
        speculative_config=None,
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=64),
        kernel_config=SimpleNamespace(enable_jit_warmup=False),
        kv_transfer_config=None,
    )
    mgr = dcp.MLADCPManager(
        vllm_config=cfg,  # type: ignore[arg-type]
        device=torch.device("cpu"),
        num_heads=h_local,
        query_head_dim=dim_l,
        output_head_dim=dim_l,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=True,
        use_pcp=False,
        dcp_q_replicate=True,
        v_head_dim=dim_v,
    )
    assert mgr.v_first_int8_rs is fake_ws
    assert mgr.policy.has_v_first_int8 is True
    assert mgr.policy.v_first_int8_max_tokens == 64

    timer_calls = 0

    def _timer(fn, _dev):
        nonlocal timer_calls
        timer_calls += 1
        before = len(events)
        fn()
        tag, batch = events[before:][-1]
        if tag == "v_first_int8":
            return 22.0 if batch >= 8 else 35.0
        if tag == f"rs_d0_w{dim_v}":
            return 48.0
        return 30.0 if batch < 8 else 65.0

    with caplog.at_level(logging.INFO, logger=cal_mod.__name__):
        cal_mod.calibrate_dcp_combine_policy(
            mgr, capture_sizes=[1, 8, 24], cache_dir=tmp_path, timer=_timer
        )

    assert mgr.policy.select_ag_rs_v_up_proj(1) == "ag_rs_latent"
    assert mgr.policy.select_ag_rs_v_up_proj(8) == "ag_rs_v_first_int8"
    assert mgr.policy.select_ag_rs_v_up_proj(24) == "ag_rs_v_first_int8"
    assert (
        mgr.policy.select_ag_rs_v_up_proj(24, allow_b12x=False) == "ag_rs_v_first_int8"
    )
    assert any("v_first_int8=22.0us" in rec.message for rec in caplog.records)

    # Verify runtime routing hits INT8 RS and writes output directly.
    events.clear()
    out = torch.zeros((24, h_local * dim_v), dtype=torch.bfloat16)
    assert mgr.v_up_proj_combine is not None
    mgr.v_up_proj_combine(
        torch.zeros((24, total_h, dim_l), dtype=torch.bfloat16),
        torch.zeros((24, total_h), dtype=torch.float32),
        torch.zeros((total_h, dim_l, dim_v), dtype=torch.bfloat16),
        out,
    )
    assert events == [("lse_ag_ipc", 24), ("v_first_int8", 24)]
    assert (out == 7.0).all()

    # Cache hit when re-calibrating with same env.
    before_hit = timer_calls
    cal_mod.calibrate_dcp_combine_policy(
        mgr, capture_sizes=[1, 8, 24], cache_dir=tmp_path, timer=_timer
    )
    assert timer_calls == before_hit

    # Stale v1 cache (missing v_first_int8_rs_version) is bypassed automatically.
    cache_file = tmp_path / "dcp_combine_policy_0-1-2-3-4-5-6-7.json"
    stored_v2 = json.loads(cache_file.read_text(encoding="utf-8"))
    assert {v["key"]["v_first_int8_rs_version"] for v in stored_v2.values()} == {2}
    v1_key = dict(next(iter(stored_v2.values()))["key"])
    v1_key.pop("v_first_int8_rs_version")
    v1_entry_id = cal_mod.make_cache_entry_id("dcp_combine", v1_key)
    cache_file.write_text(
        json.dumps({v1_entry_id: {"key": v1_key, "policy": {"ag_rs_v_up_proj": []}}}),
        encoding="utf-8",
    )
    before_v1 = timer_calls
    cal_mod.calibrate_dcp_combine_policy(
        mgr, capture_sizes=[1, 8, 24], cache_dir=tmp_path, timer=_timer
    )
    assert timer_calls > before_v1

    # Kill switch immediately demotes select_ag_rs_v_up_proj to ag_rs_v_first
    # AND invalidates disk cache on re-calibration!
    monkeypatch.setenv("VLLM_DCP_V_FIRST_INT8_RS", "0")
    assert mgr.policy.select_ag_rs_v_up_proj(24) == "ag_rs_v_first"
    before_kill = timer_calls
    cal_mod.calibrate_dcp_combine_policy(
        mgr, capture_sizes=[1, 8, 24], cache_dir=tmp_path, timer=_timer
    )
    assert timer_calls > before_kill
    stored = json.loads(cache_file.read_text(encoding="utf-8"))
    v2_entries = [v for v in stored.values() if "v_first_int8_rs_version" in v["key"]]
    assert {v["key"]["v_first_int8_rs"] for v in v2_entries} == {True, False}
    assert {v["key"]["v_first_int8_rs_version"] for v in v2_entries} == {2}
    rs_mod.close_pcie_v_first_int8_rs_workspaces()


def test_int8_rs_preserves_lse_ag_overlap_and_skips_bf16_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_cp_lse_ag_rs_v_first(..., use_int8_rs=True)` preserves #172 side-stream
    `W_UV BMM` overlapped with `LSE all_gather` on main_stream, and replaces
    correct_attn_out + BF16 RS + transpose with `reduce_scatter_lse_weighted`."""
    rs_mod.close_pcie_v_first_int8_rs_workspaces()
    monkeypatch.delenv("VLLM_DCP_V_FIRST_INT8_RS", raising=False)
    monkeypatch.setattr(dcp, "_DCP_LSE_OVERLAP_STATES", {})
    monkeypatch.setattr(dcp, "_should_overlap_lse_ag", lambda _o, _l: True)
    monkeypatch.setattr(
        dcp, "dbo_comm_handoff", lambda fn, *args, **kwargs: fn(*args, **kwargs)
    )
    monkeypatch.setattr(
        dcp,
        "correct_attn_out",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("correct_attn_out must be skipped on INT8 RS path")
        ),
    )

    trace: list[tuple[str, Any]] = []
    streams: list[Any] = []
    cur_stream_holder: list[Any] = []

    class _FakeStream:
        def __init__(self, name: str, handle: int) -> None:
            self.name = name
            self.cuda_stream = handle

        def wait_event(self, ev: Any) -> None:
            trace.append(("wait_event", (self.name, ev.name)))

    class _FakeEvent:
        def __init__(self, idx: int) -> None:
            self.name = f"ev_{idx}"

        def record(self, s: Any) -> None:
            trace.append(("record_event", (self.name, s.name)))

    main_s = _FakeStream("main", 100)
    cur_stream_holder.append(main_s)
    ev_n = 0

    def _mk_stream(device=None):
        s = _FakeStream(f"pool_{len(streams)}", 200 + len(streams))
        streams.append(s)
        return s

    def _mk_event():
        nonlocal ev_n
        e = _FakeEvent(ev_n)
        ev_n += 1
        return e

    @contextmanager
    def _stream_ctx(s):
        prev = cur_stream_holder[0]
        cur_stream_holder[0] = s
        try:
            yield
        finally:
            cur_stream_holder[0] = prev

    monkeypatch.setattr(torch.cuda, "Stream", _mk_stream)
    monkeypatch.setattr(torch.cuda, "Event", _mk_event)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda _d=None: cur_stream_holder[0]
    )
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(torch.cuda, "stream", _stream_ctx)

    orig_bmm = torch.bmm

    def _traced_bmm(a, b, *, out=None):
        trace.append(("bmm", cur_stream_holder[0].name))
        return orig_bmm(a, b, out=out)

    monkeypatch.setattr(torch, "bmm", _traced_bmm)

    seen_lse_rows: list[torch.Tensor] = []

    class _FakeWs:
        max_tokens = 64
        _closed = False

        def all_gather_lse_into_slot(self, lse_bh):
            trace.append(("lse_ag_ipc", cur_stream_holder[0].name))
            assert lse_bh.shape == (8, 8)
            seen_lse_rows.append(lse_bh.clone())

        def reduce_scatter_lse_weighted(self, v_hbv, lses, out, *, is_lse_base_on_e):
            trace.append(("int8_rs", cur_stream_holder[0].name))
            assert v_hbv.is_contiguous()
            assert lses is None

        def close(self):
            self._closed = True

    group = SimpleNamespace(
        world_size=4,
        rank_in_group=0,
        unique_name="dcp:ovl_int8",
        all_gather=lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("group.all_gather must be skipped on INT8 RS path")
        ),
        reduce_scatter=lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("BF16 reduce_scatter must be skipped")
        ),
    )
    monkeypatch.setitem(
        rs_mod._WORKSPACE_CACHE,
        ("dcp:ovl_int8", 0, 2, 16),
        _FakeWs(),  # type: ignore[arg-type]
    )

    out = torch.empty((8, 2 * 16), dtype=torch.bfloat16)
    lse_in = torch.ones((8, 8), dtype=torch.float32)
    seq_lens = torch.tensor([0, 4], dtype=torch.int32)
    qsl = torch.tensor([0, 3, 6], dtype=torch.int32)
    dcp._cp_lse_ag_rs_v_first(
        torch.zeros((8, 8, 32), dtype=torch.bfloat16),
        lse_in,
        torch.zeros((8, 32, 16), dtype=torch.bfloat16),
        out,
        group,  # type: ignore[arg-type]
        seq_lens=seq_lens,
        query_start_loc=qsl,
        use_int8_rs=True,
    )
    assert trace == [
        ("record_event", ("ev_0", "main")),
        ("wait_event", ("pool_0", "ev_0")),
        ("lse_ag_ipc", "main"),
        ("bmm", "pool_0"),
        ("record_event", ("ev_1", "pool_0")),
        ("wait_event", ("main", "ev_1")),
        ("int8_rs", "main"),
    ]
    # Verify mask_dcp_empty_shards_ ran BEFORE all_gather_lse_into_slot:
    # seq 0 (rows 0..2) has seq_len=0 and rows 6..7 are padded past qsl[-1]=6.
    assert len(seen_lse_rows) == 1
    assert torch.isneginf(seen_lse_rows[0][:3]).all()
    assert (seen_lse_rows[0][3:6] == 1.0).all()
    assert torch.isneginf(seen_lse_rows[0][6:]).all()
    rs_mod.close_pcie_v_first_int8_rs_workspaces()


@pytest.mark.parametrize("use_pdl", [False, True])
def test_jit_warmup_compile_keys_match_glm53_runtime(
    monkeypatch: pytest.MonkeyPatch, use_pdl: bool
) -> None:
    """Warmup CompileKeys for all 7 Triton kernels match GLM-5.3 runtime
    (H=64, W=8, H_local=8, V=256, BF16), bind 100% of kernel args, include
    the 8-peer LSE barrier in 4+4 mode, launch 512 CTAs for T=64 scatter,
    and use do_not_specialize on all dynamic strides and max_tokens."""
    monkeypatch.delenv("VLLM_DCP_V_FIRST_INT8_RS", raising=False)
    for mod in (barrier_mod, kernels_mod, lse_mod, reduce_mod):
        monkeypatch.setattr(
            mod.current_platform, "is_arch_support_pdl", lambda: use_pdl
        )
    monkeypatch.setattr(kernels_mod, "_current_dcp_rank", lambda: 3)
    monkeypatch.setattr(lse_mod, "_current_dcp_rank", lambda: 3)

    fake_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=8, tensor_parallel_size=8
        ),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16, hf_config=SimpleNamespace(num_attention_heads=64)
        ),
    )

    lse_ag_keys = set(
        lse_mod._LSE_DIRECT_AG_SCATTER_KERNEL.get_warmup_keys(fake_cfg, head_dim=256)
    )
    expected_lse_ag = lse_mod.LseDirectAllGatherScatterKernel.CompileKey(
        my_rank=3,
        world_size=8,
        total_h=64,
        launch_pdl=use_pdl,
    )
    assert lse_ag_keys == {expected_lse_ag}

    s1_keys = set(
        kernels_mod._FUSED_LSE_INT8_SCATTER_STAGE1_KERNEL.get_warmup_keys(
            fake_cfg, head_dim=256
        )
    )
    expected_s1 = kernels_mod.FusedLseInt8ScatterStage1Kernel.CompileKey(
        dtype=torch.bfloat16,
        my_rank=3,
        world_size=8,
        h_local=8,
        head_dim=256,
        is_base_e=False,
        use_ipc_lse=True,
        launch_pdl=use_pdl,
    )
    assert expected_s1 in s1_keys
    assert (
        kernels_mod.FusedLseInt8ScatterStage1Kernel.CompileKey(
            dtype=torch.bfloat16,
            my_rank=3,
            world_size=8,
            h_local=8,
            head_dim=256,
            is_base_e=True,
            use_ipc_lse=True,
            launch_pdl=use_pdl,
        )
        in s1_keys
    )

    # Verify coalesced multi-head scatter grid drops 4,096 -> 512 CTAs for GLM-5.3!
    scatter_fn: Any = kernels_mod._FUSED_LSE_INT8_SCATTER_STAGE1_KERNEL.__call__
    grid_512, launch_kw = scatter_fn.__wrapped__(
        kernels_mod._FUSED_LSE_INT8_SCATTER_STAGE1_KERNEL,
        torch.empty((64, 64, 256), dtype=torch.bfloat16),
        torch.empty((2 * 8 * 64 * 64,), dtype=torch.float32),
        torch.empty((8,), dtype=torch.int64),
        torch.empty((8,), dtype=torch.int64),
        torch.zeros((1,), dtype=torch.int64),
        torch.zeros((1,), dtype=torch.int64),
        max_tokens=64,
        my_rank=3,
        world_size=8,
        h_local=8,
        head_dim=256,
        is_base_e=False,
        use_ipc_lse=True,
        launch_pdl=use_pdl,
    )
    assert grid_512 == (1, 8, 64)
    assert launch_kw["H_TILE"] == 8
    assert launch_kw["num_warps"] == 8

    b_keys_4p4 = set(
        barrier_mod._PCIE_SUBGROUP_BARRIER_KERNEL.get_warmup_keys(
            fake_cfg, ordered_4plus4=True
        )
    )
    assert b_keys_4p4 == {
        barrier_mod.PcieSubgroupBarrierKernel.CompileKey(
            num_peers=8,
            block_size=8,
            advance_seq=True,
            max_spins=barrier_mod._DEFAULT_MAX_SPINS,
            launch_pdl=use_pdl,
        ),
        barrier_mod.PcieSubgroupBarrierKernel.CompileKey(
            num_peers=4,
            block_size=4,
            advance_seq=True,
            max_spins=barrier_mod._DEFAULT_MAX_SPINS,
            launch_pdl=use_pdl,
        ),
        barrier_mod.PcieSubgroupBarrierKernel.CompileKey(
            num_peers=1,
            block_size=2,
            advance_seq=False,
            max_spins=barrier_mod._DEFAULT_MAX_SPINS,
            launch_pdl=use_pdl,
        ),
    }

    intra_keys = set(
        reduce_mod._FUSED_INT8_INTRA_REDUCE_CROSS_SEND_KERNEL.get_warmup_keys(
            fake_cfg, head_dim=256
        )
    )
    assert intra_keys == {
        reduce_mod.FusedInt8IntraReduceCrossSendKernel.CompileKey(
            h_local=8, head_dim=256, launch_pdl=use_pdl
        )
    }

    final_keys = set(
        reduce_mod._FUSED_INT8_FINAL_ADD_TRANSPOSE_KERNEL.get_warmup_keys(
            fake_cfg, head_dim=256
        )
    )
    assert final_keys == {
        reduce_mod.FusedInt8FinalAddTransposeKernel.CompileKey(
            output_dtype=torch.bfloat16,
            world_size=8,
            h_local=8,
            head_dim=256,
            launch_pdl=use_pdl,
        )
    }

    # Verify do_not_specialize covers dynamic strides and max_tokens!
    assert set(lse_mod._lse_direct_ag_scatter_kernel.do_not_specialize) >= {
        "lse_stride_b",
        "max_tokens",
    }
    assert set(kernels_mod._fused_lse_int8_scatter_kernel.do_not_specialize) >= {
        "v_stride_h",
        "v_stride_b",
        "lse_stride_w",
        "lse_stride_b",
        "lse_stride_h",
        "max_tokens",
    }
    assert "max_tokens" in (
        reduce_mod.FusedInt8IntraReduceCrossSendKernel.kernel.do_not_specialize
    )
    assert set(reduce_mod._fused_int8_reduce_transpose_kernel.do_not_specialize) >= {
        "out_stride_b",
        "out_stride_h",
        "max_tokens",
    }

    expected_s1_ext = kernels_mod.FusedLseInt8ScatterStage1Kernel.CompileKey(
        dtype=torch.bfloat16,
        my_rank=3,
        world_size=8,
        h_local=8,
        head_dim=256,
        is_base_e=False,
        use_ipc_lse=False,
        launch_pdl=use_pdl,
    )
    # Verify compile() binds 100% of kernel.arg_names on every kernel.
    for obj, key in (
        (lse_mod._LSE_DIRECT_AG_SCATTER_KERNEL, expected_lse_ag),
        (kernels_mod._FUSED_LSE_INT8_SCATTER_STAGE1_KERNEL, expected_s1),
        (kernels_mod._FUSED_LSE_INT8_SCATTER_STAGE1_KERNEL, expected_s1_ext),
        (kernels_mod._FUSED_LSE_INT8_DIRECT_SCATTER_KERNEL, expected_s1),
        (barrier_mod._PCIE_SUBGROUP_BARRIER_KERNEL, next(iter(b_keys_4p4))),
        (reduce_mod._FUSED_INT8_INTRA_REDUCE_CROSS_SEND_KERNEL, next(iter(intra_keys))),
        (reduce_mod._FUSED_INT8_FINAL_ADD_TRANSPOSE_KERNEL, next(iter(final_keys))),
        (reduce_mod._FUSED_INT8_DIRECT_REDUCE_TRANSPOSE_KERNEL, next(iter(final_keys))),
    ):
        captured: dict[str, Any] = {}
        kern: Any = obj.kernel
        orig_warmup = kern.warmup

        def _capture_warmup(grid: Any, _cap: dict[str, Any] = captured, **kw: Any):
            del grid
            _cap.update(kw)

        kern.warmup = _capture_warmup
        try:
            obj.compile(key)
        finally:
            kern.warmup = orig_warmup
        assert set(kern.arg_names) == set(captured.keys()) - {"num_warps"}

    # Kill switch emits zero warmup keys across all kernels.
    monkeypatch.setenv("VLLM_DCP_V_FIRST_INT8_RS", "0")
    assert (
        lse_mod._LSE_DIRECT_AG_SCATTER_KERNEL.get_warmup_keys(fake_cfg, head_dim=256)
        == []
    )
    assert (
        kernels_mod._FUSED_LSE_INT8_SCATTER_STAGE1_KERNEL.get_warmup_keys(
            fake_cfg, head_dim=256
        )
        == []
    )
    assert barrier_mod._PCIE_SUBGROUP_BARRIER_KERNEL.get_warmup_keys(fake_cfg) == []
    assert (
        reduce_mod._FUSED_INT8_FINAL_ADD_TRANSPOSE_KERNEL.get_warmup_keys(
            fake_cfg, head_dim=256
        )
        == []
    )


def test_cuda_communicator_destroy_closes_v_first_int8_rs_workspaces() -> None:
    """`CudaCommunicator.destroy()` closes and evicts INT8 RS workspaces."""
    from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator

    rs_mod.close_pcie_v_first_int8_rs_workspaces()
    fake_ws = Mock()
    rs_mod._WORKSPACE_CACHE[("dcp:destroy_int8", 0, 8, 256)] = fake_ws
    topo_mod._TOPOLOGY_CACHE["dcp:destroy_int8"] = True
    topo_mod._ORDERED_4PLUS4_CACHE["dcp:destroy_int8"] = True

    comm = object.__new__(CudaCommunicator)
    comm.unique_name = "dcp:destroy_int8"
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
    comm.destroy()

    fake_ws.close.assert_called_once()
    assert ("dcp:destroy_int8", 0, 8, 256) not in rs_mod._WORKSPACE_CACHE
    assert "dcp:destroy_int8" not in topo_mod._TOPOLOGY_CACHE
    assert "dcp:destroy_int8" not in topo_mod._ORDERED_4PLUS4_CACHE


def test_policy_curve_validation_accepts_ag_rs_v_first_int8() -> None:
    """`DCPCombinePolicy.apply_calibrated` accepts `ag_rs_v_first_int8` in both
    primary and no-b12x curves."""
    grp = SimpleNamespace(world_size=8)
    policy = DCPCombinePolicy(
        group=grp,
        total_heads=64,
        head_dim_l=512,
        v_head_dim=256,
        query_head_dim=576,
        output_dtype=torch.bfloat16,
        query_dtype=torch.bfloat16,
        use_a2a=False,
        has_v_first_int8=True,
        v_first_int8_max_tokens=256,
    )
    ok = policy.apply_calibrated(
        {
            "ag_rs_v_up_proj": [[1, "b12x_latent"], [24, "ag_rs_v_first_int8"]],
            "ag_rs_v_up_proj_no_b12x": [
                [1, "ag_rs_latent"],
                [24, "ag_rs_v_first_int8"],
            ],
        }
    )
    assert ok
    assert policy.select_ag_rs_v_up_proj(24, allow_b12x=False) == "ag_rs_v_first_int8"
    # Exceeding max_tokens cleanly demotes to ag_rs_v_first.
    assert policy.select_ag_rs_v_up_proj(300, allow_b12x=False) == "ag_rs_v_first"
    assert isinstance(policy.ag_rs_v_up_proj, StrategyCurve)


@pytest.mark.parametrize("ordered_4plus4", [True, False])
def test_mla_dcp_manager_registers_v_first_int8_rs_warmup(
    monkeypatch: pytest.MonkeyPatch, ordered_4plus4: bool
) -> None:
    """`MLADCPManager.__init__` pre-initializes INT8 RS workspace and registers
    JIT warmup for the exact active kernel set (4+4 vs direct)."""
    monkeypatch.delenv("VLLM_DCP_V_FIRST_INT8_RS", raising=False)
    world_size = 8 if ordered_4plus4 else 4
    group = SimpleNamespace(
        world_size=world_size,
        rank_in_group=2,
        unique_name=f"dcp:wu_{ordered_4plus4}",
        device_group=object(),
        cpu_group=object(),
    )
    fake_ws = SimpleNamespace(
        max_tokens=256, ordered_4plus4=ordered_4plus4, _closed=False
    )
    monkeypatch.setattr(dcp, "get_dcp_group", lambda: group)
    monkeypatch.setattr(dcp, "get_direct_dcp_q_gather_workspace", lambda *a, **k: None)
    monkeypatch.setattr(dcp, "get_b12x_pcie_dcp_a2a", lambda *a, **k: None)
    monkeypatch.setattr(
        dcp, "get_pcie_v_first_int8_rs_workspace", lambda *a, **k: fake_ws
    )

    registered: list[str] = []
    for name, k_obj in (
        ("lse_ag", lse_mod._LSE_DIRECT_AG_SCATTER_KERNEL),
        ("s1", kernels_mod._FUSED_LSE_INT8_SCATTER_STAGE1_KERNEL),
        ("direct_s", kernels_mod._FUSED_LSE_INT8_DIRECT_SCATTER_KERNEL),
        ("barrier", barrier_mod._PCIE_SUBGROUP_BARRIER_KERNEL),
        ("intra", reduce_mod._FUSED_INT8_INTRA_REDUCE_CROSS_SEND_KERNEL),
        ("final", reduce_mod._FUSED_INT8_FINAL_ADD_TRANSPOSE_KERNEL),
        ("direct_r", reduce_mod._FUSED_INT8_DIRECT_REDUCE_TRANSPOSE_KERNEL),
    ):
        monkeypatch.setattr(
            k_obj, "register_warmup", lambda *a, _n=name, **kw: registered.append(_n)
        )
    monkeypatch.setattr(
        dcp._CORRECT_ATTN_CP_OUT_KERNEL, "register_warmup", lambda *a, **kw: None
    )

    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            dcp_comm_backend="ag_rs",
            num_ubatches=1,
            decode_context_parallel_size=world_size,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=256, max_num_seqs=16),
        num_speculative_tokens=0,
        speculative_config=None,
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=256),
        kernel_config=SimpleNamespace(enable_jit_warmup=True),
        kv_transfer_config=None,
    )
    mgr = dcp.MLADCPManager(
        vllm_config=cfg,  # type: ignore[arg-type]
        device=torch.device("cpu"),
        num_heads=8,
        query_head_dim=576,
        output_head_dim=512,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=False,
        use_pcp=False,
        dcp_q_replicate=True,
        v_head_dim=256,
    )
    assert mgr.v_first_int8_rs is fake_ws
    if ordered_4plus4:
        assert registered == ["lse_ag", "s1", "barrier", "intra", "final"]
    else:
        assert registered == ["lse_ag", "direct_s", "barrier", "direct_r"]


def test_sm120_offline_triton_compile_all_kernels() -> None:
    """Compile all 7 Triton kernels offline to SM120 PTX, verifying zero compile
    errors across shapes/modes, PDL emission, and vectorized INT8 PCIe stores."""
    from vllm.triton_utils import HAS_TRITON, triton

    if not HAS_TRITON:
        pytest.skip("requires Triton")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    target = GPUTarget("cuda", 120, 32)
    div16 = [["tt.divisibility", 16]]

    # 1) 1-shot LSE AllGather scatter across power-of-2 (GLM-5.3) & non-pow2 (W=3)
    for w, total_h, pdl in ((8, 64, True), (3, 9, False)):
        src = ASTSource(
            fn=lse_mod._lse_direct_ag_scatter_kernel,
            signature={
                "lse_ptr": "*fp32",
                "peer_lse_data_ptrs": "*i64",
                "lse_write_seq": "*i64",
                "lse_stride_b": "i32",
                "max_tokens": "i32",
            },
            attrs={(0,): div16, (1,): div16, (2,): div16},
            constexprs={
                "MY_RANK": 1,
                "WORLD_SIZE": w,
                "TOTAL_H": total_h,
                "H_POW2": lse_mod._next_power_of_2(total_h),
                "launch_pdl": pdl,
            },
        )
        compiled = triton.compile(
            src,
            target=target,
            options={"num_warps": lse_mod._lse_ag_num_warps(total_h)},
        )
        ptx = compiled.asm["ptx"]
        if pdl:
            assert "griddepcontrol.wait" in ptx
            assert "griddepcontrol.launch_dependents" in ptx

    # 2) Coalesced multi-head Stage-1 & Direct scatter across H_LOCAL & USE_IPC_LSE
    for h_local, w, hier, use_ipc, base_e, pdl in (
        (8, 8, True, True, False, True),
        (8, 8, True, False, True, False),
        (1, 8, True, True, False, True),
        (3, 3, False, True, True, True),
        (12, 8, True, True, False, True),
    ):
        h_tile = kernels_mod._scatter_h_tile(h_local)
        src = ASTSource(
            fn=kernels_mod._fused_lse_int8_scatter_kernel,
            signature={
                "v_ptr": "*bf16",
                "lses_ptr": "*fp32",
                "peer_data_ptrs": "*i64",
                "peer_scale_ptrs": "*i64",
                "write_seq": "*i64",
                "lse_write_seq": "*i64",
                "v_stride_h": "i32",
                "v_stride_b": "i32",
                "lse_stride_w": "i32",
                "lse_stride_b": "i32",
                "lse_stride_h": "i32",
                "max_tokens": "i32",
            },
            attrs={(i,): div16 for i in range(6)},
            constexprs={
                "MY_RANK": 1,
                "WORLD_SIZE": w,
                "W_POW2": lse_mod._next_power_of_2(w),
                "H_LOCAL": h_local,
                "H_TILE": h_tile,
                "HEAD_DIM": 256,
                "IS_BASE_E": base_e,
                "HIERARCHICAL": hier,
                "USE_IPC_LSE": use_ipc,
                "launch_pdl": pdl,
            },
        )
        compiled = triton.compile(
            src, target=target, options={"num_warps": 8 if h_tile >= 4 else 4}
        )
        ptx = compiled.asm["ptx"]
        assert "st.global.b8" not in ptx
        if pdl:
            assert "griddepcontrol.wait" in ptx
            assert "griddepcontrol.launch_dependents" in ptx

    # 3) Barrier (8, 4, 1 peers) + Stage-2 + Stage-3 (4+4 and Direct)
    for num_peers, adv in ((8, True), (4, True), (1, False)):
        src_b = ASTSource(
            fn=barrier_mod.PcieSubgroupBarrierKernel.kernel,
            signature={
                "peer_flag_ptrs": "*i64",
                "local_flags": "*i64",
                "write_seq": "*i64",
            },
            attrs={(i,): div16 for i in range(3)},
            constexprs={
                "NUM_PEERS": num_peers,
                "BLOCK_SIZE": barrier_mod._barrier_block_size(num_peers),
                "ADVANCE_SEQ": adv,
                "MAX_SPINS": barrier_mod._DEFAULT_MAX_SPINS,
                "launch_pdl": True,
            },
        )
        triton.compile(src_b, target=target, options={"num_warps": 1})

    src_s2 = ASTSource(
        fn=reduce_mod.FusedInt8IntraReduceCrossSendKernel.kernel,
        signature={
            "local_s1_data": "*i8",
            "local_s1_scale": "*fp32",
            "local_partial_fp32": "*fp32",
            "partner_s2_data_ptr": "*i64",
            "partner_s2_scale_ptr": "*i64",
            "write_seq": "*i64",
            "max_tokens": "i32",
        },
        attrs={(i,): div16 for i in range(6)},
        constexprs={"H_LOCAL": 8, "HEAD_DIM": 256, "launch_pdl": True},
    )
    ptx_s2 = triton.compile(src_s2, target=target, options={"num_warps": 4}).asm["ptx"]
    assert "st.global.b8" not in ptx_s2

    for hier in (True, False):
        src_s3 = ASTSource(
            fn=reduce_mod._fused_int8_reduce_transpose_kernel,
            signature={
                "local_partial_fp32": "*fp32",
                "local_data": "*i8",
                "local_scale": "*fp32",
                "out_ptr": "*bf16",
                "write_seq": "*i64",
                "out_stride_b": "i32",
                "out_stride_h": "i32",
                "max_tokens": "i32",
            },
            attrs={(i,): div16 for i in range(5)},
            constexprs={
                "WORLD_SIZE": 8,
                "H_LOCAL": 8,
                "HEAD_DIM": 256,
                "HIERARCHICAL": hier,
                "launch_pdl": True,
            },
        )
        triton.compile(src_s3, target=target, options={"num_warps": 4})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("ordered_4plus4", [True, False])
@pytest.mark.parametrize("is_base_e", [True, False])
def test_cuda_triton_kernels_end_to_end_parity(
    ordered_4plus4: bool, is_base_e: bool
) -> None:
    """Compile and execute all 7 real Triton kernels on CUDA over simulated
    in-process multi-rank buffers (including 2 ping-pong double-buffered steps
    of 1-shot LSE AG + coalesced multi-head scatter) and verify FP32 parity."""
    dev = torch.device("cuda")
    world_size = 8 if ordered_4plus4 else 4
    num_tokens, h_local, head_dim, max_tokens = 12, 8, 256, 32
    total_h = world_size * h_local
    dtype = torch.bfloat16

    v_cpu, lses_cpu = _make_challenging_inputs(
        world_size, num_tokens, h_local, head_dim, dtype
    )
    refs = _exact_fp32_reference(v_cpu, lses_cpu, is_base_e)
    v_gpu = [t.to(dev) for t in v_cpu]
    lses_gpu = lses_cpu.to(dev)

    lse_bufs = [
        torch.full(
            (2 * world_size * max_tokens * total_h,),
            float("nan"),
            dtype=torch.float32,
            device=dev,
        )
        for _ in range(world_size)
    ]
    peer_lse_data_ptrs = torch.tensor(
        [t.data_ptr() for t in lse_bufs], dtype=torch.int64, device=dev
    )
    s1_rows = (16 if ordered_4plus4 else 2 * world_size) * h_local * max_tokens
    s1_data = [
        torch.zeros(s1_rows * head_dim, dtype=torch.int8, device=dev)
        for _ in range(world_size)
    ]
    s1_scale = [
        torch.zeros(s1_rows, dtype=torch.float32, device=dev) for _ in range(world_size)
    ]
    peer_s1_data_ptrs = torch.tensor(
        [t.data_ptr() for t in s1_data], dtype=torch.int64, device=dev
    )
    peer_s1_scale_ptrs = torch.tensor(
        [t.data_ptr() for t in s1_scale], dtype=torch.int64, device=dev
    )
    write_seq = torch.zeros((1,), dtype=torch.int64, device=dev)
    lse_write_seq = torch.zeros((1,), dtype=torch.int64, device=dev)
    self_flag = torch.zeros((1,), dtype=torch.int64, device=dev)
    self_flag_ptr = torch.tensor([self_flag.data_ptr()], dtype=torch.int64, device=dev)
    lse_self_flag = torch.zeros((1,), dtype=torch.int64, device=dev)
    lse_self_flag_ptr = torch.tensor(
        [lse_self_flag.data_ptr()], dtype=torch.int64, device=dev
    )

    scatter_k = (
        kernels_mod._FUSED_LSE_INT8_SCATTER_STAGE1_KERNEL
        if ordered_4plus4
        else kernels_mod._FUSED_LSE_INT8_DIRECT_SCATTER_KERNEL
    )
    for step in range(2):
        # 1) Real 1-shot posted LSE AllGather into double-buffered IPC slot.
        for r in range(world_size):
            lse_mod._LSE_DIRECT_AG_SCATTER_KERNEL(
                lses_gpu[r].contiguous(),
                peer_lse_data_ptrs,
                lse_write_seq,
                max_tokens=max_tokens,
                my_rank=r,
                world_size=world_size,
                total_h=total_h,
            )
        barrier_mod.pcie_subgroup_barrier(
            lse_self_flag_ptr, lse_self_flag, lse_write_seq, 1, advance_seq=True
        )
        assert int(lse_write_seq.item()) == step + 1

        # 2) Coalesced multi-head Stage-1 / Direct scatter reading IPC LSE slot.
        for r in range(world_size):
            scatter_k(
                v_gpu[r],
                lse_bufs[r],
                peer_s1_data_ptrs,
                peer_s1_scale_ptrs,
                write_seq,
                lse_write_seq,
                max_tokens=max_tokens,
                my_rank=r,
                world_size=world_size,
                h_local=h_local,
                head_dim=head_dim,
                is_base_e=is_base_e,
                use_ipc_lse=True,
            )
        barrier_mod.pcie_subgroup_barrier(
            self_flag_ptr, self_flag, write_seq, 1, advance_seq=True
        )
        assert int(write_seq.item()) == step + 1

        if ordered_4plus4:
            s2_rows = 2 * h_local * max_tokens
            s2_data = [
                torch.zeros(s2_rows * head_dim, dtype=torch.int8, device=dev)
                for _ in range(8)
            ]
            s2_scale = [
                torch.zeros(s2_rows, dtype=torch.float32, device=dev) for _ in range(8)
            ]
            partials = [
                torch.empty(
                    (max_tokens, h_local, head_dim), dtype=torch.float32, device=dev
                )
                for _ in range(8)
            ]
            for r in range(8):
                partner = r ^ 4
                reduce_mod._FUSED_INT8_INTRA_REDUCE_CROSS_SEND_KERNEL(
                    s1_data[r],
                    s1_scale[r],
                    partials[r],
                    torch.tensor(
                        [s2_data[partner].data_ptr()], dtype=torch.int64, device=dev
                    ),
                    torch.tensor(
                        [s2_scale[partner].data_ptr()], dtype=torch.int64, device=dev
                    ),
                    write_seq,
                    num_tokens=num_tokens,
                    max_tokens=max_tokens,
                    h_local=h_local,
                    head_dim=head_dim,
                )
            barrier_mod.pcie_subgroup_barrier(
                self_flag_ptr, self_flag, write_seq, 1, advance_seq=False
            )
            assert int(write_seq.item()) == step + 1
            for r in range(8):
                out = torch.empty(
                    (num_tokens, h_local, head_dim), dtype=dtype, device=dev
                )
                reduce_mod._FUSED_INT8_FINAL_ADD_TRANSPOSE_KERNEL(
                    partials[r],
                    s2_data[r],
                    s2_scale[r],
                    out,
                    write_seq,
                    max_tokens=max_tokens,
                    world_size=8,
                    h_local=h_local,
                    head_dim=head_dim,
                )
                diff = (out.float().cpu() - refs[r]).abs()
                row_scale = refs[r].abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
                assert (diff <= 0.025 * row_scale + 1e-3).all()
        else:
            for r in range(world_size):
                out = torch.empty(
                    (num_tokens, h_local, head_dim), dtype=dtype, device=dev
                )
                reduce_mod._FUSED_INT8_DIRECT_REDUCE_TRANSPOSE_KERNEL(
                    s1_scale[r],
                    s1_data[r],
                    s1_scale[r],
                    out,
                    write_seq,
                    max_tokens=max_tokens,
                    world_size=world_size,
                    h_local=h_local,
                    head_dim=head_dim,
                )
                diff = (out.float().cpu() - refs[r]).abs()
                row_scale = refs[r].abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
                assert (diff <= 0.02 * row_scale + 1e-3).all()
