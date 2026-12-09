# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for persistent CUDA PCIe IPC LSE-weighted INT8 DCP ReduceScatter."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import socket
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import vllm.v1.attention.ops.dcp as dcp
import vllm.v1.attention.ops.dcp_comm_calibration as cal_mod
import vllm.v1.attention.ops.dcp_v_first_int8_rs as rs_mod
from vllm.v1.attention.ops.dcp_combine_policy import DCPCombinePolicy, StrategyCurve


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ref_lse_weighted_sum(
    v_all: list[torch.Tensor],
    lse_all: list[torch.Tensor],
    *,
    is_base_e: bool,
) -> torch.Tensor:
    """FP64 reference for LSE-weighted combine across ranks.

    v_all: list[W] of [total_h, B, V]
    lse_all: list[W] of [B, total_h]
    returns: [B, total_h, V] in float32
    """
    lses = torch.stack([x.double() for x in lse_all], dim=0)  # [W, B, total_h]
    clean = torch.where(
        torch.isnan(lses) | (lses == float("inf")),
        torch.full_like(lses, float("-inf")),
        lses,
    )
    row_max = clean.max(dim=0, keepdim=True).values
    valid = (clean > float("-inf")) & (row_max > float("-inf"))
    diff = torch.where(valid, clean - row_max, torch.zeros_like(clean))
    exps = torch.where(
        valid,
        torch.exp(diff) if is_base_e else torch.exp2(diff),
        torch.zeros_like(clean),
    )
    denom = exps.sum(dim=0, keepdim=True)
    factors = torch.where(denom > 0.0, exps / denom, torch.zeros_like(exps))
    vs = torch.stack([v.double().permute(1, 0, 2) for v in v_all], dim=0)  # [W,B,H,V]
    return (vs * factors.unsqueeze(-1)).sum(dim=0).float()


def test_topology_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify PCIe topology gating accepts PCIe CUDA groups and rejects NVLink/CPU."""
    rs_mod.close_pcie_v_first_int8_rs_workspaces()
    cuda_dev = torch.device("cuda:0")
    monkeypatch.setattr(rs_mod.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out, _v, group=None: out.__setitem__(slice(None), list(range(len(out)))),
    )
    monkeypatch.setattr(
        rs_mod.current_platform,
        "visible_device_id_to_physical_device_id",
        lambda i: i,
    )
    monkeypatch.setattr(
        rs_mod, "in_the_same_node_as", lambda g, source_rank=0: [True] * 8
    )
    monkeypatch.setattr(
        rs_mod.current_platform, "is_fully_connected", lambda ids: False
    )

    for w in (2, 4, 8):
        grp = SimpleNamespace(world_size=w, cpu_group=object(), unique_name=f"dcp:t{w}")
        assert rs_mod.is_pcie_v_first_int8_rs_topology(grp, cuda_dev)

    # Fast-path via existing PCIe IPC communicator on device_communicator.
    grp_fast = SimpleNamespace(
        world_size=8,
        cpu_group=object(),
        unique_name="dcp:fast",
        device_communicator=SimpleNamespace(
            fi_pcie_ipc_ar_comm=SimpleNamespace(disabled=False)
        ),
    )
    assert rs_mod.is_pcie_v_first_int8_rs_topology(grp_fast, cuda_dev)

    # Rejects NVLink, CPU, and W=1.
    monkeypatch.setattr(rs_mod.current_platform, "is_fully_connected", lambda ids: True)
    assert not rs_mod.is_pcie_v_first_int8_rs_topology(
        SimpleNamespace(world_size=8, cpu_group=object(), unique_name="dcp:nvl"),
        cuda_dev,
    )
    assert not rs_mod.is_pcie_v_first_int8_rs_topology(
        SimpleNamespace(world_size=8, cpu_group=object(), unique_name="dcp:cpu"),
        torch.device("cpu"),
    )
    assert not rs_mod.is_pcie_v_first_int8_rs_topology(
        SimpleNamespace(world_size=1, cpu_group=object(), unique_name="dcp:w1"),
        cuda_dev,
    )
    rs_mod.close_pcie_v_first_int8_rs_workspaces()


def test_workspace_delegates_to_flashinfer_and_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify FlashInfer workspace delegation, validation, caching, and teardown."""
    rs_mod.close_pcie_v_first_int8_rs_workspaces()
    monkeypatch.delenv("VLLM_DCP_V_FIRST_INT8_RS", raising=False)
    monkeypatch.setattr(rs_mod, "is_pcie_v_first_int8_rs_topology", lambda g, d: True)
    monkeypatch.setattr(
        torch.accelerator, "device_index", lambda _d: contextlib.nullcontext()
    )

    calls: list[tuple[str, Any]] = []

    class _FakeFiWs:
        def __init__(
            self,
            pg: Any,
            max_tokens: int,
            heads_per_rank: int,
            head_dim: int,
            **kwargs: Any,
        ) -> None:
            self.pg = pg
            self.max_tokens = max_tokens
            self.heads_per_rank = heads_per_rank
            self.head_dim = head_dim
            self.topology_mode = 2
            self.ordered_4plus4 = True
            self.ordered_2plus2plus2plus2 = True
            self.destroyed = 0
            calls.append(("init", (pg, max_tokens, heads_per_rank, head_dim, kwargs)))

        def all_gather_lse_into_slot(self, lse_bh: torch.Tensor) -> None:
            calls.append(("lse_ag", tuple(lse_bh.shape)))

        def reduce_scatter_lse_weighted(
            self,
            v_hbv: torch.Tensor,
            lses: torch.Tensor | None,
            out: torch.Tensor | None,
            *,
            is_lse_base_on_e: bool = True,
            out_fp8: torch.Tensor | None = None,
            out_fp8_scale: torch.Tensor | None = None,
            out_orig_dtype: torch.dtype | None = None,
        ) -> None:
            calls.append(
                (
                    "rs",
                    (
                        tuple(v_hbv.shape),
                        lses is None,
                        out is not None,
                        out_fp8 is not None,
                        out_fp8_scale is not None,
                        is_lse_base_on_e,
                        out_orig_dtype,
                    ),
                )
            )

        def destroy(self) -> None:
            self.destroyed += 1
            calls.append(("destroy", self.destroyed))

    monkeypatch.setattr(rs_mod, "_FI_DCP_V_FIRST_WS_CLS", _FakeFiWs)

    cpu_pg = object()
    group = SimpleNamespace(
        world_size=8,
        rank_in_group=3,
        cpu_group=cpu_pg,
        device_group=object(),
        unique_name="dcp:fi_unit",
    )
    dev = torch.device("cuda:0")

    # Non-multiple-of-128 head_dim returns None cleanly.
    assert rs_mod.get_pcie_v_first_int8_rs_workspace(group, dev, 64, 8, 64) is None

    ws = rs_mod.get_pcie_v_first_int8_rs_workspace(group, dev, 1024, 8, 256)
    assert ws is not None
    assert ws.max_tokens == rs_mod.MAX_PCIE_V_FIRST_INT8_RS_TOKENS
    assert ws.ordered_4plus4 is True
    assert ws.ordered_2plus2plus2plus2 is True
    assert ws.topology_mode == 2
    assert calls[0][0] == "init"
    assert calls[0][1][0] is cpu_pg

    # Cache hit returns identical workspace.
    assert rs_mod.get_pcie_v_first_int8_rs_workspace(group, dev, 1024, 8, 256) is ws
    assert rs_mod.lookup_pcie_v_first_int8_rs_workspace(group, 8, 256) is ws

    # Forward LSE AG and RS (both BF16 and fused FP8).
    lse_bh = torch.zeros((4, 64), dtype=torch.float32)
    v_hbv = torch.zeros((64, 4, 256), dtype=torch.bfloat16)
    out_bf16 = torch.empty((4, 8 * 256), dtype=torch.bfloat16)
    ws.all_gather_lse_into_slot(lse_bh)
    ws.reduce_scatter_lse_weighted(v_hbv, None, out_bf16, is_lse_base_on_e=False)

    out_fp8 = torch.empty((4, 8 * 256), dtype=torch.float8_e4m3fn)
    out_scale = torch.empty((4, 1), dtype=torch.float32)
    ws.reduce_scatter_lse_weighted(
        v_hbv,
        None,
        None,
        is_lse_base_on_e=True,
        out_fp8=out_fp8,
        out_fp8_scale=out_scale,
        out_orig_dtype=torch.bfloat16,
    )
    assert calls[1] == ("lse_ag", (4, 64))
    assert calls[2] == ("rs", ((64, 4, 256), True, True, False, False, False, None))
    assert calls[3] == (
        "rs",
        ((64, 4, 256), True, False, True, True, True, torch.bfloat16),
    )

    # Zero-token calls are no-ops.
    n_before = len(calls)
    ws.all_gather_lse_into_slot(torch.empty((0, 64), dtype=torch.float32))
    ws.reduce_scatter_lse_weighted(
        torch.empty((64, 0, 256), dtype=torch.bfloat16), None, out_bf16[:0]
    )
    assert len(calls) == n_before

    # Double close is idempotent and lookup returns None after close.
    ws.close()
    ws.close()
    assert calls[-1] == ("destroy", 1)
    assert rs_mod.lookup_pcie_v_first_int8_rs_workspace(group, 8, 256) is None
    with pytest.raises(RuntimeError, match="closed"):
        ws.all_gather_lse_into_slot(lse_bh)

    # Graceful None when FlashInfer build lacks the persistent CUDA workspace.
    rs_mod.close_pcie_v_first_int8_rs_workspaces()
    monkeypatch.setattr(rs_mod, "_FI_DCP_V_FIRST_WS_CLS", None)
    assert rs_mod.get_pcie_v_first_int8_rs_workspace(group, dev, 64, 8, 256) is None
    rs_mod.close_pcie_v_first_int8_rs_workspaces()


def test_policy_calibration_cache_kill_switch_and_routing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify calibration benchmarks ag_rs_v_first_int8, persists v3 disk cache,
    invalidates stale v2 cache, routes runtime calls, and honors kill switch."""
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

    world_size, h_local, dim_l, dim_v = 8, 2, 256, 128
    total_h = world_size * h_local
    events: list[tuple[str, int]] = []

    class _FakeInt8Ws:
        max_tokens = 64
        ordered_4plus4 = True
        topology_mode = 2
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
    assert any("v_first_int8=22.0us" in rec.message for rec in caplog.records)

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

    # Cache hit on identical config.
    before_hit = timer_calls
    cal_mod.calibrate_dcp_combine_policy(
        mgr, capture_sizes=[1, 8, 24], cache_dir=tmp_path, timer=_timer
    )
    assert timer_calls == before_hit

    # Stale v2 (old Triton) cache is invalidated by v_first_int8_rs_version=3.
    cache_file = tmp_path / "dcp_combine_policy_0-1-2-3-4-5-6-7.json"
    stored_v3 = json.loads(cache_file.read_text(encoding="utf-8"))
    assert {v["key"]["v_first_int8_rs_version"] for v in stored_v3.values()} == {3}
    v2_key = dict(next(iter(stored_v3.values()))["key"])
    v2_key["v_first_int8_rs_version"] = 2
    v2_entry_id = cal_mod.make_cache_entry_id("dcp_combine", v2_key)
    cache_file.write_text(
        json.dumps({v2_entry_id: {"key": v2_key, "policy": {"ag_rs_v_up_proj": []}}}),
        encoding="utf-8",
    )
    before_v2 = timer_calls
    cal_mod.calibrate_dcp_combine_policy(
        mgr, capture_sizes=[1, 8, 24], cache_dir=tmp_path, timer=_timer
    )
    assert timer_calls > before_v2

    # Kill switch demotes to ag_rs_v_first and invalidates cache.
    monkeypatch.setenv("VLLM_DCP_V_FIRST_INT8_RS", "0")
    assert mgr.policy.select_ag_rs_v_up_proj(24) == "ag_rs_v_first"
    before_kill = timer_calls
    cal_mod.calibrate_dcp_combine_policy(
        mgr, capture_sizes=[1, 8, 24], cache_dir=tmp_path, timer=_timer
    )
    assert timer_calls > before_kill
    rs_mod.close_pcie_v_first_int8_rs_workspaces()


def test_int8_rs_preserves_lse_ag_overlap_and_fp8_forwarding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify #172 side-stream W_UV BMM overlap + 1-shot LSE AG + fused FP8 RS."""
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
    cur_stream = [main_s]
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

    @contextlib.contextmanager
    def _stream_ctx(s: Any):
        prev = cur_stream[0]
        cur_stream[0] = s
        try:
            yield
        finally:
            cur_stream[0] = prev

    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: cur_stream[0])
    monkeypatch.setattr(torch.cuda, "Stream", _mk_stream)
    monkeypatch.setattr(torch.cuda, "Event", _mk_event)
    monkeypatch.setattr(torch.cuda, "stream", _stream_ctx)

    def _fake_mla_bmm(
        a: torch.Tensor, b: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        trace.append(("mla_bmm", cur_stream[0].name))
        return out if out is not None else torch.bmm(a, b)

    monkeypatch.setattr(
        "vllm.model_executor.layers.attention.b12x_mla_bmm.mla_bmm", _fake_mla_bmm
    )

    class _FakeWs:
        max_tokens = 64
        _closed = False

        def close(self) -> None:
            self._closed = True

        def all_gather_lse_into_slot(self, lse_bh):
            trace.append(("lse_ag", cur_stream[0].name))

        def reduce_scatter_lse_weighted(
            self,
            v_hbv,
            lses,
            out,
            *,
            is_lse_base_on_e=True,
            out_fp8=None,
            out_fp8_scale=None,
            out_orig_dtype=None,
        ):
            trace.append(
                (
                    "int8_rs",
                    (
                        cur_stream[0].name,
                        lses is None,
                        out is None,
                        out_fp8 is not None,
                        out_fp8_scale is not None,
                        out_orig_dtype,
                    ),
                )
            )

    world_size, h_local, dim_l, dim_v = 8, 2, 16, 128
    group = SimpleNamespace(
        world_size=world_size,
        rank_in_group=0,
        unique_name="dcp:overlap_test",
    )
    monkeypatch.setitem(
        rs_mod._WORKSPACE_CACHE,
        ("dcp:overlap_test", 0, h_local, dim_v),
        _FakeWs(),  # type: ignore[arg-type]
    )

    fp8_buf = torch.empty((4, h_local * dim_v), dtype=torch.float8_e4m3fn)
    scale_buf = torch.empty((4, 1), dtype=torch.float32)
    ret = dcp._cp_lse_ag_rs_v_first(
        torch.zeros((4, world_size * h_local, dim_l), dtype=torch.bfloat16),
        torch.zeros((4, world_size * h_local), dtype=torch.float32),
        torch.zeros((world_size * h_local, dim_l, dim_v), dtype=torch.bfloat16),
        None,
        group,  # type: ignore[arg-type]
        use_int8_rs=True,
        out_fp8=(fp8_buf, scale_buf),
    )
    assert ret is None
    assert trace == [
        ("record_event", ("ev_0", "main")),
        ("wait_event", ("pool_0", "ev_0")),
        ("lse_ag", "main"),
        ("mla_bmm", "pool_0"),
        ("record_event", ("ev_1", "pool_0")),
        ("wait_event", ("main", "ev_1")),
        ("int8_rs", ("main", True, True, True, True, torch.bfloat16)),
    ]
    rs_mod.close_pcie_v_first_int8_rs_workspaces()


def test_cuda_communicator_destroy_closes_v_first_int8_rs_workspaces() -> None:
    """`CudaCommunicator.destroy()` closes and evicts INT8 RS workspaces."""
    from vllm.distributed.device_communicators.collectives.selector import (
        CollectiveSelector,
    )
    from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator

    rs_mod.close_pcie_v_first_int8_rs_workspaces()
    fake_ws = Mock()
    rs_mod._WORKSPACE_CACHE[("dcp:destroy_int8", 0, 8, 256)] = fake_ws
    rs_mod._TOPOLOGY_CACHE["dcp:destroy_int8"] = True

    comm = object.__new__(CudaCommunicator)
    comm.unique_name = "dcp:destroy_int8"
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
    assert ("dcp:destroy_int8", 0, 8, 256) not in rs_mod._WORKSPACE_CACHE
    assert "dcp:destroy_int8" not in rs_mod._TOPOLOGY_CACHE


def test_policy_curve_validation_accepts_ag_rs_v_first_int8() -> None:
    """`DCPCombinePolicy.apply_calibrated` accepts `ag_rs_v_first_int8`."""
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
    assert policy.select_ag_rs_v_up_proj(300, allow_b12x=False) == "ag_rs_v_first"
    assert isinstance(policy.ag_rs_v_up_proj, StrategyCurve)


# ── Multi-GPU persistent CUDA end-to-end tests ───────────────────────────────


def _multi_gpu_worker(rank: int, world_size: int, port: int, err_q: Any) -> None:
    try:
        from flashinfer.comm import DcpVFirstInt8RSTopologyMode

        from vllm import _custom_ops as ops

        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        torch.accelerator.set_device_index(rank)
        dev = torch.device("cuda", rank)
        dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
        group = SimpleNamespace(
            world_size=world_size,
            rank_in_group=rank,
            cpu_group=dist.group.WORLD,
            device_group=dist.group.WORLD,
            unique_name=f"dcp:gpu_test_{world_size}",
        )

        modes = (
            [
                DcpVFirstInt8RSTopologyMode.DIRECT,
                DcpVFirstInt8RSTopologyMode.ORDERED_4PLUS4,
                DcpVFirstInt8RSTopologyMode.ORDERED_2PLUS2PLUS2PLUS2,
            ]
            if world_size == 8
            else [DcpVFirstInt8RSTopologyMode.DIRECT]
        )

        for mode in modes:
            for h_local, head_dim in ((8, 256), (16, 128)):
                total_h = world_size * h_local
                ws = rs_mod.PcieVFirstInt8RSWorkspace(
                    group, dev, 192, h_local, head_dim, topology_mode=mode
                )
                try:
                    for dtype, is_base_e, num_tokens in (
                        (torch.bfloat16, True, 1),
                        (torch.bfloat16, False, 96),
                        (torch.float16, True, 17),
                    ):
                        g_gen = torch.Generator(device="cpu").manual_seed(
                            100 + int(mode) * 17 + num_tokens
                        )
                        v_all = [
                            (
                                torch.randn(
                                    total_h, num_tokens, head_dim, generator=g_gen
                                )
                                * 0.5
                            ).to(dtype=dtype, device=dev)
                            for _ in range(world_size)
                        ]
                        lse_all = [
                            torch.randn(num_tokens, total_h, generator=g_gen).to(
                                dtype=torch.float32, device=dev
                            )
                            * 2.0
                            for _ in range(world_size)
                        ]
                        if num_tokens >= 2:
                            # Inject empty shard (-inf) and outlier values.
                            lse_all[0][0, :] = float("-inf")
                            for r_idx in range(world_size):
                                v_all[r_idx][:, 1, :4] *= 15.0

                        ref = _ref_lse_weighted_sum(
                            [x.cpu() for x in v_all],
                            [x.cpu() for x in lse_all],
                            is_base_e=is_base_e,
                        )
                        ref_slice = ref[:, rank * h_local : (rank + 1) * h_local, :].to(
                            dev
                        )

                        out = torch.empty(
                            (num_tokens, h_local * head_dim), dtype=dtype, device=dev
                        )
                        ws.all_gather_lse_into_slot(lse_all[rank])
                        ws.reduce_scatter_lse_weighted(
                            v_all[rank], None, out, is_lse_base_on_e=is_base_e
                        )
                        torch.accelerator.synchronize(dev)

                        got = out.view(num_tokens, h_local, head_dim).float()
                        cos = torch.nn.functional.cosine_similarity(
                            got.reshape(-1), ref_slice.reshape(-1), dim=0
                        ).item()
                        assert cos > 0.999, f"mode={mode} cos={cos:.6f}"
                        max_err = (got - ref_slice).abs().max().item()
                        ref_max = ref_slice.abs().max().item() + 1e-6
                        assert max_err / ref_max < 0.03, (
                            f"mode={mode} rel_err={max_err / ref_max:.4f}"
                        )

                        # Bit-exact fused FP8 vs BF16/FP16 + scaled_fp8_quant.
                        ref_fp8, ref_scale = ops.scaled_fp8_quant(
                            out, None, use_per_token_if_dynamic=True
                        )
                        out_fp8 = torch.empty(
                            (num_tokens, h_local * head_dim),
                            dtype=torch.float8_e4m3fn,
                            device=dev,
                        )
                        out_scale = torch.empty(
                            (num_tokens, 1), dtype=torch.float32, device=dev
                        )
                        ws.all_gather_lse_into_slot(lse_all[rank])
                        ws.reduce_scatter_lse_weighted(
                            v_all[rank],
                            None,
                            None,
                            is_lse_base_on_e=is_base_e,
                            out_fp8=out_fp8,
                            out_fp8_scale=out_scale,
                            out_orig_dtype=dtype,
                        )
                        torch.accelerator.synchronize(dev)
                        torch.testing.assert_close(
                            out_scale, ref_scale, rtol=0.0, atol=0.0
                        )
                        assert torch.equal(
                            out_fp8.view(torch.uint8), ref_fp8.view(torch.uint8)
                        )

                    # CUDA-Graph capture + replay (both BF16 and fused FP8).
                    num_tokens = 32
                    v_static = torch.randn(
                        total_h, num_tokens, head_dim, dtype=torch.bfloat16, device=dev
                    )
                    lse_static = torch.randn(
                        num_tokens, total_h, dtype=torch.float32, device=dev
                    )
                    out_static = torch.empty(
                        (num_tokens, h_local * head_dim),
                        dtype=torch.bfloat16,
                        device=dev,
                    )
                    fp8_static = torch.empty(
                        (num_tokens, h_local * head_dim),
                        dtype=torch.float8_e4m3fn,
                        device=dev,
                    )
                    scale_static = torch.empty(
                        (num_tokens, 1), dtype=torch.float32, device=dev
                    )
                    # Warmup before capture.
                    ws.all_gather_lse_into_slot(lse_static)
                    ws.reduce_scatter_lse_weighted(v_static, None, out_static)
                    ws.all_gather_lse_into_slot(lse_static)
                    ws.reduce_scatter_lse_weighted(
                        v_static,
                        None,
                        None,
                        out_fp8=fp8_static,
                        out_fp8_scale=scale_static,
                        out_orig_dtype=torch.bfloat16,
                    )
                    torch.accelerator.synchronize(dev)
                    dist.barrier()

                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        ws.all_gather_lse_into_slot(lse_static)
                        ws.reduce_scatter_lse_weighted(v_static, None, out_static)
                        ws.all_gather_lse_into_slot(lse_static)
                        ws.reduce_scatter_lse_weighted(
                            v_static,
                            None,
                            None,
                            out_fp8=fp8_static,
                            out_fp8_scale=scale_static,
                            out_orig_dtype=torch.bfloat16,
                        )
                    for step in range(20):
                        v_static.fill_(float(rank + 1) * 0.1 * (step + 1))
                        lse_static.fill_(0.5)
                        graph.replay()
                    torch.accelerator.synchronize(dev)
                    dist.barrier()
                    ref_fp8, ref_scale = ops.scaled_fp8_quant(
                        out_static, None, use_per_token_if_dynamic=True
                    )
                    torch.testing.assert_close(
                        scale_static, ref_scale, rtol=0.0, atol=0.0
                    )
                    assert torch.equal(
                        fp8_static.view(torch.uint8), ref_fp8.view(torch.uint8)
                    )
                finally:
                    ws.close()
        dist.destroy_process_group()
    except Exception as exc:  # noqa: BLE001
        import traceback

        err_q.put((rank, f"{exc}\n{traceback.format_exc()}"))


@pytest.mark.skipif(
    not torch.accelerator.is_available()
    or torch.accelerator.device_count() < 2
    or rs_mod._FI_DCP_V_FIRST_WS_CLS is None,
    reason="Requires >=2 CUDA GPUs and FlashInfer PcieIpcDcpVFirstInt8RSWorkspace",
)
def test_multi_gpu_persistent_cuda_accuracy_fp8_and_cudagraph() -> None:
    """Multi-GPU accuracy, bit-exact FP8, and CUDA-Graph replay across all modes."""
    world_size = 8 if torch.accelerator.device_count() >= 8 else 2
    port = _free_port()
    ctx = mp.get_context("spawn")
    err_q = ctx.Queue()
    procs = [
        ctx.Process(target=_multi_gpu_worker, args=(rank, world_size, port, err_q))
        for rank in range(world_size)
    ]
    import time as _time

    for p in procs:
        p.start()
    t_end = _time.monotonic() + 180.0
    while any(p.is_alive() for p in procs):
        if not err_q.empty() or _time.monotonic() > t_end:
            for p in procs:
                if p.is_alive():
                    p.terminate()
            break
        _time.sleep(0.1)
    for p in procs:
        p.join(timeout=5)
    errors = []
    while not err_q.empty():
        errors.append(err_q.get())
    for p in procs:
        if p.exitcode not in (0, None) and not errors:
            errors.append((-1, f"worker pid={p.pid} exited with code {p.exitcode}"))
    assert not errors, f"multi-GPU worker failures: {errors}"
