# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the MLA DCP combine policy, its calibration, and DCP widths."""

from __future__ import annotations

import functools
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from vllm.distributed.device_communicators import (
    flashinfer_pcie_ipc_all_reduce as pcie_ipc,
)
from vllm.distributed.device_communicators.pcie_ipc_envelope import EnvelopeDecision
from vllm.platforms import current_platform as dcp_platform
from vllm.v1.attention.ops import dcp
from vllm.v1.attention.ops.dcp_comm_calibration import (
    calibrate_dcp_combine_policy,
    warmup_dcp_combine_policy,
)


def test_dcp_a2a_policy_calibration_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Calibrated a2a `DCPCombinePolicy` picks v_first or latent_first per batch,
    persists to disk, and re-calibrates when the PCIe IPC caps change."""
    monkeypatch.delenv("NCCL_P2P_LEVEL", raising=False)
    h_local, dim_l, dim_v = 2, 32, 16
    calls: list[tuple[int, int]] = []

    def _fake_a2a(po, lse, cp_group, *, is_lse_base_on_e=True, out=None, **_kw):
        calls.append((po.shape[0], po.shape[2]))
        if out is not None:
            return out
        return po[:, : po.shape[1] // cp_group.world_size, :].clone()

    group = SimpleNamespace(
        world_size=4,
        rank_in_group=0,
        ranks=[0, 1, 2, 3],
        cpu_group=None,
        device_group=object(),
        device_communicator=SimpleNamespace(
            fi_pcie_ipc_ar_comm=SimpleNamespace(
                disabled=False, rs_workspace=object(), rs_max_rows={32: 64}
            ),
            fi_pcie_ipc_ag_comm=None,
        ),
    )
    monkeypatch.setattr(dcp, "get_dcp_group", lambda: group)
    monkeypatch.setattr(dcp, "get_direct_dcp_a2a_workspace", lambda *a, **k: None)
    monkeypatch.setattr(dcp, "get_direct_dcp_q_gather_workspace", lambda *a, **k: None)
    monkeypatch.setattr(dcp, "dcp_a2a_lse_reduce", _fake_a2a)

    def _make_mgr() -> dcp.MLADCPManager:
        return dcp.MLADCPManager(
            vllm_config=_make_manager_vllm_config(dcp_comm_backend="a2a"),  # type: ignore[arg-type]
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

    # Synthetic timing: latent_first wins up to 16 tokens, v_first above.
    timer_count = 0

    def _timer(fn, _dev):
        nonlocal timer_count
        timer_count += 1
        before = len(calls)
        fn()
        batch, dim = calls[before]
        if dim == dim_v:
            return 30.0 if batch <= 16 else 15.0
        return 20.0 if batch <= 16 else 40.0

    capture_sizes = [1, 8, 16, 24, 32, 48, 64]
    mgr = _make_mgr()
    assert not mgr.policy.calibrated
    calibrate_dcp_combine_policy(
        mgr, capture_sizes=capture_sizes, cache_dir=tmp_path, timer=_timer
    )
    assert mgr.policy.calibrated
    assert timer_count > 0
    assert mgr.policy.select_a2a_v_up_proj(16) == "latent_first"
    assert mgr.policy.select_a2a_v_up_proj(24) == "v_first"
    assert mgr.policy.select_a2a_v_up_proj(64) == "v_first"

    # Second calibration hits the disk cache with zero timer calls.
    before_hit = timer_count
    mgr2 = _make_mgr()
    calibrate_dcp_combine_policy(
        mgr2, capture_sizes=capture_sizes, cache_dir=tmp_path, timer=_timer
    )
    assert timer_count == before_hit
    assert mgr2.policy.select_a2a_v_up_proj(16) == "latent_first"
    assert mgr2.policy.select_a2a_v_up_proj(24) == "v_first"

    # Changing fi_pcie_ipc_rs_caps invalidates the cache and re-runs calibration.
    group.device_communicator.fi_pcie_ipc_ar_comm.rs_max_rows = {32: 128}
    calibrate_dcp_combine_policy(
        mgr2, capture_sizes=capture_sizes, cache_dir=tmp_path, timer=_timer
    )
    assert timer_count > before_hit


def test_dcp_calibration_cudagraph_stream_nesting_v2_schema_and_logs(
    monkeypatch: pytest.MonkeyPatch, tmp_path, caplog: pytest.LogCaptureFixture
) -> None:
    """CUDA-graph calibration enters `torch.cuda.stream` outside `comm.capture()`,
    probes 20 & 40 directly, invalidates schema v1 caches, persists timings_us,
    and emits rank-0 per-bucket timing logs."""
    import json
    import logging

    from vllm.v1.attention.ops import dcp_comm_calibration as cal_mod

    assert cal_mod.DCP_POLICY_CACHE_SCHEMA_VERSION == 2
    assert 20 in cal_mod._DCP_PROBE_TOKENS
    assert 40 in cal_mod._DCP_PROBE_TOKENS

    monkeypatch.delenv("NCCL_P2P_LEVEL", raising=False)
    monkeypatch.delenv("NCCL_NET_DISABLE_INTRA", raising=False)
    h_local, dim_l, dim_v = 2, 32, 16
    order: list[str] = []
    calls: list[tuple[int, int]] = []

    @contextmanager
    def _rec_ctx(tag: str):
        order.append(f"enter:{tag}")
        try:
            yield
        finally:
            order.append(f"exit:{tag}")

    def _fake_a2a(po, lse, cp_group, *, is_lse_base_on_e=True, out=None, **_kw):
        calls.append((po.shape[0], po.shape[2]))
        if out is not None:
            return out
        return po[:, : po.shape[1] // cp_group.world_size, :].clone()

    group = SimpleNamespace(
        world_size=4,
        rank_in_group=0,
        ranks=[0, 1, 2, 3],
        cpu_group=None,
        device_group=object(),
        device_communicator=SimpleNamespace(
            fi_pcie_ipc_ar_comm=SimpleNamespace(
                disabled=False,
                rs_workspace=object(),
                rs_max_rows={32: 64},
                capture=lambda: _rec_ctx("ar_capture"),
            ),
            fi_pcie_ipc_ag_comm=SimpleNamespace(
                disabled=False,
                workspace=object(),
                max_rows={128: 64},
                capture=lambda: _rec_ctx("ag_capture"),
            ),
        ),
    )
    monkeypatch.setattr(dcp, "get_dcp_group", lambda: group)
    monkeypatch.setattr(dcp, "get_direct_dcp_a2a_workspace", lambda *a, **k: None)
    monkeypatch.setattr(dcp, "get_direct_dcp_q_gather_workspace", lambda *a, **k: None)
    monkeypatch.setattr(dcp, "dcp_a2a_lse_reduce", _fake_a2a)

    mgr = dcp.MLADCPManager(
        vllm_config=_make_manager_vllm_config(dcp_comm_backend="a2a"),  # type: ignore[arg-type]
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

    # Simulate a CUDA device while allocating tensors on CPU.
    fake_cuda = SimpleNamespace(type="cuda")
    mgr.device = fake_cuda  # type: ignore[assignment]
    orig_zeros = torch.zeros
    orig_empty = torch.empty

    def _cpu_zeros(*args, **kwargs):
        if kwargs.get("device") is fake_cuda:
            kwargs["device"] = torch.device("cpu")
        return orig_zeros(*args, **kwargs)

    def _cpu_empty(*args, **kwargs):
        if kwargs.get("device") is fake_cuda:
            kwargs["device"] = torch.device("cpu")
        return orig_empty(*args, **kwargs)

    fake_curr_stream = SimpleNamespace(name="curr")

    class _FakeStream:
        def __init__(self, device=None):
            self.device = device

        def wait_stream(self, other):
            assert other is fake_curr_stream
            order.append("wait_stream")

    fake_stream_holder: list[_FakeStream] = []

    def _make_stream(device=None):
        s = _FakeStream(device=device)
        fake_stream_holder.append(s)
        return s

    cg_calls: list[tuple[Any, Any]] = []

    def _fake_cg_timer(fn, _dev, *, capture_stream=None, graph_pool=None):
        cg_calls.append((capture_stream, graph_pool))
        before = len(calls)
        fn()
        batch, dim = calls[before]
        # Under CUDA Graph replay, v_first beats latent_first starting at T=20.
        if dim == dim_v:
            return 35.0 if batch <= 16 else 30.0
        return 25.0 if batch <= 16 else 50.0

    monkeypatch.setattr(torch, "zeros", _cpu_zeros)
    monkeypatch.setattr(torch, "empty", _cpu_empty)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _d: "Fake-6000D")
    monkeypatch.setattr(torch.cuda, "Stream", _make_stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: fake_curr_stream)
    monkeypatch.setattr(
        torch.cuda,
        "stream",
        lambda s: _rec_ctx(f"cuda_stream:{s is fake_stream_holder[0]}"),
    )
    monkeypatch.setattr(
        torch.cuda,
        "graph_pool_handle",
        lambda: (_ for _ in ()).throw(
            AssertionError("shared graph_pool_handle must not be reused across graphs")
        ),
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda _d=None: None)
    monkeypatch.setattr(
        torch.accelerator, "empty_cache", lambda: order.append("empty_cache")
    )
    monkeypatch.setattr(cal_mod, "time_cuda_op_cudagraph", _fake_cg_timer)

    # Plant a stale schema-v1 cache entry and verify schema-v2 ignores it.
    cache_file = tmp_path / "dcp_combine_policy_0-1-2-3.json"
    cache_file.write_text(
        json.dumps({"dcp_combine:stale": {"key": {"schema_version": 1}, "policy": {}}}),
        encoding="utf-8",
    )

    with caplog.at_level(logging.INFO, logger=cal_mod.__name__):
        calibrate_dcp_combine_policy(mgr, capture_sizes=[1, 16, 48], cache_dir=tmp_path)

    # Exact LIFO nesting: cuda_stream wraps comm.capture() so workspaces rebind cleanly,
    # followed by empty_cache() once temporary calibration graphs are released.
    assert order == [
        "wait_stream",
        "enter:cuda_stream:True",
        "enter:ar_capture",
        "enter:ag_capture",
        "exit:ag_capture",
        "exit:ar_capture",
        "exit:cuda_stream:True",
        "empty_cache",
    ]
    assert len(cg_calls) > 0
    assert all(s is fake_stream_holder[0] and p is None for s, p in cg_calls)
    assert mgr.policy.select_a2a_v_up_proj(16) == "latent_first"
    assert mgr.policy.select_a2a_v_up_proj(20) == "v_first"
    assert mgr.policy.select_a2a_v_up_proj(40) == "v_first"

    saved = json.loads(cache_file.read_text(encoding="utf-8"))
    v2_entries = [
        v for v in saved.values() if v.get("key", {}).get("schema_version") == 2
    ]
    assert len(v2_entries) == 1
    entry = v2_entries[0]
    assert 20 in entry["key"]["probe_tokens"]
    assert 40 in entry["key"]["probe_tokens"]
    assert entry["timings_us"]["a2a_v_up_proj"]["20"]["winner"] == "v_first"
    assert entry["timings_us"]["a2a_v_up_proj"]["40"]["winner"] == "v_first"
    assert any(
        "cudagraph=True" in rec.message
        and "20: {v_first=30.0us, latent=50.0us -> v_first}" in rec.message
        and "40: {v_first=30.0us, latent=50.0us -> v_first}" in rec.message
        for rec in caplog.records
    )


def test_warmup_dcp_combine_policy_deduplicates_layers_and_calibrates_a2a(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """`warmup_dcp_combine_policy` calibrates once per unique geometry and
    propagates the calibrated policy to all matching layers (including a2a)."""
    group = SimpleNamespace(
        world_size=4,
        rank_in_group=0,
        ranks=[0, 1, 2, 3],
        cpu_group=None,
        device_group=object(),
        device_communicator=None,
    )
    monkeypatch.setattr(dcp, "get_dcp_group", lambda: group)
    monkeypatch.setattr(dcp, "get_direct_dcp_a2a_workspace", lambda *a, **k: None)
    monkeypatch.setattr(dcp, "get_direct_dcp_q_gather_workspace", lambda *a, **k: None)

    seen_a2a_dims: list[tuple[int, int]] = []

    def _fake_a2a(po, lse, cp_group, *, is_lse_base_on_e=True, out=None, **_kw):
        seen_a2a_dims.append((po.shape[0], po.shape[2]))
        if out is not None:
            return out
        return po[:, : po.shape[1] // cp_group.world_size, :].clone()

    monkeypatch.setattr(dcp, "dcp_a2a_lse_reduce", _fake_a2a)

    def _make_layer():
        mgr = dcp.MLADCPManager(
            vllm_config=_make_manager_vllm_config(dcp_comm_backend="a2a"),  # type: ignore[arg-type]
            device=torch.device("cpu"),
            num_heads=2,
            query_head_dim=32,
            output_head_dim=32,
            query_dtype=torch.bfloat16,
            output_dtype=torch.bfloat16,
            padded_num_heads=None,
            is_lse_base_on_e=True,
            use_pcp=False,
            dcp_q_replicate=True,
            v_head_dim=16,
        )

        class _Layer(torch.nn.Module):
            dcp_manager = mgr

        return _Layer()

    layer0, layer1 = _make_layer(), _make_layer()
    # Mark device type check bypassed via monkeypatch on calibration helper.
    cal_calls = 0

    def _timer(fn, _dev):
        before = len(seen_a2a_dims)
        fn()
        batch, dim = seen_a2a_dims[before]
        # latent_first wins for B <= 8, v_first wins for B > 8.
        if dim == 16:
            return 30.0 if batch <= 8 else 15.0
        return 20.0 if batch <= 8 else 40.0

    from vllm.v1.attention.ops import dcp_comm_calibration as cal_mod

    orig_cal = cal_mod.calibrate_dcp_combine_policy

    def _wrapped_cal(mgr, **kwargs):
        nonlocal cal_calls
        cal_calls += 1
        return orig_cal(mgr, cache_dir=tmp_path, timer=_timer, **kwargs)

    monkeypatch.setattr(cal_mod, "calibrate_dcp_combine_policy", _wrapped_cal)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(dcp_platform, "is_cuda", lambda: True)
    # Pretend device.type == "cuda" only for discovery filter, keep CPU tensors.
    layer0.dcp_manager.device = SimpleNamespace(type="cuda")  # type: ignore[assignment]
    layer1.dcp_manager.device = SimpleNamespace(type="cuda")  # type: ignore[assignment]

    def _cal_on_cpu(mgr, **kw):
        mgr.device = torch.device("cpu")
        return _wrapped_cal(mgr, **kw)

    monkeypatch.setattr(cal_mod, "calibrate_dcp_combine_policy", _cal_on_cpu)

    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                cudagraph_capture_sizes=[1, 4, 8, 16, 32]
            )
        ),
        model_runner=SimpleNamespace(
            model=torch.nn.Sequential(layer0, layer1), speculator=None
        ),
    )
    warmup_dcp_combine_policy(worker)  # type: ignore[arg-type]

    assert cal_calls == 1
    for mgr in (layer0.dcp_manager, layer1.dcp_manager):
        assert mgr.policy.calibrated
        assert mgr.policy.select_a2a_v_up_proj(4) == "latent_first"
        assert mgr.policy.select_a2a_v_up_proj(8) == "latent_first"
        assert mgr.policy.select_a2a_v_up_proj(16) == "v_first"
        assert mgr.policy.select_a2a_v_up_proj(32) == "v_first"


def _make_manager_vllm_config(
    *,
    dcp_comm_backend: str = "ag_rs",
    enable_jit_warmup: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            num_ubatches=1,
            dcp_comm_backend=dcp_comm_backend,
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=128,
            max_num_seqs=16,
        ),
        num_speculative_tokens=3,
        speculative_config=None,
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=128),
        kernel_config=SimpleNamespace(enable_jit_warmup=enable_jit_warmup),
    )


def test_mla_dcp_manager_widths_v_up_proj_and_jit_warmup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    group = SimpleNamespace(world_size=8, rank_in_group=0, device_group=object())
    monkeypatch.setattr(dcp, "get_dcp_group", lambda: group)
    monkeypatch.setattr(dcp, "get_direct_dcp_a2a_workspace", lambda *a, **k: None)
    monkeypatch.setattr(dcp, "get_direct_dcp_q_gather_workspace", lambda *a, **k: None)
    warmup_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        dcp._CORRECT_ATTN_CP_OUT_KERNEL,
        "register_warmup",
        lambda cfg, **kwargs: warmup_calls.append(kwargs),
    )

    # ag_rs + dcp_q_replicate=True + v_head_dim=256 < output_head_dim=512
    mgr_qrep = dcp.MLADCPManager(
        vllm_config=_make_manager_vllm_config(
            dcp_comm_backend="ag_rs", enable_jit_warmup=True
        ),  # type: ignore[arg-type]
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
    # Query gather width (8 * 576 = 4608) is omitted; LSE width (64, fp32) stays.
    assert mgr_qrep.dcp_all_gather_widths == ((64, torch.float32),)
    # ag_rs reduce-scatters the L=512 latent (4096) and up-projects afterwards.
    assert mgr_qrep.dcp_reduce_scatter_widths == ((4096, torch.bfloat16),)
    assert mgr_qrep.v_up_proj_combine is None
    assert [c["head_dim"] for c in warmup_calls] == [512]

    # ag_rs + dcp_q_replicate=False keeps query width in AG widths.
    mgr_no_qrep = dcp.MLADCPManager(
        vllm_config=_make_manager_vllm_config(dcp_comm_backend="ag_rs"),  # type: ignore[arg-type]
        device=torch.device("cpu"),
        num_heads=8,
        query_head_dim=576,
        output_head_dim=512,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=False,
        use_pcp=False,
        dcp_q_replicate=False,
        v_head_dim=256,
    )
    assert mgr_no_qrep.dcp_all_gather_widths == (
        (4608, torch.bfloat16),
        (64, torch.float32),
    )
    assert mgr_no_qrep.v_up_proj_combine is None

    # a2a keeps dcp_a2a_v_up_proj_lse_reduce untouched and omits AG/RS widths.
    mgr_a2a = dcp.MLADCPManager(
        vllm_config=_make_manager_vllm_config(dcp_comm_backend="a2a"),  # type: ignore[arg-type]
        device=torch.device("cpu"),
        num_heads=8,
        query_head_dim=576,
        output_head_dim=512,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=True,
        use_pcp=False,
        dcp_q_replicate=True,
        v_head_dim=256,
    )
    assert isinstance(mgr_a2a.v_up_proj_combine, functools.partial)
    assert mgr_a2a.v_up_proj_combine.func is dcp.dcp_a2a_v_up_proj_lse_reduce
    assert mgr_a2a.dcp_all_gather_widths == ()
    assert mgr_a2a.dcp_reduce_scatter_widths == ()


def test_pcie_ipc_reduce_scatter_multi_width_2048_and_4096(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    group = SimpleNamespace(world_size=8, rank_in_group=0, device_group=object())
    monkeypatch.setattr(dcp, "get_dcp_group", lambda: group)
    monkeypatch.setattr(dcp, "get_direct_dcp_q_gather_workspace", lambda *a, **k: None)

    mgr = dcp.MLADCPManager(
        vllm_config=_make_manager_vllm_config(dcp_comm_backend="ag_rs"),  # type: ignore[arg-type]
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

    class _FakeLayer(torch.nn.Module):
        dcp_manager = mgr

    discovered_rs = pcie_ipc.dcp_reduce_scatter_widths([_FakeLayer()], torch.bfloat16)
    discovered_ag = pcie_ipc.all_gather_widths(
        [_FakeLayer()], torch.bfloat16, include_dcp=True
    )
    assert discovered_rs == {4096}
    # LSE width (64 * fp32 = 128 * bf16); query width 4608 omitted.
    assert discovered_ag == {128}

    rs_ws = Mock()
    rs_ws.supports.return_value = True
    rs_factory = Mock(return_value=rs_ws)
    monkeypatch.setattr(pcie_ipc, "_pcie_ipc_ag_rs_available", True)
    monkeypatch.setattr(
        pcie_ipc,
        "flashinfer_comm",
        SimpleNamespace(
            PcieIpcAllReduceWorkspace=Mock(return_value=Mock()),
            PcieIpcReduceScatterWorkspace=rs_factory,
            PcieIpcAllGatherWorkspace=Mock(return_value=Mock()),
        ),
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())

    ar = pcie_ipc.FlashInferPcieIpcAllReduce.__new__(
        pcie_ipc.FlashInferPcieIpcAllReduce
    )
    ar.__dict__.update(
        disabled=False,
        group=object(),
        tune_group=object(),
        device=torch.device("cuda:0"),
        world_size=8,
        rank=0,
        workspace=None,
        ag_rs_requested=True,
        ag_workspace=None,
        rs_workspace=None,
        hidden_dim=0,
        widths=frozenset(),
        ar_envelope={},
        ar_max_rows={},
        sp_ag_envelope=None,
        sp_ag_max_rows=0,
        rs_widths=frozenset(),
        rs_envelope={},
        rs_max_rows={},
        dtype=None,
    )
    ar.setup(
        hidden_dim=6144,
        dtype=torch.bfloat16,
        capture_sizes=[8, 16, 64, 80, 128, 256, 512],
        tune_cache=tmp_path / "pcie_ipc_allreduce_tp8.json",
        # A second layer geometry adds the 2048-wide reduce-scatter.
        rs_widths=discovered_rs | {2048},
    )
    # Without pynccl calibration, pure 2 MiB VRAM safety cap sizes each width.
    assert ar.rs_max_rows == {2048: 512, 4096: 256, 6144: 64}
    assert rs_factory.call_args.kwargs["max_numel"] == 512 * 2048
    rs_ws.tune.assert_called_once()
    assert rs_ws.tune.call_args.args[0] == [2048, 4096, 6144]

    # Calibrated per-width envelopes govern runtime admission.
    ar.rs_envelope = {
        2048: EnvelopeDecision.from_points([(1, True), (128, True), (160, False)]),
        4096: EnvelopeDecision.from_points([(1, True), (64, True), (80, False)]),
        6144: EnvelopeDecision.from_points([(1, True), (42, True), (64, False)]),
    }
    ar.rs_max_rows = {w: dec.max_winning_rows for w, dec in ar.rs_envelope.items()}

    def _fake_cuda_2d(rows: int, cols: int) -> SimpleNamespace:
        return SimpleNamespace(
            is_cuda=True,
            is_contiguous=lambda: True,
            dim=lambda: 2,
            shape=(rows, cols),
            dtype=torch.bfloat16,
            device=torch.device("cuda:0"),
            numel=lambda: rows * cols,
            element_size=lambda: 2,
            data_ptr=lambda: 256,
        )

    assert ar.should_use_reduce_scatter(_fake_cuda_2d(8 * 80, 2048))
    assert ar.should_use_reduce_scatter(_fake_cuda_2d(8 * 128, 2048))
    assert not ar.should_use_reduce_scatter(_fake_cuda_2d(8 * 129, 2048))
    assert ar.should_use_reduce_scatter(_fake_cuda_2d(8 * 64, 4096))
    assert not ar.should_use_reduce_scatter(_fake_cuda_2d(8 * 80, 4096))


def test_flashattn_mla_sparse_accepts_packed_q_tensor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FlashAttnMLASparseImpl._forward_mqa_kernel splits a single packed q tensor."""
    pytest.importorskip("vllm.vllm_flash_attn", exc_type=ImportError)
    from vllm.v1.attention.backends.mla import flashattn_mla_sparse as fa_sparse

    t, h, kv_lora_rank, qk_rope_dim, block_size = 3, 4, 8, 4, 2
    impl = fa_sparse.FlashAttnMLASparseImpl.__new__(fa_sparse.FlashAttnMLASparseImpl)
    impl.kv_lora_rank = kv_lora_rank
    impl.qk_rope_head_dim = qk_rope_dim
    impl.scale = 0.5
    impl.cu_seqlens_q_buffer = torch.arange(t + 2, dtype=torch.int32)

    recorded: dict[str, torch.Tensor] = {}

    def _fake_fa_varlen(**kwargs):
        recorded["q"] = kwargs["q"]
        recorded["q_v"] = kwargs["q_v"]
        return torch.zeros((t, h, kv_lora_rank), dtype=kwargs["q"].dtype)

    monkeypatch.setattr(fa_sparse, "flash_attn_varlen_func", _fake_fa_varlen)

    packed_q = torch.randn((t, h, kv_lora_rank + qk_rope_dim), dtype=torch.bfloat16)
    kv_cache = torch.zeros(
        (2, block_size, kv_lora_rank + qk_rope_dim), dtype=torch.bfloat16
    )
    topk = torch.zeros((t, 2), dtype=torch.int32)
    valid = torch.full((t,), 2, dtype=torch.int32)

    out, lse = impl._forward_mqa_kernel(
        packed_q,
        kv_cache,
        topk,
        valid,
        layer=SimpleNamespace(),  # type: ignore[arg-type]
        block_size=block_size,
        is_decode=True,
    )
    assert out.shape == (t, h, kv_lora_rank)
    assert lse is None
    assert torch.equal(recorded["q_v"], packed_q[..., :kv_lora_rank])
    assert torch.equal(recorded["q"], packed_q[..., kv_lora_rank:])


def test_mla_attention_prepare_mqa_query_dcp_zero_copy_cat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MLAAttention._prepare_mqa_query pre-concatenates BF16 DCP queries in place
    without calling torch.cat."""
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention

    b, n, p, lora, rope = 3, 2, 4, 8, 2
    gen = torch.Generator().manual_seed(77)
    q_nope = torch.randn((b, n, p), generator=gen, dtype=torch.bfloat16)
    q_pe = torch.randn((b, n, rope), generator=gen, dtype=torch.bfloat16)
    q_full = torch.cat([q_nope, q_pe], dim=-1)
    w_uk_t = torch.randn((n, p, lora), generator=gen, dtype=torch.bfloat16)

    layer = MLAAttention.__new__(MLAAttention)
    torch.nn.Module.__init__(layer)
    layer.qk_nope_head_dim = p
    layer.qk_rope_head_dim = rope
    layer.kv_lora_rank = lora
    layer.q_pad_num_heads = None
    layer.use_pcp = False
    layer.dcp_q_replicate = False
    layer.kv_cache_dtype = "auto"
    layer.is_aiter_triton_fp4_bmm_enabled = False
    layer.is_aiter_triton_fp8_bmm_enabled = False
    layer.is_amx_bmm_enabled = False
    layer.W_UK_T = w_uk_t
    layer.W_UK_T_dcp_qrep = None
    layer.W_UK_T_mxfp8 = None
    layer.W_UK_T_dcp_qrep_mxfp8 = None
    layer.impl = SimpleNamespace(
        dcp_world_size=4,
        pcp_world_size=1,
        supports_quant_query_input=False,
    )  # type: ignore[assignment]
    gathered_inputs: list[torch.Tensor] = []

    def _record_query_gather(q: torch.Tensor) -> torch.Tensor:
        gathered_inputs.append(q)
        return q

    layer.dcp_manager = SimpleNamespace(query_gather=_record_query_gather)  # type: ignore[assignment]
    layer._apply_lora_projection = lambda *_a, **_k: None  # type: ignore[assignment]

    orig_cat = torch.cat
    cat_calls = 0

    def _spy_cat(*args, **kwargs):
        nonlocal cat_calls
        cat_calls += 1
        return orig_cat(*args, **kwargs)

    monkeypatch.setattr(torch, "cat", _spy_cat)

    result = layer._prepare_mqa_query(q_full, qrep_decode=False, gather_query=True)

    assert cat_calls == 0
    assert len(gathered_inputs) == 1
    assert isinstance(result, torch.Tensor)
    assert result.is_contiguous()
    expected = orig_cat(
        [torch.bmm(q_nope.transpose(0, 1), w_uk_t).transpose(0, 1), q_pe], dim=-1
    )
    assert torch.equal(result, expected)


class _FakeCudaEnv:
    """Minimal CPU simulator of CUDA streams & events recording launch order."""

    def __init__(self) -> None:
        self.trace: list[tuple[str, Any]] = []
        self.created_streams: list[Any] = []
        self.created_events: list[Any] = []
        self.next_handle = 100
        self.main_stream = self._make_stream("main")
        self.active_stream = self.main_stream

    def _make_stream(self, name: str | None = None):
        env = self
        handle = self.next_handle
        self.next_handle += 1
        label = name or f"pool_{len(self.created_streams)}"

        class _FakeStream:
            def __init__(self) -> None:
                self.cuda_stream = handle
                self.name = label

            def wait_event(self, ev: Any) -> None:
                env.trace.append(("wait_event", (self.name, ev.name)))

        s = _FakeStream()
        if name is None:
            self.created_streams.append(s)
        return s

    def make_event(self):
        env = self
        label = f"ev_{len(self.created_events)}"

        class _FakeEvent:
            def __init__(self) -> None:
                self.name = label

            def record(self, stream: Any) -> None:
                env.trace.append(("record_event", (self.name, stream.name)))

        ev = _FakeEvent()
        self.created_events.append(ev)
        return ev

    @contextmanager
    def stream_ctx(self, stream: Any):
        prev = self.active_stream
        self.active_stream = stream
        try:
            yield
        finally:
            self.active_stream = prev

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(dcp, "_DCP_LSE_OVERLAP_STATES", {})
        monkeypatch.setattr(
            torch.cuda, "Stream", lambda device=None: self._make_stream()
        )
        monkeypatch.setattr(torch.cuda, "Event", self.make_event)
        monkeypatch.setattr(
            torch.cuda, "current_stream", lambda device=None: self.active_stream
        )
        monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
        monkeypatch.setattr(torch.cuda, "stream", self.stream_ctx)


def test_mla_process_weights_preprocessed_restores_dcp_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """IPC-cached weights preloaded at DCP=1 must still materialize W_UV_dcp
    and W_UK_T_dcp_qrep on a DCP>1 worker."""
    from vllm.model_executor.layers.attention import mla_attention as mla_mod

    dcp_world = 4
    w_uk_t = torch.arange(2 * 3 * 4, dtype=torch.bfloat16).view(2, 3, 4)
    w_uv = torch.arange(2 * 4 * 5, dtype=torch.bfloat16).view(2, 4, 5)

    class _FakeDcpGroup:
        def all_gather(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
            return x.repeat_interleave(dcp_world, dim=dim)

    monkeypatch.setattr(mla_mod, "is_weights_pre_processed", lambda: True)
    monkeypatch.setattr(mla_mod, "restore_mla_mxfp8_weight", lambda *_a, **_k: False)
    monkeypatch.setattr(mla_mod, "get_dcp_group", lambda: _FakeDcpGroup())
    monkeypatch.setattr(mla_mod, "set_default_quant_scales", lambda *_a, **_k: None)

    attn = mla_mod.MLAAttention.__new__(mla_mod.MLAAttention)
    torch.nn.Module.__init__(attn)
    attn.act_dtype = torch.bfloat16
    attn.is_amx_bmm_enabled = False
    attn.dcp_q_replicate = True
    attn.num_heads = 2
    attn.qk_nope_head_dim = 3
    attn.kv_lora_rank = 4
    attn.v_head_dim = 5
    attn.quant_config = None
    attn.layer_name = "test_mla"
    attn.W_UK_T = torch.nn.Parameter(w_uk_t.clone(), requires_grad=False)
    attn.W_UV = torch.nn.Parameter(w_uv.clone(), requires_grad=False)
    attn.W_UK_T_dcp_qrep = None
    attn.W_UV_dcp = None
    attn.W_UV_mxfp8 = None
    attn.impl = SimpleNamespace(  # type: ignore[assignment]
        process_weights_after_loading=lambda _dt: None
    )
    attn.dcp_manager = SimpleNamespace(
        v_up_proj_combine=lambda *_a, **_k: None,
    )  # type: ignore[assignment]

    attn.process_weights_after_loading()

    assert attn.W_UK_T_dcp_qrep is not None
    assert attn.W_UK_T_dcp_qrep.shape == (2 * dcp_world, 3, 4)
    assert attn.W_UV_dcp is not None
    assert attn.W_UV_dcp.shape == (2 * dcp_world, 4, 5)
    assert torch.equal(attn.W_UV_dcp, w_uv.repeat_interleave(dcp_world, dim=0))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_mask_dcp_empty_shards_matches_reference(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm device unavailable")
    for b, h, num_seqs, dtype in (
        (128, 96, 32, torch.float32),
        (17, 12, 5, torch.bfloat16),
        (8, 96, 1, torch.float32),
    ):
        torch.manual_seed(42)
        lse = torch.randn(b, h, device=device, dtype=dtype)
        qsl = torch.linspace(0, max(1, b - 3), num_seqs + 1, device=device).to(
            torch.int32
        )
        qsl[0] = 0
        seq_lens = torch.randint(0, 4, (num_seqs,), device=device, dtype=torch.int32)
        seq_lens[0] = 0
        ref = lse.clone()
        ri = torch.arange(b, device=device, dtype=qsl.dtype)
        si = torch.searchsorted(qsl[1:], ri, right=True).clamp_max(num_seqs - 1)
        empty = (ri >= qsl[-1]) | (seq_lens[si] == 0)
        ref.masked_fill_(empty[:, None], float("-inf"))
        dcp.mask_dcp_empty_shards_(lse, seq_lens, qsl)
        assert torch.equal(lse, ref)
