# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

import vllm.envs as envs
from vllm.config import CUDAGraphMode
from vllm.config.comm import CommConfig
from vllm.distributed import parallel_state
from vllm.distributed.device_communicators import cuda_communicator
from vllm.distributed.device_communicators import (
    flashinfer_pcie_ipc_all_reduce as pcie_ipc,
)
from vllm.distributed.device_communicators.collectives.all_reduce import (
    build_all_reduce_selector,
)
from vllm.distributed.device_communicators.pcie_transport import PcieCollectiveRouter

_NS = SimpleNamespace
_DEV0 = torch.device("cuda:0")
_COMM_NONE = [
    "pcie_dma_ring",
    "ca_comm",
    "qr_comm",
    "symm_mem_comm",
    "fi_pcie_ipc_ar_comm",
    "fi_pcie_ipc_ag_comm",
    "aiter_ar_comm",
    "fi_ar_comm",
    "all2all_manager",
]


def _new(cls, **attrs: Any):
    obj = cls.__new__(cls)
    obj.__dict__.update(attrs)
    return obj


def _new_cuda_comm(world_size: int = 4, **overrides: Any):
    attrs: dict[str, Any] = {
        **dict.fromkeys(_COMM_NONE),
        "unique_name": "dcp:0",
        "world_size": world_size,
        "device_group": object(),
        "ranks": list(range(world_size)),
        "rank_in_group": 0,
        "device": _DEV0,
        "pynccl_comm": Mock(disabled=False),
        "_owns_fi_pcie_ipc_comms": False,
        "_owns_pcie_dma_ring": False,
        "_owns_aiter_ar_comm": False,
        "use_aiter_allreduce": False,
        **overrides,
    }
    attrs["pcie"] = PcieCollectiveRouter(
        world_size,
        attrs["pcie_dma_ring"],
        attrs["fi_pcie_ipc_ar_comm"],
        attrs["fi_pcie_ipc_ag_comm"],
    )
    comm = _new(cuda_communicator.CudaCommunicator, **attrs)
    comm.collectives = build_all_reduce_selector(comm, CommConfig())
    return comm


def _fake_cuda(shape: tuple[int, ...], dtype=torch.bfloat16, ptr: int = 256):
    numel = math.prod(shape)
    return _NS(
        is_cuda=True,
        is_contiguous=lambda: True,
        dim=lambda: len(shape),
        shape=shape,
        dtype=dtype,
        device=_DEV0,
        numel=lambda: numel,
        element_size=lambda: dtype.itemsize,
        data_ptr=lambda: ptr,
    )


def _new_ag_ar(world_size: int, *, ag_rs: bool = False):
    base: dict[str, Any] = {
        **dict.fromkeys(("workspace", "dtype")),
        "disabled": False,
        "group": object(),
        "tune_group": object(),
        "device": _DEV0,
        "world_size": world_size,
        "rank": 0,
        "widths": frozenset(),
    }
    ar_fields: dict[str, Any] = {
        **dict.fromkeys(("ag_workspace", "rs_workspace", "sp_ag_envelope")),
        "ag_rs_requested": ag_rs,
        "hidden_dim": 0,
        "ar_envelope": {},
        "ar_max_rows": {},
        "sp_ag_max_rows": 0,
        "rs_widths": frozenset(),
        "rs_envelope": {},
        "rs_max_rows": {},
    }
    return (
        _new(pcie_ipc.FlashInferPcieIpcAllGather, **base, ag_envelope={}, max_rows={}),
        _new(pcie_ipc.FlashInferPcieIpcAllReduce, **base, **ar_fields),
    )


def test_setup_uses_pure_workspace_vram_caps_without_world_size_magic_tables(
    monkeypatch, tmp_path
):
    rs_ws = Mock()
    rs_factory = Mock(return_value=rs_ws)
    ag_factory = Mock(side_effect=lambda **_: Mock())
    monkeypatch.setattr(pcie_ipc, "_pcie_ipc_ag_rs_available", True)
    monkeypatch.setattr(
        pcie_ipc,
        "flashinfer_comm",
        _NS(
            PcieIpcAllReduceWorkspace=Mock(return_value=Mock()),
            PcieIpcReduceScatterWorkspace=rs_factory,
            PcieIpcAllGatherWorkspace=ag_factory,
        ),
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
    sizes = [1, 8, 80, 128, 256, 512]

    def _setup_pair(ws: int, ag_widths: set[int], rs_widths: set[int], ag_rs: bool):
        ag, ar = _new_ag_ar(ws, ag_rs=ag_rs)
        ag.setup(
            widths=ag_widths,
            dtype=torch.bfloat16,
            capture_sizes=sizes,
            tune_cache=tmp_path / f"ag{ws}.json",
            max_shard_bytes=pcie_ipc._all_gather_workspace_max_shard_bytes(
                include_dcp=True
            ),
        )
        ar.setup(
            hidden_dim=6144,
            dtype=torch.bfloat16,
            capture_sizes=sizes[1:],
            tune_cache=tmp_path / f"pcie_ipc_allreduce_tp{ws}.json",
            rs_widths=rs_widths,
        )
        return ag, ar

    # Pure VRAM safety caps (4 MiB shared-DCP AG, 2 MiB RS/SP-AG) apply
    # uniformly across TP8 and TP4 when uncalibrated (no pynccl_comm).
    ag8, ar8 = _setup_pair(8, {128, 2624, 2784, 4608, 8192, 19360}, {4096, 7}, True)
    assert ag8.max_rows == {
        128: 512,
        2624: 512,
        2784: 512,
        4608: 455,
        8192: 256,
        19360: 108,
    }
    assert ag_factory.call_args_list[0].kwargs["max_numel"] == 256 * 8192
    assert ag_factory.call_args_list[1].kwargs["max_numel"] == 64 * 6144
    assert all(
        ag8.should_use(_fake_cuda(s))
        for s in ((455, 4608), (256, 8192), (108, 19360), (512, 128))
    )
    assert not any(
        ag8.should_use(_fake_cuda(s)) for s in ((456, 4608), (257, 8192), (109, 19360))
    )
    inp = _fake_cuda((4, 8192), ptr=256)
    assert ag8.should_use(inp, _fake_cuda((32, 8192), ptr=1 << 20))
    assert not any(
        ag8.should_use(inp, _fake_cuda((32, 8192), ptr=p)) for p in (256, (1 << 20) + 8)
    )

    assert ar8.rs_workspace is rs_ws and ar8.rs_max_rows == {4096: 256, 6144: 64}
    assert rs_factory.call_args.kwargs["max_numel"] == 256 * 4096
    rs_ws.supports.return_value = True
    assert ar8.should_use_reduce_scatter(_fake_cuda((8 * 256, 4096)))
    assert ar8.should_use_reduce_scatter(_fake_cuda((8 * 64, 6144)))
    bad_rs = (
        _fake_cuda((8 * 257, 4096)),
        _fake_cuda((8 * 65, 6144)),
        _fake_cuda((8 * 16, 4096), torch.float32),
        _fake_cuda((8 * 16, 4096), ptr=8),
    )
    assert not any(ar8.should_use_reduce_scatter(t) for t in bad_rs)

    # TP4 shares the exact same pure VRAM safety caps (4 MiB DCP AG, 2 MiB RS).
    ag4, ar4 = _setup_pair(4, {4608, 8192}, {4096}, False)
    assert ag4.max_rows == {4608: 455, 8192: 256}
    assert ar4.ag_workspace is None and ar4.rs_max_rows == {4096: 256}


@pytest.mark.parametrize(
    ("ranks", "rank_in_group", "dev", "shared"),
    [
        ([0, 1, 2, 3], 1, torch.device("cuda:1"), True),
        ([0, 1], 1, torch.device("cuda:1"), False),
        ([1, 0, 2, 3], 1, torch.device("cuda:1"), False),
        ([0, 1, 2, 3], 2, torch.device("cuda:1"), False),
        ([0, 1, 2, 3], 1, _DEV0, False),
    ],
)
def test_dcp_shares_tp_only_on_exact_match_and_keeps_ownership(
    monkeypatch, ranks, rank_in_group, dev, shared
):
    tp = _new_cuda_comm(
        4,
        unique_name="tp:0",
        rank_in_group=1,
        device=torch.device("cuda:1"),
        fi_pcie_ipc_ar_comm=Mock(),
        fi_pcie_ipc_ag_comm=Mock(),
        _owns_fi_pcie_ipc_comms=True,
    )
    monkeypatch.setattr(
        parallel_state, "_TP", _NS(device_communicator=tp, ranks=tp.ranks)
    )
    dcp = _new_cuda_comm(
        len(ranks), ranks=ranks, rank_in_group=rank_in_group, device=dev
    )
    dcp._maybe_share_tp_pcie_ipc()
    assert (dcp.fi_pcie_ipc_ag_comm is tp.fi_pcie_ipc_ag_comm) is shared
    if shared:
        with dcp.graph_capture():
            pass
        dcp.destroy()
        for c in (tp.fi_pcie_ipc_ar_comm, tp.fi_pcie_ipc_ag_comm):
            c.capture.assert_not_called()
            c.destroy.assert_not_called()


def test_cuda_dispatch_all_five_callsites_and_fallbacks(monkeypatch):
    w, b, lh, hd = 4, 3, 2, 8
    ar, ag = Mock(), Mock()
    comm = _new_cuda_comm(w, fi_pcie_ipc_ar_comm=ar, fi_pcie_ipc_ag_comm=ag)
    ar.should_use_all_gather.return_value = False
    ag.should_use.return_value = True

    sp = [torch.full((2, 16), float(r), dtype=torch.bfloat16) for r in range(w)]
    ag.all_gather.return_value = torch.cat(sp)
    torch.testing.assert_close(comm.custom_all_gather(sp[0]), torch.cat(sp))

    q0 = torch.arange(b * lh * hd, dtype=torch.bfloat16).view(b, lh, hd)
    qs = [q0 + r * 100 for r in range(w)]
    ag.all_gather.return_value = torch.cat([q.view(b, -1) for q in qs])
    torch.testing.assert_close(comm.all_gather(qs[0], dim=1), torch.cat(qs, dim=1))

    idx = [torch.randn((b, 4, 2), dtype=torch.float32) + r for r in range(w)]
    ag.all_gather.return_value = torch.cat([t.view(b, -1) for t in idx])
    torch.testing.assert_close(comm.all_gather(idx[0], dim=0), torch.cat(idx, dim=0))

    kv = [torch.full((2, 16), r, dtype=torch.uint8) for r in range(w)]
    kv_out = torch.empty((w * 2, 16), dtype=torch.uint8)
    ag.all_gather.side_effect = lambda s, out: out.copy_(torch.cat(kv))
    comm.all_gather_into(kv_out, kv[0])
    torch.testing.assert_close(kv_out, torch.cat(kv))
    comm.pynccl_comm.all_gather.assert_not_called()

    rank = 2
    outs = [torch.randn((b, w * lh, hd), dtype=torch.bfloat16) for _ in range(w)]
    expected = sum(outs)[:, rank * lh : (rank + 1) * lh, :]
    ar.should_use_reduce_scatter.return_value = True
    ar.reduce_scatter.side_effect = lambda _: sum(
        t.movedim(0, 1).contiguous().view(w, b, lh * hd)[rank] for t in outs
    )
    torch.testing.assert_close(comm.reduce_scatter(outs[rank], dim=1), expected)
    comm.pynccl_comm.reduce_scatter.assert_not_called()

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    comm.reduce_scatter(outs[rank], dim=1)
    assert comm.pynccl_comm.reduce_scatter.call_count == 1


_DEC, _PW = CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.FULL_AND_PIECEWISE


@pytest.mark.parametrize(
    ("ws", "shared", "mode", "widths", "budget"),
    [
        (8, True, _DEC, {128, 2624, 2784, 4608}, 4 << 20),
        (8, False, _DEC, {2624, 2784}, 4 << 20),
        (4, True, _PW, {128, 208, 2048, 2624, 2784, 4608}, 4 << 20),
        (4, False, _PW, {2624, 2784}, 2 << 20),
    ],
)
def test_warmup_passes_dcp_widths_and_budget_iff_shared(
    monkeypatch, tmp_path, ws, shared, mode, widths, budget
):
    class Model(torch.nn.Module):
        tp_all_gather_widths = (2624, 2784)
        dcp_all_gather_widths = ((4608, torch.bfloat16), (64, torch.float32))
        dcp_prefill_all_gather_widths = ((416, torch.uint8), (2048, torch.bfloat16))
        dcp_reduce_scatter_widths = ((4096, torch.bfloat16),)

    ar_c, ag_c = [Mock(disabled=False, world_size=ws) for _ in range(2)]
    tp = _new_cuda_comm(ws, fi_pcie_ipc_ar_comm=ar_c, fi_pcie_ipc_ag_comm=ag_c)
    dcp_kw = (
        {"fi_pcie_ipc_ar_comm": ar_c, "fi_pcie_ipc_ag_comm": ag_c} if shared else {}
    )
    dcp = _new_cuda_comm(ws, **dcp_kw)
    cfg = _NS(cudagraph_capture_sizes=[8, 80, 256], cudagraph_mode=mode)
    worker = _NS(
        vllm_config=_NS(
            parallel_config=_NS(use_ubatching=False), compilation_config=cfg
        ),
        model_config=_NS(dtype=torch.bfloat16, get_hidden_size=lambda: 6144),
        model_runner=_NS(model=Model(), speculator=None),
    )
    monkeypatch.setattr(
        "vllm.model_executor.warmup.flashinfer_autotune_cache.flashinfer_autotune_root",
        lambda: tmp_path,
    )
    monkeypatch.setattr(
        parallel_state,
        "get_tp_group",
        lambda: _NS(device_communicator=tp, ranks=list(range(ws))),
    )
    monkeypatch.setattr(
        parallel_state, "_DCP", _NS(device_communicator=dcp, world_size=ws)
    )
    pcie_ipc.warmup_flashinfer_pcie_ipc(worker)
    assert ar_c.setup.call_args.kwargs["rs_widths"] == ({4096} if shared else set())
    assert ar_c.setup.call_args.kwargs["pynccl_comm"] is tp.pynccl_comm
    assert ag_c.setup.call_args.kwargs["widths"] == widths
    assert ag_c.setup.call_args.kwargs["max_shard_bytes"] == budget
    assert ag_c.setup.call_args.kwargs["pynccl_comm"] is tp.pynccl_comm


@pytest.mark.parametrize("tpc_shared", [True, False])
def test_tpc_shares_tp_pcie_ipc_and_warmup_registers_tpc_widths(
    monkeypatch, tmp_path, tpc_shared
):
    """`tpc` shares TP's FlashInfer PCIe IPC workspaces when ranks/device match,
    keeps `_owns_fi_pcie_ipc_comms=False`, and `warmup_flashinfer_pcie_ipc`
    collects `tpc_all_gather_widths` iff `tpc` shares TP without inflating the
    TP8 4 MiB shard budget."""

    class Model(torch.nn.Module):
        tp_all_gather_widths = (2624,)
        tpc_all_gather_widths = (512,)

    ws = 8
    ar_c, ag_c = [Mock(disabled=False, world_size=ws) for _ in range(2)]
    tp = _new_cuda_comm(
        ws,
        unique_name="tp:0",
        fi_pcie_ipc_ar_comm=ar_c,
        fi_pcie_ipc_ag_comm=ag_c,
        _owns_fi_pcie_ipc_comms=True,
    )
    monkeypatch.setattr(
        parallel_state,
        "_TP",
        _NS(device_communicator=tp, ranks=list(range(ws))),
    )
    tpc = _new_cuda_comm(ws, unique_name="tpc:0")
    if tpc_shared:
        tpc._maybe_share_tp_pcie_ipc()
        assert tpc.fi_pcie_ipc_ar_comm is ar_c
        assert tpc.fi_pcie_ipc_ag_comm is ag_c
        assert tpc._owns_fi_pcie_ipc_comms is False

    cfg = _NS(cudagraph_capture_sizes=[8, 64, 256], cudagraph_mode=_PW)
    worker = _NS(
        vllm_config=_NS(
            parallel_config=_NS(use_ubatching=False), compilation_config=cfg
        ),
        model_config=_NS(dtype=torch.bfloat16, get_hidden_size=lambda: 5120),
        model_runner=_NS(model=Model(), speculator=None),
    )
    monkeypatch.setattr(
        "vllm.model_executor.warmup.flashinfer_autotune_cache.flashinfer_autotune_root",
        lambda: tmp_path,
    )
    monkeypatch.setattr(
        parallel_state,
        "get_tp_group",
        lambda: _NS(device_communicator=tp, ranks=list(range(ws))),
    )
    monkeypatch.setattr(parallel_state, "_DCP", None)
    monkeypatch.setattr(
        parallel_state,
        "_TPC",
        _NS(device_communicator=tpc, world_size=ws) if tpc_shared else None,
    )
    pcie_ipc.warmup_flashinfer_pcie_ipc(worker)
    expected_widths = {512, 2624} if tpc_shared else {2624}
    assert ag_c.setup.call_args.kwargs["widths"] == expected_widths
    assert ag_c.setup.call_args.kwargs["max_shard_bytes"] == 4 << 20

    if tpc_shared:
        tpc.destroy()
        ar_c.destroy.assert_not_called()
        ag_c.destroy.assert_not_called()


def test_pcie_ipc_stream_compatible_guard_skips_mismatched_stream(monkeypatch):
    """Shared PCIe IPC workspaces decline dispatch when called from a different
    CUDA stream than the one they are bound to (e.g. `aux_streams[0]`), while
    allowing matching streams, unbound workspaces, and CUDA graph capture."""

    class _FakeStream:
        pass

    stream_a = _FakeStream()
    stream_b = _FakeStream()
    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    current = stream_a
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev=None: current)

    ws_bound = _NS(_stream=stream_a)
    ws_unbound = _NS(_stream=None)
    assert pcie_ipc._stream_compatible(ws_unbound, _DEV0) is True
    assert pcie_ipc._stream_compatible(ws_bound, _DEV0) is True

    current = stream_b
    assert pcie_ipc._stream_compatible(ws_bound, _DEV0) is False

    # During CUDA graph capture, FlashInfer exempts single-stream checks.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert pcie_ipc._stream_compatible(ws_bound, _DEV0) is True
