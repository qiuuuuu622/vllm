# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

import vllm.envs as envs
from vllm.distributed import parallel_state
from vllm.distributed.device_communicators import cuda_communicator
from vllm.distributed.device_communicators import (
    flashinfer_pcie_ipc_all_reduce as pcie_ipc,
)

_NONE_ATTRS = (
    "pcie_dma_ring",
    "ca_comm",
    "fi_pcie_ipc_ar_comm",
    "fi_pcie_ipc_ag_comm",
    "aiter_ar_comm",
    "fi_ar_comm",
    "all2all_manager",
)


def _new(cls, **attrs: Any):
    obj = cls.__new__(cls)
    obj.__dict__.update(attrs)
    return obj


def _new_cuda_comm(world_size: int = 4, **overrides: Any):
    attrs: dict[str, Any] = {k: None for k in _NONE_ATTRS}
    attrs.update(
        unique_name="dcp:0",
        world_size=world_size,
        device_group=object(),
        ranks=list(range(world_size)),
        rank_in_group=0,
        device=torch.device("cuda:0"),
        pynccl_comm=Mock(disabled=False),
        _owns_fi_pcie_ipc_comms=False,
    )
    attrs.update(overrides)
    return _new(cuda_communicator.CudaCommunicator, **attrs)


def _fake_cuda(shape: tuple[int, ...], dtype=torch.bfloat16, ptr: int = 256):
    numel = math.prod(shape)
    return SimpleNamespace(
        is_cuda=True,
        is_contiguous=lambda: True,
        dim=lambda: len(shape),
        shape=shape,
        dtype=dtype,
        device=torch.device("cuda:0"),
        numel=lambda: numel,
        element_size=lambda: dtype.itemsize,
        data_ptr=lambda: ptr,
    )


def test_setup_sizes_ag_and_rs_workspaces_for_decode_buckets(monkeypatch, tmp_path):
    ar_ws, rs_ws, ag_ws = Mock(), Mock(), Mock()
    rs_factory, ag_factory = Mock(return_value=rs_ws), Mock(return_value=ag_ws)
    monkeypatch.setattr(pcie_ipc, "_pcie_ipc_ag_rs_available", True)
    monkeypatch.setattr(
        pcie_ipc,
        "flashinfer_comm",
        SimpleNamespace(
            PcieIpcAllReduceWorkspace=Mock(return_value=ar_ws),
            PcieIpcReduceScatterWorkspace=rs_factory,
            PcieIpcAllGatherWorkspace=ag_factory,
        ),
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
    base: dict[str, Any] = {
        "disabled": False,
        "group": object(),
        "tune_group": object(),
        "device": torch.device("cuda:0"),
        "world_size": 8,
        "rank": 0,
        "workspace": None,
        "dtype": None,
        "widths": frozenset(),
    }
    ag = _new(pcie_ipc.FlashInferPcieIpcAllGather, **base, max_rows={})
    ag.setup(
        widths={128, 2624, 2784, 4608, 8192, 19360},
        dtype=torch.bfloat16,
        capture_sizes=[1, 8, 80, 128, 256, 512],
        tune_cache=tmp_path / "ag.json",
        max_shard_bytes=pcie_ipc._DCP_ALL_GATHER_MAX_SHARD_BYTES,
    )
    assert ag.max_rows[8192] == 256 and ag.max_rows[4608] == 455
    assert ag_factory.call_args.kwargs["max_numel"] == 256 * 8192
    inp = _fake_cuda((4, 8192), ptr=256)
    assert ag.should_use(inp, _fake_cuda((32, 8192), ptr=1 << 20))
    assert not ag.should_use(inp, _fake_cuda((32, 8192), ptr=256))
    assert not ag.should_use(inp, _fake_cuda((32, 8192), ptr=(1 << 20) + 8))

    ar = _new(
        pcie_ipc.FlashInferPcieIpcAllReduce,
        **base,
        ag_rs_requested=False,
        ag_workspace=None,
        rs_workspace=None,
        hidden_dim=0,
        rs_widths=frozenset(),
        rs_max_rows={},
        max_bytes=None,
    )
    ar.setup(
        hidden_dim=6144,
        dtype=torch.bfloat16,
        capture_sizes=[8, 80, 256, 512],
        tune_cache=tmp_path / "pcie_ipc_allreduce_tp_0-7.json",
        rs_widths={4096, 7},
    )
    assert ar.ag_workspace is None and ar.rs_workspace is rs_ws
    assert ar.rs_max_rows == {4096: 256}
    assert rs_factory.call_args.kwargs["max_numel"] == 256 * 4096
    rs_ws.supports.return_value = True
    assert ar.should_use_reduce_scatter(_fake_cuda((8 * 80, 4096)))
    assert not ar.should_use_reduce_scatter(_fake_cuda((8 * 257, 4096)))
    assert not ar.should_use_reduce_scatter(_fake_cuda((8 * 80, 4096), torch.float32))
    assert not ar.should_use_reduce_scatter(_fake_cuda((8 * 80, 4096), ptr=8))


@pytest.mark.parametrize(
    ("ranks", "rank_in_group", "dev", "shared"),
    [
        ([0, 1, 2, 3], 1, torch.device("cuda:1"), True),
        ([0, 1], 1, torch.device("cuda:1"), False),
        ([1, 0, 2, 3], 1, torch.device("cuda:1"), False),
        ([0, 1, 2, 3], 2, torch.device("cuda:1"), False),
        ([0, 1, 2, 3], 1, torch.device("cuda:0"), False),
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
        parallel_state, "_TP", SimpleNamespace(device_communicator=tp, ranks=tp.ranks)
    )
    dcp = _new_cuda_comm(
        len(ranks), ranks=ranks, rank_in_group=rank_in_group, device=dev
    )
    dcp._maybe_share_tp_pcie_ipc()
    assert (dcp.fi_pcie_ipc_ag_comm is tp.fi_pcie_ipc_ag_comm) is shared
    if shared:
        with dcp.flashinfer_pcie_ipc_capture():
            pass
        tp.fi_pcie_ipc_ar_comm.capture.assert_not_called()
        tp.fi_pcie_ipc_ag_comm.capture.assert_not_called()
        dcp.destroy()
        tp.fi_pcie_ipc_ar_comm.destroy.assert_not_called()
        tp.fi_pcie_ipc_ag_comm.destroy.assert_not_called()


def test_cuda_dispatch_all_five_callsites_and_fallbacks(monkeypatch):
    w, b, lh, hd = 4, 3, 2, 8
    comm = _new_cuda_comm(w, fi_pcie_ipc_ar_comm=Mock(), fi_pcie_ipc_ag_comm=Mock())
    comm.fi_pcie_ipc_ar_comm.should_use_all_gather.return_value = False
    comm.fi_pcie_ipc_ag_comm.should_use.return_value = True

    sp = [torch.full((2, 16), float(r), dtype=torch.bfloat16) for r in range(w)]
    comm.fi_pcie_ipc_ag_comm.all_gather.return_value = torch.cat(sp)
    torch.testing.assert_close(comm.custom_all_gather(sp[0]), torch.cat(sp))

    qs = [
        torch.arange(b * lh * hd, dtype=torch.bfloat16).view(b, lh, hd) + r * 100
        for r in range(w)
    ]
    comm.fi_pcie_ipc_ag_comm.all_gather.return_value = torch.cat(
        [q.view(b, -1) for q in qs]
    )
    torch.testing.assert_close(comm.all_gather(qs[0], dim=1), torch.cat(qs, dim=1))

    idx = [torch.randn((b, 4, 2), dtype=torch.float32) + r for r in range(w)]
    comm.fi_pcie_ipc_ag_comm.all_gather.return_value = torch.cat(
        [t.view(b, -1) for t in idx]
    )
    torch.testing.assert_close(comm.all_gather(idx[0], dim=0), torch.cat(idx, dim=0))

    kv = [torch.full((2, 16), r, dtype=torch.uint8) for r in range(w)]
    kv_out = torch.empty((w * 2, 16), dtype=torch.uint8)
    comm.fi_pcie_ipc_ag_comm.all_gather.side_effect = lambda s, out: out.copy_(
        torch.cat(kv)
    )
    comm.all_gather_into(kv_out, kv[0])
    torch.testing.assert_close(kv_out, torch.cat(kv))
    comm.pynccl_comm.all_gather.assert_not_called()

    rank = 2
    outs = [torch.randn((b, w * lh, hd), dtype=torch.bfloat16) for _ in range(w)]
    expected = sum(outs)[:, rank * lh : (rank + 1) * lh, :]
    comm.fi_pcie_ipc_ar_comm.should_use_reduce_scatter.return_value = True
    comm.fi_pcie_ipc_ar_comm.reduce_scatter.side_effect = lambda _: sum(
        t.movedim(0, 1).contiguous().view(w, b, lh * hd)[rank] for t in outs
    )
    torch.testing.assert_close(comm.reduce_scatter(outs[rank], dim=1), expected)
    comm.pynccl_comm.reduce_scatter.assert_not_called()

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    comm.reduce_scatter(outs[rank], dim=1)
    assert comm.pynccl_comm.reduce_scatter.call_count == 1


@pytest.mark.parametrize("shared", [True, False])
def test_warmup_passes_dcp_widths_and_budget_iff_shared(monkeypatch, tmp_path, shared):
    class Model(torch.nn.Module):
        tp_all_gather_widths = (2624, 2784)
        dcp_all_gather_widths = ((4608, torch.bfloat16), (64, torch.float32))
        dcp_reduce_scatter_widths = ((4096, torch.bfloat16),)

    ar_c, ag_c = Mock(disabled=False), Mock(disabled=False)
    tp = _new_cuda_comm(4, fi_pcie_ipc_ar_comm=ar_c, fi_pcie_ipc_ag_comm=ag_c)
    dcp = _new_cuda_comm(
        4,
        fi_pcie_ipc_ar_comm=ar_c if shared else None,
        fi_pcie_ipc_ag_comm=ag_c if shared else None,
    )
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(use_ubatching=False),
            compilation_config=SimpleNamespace(cudagraph_capture_sizes=[8, 80, 256]),
        ),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16, get_hidden_size=lambda: 6144
        ),
        model_runner=SimpleNamespace(model=Model(), speculator=None),
    )
    monkeypatch.setattr(
        "vllm.model_executor.warmup.flashinfer_autotune_cache.flashinfer_autotune_root",
        lambda: tmp_path,
    )
    monkeypatch.setattr(
        parallel_state,
        "get_tp_group",
        lambda: SimpleNamespace(device_communicator=tp, ranks=[0, 1, 2, 3]),
    )
    monkeypatch.setattr(
        parallel_state, "_DCP", SimpleNamespace(device_communicator=dcp, world_size=4)
    )
    pcie_ipc.warmup_flashinfer_pcie_ipc(worker)
    assert ar_c.setup.call_args.kwargs["rs_widths"] == ({4096} if shared else set())
    assert ag_c.setup.call_args.kwargs["widths"] == (
        {128, 2624, 2784, 4608} if shared else {2624, 2784}
    )
    assert ag_c.setup.call_args.kwargs["max_shard_bytes"] == (
        pcie_ipc._DCP_ALL_GATHER_MAX_SHARD_BYTES
        if shared
        else pcie_ipc._ALL_GATHER_MAX_SHARD_BYTES
    )
