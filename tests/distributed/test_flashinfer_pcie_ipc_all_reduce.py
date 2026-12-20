# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from vllm.distributed.device_communicators import (
    cuda_communicator,
    pcie_ipc_envelope,
    pynccl_wrapper,
)
from vllm.distributed.device_communicators import (
    flashinfer_pcie_ipc_all_reduce as pcie_ipc,
)
from vllm.distributed.device_communicators.pcie_ipc_envelope import (
    _DEFAULT_CUDAGRAPH_BURST_OPS,
    ENVELOPE_CACHE_SCHEMA_VERSION,
    EnvelopeDecision,
    build_env_signature,
    calibrate_pcie_ipc_envelope,
    calibrate_strategy_curve,
    envelope_cache_path,
    make_cache_entry_id,
    select_probe_buckets,
    time_cuda_op,
    time_cuda_op_cudagraph,
)
from vllm.distributed.device_communicators.pcie_transport import PcieCollectiveRouter
from vllm.distributed.parallel_state import GroupCoordinator


def _uninitialized_comm() -> pcie_ipc.FlashInferPcieIpcAllReduce:
    comm = pcie_ipc.FlashInferPcieIpcAllReduce.__new__(
        pcie_ipc.FlashInferPcieIpcAllReduce
    )
    comm.disabled = False
    comm.group = object()
    comm.tune_group = object()
    comm.device = torch.device("cuda:0")
    comm.world_size = 4
    comm.rank = 0
    comm.workspace = None
    comm.ag_rs_requested = False
    comm.ag_workspace = None
    comm.rs_workspace = None
    comm.hidden_dim = 0
    comm.widths = frozenset()
    comm.ar_envelope = {}
    comm.ar_max_rows = {}
    comm.sp_ag_envelope = None
    comm.sp_ag_max_rows = 0
    comm.rs_widths = frozenset()
    comm.rs_envelope = {}
    comm.rs_max_rows = {}
    comm.dtype = None
    return comm


def test_setup_uses_exact_graph_capacity(monkeypatch, tmp_path):
    workspace = Mock()
    factory = Mock(return_value=workspace)
    monkeypatch.setattr(
        pcie_ipc,
        "flashinfer_comm",
        SimpleNamespace(PcieIpcAllReduceWorkspace=factory),
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())

    comm = _uninitialized_comm()
    cache = tmp_path / "tp4.json"
    comm.setup(
        hidden_dim=4096,
        dtype=torch.bfloat16,
        capture_sizes=[32, 8, 16, 32],
        tune_cache=cache,
        widths=[4096, 16384],
    )

    factory.assert_called_once_with(
        group=comm.group,
        max_numel=32 * 4096,
        dtype=torch.bfloat16,
        tune_batches=(8, 16, 32),
        tune_cache=str(cache),
    )
    # A wider output takes the capture sizes that fit the workspace.
    workspace.tune.assert_called_once_with(
        [4096, 16384], dtype=torch.bfloat16, tune_group=comm.tune_group
    )
    workspace.prepare.assert_called_once_with(
        [(8, 4096), (16, 4096), (32, 4096), (8, 16384)], dtype=torch.bfloat16
    )
    assert workspace.rebind_stream.call_count == 2


@pytest.mark.parametrize(
    ("shape", "dtype", "contiguous", "expected"),
    [
        ((16, 4096), torch.bfloat16, True, True),
        ((16, 2048), torch.bfloat16, True, False),
        ((16, 4096), torch.float16, True, False),
        ((16, 4096), torch.bfloat16, False, False),
    ],
)
def test_should_use_only_prepared_hidden_shape(shape, dtype, contiguous, expected):
    comm = _uninitialized_comm()
    comm.hidden_dim = 4096
    comm.widths = frozenset({4096})
    comm.dtype = torch.bfloat16
    comm.workspace = Mock()
    comm.workspace.supports.return_value = True
    inp = SimpleNamespace(
        is_cuda=True,
        is_contiguous=lambda: contiguous,
        dim=lambda: len(shape),
        shape=shape,
        dtype=dtype,
    )

    assert comm.should_use(inp) is expected


@pytest.mark.parametrize(("rows", "expected"), [(144, True), (192, False)])
def test_should_use_leaves_large_inputs_to_the_next_backend(rows, expected):
    comm = _uninitialized_comm()
    comm.world_size = 8
    comm.widths = frozenset({5120})
    comm.ar_envelope = {
        5120: EnvelopeDecision.from_points([(1, True), (144, True), (192, False)])
    }
    comm.ar_max_rows = {5120: 144}
    comm.dtype = torch.bfloat16
    comm.workspace = Mock()
    comm.workspace.supports.return_value = True
    inp = SimpleNamespace(
        is_cuda=True,
        is_contiguous=lambda: True,
        dim=lambda: 2,
        shape=(rows, 5120),
        dtype=torch.bfloat16,
        numel=lambda: rows * 5120,
        element_size=lambda: 2,
    )

    assert comm.should_use(inp) is expected


def test_capture_rebinds_workspace_even_on_error(monkeypatch):
    comm = _uninitialized_comm()
    comm.workspace = Mock()
    synchronize = Mock()
    monkeypatch.setattr(torch.accelerator, "synchronize", synchronize)

    with pytest.raises(RuntimeError, match="capture failed"), comm.capture():
        raise RuntimeError("capture failed")

    assert synchronize.call_count == 2
    assert comm.workspace.rebind_stream.call_count == 2


def test_cuda_dispatch_prefers_pcie_ipc_before_existing_flashinfer(monkeypatch):
    communicator = cuda_communicator.CudaCommunicator.__new__(
        cuda_communicator.CudaCommunicator
    )
    communicator.pynccl_comm = Mock(world_size=4)
    communicator.qr_comm = None
    communicator.fi_pcie_ipc_ar_comm = Mock()
    communicator.fi_pcie_ipc_ar_comm.should_use.return_value = True
    expected = object()
    communicator.fi_pcie_ipc_ar_comm.all_reduce.return_value = expected
    communicator.fi_ar_comm = Mock()
    communicator.aiter_ar_comm = None
    communicator.ca_comm = None
    communicator.symm_mem_comm = None
    monkeypatch.setattr(
        cuda_communicator, "should_nccl_symm_mem_allreduce", lambda *_: False
    )

    assert communicator.all_reduce(object()) is expected
    communicator.fi_ar_comm.should_use_fi_ar.assert_not_called()


def test_group_destroy_releases_communicator_before_process_groups(monkeypatch):
    events = []
    coordinator = GroupCoordinator.__new__(GroupCoordinator)
    coordinator.device_communicator = SimpleNamespace(
        destroy=lambda: events.append("communicator")
    )
    coordinator.device_group = object()
    coordinator.cpu_group = object()
    coordinator.mq_broadcaster = None
    monkeypatch.setattr(
        torch.distributed,
        "destroy_process_group",
        lambda _group: events.append("process_group"),
    )

    coordinator.destroy()

    assert events == ["communicator", "process_group", "process_group"]


def _uninitialized_ag_comm() -> pcie_ipc.FlashInferPcieIpcAllGather:
    comm = pcie_ipc.FlashInferPcieIpcAllGather.__new__(
        pcie_ipc.FlashInferPcieIpcAllGather
    )
    comm.disabled = False
    comm.group = object()
    comm.tune_group = object()
    comm.device = torch.device("cuda:0")
    comm.world_size = 8
    comm.rank = 0
    comm.workspace = None
    comm.dtype = None
    comm.widths = frozenset()
    comm.ag_envelope = {}
    comm.max_rows = {}
    return comm


def test_all_gather_setup_tunes_graph_batches_and_a_ladder_up_to_the_largest_shard(
    monkeypatch, tmp_path
):
    workspace = Mock()
    factory = Mock(return_value=workspace)
    monkeypatch.setattr(
        pcie_ipc,
        "flashinfer_comm",
        SimpleNamespace(PcieIpcAllGatherWorkspace=factory),
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())

    comm = _uninitialized_ag_comm()
    cache = tmp_path / "tp8.json"
    # 7 BF16 columns are not whole 16-byte packs. With TP8's 4 MiB VRAM safety
    # cap (2,097,152 bf16 elems) and no pynccl calibration, 16160 fits 129 rows
    # (129 * 16160 = 2,084,640 <= 2,097,152); 640 takes all 140 rows.
    comm.setup(
        widths={16160, 640, 7},
        dtype=torch.bfloat16,
        capture_sizes=[24, 6, 140, 12],
        tune_cache=cache,
    )

    factory.assert_called_once_with(
        group=comm.group,
        max_numel=129 * 16160,
        dtype=torch.bfloat16,
        # Log-spaced ladder plus graph endpoints up to max_rows.
        tune_batches=(
            1,
            2,
            4,
            6,
            8,
            12,
            16,
            24,
            32,
            48,
            64,
            96,
            128,
            140,
        ),
        tune_cache=str(cache),
    )
    workspace.tune.assert_called_once_with([640, 16160])
    assert comm.widths == {640, 16160} and comm.max_rows == {640: 140, 16160: 129}

    # TP4 stays on the 2 MiB VRAM safety cap (1,048,576 bf16 elems -> 64 rows).
    factory.reset_mock()
    comm_tp4 = _uninitialized_ag_comm()
    comm_tp4.world_size = 4
    comm_tp4.setup(
        widths={16160, 640},
        dtype=torch.bfloat16,
        capture_sizes=[24, 6, 72, 12],
        tune_cache=tmp_path / "tp4.json",
    )
    assert factory.call_args.kwargs["max_numel"] == 64 * 16160
    assert comm_tp4.max_rows == {640: 72, 16160: 64}


def test_envelope_calibration_persists_caches_and_invalidates_on_nccl_env(
    monkeypatch, tmp_path
):
    """Startup calibration locates exact crossover, caches to disk, and
    invalidates when NCCL env or topology changes."""
    monkeypatch.delenv("NCCL_P2P_LEVEL", raising=False)
    monkeypatch.delenv("NCCL_NET_DISABLE_INTRA", raising=False)
    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())

    def _make_ws(**_kw):
        ws = Mock()
        ws.placement_fingerprint = "fp-dual-socket-6000d"
        ws.ordered_4plus4 = True
        ws.profile = "rootcplx"
        ws.ce_slow_hops = 0b10001000
        ws.supports.return_value = True
        return ws

    monkeypatch.setattr(
        pcie_ipc,
        "flashinfer_comm",
        SimpleNamespace(
            PcieIpcAllReduceWorkspace=Mock(side_effect=_make_ws),
            PcieIpcAllGatherWorkspace=Mock(side_effect=_make_ws),
            PcieIpcReduceScatterWorkspace=Mock(side_effect=_make_ws),
        ),
    )
    monkeypatch.setattr(pcie_ipc, "_pcie_ipc_ag_rs_available", True)

    # Simulate a realistic dual-socket crossover:
    # - AR beats PyNccl up to 144 rows at width=5120
    # - RS beats PyNccl up to 64 rows at width=4096, 128 rows at width=2048
    # - AG beats PyNccl up to 56 rows at width=4608
    timer_calls = 0

    def _fake_timer(fn, _dev):
        nonlocal timer_calls
        timer_calls += 1
        fn()
        # Inspect the last call recorded on either workspace or pynccl_comm.
        return last_latency["us"]

    last_latency = {"us": 0.0}

    def _bind_latencies(ws_ar, ws_rs, ws_ag, pynccl):
        def _ar_ipc(inp, out=None):
            last_latency["us"] = 80.0 if inp.shape[0] <= 144 else 160.0

        def _ar_nccl(inp, out):
            last_latency["us"] = 100.0

        def _rs_ipc(inp, out=None):
            local_rows = inp.shape[0] // 8
            cutoff = 128 if inp.shape[1] == 2048 else 64
            last_latency["us"] = 25.0 if local_rows <= cutoff else 140.0

        def _rs_nccl(out, inp):
            last_latency["us"] = 90.0

        def _ag_ipc(inp, out=None):
            last_latency["us"] = 20.0 if inp.shape[0] <= 56 else 130.0

        def _ag_nccl(out, inp):
            last_latency["us"] = 80.0

        ws_ar.all_reduce.side_effect = _ar_ipc
        ws_rs.reduce_scatter.side_effect = _rs_ipc
        ws_ag.all_gather.side_effect = _ag_ipc
        pynccl.all_reduce.side_effect = _ar_nccl
        pynccl.reduce_scatter.side_effect = _rs_nccl
        pynccl.all_gather.side_effect = _ag_nccl

    ar_ws, rs_ws, ag_ws = _make_ws(), _make_ws(), _make_ws()
    pynccl = Mock(disabled=False)
    _bind_latencies(ar_ws, rs_ws, ag_ws, pynccl)
    monkeypatch.setattr(
        pcie_ipc,
        "flashinfer_comm",
        SimpleNamespace(
            PcieIpcAllReduceWorkspace=Mock(return_value=ar_ws),
            PcieIpcReduceScatterWorkspace=Mock(return_value=rs_ws),
            PcieIpcAllGatherWorkspace=Mock(return_value=ag_ws),
        ),
    )

    ar_cache = tmp_path / "pcie_ipc_allreduce_tp_0-1-2-3-4-5-6-7.json"
    ag_cache = tmp_path / "pcie_ipc_tp_allgather_0-1-2-3-4-5-6-7.json"
    ar = _uninitialized_comm()
    ar.world_size = 8
    ar.device = torch.device("cpu")
    ar.setup(
        hidden_dim=5120,
        dtype=torch.bfloat16,
        capture_sizes=[1, 8, 32, 64, 80, 128, 144, 192, 256],
        tune_cache=ar_cache,
        rs_widths={2048, 4096},
        pynccl_comm=pynccl,
        envelope_timer=_fake_timer,
    )
    assert ar.ar_max_rows == {5120: 144}
    assert ar.rs_max_rows == {2048: 128, 4096: 64}
    assert envelope_cache_path(ar_cache).is_file()

    ag = _uninitialized_ag_comm()
    ag.device = torch.device("cpu")
    ag.setup(
        widths={4608},
        dtype=torch.bfloat16,
        capture_sizes=[1, 8, 16, 32, 48, 56, 64, 80, 128],
        tune_cache=ag_cache,
        pynccl_comm=pynccl,
        envelope_timer=_fake_timer,
    )
    assert ag.max_rows == {4608: 56}
    assert envelope_cache_path(ag_cache).is_file()
    assert timer_calls > 0

    # Second run with identical environment hits disk cache with ZERO timer calls.
    calls_before_hit = timer_calls
    ar2 = _uninitialized_comm()
    ar2.world_size = 8
    ar2.device = torch.device("cpu")
    ar2.setup(
        hidden_dim=5120,
        dtype=torch.bfloat16,
        capture_sizes=[1, 8, 32, 64, 80, 128, 144, 192, 256],
        tune_cache=ar_cache,
        rs_widths={2048, 4096},
        pynccl_comm=pynccl,
        envelope_timer=_fake_timer,
    )
    assert timer_calls == calls_before_hit
    assert ar2.ar_max_rows == {5120: 144}
    assert ar2.rs_max_rows == {2048: 128, 4096: 64}

    # Changing NCCL_P2P_LEVEL invalidates the cache and triggers fresh calibration.
    monkeypatch.setenv("NCCL_P2P_LEVEL", "SYS")
    ag2 = _uninitialized_ag_comm()
    ag2.device = torch.device("cpu")
    ag2.setup(
        widths={4608},
        dtype=torch.bfloat16,
        capture_sizes=[1, 8, 16, 32, 48, 56, 64, 80, 128],
        tune_cache=ag_cache,
        pynccl_comm=pynccl,
        envelope_timer=_fake_timer,
    )
    assert timer_calls > calls_before_hit
    assert ag2.max_rows == {4608: 56}


def test_envelope_decision_handles_non_monotonic_pockets_and_all_loss():
    all_loss = EnvelopeDecision.from_points([(1, False), (16, False), (64, False)])
    assert all_loss.max_winning_rows == 0
    assert not any(all_loss.allows(r) for r in (0, 1, 16, 64))

    pocket = EnvelopeDecision.from_points(
        [(1, False), (8, True), (64, True), (80, False)]
    )
    assert pocket.max_winning_rows == 64
    assert not pocket.allows(1)
    assert not pocket.allows(2)
    assert pocket.allows(6)
    assert pocket.allows(8)
    assert pocket.allows(64)
    assert not pocket.allows(65)
    assert not pocket.allows(80)

    probes = select_probe_buckets(list(range(1, 257)), 128, max_points=10)
    assert probes[0] == 1 and probes[-1] == 128 and len(probes) <= 10


def test_all_gather_widths_include_modules_that_gather_their_own_shards():
    class Gathering(torch.nn.Module):
        tp_all_gather_width = 768

    model = torch.nn.Sequential(Gathering(), torch.nn.Linear(2, 2))
    assert pcie_ipc.all_gather_widths([model]) == {768}


def test_all_gather_widths_convert_other_shard_dtypes():
    """int32 index rows count in workspace elements; rows that are not whole
    workspace elements are left to NCCL."""

    class Indices(torch.nn.Module):
        tp_all_gather_width = 512
        tp_all_gather_dtype = torch.int32

    class Bytes(torch.nn.Module):
        tp_all_gather_width = 3
        tp_all_gather_dtype = torch.uint8

    model = torch.nn.Sequential(Indices(), Bytes())
    assert pcie_ipc.all_gather_widths([model], torch.bfloat16) == {1024}


def test_width_discovery_covers_sp_and_dcp_callsites():
    from vllm.v1.attention.ops.dcp import MLADCPManager

    mgr = MLADCPManager.__new__(MLADCPManager)
    mgr.__dict__.update(
        group=SimpleNamespace(world_size=8),
        num_heads=8,
        query_head_dim=576,
        output_head_dim=512,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        query_gather=object(),
        direct_query_gather_max_tokens=0,
        use_a2a=False,
        use_pcp=False,
    )

    class FakeAttn(torch.nn.Module):
        tp_all_gather_widths = (2624, 2784)
        dcp_prefill_all_gather_widths = ((416, torch.uint8),)
        dcp_manager = mgr

    class FakeIdx(torch.nn.Module):
        dcp_all_gather_widths = ((4096, torch.float32),)
        dcp_prefill_all_gather_widths = (
            (2048, torch.bfloat16),
            (2048, torch.int32),
        )

    model = torch.nn.Sequential(FakeAttn(), FakeIdx())
    assert pcie_ipc.all_gather_widths([model], torch.bfloat16) == {2624, 2784}
    assert pcie_ipc.all_gather_widths([model], torch.bfloat16, include_dcp=True) == {
        128,
        208,
        2048,
        2624,
        2784,
        4096,
        4608,
        8192,
    }
    assert pcie_ipc.all_gather_widths(
        [model], torch.bfloat16, include_dcp=True, include_dcp_prefill=False
    ) == {128, 2624, 2784, 4608, 8192}
    assert pcie_ipc.dcp_reduce_scatter_widths([model], torch.bfloat16) == {4096}
    assert pcie_ipc.dcp_reduce_scatter_widths([model], torch.float16) == set()
    mgr.use_a2a = True
    assert mgr.dcp_all_gather_widths == ((4608, torch.bfloat16),)
    assert mgr.dcp_reduce_scatter_widths == ()


@pytest.mark.parametrize(
    ("shape", "dtype", "expected"),
    [
        ((5, 16160), torch.bfloat16, True),
        ((3, 16160), torch.bfloat16, True),
        ((6, 16160), torch.bfloat16, False),
        ((6, 2048), torch.bfloat16, False),
        ((6, 16160), torch.float32, False),
    ],
)
def test_all_gather_takes_tuned_widths_up_to_the_tuned_rows(shape, dtype, expected):
    comm = _uninitialized_ag_comm()
    comm.workspace = Mock()
    comm.dtype = torch.bfloat16
    comm.widths = frozenset({16160})
    comm.max_rows = {16160: 5}
    inp = SimpleNamespace(
        is_cuda=True,
        is_contiguous=lambda: True,
        dim=lambda: len(shape),
        shape=shape,
        dtype=dtype,
        data_ptr=lambda: 256,
    )

    assert comm.should_use(inp) is expected


def test_all_gather_moves_other_dtypes_as_workspace_elements():
    """An int32 shard whose rows are a tuned bf16 width is gathered bit for
    bit through the bf16 workspace."""
    comm = _uninitialized_ag_comm()
    comm.world_size = 2
    comm.dtype = torch.bfloat16
    comm.widths = frozenset({1024})
    comm.max_rows = {1024: 8}
    shards = [torch.randint(-1, 1 << 20, (3, 512), dtype=torch.int32) for _ in range(2)]
    comm.workspace = Mock()
    comm.workspace.all_gather.side_effect = lambda inp, config: torch.cat(
        [shard.view(torch.bfloat16) for shard in shards]
    )
    inp = SimpleNamespace(
        is_cuda=True,
        is_contiguous=lambda: True,
        dim=lambda: 2,
        shape=(3, 512),
        dtype=torch.int32,
        data_ptr=lambda: 256,
    )
    assert comm.should_use(inp)
    assert not comm.should_use(SimpleNamespace(**{**vars(inp), "shape": (3, 511)}))

    out = comm.all_gather(shards[0])

    assert out.dtype == torch.int32
    assert torch.equal(out, torch.cat(shards))
    (shard,), _ = comm.workspace.tuned_launch_config.call_args
    assert shard.dtype == torch.bfloat16 and shard.shape == (3, 1024)


def test_cuda_all_gather_takes_the_hidden_width_workspace():
    """A hidden-width shard gathered through the generic path uses the
    sequence-parallel workspace, like `tp_all_gather`."""
    communicator = cuda_communicator.CudaCommunicator.__new__(
        cuda_communicator.CudaCommunicator
    )
    communicator.world_size = 4
    communicator.pcie_dma_ring = None
    communicator.pynccl_comm = Mock(disabled=False)
    communicator.fi_pcie_ipc_ag_comm = Mock()
    communicator.fi_pcie_ipc_ar_comm = Mock()
    communicator.fi_pcie_ipc_ar_comm.should_use_all_gather.return_value = True
    gathered = torch.arange(4 * 6 * 8, dtype=torch.float32).view(24, 8)
    communicator.fi_pcie_ipc_ar_comm.all_gather.return_value = gathered

    communicator.pcie = PcieCollectiveRouter(
        communicator.world_size,
        communicator.pcie_dma_ring,
        communicator.fi_pcie_ipc_ar_comm,
        communicator.fi_pcie_ipc_ag_comm,
    )
    out = communicator.all_gather(torch.zeros(6, 8), dim=0)

    torch.testing.assert_close(out, gathered, rtol=0, atol=0)
    communicator.fi_pcie_ipc_ag_comm.should_use.assert_not_called()
    communicator.pynccl_comm.all_gather.assert_not_called()


def test_cuda_all_gather_lays_out_pcie_ipc_gather_like_nccl():
    """The rank-major PCIe IPC gather of `[rows, width]` shards becomes the
    same `[rows, world * width]` tensor as the NCCL path."""
    world, rows, width = 4, 3, 8
    shards = [
        torch.full((rows, width), float(r)) + torch.arange(rows)[:, None] / 10
        for r in range(world)
    ]
    communicator = cuda_communicator.CudaCommunicator.__new__(
        cuda_communicator.CudaCommunicator
    )
    communicator.world_size = world
    communicator.pcie_dma_ring = None
    communicator.pynccl_comm = Mock(disabled=False)
    communicator.fi_pcie_ipc_ar_comm = None
    communicator.fi_pcie_ipc_ag_comm = Mock()
    communicator.fi_pcie_ipc_ag_comm.should_use.return_value = True
    communicator.fi_pcie_ipc_ag_comm.all_gather.return_value = torch.cat(shards)

    communicator.pcie = PcieCollectiveRouter(
        communicator.world_size,
        communicator.pcie_dma_ring,
        communicator.fi_pcie_ipc_ar_comm,
        communicator.fi_pcie_ipc_ag_comm,
    )
    out = communicator.all_gather(shards[0], dim=-1)

    torch.testing.assert_close(out, torch.cat(shards, dim=-1), rtol=0, atol=0)
    communicator.pynccl_comm.all_gather.assert_not_called()


def test_time_cuda_op_cudagraph_captures_burst_replays_and_returns_mean_us(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events_log: list[str] = []
    default_stream = SimpleNamespace(name="default")
    created_streams: list[Any] = []

    class _FakeStream:
        def __init__(self, device=None):
            self.device = device
            self.waited_on: list[Any] = []
            created_streams.append(self)

        def wait_stream(self, other):
            self.waited_on.append(other)

    @contextmanager
    def _fake_stream_ctx(s):
        events_log.append(f"enter_stream:{s is default_stream}")
        try:
            yield
        finally:
            events_log.append("exit_stream")

    replay_count = 0
    reset_count = 0

    class _FakeGraph:
        def replay(self):
            nonlocal replay_count
            replay_count += 1
            events_log.append("replay")

        def reset(self):
            nonlocal reset_count
            reset_count += 1
            events_log.append("reset")

    captured_calls: list[tuple[Any, Any]] = []

    @contextmanager
    def _fake_graph_ctx(graph, pool=None, stream=None):
        captured_calls.append((pool, stream))
        events_log.append("capture_begin")
        try:
            yield
        finally:
            events_log.append("capture_end")

    # 8-op burst durations in ms -> per-op samples: [40, 20, 30, 90, 25] us
    # mean = 41.0 us (median would be 30.0 us).
    elapsed_ms = iter([0.32, 0.16, 0.24, 0.72, 0.20])
    recorded_streams: list[Any] = []

    class _FakeEvent:
        def __init__(self, enable_timing: bool = False):
            self.enable_timing = enable_timing

        def record(self, stream=None):
            recorded_streams.append(stream)

        def elapsed_time(self, _other) -> float:
            return next(elapsed_ms)

    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: default_stream)
    monkeypatch.setattr(torch.cuda, "default_stream", lambda _d=None: default_stream)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph", _fake_graph_ctx)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda _d=None: None)

    fn_calls = 0

    def _fn():
        nonlocal fn_calls
        fn_calls += 1
        events_log.append("fn")

    assert _DEFAULT_CUDAGRAPH_BURST_OPS == 8
    mean_us = time_cuda_op_cudagraph(
        _fn,
        torch.device("cuda:0"),
        warmup=3,
        replay_warmup=2,
        iters=5,
    )

    assert mean_us == pytest.approx(41.0)
    assert len(created_streams) == 1
    assert created_streams[0].waited_on == [default_stream]
    # 3 eager warmups + 8 default burst capture calls
    assert fn_calls == 3 + _DEFAULT_CUDAGRAPH_BURST_OPS
    # 2 replay warmups + 5 timed replays
    assert replay_count == 7
    assert reset_count == 1
    assert captured_calls == [(None, created_streams[0])]
    assert all(s is created_streams[0] for s in recorded_streams)
    assert len(recorded_streams) == 10
    assert events_log[: 6 + _DEFAULT_CUDAGRAPH_BURST_OPS] == [
        "enter_stream:False",
        "fn",
        "fn",
        "fn",
        "capture_begin",
        *(["fn"] * _DEFAULT_CUDAGRAPH_BURST_OPS),
        "capture_end",
    ]
    assert events_log[-2:] == ["reset", "exit_stream"]

    # Explicit capture_stream, graph_pool, and custom burst_ops are honored.
    explicit = SimpleNamespace(name="explicit")
    pool = (0, 42)
    events_log.clear()
    # 4-op burst durations in ms -> per-op samples: [50, 10, 20] us -> mean = 80/3 us.
    elapsed_ms = iter([0.20, 0.04, 0.08])
    mean2 = time_cuda_op_cudagraph(
        _fn,
        torch.device("cuda:0"),
        warmup=1,
        replay_warmup=1,
        iters=3,
        burst_ops=4,
        capture_stream=explicit,  # type: ignore[arg-type]
        graph_pool=pool,
    )
    assert mean2 == pytest.approx(80.0 / 3.0)
    assert reset_count == 2
    assert len(created_streams) == 1
    assert captured_calls[-1] == (pool, explicit)
    cap_start = events_log.index("capture_begin")
    cap_end = events_log.index("capture_end")
    assert events_log[cap_start + 1 : cap_end] == ["fn"] * 4

    for bad_burst in (0, -1, False, True):
        with pytest.raises(ValueError, match="burst_ops"):
            time_cuda_op_cudagraph(
                _fn,
                torch.device("cuda:0"),
                burst_ops=bad_burst,  # type: ignore[arg-type]
            )


def test_timers_use_fmean_to_penalize_bimodal_tail_spikes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both `time_cuda_op` and `time_cuda_op_cudagraph` aggregate with `fmean`
    so a bimodal candidate with tail collapses scores slower than a steady
    competitor with a slightly higher median."""
    stream = SimpleNamespace(name="non_default")
    sample_iter: Iterator[float] = iter(())

    class _FakeGraph:
        def replay(self):
            pass

        def reset(self):
            pass

    @contextmanager
    def _noop_ctx(*_args, **_kwargs):
        yield

    class _FakeEvent:
        def __init__(self, enable_timing: bool = False):
            self.enable_timing = enable_timing

        def record(self, _stream=None):
            pass

        def elapsed_time(self, _other) -> float:
            return next(sample_iter)

    monkeypatch.setattr(torch.cuda, "stream", _noop_ctx)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: stream)
    monkeypatch.setattr(torch.cuda, "default_stream", lambda _d=None: object())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph", _noop_ctx)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda _d=None: None)

    # Bimodal candidate: 12 fast samples (90 us) + 3 tail collapses (470 us).
    # median = 90 us < 110 us steady competitor, but fmean = 166 us > 110 us.
    bimodal_per_op_ms = [0.09] * 12 + [0.47] * 3
    steady_per_op_ms = [0.11] * 15
    dev = torch.device("cuda:0")

    sample_iter = iter(bimodal_per_op_ms)
    eager_bimodal = time_cuda_op(lambda: None, dev, warmup=0, iters=15)
    sample_iter = iter(steady_per_op_ms)
    eager_steady = time_cuda_op(lambda: None, dev, warmup=0, iters=15)
    assert eager_bimodal == pytest.approx(166.0)
    assert eager_steady == pytest.approx(110.0)
    assert eager_bimodal > eager_steady

    burst = _DEFAULT_CUDAGRAPH_BURST_OPS
    sample_iter = iter(ms * burst for ms in bimodal_per_op_ms)
    cg_bimodal = time_cuda_op_cudagraph(
        lambda: None, dev, warmup=0, replay_warmup=0, iters=15, burst_ops=burst
    )
    sample_iter = iter(ms * burst for ms in steady_per_op_ms)
    cg_steady = time_cuda_op_cudagraph(
        lambda: None, dev, warmup=0, replay_warmup=0, iters=15, burst_ops=burst
    )
    assert cg_bimodal == pytest.approx(166.0)
    assert cg_steady == pytest.approx(110.0)
    assert cg_bimodal > cg_steady


def test_envelope_and_strategy_cache_schema_v4_invalidates_v3(tmp_path) -> None:
    """`ENVELOPE_CACHE_SCHEMA_VERSION == 4` auto-invalidates stale v3 disk
    entries (calibrated with all-zero buffers) for both
    `calibrate_pcie_ipc_envelope` and `calibrate_strategy_curve`."""
    import json

    assert ENVELOPE_CACHE_SCHEMA_VERSION == 4
    dev = torch.device("cpu")
    env_sig = build_env_signature(dev, 8, None)

    # 1. Seed a stale v3 envelope cache entry claiming IPC wins up to 256 rows.
    tune_cache = tmp_path / "pcie_ipc_allreduce_tp_8.json"
    env_cache = envelope_cache_path(tune_cache)
    buckets = [8, 64, 128, 192, 256]
    v3_env_key = {
        "schema_version": 3,
        "op_kind": "all_reduce",
        **env_sig,
        "dtype": str(torch.bfloat16),
        "width": 5120,
        "capture_buckets": buckets,
        "baseline": "nccl",
        "timing_mode": "cudagraph",
    }
    v3_env_id = make_cache_entry_id("all_reduce_w5120", v3_env_key)
    env_cache.write_text(
        json.dumps(
            {
                v3_env_id: {
                    "key": v3_env_key,
                    "points": [[r, True] for r in buckets],
                    "max_winning_rows": 256,
                }
            }
        ),
        encoding="utf-8",
    )

    env_timer_calls = 0

    def _env_timer(fn: Callable[[], float], _dev: torch.device) -> float:
        nonlocal env_timer_calls
        env_timer_calls += 1
        return fn()

    def _make_ipc(r: int, _w: int) -> Callable[[], float]:
        return lambda: 80.0 if r <= 64 else 180.0

    def _make_nccl(_r: int, _w: int) -> Callable[[], float]:
        return lambda: 110.0

    decisions = calibrate_pcie_ipc_envelope(
        op_kind="all_reduce",
        widths_to_candidates={5120: buckets},
        dtype=torch.bfloat16,
        world_size=8,
        rank=0,
        device=dev,
        tune_group=None,
        tune_cache=tune_cache,
        workspace=None,
        make_ipc_fn=_make_ipc,
        make_nccl_fn=_make_nccl,
        timer=_env_timer,
        baseline="nccl",
        timing_mode="cudagraph",
    )
    assert env_timer_calls > 0
    assert decisions[5120].max_winning_rows == 64

    saved_env = json.loads(env_cache.read_text(encoding="utf-8"))
    v4_env_entries = [
        v for v in saved_env.values() if v.get("key", {}).get("schema_version") == 4
    ]
    assert len(v4_env_entries) == 1
    assert v4_env_entries[0]["max_winning_rows"] == 64

    # Subsequent call hits the persisted v4 entry with zero timer calls.
    calls_before_hit = env_timer_calls
    decisions2 = calibrate_pcie_ipc_envelope(
        op_kind="all_reduce",
        widths_to_candidates={5120: buckets},
        dtype=torch.bfloat16,
        world_size=8,
        rank=0,
        device=dev,
        tune_group=None,
        tune_cache=tune_cache,
        workspace=None,
        make_ipc_fn=_make_ipc,
        make_nccl_fn=_make_nccl,
        timer=_env_timer,
        baseline="nccl",
        timing_mode="cudagraph",
    )
    assert env_timer_calls == calls_before_hit
    assert decisions2[5120].max_winning_rows == 64

    # 2. Seed a stale v3 strategy curve entry (e.g. pcie_dma_ring_*.json)
    # claiming dma_ring wins every point.
    dma_cache = tmp_path / "pcie_dma_ring_tp_0-1-2-3-4-5-6-7.json"
    pts = [1 << 20, 2 << 20, 4 << 20]
    v3_dma_key = {
        "schema_version": 3,
        "op_kind": "dma_ring_all_reduce",
        **env_sig,
        "timing_mode": "cudagraph",
        "candidates": ["dma_ring", "nccl"],
        "points": pts,
    }
    v3_dma_id = make_cache_entry_id("dma_ring_all_reduce", v3_dma_key)
    dma_cache.write_text(
        json.dumps(
            {
                v3_dma_id: {
                    "key": v3_dma_key,
                    "curve": [[p, "dma_ring"] for p in pts],
                }
            }
        ),
        encoding="utf-8",
    )

    dma_timer_calls = 0

    def _dma_timer(fn: Callable[[], float], _dev: torch.device) -> float:
        nonlocal dma_timer_calls
        dma_timer_calls += 1
        return fn()

    def _make_dma(p: int) -> Callable[[], float]:
        return lambda: 145.0 if p < (4 << 20) else 120.0

    def _make_dma_nccl(_p: int) -> Callable[[], float]:
        return lambda: 135.0

    curve = calibrate_strategy_curve(
        op_kind="dma_ring_all_reduce",
        points=pts,
        candidates={
            "dma_ring": _make_dma,
            "nccl": _make_dma_nccl,
        },
        key_fields={**env_sig, "timing_mode": "cudagraph"},
        rank=0,
        world_size=8,
        device=dev,
        tune_group=None,
        cache_file=dma_cache,
        timer=_dma_timer,
    )
    assert curve is not None
    assert dma_timer_calls > 0
    assert curve.lookup(2 << 20) == "nccl"
    assert curve.lookup(4 << 20) == "dma_ring"

    saved_dma = json.loads(dma_cache.read_text(encoding="utf-8"))
    v4_dma_entries = [
        v for v in saved_dma.values() if v.get("key", {}).get("schema_version") == 4
    ]
    assert len(v4_dma_entries) == 1
    assert v4_dma_entries[0]["curve"] == [
        [1 << 20, "nccl"],
        [2 << 20, "nccl"],
        [4 << 20, "dma_ring"],
    ]


def test_envelope_cache_invalidates_on_fi_tune_version_bump(
    monkeypatch, tmp_path
) -> None:
    """`build_env_signature` keys on FlashInfer's PCIe IPC tune version so
    upgrades auto-invalidate cached envelopes, and falls back cleanly when the
    workspace does not expose `tune_version`."""
    import sys
    from types import ModuleType

    dev = torch.device("cpu")
    ws_old = SimpleNamespace(tune_version=(7, 9))
    ws_new = SimpleNamespace(tune_version=(8, 10))

    sig_old = build_env_signature(dev, 8, None, ws_old)
    sig_new = build_env_signature(dev, 8, None, ws_new)
    assert sig_old["fi_tune_version"] == "7.9"
    assert sig_new["fi_tune_version"] == "8.10"
    assert make_cache_entry_id("all_reduce_w5120", sig_old) != make_cache_entry_id(
        "all_reduce_w5120", sig_new
    )

    tune_cache = tmp_path / "pcie_ipc_allreduce_tp_8.json"
    buckets = [8, 64, 128, 192]
    timer_calls = 0

    def _timer(fn: Callable[[], float], _dev: torch.device) -> float:
        nonlocal timer_calls
        timer_calls += 1
        return fn()

    # Calibrate under tune_version=(7, 9), then verify hit on repeat and miss
    # once workspace.tune_version bumps to (8, 10).
    dec_old = calibrate_pcie_ipc_envelope(
        op_kind="all_reduce",
        widths_to_candidates={5120: buckets},
        dtype=torch.bfloat16,
        world_size=8,
        rank=0,
        device=dev,
        tune_group=None,
        tune_cache=tune_cache,
        workspace=ws_old,
        make_ipc_fn=lambda r, _w: lambda: 80.0 if r <= 64 else 180.0,
        make_nccl_fn=lambda _r, _w: lambda: 110.0,
        timer=_timer,
    )
    assert timer_calls > 0
    assert dec_old[5120].max_winning_rows == 64

    calls_after_old = timer_calls
    dec_old_hit = calibrate_pcie_ipc_envelope(
        op_kind="all_reduce",
        widths_to_candidates={5120: buckets},
        dtype=torch.bfloat16,
        world_size=8,
        rank=0,
        device=dev,
        tune_group=None,
        tune_cache=tune_cache,
        workspace=ws_old,
        make_ipc_fn=lambda _r, _w: lambda: 50.0,
        make_nccl_fn=lambda _r, _w: lambda: 110.0,
        timer=_timer,
    )
    assert timer_calls == calls_after_old
    assert dec_old_hit[5120].max_winning_rows == 64

    dec_new = calibrate_pcie_ipc_envelope(
        op_kind="all_reduce",
        widths_to_candidates={5120: buckets},
        dtype=torch.bfloat16,
        world_size=8,
        rank=0,
        device=dev,
        tune_group=None,
        tune_cache=tune_cache,
        workspace=ws_new,
        make_ipc_fn=lambda _r, _w: lambda: 50.0,
        make_nccl_fn=lambda _r, _w: lambda: 110.0,
        timer=_timer,
    )
    assert timer_calls > calls_after_old
    assert dec_new[5120].max_winning_rows == 192

    # Fallback when workspace lacks `tune_version` (or is a Mock): read from
    # `flashinfer.comm.pcie_ipc_tuning` when available, or "" when unavailable.
    fake_tuning = ModuleType("flashinfer.comm.pcie_ipc_tuning")
    fake_tuning.PCIE_IPC_TUNE_VERSION = 8  # type: ignore[attr-defined]
    fake_tuning._PCIE_IPC_MEMOP_TUNE_VERSION = 10  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "flashinfer.comm.pcie_ipc_tuning", fake_tuning)

    assert (
        build_env_signature(dev, 8, None, SimpleNamespace())["fi_tune_version"]
        == "8.10"
    )
    assert build_env_signature(dev, 8, None, Mock())["fi_tune_version"] == "8.10"

    monkeypatch.setitem(sys.modules, "flashinfer.comm.pcie_ipc_tuning", None)
    sig_no_fi = build_env_signature(dev, 8, None, SimpleNamespace())
    assert sig_no_fi["fi_tune_version"] == ""
    assert make_cache_entry_id("all_reduce_w5120", sig_no_fi).startswith(
        "all_reduce_w5120:"
    )


def _calibration_key() -> str:
    return make_cache_entry_id(
        "all_reduce_w5120", build_env_signature(torch.device("cpu"), 8, None)
    )


@pytest.mark.parametrize(
    "name, value",
    [
        ("NCCL_ALGO", "Tree"),
        ("NCCL_PROTO", "Simple"),
        ("NCCL_NVLS_ENABLE", "0"),
        ("NCCL_CUMEM_ENABLE", "1"),
        ("NCCL_MIN_NCHANNELS", "16"),
        ("NCCL_MAX_NCHANNELS", "4"),
        ("NCCL_P2P_LEVEL", "SYS"),
    ],
)
def test_calibration_cache_key_follows_nccl_settings(monkeypatch, name, value):
    """NCCL variables change the NCCL baseline that calibration measures, so
    they key its cache; NCCL's logging settings do not."""
    for var in list(os.environ):
        if var.startswith("NCCL_"):
            monkeypatch.delenv(var)
    monkeypatch.setenv("NCCL_ALGO", "Ring")
    monkeypatch.setenv("NCCL_PROTO", "LL,Simple")
    key = _calibration_key()
    assert _calibration_key() == key
    monkeypatch.setenv("NCCL_DEBUG", "INFO")
    monkeypatch.setenv("NCCL_DEBUG_SUBSYS", "COLL")
    assert _calibration_key() == key
    monkeypatch.setenv(name, value)
    assert _calibration_key() != key


def test_calibration_cache_key_follows_nccl_version(monkeypatch, request):
    """The NCCL library pynccl loads keys the cache; without one the version
    is empty."""

    class Nccl:
        version = "2.27.3"

        def ncclGetVersion(self) -> str:
            return self.version

    request.addfinalizer(pcie_ipc_envelope._nccl_version.cache_clear)
    monkeypatch.setattr(pynccl_wrapper, "NCCLLibrary", Nccl)
    pcie_ipc_envelope._nccl_version.cache_clear()
    key = _calibration_key()
    Nccl.version = "2.28.1"
    pcie_ipc_envelope._nccl_version.cache_clear()
    assert _calibration_key() != key

    def missing_library():
        raise OSError("libnccl.so.2: cannot open shared object file")

    monkeypatch.setattr(pynccl_wrapper, "NCCLLibrary", missing_library)
    pcie_ipc_envelope._nccl_version.cache_clear()
    assert build_env_signature(torch.device("cpu"), 8, None)["nccl_version"] == ""


def test_pcie_ipc_rs_codec_int8_wiring_and_fallbacks(monkeypatch, tmp_path):
    """KernelConfig.pcie_ipc_rs_codec='int8' forwards codec='int8' with an
    isolated cache on TP8 BF16 and falls back to native precision when
    unsupported."""
    from pydantic import ValidationError

    from vllm.config.kernel import KernelConfig

    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
    monkeypatch.setattr(pcie_ipc, "_pcie_ipc_ag_rs_available", True)

    def _run_setup(
        *,
        rs_codec: str,
        world_size: int = 8,
        dtype: torch.dtype = torch.bfloat16,
        fi_supports_int8: bool = True,
        batch_invariant: bool = False,
    ) -> tuple[pcie_ipc.FlashInferPcieIpcAllReduce, dict[str, Any]]:
        monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1" if batch_invariant else "0")

        captured_rs_kwargs: dict[str, Any] = {}

        def _make_ar_ag(**_kw):
            return Mock(ordered_4plus4=True, supports=Mock(return_value=True))

        def _make_rs(**kw):
            captured_rs_kwargs.update(kw)
            return Mock(
                ordered_4plus4=True,
                int8_enabled=kw.get("codec") == "int8",
                supports=Mock(return_value=True),
            )

        rs_cls: Any = Mock(side_effect=_make_rs)
        if fi_supports_int8:
            rs_cls.SUPPORTED_CODECS = ("native", "bf16", "int8")

        monkeypatch.setattr(
            pcie_ipc,
            "flashinfer_comm",
            SimpleNamespace(
                PcieIpcAllReduceWorkspace=Mock(side_effect=_make_ar_ag),
                PcieIpcAllGatherWorkspace=Mock(side_effect=_make_ar_ag),
                PcieIpcReduceScatterWorkspace=rs_cls,
            ),
        )

        comm = _uninitialized_comm()
        comm.world_size = world_size
        comm.ag_rs_requested = True
        comm._requested_rs_codec = rs_codec
        comm.setup(
            hidden_dim=6144,
            dtype=dtype,
            capture_sizes=[8, 64, 88, 96],
            tune_cache=tmp_path / f"pcie_ipc_allreduce_tp_{world_size}.json",
        )
        return comm, captured_rs_kwargs

    # 1. Default bf16: no codec kwarg, standard reducescatter cache.
    assert KernelConfig().pcie_ipc_rs_codec == "bf16"
    comm, kwargs = _run_setup(rs_codec="bf16")
    assert comm.rs_codec == "bf16"
    assert "codec" not in kwargs
    assert kwargs["tune_cache"].endswith("pcie_ipc_reducescatter_tp_8.json")

    # 2. Opt-in int8 (case-insensitive) on TP8 BF16 forwards codec='int8'
    #    and isolates the tune/envelope cache path.
    for raw_codec in ("int8", "INT8"):
        cfg = KernelConfig(pcie_ipc_rs_codec=raw_codec)  # type: ignore[arg-type]
        assert cfg.pcie_ipc_rs_codec == "int8"
        comm, kwargs = _run_setup(rs_codec=cfg.pcie_ipc_rs_codec)
        assert comm.rs_codec == "int8"
        assert kwargs["codec"] == "int8"
        assert kwargs["tune_cache"].endswith("pcie_ipc_reducescatter_int8_tp_8.json")

    # 3. Older FlashInfer without INT8 RS falls back cleanly to bf16.
    comm, kwargs = _run_setup(rs_codec="int8", fi_supports_int8=False)
    assert comm.rs_codec == "bf16"
    assert "codec" not in kwargs
    assert kwargs["tune_cache"].endswith("pcie_ipc_reducescatter_tp_8.json")

    # 4. Non-TP8 falls back to bf16.
    comm, kwargs = _run_setup(rs_codec="int8", world_size=4)
    assert comm.rs_codec == "bf16"
    assert "codec" not in kwargs

    # 5. Non-BF16 dtype falls back to bf16.
    comm, kwargs = _run_setup(rs_codec="int8", dtype=torch.float16)
    assert comm.rs_codec == "bf16"
    assert "codec" not in kwargs

    # 6. VLLM_BATCH_INVARIANT disables INT8 RS.
    comm, kwargs = _run_setup(rs_codec="int8", batch_invariant=True)
    assert comm.rs_codec == "bf16"
    assert "codec" not in kwargs

    # 7. Invalid KernelConfig choice fails fast.
    with pytest.raises(ValidationError):
        KernelConfig(pcie_ipc_rs_codec="fp8")  # type: ignore[arg-type]


def test_pcie_ipc_leaves_dbo_steps_to_other_backends(monkeypatch):
    """A workspace serves the one stream it was set up on, while microbatches
    hand their collectives to the DBO comm stream."""
    from vllm.v1.worker import ubatching

    ar = _uninitialized_comm()
    ar.hidden_dim = 4096
    ar.widths = frozenset({4096})
    ar.dtype = torch.bfloat16
    ar.workspace = Mock()
    ar.workspace.supports.return_value = True
    ag = _uninitialized_ag_comm()
    ag.workspace = Mock()
    ag.dtype = torch.bfloat16
    ag.widths = frozenset({4096})
    ag.max_rows = {4096: 16}
    inp = SimpleNamespace(
        is_cuda=True,
        is_contiguous=lambda: True,
        dim=lambda: 2,
        shape=(16, 4096),
        dtype=torch.bfloat16,
        data_ptr=lambda: 256,
    )
    assert ar.should_use(inp) and ag.should_use(inp)
    monkeypatch.setattr(ubatching, "_THREAD_ID_TO_CONTEXT", {threading.get_ident(): 0})
    monkeypatch.setattr(ubatching, "_CURRENT_CONTEXTS", [Mock()])
    assert not ar.should_use(inp) and not ag.should_use(inp)


def test_envelope_times_against_the_ring_where_it_runs(monkeypatch, tmp_path):
    """Where the DMA ring takes a gather, PCIe IPC must beat the ring, not
    NCCL; the baseline keys the cache."""
    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
    latency_us: dict[str, float] = {}
    workspace = Mock()
    workspace.supports.return_value = True
    workspace.all_gather.side_effect = lambda inp, out=None, config=None: (
        latency_us.__setitem__("last", 20.0 if inp.shape[0] <= 48 else 90.0)
    )
    monkeypatch.setattr(
        pcie_ipc,
        "flashinfer_comm",
        SimpleNamespace(PcieIpcAllGatherWorkspace=Mock(return_value=workspace)),
    )
    pynccl = Mock(disabled=False)
    pynccl.all_gather.side_effect = lambda out, inp: latency_us.__setitem__(
        "last", 80.0
    )
    ring = Mock(disabled=False, sharded_min_bytes=1, curves={})
    ring.supports_sharded.side_effect = lambda inp, full, **kw: inp.shape[0] >= 16
    ring.all_gather.side_effect = lambda inp, out=None: latency_us.__setitem__(
        "last", 15.0
    )
    ring.dispatch_signature.return_value = "dma_ring:test"

    def timer(fn, _device):
        fn()
        return latency_us["last"]

    def calibrate(dma_ring):
        ag = _uninitialized_ag_comm()
        ag.device = torch.device("cpu")
        ag.setup(
            widths={4608},
            dtype=torch.bfloat16,
            capture_sizes=[1, 8, 16, 32, 48, 56, 64, 80, 128],
            tune_cache=tmp_path / "pcie_ipc_tp_allgather.json",
            pynccl_comm=pynccl,
            envelope_timer=timer,
            dma_ring=dma_ring,
        )
        return ag.max_rows[4608]

    # Against NCCL alone IPC wins up to 48 rows; the ring beats it from 16 on
    # (12 is the largest probe below).
    assert calibrate(None) == 48
    assert calibrate(ring) == 12


def test_rs_int8_envelope_calibrates_against_dma_ring_i8(monkeypatch, tmp_path):
    """PCIe IPC INT8 reduce-scatter calibrates against DMA i8_ring where the
    ring runs, keeping small tensors on PCIe IPC and handing larger ones to the
    ring with an isolated int8 envelope cache."""
    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
    monkeypatch.setattr(pcie_ipc, "_pcie_ipc_ag_rs_available", True)
    latency_us: dict[str, float] = {}

    ar_ws = Mock(ordered_4plus4=True, supports=Mock(return_value=True))
    ar_ws.all_reduce.side_effect = lambda inp, out=None: latency_us.__setitem__(
        "last", 10.0
    )
    ag_ws = Mock(ordered_4plus4=True, supports=Mock(return_value=True))
    ag_ws.all_gather.side_effect = lambda inp, out=None: latency_us.__setitem__(
        "last", 10.0
    )
    rs_ws = Mock(
        ordered_4plus4=True, int8_enabled=True, supports=Mock(return_value=True)
    )
    # PCIe IPC int8 wins <= 64 local rows (<= 6 MiB full on TP8 x 6144 BF16),
    # loses to DMA i8_ring at >= 96 local rows (>= 9 MiB).
    rs_ws.reduce_scatter.side_effect = lambda inp, out=None: latency_us.__setitem__(
        "last", 25.0 if (inp.shape[0] // 8) <= 64 else 55.0
    )
    rs_cls: Any = Mock(return_value=rs_ws)
    rs_cls.SUPPORTED_CODECS = ("native", "bf16", "int8")
    monkeypatch.setattr(
        pcie_ipc,
        "flashinfer_comm",
        SimpleNamespace(
            PcieIpcAllReduceWorkspace=Mock(return_value=ar_ws),
            PcieIpcAllGatherWorkspace=Mock(return_value=ag_ws),
            PcieIpcReduceScatterWorkspace=rs_cls,
        ),
    )

    pynccl = Mock(disabled=False)
    pynccl.all_reduce.side_effect = lambda inp, out: latency_us.__setitem__(
        "last", 100.0
    )
    pynccl.all_gather.side_effect = lambda out, inp: latency_us.__setitem__(
        "last", 100.0
    )
    pynccl.reduce_scatter.side_effect = lambda out, inp: latency_us.__setitem__(
        "last", 100.0
    )

    ring = Mock(disabled=False, sharded_min_bytes=1 << 20, curves={})
    ring.supports_sharded.side_effect = lambda inp, full, **kw: (
        inp.numel() == full and full * 2 >= (1 << 20)
    )
    ring.reduce_scatter.side_effect = lambda inp, out=None: latency_us.__setitem__(
        "last", 40.0
    )
    ring.dispatch_signature.return_value = "dma_ring:1048576:i8_ring:{}"

    def timer(fn, _device):
        fn()
        return latency_us["last"]

    def calibrate(dma_ring):
        comm = _uninitialized_comm()
        comm.device = torch.device("cpu")
        comm.world_size = 8
        comm.ag_rs_requested = True
        comm._requested_rs_codec = "int8"
        comm.setup(
            hidden_dim=6144,
            dtype=torch.bfloat16,
            capture_sizes=[64, 128, 256, 512, 768, 1024],
            tune_cache=tmp_path / "pcie_ipc_allreduce_tp_8.json",
            pynccl_comm=pynccl,
            envelope_timer=timer,
            dma_ring=dma_ring,
        )
        return comm

    # Against NCCL alone (100us), PCIe IPC int8 (25/55us) wins every bucket up
    # to 128 local rows; against DMA i8_ring (40us), IPC wins <= 64 local rows
    # and yields >= 96 local rows to the ring.
    vs_nccl = calibrate(None)
    vs_ring = calibrate(ring)
    assert vs_nccl.rs_codec == "int8"
    assert vs_nccl.rs_max_rows[6144] == 128
    assert vs_ring.rs_codec == "int8"
    assert vs_ring.rs_max_rows[6144] == 64
    assert (tmp_path / "pcie_ipc_reducescatter_int8_tp_8_envelope.json").is_file()


def test_ar_envelope_calibration_uses_cudagraph_timer_and_isolates_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """AR envelope calibration uses `time_cuda_op_cudagraph` by default and keys
    its cache with `timing_mode='cudagraph'` so stale eager entries never hit."""
    import json

    from vllm.distributed.device_communicators.pcie_ipc_envelope import (
        calibrate_pcie_ipc_envelope,
    )

    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
    monkeypatch.setattr(pcie_ipc, "_can_calibrate_against_pynccl", lambda *_: True)

    latency_us: dict[str, float] = {}
    ar_ws = Mock(supports=Mock(return_value=True))
    ar_ws.all_reduce.side_effect = lambda inp, out=None: latency_us.__setitem__(
        "last", 80.0 if inp.shape[0] <= 192 else 220.0
    )
    pynccl = Mock(disabled=False)
    pynccl.all_reduce.side_effect = lambda inp, out: latency_us.__setitem__(
        "last", 150.0
    )

    monkeypatch.setattr(
        pcie_ipc,
        "flashinfer_comm",
        SimpleNamespace(PcieIpcAllReduceWorkspace=Mock(return_value=ar_ws)),
    )

    eager_calls = 0
    cg_calls = 0

    def _fail_eager(fn, dev):
        nonlocal eager_calls
        eager_calls += 1
        raise AssertionError("AR calibration must not call eager time_cuda_op")

    def _fake_cg(fn, dev, *, capture_stream=None):
        nonlocal cg_calls
        cg_calls += 1
        fn()
        return latency_us["last"]

    monkeypatch.setattr(pcie_ipc, "time_cuda_op", _fail_eager)
    monkeypatch.setattr(pcie_ipc, "time_cuda_op_cudagraph", _fake_cg)

    ar_cache = tmp_path / "pcie_ipc_allreduce_tp_8.json"
    # Seed a stale eager cache entry (no timing_mode) with a lower max_rows=64.
    calibrate_pcie_ipc_envelope(
        op_kind="all_reduce",
        widths_to_candidates={5120: [8, 64, 128, 192, 256]},
        dtype=torch.bfloat16,
        world_size=8,
        rank=0,
        device=torch.device("cpu"),
        tune_group=object(),
        tune_cache=ar_cache,
        workspace=ar_ws,
        make_ipc_fn=lambda r, w: (
            lambda: latency_us.__setitem__("s", 10.0 if r <= 64 else 90.0)
        ),
        make_nccl_fn=lambda r, w: lambda: latency_us.__setitem__("s", 50.0),
        timer=lambda fn, _d: (fn(), latency_us["s"])[1],
        baseline="nccl",
    )

    comm = _uninitialized_comm()
    comm.world_size = 8
    comm.device = torch.device("cpu")
    comm.setup(
        hidden_dim=5120,
        dtype=torch.bfloat16,
        capture_sizes=[8, 64, 128, 192, 256],
        tune_cache=ar_cache,
        pynccl_comm=pynccl,
    )

    assert eager_calls == 0
    assert cg_calls > 0
    assert comm.ar_max_rows == {5120: 192}

    raw_cache = json.loads(envelope_cache_path(ar_cache).read_text(encoding="utf-8"))
    cg_entries = [
        v
        for v in raw_cache.values()
        if v.get("key", {}).get("timing_mode") == "cudagraph"
    ]
    assert len(cg_entries) == 1
    assert cg_entries[0]["max_winning_rows"] == 192


def test_ar_envelope_calibration_benchmarks_against_dma_ring_and_warmup_forwards(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """AR calibration compares IPC against `dma_ring.all_reduce` where the ring
    runs, isolates cache keys per baseline, and `warmup_flashinfer_pcie_ipc`
    forwards an AR-only DMA ring to `ar_comm.setup` (not `ag_comm.setup`)."""
    from vllm.distributed import parallel_state

    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
    latency_us: dict[str, float] = {}

    ar_ws = Mock(supports=Mock(return_value=True))
    # IPC beats NCCL (600us) up to 256 rows, but loses to hierarchical DMA (140us)
    # from 192 rows onward (192*5120*2 = 1.875 MiB).
    ar_ws.all_reduce.side_effect = lambda inp, out=None: latency_us.__setitem__(
        "last", 90.0 if inp.shape[0] <= 128 else 180.0
    )
    monkeypatch.setattr(
        pcie_ipc,
        "flashinfer_comm",
        SimpleNamespace(PcieIpcAllReduceWorkspace=Mock(return_value=ar_ws)),
    )

    pynccl = Mock(disabled=False)
    pynccl.all_reduce.side_effect = lambda inp, out: latency_us.__setitem__(
        "last", 600.0
    )

    dma_calls: list[tuple[int, bool]] = []
    ring = Mock(disabled=False, all_reduce_min_bytes=1572864, sharded_min_bytes=0)
    ring.should_use.side_effect = lambda inp: inp.nbytes >= 1572864

    def _ring_ar(inp, *, out=None, use_eager_replay=True):
        assert out is not None and out.shape == inp.shape
        dma_calls.append((inp.shape[0], use_eager_replay))
        latency_us["last"] = 140.0
        return out

    ring.all_reduce.side_effect = _ring_ar
    ring.dispatch_signature.return_value = "dma_ring:0::{}:ar=1572864:bf16:16777216"

    def timer(fn, _dev):
        fn()
        return latency_us["last"]

    def _calibrate(dma_ring):
        comm = _uninitialized_comm()
        comm.world_size = 8
        comm.device = torch.device("cpu")
        comm.setup(
            hidden_dim=5120,
            dtype=torch.bfloat16,
            capture_sizes=[8, 64, 128, 192, 240, 288],
            tune_cache=tmp_path / "pcie_ipc_allreduce_tp_8.json",
            pynccl_comm=pynccl,
            envelope_timer=timer,
            dma_ring=dma_ring,
        )
        return comm.ar_max_rows[5120]

    assert _calibrate(None) == 288
    assert _calibrate(ring) == 128
    assert dma_calls and all(not replay for _, replay in dma_calls)

    # Verify warmup_flashinfer_pcie_ipc forwards an AR-only DMA ring to ar_comm
    # (even with sharded_min_bytes=0) and keeps ag_comm's dma_ring as None.
    ar_c, ag_c = Mock(disabled=False, world_size=8), Mock(disabled=False, world_size=8)
    tp_comm = cuda_communicator.CudaCommunicator.__new__(
        cuda_communicator.CudaCommunicator
    )
    tp_comm.fi_pcie_ipc_ar_comm = ar_c
    tp_comm.fi_pcie_ipc_ag_comm = ag_c
    tp_comm.pynccl_comm = pynccl
    tp_comm.pcie_dma_ring = ring
    tp_comm._owns_pcie_dma_ring = True

    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                cudagraph_capture_sizes=[8, 64, 128, 192], cudagraph_mode=None
            )
        ),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16, get_hidden_size=lambda: 5120
        ),
        model_runner=SimpleNamespace(model=torch.nn.Linear(4, 4), speculator=None),
    )
    monkeypatch.setattr(
        "vllm.model_executor.warmup.flashinfer_autotune_cache.flashinfer_autotune_root",
        lambda: tmp_path,
    )
    monkeypatch.setattr(
        parallel_state,
        "get_tp_group",
        lambda: SimpleNamespace(device_communicator=tp_comm, ranks=list(range(8))),
    )
    monkeypatch.setattr(parallel_state, "_DCP", None)

    pcie_ipc.warmup_flashinfer_pcie_ipc(worker)
    assert ar_c.setup.call_args.kwargs["dma_ring"] is ring
    assert ag_c.setup.call_args.kwargs["dma_ring"] is None


def test_ar_cudagraph_calibration_rebinds_workspace_onto_single_capture_stream(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """On CUDA, AR calibration enters one non-default capture stream and wraps
    the workspace with `_rebind_around` so `_check_stream` stays happy across
    all probes."""
    default_stream = SimpleNamespace(name="default")
    created_streams: list[Any] = []
    seen_streams: list[Any] = []
    rebind_events: list[str] = []

    class _FakeStream:
        def __init__(self, device=None):
            self.device = device
            self.waited: list[Any] = []
            created_streams.append(self)

        def wait_stream(self, other):
            self.waited.append(other)

    @contextmanager
    def _fake_stream_ctx(s):
        rebind_events.append("enter_stream")
        try:
            yield
        finally:
            rebind_events.append("exit_stream")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _d=None: "Fake-SM120")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: default_stream)
    monkeypatch.setattr(torch.cuda, "default_stream", lambda _d=None: default_stream)
    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda _d=None: None)
    # Allocate CPU tensors even though device is cuda:0 for this mock test.
    orig_zeros = torch.zeros
    orig_empty = torch.empty
    monkeypatch.setattr(
        torch, "zeros", lambda *a, device=None, **kw: orig_zeros(*a, **kw)
    )
    monkeypatch.setattr(
        torch, "empty", lambda *a, device=None, **kw: orig_empty(*a, **kw)
    )

    ws = Mock()
    ws.rebind_stream.side_effect = lambda: rebind_events.append("rebind")
    ws.all_reduce.side_effect = lambda inp, out=None: out
    pynccl = Mock(disabled=False)
    pynccl.all_reduce.side_effect = lambda inp, out: out

    def _fake_cg(fn, dev, *, capture_stream=None):
        seen_streams.append(capture_stream)
        fn()
        return 10.0

    monkeypatch.setattr(pcie_ipc, "time_cuda_op_cudagraph", _fake_cg)

    res = pcie_ipc._calibrate_collective_envelope(
        op_kind="all_reduce",
        widths_to_candidates={5120: [8, 64, 128]},
        dtype=torch.bfloat16,
        world_size=8,
        rank=0,
        device=torch.device("cuda:0"),
        tune_group=object(),  # type: ignore[arg-type]
        tune_cache=tmp_path / "pcie_ipc_allreduce_tp_8.json",
        workspace=ws,
        pynccl_comm=pynccl,
        envelope_timer=None,
    )
    assert res[5120].max_winning_rows == 128
    assert len(created_streams) == 1
    assert created_streams[0].waited == [default_stream]
    assert len(seen_streams) == 6  # 3 buckets x (ipc + nccl)
    assert all(s is created_streams[0] for s in seen_streams)
    assert rebind_events == ["enter_stream", "rebind", "rebind", "exit_stream"]


def test_ar_envelope_calibration_benchmarks_against_min_nccl_dma_no_inflation(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Slow DMA must never inflate IPC's AR envelope above what beats NCCL.

    Reproduces #273: with a 0.5 MiB DMA all-reduce floor and an uncalibrated
    `PcieDmaRing` that is slower than NCCL (`370 us` vs `180 us`), IPC
    (`90 us <= 165`, `240 us > 165`) must still cap at `165` against
    `min(nccl, dma)` instead of inflating to `288`/`384`.
    """
    import json

    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
    latency_us: dict[str, float] = {}

    ar_ws = Mock(supports=Mock(return_value=True))
    ar_ws.all_reduce.side_effect = lambda inp, out=None: latency_us.__setitem__(
        "last", 90.0 if inp.shape[0] <= 165 else 240.0
    )
    monkeypatch.setattr(
        pcie_ipc,
        "flashinfer_comm",
        SimpleNamespace(PcieIpcAllReduceWorkspace=Mock(return_value=ar_ws)),
    )

    pynccl = Mock(disabled=False)
    pynccl.all_reduce.side_effect = lambda inp, out: latency_us.__setitem__(
        "last", 180.0
    )

    dma_min = int(round(0.5 * (1 << 20)))
    slow_ring = Mock(
        disabled=False, all_reduce_min_bytes=dma_min, sharded_min_bytes=0, curves={}
    )

    def _slow_dma_ar(inp, *, out=None, use_eager_replay=True):
        latency_us["last"] = 370.0
        return out

    slow_ring.should_use.side_effect = lambda inp: inp.nbytes >= dma_min
    slow_ring.all_reduce.side_effect = _slow_dma_ar
    slow_ring.dispatch_signature.return_value = (
        f"dma_ring:0::{{}}:ar={dma_min}:i8:16777216"
    )

    def timer(fn, _dev):
        fn()
        return latency_us["last"]

    capture_sizes = [8, 32, 64, 128, 165, 192, 240, 288, 320, 384]
    ar_cache = tmp_path / "pcie_ipc_allreduce_tp_8.json"

    def _run(dma_ring):
        comm = _uninitialized_comm()
        comm.world_size = 8
        comm.device = torch.device("cpu")
        comm.setup(
            hidden_dim=5120,
            dtype=torch.bfloat16,
            capture_sizes=capture_sizes,
            tune_cache=ar_cache,
            pynccl_comm=pynccl,
            envelope_timer=timer,
            dma_ring=dma_ring,
        )
        return comm

    vs_nccl = _run(None)
    vs_slow_dma = _run(slow_ring)
    assert vs_nccl.ar_max_rows == {5120: 165}
    assert vs_slow_dma.ar_max_rows == {5120: 165}
    assert slow_ring.all_reduce.call_count > 0

    raw_cache = json.loads(envelope_cache_path(ar_cache).read_text(encoding="utf-8"))
    baselines = {entry["key"]["baseline"] for entry in raw_cache.values()}
    assert "nccl" in baselines
    assert any(b.startswith("min(nccl,dma_ring:") for b in baselines)


def test_ar_envelope_3way_crossover_and_320_row_draft_coverage(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """4 MiB AR workspace cap evaluates 320-row draft ARs (3.125 MiB at h=5120)
    honestly against `min(nccl, dma)`, respects calibrated DMA curves, and
    handles small->IPC, medium->NCCL, large->DMA 3-way crossovers."""
    from vllm.distributed.device_communicators.pcie_ipc_envelope import StrategyCurve

    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
    latency_us: dict[str, float] = {}

    ar_ws = Mock(supports=Mock(return_value=True))
    monkeypatch.setattr(
        pcie_ipc,
        "flashinfer_comm",
        SimpleNamespace(PcieIpcAllReduceWorkspace=Mock(return_value=ar_ws)),
    )

    pynccl = Mock(disabled=False)
    # Realistic Pro 6000 decode grid (includes 165, 192, 240, 288, 320, 384, 512).
    capture_sizes = [
        1,
        2,
        4,
        8,
        16,
        32,
        48,
        64,
        96,
        128,
        165,
        192,
        224,
        240,
        256,
        288,
        320,
        384,
        448,
        512,
    ]

    def timer(fn, _dev):
        fn()
        return latency_us["last"]

    def _run(tag: str, dma_ring=None):
        comm = _uninitialized_comm()
        comm.world_size = 8
        comm.device = torch.device("cpu")
        comm.setup(
            hidden_dim=5120,
            dtype=torch.bfloat16,
            capture_sizes=capture_sizes,
            tune_cache=tmp_path / f"pcie_ipc_allreduce_{tag}.json",
            pynccl_comm=pynccl,
            envelope_timer=timer,
            dma_ring=dma_ring,
        )
        return comm

    # 1. IPC beats NCCL up to 320 rows (3.125 MiB draft AR) and loses at 384.
    ar_ws.all_reduce.side_effect = lambda inp, out=None: latency_us.__setitem__(
        "last", 150.0 if inp.shape[0] <= 320 else 260.0
    )
    pynccl.all_reduce.side_effect = lambda inp, out: latency_us.__setitem__(
        "last", 200.0
    )
    comm_320 = _run("draft320")
    assert comm_320.ar_max_rows == {5120: 320}
    assert comm_320.ar_envelope[5120].allows(320) is True
    assert comm_320.ar_envelope[5120].allows(384) is False

    # 2. 3-way regime:
    #    - <= 128 rows: IPC (90 us) < NCCL (180 us) < DMA (350 us) -> IPC
    #    - 165..240 rows: NCCL (180 us) < IPC (210 us) < DMA (350 us) -> NCCL
    #    - >= 288 rows: DMA (130 us) < NCCL (260 us) < IPC (210 us) -> DMA
    def _ipc_3way(inp, out=None):
        latency_us["last"] = 90.0 if inp.shape[0] <= 128 else 210.0

    def _nccl_3way(inp, out):
        latency_us["last"] = 180.0 if inp.shape[0] <= 240 else 260.0

    def _dma_3way(inp, *, out=None, use_eager_replay=True):
        latency_us["last"] = 350.0 if inp.shape[0] <= 240 else 130.0
        return out

    ar_ws.all_reduce.side_effect = _ipc_3way
    pynccl.all_reduce.side_effect = _nccl_3way
    dma_min = int(round(0.5 * (1 << 20)))
    dma_probed_rows: list[int] = []

    def _dma_3way_rec(inp, *, out=None, use_eager_replay=True):
        dma_probed_rows.append(inp.shape[0])
        return _dma_3way(inp, out=out, use_eager_replay=use_eager_replay)

    # Uncalibrated DMA (curves={}): min(nccl, dma) still keeps IPC at 128.
    ring_uncal = Mock(
        disabled=False, all_reduce_min_bytes=dma_min, sharded_min_bytes=0, curves={}
    )
    ring_uncal.should_use.side_effect = lambda inp: inp.nbytes >= dma_min
    ring_uncal.all_reduce.side_effect = _dma_3way_rec
    ring_uncal.dispatch_signature.return_value = "dma_ring:uncal"
    comm_uncal = _run("3way_uncal", ring_uncal)
    assert comm_uncal.ar_max_rows == {5120: 128}
    assert any(r <= 240 for r in dma_probed_rows)

    # Calibrated DMA (curve says nccl <= 240 rows, dma_ring >= 288 rows):
    # Stage 2 skips timing DMA where its curve already chose nccl, and times
    # DMA where its curve chose dma_ring.
    dma_probed_rows.clear()
    ring_cal = Mock(
        disabled=False,
        all_reduce_min_bytes=dma_min,
        sharded_min_bytes=0,
        curves={
            "all_reduce": StrategyCurve.from_items(
                [
                    (128 * 5120 * 2, "nccl"),
                    (240 * 5120 * 2, "nccl"),
                    (288 * 5120 * 2, "dma_ring"),
                    (384 * 5120 * 2, "dma_ring"),
                ]
            )
        },
    )
    ring_cal.should_use.side_effect = lambda inp: inp.nbytes >= dma_min
    ring_cal.all_reduce.side_effect = _dma_3way_rec
    ring_cal.dispatch_signature.return_value = "dma_ring:cal"
    comm_cal = _run("3way_cal", ring_cal)
    assert comm_cal.ar_max_rows == {5120: 128}
    assert dma_probed_rows and all(r >= 288 for r in dma_probed_rows)


def test_sharded_ag_envelope_slow_dma_never_inflates_ipc(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Slow uncalibrated DMA ring must not inflate AG PCIe IPC max_rows above
    what beats NCCL."""
    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
    latency_us: dict[str, float] = {}
    workspace = Mock(supports=Mock(return_value=True))
    workspace.all_gather.side_effect = lambda inp, out=None, config=None: (
        latency_us.__setitem__("last", 20.0 if inp.shape[0] <= 32 else 90.0)
    )
    monkeypatch.setattr(
        pcie_ipc,
        "flashinfer_comm",
        SimpleNamespace(PcieIpcAllGatherWorkspace=Mock(return_value=workspace)),
    )
    pynccl = Mock(disabled=False)
    pynccl.all_gather.side_effect = lambda out, inp: latency_us.__setitem__(
        "last", 60.0
    )
    slow_ring = Mock(disabled=False, sharded_min_bytes=1, curves={})
    slow_ring.supports_sharded.side_effect = lambda inp, full, **kw: inp.shape[0] >= 16
    slow_ring.all_gather.side_effect = lambda inp, out=None: latency_us.__setitem__(
        "last", 150.0
    )
    slow_ring.dispatch_signature.return_value = "dma_ring:slow_ag"

    def timer(fn, _dev):
        fn()
        return latency_us["last"]

    def _run(dma_ring):
        ag = _uninitialized_ag_comm()
        ag.device = torch.device("cpu")
        ag.setup(
            widths={4608},
            dtype=torch.bfloat16,
            capture_sizes=[1, 8, 16, 32, 48, 64, 80, 128],
            tune_cache=tmp_path / "pcie_ipc_tp_allgather_slow.json",
            pynccl_comm=pynccl,
            envelope_timer=timer,
            dma_ring=dma_ring,
        )
        return ag.max_rows[4608]

    assert _run(None) == 32
    assert _run(slow_ring) == 32


def test_warmup_pcie_ipc_includes_inner_cudagraph_sizes_up_to_4mib_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """`warmup_flashinfer_pcie_ipc` merges `model_state.inner_cudagraph_capture_sizes()`
    (e.g. DSv4.1 `boundary_decoder_cudagraphs`) into `capture_sizes` so
    `PcieIpcAllReduceWorkspace` allocates up to `_WORKSPACE_MAX_AR_BYTES` (4 MiB ->
    384 rows at hidden_dim=5120, bf16) and calibrates 193..384 rows instead of
    capping at base `cudagraph_capture_sizes` (192)."""
    from vllm.distributed import parallel_state

    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
    ar_c = Mock(disabled=False, world_size=8)
    ag_c = Mock(disabled=False, world_size=8)
    tp_comm = cuda_communicator.CudaCommunicator.__new__(
        cuda_communicator.CudaCommunicator
    )
    tp_comm.fi_pcie_ipc_ar_comm = ar_c
    tp_comm.fi_pcie_ipc_ag_comm = ag_c
    tp_comm.pynccl_comm = Mock(disabled=False)
    tp_comm.pcie_dma_ring = None
    tp_comm._owns_pcie_dma_ring = False

    inner_sizes = (16, 64, 128, 160, 192, 224, 256, 288, 320, 352, 384, 512)
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                cudagraph_capture_sizes=[1, 8, 64, 128, 192], cudagraph_mode=None
            )
        ),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16, get_hidden_size=lambda: 5120
        ),
        model_runner=SimpleNamespace(
            model=torch.nn.Linear(4, 4),
            speculator=None,
            model_state=SimpleNamespace(
                inner_cudagraph_capture_sizes=lambda: inner_sizes
            ),
        ),
    )
    monkeypatch.setattr(
        "vllm.model_executor.warmup.flashinfer_autotune_cache.flashinfer_autotune_root",
        lambda: tmp_path,
    )
    monkeypatch.setattr(
        parallel_state,
        "get_tp_group",
        lambda: SimpleNamespace(device_communicator=tp_comm, ranks=list(range(8))),
    )
    monkeypatch.setattr(parallel_state, "_DCP", None)

    pcie_ipc.warmup_flashinfer_pcie_ipc(worker)
    merged = sorted({1, 8, 64, 128, 192, *inner_sizes})
    assert ar_c.setup.call_args.kwargs["capture_sizes"] == merged
    assert ag_c.setup.call_args.kwargs["capture_sizes"] == merged

    # End-to-end setup: hidden_dim=5120 bf16 keeps <=384 (<=4 MiB) and drops 512.
    ws_ctor = Mock(return_value=Mock(supports=Mock(return_value=True)))
    latency_us: dict[str, float] = {}
    ws_ctor.return_value.all_reduce.side_effect = lambda inp, out=None: (
        latency_us.__setitem__("last", 120.0 if inp.shape[0] <= 384 else 999.0)
    )
    monkeypatch.setattr(
        pcie_ipc,
        "flashinfer_comm",
        SimpleNamespace(PcieIpcAllReduceWorkspace=ws_ctor),
    )
    pynccl = Mock(disabled=False)
    pynccl.all_reduce.side_effect = lambda inp, out: latency_us.__setitem__(
        "last", 380.0
    )

    def timer(fn, _dev):
        fn()
        return latency_us["last"]

    comm = _uninitialized_comm()
    comm.world_size = 8
    comm.device = torch.device("cpu")
    comm.setup(
        hidden_dim=5120,
        dtype=torch.bfloat16,
        capture_sizes=merged,
        tune_cache=tmp_path / "pcie_ipc_allreduce_tp_8_boundary.json",
        pynccl_comm=pynccl,
        envelope_timer=timer,
    )
    ws_kwargs = ws_ctor.call_args.kwargs
    assert ws_kwargs["max_numel"] == 384 * 5120
    assert 384 in ws_kwargs["tune_batches"]
    assert 512 not in ws_kwargs["tune_batches"]
    assert comm.ar_max_rows == {5120: 384}


def test_ag_envelope_calibration_uses_cudagraph_timer_without_sharded_dma(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Decode `all_gather` and `sp_all_gather` calibrate with CUDA Graph burst
    timing (`timing_mode='cudagraph'`) when no sharded DMA ring is active, and
    stay on eager `time_cuda_op` when a sharded DMA ring is attached."""
    import json

    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
    monkeypatch.setattr(pcie_ipc, "_can_calibrate_against_pynccl", lambda *_: True)

    latency_us: dict[str, float] = {}
    ag_ws = Mock(supports=Mock(return_value=True))
    ag_ws.all_gather.side_effect = lambda inp, out=None: latency_us.__setitem__(
        "last", 30.0 if inp.shape[0] <= 96 else 95.0
    )
    pynccl = Mock(disabled=False)
    pynccl.all_gather.side_effect = lambda out, inp: latency_us.__setitem__(
        "last", 60.0
    )
    monkeypatch.setattr(
        pcie_ipc,
        "flashinfer_comm",
        SimpleNamespace(PcieIpcAllGatherWorkspace=Mock(return_value=ag_ws)),
    )

    eager_calls = 0
    cg_calls = 0

    def _fake_eager(fn, dev):
        nonlocal eager_calls
        eager_calls += 1
        fn()
        return latency_us["last"]

    def _fake_cg(fn, dev, *, capture_stream=None):
        nonlocal cg_calls
        cg_calls += 1
        fn()
        return latency_us["last"]

    monkeypatch.setattr(pcie_ipc, "time_cuda_op", _fake_eager)
    monkeypatch.setattr(pcie_ipc, "time_cuda_op_cudagraph", _fake_cg)

    ag_cache = tmp_path / "pcie_ipc_tp_allgather_tp_8.json"
    ag = _uninitialized_ag_comm()
    ag.world_size = 8
    ag.device = torch.device("cpu")
    ag.setup(
        widths={656, 768},
        dtype=torch.bfloat16,
        capture_sizes=[8, 48, 64, 96, 128, 192],
        tune_cache=ag_cache,
        pynccl_comm=pynccl,
    )

    assert eager_calls == 0
    assert cg_calls > 0
    assert ag.max_rows == {656: 96, 768: 96}
    raw_cache = json.loads(envelope_cache_path(ag_cache).read_text(encoding="utf-8"))
    assert raw_cache
    assert all(
        entry["key"]["timing_mode"] == "cudagraph"
        and entry["key"]["schema_version"] == ENVELOPE_CACHE_SCHEMA_VERSION
        for entry in raw_cache.values()
    )

    # With a sharded DMA ring attached (Prefill), AG calibration stays eager.
    eager_calls = 0
    cg_calls = 0
    ring = Mock(disabled=False, sharded_min_bytes=1 << 20, curves={})
    ring.supports_sharded.return_value = False
    ring.dispatch_signature.return_value = "dma_ring:1048576::{}"
    ag_dma = _uninitialized_ag_comm()
    ag_dma.world_size = 8
    ag_dma.device = torch.device("cpu")
    ag_dma.setup(
        widths={768},
        dtype=torch.bfloat16,
        capture_sizes=[8, 64, 96, 128],
        tune_cache=tmp_path / "pcie_ipc_tp_allgather_dma.json",
        pynccl_comm=pynccl,
        dma_ring=ring,
    )
    assert cg_calls == 0
    assert eager_calls > 0
    assert ag_dma.max_rows == {768: 96}

    # SP all-gather (`VLLM_TP_AG_RS_USE_FLASHINFER_PCIE_IPC=1`, no sharded DMA)
    # also calibrates with CUDA Graph timing.
    eager_calls = 0
    cg_calls = 0
    sp_cache = tmp_path / "pcie_ipc_allgather_sp.json"
    sp_res = pcie_ipc._calibrate_collective_envelope(
        op_kind="sp_all_gather",
        widths_to_candidates={5120: [1, 8, 16, 32]},
        dtype=torch.bfloat16,
        world_size=8,
        rank=0,
        device=torch.device("cpu"),
        tune_group=object(),  # type: ignore[arg-type]
        tune_cache=sp_cache,
        workspace=ag_ws,
        pynccl_comm=pynccl,
        envelope_timer=None,
    )
    assert eager_calls == 0
    assert cg_calls > 0
    assert sp_res[5120].max_winning_rows == 32
    sp_raw = json.loads(envelope_cache_path(sp_cache).read_text(encoding="utf-8"))
    assert all(e["key"]["timing_mode"] == "cudagraph" for e in sp_raw.values())


def test_cuda_all_gather_dim1_engram_routes_pcie_ipc_and_falls_back_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Engram's 3D BF16 `dim=1` gather `[T, part_n_hash_cols, dim]` routes
    through `FlashInferPcieIpcAllGather` inside the calibrated envelope (even
    when `pynccl_comm` is disabled) and falls back to NCCL when out-of-envelope
    or disabled."""
    world, heads, head_dim = 4, 3, 16
    width = heads * head_dim  # 48 bf16 = 96 bytes (% 16 == 0)
    ag_comm = _uninitialized_ag_comm()
    ag_comm.world_size = world
    ag_comm.dtype = torch.bfloat16
    ag_comm.widths = frozenset({width})
    ag_comm.ag_envelope = {
        width: EnvelopeDecision.from_points([(1, True), (4, True), (8, False)])
    }
    ag_comm.max_rows = {width: 4}

    def _make_shards(rows: int) -> list[torch.Tensor]:
        base = torch.arange(rows * heads * head_dim, dtype=torch.bfloat16).view(
            rows, heads, head_dim
        )
        return [base + r * 100 for r in range(world)]

    ipc_calls: list[tuple[int, int]] = []
    ag_comm.workspace = Mock()
    ag_comm.workspace.tuned_launch_config.return_value = "cfg"

    def _ipc_ag(shard: torch.Tensor, *, config=None) -> torch.Tensor:
        ipc_calls.append(tuple(shard.shape))
        shards = _make_shards(shard.shape[0])
        return torch.cat([s.view(shard.shape[0], -1) for s in shards], dim=0)

    ag_comm.workspace.all_gather.side_effect = _ipc_ag
    # Treat CPU test tensors as aligned CUDA shards for `should_use`.
    orig_should_use = ag_comm.should_use

    def _cpu_should_use(inp: torch.Tensor, out=None, *, context=None) -> bool:
        proxy = SimpleNamespace(
            is_cuda=True,
            is_contiguous=inp.is_contiguous,
            dim=inp.dim,
            shape=inp.shape,
            dtype=inp.dtype,
            data_ptr=lambda: 256,
        )
        return orig_should_use(proxy, out, context=context)  # type: ignore[arg-type]

    monkeypatch.setattr(ag_comm, "should_use", _cpu_should_use)

    nccl_calls: list[tuple[int, ...]] = []
    pynccl = Mock(disabled=False)

    def _nccl_ag(out: torch.Tensor, inp: torch.Tensor) -> None:
        nccl_calls.append(tuple(inp.shape))
        shards = _make_shards(inp.shape[0])
        out.copy_(torch.cat(shards, dim=0))

    pynccl.all_gather.side_effect = _nccl_ag

    comm = cuda_communicator.CudaCommunicator.__new__(
        cuda_communicator.CudaCommunicator
    )
    comm.world_size = world
    comm.pcie_dma_ring = None
    comm.pynccl_comm = pynccl
    comm.fi_pcie_ipc_ar_comm = None
    comm.fi_pcie_ipc_ag_comm = ag_comm
    comm.pcie = PcieCollectiveRouter(world, None, None, ag_comm)

    # 1. Within calibrated envelope (T=4 <= 4): routes via PCIe IPC, exact dim=1.
    shards_in = _make_shards(4)
    got_in = comm.all_gather(shards_in[0], dim=1)
    torch.testing.assert_close(got_in, torch.cat(shards_in, dim=1), rtol=0, atol=0)
    assert ipc_calls == [(4, width)]
    assert nccl_calls == []

    # 2. Even with pynccl_comm disabled, dim=1 PCIe IPC still handles in-envelope.
    comm.pynccl_comm = Mock(disabled=True)
    got_no_nccl = comm.all_gather(shards_in[0], dim=1)
    torch.testing.assert_close(got_no_nccl, torch.cat(shards_in, dim=1), rtol=0, atol=0)
    assert len(ipc_calls) == 2

    # 3. Outside calibrated envelope (T=8 > 4): falls back cleanly to PyNccl.
    comm.pynccl_comm = pynccl
    shards_out = _make_shards(8)
    got_out = comm.all_gather(shards_out[0], dim=1)
    torch.testing.assert_close(got_out, torch.cat(shards_out, dim=1), rtol=0, atol=0)
    assert len(ipc_calls) == 2
    assert nccl_calls == [(8, heads, head_dim)]

    # 4. Disabled PCIe IPC: even T=4 falls back to PyNccl.
    ag_comm.disabled = True
    got_disabled = comm.all_gather(shards_in[0], dim=1)
    torch.testing.assert_close(
        got_disabled, torch.cat(shards_in, dim=1), rtol=0, atol=0
    )
    assert len(ipc_calls) == 2
    assert nccl_calls == [(8, heads, head_dim), (4, heads, head_dim)]


def test_boundary_cache_registers_tp_all_gather_width_and_routes_dim_neg1() -> None:
    """`DeepseekV4BoundaryCache` exposes `hc_mult * local_hidden_size` for
    `all_gather_widths` when `tp_size > 1` and routes `dim=-1` through IPC."""
    from vllm.models.deepseek_v41.boundary_cache import DeepseekV4BoundaryCache

    cache_tp8 = DeepseekV4BoundaryCache(
        hidden_size=5120,
        hc_mult=4,
        window_size=128,
        model_dtype=torch.bfloat16,
        prefix="model.boundary_cache",
        tp_size=8,
        tp_rank=0,
        register_context=False,
    )
    assert cache_tp8.tp_all_gather_width == 4 * 640
    assert pcie_ipc.all_gather_widths([cache_tp8], torch.bfloat16) == {2560}

    cache_tp1 = DeepseekV4BoundaryCache(
        hidden_size=5120,
        hc_mult=4,
        window_size=128,
        model_dtype=torch.bfloat16,
        prefix="model.boundary_cache_tp1",
        tp_size=1,
        tp_rank=0,
        register_context=False,
    )
    assert cache_tp1.tp_all_gather_width is None
    assert pcie_ipc.all_gather_widths([cache_tp1], torch.bfloat16) == set()

    # Verify 3D [N, hc_mult, local_hidden] dim=-1 reconstruction via PCIe IPC.
    world, rows, hc_mult, local_h = 4, 3, 4, 16
    shards = [
        torch.arange(rows * hc_mult * local_h, dtype=torch.bfloat16).view(
            rows, hc_mult, local_h
        )
        + r * 100
        for r in range(world)
    ]
    ag = Mock()
    ag.should_use.return_value = True
    ag.all_gather.return_value = torch.cat([s.view(rows, -1) for s in shards], dim=0)
    comm = cuda_communicator.CudaCommunicator.__new__(
        cuda_communicator.CudaCommunicator
    )
    comm.world_size = world
    comm.pcie_dma_ring = None
    comm.pynccl_comm = Mock(disabled=False)
    comm.fi_pcie_ipc_ar_comm = None
    comm.fi_pcie_ipc_ag_comm = ag
    comm.pcie = PcieCollectiveRouter(world, None, None, ag)

    got = comm.all_gather(shards[0], dim=-1)
    torch.testing.assert_close(got, torch.cat(shards, dim=-1), rtol=0, atol=0)
    comm.pynccl_comm.all_gather.assert_not_called()


def test_select_pcie_ipc_tune_batches_thins_dense_ladder_and_tp8_bounds() -> None:
    dense_decode = (
        1,
        2,
        4,
        8,
        12,
        16,
        20,
        24,
        28,
        32,
        36,
        40,
        44,
        48,
        52,
        56,
        60,
        64,
        72,
        80,
        96,
        112,
        128,
        160,
        192,
    )
    assert len(dense_decode) == 25

    thinned_tp8 = pcie_ipc._select_pcie_ipc_tune_batches(
        dense_decode, hidden_dim=5120, dtype=torch.bfloat16, world_size=8
    )
    assert len(thinned_tp8) <= 14
    assert thinned_tp8[0] == dense_decode[0]
    assert thinned_tp8[-1] == dense_decode[-1]
    assert set(thinned_tp8) <= set(dense_decode)
    # 5120 * 2 = 10 KiB/row -> 40 KiB starts at 4 rows, 256 KiB starts at 26
    # rows (first >= 26 is 28), 480 KiB starts at 48 rows (exact 48).
    assert 4 in thinned_tp8
    assert 28 in thinned_tp8
    assert 48 in thinned_tp8

    # Floor mapping must never map a >= 40 KiB, >= 256 KiB, or >= 480 KiB
    # capture size below its TP8 policy threshold.
    row_bytes = 5120 * torch.bfloat16.itemsize
    for batch in dense_decode:
        bucket = max(t for t in thinned_tp8 if t <= batch)
        if batch * row_bytes >= pcie_ipc._PCIE_IPC_TP8_UNSTAGED_MAX_BYTES:
            assert bucket * row_bytes >= pcie_ipc._PCIE_IPC_TP8_UNSTAGED_MAX_BYTES
        if batch * row_bytes >= pcie_ipc._PCIE_IPC_TP8_STAGED_SCREEN_BYTES:
            assert bucket * row_bytes >= pcie_ipc._PCIE_IPC_TP8_STAGED_SCREEN_BYTES
        if batch * row_bytes >= pcie_ipc._PCIE_IPC_TP8_STAGED_RING_ONLY_BYTES:
            assert bucket * row_bytes >= pcie_ipc._PCIE_IPC_TP8_STAGED_RING_ONLY_BYTES

    # Even when exact 4 (40 KiB) is absent, the first batch >= 40 KiB (5) is
    # preserved so M=5..6 never floor-map onto a < 40 KiB UNSTAGED bucket.
    without_4 = (1, 2, 3, 5, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
    thinned_no_4 = pcie_ipc._select_pcie_ipc_tune_batches(
        without_4, hidden_dim=5120, dtype=torch.bfloat16, world_size=8
    )
    assert 5 in thinned_no_4
    for batch in without_4:
        bucket = max(t for t in thinned_no_4 if t <= batch)
        if batch * row_bytes >= pcie_ipc._PCIE_IPC_TP8_UNSTAGED_MAX_BYTES:
            assert bucket * row_bytes >= pcie_ipc._PCIE_IPC_TP8_UNSTAGED_MAX_BYTES

    # Even when exact 48 is absent, the first batch >= 480 KiB (52) is preserved
    # so 52/56/60 never floor-map to a < 480 KiB STAGED bucket.
    without_48 = tuple(b for b in dense_decode if b != 48)
    thinned_no_48 = pcie_ipc._select_pcie_ipc_tune_batches(
        without_48, hidden_dim=5120, dtype=torch.bfloat16, world_size=8
    )
    assert 28 in thinned_no_48
    assert 52 in thinned_no_48
    for batch in without_48:
        bucket = max(t for t in thinned_no_48 if t <= batch)
        if batch * row_bytes >= pcie_ipc._PCIE_IPC_TP8_STAGED_RING_ONLY_BYTES:
            assert bucket * row_bytes >= pcie_ipc._PCIE_IPC_TP8_STAGED_RING_ONLY_BYTES

    # Non-TP8 does not add TP8-only STAGED screen boundaries.
    thinned_tp4 = pcie_ipc._select_pcie_ipc_tune_batches(
        dense_decode, hidden_dim=5120, dtype=torch.bfloat16, world_size=4
    )
    assert 28 not in thinned_tp4
    assert thinned_tp4[0] == dense_decode[0]
    assert thinned_tp4[-1] == dense_decode[-1]


def test_setup_passes_thinned_tune_batches_while_preparing_all_shapes_and_calibrating(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    dense_decode = [
        1,
        2,
        4,
        8,
        12,
        16,
        20,
        24,
        28,
        32,
        36,
        40,
        44,
        48,
        52,
        56,
        60,
        64,
        72,
        80,
        96,
        112,
        128,
        160,
        192,
    ]
    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
    workspace = Mock(supports=Mock(return_value=True))
    latency_us: dict[str, float] = {}
    # Crossover sits at non-anchor dense row 112 for width=5120.
    workspace.all_reduce.side_effect = lambda inp, out=None: latency_us.__setitem__(
        "last", 50.0 if inp.shape[0] <= 112 else 150.0
    )
    ws_ctor = Mock(return_value=workspace)
    monkeypatch.setattr(
        pcie_ipc,
        "flashinfer_comm",
        SimpleNamespace(PcieIpcAllReduceWorkspace=ws_ctor),
    )
    pynccl = Mock(disabled=False)
    pynccl.all_reduce.side_effect = lambda inp, out: latency_us.__setitem__(
        "last", 100.0
    )

    def timer(fn, _dev):
        fn()
        return latency_us["last"]

    comm = _uninitialized_comm()
    comm.world_size = 8
    comm.device = torch.device("cpu")
    comm.setup(
        hidden_dim=5120,
        dtype=torch.bfloat16,
        capture_sizes=dense_decode,
        tune_cache=tmp_path / "pcie_ipc_allreduce_tp_dense.json",
        widths=[1024, 5120, 25600],
        pynccl_comm=pynccl,
        envelope_timer=timer,
    )

    tune_batches = ws_ctor.call_args.kwargs["tune_batches"]
    assert len(tune_batches) <= 14
    assert 28 in tune_batches
    assert 48 in tune_batches
    assert tune_batches[0] == 1 and tune_batches[-1] == 192

    # workspace.prepare still covers every exact (batch, width) shape.
    max_numel = 192 * 5120
    expected_shapes = [
        (batch, width)
        for width in (1024, 5120, 25600)
        for batch in dense_decode
        if batch * width <= max_numel
    ]
    workspace.prepare.assert_called_once_with(expected_shapes, dtype=torch.bfloat16)
    assert comm._prepared_shapes == set(expected_shapes)

    # Envelope calibration still uses full dense ar_batches and finds exact row 112.
    assert comm.ar_max_rows[5120] == 112


def test_pcie_ipc_ar_codec_request_validation() -> None:
    """Requested workspace codecs normalize `bf16`/`native`/`int8`/`auto`,
    default to `bf16` and fail loudly on invalid values."""
    assert pcie_ipc._normalize_ar_codec(None) == "bf16"
    for raw, expected in (
        ("", "bf16"),
        ("bf16", "bf16"),
        ("BF16", "bf16"),
        ("native", "bf16"),
        (" Native ", "bf16"),
        ("int8", "int8"),
        ("INT8", "int8"),
        ("auto", "auto"),
        (" Auto ", "auto"),
    ):
        assert pcie_ipc._normalize_ar_codec(raw) == expected
    with pytest.raises(ValueError, match="Unsupported PCIe IPC all-reduce codec"):
        pcie_ipc._normalize_ar_codec("fp8")


def test_pcie_ipc_ar_codec_int8_auto_and_fallbacks(monkeypatch, tmp_path) -> None:
    """Single-workspace `ar_codec` (`bf16` | `int8` | `auto`): isolated envelope
    caches, dual-codec warmup/prepare, auto crossover routing, non-128 fallback,
    and graceful downgrade on older FlashInfer / TP2 / VLLM_BATCH_INVARIANT."""
    import json

    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
    monkeypatch.setattr(pcie_ipc, "_can_calibrate_against_pynccl", lambda *_: True)

    def _cuda_proxy(rows: int, width: int, dtype: torch.dtype = torch.bfloat16):
        return SimpleNamespace(
            is_cuda=True,
            is_contiguous=lambda: True,
            dim=lambda: 2,
            shape=(rows, width),
            dtype=dtype,
            numel=lambda: rows * width,
            element_size=lambda: dtype.itemsize,
        )

    def _run_setup(
        *,
        ar_codec: str | None,
        world_size: int = 8,
        fi_supports_int8: bool = True,
        batch_invariant: bool = False,
        tune_cache_name: str = "pcie_ipc_allreduce_tp_8.json",
        int8_tune_version: int = 1,
        capture_sizes: Sequence[int] = (8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384),
        widths: Sequence[int] = (),
        hidden_dim: int = 5120,
    ):
        monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1" if batch_invariant else "0")

        ws_kwargs_captured: dict[str, Any] = {}
        dispatched: list[tuple[tuple[int, int], str | None]] = []
        latency_us: dict[str, float] = {}
        timer_calls = 0

        def _ws_supports(inp, *, codec=None):
            if codec == "int8":
                n = inp.numel()
                return n >= 128 and n % 128 == 0
            return True

        def _ws_all_reduce(inp, out=None, *, codec=None):
            rows, _w = inp.shape
            dispatched.append(((rows, _w), codec))
            if codec == "int8":
                # INT8 beats BF16 for M >= 32 and beats NCCL up to M <= 256.
                latency_us["last"] = 25.0 + 0.35 * rows if rows <= 256 else 350.0
            else:
                # BF16 beats INT8 for M <= 24 and loses to NCCL above M > 96.
                latency_us["last"] = 12.0 + 0.80 * rows
            return inp

        ws = Mock(
            tune_version=(9, 11),
            int8_tune_version=int8_tune_version,
            supports=Mock(side_effect=_ws_supports),
            all_reduce=Mock(side_effect=_ws_all_reduce),
        )

        def _make_ws(**kw):
            ws_kwargs_captured.update(kw)
            return ws

        ws_cls: Any = Mock(side_effect=_make_ws)
        if fi_supports_int8:
            ws_cls.SUPPORTED_CODECS = ("bf16", "int8")
        monkeypatch.setattr(
            pcie_ipc,
            "flashinfer_comm",
            SimpleNamespace(PcieIpcAllReduceWorkspace=ws_cls),
        )

        pynccl = Mock(disabled=False)
        pynccl.all_reduce.side_effect = lambda inp, out: latency_us.__setitem__(
            "last", 25.0 + 0.60 * inp.shape[0]
        )

        def _timer(fn, _dev):
            nonlocal timer_calls
            timer_calls += 1
            fn()
            return latency_us["last"]

        comm = _uninitialized_comm()
        comm.world_size = world_size
        comm.device = torch.device("cpu")
        comm._requested_ar_codec = ar_codec
        comm.setup(
            hidden_dim=hidden_dim,
            dtype=torch.bfloat16,
            capture_sizes=capture_sizes,
            tune_cache=tmp_path / tune_cache_name,
            widths=widths,
            pynccl_comm=pynccl,
            envelope_timer=_timer,
        )
        return comm, ws, ws_kwargs_captured, dispatched, lambda: timer_calls

    # 1. Default bf16: no codec kwarg, single tune/prepare, legacy envelope key.
    comm_b, ws_b, kw_b, disp_b, _ = _run_setup(ar_codec="bf16")
    assert comm_b.ar_codec == "bf16"
    assert "codec" not in kw_b
    ws_b.tune.assert_called_once()
    assert "codec" not in ws_b.tune.call_args.kwargs
    ws_b.prepare.assert_called_once()
    assert "codec" not in ws_b.prepare.call_args.kwargs
    assert comm_b.ar_max_rows[5120] == 64  # 12+0.8*64=63.2 <= 25+0.6*64=63.4; 96 loses
    assert comm_b.should_use(_cuda_proxy(64, 5120)) is True
    assert comm_b.should_use(_cuda_proxy(96, 5120)) is False
    disp_b.clear()
    comm_b.all_reduce(_cuda_proxy(64, 5120))
    assert disp_b == [((64, 5120), None)]

    # 2. Explicit int8: single workspace with codec='int8', extends envelope
    #    to M=256, rejects non-128-multiple shapes cleanly.
    comm_i, ws_i, kw_i, disp_i, _ = _run_setup(ar_codec="int8", widths=[64])
    assert comm_i.ar_codec == "int8"
    assert kw_i["codec"] == "int8"
    ws_i.tune.assert_called_once()
    assert ws_i.tune.call_args.kwargs["codec"] == "int8"
    assert [c.kwargs["codec"] for c in ws_i.prepare.call_args_list] == ["bf16", "int8"]
    ws_i.prepare.reset_mock()
    comm_i.prepare_for_cudagraph_capture(45, None)
    assert [c.kwargs["codec"] for c in ws_i.prepare.call_args_list] == ["bf16", "int8"]
    assert ws_i.prepare.call_args_list[0].args == ([(45, 64), (45, 5120)],)
    assert comm_i.ar_max_rows[5120] == 256
    assert comm_i.should_use(_cuda_proxy(192, 5120)) is True
    assert comm_i.should_use(_cuda_proxy(384, 5120)) is False
    # Width 64 with M=1 -> numel=64 (<128): unsupported by int8 -> False (NCCL).
    assert comm_i.should_use(_cuda_proxy(1, 64)) is False
    disp_i.clear()
    comm_i.all_reduce(_cuda_proxy(192, 5120))
    assert disp_i == [((192, 5120), "int8")]

    # 3. Auto mode: single workspace (default bf16), tunes + prepares BOTH
    #    bf16 and int8, picks bf16 for small M (<=24), int8 for medium/large
    #    M (32..256), and NCCL above 256; reloads from disk with 0 timer calls.
    comm_a, ws_a, kw_a, disp_a, get_calls_a = _run_setup(ar_codec="auto")
    assert comm_a.ar_codec == "auto"
    assert "codec" not in kw_a
    assert [c.kwargs["codec"] for c in ws_a.tune.call_args_list] == ["bf16", "int8"]
    assert [c.kwargs["codec"] for c in ws_a.prepare.call_args_list] == ["bf16", "int8"]
    assert get_calls_a() > 0
    assert comm_a.ar_max_rows[5120] == 256
    dec_a = comm_a.ar_envelope[5120]
    assert dec_a.codec_for(8) == "bf16"
    assert dec_a.codec_for(16) == "bf16"
    assert dec_a.codec_for(48) == "int8"
    assert dec_a.codec_for(192) == "int8"
    assert dec_a.codec_for(256) == "int8"
    assert dec_a.codec_for(384) is None
    disp_a.clear()
    assert comm_a.should_use(_cuda_proxy(16, 5120)) is True
    comm_a.all_reduce(_cuda_proxy(16, 5120))
    assert comm_a.should_use(_cuda_proxy(192, 5120)) is True
    comm_a.all_reduce(_cuda_proxy(192, 5120))
    assert comm_a.should_use(_cuda_proxy(384, 5120)) is False
    assert disp_a == [((16, 5120), "bf16"), ((192, 5120), "int8")]

    # Auto mode: prepare_for_cudagraph_capture prepares both codecs for new shapes.
    ws_a.prepare.reset_mock()
    comm_a.prepare_for_cudagraph_capture(200, None)
    assert [c.kwargs["codec"] for c in ws_a.prepare.call_args_list] == ["bf16", "int8"]
    assert ws_a.prepare.call_args_list[0].args == ([(200, 5120)],)

    # All three modes (bf16, int8, auto) coexist isolated in one envelope JSON.
    env_file = envelope_cache_path(tmp_path / "pcie_ipc_allreduce_tp_8.json")
    raw_env = json.loads(env_file.read_text(encoding="utf-8"))
    assert len(raw_env) == 4  # bf16(w5120), int8(w5120, w64), auto(w5120)
    bf16_entries = [v for v in raw_env.values() if "codec" not in v["key"]]
    auto_entries = [v for v in raw_env.values() if v["key"].get("codec") == "auto"]
    assert len(bf16_entries) == 1 and "codecs" not in bf16_entries[0]
    assert len(auto_entries) == 1 and "codecs" in auto_entries[0]

    # Reloading auto hits cache with 0 timer calls, and bumping int8_tune_version
    # invalidates auto without disturbing bf16.
    comm_a_hit, _, _, _, get_calls_hit = _run_setup(ar_codec="auto")
    assert get_calls_hit() == 0
    assert comm_a_hit.ar_envelope[5120].codec_for(192) == "int8"

    _, _, _, _, get_calls_bump = _run_setup(ar_codec="auto", int8_tune_version=2)
    assert get_calls_bump() > 0

    # 4. Graceful downgrade to bf16 on older FlashInfer, TP2, and VLLM_BATCH_INVARIANT.
    for kw in (
        {"ar_codec": "int8", "fi_supports_int8": False},
        {"ar_codec": "auto", "fi_supports_int8": False},
        {"ar_codec": "int8", "world_size": 2},
        {"ar_codec": "auto", "world_size": 2},
        {"ar_codec": "int8", "batch_invariant": True},
        {"ar_codec": "auto", "batch_invariant": True},
    ):
        comm_fb, ws_fb, ws_kw_fb, _, _ = _run_setup(
            tune_cache_name="pcie_ipc_allreduce_fb.json", **kw
        )
        assert comm_fb.ar_codec == "bf16"
        assert "codec" not in ws_kw_fb
        assert "codec" not in ws_fb.tune.call_args.kwargs


def test_tp8_all_gather_4mib_shard_cap_and_non_monotonic_copy_engine_envelope(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """TP8 `FlashInferPcieIpcAllGather` defaults to a 4 MiB shard cap so
    `ParallelLMHead` (`w=16384`) covers up to `M=128` (vs `M=64` at 2 MiB),
    and `calibrate_pcie_ipc_envelope` refines Loss->Win crossovers cleanly."""
    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
    monkeypatch.setattr(pcie_ipc, "_can_calibrate_against_pynccl", lambda *_: True)

    assert pcie_ipc._all_gather_workspace_max_shard_bytes(world_size=8) == 4 << 20
    assert pcie_ipc._all_gather_workspace_max_shard_bytes(world_size=4) == 2 << 20
    assert (
        pcie_ipc._all_gather_workspace_max_shard_bytes(include_dcp=True, world_size=4)
        == 4 << 20
    )

    latency_us: dict[str, float] = {}
    ag_ws = Mock(supports=Mock(return_value=True))

    def _ag_call(inp, out=None):
        assert inp.abs().max().item() > 0, (
            "calibration input must be non-zero to avoid GPU zero-compression bias"
        )
        rows, w = inp.shape
        if w == 16384:
            # Mirrors .129 TP8 silicon: M<=16 loses (205 vs 136 us), M>=32 wins
            # via COPY_ENGINE (10% faster than NCCL through M=128).
            latency_us["last"] = 205.0 if rows <= 16 else 7.3 * rows
        else:
            # Engram w=656 wins through M=112, loses above.
            latency_us["last"] = 38.0 if rows <= 112 else 95.0

    ag_ws.all_gather.side_effect = _ag_call
    ws_ctor = Mock(return_value=ag_ws)
    monkeypatch.setattr(
        pcie_ipc,
        "flashinfer_comm",
        SimpleNamespace(PcieIpcAllGatherWorkspace=ws_ctor),
    )

    pynccl = Mock(disabled=False)

    def _nccl_call(out, inp):
        assert inp.abs().max().item() > 0
        rows, w = inp.shape
        if w == 16384:
            latency_us["last"] = 136.0 if rows <= 16 else 8.2 * rows
        else:
            latency_us["last"] = 55.0

    pynccl.all_gather.side_effect = _nccl_call

    def _timer(fn, _dev):
        fn()
        return latency_us["last"]

    ag = _uninitialized_ag_comm()
    ag.world_size = 8
    ag.device = torch.device("cpu")
    ag.setup(
        widths={656, 16384},
        dtype=torch.bfloat16,
        capture_sizes=[8, 16, 24, 32, 48, 64, 96, 112, 128, 192],
        tune_cache=tmp_path / "pcie_ipc_tp_allgather_tp8_4m.json",
        pynccl_comm=pynccl,
        envelope_timer=_timer,
    )

    # 4 MiB shard cap admits 128 * 16384 bf16 elements (2,097,152 elems).
    assert ws_ctor.call_args.kwargs["max_numel"] == 128 * 16384
    assert ag.max_rows[16384] == 128
    assert ag.max_rows[656] == 112
    assert ag.ag_envelope[16384].allows(16) is False
    assert ag.ag_envelope[16384].allows(32) is True
    assert ag.ag_envelope[16384].allows(128) is True
    assert ag.ag_envelope[16384].allows(192) is False
    assert ag.ag_envelope[656].allows(96) is True
    assert ag.ag_envelope[656].allows(112) is True
    assert ag.ag_envelope[656].allows(128) is False


def test_tune_batches_thins_dense_decode_ladder_and_preserves_endpoints() -> None:
    dense_decode = [1, 2, 4, *range(8, 256, 8), *range(256, 1025, 16)]
    assert len(dense_decode) == 83

    thinned = pcie_ipc._tune_batches(1024, dense_decode)
    assert thinned == (
        1,
        2,
        4,
        8,
        12,
        16,
        24,
        32,
        48,
        64,
        96,
        128,
        192,
        256,
        384,
        512,
        768,
        1024,
    )
    assert len(thinned) <= 20

    # Non-power-of-two max_rows and off-stride graph endpoints are preserved.
    assert pcie_ipc._tune_batches(129, dense_decode) == (
        1,
        2,
        4,
        8,
        12,
        16,
        24,
        32,
        48,
        64,
        96,
        128,
        129,
    )
    off_stride = pcie_ipc._tune_batches(1024, [3, 5, 17, 500, 1000])
    assert {1, 3, 1000, 1024} <= set(off_stride)
    assert len(off_stride) <= 20
    assert pcie_ipc._tune_batches(0, dense_decode) == ()


def test_all_gather_and_sp_setup_thin_tune_batches_while_refining_dense_envelopes(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Dense Decode capture ladders are thinned for workspace.tune() across
    TP AG, SP AG, and SP RS while envelope calibration still refines exact
    non-anchor capture sizes."""
    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
    monkeypatch.setattr(pcie_ipc, "_can_calibrate_against_pynccl", lambda *_: True)
    monkeypatch.setattr(pcie_ipc, "_pcie_ipc_ag_rs_available", True)

    dense_decode = [1, 2, 4, *range(8, 256, 8), *range(256, 1025, 16)]
    latency_us: dict[str, float] = {}

    ag_ws = Mock(supports=Mock(return_value=True))

    def _ag_call(inp, out=None):
        rows, w = inp.shape
        if w == 16160:
            latency_us["last"] = 200.0 if rows < 48 else 7.2 * rows
        elif w == 5120:
            latency_us["last"] = 20.0 if rows <= 40 else 95.0
        else:
            latency_us["last"] = 35.0 if rows <= 112 else 95.0

    ag_ws.all_gather.side_effect = _ag_call
    ar_ws = Mock(supports=Mock(return_value=True))
    ar_ws.all_reduce.side_effect = lambda inp, out=None: latency_us.__setitem__(
        "last", 20.0 if inp.shape[0] <= 112 else 120.0
    )
    rs_ws = Mock(ordered_4plus4=True, supports=Mock(return_value=True))
    rs_ws.reduce_scatter.side_effect = lambda inp, out=None: latency_us.__setitem__(
        "last", 20.0 if (inp.shape[0] // 8) <= 40 else 120.0
    )

    ag_ctor = Mock(return_value=ag_ws)
    ar_ctor = Mock(return_value=ar_ws)
    rs_ctor = Mock(return_value=rs_ws)
    monkeypatch.setattr(
        pcie_ipc,
        "flashinfer_comm",
        SimpleNamespace(
            PcieIpcAllGatherWorkspace=ag_ctor,
            PcieIpcAllReduceWorkspace=ar_ctor,
            PcieIpcReduceScatterWorkspace=rs_ctor,
        ),
    )

    pynccl = Mock(disabled=False)
    pynccl.all_gather.side_effect = lambda out, inp: latency_us.__setitem__(
        "last",
        130.0
        if inp.shape[1] == 16160 and inp.shape[0] < 48
        else (8.2 * inp.shape[0] if inp.shape[1] == 16160 else 55.0),
    )
    pynccl.all_reduce.side_effect = lambda inp, out: latency_us.__setitem__(
        "last", 60.0
    )
    pynccl.reduce_scatter.side_effect = lambda out, inp: latency_us.__setitem__(
        "last", 60.0
    )

    def _timer(fn, _dev):
        fn()
        return latency_us["last"]

    ag = _uninitialized_ag_comm()
    ag.world_size = 8
    ag.device = torch.device("cpu")
    ag.setup(
        widths=[640, 656, 768, 2560, 16160],
        dtype=torch.bfloat16,
        capture_sizes=dense_decode,
        tune_cache=tmp_path / "pcie_ipc_tp_allgather_dense.json",
        pynccl_comm=pynccl,
        envelope_timer=_timer,
    )

    ag_tune_batches = ag_ctor.call_args.kwargs["tune_batches"]
    assert len(ag_tune_batches) == 18
    assert ag_tune_batches[0] == 1 and ag_tune_batches[-1] == 1024
    for w in (640, 656, 768, 2560):
        assert ag.max_rows[w] == 112
        assert ag.ag_envelope[w].allows(112) is True
        assert ag.ag_envelope[w].allows(120) is False
    assert ag.max_rows[16160] == 128
    assert ag.ag_envelope[16160].allows(32) is False
    assert ag.ag_envelope[16160].allows(48) is True
    assert ag.ag_envelope[16160].allows(128) is True

    # SP AG/RS workspaces also thin dense sp_rows (80 -> 12) while keeping
    # exact non-anchor envelope calibration (rows=40).
    ag_ctor.reset_mock()
    ar = _uninitialized_comm()
    ar.world_size = 8
    ar.device = torch.device("cpu")
    ar.ag_rs_requested = True
    ar.setup(
        hidden_dim=5120,
        dtype=torch.bfloat16,
        capture_sizes=dense_decode,
        tune_cache=tmp_path / "pcie_ipc_allreduce_dense.json",
        pynccl_comm=pynccl,
        envelope_timer=_timer,
    )
    sp_ag_tune = ag_ctor.call_args.kwargs["tune_batches"]
    sp_rs_tune = rs_ctor.call_args.kwargs["tune_batches"]
    assert sp_ag_tune == (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128)
    assert sp_rs_tune == (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128)
    assert ar.sp_ag_max_rows == 40
    assert ar.rs_max_rows == {5120: 40}


def test_explicit_int8_codec_prepares_bf16_for_all_reduce_moe_capture(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """An explicit `int8` codec must prepare BF16 launch configs in both
    `setup()` and `prepare_for_cudagraph_capture()` so `all_reduce_moe` (BF16
    STAGED) never fails inside CUDA Graph capture."""
    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
    monkeypatch.setattr(pcie_ipc, "_can_calibrate_against_pynccl", lambda *_: False)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")

    prepared: dict[str, set[tuple[int, int]]] = {"bf16": set(), "int8": set()}
    capturing = False

    class _FakeInt8Workspace:
        SUPPORTED_CODECS = ("bf16", "int8")
        tune_version = (9, 11)
        int8_tune_version = 1

        def __init__(self, **kwargs):
            self.codec = kwargs.get("codec", "bf16")

        def rebind_stream(self) -> None:
            pass

        def tune(self, widths, *, dtype, tune_group, codec=None) -> None:
            assert codec == "int8"

        def prepare(self, shapes, *, dtype, codec=None) -> None:
            eff = codec or self.codec
            prepared[eff].update((int(r), int(w)) for r, w in shapes)

        def supports(self, inp, *, codec=None) -> bool:
            return True

        def supports_all_reduce_moe(self, inp) -> bool:
            return inp.shape[0] <= 48

        def all_reduce_moe(self, routes, weights, route_ids, shared):
            shape = (int(shared.shape[0]), int(shared.shape[1]))
            if capturing and shape not in prepared["bf16"]:
                raise RuntimeError(
                    f"BF16 launch config for {shape} unresolved during capture"
                )
            return shared

    monkeypatch.setattr(
        pcie_ipc,
        "flashinfer_comm",
        SimpleNamespace(PcieIpcAllReduceWorkspace=_FakeInt8Workspace),
    )

    comm = _uninitialized_comm()
    comm.world_size = 8
    comm.device = torch.device("cpu")
    comm._requested_ar_codec = "int8"
    comm.setup(
        hidden_dim=5120,
        dtype=torch.bfloat16,
        capture_sizes=[8, 16, 32, 64, 128, 256],
        tune_cache=tmp_path / "pcie_ipc_int8_moe.json",
    )
    assert comm.ar_codec == "int8"
    assert (16, 5120) in prepared["bf16"]
    assert (16, 5120) in prepared["int8"]
    assert (45, 5120) not in prepared["bf16"]

    # New capture bucket M=45 (e.g. 15 reqs x 3 spec tokens) is prepared before
    # CUDA Graph capture, preventing `all_reduce_moe` from crashing on capture.
    comm.prepare_for_cudagraph_capture(45, None)
    assert (45, 5120) in prepared["bf16"]
    assert (45, 5120) in prepared["int8"]

    capturing = True
    shared = torch.empty((45, 5120), dtype=torch.bfloat16)
    assert comm.workspace is not None
    out = comm.workspace.all_reduce_moe(shared, shared, shared, shared)
    assert out is shared


def test_non_monotonic_multi_flip_envelope_refinement() -> None:
    """Multi-flip curves refine the widest unrefined flip bracket first so a
    tight early flip cannot starve a wide second transition (e.g. TP8 AG
    SM-Win -> NCCL-Loss -> CopyEngine-Win)."""
    from vllm.distributed.device_communicators.pcie_ipc_envelope import (
        _next_codec_refinement_row,
        _next_refinement_row,
    )

    eligible = [
        1,
        8,
        16,
        24,
        32,
        40,
        48,
        56,
        64,
        80,
        96,
        112,
        128,
        144,
        160,
        176,
        192,
        208,
        224,
        240,
        256,
    ]
    # Flip 1: (32 Win -> 64 Loss) has 3 unmeasured rows [40, 48, 56].
    # Flip 2: (128 Loss -> 256 Win) has 7 unmeasured rows [144..240].
    measured = {1: True, 32: True, 64: False, 128: False, 256: True}
    first_pick = _next_refinement_row(eligible, measured)
    assert first_pick == 192  # midpoint of the wider (128, 256) flip bracket

    # After narrowing (128, 256) to [144, 160, 176] (len 3), ties go to the
    # earlier flip (32, 64) (also len 3), so both transitions get refined.
    measured[192] = True
    assert _next_refinement_row(eligible, measured) == 48

    # Codec refinement balances bf16->int8 and int8->None transitions too.
    codec_measured: dict[int, str | None] = {
        1: "bf16",
        32: "bf16",
        64: "int8",
        128: "int8",
        256: None,
    }
    assert _next_codec_refinement_row(eligible, codec_measured) == 192
    codec_measured[192] = "int8"
    assert _next_codec_refinement_row(eligible, codec_measured) == 48


def test_resolve_and_dispatch_all_reduce_moe_int8_and_bf16_fallback() -> None:
    """`resolve_moe_codec` / `all_reduce_moe` dispatch TP8 INT8 fused MoE across
    the full calibrated envelope (lifting the BF16 96-row cap), while cleanly
    falling back to BF16 fused MoE (<= max_bf16_tokens) on older workspaces."""
    calls: list[tuple[int, str | None]] = []

    class _Int8MoeWorkspace:
        def supports(self, inp: torch.Tensor, *, codec: str | None = None) -> bool:
            return True

        def supports_all_reduce_moe(
            self, inp: torch.Tensor, *, codec: str | None = None
        ) -> bool:
            if codec == "int8":
                return inp.shape[1] % 128 == 0
            return inp.shape[0] <= 48

        def all_reduce_moe(
            self, routes, weights, route_ids, shared, *, codec: str | None = None
        ):
            calls.append((int(shared.shape[0]), codec))
            return shared

    class _LegacyBf16MoeWorkspace:
        def supports(self, inp: torch.Tensor, *, codec: str | None = None) -> bool:
            return True

        def supports_all_reduce_moe(self, inp: torch.Tensor) -> bool:
            return inp.shape[0] <= 48

        def all_reduce_moe(self, routes, weights, route_ids, shared):
            calls.append((int(shared.shape[0]), "legacy_bf16"))
            return shared

    from vllm.distributed.device_communicators.pcie_ipc_envelope import (
        EnvelopeDecision,
    )

    comm = _uninitialized_comm()
    comm.disabled = False
    comm.world_size = 8
    comm.device = torch.device("cpu")
    comm.dtype = torch.bfloat16
    comm.widths = frozenset({5120})
    comm.ar_codec = "auto"
    comm.ar_envelope = {
        5120: EnvelopeDecision.from_codec_points(
            [(1, "bf16"), (8, "bf16"), (20, "int8"), (256, "int8"), (320, None)]
        )
    }
    comm.workspace = _Int8MoeWorkspace()

    # Fake CUDA tensor attributes without requiring a live GPU.
    def _fake_tensor(rows: int) -> Any:
        t = Mock()
        t.is_cuda = True
        t.is_contiguous.return_value = True
        t.dim.return_value = 2
        t.dtype = torch.bfloat16
        t.shape = (rows, 5120)
        t.element_size.return_value = 2
        return t

    # Patch stream compatibility since fake tensors live on CPU.
    orig_stream_ok = pcie_ipc._stream_compatible
    pcie_ipc._stream_compatible = lambda *_a, **_k: True
    try:
        # auto: M=5 -> bf16, M=20 -> int8, M=192 (>96) -> int8, M=320 -> None.
        t5, t20, t192, t320 = (
            _fake_tensor(5),
            _fake_tensor(20),
            _fake_tensor(192),
            _fake_tensor(320),
        )
        assert comm.resolve_moe_codec(t5, max_bf16_tokens=96) == "bf16"
        assert comm.resolve_moe_codec(t20, max_bf16_tokens=96) == "int8"
        assert comm.resolve_moe_codec(t192, max_bf16_tokens=96) == "int8"
        assert comm.resolve_moe_codec(t320, max_bf16_tokens=96) is None

        comm.all_reduce_moe(t5, t5, t5, t5, codec="bf16")
        comm.all_reduce_moe(t192, t192, t192, t192, codec="int8")
        assert calls == [(5, "bf16"), (192, "int8")]

        # Explicit ar_codec="int8" workspace falling back to BF16 MoE must still
        # pass codec="bf16" so FlashInfer does not default to workspace.codec="int8".
        calls.clear()
        comm.ar_codec = "int8"
        comm.all_reduce_moe(t5, t5, t5, t5, codec="bf16")
        assert calls == [(5, "bf16")]
        comm.ar_codec = "auto"

        # Older FlashInfer without `codec=` on `supports_all_reduce_moe` or
        # `all_reduce_moe`: falls back to BF16 within cap (M=20) and returns None
        # above cap (M=192).
        calls.clear()
        comm.workspace = _LegacyBf16MoeWorkspace()
        assert comm.resolve_moe_codec(t20, max_bf16_tokens=96) == "bf16"
        assert comm.resolve_moe_codec(t192, max_bf16_tokens=96) is None
        comm.all_reduce_moe(t20, t20, t20, t20, codec="bf16")
        assert calls == [(20, "legacy_bf16")]
    finally:
        pcie_ipc._stream_compatible = orig_stream_ok


@pytest.mark.parametrize(
    "name",
    [
        "FLASHINFER_PCIE_IPC_LAMPORT_4P4",
        "FLASHINFER_PCIE_IPC_ENABLE_PDL",
        "FLASHINFER_PCIE_IPC_TUNING",
    ],
)
def test_calibration_cache_key_follows_flashinfer_pcie_ipc_flags(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Toggling FlashInfer PCIe IPC runtime switches invalidates envelope
    caches, while equivalent bool/int spellings share one canonical key."""
    for var in (
        "FLASHINFER_PCIE_IPC_LAMPORT_4P4",
        "FLASHINFER_PCIE_IPC_ENABLE_PDL",
        "FLASHINFER_PCIE_IPC_TUNING",
    ):
        monkeypatch.delenv(var, raising=False)

    dev = torch.device("cpu")
    base_sig = build_env_signature(dev, 8, None)
    assert base_sig["fi_pcie_ipc_settings"] == {
        "FLASHINFER_PCIE_IPC_LAMPORT_4P4": "0",
        "FLASHINFER_PCIE_IPC_ENABLE_PDL": "0",
        "FLASHINFER_PCIE_IPC_TUNING": "0",
    }
    base_key = _calibration_key()

    # Equivalent disabled spellings normalize identically to unset.
    for falsy in ("", "0", "false", "False", " off ", "NO"):
        monkeypatch.setenv(name, falsy)
        assert build_env_signature(dev, 8, None)["fi_pcie_ipc_settings"][name] == "0"
        assert _calibration_key() == base_key

    # Enabling the flag produces a distinct cache key; equivalent truthy
    # spellings normalize identically to "1".
    monkeypatch.setenv(name, "1")
    enabled_key = _calibration_key()
    assert build_env_signature(dev, 8, None)["fi_pcie_ipc_settings"][name] == "1"
    assert enabled_key != base_key
    for truthy in ("true", "True", " YES ", "on"):
        monkeypatch.setenv(name, truthy)
        assert build_env_signature(dev, 8, None)["fi_pcie_ipc_settings"][name] == "1"
        assert _calibration_key() == enabled_key

    # Non-boolean numeric/custom values stay normalized and distinct.
    monkeypatch.setenv(name, " 2 ")
    assert build_env_signature(dev, 8, None)["fi_pcie_ipc_settings"][name] == "2"
    assert _calibration_key() not in (base_key, enabled_key)


def test_lamport_4p4_flag_invalidates_stale_int8_envelope_and_selects_bf16_le_80kib(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Enabling `FLASHINFER_PCIE_IPC_LAMPORT_4P4=1` on TP8 invalidates stale
    `int8`-winning envelopes, benchmarks BF16 Lamport 4+4 vs INT8 cleanly at
    the 80 KiB cliff, and routes both `all_reduce` and `all_reduce_moe` to
    explicit `codec="bf16"` for `payload_bytes <= 81920` (`M <= 8` @ H=5120)."""
    for var in (
        "FLASHINFER_PCIE_IPC_LAMPORT_4P4",
        "FLASHINFER_PCIE_IPC_ENABLE_PDL",
        "FLASHINFER_PCIE_IPC_TUNING",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
    monkeypatch.setattr(pcie_ipc, "_can_calibrate_against_pynccl", lambda *_: True)

    # Dense decode ladder including M=6, 8 (<= 80 KiB) and M=9 (> 80 KiB).
    capture_sizes = list(range(1, 17)) + [24, 32, 48, 64, 96, 128, 192, 256, 384]
    tune_cache = tmp_path / "pcie_ipc_allreduce_tp_0-1-2-3-4-5-6-7.json"

    def _cuda_proxy(rows: int, width: int = 5120) -> Any:
        return SimpleNamespace(
            is_cuda=True,
            is_contiguous=lambda: True,
            dim=lambda: 2,
            shape=(rows, width),
            dtype=torch.bfloat16,
            numel=lambda: rows * width,
            element_size=lambda: 2,
        )

    def _run_setup():
        lamport_on = pcie_ipc_envelope.fi_pcie_ipc_lamport_4p4_enabled()
        timer_calls = 0
        probed_codecs: dict[int, set[str]] = {}
        ar_calls: list[tuple[int, str | None]] = []
        moe_calls: list[tuple[int, str | None]] = []
        latency_us = {"last": 0.0}

        class _FakeLamportWorkspace:
            SUPPORTED_CODECS = ("bf16", "int8")
            tune_version = (9, 11)
            int8_tune_version = 3

            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def rebind_stream(self) -> None:
                pass

            def tune(self, widths, *, dtype, tune_group, codec=None) -> None:
                pass

            def prepare(self, shapes, *, dtype, codec=None) -> None:
                pass

            def supports(self, inp, *, codec=None) -> bool:
                return True

            def supports_all_reduce_moe(self, inp, *, codec: str | None = None) -> bool:
                if codec == "int8":
                    return inp.shape[1] % 128 == 0
                return inp.shape[0] <= 48

            def all_reduce(self, inp, out=None, *, codec=None):
                rows, width = inp.shape
                eff = codec or "bf16"
                probed_codecs.setdefault(rows, set()).add(eff)
                ar_calls.append((rows, codec))
                payload_bytes = rows * width * inp.element_size()
                if eff == "int8":
                    # Without Lamport 4+4, INT8 beats BF16 even at M=6..8.
                    latency_us["last"] = 22.0 + 0.30 * rows if rows <= 256 else 400.0
                elif lamport_on and payload_bytes <= 81920:
                    # With Lamport 4+4, BF16 beats INT8 across M=1..8 (<= 80 KiB).
                    latency_us["last"] = 13.0 + 0.40 * rows
                else:
                    latency_us["last"] = 26.0 + 0.80 * rows
                return inp

            def all_reduce_moe(
                self, routes, weights, route_ids, shared, *, codec: str | None = None
            ):
                moe_calls.append((int(shared.shape[0]), codec))
                return shared

        ws_holder: dict[str, Any] = {}

        def _ws_factory(**kw):
            ws = _FakeLamportWorkspace(**kw)
            ws_holder["ws"] = ws
            return ws

        ws_factory_mock: Any = Mock(side_effect=_ws_factory)
        ws_factory_mock.SUPPORTED_CODECS = ("bf16", "int8")
        monkeypatch.setattr(
            pcie_ipc,
            "flashinfer_comm",
            SimpleNamespace(PcieIpcAllReduceWorkspace=ws_factory_mock),
        )

        pynccl = Mock(disabled=False)
        pynccl.all_reduce.side_effect = lambda inp, out: latency_us.__setitem__(
            "last", 35.0 + 0.65 * inp.shape[0]
        )

        def _timer(fn, _dev):
            nonlocal timer_calls
            timer_calls += 1
            fn()
            return latency_us["last"]

        comm = _uninitialized_comm()
        comm.world_size = 8
        comm.device = torch.device("cpu")
        comm._requested_ar_codec = "auto"
        comm.setup(
            hidden_dim=5120,
            dtype=torch.bfloat16,
            capture_sizes=capture_sizes,
            tune_cache=tune_cache,
            pynccl_comm=pynccl,
            envelope_timer=_timer,
        )
        return comm, ws_holder["ws"], probed_codecs, ar_calls, moe_calls, timer_calls

    # 1. Baseline (LAMPORT_4P4=0): stale envelope caches int8 for M=6 and M=8.
    comm_off, _ws_off, _, _, _, calls_off = _run_setup()
    assert calls_off > 0
    assert comm_off.ar_envelope[5120].codec_for(6) == "int8"
    assert comm_off.ar_envelope[5120].codec_for(8) == "int8"

    # 2. Flip FLASHINFER_PCIE_IPC_LAMPORT_4P4=1 on the SAME tune_cache:
    #    must invalidate stale cache, benchmark bf16 vs int8 around the 80 KiB
    #    boundary (M=8 and M=9), and route M <= 8 to explicit codec="bf16".
    monkeypatch.setenv("FLASHINFER_PCIE_IPC_LAMPORT_4P4", "1")
    comm_on, ws_on, probed_on, ar_calls, moe_calls, calls_on = _run_setup()
    assert calls_on > 0
    assert 8 in ws_on.kwargs["tune_batches"]
    assert 9 in ws_on.kwargs["tune_batches"]
    assert probed_on[8] == {"bf16", "int8"}
    assert probed_on[9] == {"bf16", "int8"}
    dec = comm_on.ar_envelope[5120]
    for m in (1, 2, 4, 6, 8):
        assert dec.codec_for(m) == "bf16"
    for m in (9, 12, 16, 64, 256):
        assert dec.codec_for(m) == "int8"
    assert dec.codec_for(384) is None

    ar_calls.clear()
    moe_calls.clear()
    for m, expected_codec in ((6, "bf16"), (8, "bf16"), (9, "int8"), (64, "int8")):
        t = _cuda_proxy(m, 5120)
        assert comm_on.should_use(t) is True
        comm_on.all_reduce(t)
        moe_codec = comm_on.resolve_moe_codec(t, max_bf16_tokens=96)
        assert moe_codec == expected_codec
        comm_on.all_reduce_moe(t, t, t, t, codec=moe_codec)
    assert ar_calls == [(6, "bf16"), (8, "bf16"), (9, "int8"), (64, "int8")]
    assert moe_calls == [(6, "bf16"), (8, "bf16"), (9, "int8"), (64, "int8")]

    # Non-power-of-2 width (H=6144 -> 6 rows = 73728 B <= 80 KiB, 7 rows = 86016 B).
    thinned_h6144 = pcie_ipc._select_pcie_ipc_tune_batches(
        list(range(1, 33)), 6144, torch.bfloat16, 8
    )
    assert 6 in thinned_h6144 and 7 in thinned_h6144

    # 3. Equivalent truthy spelling ("true") hits the cached LAMPORT_4P4 envelope.
    monkeypatch.setenv("FLASHINFER_PCIE_IPC_LAMPORT_4P4", "true")
    comm_hit, _, _, _, _, calls_hit = _run_setup()
    assert calls_hit == 0
    assert comm_hit.ar_envelope[5120].codec_for(6) == "bf16"
    assert comm_hit.ar_envelope[5120].codec_for(9) == "int8"

    # 4. Flipping FLASHINFER_PCIE_IPC_ENABLE_PDL=1 invalidates the cache cleanly.
    monkeypatch.setenv("FLASHINFER_PCIE_IPC_ENABLE_PDL", "1")
    _comm_pdl, _, _, _, _, calls_pdl = _run_setup()
    assert calls_pdl > 0


def test_pcie_ipc_fused_ar_post_collapse_wrappers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`FlashInferPcieIpcAllReduce`, `CudaCommunicator`, and `GroupCoordinator`
    gate and forward FlashInfer FI!26 `all_reduce[_moe]_post_collapse`."""
    from vllm.distributed.device_communicators.pcie_transport import TransportContext

    plain_calls: list[dict[str, Any]] = []
    moe_calls: list[dict[str, Any]] = []
    support_kwargs_seen: list[dict[str, Any]] = []

    class _FakePostCollapseWorkspace:
        def __init__(self, default_max_bytes: int = 81920) -> None:
            self.default_max_bytes = default_max_bytes

        def supports_all_reduce_post_collapse(
            self, tensor: torch.Tensor, **kwargs: Any
        ) -> bool:
            support_kwargs_seen.append(dict(kwargs))
            cap = kwargs.get("max_bytes", self.default_max_bytes)
            rows, hidden = tensor.shape
            return (
                tensor.dtype == torch.bfloat16
                and rows > 0
                and hidden % 256 == 0
                and rows * hidden * 2 <= cap
            )

        def all_reduce_post_collapse(
            self,
            inp,
            residual,
            post_mix,
            comb_mix,
            pre_mix,
            norm_weight,
            norm_eps,
            *,
            write_aux=False,
            inplace_residual=False,
            enable_pdl=None,
        ):
            plain_calls.append(
                {
                    "rows": inp.shape[0],
                    "pre_mix": pre_mix,
                    "write_aux": write_aux,
                    "inplace_residual": inplace_residual,
                    "enable_pdl": enable_pdl,
                    "norm_eps": norm_eps,
                }
            )
            return residual, inp, ("aux" if write_aux else "empty_aux")

        def all_reduce_moe_post_collapse(
            self,
            routes,
            route_weights,
            route_ids,
            shared,
            residual,
            post_mix,
            comb_mix,
            pre_mix,
            norm_weight,
            norm_eps,
            *,
            write_aux=False,
            inplace_residual=False,
            enable_pdl=None,
        ):
            moe_calls.append(
                {
                    "rows": shared.shape[0],
                    "top_k": route_weights.shape[1],
                    "pre_mix": pre_mix,
                    "write_aux": write_aux,
                    "inplace_residual": inplace_residual,
                    "enable_pdl": enable_pdl,
                    "norm_eps": norm_eps,
                }
            )
            return residual, shared, ("aux" if write_aux else "empty_aux")

    def _cuda_proxy(
        shape: tuple[int, ...],
        dtype: torch.dtype = torch.bfloat16,
        contiguous: bool = True,
    ) -> Any:
        numel = 1
        for d in shape:
            numel *= d
        return SimpleNamespace(
            is_cuda=True,
            is_contiguous=lambda: contiguous,
            dim=lambda: len(shape),
            shape=shape,
            dtype=dtype,
            numel=lambda: numel,
            element_size=lambda: dtype.itemsize,
        )

    comm = _uninitialized_comm()
    comm.world_size = 8
    comm.dtype = torch.bfloat16
    comm.widths = frozenset({5120})
    comm.workspace = _FakePostCollapseWorkspace()

    cuda_comm = cuda_communicator.CudaCommunicator.__new__(
        cuda_communicator.CudaCommunicator
    )
    cuda_comm.fi_pcie_ipc_ar_comm = comm

    group = GroupCoordinator.__new__(GroupCoordinator)
    group.world_size = 8
    group.device_communicator = cuda_comm

    monkeypatch.setattr(pcie_ipc, "_stream_compatible", lambda *_a, **_k: True)
    monkeypatch.setattr("vllm.v1.worker.ubatching.dbo_enabled", lambda *_a, **_k: False)

    t6 = _cuda_proxy((6, 5120))
    t8 = _cuda_proxy((8, 5120))
    t9 = _cuda_proxy((9, 5120))
    rw6 = _cuda_proxy((6, 6), dtype=torch.float32)
    rw3 = _cuda_proxy((6, 3), dtype=torch.float32)
    rw4 = _cuda_proxy((6, 4), dtype=torch.float32)
    res6 = _cuda_proxy((6, 4, 5120))
    post6 = _cuda_proxy((6, 4), dtype=torch.float32)
    comb6 = _cuda_proxy((6, 4, 4), dtype=torch.float32)
    pre6 = _cuda_proxy((6, 4), dtype=torch.float32)
    nw = _cuda_proxy((5120,))
    routes6 = _cuda_proxy((36, 5120))
    rids6 = _cuda_proxy((6, 6), dtype=torch.int32)

    assert group.supports_all_reduce_post_collapse(t6) is True
    assert group.supports_all_reduce_post_collapse(t8) is True
    assert group.supports_all_reduce_post_collapse(t9) is False
    # Wrapper must NOT hardcode max_bytes=81920 when delegating default checks.
    assert support_kwargs_seen == [{}, {}, {}]
    assert group.supports_all_reduce_moe_post_collapse(t6, rw6) is True
    assert group.supports_all_reduce_moe_post_collapse(t6, rw3) is True
    assert group.supports_all_reduce_moe_post_collapse(t6, rw4) is False
    assert group.supports_all_reduce_moe_post_collapse(t9, rw6) is False
    assert all(kw == {} for kw in support_kwargs_seen)

    # super-fi27 workspace (Lamport <= 8, HC INT8 M=9..192+): M=6 and M=64 both
    # pass without hardcoded 81920 cap.
    t64 = _cuda_proxy((64, 5120))
    rw64 = _cuda_proxy((64, 6), dtype=torch.float32)
    comm.workspace = _FakePostCollapseWorkspace(default_max_bytes=192 * 5120 * 2)
    support_kwargs_seen.clear()
    assert group.supports_all_reduce_post_collapse(t6) is True
    assert group.supports_all_reduce_post_collapse(t64) is True
    assert group.supports_all_reduce_moe_post_collapse(t64, rw64) is True
    assert support_kwargs_seen == [{}, {}, {}]
    # Explicit max_bytes override still forwards cleanly when requested.
    assert group.supports_all_reduce_post_collapse(t64, max_bytes=81920) is False
    assert support_kwargs_seen[-1] == {"max_bytes": 81920}
    comm.workspace = _FakePostCollapseWorkspace(default_max_bytes=81920)
    assert (
        comm.supports_all_reduce_post_collapse(
            t6, context=TransportContext.SM_CONTENDED_DBO
        )
        is False
    )

    # Dispatch plain (with pre_mix=None & write_aux=True) and MoE (TopK=6).
    out_r, out_x, out_aux = group.all_reduce_post_collapse(
        t6,
        res6,
        post6,
        comb6,
        None,
        nw,
        1e-6,
        write_aux=True,
        inplace_residual=True,
    )
    assert (out_r, out_x, out_aux) == (res6, t6, "aux")
    assert plain_calls == [
        {
            "rows": 6,
            "pre_mix": None,
            "write_aux": True,
            "inplace_residual": True,
            "enable_pdl": None,
            "norm_eps": 1e-6,
        }
    ]

    out_r2, out_x2, out_aux2 = group.all_reduce_moe_post_collapse(
        routes6,
        rw6,
        rids6,
        t6,
        res6,
        post6,
        comb6,
        pre6,
        nw,
        1e-6,
        write_aux=False,
        inplace_residual=False,
    )
    assert (out_r2, out_x2, out_aux2) == (res6, t6, "empty_aux")
    assert moe_calls == [
        {
            "rows": 6,
            "top_k": 6,
            "pre_mix": pre6,
            "write_aux": False,
            "inplace_residual": False,
            "enable_pdl": None,
            "norm_eps": 1e-6,
        }
    ]

    # DBO active or non-TP8 or older FlashInfer workspace cleanly returns False.
    monkeypatch.setattr("vllm.v1.worker.ubatching.dbo_enabled", lambda *_a, **_k: True)
    assert group.supports_all_reduce_post_collapse(t6) is False
    assert group.supports_all_reduce_moe_post_collapse(t6, rw6) is False

    monkeypatch.setattr("vllm.v1.worker.ubatching.dbo_enabled", lambda *_a, **_k: False)
    group.world_size = 4
    assert group.supports_all_reduce_post_collapse(t6) is False
    group.world_size = 8

    comm.workspace = SimpleNamespace()  # older FI build without FI!26
    assert group.supports_all_reduce_post_collapse(t6) is False
    assert group.supports_all_reduce_moe_post_collapse(t6, rw6) is False


def test_pcie_ipc_fused_ar_post_collapse_mxfp8_fi28_and_legacy_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FI!28 `mxfp8_mode in (0, 1, 2)`, `mxfp8_pad_rows`, and `mxfp8_out`
    forward cleanly through `GroupCoordinator` -> `CudaCommunicator` ->
    `FlashInferPcieIpcAllReduce` -> workspace, while older FI!26/FI!27
    workspaces gracefully accept `mxfp8_mode=0` and reject `mxfp8_mode in (1, 2)`."""
    support_calls: list[dict[str, Any]] = []
    plain_calls: list[dict[str, Any]] = []
    moe_calls: list[dict[str, Any]] = []

    class _FakeFi28Workspace:
        def supports_all_reduce_post_collapse(
            self,
            tensor: torch.Tensor,
            *,
            max_bytes: int | None = None,
            mxfp8_mode: int = 0,
        ) -> bool:
            support_calls.append({"max_bytes": max_bytes, "mxfp8_mode": mxfp8_mode})
            rows, hidden = tensor.shape
            if mxfp8_mode not in (0, 1, 2):
                return False
            if mxfp8_mode != 0 and hidden % 128 != 0:
                return False
            cap = 192 * 5120 * 2 if max_bytes is None else max_bytes
            return rows * hidden * 2 <= cap

        def all_reduce_post_collapse(
            self,
            inp,
            residual,
            post_mix,
            comb_mix,
            pre_mix,
            norm_weight,
            norm_eps,
            *,
            write_aux=False,
            inplace_residual=False,
            mxfp8_mode=0,
            mxfp8_pad_rows=0,
            mxfp8_out=None,
            enable_pdl=None,
        ):
            rows, hidden = inp.shape
            plain_calls.append(
                {
                    "rows": rows,
                    "mxfp8_mode": mxfp8_mode,
                    "mxfp8_pad_rows": mxfp8_pad_rows,
                    "has_mxfp8_out": mxfp8_out is not None,
                    "write_aux": write_aux,
                    "inplace_residual": inplace_residual,
                }
            )
            if mxfp8_mode in (1, 2) and mxfp8_out is not None:
                pad = max(rows, int(mxfp8_pad_rows))
                codes = torch.zeros((pad, hidden), dtype=torch.float8_e4m3fn)
                compact = (
                    torch.zeros((rows, hidden // 32), dtype=torch.uint8)
                    if mxfp8_mode == 2
                    else None
                )
                swiz = torch.zeros(
                    ((pad + 127) // 128 * (hidden // 128) * 512,), dtype=torch.uint8
                )
                mxfp8_out.append((codes[:rows], compact, swiz))
            return residual, inp, ("aux" if write_aux else "empty_aux")

        def all_reduce_moe_post_collapse(
            self,
            routes,
            route_weights,
            route_ids,
            shared,
            residual,
            post_mix,
            comb_mix,
            pre_mix,
            norm_weight,
            norm_eps,
            *,
            write_aux=False,
            inplace_residual=False,
            mxfp8_mode=0,
            mxfp8_pad_rows=0,
            mxfp8_out=None,
            enable_pdl=None,
        ):
            rows, hidden = shared.shape
            moe_calls.append(
                {
                    "rows": rows,
                    "top_k": route_weights.shape[1],
                    "mxfp8_mode": mxfp8_mode,
                    "mxfp8_pad_rows": mxfp8_pad_rows,
                    "has_mxfp8_out": mxfp8_out is not None,
                }
            )
            if mxfp8_mode in (1, 2) and mxfp8_out is not None:
                pad = max(rows, int(mxfp8_pad_rows))
                codes = torch.zeros((pad, hidden), dtype=torch.float8_e4m3fn)
                compact = (
                    torch.zeros((rows, hidden // 32), dtype=torch.uint8)
                    if mxfp8_mode == 2
                    else None
                )
                swiz = torch.zeros(
                    ((pad + 127) // 128 * (hidden // 128) * 512,), dtype=torch.uint8
                )
                mxfp8_out.append((codes[:rows], compact, swiz))
            return residual, shared, ("aux" if write_aux else "empty_aux")

    class _LegacyFi26Workspace:
        """Older FI!26/FI!27 workspace without mxfp8_mode/mxfp8_pad_rows/mxfp8_out."""

        def supports_all_reduce_post_collapse(
            self, tensor: torch.Tensor, *, max_bytes: int | None = None
        ) -> bool:
            del tensor, max_bytes
            return True

        def all_reduce_post_collapse(
            self,
            inp,
            residual,
            post_mix,
            comb_mix,
            pre_mix,
            norm_weight,
            norm_eps,
            *,
            write_aux=False,
            inplace_residual=False,
            enable_pdl=None,
        ):
            return residual, inp, ("aux" if write_aux else "empty_aux")

        def all_reduce_moe_post_collapse(
            self,
            routes,
            route_weights,
            route_ids,
            shared,
            residual,
            post_mix,
            comb_mix,
            pre_mix,
            norm_weight,
            norm_eps,
            *,
            write_aux=False,
            inplace_residual=False,
            enable_pdl=None,
        ):
            return residual, shared, ("aux" if write_aux else "empty_aux")

    def _cuda_proxy(
        shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16
    ) -> Any:
        numel = 1
        for d in shape:
            numel *= d
        return SimpleNamespace(
            is_cuda=True,
            is_contiguous=lambda: True,
            dim=lambda: len(shape),
            shape=shape,
            dtype=dtype,
            numel=lambda: numel,
            element_size=lambda: dtype.itemsize,
        )

    comm = _uninitialized_comm()
    comm.world_size = 8
    comm.dtype = torch.bfloat16
    comm.widths = frozenset({5120})
    comm.workspace = _FakeFi28Workspace()

    cuda_comm = cuda_communicator.CudaCommunicator.__new__(
        cuda_communicator.CudaCommunicator
    )
    cuda_comm.fi_pcie_ipc_ar_comm = comm

    group = GroupCoordinator.__new__(GroupCoordinator)
    group.world_size = 8
    group.device_communicator = cuda_comm

    monkeypatch.setattr(pcie_ipc, "_stream_compatible", lambda *_a, **_k: True)
    monkeypatch.setattr("vllm.v1.worker.ubatching.dbo_enabled", lambda *_a, **_k: False)

    t48 = _cuda_proxy((48, 5120))
    rw48 = _cuda_proxy((48, 6), dtype=torch.float32)
    routes48 = _cuda_proxy((48 * 6, 5120))
    rids48 = _cuda_proxy((48, 6), dtype=torch.int32)
    res48 = _cuda_proxy((48, 4, 5120))
    post48 = _cuda_proxy((48, 4), dtype=torch.float32)
    comb48 = _cuda_proxy((48, 4, 4), dtype=torch.float32)
    pre48 = _cuda_proxy((48, 4), dtype=torch.float32)
    nw = _cuda_proxy((5120,))

    # 1. FI!28 supports mxfp8_mode in (0, 1, 2) and rejects invalid modes.
    assert group.supports_all_reduce_post_collapse(t48, mxfp8_mode=0) is True
    assert group.supports_all_reduce_post_collapse(t48, mxfp8_mode=1) is True
    assert group.supports_all_reduce_post_collapse(t48, mxfp8_mode=2) is True
    assert group.supports_all_reduce_moe_post_collapse(t48, rw48, mxfp8_mode=1) is True
    assert group.supports_all_reduce_moe_post_collapse(t48, rw48, mxfp8_mode=2) is True
    assert group.supports_all_reduce_post_collapse(t48, mxfp8_mode=3) is False
    assert (
        group.supports_all_reduce_moe_post_collapse(t48, rw48, mxfp8_mode=-1) is False
    )
    assert [c["mxfp8_mode"] for c in support_calls] == [0, 1, 2, 1, 2]

    # 2. Plain mxfp8_mode=2 forwards pad_rows & populates mxfp8_out with compact+swiz.
    ffn_out: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]] = []
    group.all_reduce_post_collapse(
        t48,
        res48,
        post48,
        comb48,
        pre48,
        nw,
        1e-6,
        write_aux=False,
        inplace_residual=True,
        mxfp8_mode=2,
        mxfp8_pad_rows=64,
        mxfp8_out=ffn_out,
    )
    assert plain_calls[-1] == {
        "rows": 48,
        "mxfp8_mode": 2,
        "mxfp8_pad_rows": 64,
        "has_mxfp8_out": True,
        "write_aux": False,
        "inplace_residual": True,
    }
    assert len(ffn_out) == 1
    codes, compact, swiz = ffn_out[0]
    assert codes.shape == (48, 5120) and codes.dtype == torch.float8_e4m3fn
    assert compact is not None and compact.shape == (48, 160)
    assert swiz.ndim == 1 and swiz.dtype == torch.uint8

    # 3. MoE mxfp8_mode=1 forwards pad_rows & populates mxfp8_out with swiz-only.
    attn_out: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]] = []
    group.all_reduce_moe_post_collapse(
        routes48,
        rw48,
        rids48,
        t48,
        res48,
        post48,
        comb48,
        pre48,
        nw,
        1e-6,
        mxfp8_mode=1,
        mxfp8_pad_rows=48,
        mxfp8_out=attn_out,
    )
    assert moe_calls[-1] == {
        "rows": 48,
        "top_k": 6,
        "mxfp8_mode": 1,
        "mxfp8_pad_rows": 48,
        "has_mxfp8_out": True,
    }
    assert len(attn_out) == 1
    m_codes, m_compact, m_swiz = attn_out[0]
    assert m_codes.shape == (48, 5120) and m_compact is None and m_swiz.ndim == 1

    # 4. Legacy FI!26/FI!27 workspace: mxfp8_mode=0 works, mxfp8_mode=1|2 returns False.
    comm.workspace = _LegacyFi26Workspace()
    assert group.supports_all_reduce_post_collapse(t48, mxfp8_mode=0) is True
    assert group.supports_all_reduce_moe_post_collapse(t48, rw48, mxfp8_mode=0) is True
    assert group.supports_all_reduce_post_collapse(t48, mxfp8_mode=1) is False
    assert group.supports_all_reduce_post_collapse(t48, mxfp8_mode=2) is False
    assert group.supports_all_reduce_moe_post_collapse(t48, rw48, mxfp8_mode=1) is False
    assert group.supports_all_reduce_moe_post_collapse(t48, rw48, mxfp8_mode=2) is False
    out_r, out_x, out_aux = group.all_reduce_post_collapse(
        t48, res48, post48, comb48, pre48, nw, 1e-6, mxfp8_mode=0
    )
    assert (out_r, out_x, out_aux) == (res48, t48, "empty_aux")


def test_warmup_pcie_ipc_includes_decode_request_capture_sizes_for_drafter(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """`warmup_flashinfer_pcie_ipc` merges `decode_cudagraph_capture_request_sizes`
    so draft M=1..4 shapes (below target spec-decode `cudagraph_capture_sizes`
    multiples of 1+K) are tuned, prepared, and envelope-calibrated."""
    from vllm.distributed import parallel_state

    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
    ar_c = Mock(disabled=False, world_size=8)
    ag_c = Mock(disabled=False, world_size=8)
    tp_comm = cuda_communicator.CudaCommunicator.__new__(
        cuda_communicator.CudaCommunicator
    )
    tp_comm.fi_pcie_ipc_ar_comm = ar_c
    tp_comm.fi_pcie_ipc_ag_comm = ag_c
    tp_comm.pynccl_comm = Mock(disabled=False)
    tp_comm.pcie_dma_ring = None
    tp_comm._owns_pcie_dma_ring = False

    target_sizes = [5, 10, 15, 20, 40, 80, 160]
    draft_req_sizes = [1, 2, 3, 4, 8, 16, 32]
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                cudagraph_capture_sizes=target_sizes,
                decode_cudagraph_capture_request_sizes=draft_req_sizes,
                cudagraph_mode=None,
            )
        ),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16, get_hidden_size=lambda: 7168
        ),
        model_runner=SimpleNamespace(
            model=torch.nn.Linear(4, 4),
            speculator=SimpleNamespace(model=torch.nn.Linear(4, 4)),
            model_state=None,
        ),
    )
    monkeypatch.setattr(
        "vllm.model_executor.warmup.flashinfer_autotune_cache.flashinfer_autotune_root",
        lambda: tmp_path,
    )
    monkeypatch.setattr(
        parallel_state,
        "get_tp_group",
        lambda: SimpleNamespace(device_communicator=tp_comm, ranks=list(range(8))),
    )
    monkeypatch.setattr(parallel_state, "_DCP", None)

    pcie_ipc.warmup_flashinfer_pcie_ipc(worker)
    expected = sorted({*target_sizes, *draft_req_sizes})
    assert ar_c.setup.call_args.kwargs["capture_sizes"] == expected
    assert ag_c.setup.call_args.kwargs["capture_sizes"] == expected
    assert ar_c.setup.call_args.kwargs["capture_sizes"][:4] == [1, 2, 3, 4]
