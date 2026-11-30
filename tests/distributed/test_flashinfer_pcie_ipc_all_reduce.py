# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.distributed.device_communicators import cuda_communicator
from vllm.distributed.device_communicators import (
    flashinfer_pcie_ipc_all_reduce as pcie_ipc,
)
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
    comm.dtype = None
    comm.max_bytes = None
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
    comm.max_bytes = pcie_ipc._ALL_REDUCE_MAX_BYTES[8]
    comm.widths = frozenset({5120})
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
    # 7 BF16 columns are not whole 16-byte packs, and at TP8 (512 KiB/rank cap)
    # more than 16 rows of 16160 BF16 columns exceed the shard cap: left to
    # NCCL. The narrower 640 columns take every row up to the largest batch.
    comm.setup(
        widths={16160, 640, 7},
        dtype=torch.bfloat16,
        capture_sizes=[24, 6, 72, 12],
        tune_cache=cache,
    )

    factory.assert_called_once_with(
        group=comm.group,
        max_numel=16 * 16160,
        dtype=torch.bfloat16,
        # Every count up to 8, the ladder past it and the graph batches.
        tune_batches=(*range(1, 9), 10, 12, 13, 17, 22, 24, 28, 35, 44, 55, 69, 72),
        tune_cache=str(cache),
    )
    workspace.tune.assert_called_once_with([640, 16160])
    assert comm.widths == {640, 16160} and comm.max_rows == {640: 72, 16160: 16}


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

    out = communicator.all_gather(shards[0], dim=-1)

    torch.testing.assert_close(out, torch.cat(shards, dim=-1), rtol=0, atol=0)
    communicator.pynccl_comm.all_gather.assert_not_called()
