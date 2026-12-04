# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from vllm.distributed.device_communicators import pynccl
from vllm.distributed.device_communicators.pynccl import (
    _NCCL_MULTI_SEGMENT_IPC_FIX_VERSION,
    PyNcclCommunicator,
    maybe_disable_nccl_graph_register_for_expandable_segments,
)


def _patch_cuda_and_expandable(
    monkeypatch: pytest.MonkeyPatch,
    *,
    is_cuda: bool = True,
    live_expandable: bool | None = None,
    alloc_conf: str | None = None,
) -> None:
    monkeypatch.delenv("NCCL_GRAPH_REGISTER", raising=False)
    for var in (
        "PYTORCH_ALLOC_CONF",
        "PYTORCH_CUDA_ALLOC_CONF",
        "PYTORCH_HIP_ALLOC_CONF",
    ):
        monkeypatch.delenv(var, raising=False)
    if alloc_conf is not None:
        monkeypatch.setenv("PYTORCH_ALLOC_CONF", alloc_conf)
    monkeypatch.setattr(
        "vllm.platforms.current_platform.is_cuda",
        lambda: is_cuda,
    )
    monkeypatch.setattr(
        pynccl,
        "expandable_segments_enabled",
        lambda: live_expandable,
    )


def test_disables_nccl_graph_register_on_old_nccl_with_expandable_segments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_cuda_and_expandable(
        monkeypatch,
        is_cuda=True,
        live_expandable=None,
        alloc_conf="expandable_segments:True",
    )
    changed = maybe_disable_nccl_graph_register_for_expandable_segments(
        nccl_version=23102
    )
    assert changed is True
    assert pynccl.os.environ.get("NCCL_GRAPH_REGISTER") == "0"


def test_disables_nccl_graph_register_when_live_allocator_enables_expandable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_cuda_and_expandable(
        monkeypatch,
        is_cuda=True,
        live_expandable=True,
        alloc_conf="expandable_segments:False",
    )
    changed = maybe_disable_nccl_graph_register_for_expandable_segments(
        nccl_version=23102
    )
    assert changed is True
    assert pynccl.os.environ.get("NCCL_GRAPH_REGISTER") == "0"


def test_keeps_nccl_graph_register_unset_on_fixed_nccl_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_cuda_and_expandable(
        monkeypatch,
        is_cuda=True,
        live_expandable=True,
    )
    changed = maybe_disable_nccl_graph_register_for_expandable_segments(
        nccl_version=_NCCL_MULTI_SEGMENT_IPC_FIX_VERSION
    )
    assert changed is False
    assert "NCCL_GRAPH_REGISTER" not in pynccl.os.environ


def test_keeps_nccl_graph_register_unset_without_expandable_segments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_cuda_and_expandable(
        monkeypatch,
        is_cuda=True,
        live_expandable=False,
        alloc_conf="expandable_segments:True",
    )
    changed = maybe_disable_nccl_graph_register_for_expandable_segments(
        nccl_version=23102
    )
    assert changed is False
    assert "NCCL_GRAPH_REGISTER" not in pynccl.os.environ


def test_keeps_nccl_graph_register_unset_on_non_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_cuda_and_expandable(
        monkeypatch,
        is_cuda=False,
        live_expandable=True,
    )
    changed = maybe_disable_nccl_graph_register_for_expandable_segments(
        nccl_version=23102
    )
    assert changed is False
    assert "NCCL_GRAPH_REGISTER" not in pynccl.os.environ


def test_preserves_explicit_nccl_graph_register_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_cuda_and_expandable(
        monkeypatch,
        is_cuda=True,
        live_expandable=True,
    )
    monkeypatch.setenv("NCCL_GRAPH_REGISTER", "1")
    with mock.patch.object(pynccl.logger, "warning_once") as warn_mock:
        changed = maybe_disable_nccl_graph_register_for_expandable_segments(
            nccl_version=23102
        )
    assert changed is False
    assert pynccl.os.environ.get("NCCL_GRAPH_REGISTER") == "1"
    warn_mock.assert_called_once()


def _make_mock_comm(world_size: int = 2) -> tuple[PyNcclCommunicator, mock.MagicMock]:
    comm = object.__new__(PyNcclCommunicator)
    comm.disabled = False
    comm.device = torch.device("cpu")
    comm.world_size = world_size
    comm.comm = mock.MagicMock()
    comm._stream_comms = {}
    nccl_mock = mock.MagicMock()
    comm.nccl = nccl_mock
    return comm, nccl_mock


def test_all_to_all_single_handles_zero_row_tensors() -> None:
    comm, nccl_mock = _make_mock_comm(world_size=2)
    inp = torch.empty((0, 16), dtype=torch.bfloat16)
    out = torch.empty((0, 16), dtype=torch.bfloat16)
    comm.all_to_all_single(
        out,
        inp,
        output_split_sizes=[0, 0],
        input_split_sizes=[0, 0],
        stream=SimpleNamespace(cuda_stream=0),
    )
    nccl_mock.ncclGroupStart.assert_not_called()
    nccl_mock.ncclSend.assert_not_called()
    nccl_mock.ncclRecv.assert_not_called()


def test_all_to_all_single_handles_empty_input_with_nonzero_recv() -> None:
    comm, nccl_mock = _make_mock_comm(world_size=2)
    inp = torch.empty((0, 8), dtype=torch.bfloat16)
    out = torch.empty((2, 8), dtype=torch.bfloat16)
    comm.all_to_all_single(
        out,
        inp,
        output_split_sizes=[0, 2],
        input_split_sizes=[0, 0],
        stream=SimpleNamespace(cuda_stream=0),
    )
    nccl_mock.ncclGroupStart.assert_called_once()
    nccl_mock.ncclGroupEnd.assert_called_once()
    nccl_mock.ncclSend.assert_not_called()
    nccl_mock.ncclRecv.assert_called_once()
    recv_count = nccl_mock.ncclRecv.call_args[0][1]
    assert recv_count == 16
