# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for ROCm gfx950 Lamport DCP scores gather + transpose + bound."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import vllm.v1.attention.ops.rocm_dcp_scores_lamport as lamport_mod


def _fake_cuda_tensor(shape: tuple[int, ...], dtype: torch.dtype) -> MagicMock:
    t = MagicMock(spec=torch.Tensor)
    t.dim.return_value = len(shape)
    t.shape = shape
    t.dtype = dtype
    t.is_cuda = True
    t.device = torch.device("cuda:0")
    return t


def test_maybe_lamport_dcp_scores_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify eligibility checks and eager lazy-init vs runtime skip paths."""
    called_init: list[tuple[int, int]] = []
    called_run: list[int] = []

    class _FakeState:
        def __call__(self, local_scores, req_ids, seq_lens, interleave):
            called_run.append(interleave)
            return ("dst", "ends")

    fake_state = _FakeState()
    fake_group = SimpleNamespace(world_size=8, cpu_group=object())
    fake_ar = SimpleNamespace(lamport_enabled=True)

    monkeypatch.setattr(lamport_mod.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(lamport_mod.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(lamport_mod, "on_gfx950", lambda: True)
    monkeypatch.setattr(lamport_mod.rocm_aiter_ops, "is_enabled", lambda: True)
    monkeypatch.setattr(
        lamport_mod.rocm_aiter_ops, "get_aiter_allreduce", lambda: fake_ar
    )
    monkeypatch.setattr(lamport_mod, "get_dcp_group", lambda: fake_group)
    monkeypatch.setattr(lamport_mod, "dbo_current_ubatch_id", lambda: 0)

    def _fake_get_or_init(_grp, ch, k, _dev):
        called_init.append((ch, k))
        return fake_state

    monkeypatch.setattr(lamport_mod, "_get_or_init", _fake_get_or_init)

    scores = _fake_cuda_tensor((32, 2048), torch.float32)
    req_ids = _fake_cuda_tensor((32,), torch.int32)
    seq_lens = _fake_cuda_tensor((8,), torch.int32)

    # Eligible pure decode -> calls state
    out = lamport_mod.maybe_lamport_dcp_scores_gather(
        scores, req_ids, seq_lens, interleave=1, num_prefills=0
    )
    assert out == ("dst", "ends")
    assert called_init == [(0, 2048)]
    assert called_run == [1]

    # Prefill step: still initializes peer buffer lazily, then falls back (None)
    called_init.clear()
    called_run.clear()
    assert (
        lamport_mod.maybe_lamport_dcp_scores_gather(
            scores, req_ids, seq_lens, interleave=1, num_prefills=1
        )
        is None
    )
    assert called_init == [(0, 2048)]
    assert called_run == []

    # Missing seq_lens -> fallback
    assert (
        lamport_mod.maybe_lamport_dcp_scores_gather(
            scores, req_ids, None, interleave=1, num_prefills=0
        )
        is None
    )

    # Rows above _MAX_ROWS -> fallback
    big_scores = _fake_cuda_tensor((lamport_mod._MAX_ROWS + 1, 2048), torch.float32)
    big_req_ids = _fake_cuda_tensor((lamport_mod._MAX_ROWS + 1,), torch.int32)
    assert (
        lamport_mod.maybe_lamport_dcp_scores_gather(
            big_scores, big_req_ids, seq_lens, interleave=1, num_prefills=0
        )
        is None
    )

    # Non-multiple k -> fallback before init
    called_init.clear()
    bad_k = _fake_cuda_tensor((16, 512), torch.float32)
    assert (
        lamport_mod.maybe_lamport_dcp_scores_gather(
            bad_k, req_ids, seq_lens, interleave=1, num_prefills=0
        )
        is None
    )
    assert called_init == []

    # VLLM_BATCH_INVARIANT -> disabled
    monkeypatch.setattr(lamport_mod.envs, "VLLM_BATCH_INVARIANT", True)
    assert (
        lamport_mod.maybe_lamport_dcp_scores_gather(
            scores, req_ids, seq_lens, interleave=1, num_prefills=0
        )
        is None
    )
    monkeypatch.setattr(lamport_mod.envs, "VLLM_BATCH_INVARIANT", False)

    # Lamport disabled on AITER AR -> disabled
    monkeypatch.setattr(
        lamport_mod.rocm_aiter_ops,
        "get_aiter_allreduce",
        lambda: SimpleNamespace(lamport_enabled=False),
    )
    assert (
        lamport_mod.maybe_lamport_dcp_scores_gather(
            scores, req_ids, seq_lens, interleave=1, num_prefills=0
        )
        is None
    )
