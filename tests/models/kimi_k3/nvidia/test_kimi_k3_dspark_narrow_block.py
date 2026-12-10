# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Kimi-K3.1 DSpark narrow-block ShardedMarkov support."""

from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import torch
from torch import nn

from vllm.models.kimi_k3.nvidia.specialized_decode.drafter import (
    markov as drafter_markov,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.drafter.gqa import (
    SpecializedQwen3DSparkForCausalLM,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.drafter.model import (
    SpecializedK3DSparkForCausalLM,
)
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator


class _FakeKernel:
    def __init__(self, log: list[dict[str, Any]]) -> None:
        self.log = log

    def __getitem__(self, grid: Any):
        def _launch(*args: Any, **kwargs: Any) -> None:
            self.log.append({"grid": grid, "args": args, "kwargs": kwargs})

        return _launch


@pytest.mark.parametrize(
    "draft_cls",
    [SpecializedQwen3DSparkForCausalLM, SpecializedK3DSparkForCausalLM],
)
def test_dspark_speculator_dispatches_specialized_drafter_when_narrowed(
    monkeypatch: pytest.MonkeyPatch,
    draft_cls: type[nn.Module],
) -> None:
    draft: Any = object.__new__(draft_cls)
    nn.Module.__init__(draft)

    called: list[tuple[int, int]] = []

    def _spy_sample(sp: Any, _m: Any, num_reqs: int, _hh: torch.Tensor) -> bool:
        called.append((num_reqs, sp.num_draft_steps))
        return True

    monkeypatch.setattr(drafter_markov, "sample_sequential", _spy_sample)

    spec = object.__new__(DSparkSpeculator)
    spec._draft_topk = None
    spec.model = draft
    spec.num_speculative_steps = 6
    spec.num_draft_steps = 2

    spec._sample_sequential(4, torch.zeros((8, 16), dtype=torch.bfloat16))
    assert called == [(4, 2)]


def _make_stub_sharded_markov(
    *,
    tp: int = 4,
    rank: int = 1,
    vocab: int = 128,
    max_rows: int = 64,
    rows_cap: int = 64,
    gather_returns_none: bool = False,
) -> tuple[Any, mock.MagicMock]:
    vs = vocab // tp
    sm: Any = object.__new__(drafter_markov.ShardedMarkov)
    sm.tp = tp
    sm.rank = rank
    sm.vocab = vocab
    sm.vs = vs
    sm.voff = rank * vs
    sm.vb = 64
    sm.nb = (vs + 63) // 64
    sm.nb_pow2 = max(1, 1 << (sm.nb - 1).bit_length())
    sm.tp_pow2 = max(1, 1 << (tp - 1).bit_length())
    sm.max_rows = max_rows
    sm.rows_cap = rows_cap
    sm.calls = 0
    sm.off = False
    sm.device = torch.device("cpu")
    sm.out_max = torch.empty(max_rows, sm.nb, dtype=torch.float32)
    sm.out_arg = torch.empty(max_rows, sm.nb, dtype=torch.int64)
    sm.prev = torch.zeros(max_rows, dtype=torch.int64)
    sm.packed = torch.zeros(max_rows, 4, dtype=torch.int32)
    sm.gathered = torch.empty(max_rows, 4 * tp, dtype=torch.int32)
    sm.boxes = [SimpleNamespace(view=lambda: (None, None)) for _ in range(2)]
    sm.exchange = mock.MagicMock()
    sm.noise = None
    sm.stream = None
    gather_mock = mock.MagicMock(
        side_effect=lambda t: (
            None
            if gather_returns_none
            else torch.zeros((t.shape[0], vocab), dtype=t.dtype)
        )
    )
    sm.comm = SimpleNamespace(tp=tp, rank=rank, gather_logits=gather_mock)
    return sm, gather_mock


def test_sharded_markov_serves_narrow_and_wide_blocks() -> None:
    sm, _ = _make_stub_sharded_markov(tp=4, rank=1, vocab=128, max_rows=64, rows_cap=64)
    model_ag = SimpleNamespace(logits_processor=SimpleNamespace(use_all_gather=True))
    model_no_ag = SimpleNamespace(
        logits_processor=SimpleNamespace(use_all_gather=False)
    )

    # Rows <= 64 always served; rows > 64 (e.g. C=12, K=6 -> 72) served when
    # model.logits_processor.use_all_gather is True, while C > 64 is not.
    spec = SimpleNamespace(
        draft_logits=SimpleNamespace(
            values=torch.empty(64, 6, 128, dtype=torch.bfloat16)
        )
    )
    assert sm.serves(spec, 8, 4, model_no_ag) is True
    assert sm.serves(spec, 12, 6, model_ag) is True
    assert sm.serves(spec, 12, 6, model_no_ag) is False
    assert sm.serves(spec, 65, 2, model_ag) is False

    # Greedy (draft_logits is None) rejected cleanly.
    assert sm.serves(SimpleNamespace(draft_logits=None), 4, 2, model_ag) is False

    # Out-of-range n_spec (0 or exceeding cache columns) rejected cleanly.
    assert sm.serves(spec, 4, 0, model_ag) is False
    assert sm.serves(spec, 4, 7, model_ag) is False


@pytest.mark.parametrize(
    "num_reqs,n_spec,max_k,gather_returns_none",
    [
        (4, 2, 6, False),
        (12, 6, 6, True),
        (32, 2, 4, False),
        (32, 3, 5, True),
        (48, 2, 4, True),
    ],
)
def test_sharded_markov_run_gathers_narrow_blocks(
    monkeypatch: pytest.MonkeyPatch,
    num_reqs: int,
    n_spec: int,
    max_k: int,
    gather_returns_none: bool,
) -> None:
    """One step per drafted position, then the logits gather on the drafter's
    mailbox (vLLM's all-gather for a shape it does not serve) and one scatter."""
    tp, rank, vocab, rank_dim = 4, 1, 128, 16
    vs = vocab // tp
    sm, comm_gather = _make_stub_sharded_markov(
        tp=tp,
        rank=rank,
        vocab=vocab,
        max_rows=64,
        rows_cap=64,
        gather_returns_none=gather_returns_none,
    )

    step_log: list[dict[str, Any]] = []
    local_sel_log: list[dict[str, Any]] = []
    global_sel_log: list[dict[str, Any]] = []
    scatter_log: list[dict[str, Any]] = []
    monkeypatch.setattr(
        drafter_markov, "_markov_shard_step_kernel", _FakeKernel(step_log)
    )
    monkeypatch.setattr(
        drafter_markov, "_markov_local_select_kernel", _FakeKernel(local_sel_log)
    )
    monkeypatch.setattr(
        drafter_markov, "_markov_global_select_kernel", _FakeKernel(global_sel_log)
    )
    monkeypatch.setattr(
        drafter_markov, "_markov_cache_scatter_kernel", _FakeKernel(scatter_log)
    )

    lp_gather = mock.MagicMock(
        side_effect=lambda t: torch.zeros((t.shape[0], vocab), dtype=t.dtype)
    )
    model = SimpleNamespace(logits_processor=SimpleNamespace(_gather_logits=lp_gather))

    cache_vals = torch.zeros((64, max_k, vocab), dtype=torch.bfloat16)
    spec = SimpleNamespace(
        draft_logits=SimpleNamespace(values=cache_vals, row_mapping=None),
        sample_idx_mapping=torch.zeros(num_reqs * max_k, dtype=torch.int64),
        sample_pos=torch.ones(num_reqs * max_k, dtype=torch.int64),
        input_buffers=SimpleNamespace(
            input_ids=torch.zeros(num_reqs * max_k, dtype=torch.int64)
        ),
        _anchor_idx=torch.arange(64, dtype=torch.int64) * n_spec,
        temperature=torch.ones(64, dtype=torch.float32),
        seeds=torch.zeros(64, dtype=torch.int64),
        draft_tokens=torch.zeros((64, max_k), dtype=torch.int64),
    )

    local = torch.zeros((num_reqs * n_spec, vs), dtype=torch.bfloat16)
    w1 = torch.zeros((vocab, rank_dim), dtype=torch.bfloat16)
    w2 = torch.zeros((vocab, rank_dim), dtype=torch.bfloat16)

    sm.run(spec, num_reqs, local, w1, w2, None, model)

    assert len(step_log) == n_spec
    assert len(local_sel_log) == n_spec
    assert len(global_sel_log) == n_spec
    assert sm.exchange.call_count == n_spec
    for step_idx, call in enumerate(step_log):
        assert call["kwargs"]["STEP"] == step_idx
    comm_gather.assert_called_once()
    if gather_returns_none:
        lp_gather.assert_called_once()
    else:
        lp_gather.assert_not_called()
    assert len(scatter_log) == 1
    assert scatter_log[0]["kwargs"]["K"] == n_spec


def test_loop_rest_honors_narrow_num_draft_steps() -> None:
    vocab, max_k, draft_k, num_reqs = 16, 5, 2, 3
    prev_seen: list[int] = []

    def _record_embed(prev: torch.Tensor) -> torch.Tensor:
        prev_seen.extend(prev.tolist())
        return prev.float().unsqueeze(-1)

    model = SimpleNamespace(
        markov_embed=_record_embed,
        markov_bias=lambda emb: torch.zeros((emb.shape[0], vocab), dtype=torch.float32),
    )

    spec = SimpleNamespace(
        num_speculative_steps=max_k,
        num_draft_steps=draft_k,
        sample_idx_mapping=torch.zeros(num_reqs * max_k, dtype=torch.int64),
        sample_pos=torch.ones(num_reqs * max_k, dtype=torch.int64),
        input_buffers=SimpleNamespace(
            input_ids=torch.tensor([1, 99, 2, 99, 3, 99], dtype=torch.int64)
        ),
        _anchor_idx=torch.arange(num_reqs, dtype=torch.int64) * draft_k,
        draft_tokens=torch.full((num_reqs, max_k), -9, dtype=torch.int64),
        _sample_logits=lambda _l, _idx, _pos, step: torch.full(
            (num_reqs,), 10 + step, dtype=torch.int64
        ),
    )
    base_logits = torch.zeros((num_reqs * draft_k, vocab), dtype=torch.float32)

    assert drafter_markov._loop_rest(spec, model, num_reqs, base_logits) is True
    assert prev_seen == [1, 2, 3, 10, 10, 10]
    assert spec.draft_tokens[:, :draft_k].tolist() == [[10, 11]] * num_reqs
    assert (spec.draft_tokens[:, draft_k:] == -9).all()
