# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import sys
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest
import torch

from vllm.model_executor.layers.fused_moe.config import FUSED_MOE_UNQUANTIZED_CONFIG
from vllm.model_executor.layers.fused_moe.prepare_finalize import (
    flashinfer_ep_ll as ep_ll,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_ep_ll import (
    FlashInferEPLLPrepareAndFinalize,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
)

CAP, TOP_K, HIDDEN, WORLD, LOCAL_EXPERTS = 8, 2, 16, 4, 3


@dataclass
class HandleParams:
    topk_ids: torch.Tensor


@dataclass
class DispatchInputParams:
    x: list


@dataclass
class CombineInputParams:
    x: list
    out: torch.Tensor
    out_is_stable: bool = False


@dataclass
class HandleAlgoKnobUserStream:
    stream: int


@dataclass
class HandleAlgoKnobTopKWeights:
    weights: torch.Tensor


class _FakeHandle:
    """Identity experts: combine returns each row times the sum of the router
    weights of its valid (non -1) picks, read from the bound buffers."""

    def __init__(self, topk_ids: torch.Tensor, weights: torch.Tensor):
        self.bound_ids = topk_ids
        self.bound_weights = weights
        self.updates: list[torch.Tensor] = []
        self.dispatched: list[torch.Tensor] = []
        self.combines: list[CombineInputParams] = []
        self.completes = 0

    def update(self, params: HandleParams) -> None:
        assert params.topk_ids is self.bound_ids
        self.updates.append(params.topk_ids.clone())

    def dispatch(self, params: DispatchInputParams) -> SimpleNamespace:
        x = params.x[0]
        assert x.shape[0] == self.bound_ids.shape[0]
        self.dispatched.append(x)
        return SimpleNamespace(
            expert_tensors=torch.zeros(LOCAL_EXPERTS, CAP * WORLD, HIDDEN),
            expert_counts=torch.arange(LOCAL_EXPERTS, dtype=torch.int32),
        )

    def combine(self, params: CombineInputParams) -> None:
        assert params.out.shape[0] == self.bound_ids.shape[0]
        valid = (self.bound_ids >= 0).to(self.bound_weights.dtype)
        scale = (self.bound_weights * valid).sum(-1, keepdim=True)
        x = self.dispatched[-1]
        params.out.copy_((x.float() * scale).to(params.out.dtype))
        self.combines.append(params)

    def complete(self) -> None:
        self.completes += 1


class _FakeFleet:
    def __init__(self):
        self.handles: list[_FakeHandle] = []

    def create_handle(self, params: HandleParams, algo_knobs: list) -> _FakeHandle:
        weights = next(
            k.weights for k in algo_knobs if isinstance(k, HandleAlgoKnobTopKWeights)
        )
        handle = _FakeHandle(params.topk_ids, weights)
        self.handles.append(handle)
        return handle


@pytest.fixture
def moe_ep(monkeypatch):
    module = ModuleType("flashinfer.moe_ep")
    for cls in (
        HandleParams,
        DispatchInputParams,
        CombineInputParams,
        HandleAlgoKnobUserStream,
        HandleAlgoKnobTopKWeights,
    ):
        setattr(module, cls.__name__, cls)
    monkeypatch.setitem(sys.modules, "flashinfer.moe_ep", module)
    stream = SimpleNamespace(cuda_stream=0)
    with (
        mock.patch(
            "torch.cuda.is_current_stream_capturing", return_value=False
        ) as capturing,
        mock.patch("torch.cuda.current_stream", return_value=stream),
    ):
        yield capturing


def _make(fleet: _FakeFleet) -> FlashInferEPLLPrepareAndFinalize:
    return FlashInferEPLLPrepareAndFinalize(
        fleet=fleet,
        max_tokens_per_rank=CAP,
        num_dispatchers=WORLD,
        top_k=TOP_K,
        hidden=HIDDEN,
        device=torch.device("cpu"),
    )


def _step(pf, num_tokens: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    a1 = torch.randn(num_tokens, HIDDEN, generator=g).to(torch.bfloat16)
    ids = torch.randint(0, WORLD * LOCAL_EXPERTS, (num_tokens, TOP_K), generator=g)
    weights = torch.rand(num_tokens, TOP_K, generator=g)
    expert_x, scale, meta, _, _ = pf.prepare(
        a1, weights, ids.to(torch.int32), 0, None, False, FUSED_MOE_UNQUANTIZED_CONFIG
    )
    out = torch.empty(num_tokens, HIDDEN, dtype=torch.bfloat16)
    pf.finalize(out, expert_x, weights, ids, False, TopKWeightAndReduceDelegate())
    ref = (a1.float() * weights.sum(-1, keepdim=True)).to(torch.bfloat16)
    return a1, ids, expert_x, scale, meta, out, ref


def test_exact_size_dispatches_in_place_on_a_shared_handle(moe_ep):
    fleet = _FakeFleet()
    layers = [_make(fleet), _make(fleet)]
    for i, pf in enumerate(layers):
        a1, ids, expert_x, scale, meta, out, ref = _step(pf, 5, seed=i)
        # The capacity handle comes first, then one sized for these 5 tokens.
        assert [h.bound_ids.shape[0] for h in fleet.handles] == [CAP, 5]
        handle = fleet.handles[1]
        assert handle.dispatched[-1] is a1
        assert handle.combines[-1].out is out
        assert torch.equal(handle.updates[-1], ids)
        assert torch.equal(out, ref)
    assert scale is None and expert_x.shape == (LOCAL_EXPERTS, CAP * WORLD, HIDDEN)
    assert torch.equal(meta.expert_num_tokens, torch.arange(LOCAL_EXPERTS))
    # One update at creation outside any capture, then one per layer.
    assert len(handle.updates) == 3 and handle.completes == 2


def test_capacity_handle_pads_when_no_exact_handle_is_allowed(moe_ep, monkeypatch):
    fleet = _FakeFleet()
    pf = _make(fleet)
    monkeypatch.setattr(ep_ll, "MAX_EXACT_HANDLES", 1)
    for num_tokens, seed in ((3, 0), (6, 1)):
        a1, ids, *_, out, ref = _step(pf, num_tokens, seed)
        handle = fleet.handles[0]
        assert torch.equal(handle.updates[-1][:num_tokens], ids)
        assert bool((handle.updates[-1][num_tokens:] == -1).all())
        assert torch.equal(out, ref)
    assert len(fleet.handles) == 1

    # A size first seen during capture cannot create its handle there.
    monkeypatch.setattr(ep_ll, "MAX_EXACT_HANDLES", 64)
    moe_ep.return_value = True
    *_, out, ref = _step(pf, 5, seed=2)
    assert len(fleet.handles) == 1 and torch.equal(out, ref)


def test_prepare_rejects_overflow_and_non_bf16(moe_ep):
    pf = _make(_FakeFleet())
    ids = torch.zeros(CAP + 1, TOP_K, dtype=torch.int32)
    weights = torch.ones(CAP + 1, TOP_K)
    with pytest.raises(ValueError, match="exceed"):
        pf.prepare(
            torch.zeros(CAP + 1, HIDDEN, dtype=torch.bfloat16),
            weights,
            ids,
            0,
            None,
            False,
            FUSED_MOE_UNQUANTIZED_CONFIG,
        )
    with pytest.raises(ValueError, match="bfloat16"):
        pf.prepare(
            torch.zeros(2, HIDDEN),
            weights[:2],
            ids[:2],
            0,
            None,
            False,
            FUSED_MOE_UNQUANTIZED_CONFIG,
        )
