# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import sys
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest
import torch

from vllm.model_executor.layers.fused_moe.config import FUSED_MOE_UNQUANTIZED_CONFIG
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
        self.dispatched.append(params.x[0].clone())
        return SimpleNamespace(
            expert_tensors=torch.zeros(LOCAL_EXPERTS, CAP * WORLD, HIDDEN),
            expert_counts=torch.arange(LOCAL_EXPERTS, dtype=torch.int32),
        )

    def combine(self, params: CombineInputParams) -> None:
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
    with (
        mock.patch("torch.cuda.is_current_stream_capturing", return_value=False),
        mock.patch(
            "torch.cuda.current_stream", return_value=SimpleNamespace(cuda_stream=0)
        ),
    ):
        yield module


def _make() -> tuple[FlashInferEPLLPrepareAndFinalize, _FakeFleet]:
    fleet = _FakeFleet()
    pf = FlashInferEPLLPrepareAndFinalize(
        fleet=fleet,
        max_tokens_per_rank=CAP,
        num_dispatchers=WORLD,
        top_k=TOP_K,
        hidden=HIDDEN,
        device=torch.device("cpu"),
    )
    return pf, fleet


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
    return a1, ids, weights, expert_x, scale, meta, out


def test_one_handle_pads_rows_past_the_batch(moe_ep):
    pf, fleet = _make()
    a1, ids, weights, expert_x, scale, meta, out = _step(pf, 5, seed=0)

    assert len(fleet.handles) == 1
    handle = fleet.handles[0]
    assert handle.bound_ids is pf.topk_ids and handle.bound_weights is pf.topk_weights
    # One update at creation, outside any capture, then the step's own.
    assert len(handle.updates) == 2
    assert torch.equal(handle.updates[-1][:5], ids)
    assert bool((handle.updates[-1][5:] == -1).all())
    assert torch.equal(handle.dispatched[-1][:5], a1)
    assert scale is None and expert_x.shape == (LOCAL_EXPERTS, CAP * WORLD, HIDDEN)
    assert torch.equal(meta.expert_num_tokens, torch.arange(LOCAL_EXPERTS))
    combine = handle.combines[-1]
    assert combine.out is pf.out and combine.out_is_stable
    assert handle.completes == 1
    ref = (a1.float() * weights.sum(-1, keepdim=True)).to(torch.bfloat16)
    assert torch.equal(out, ref)

    # A smaller batch reuses the handle; rows past it are masked again.
    a1, ids, weights, *_, out = _step(pf, 3, seed=1)
    assert len(fleet.handles) == 1 and len(handle.updates) == 3
    assert bool((handle.updates[-1][3:] == -1).all())
    ref = (a1.float() * weights.sum(-1, keepdim=True)).to(torch.bfloat16)
    assert torch.equal(out, ref)


def test_prepare_rejects_overflow_and_non_bf16(moe_ep):
    pf, _ = _make()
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
