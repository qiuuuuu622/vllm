# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A token-parallel DeepSeek-V4.1 MoE layer hands the rows its DMA-ring gather
brought as MXFP8 to the experts as they are, when the routed experts and the
shared expert take them; otherwise it gathers BF16 rows."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kMxfp8Dynamic,
)

ROWS, HIDDEN, TOP_K = 6, 64, 2


class _Runner(SimpleNamespace):
    def __call__(self, hidden_states, router_logits, input_ids):
        self.calls.append(("finalized", hidden_states))
        return hidden_states


def _moe(model, takes_mxfp8_rows: bool, defers: bool):
    """A DeepseekV4MoE with stub parts, recording where the rows go."""
    calls: list[tuple[str, object]] = []

    @contextmanager
    def given(weights, ids):
        calls.append(("given", (weights, ids)))
        yield

    def select_experts(hidden_states, **kwargs):
        rows = hidden_states.shape[0]
        return torch.ones(rows, TOP_K), torch.zeros(rows, TOP_K, dtype=torch.int32)

    moe = object.__new__(model.DeepseekV4MoE)
    torch.nn.Module.__init__(moe)
    moe.experts = _Runner(
        calls=calls, router=SimpleNamespace(top_k=TOP_K, select_experts=select_experts)
    )
    moe.gate_outside_runner = True
    moe.takes_mxfp8_rows = takes_mxfp8_rows
    moe.routing_front = SimpleNamespace(takes_given=lambda runner: True, given=given)
    moe.gate = lambda x: (torch.zeros(x.shape[0], 4), None)
    moe.defers_finalize = lambda num_tokens: defers
    moe.forward = lambda x, ids, meta=None: calls.append(("bf16", x))
    moe.forward_unfinalized = lambda x, ids, router_logits=None: calls.append(
        ("open", x)
    )
    return moe, calls


@pytest.fixture
def ring(monkeypatch):
    from vllm.models.deepseek_v41.nvidia import model

    unpacked = (
        torch.zeros(ROWS, HIDDEN, dtype=torch.float8_e4m3fn),
        torch.zeros(ROWS, HIDDEN // 32, dtype=torch.uint8),
        torch.ones(ROWS, TOP_K),
        torch.zeros(ROWS, TOP_K, dtype=torch.int32),
    )
    monkeypatch.setattr(model, "gathers_on_ring", lambda x, top_k: True)
    monkeypatch.setattr(model, "sp_all_gather", lambda t: t.repeat(2, 1))
    monkeypatch.setattr(model, "pack_rows", lambda x, weights, ids: x)
    monkeypatch.setattr(model, "unpack_rows", lambda packed, hidden, k: unpacked)
    monkeypatch.setattr(model.envs, "VLLM_MOE_SKIP_PADDING", False)
    return model, unpacked


@pytest.mark.parametrize("defers", [False, True])
def test_ring_rows_reach_the_experts_as_mxfp8(ring, defers):
    model, (codes, scales, weights, ids) = ring
    moe, calls = _moe(model, takes_mxfp8_rows=True, defers=defers)
    x = torch.randn(ROWS // 2, HIDDEN, dtype=torch.bfloat16)
    model.DeepseekV4MoE.forward_token_parallel(moe, x, ROWS, None)

    (given, (kind, rows)) = calls
    assert given == ("given", (weights, ids))
    assert kind == ("open" if defers else "finalized")
    assert isinstance(rows, QuantizedActivation)
    assert rows.quant_key == kMxfp8Dynamic
    assert rows.data is codes and rows.scale is scales
    assert rows.orig_dtype == torch.bfloat16 and rows.orig_shape == (ROWS, HIDDEN)


def test_layer_without_mxfp8_rows_gathers_bf16(ring):
    model, _ = ring
    moe, calls = _moe(model, takes_mxfp8_rows=False, defers=False)
    x = torch.randn(ROWS // 2, HIDDEN, dtype=torch.bfloat16)
    model.DeepseekV4MoE.forward_token_parallel(moe, x, ROWS, None)
    ((kind, rows),) = calls
    assert kind == "bf16" and rows.dtype == torch.bfloat16 and rows.shape[0] == ROWS


@pytest.mark.parametrize(
    ("key", "b12x", "takes"),
    [
        (kMxfp8Dynamic, True, True),
        (kMxfp8Dynamic, False, False),
        (kFp8Dynamic128Sym, True, False),
        (None, True, False),
    ],
)
def test_take_mxfp8_rows(key, b12x, takes):
    """The rows go to the experts as they are only if the routed experts take
    `kMxfp8Dynamic` input and the shared gate_up is a b12x MXFP8 linear, which
    is then marked for the warm-up of that input."""
    from vllm.model_executor.kernels.linear.mxfp8.b12x import B12xMxfp8LinearKernel
    from vllm.models.deepseek_v41.nvidia import model

    kernel = object.__new__(B12xMxfp8LinearKernel) if b12x else object()
    gate_up = SimpleNamespace(quant_method=SimpleNamespace(kernel=kernel))
    moe = SimpleNamespace(
        experts=SimpleNamespace(routed_input_quant_key=key),
        shared_experts=SimpleNamespace(gate_up_proj=gate_up),
    )
    model.DeepseekV4MoE.take_mxfp8_rows(moe)
    assert moe.takes_mxfp8_rows is takes
    assert getattr(gate_up, "prequantized_input", False) is takes
