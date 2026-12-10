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
        token_parallel_row_codec="nvfp4",
    )
    model.DeepseekV4MoE.take_mxfp8_rows(moe)
    assert moe.takes_mxfp8_rows is takes
    assert getattr(gate_up, "prequantized_input", False) is takes


def test_gathers_on_ring_keeps_mxfp8_packing_across_calibrated_nccl_notch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`gathers_on_ring` stays True when packed MXFP8 hits an interior NCCL
    curve notch while the ~2x larger BF16 payload would still hit the DMA ring,
    without packing small sub-floor batches."""
    from vllm.distributed.device_communicators.pcie_dma_ring import PcieDmaRing
    from vllm.distributed.device_communicators.pcie_ipc_envelope import StrategyCurve
    from vllm.distributed.device_communicators.pcie_transport import (
        PcieCollectiveRouter,
        TransportContext,
    )
    from vllm.models.deepseek_v41.nvidia.ops import mxfp8_row_gather

    ws, hidden, top_k = 8, 5120, 6
    ring = PcieDmaRing.__new__(PcieDmaRing)
    ring.disabled = False
    ring.world_size = ws
    ring.device = torch.device("cpu")
    ring.sharded_min_bytes = 2 << 20
    ring.all_reduce_min_bytes = 0
    ring.max_numel = (256 << 20) // 2
    ring.alignment = ws * 128
    # Reproduces the real Pro 6000 curve: 7.5-9.4 MiB dip + 37.5 MiB outlier.
    ring.curves = {
        "all_gather": StrategyCurve.from_items(
            [
                (2_621_440, "dma_ring"),
                (7_864_320, "nccl"),
                (9_830_400, "nccl"),
                (15_728_640, "dma_ring"),
                (31_457_280, "dma_ring"),
                (39_321_600, "nccl"),
                (61_603_840, "dma_ring"),
            ]
        )
    }
    router = PcieCollectiveRouter(ws, ring)
    tp_group = SimpleNamespace(
        world_size=ws, device_communicator=SimpleNamespace(pcie=router)
    )
    monkeypatch.setattr(mxfp8_row_gather, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(
        TransportContext, "current", classmethod(lambda cls: cls.SM_FREE)
    )

    # Small batch (M=16, shard=2): below sharded floor -> keep BF16.
    assert not mxfp8_row_gather.gathers_on_ring(
        torch.empty((2, hidden), dtype=torch.bfloat16), top_k
    )
    # Sub-floor packed batch (M=320, shard=40 -> packed 1.63 MiB < 2 MiB): keep BF16.
    assert not mxfp8_row_gather.gathers_on_ring(
        torch.empty((40, hidden), dtype=torch.bfloat16), top_k
    )
    # Packed lands in 7.5-9.4 MiB NCCL dip (M=1600 -> 8.13 MiB), BF16 is 15.6 MiB DMA.
    assert mxfp8_row_gather.gathers_on_ring(
        torch.empty((200, hidden), dtype=torch.bfloat16), top_k
    )
    # Packed lands on 39.3 MB outlier (M=7696 -> 39.1 MiB), BF16 is 75.2 MiB DMA.
    assert mxfp8_row_gather.gathers_on_ring(
        torch.empty((962, hidden), dtype=torch.bfloat16), top_k
    )
    # When DMA loses everywhere, keep BF16 (do not force MXFP8).
    ring.curves["all_gather"] = StrategyCurve.from_items(
        [(2_621_440, "nccl"), (61_603_840, "nccl")]
    )
    assert not mxfp8_row_gather.gathers_on_ring(
        torch.empty((962, hidden), dtype=torch.bfloat16), top_k
    )
