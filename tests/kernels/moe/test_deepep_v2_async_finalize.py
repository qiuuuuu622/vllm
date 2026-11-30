# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contract tests for DeepEPV2PrepareAndFinalize.

Uses a fake buffer and event in a single process.

  T1 finalize_async  -> combine is issued with async_with_compute_stream=True
                        and the join is deferred to the receiver, which waits
                        on the combine event (device-side) before the copy.
  T2 DBO active      -> combine falls back to async_with_compute_stream=False;
                        the receiver still produces the correct output.
  T3 finalize (sync) -> combine is issued synchronously and the output is
                        copied immediately.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_v2 as _dv2
from vllm.config import CUDAGraphMode
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    maybe_make_prepare_finalize,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_v2 import (
    DeepEPV2PrepareAndFinalize,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceContiguous,
)


class _FakeEvent:
    def __init__(self, has_event: bool):
        self.event = object() if has_event else None
        self.waited = False

    def current_stream_wait(self):
        assert self.event is not None
        self.waited = True


class _FakeBuffer:
    def __init__(self, out: torch.Tensor):
        self.out = out
        self.calls: list[dict] = []
        self.last_event: _FakeEvent | None = None
        self.num_max_tokens_per_rank = 8192

    def dispatch(self, **kwargs):
        self.calls.append(kwargs)
        num_tokens = self.out.size(0)
        handle = SimpleNamespace(
            psum_num_recv_tokens_per_scaleup_rank=torch.tensor([num_tokens]),
        )
        ids = torch.zeros(num_tokens, 2, dtype=torch.int64)
        weights = torch.ones(num_tokens, 2)
        return self.out, ids, weights, handle, _FakeEvent(has_event=False)

    def combine(
        self,
        x,
        handle,
        topk_weights,
        async_with_compute_stream,
        allocate_on_comm_stream,
    ):
        self.calls.append({"async_with_compute_stream": async_with_compute_stream})
        # DeepEP returns a completion event only for an async combine.
        self.last_event = _FakeEvent(has_event=async_with_compute_stream)
        return self.out, None, self.last_event


def _make_pf(out: torch.Tensor):
    pf = DeepEPV2PrepareAndFinalize(
        buffer=_FakeBuffer(out),
        num_dispatchers=1,
        dp_size=1,
        rank_expert_offset=0,
        num_experts=8,
        num_topk=2,
    )
    pf.handles[0] = object()
    return pf


def _run(pf, output: torch.Tensor, do_async: bool):
    empty = torch.empty(0, dtype=torch.bfloat16)
    weights = torch.empty(0, 2)
    ids = torch.empty(0, 2, dtype=torch.int64)
    fn = pf.finalize_async if do_async else pf.finalize
    return fn(output, empty, weights, ids, False, TopKWeightAndReduceContiguous())


@pytest.mark.parametrize(
    "mode,dtype,hidden,quant_dtype,block_shape,native_fp8,wire",
    [
        ("fp8", torch.bfloat16, 128, None, None, False, True),
        ("auto", torch.bfloat16, 128, None, None, False, False),
        ("fp8", torch.bfloat16, 96, None, None, False, False),
        ("fp8", torch.float16, 128, None, None, False, False),
        ("fp8", torch.bfloat16, 128, "mxfp8", None, False, False),
        ("fp8", torch.bfloat16, 128, "nvfp4", None, False, False),
        ("fp8", torch.bfloat16, 128, torch.float8_e4m3fn, [128, 128], True, False),
    ],
)
def test_fp8_wire_only_replaces_bf16_dispatch(
    monkeypatch, mode, dtype, hidden, quant_dtype, block_shape, native_fp8, wire
):
    monkeypatch.setenv("VLLM_DEEPEP_V2_DISPATCH_DTYPE", mode)
    parallel = FusedMoEParallelConfig(
        tp_size=1,
        pcp_size=1,
        dp_size=2,
        ep_size=2,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=1,
        use_ep=True,
        all2all_backend="deepep_v2",
        enable_eplb=False,
    )
    moe = FusedMoEConfig(
        num_experts=2,
        num_logical_experts=2,
        num_local_experts=1,
        experts_per_token=1,
        hidden_dim=hidden,
        intermediate_size=128,
        moe_parallel_config=parallel,
        activation=MoEActivation.SILU,
        routing_method=RoutingMethodType.TopK,
        in_dtype=dtype,
        device="cpu",
        max_num_tokens=32,
    )
    manager = Mock(rank=0, world_size=2, dp_world_size=2)
    manager.get_handle.return_value = _FakeBuffer(torch.empty((0, hidden), dtype=dtype))
    quant = FusedMoEQuantConfig.make(
        quant_dtype, block_shape=block_shape, weight_dtype="int4" if wire else None
    )
    pf = maybe_make_prepare_finalize(moe, quant, all2all_manager=manager)
    assert isinstance(pf, DeepEPV2PrepareAndFinalize)
    assert pf.fp8_wire is wire
    assert manager.get_handle.call_args.args[0]["use_fp8_dispatch"] is (
        native_fp8 or wire
    )


@pytest.mark.parametrize("defer_globalize", [False, True])
def test_prepare_keeps_nonexpanded_layout_across_capture_transitions(
    monkeypatch, defer_globalize
):
    """Capture transitions preserve routing shape and GPU-side receive counts."""
    context = None
    capturing = False
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(
        _dv2, "is_forward_context_available", lambda: context is not None
    )
    monkeypatch.setattr(_dv2, "get_forward_context", lambda: context)
    globalize_calls = []

    def globalize(ids, *args):
        globalize_calls.append(args)
        return ids + 4

    monkeypatch.setattr(_dv2, "_globalize_recv_topk_idx", globalize)
    tokens = torch.ones(3, 8, dtype=torch.bfloat16)
    pf = _make_pf(tokens)
    pf.defer_globalize = defer_globalize
    pf.rank_expert_offset = 4
    for mode, capturing in (
        (None, False),
        (CUDAGraphMode.NONE, False),
        (CUDAGraphMode.FULL, False),
        (CUDAGraphMode.PIECEWISE, False),
        (None, True),
        (CUDAGraphMode.NONE, True),
        (CUDAGraphMode.FULL, True),
        (CUDAGraphMode.PIECEWISE, True),
        (CUDAGraphMode.NONE, False),
    ):
        context = (
            None
            if mode is None
            else SimpleNamespace(cudagraph_runtime_mode=mode, dp_metadata=None)
        )
        globalize_calls.clear()
        recv = pf.prepare_async(
            tokens,
            torch.ones(3, 2),
            torch.zeros(3, 2, dtype=torch.int64),
            8,
            None,
            False,
            FusedMoEQuantConfig.make(None),
            defer_input_quant=True,
        )
        call = pf.buffer.calls[-1]
        assert call["do_expand"] is False
        assert call["do_cpu_sync"] is False
        assert call["num_max_tokens_per_rank"] == 16

        # The receiver may run after capture and the forward context change.
        capturing = not capturing
        context = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE)
        _, _, meta, ids, _ = recv()
        assert meta is not None
        assert ids.shape == (3, 2)
        assert meta.expert_num_tokens is None
        assert meta.psum_recv_per_rank is not None
        assert len(globalize_calls) == (0 if defer_globalize else 1)
        assert torch.all(ids == (0 if defer_globalize else 4))
        assert meta.rank_expert_offset == (4 if defer_globalize else None)


def test_prepare_masks_tensor_wide_scale_after_nonexpanded_dispatch(monkeypatch):
    """A tensor-wide scale must ignore uninitialized rows past the receive tail."""
    tokens = torch.ones(3, 8, dtype=torch.bfloat16)
    pf = _make_pf(tokens)
    pf.defer_globalize = True
    masked_scale = torch.ones(1)
    quantize_scales: list[torch.Tensor] = []

    def masked_amax_scale(expert_x, quant_dtype, *, num_valid):
        assert num_valid.item() == 3
        return masked_scale

    def quantize_input(expert_x, scale, **kwargs):
        quantize_scales.append(scale)
        return expert_x, None

    monkeypatch.setattr(_dv2, "masked_amax_scale", masked_amax_scale)
    monkeypatch.setattr(_dv2, "moe_kernel_quantize_input", quantize_input)

    recv = pf.prepare_async(
        tokens,
        torch.ones(3, 2),
        torch.zeros(3, 2, dtype=torch.int64),
        8,
        None,
        False,
        FusedMoEQuantConfig.make(torch.float8_e4m3fn),
        defer_input_quant=False,
    )
    recv()

    assert len(quantize_scales) == 1
    assert quantize_scales[0] is masked_scale


def test_finalize_async_defers_join_to_receiver():
    out_src = torch.full((4, 8), 7.0, dtype=torch.bfloat16)
    pf = _make_pf(out_src)
    dst = torch.zeros_like(out_src)
    recv = _run(pf, dst, do_async=True)
    assert pf.buffer.calls[0]["async_with_compute_stream"] is True
    assert not torch.equal(dst, out_src), "join must not happen before receiver"
    recv()
    assert pf.buffer.last_event.waited, "receiver must join via event wait"
    assert torch.equal(dst, out_src)


def test_finalize_async_under_dbo_uses_sync_combine(monkeypatch):
    monkeypatch.setattr(_dv2, "dbo_enabled", lambda: True)
    out_src = torch.full((4, 8), 7.0, dtype=torch.bfloat16)
    pf = _make_pf(out_src)
    dst = torch.zeros_like(out_src)
    recv = _run(pf, dst, do_async=True)
    assert pf.buffer.calls[0]["async_with_compute_stream"] is False
    recv()
    assert not pf.buffer.last_event.waited, "no event to wait on for sync combine"
    assert torch.equal(dst, out_src)


def test_finalize_sync():
    out_src = torch.full((4, 8), 7.0, dtype=torch.bfloat16)
    pf = _make_pf(out_src)
    dst = torch.zeros_like(out_src)
    ret = _run(pf, dst, do_async=False)
    assert ret is None
    assert pf.buffer.calls[0]["async_with_compute_stream"] is False
    assert torch.equal(dst, out_src)
