# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the hybrid FlashInfer RDMA MoE pipeline.

Hybrid mode (`VLLM_FLASHINFER_RDMA_HYBRID_CHUNK_PIPELINE=1` alongside
`VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE=1`) keeps single-chunk decode on the
expert pipeline and routes multi-chunk prefill (eager and fixed two-slot
CUDA Graph plans) to the full-E cross-chunk
RDMA pipeline (halving RDMA launches, avoiding 2-wave +26% rank-dedup wire
inflation, and keeping full-E Humming PDL intact).
"""

from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import vllm.envs as envs
from vllm.envs_compile_factors import COMPILE_FACTORS
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEActivationFormat,
    FusedMoEExpertsModular,
    FusedMoEKernelModularImpl,
    QuantizedActivation,
    SharedExperts,
    SharedExpertsOrder,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
    FlashInferRdmaPrepareAndFinalize,
    flush_pending_chunk_combine,
    has_pending_chunk_combine,
    pop_pending_engram_moe_sms_reserve,
    pop_pending_mhc_coefficients,
    pop_pending_post_moe1_overlap,
    register_pending_engram_moe_sms_reserve,
    register_pending_mhc_coefficients,
    register_pending_post_moe1_overlap,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic


class _SimRdmaBuffer:
    """In-memory single-rank simulator of `RdmaMoeAlltoAll`."""

    def __init__(
        self,
        *,
        capacity: int,
        hidden: int,
        num_experts: int,
        num_ranks: int = 1,
        dispatch_dtype: str = "bf16",
        dispatch_layout: Any = None,
        combine_reduction: str = "nvfp4_local_partial_planned",
        dispatch_num_sms: int = 16,
        combine_num_sms: int = 16,
    ):
        self.num_max_dispatch_tokens_per_rank = capacity
        self.hidden = hidden
        self.num_experts = num_experts
        self.num_ranks = num_ranks
        self.dispatch_dtype = dispatch_dtype
        self.communication_dtype = "nvfp4"
        self.dispatch_layout = dispatch_layout
        self.combine_reduction = combine_reduction
        self.device = torch.device("cpu")
        self.config = SimpleNamespace(
            dispatch_num_sms=dispatch_num_sms,
            combine_num_sms=combine_num_sms,
        )
        self.dispatch_calls: list[int] = []
        self.combine_calls: list[tuple[int, bool]] = []

    def dispatch(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        *,
        x_scales: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
        out: Any = None,
        return_recv_hook: bool = False,
        **kwargs,
    ):
        m = int(x.shape[0])
        self.dispatch_calls.append(m)
        local_e = self.num_experts // self.num_ranks
        cap = self.num_ranks * self.num_max_dispatch_tokens_per_rank
        if out is not None:
            data, scales, counts = out[:3]
            counts.zero_()
        else:
            data = torch.zeros((local_e, cap, self.hidden), dtype=x.dtype)
            scales = (
                torch.zeros((local_e, cap, x_scales.shape[-1]), dtype=x_scales.dtype)
                if x_scales is not None
                else torch.empty((local_e, cap, 0), dtype=torch.uint8)
            )
            counts = torch.zeros((local_e,), dtype=torch.int32)
        slots: list[list[tuple[int, int, float]]] = []
        for t in range(m):
            row_slots: list[tuple[int, int, float]] = []
            for k in range(int(topk_idx.shape[1])):
                eid = int(topk_idx[t, k].item())
                if 0 <= eid < local_e:
                    pos = int(counts[eid].item())
                    data[eid, pos] = x[t]
                    if x_scales is not None:
                        scales[eid, pos] = x_scales[t]
                    counts[eid] = pos + 1
                    w = (
                        float(topk_weights[t, k].item())
                        if topk_weights is not None
                        else 1.0
                    )
                    row_slots.append((eid, pos, w))
            slots.append(row_slots)
        handle = SimpleNamespace(num_tokens=m, slots=slots)
        return SimpleNamespace(
            data=data,
            scales=scales,
            counts=counts,
            handle=handle,
            recv_hook=(lambda: None) if return_recv_hook else None,
        )

    def combine(
        self,
        expert_out: torch.Tensor,
        handle: Any,
        *,
        out: torch.Tensor | None = None,
        accumulate: bool = False,
        return_recv_hook: bool = False,
        topk_idx: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
        **kwargs,
    ):
        m = int(handle.num_tokens)
        self.combine_calls.append((m, bool(accumulate)))
        acc = torch.zeros((m, expert_out.shape[-1]), dtype=torch.float32)
        for t, row_slots in enumerate(handle.slots):
            for eid, pos, w in row_slots:
                acc[t] += expert_out[eid, pos].to(torch.float32) * w
        res = acc.to(expert_out.dtype)
        if out is not None:
            if accumulate:
                out.add_(res)
            else:
                out.copy_(res)
            target = out
        else:
            target = res
        return SimpleNamespace(
            data=target,
            recv_hook=(lambda: None) if return_recv_hook else None,
        )


class _SimBatchedExperts(FusedMoEExpertsModular):
    """Exact CPU reference experts supporting both full-E and sliced waves."""

    def __init__(self, num_experts: int = 16, hidden: int = 4096):
        moe_cfg = FusedMoEConfig(
            num_experts=num_experts,
            experts_per_token=4,
            hidden_dim=hidden,
            intermediate_size=8,
            intermediate_size_per_partition=8,
            num_local_experts=num_experts,
            num_logical_experts=num_experts,
            activation=MoEActivation.SILU,
            device=torch.device("cpu"),
            moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
            in_dtype=torch.bfloat16,
            max_num_tokens=64,
            routing_method=RoutingMethodType.DeepSeekV3,
        )
        super().__init__(
            moe_cfg,
            FUSED_MOE_UNQUANTIZED_CONFIG,
            max_num_tokens=64,
            num_dispatchers=1,
        )
        self.full_calls: list[int] = []
        self.slice_calls: list[tuple[int, int]] = []
        self.seen_num_sms: list[int | None] = []

    def activation_format(self) -> FusedMoEActivationFormat:
        return FusedMoEActivationFormat.BatchedExperts

    @staticmethod
    def _supports_current_device() -> bool:
        return True

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(*args, **kwargs) -> bool:
        return True

    @staticmethod
    def _supports_activation(*args, **kwargs) -> bool:
        return True

    @staticmethod
    def _supports_parallel_config(*args, **kwargs) -> bool:
        return True

    def supports_chunking(self) -> bool:
        return True

    def supports_expert_map(self) -> bool:
        return False

    def supports_expert_slice(self) -> bool:
        return True

    def finalize_weight_and_reduce_impl(self):
        return TopKWeightAndReduceDelegate()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: Any,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        return (
            (local_num_experts, M, N),
            (local_num_experts, M, N // 2),
            (local_num_experts, M, K),
        )

    def workspace_shapes_for_expert_slice(
        self,
        M: int,
        topk: int,
        activation: MoEActivation,
        num_slice_experts: int,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        cap = M
        k = self.moe_config.hidden_dim
        n = self.moe_config.intermediate_size_per_partition
        return (
            (num_slice_experts, cap, n),
            (num_slice_experts, cap, n // 2),
            (num_slice_experts, cap, k),
        )

    @staticmethod
    def _compute(
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        expert_tokens_meta: Any,
    ) -> torch.Tensor:
        counts = expert_tokens_meta.expert_num_tokens
        output.zero_()
        for e in range(int(w1.shape[0])):
            n = int(counts[e].item())
            if n > 0:
                # Deterministic per-expert linear scaling from w1[e, 0, 0].
                scale = w1[e, 0, 0].to(torch.float32)
                output[e, :n] = (hidden_states[e, :n].to(torch.float32) * scale).to(
                    output.dtype
                )
        return output

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: Any,
        apply_router_weight_on_input: bool,
    ) -> torch.Tensor:
        self.full_calls.append(int(w1.shape[0]))
        self.seen_num_sms.append(None)
        return self._compute(output, hidden_states, w1, expert_tokens_meta)

    def apply_with_num_sms(
        self,
        *,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: Any,
        apply_router_weight_on_input: bool,
        num_sms: int | None = None,
        w2_num_sms: int | None = None,
    ) -> torch.Tensor:
        self.full_calls.append(int(w1.shape[0]))
        self.seen_num_sms.append(num_sms)
        return self._compute(output, hidden_states, w1, expert_tokens_meta)

    def apply_expert_slice(
        self,
        *,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: Any,
        apply_router_weight_on_input: bool,
        expert_start: int,
        expert_end: int,
        num_sms: int | None = None,
        **kwargs,
    ) -> torch.Tensor:
        self.slice_calls.append((expert_start, expert_end))
        return self._compute(
            output, hidden_states, w1[expert_start:expert_end], expert_tokens_meta
        )


class _SimSharedExperts(SharedExperts):
    def __init__(self, scale: float = 0.25):
        self._scale = scale
        self._ready: torch.Tensor | None = None
        self.calls: list[int] = []

    def uses_mk_internal_overlap(self, hidden_states: Any) -> bool:
        return True

    def __call__(
        self,
        hidden_states: Any,
        order: SharedExpertsOrder,
    ) -> None:
        assert order == SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
        self.calls.append(int(hidden_states.shape[0]))
        self._ready = (hidden_states.to(torch.float32) * self._scale).to(
            hidden_states.dtype
        )

    def pop_ready_output(self) -> torch.Tensor | None:
        out = self._ready
        self._ready = None
        return out

    def restore_output(self, output: torch.Tensor) -> None:
        self._ready = output


def test_env_registered_in_envs_and_compile_factors():
    assert hasattr(envs, "VLLM_FLASHINFER_RDMA_HYBRID_CHUNK_PIPELINE")
    assert envs.VLLM_FLASHINFER_RDMA_HYBRID_CHUNK_PIPELINE is False
    assert "VLLM_FLASHINFER_RDMA_HYBRID_CHUNK_PIPELINE" in COMPILE_FACTORS


@pytest.mark.parametrize("slots", [2, 3])
def test_hybrid_init_validation_and_preallocation(slots: int):
    hidden = 4096
    cap = 8
    w0 = _SimRdmaBuffer(capacity=cap, hidden=hidden, num_experts=8)
    w1 = _SimRdmaBuffer(capacity=cap, hidden=hidden, num_experts=8)
    c0 = _SimRdmaBuffer(capacity=cap, hidden=hidden, num_experts=16)
    c1 = _SimRdmaBuffer(capacity=cap, hidden=hidden, num_experts=16)

    # Pure expert_pipeline + chunk_pipeline remains mutually exclusive.
    with pytest.raises(ValueError, match="mutually exclusive"):
        FlashInferRdmaPrepareAndFinalize(
            buffers=(w0, w1),
            max_tokens_per_rank=cap,
            num_dispatchers=1,
            expert_pipeline=True,
            chunk_pipeline=True,
        )

    # chunk_pipeline_buffers requires expert_pipeline=True.
    with pytest.raises(ValueError, match="requires expert_pipeline=True"):
        FlashInferRdmaPrepareAndFinalize(
            buffers=(w0, w1),
            max_tokens_per_rank=cap,
            num_dispatchers=1,
            expert_pipeline=False,
            chunk_pipeline_buffers=(c0, c1),
        )

    # Wrong length / duplicate buffers fail closed.
    with pytest.raises(ValueError, match="tuple of 2 or 3"):
        FlashInferRdmaPrepareAndFinalize(
            buffers=(w0, w1),
            max_tokens_per_rank=cap,
            num_dispatchers=1,
            expert_pipeline=True,
            chunk_pipeline_buffers=(c0,),
        )
    with pytest.raises(ValueError, match="distinct"):
        FlashInferRdmaPrepareAndFinalize(
            buffers=(w0, w1),
            max_tokens_per_rank=cap,
            num_dispatchers=1,
            expert_pipeline=True,
            chunk_pipeline_buffers=(c0, c0),
        )

    # Valid hybrid instance pre-allocates persistent dispatch_out ONLY for
    # full-E chunk_pipeline_buffers and disables compact_dispatch safely.
    buffers = (c0, c1)
    if slots == 3:
        buffers += (_SimRdmaBuffer(capacity=cap, hidden=hidden, num_experts=16),)
    cache: dict[tuple[Any, ...], tuple[torch.Tensor, ...]] = {}
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=(w0, w1),
        max_tokens_per_rank=cap,
        num_dispatchers=1,
        expert_pipeline=True,
        chunk_pipeline_buffers=buffers,
        pipeline_dispatch_out_cache=cache,
        prealloc_output_dtype="wire",
        compact_dispatch=True,
        experts_per_token=4,
    )
    assert pf.supports_expert_pipeline() is True
    assert pf.supports_chunk_pipeline() is True
    assert pf.supports_chunk_pipeline_combine_accumulate() is True
    assert pf._hybrid_chunk_pipeline is True
    assert pf._compact_dispatch is False
    assert len(cache) == slots
    for key, out_tuple in cache.items():
        data, _, counts = out_tuple[:3]
        assert key[0] in {id(buf) for buf in buffers}
        assert data.shape == (16, cap, hidden)
        assert counts.shape == (16,)

    # Alternating prefill and decode reuse storage, simultaneous waves stay disjoint.
    chunks = {key[0]: tensors for key, tensors in cache.items()}
    for wave, chunk in ((w0, c0), (w1, c1)):
        outputs = pf._get_dispatch_out(
            wave,
            num_experts=8,
            hidden_size=hidden,
            output_dtype="wire",
            device=wave.device,
        )
        assert outputs is not None
        for view, full in zip(outputs, chunks[id(chunk)], strict=True):
            assert view.shape == (8, *full.shape[1:])
            assert view.is_contiguous() and view.data_ptr() == full.data_ptr()
    assert len({entry[0].data_ptr() for entry in chunks.values()}) == slots

    # Raw MXFP8 prequant support checks BOTH wave buffers and chunk buffers.
    mxfp8_w0 = _SimRdmaBuffer(
        capacity=cap,
        hidden=hidden,
        num_experts=8,
        dispatch_dtype="raw",
        dispatch_layout="mxfp8",
    )
    mxfp8_w1 = _SimRdmaBuffer(
        capacity=cap,
        hidden=hidden,
        num_experts=8,
        dispatch_dtype="raw",
        dispatch_layout="mxfp8",
    )
    mxfp8_c0 = _SimRdmaBuffer(
        capacity=cap,
        hidden=hidden,
        num_experts=16,
        dispatch_dtype="raw",
        dispatch_layout="mxfp8",
    )
    mxfp8_c1 = _SimRdmaBuffer(
        capacity=cap,
        hidden=hidden,
        num_experts=16,
        dispatch_dtype="raw",
        dispatch_layout="mxfp8",
    )
    pf_mxfp8 = FlashInferRdmaPrepareAndFinalize(
        buffers=(mxfp8_w0, mxfp8_w1),
        max_tokens_per_rank=cap,
        num_dispatchers=1,
        expert_pipeline=True,
        chunk_pipeline_buffers=(mxfp8_c0, mxfp8_c1),
    )
    assert pf_mxfp8.supports_prequantized_input() is True
    pf_mixed = FlashInferRdmaPrepareAndFinalize(
        buffers=(mxfp8_w0, mxfp8_w1),
        max_tokens_per_rank=cap,
        num_dispatchers=1,
        expert_pipeline=True,
        chunk_pipeline_buffers=(mxfp8_c0, c1),
    )
    assert pf_mixed.supports_prequantized_input() is False


@pytest.mark.parametrize("with_shared", [False, True])
@pytest.mark.parametrize(("slots", "num_tokens"), [(2, 24), (3, 32), (3, 29)])
def test_hybrid_numerical_equivalence_and_2x_launch_reduction(
    with_shared: bool, slots: int, num_tokens: int
):
    torch.manual_seed(42)
    hidden = 4096
    num_experts = 16
    cap = 8
    steps = (num_tokens + cap - 1) // cap
    top_k = 4

    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16) * 0.25
    w1 = torch.zeros((num_experts, 8, hidden), dtype=torch.bfloat16)
    for e in range(num_experts):
        w1[e, 0, 0] = 0.2 + 0.05 * e
    w2 = torch.zeros((num_experts, hidden, 4), dtype=torch.bfloat16)
    topk_ids = torch.randint(0, num_experts, (num_tokens, top_k), dtype=torch.int32)
    topk_weights = torch.softmax(
        torch.randn((num_tokens, top_k), dtype=torch.float32), dim=-1
    )

    # Baseline: serial 2-wave expert pipeline across 3 chunks (6 D + 6 C).
    base_w0 = _SimRdmaBuffer(capacity=cap, hidden=hidden, num_experts=num_experts // 2)
    base_w1 = _SimRdmaBuffer(capacity=cap, hidden=hidden, num_experts=num_experts // 2)
    base_pf = FlashInferRdmaPrepareAndFinalize(
        buffers=(base_w0, base_w1),
        max_tokens_per_rank=cap,
        num_dispatchers=1,
        expert_pipeline=True,
    )
    base_experts = _SimBatchedExperts()
    base_mk = FusedMoEKernelModularImpl(base_pf, base_experts)
    out_base = base_mk.apply(
        hidden_states=x,
        w1=w1,
        w2=w2,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        global_num_experts=num_experts,
    )
    assert isinstance(out_base, torch.Tensor)
    expected = (
        out_base + (x.to(torch.float32) * 0.3).to(x.dtype) if with_shared else out_base
    )

    # Hybrid: multi-chunk prefill routes to full-E chunk_pipeline.
    hyb_w0 = _SimRdmaBuffer(capacity=cap, hidden=hidden, num_experts=num_experts // 2)
    hyb_w1 = _SimRdmaBuffer(capacity=cap, hidden=hidden, num_experts=num_experts // 2)
    chunks = tuple(
        _SimRdmaBuffer(capacity=cap, hidden=hidden, num_experts=num_experts)
        for _ in range(slots)
    )
    hyb_pf = FlashInferRdmaPrepareAndFinalize(
        buffers=(hyb_w0, hyb_w1),
        max_tokens_per_rank=cap,
        num_dispatchers=1,
        expert_pipeline=True,
        chunk_pipeline_buffers=chunks,
    )
    hyb_pf._chunk_pipeline_accumulate_shared_output = with_shared
    hyb_pf._expert_pipeline_accumulate_shared_output = with_shared
    hyb_experts = _SimBatchedExperts()
    hyb_mk = FusedMoEKernelModularImpl(hyb_pf, hyb_experts)
    hyb_se = _SimSharedExperts(scale=0.3) if with_shared else None
    out_hyb = hyb_mk.apply(
        hidden_states=x,
        w1=w1,
        w2=w2,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        global_num_experts=num_experts,
        shared_experts=hyb_se,
        shared_experts_input=x if with_shared else None,
    )
    assert isinstance(out_hyb, torch.Tensor)
    if with_shared and hyb_se is not None:
        # Shared output was accumulated in place inside combine(..., accumulate=True).
        assert hyb_se.pop_ready_output() is None

    torch.testing.assert_close(out_hyb, expected, atol=2e-2, rtol=2e-2)
    assert len(base_w0.dispatch_calls) + len(base_w1.dispatch_calls) == 2 * steps
    assert len(base_w0.combine_calls) + len(base_w1.combine_calls) == 2 * steps
    assert len(base_experts.slice_calls) == 2 * steps
    assert not hyb_w0.dispatch_calls and not hyb_w1.dispatch_calls
    # The fourth chunk must reuse the first slot, even with a short tail.
    for slot, buf in enumerate(chunks):
        uses = len(range(slot, steps, slots))
        assert len(buf.dispatch_calls) == len(buf.combine_calls) == uses
    assert hyb_experts.full_calls == [num_experts] * steps
    assert hyb_experts.slice_calls == []
    if with_shared and hyb_se is not None:
        # Shared experts run once on the full batch.
        assert hyb_se.calls == [num_tokens]
        assert all(acc for buf in chunks for _, acc in buf.combine_calls)


def test_hybrid_keeps_decode_and_capture_without_comm_stream_on_expert_pipeline(
    monkeypatch,
):
    torch.manual_seed(7)
    hidden = 4096
    num_experts = 16
    cap = 8
    top_k = 4

    w0 = _SimRdmaBuffer(capacity=cap, hidden=hidden, num_experts=num_experts // 2)
    w1 = _SimRdmaBuffer(capacity=cap, hidden=hidden, num_experts=num_experts // 2)
    c0 = _SimRdmaBuffer(capacity=cap, hidden=hidden, num_experts=num_experts)
    c1 = _SimRdmaBuffer(capacity=cap, hidden=hidden, num_experts=num_experts)
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=(w0, w1),
        max_tokens_per_rank=cap,
        num_dispatchers=1,
        expert_pipeline=True,
        chunk_pipeline_buffers=(c0, c1),
    )
    experts = _SimBatchedExperts()
    mk_impl = FusedMoEKernelModularImpl(pf, experts)

    w1_t = torch.ones((num_experts, 8, hidden), dtype=torch.bfloat16) * 0.5
    w2_t = torch.zeros((num_experts, hidden, 4), dtype=torch.bfloat16)

    # 1. Decode single chunk (M=6 <= cap=8): strictly stays on run_expert_pipeline.
    x_dec = torch.randn((6, hidden), dtype=torch.bfloat16)
    ids_dec = torch.randint(0, num_experts, (6, top_k), dtype=torch.int32)
    wts_dec = torch.full((6, top_k), 1.0 / top_k, dtype=torch.float32)
    mk_impl.apply(
        hidden_states=x_dec,
        w1=w1_t,
        w2=w2_t,
        topk_ids=ids_dec,
        topk_weights=wts_dec,
        global_num_experts=num_experts,
    )
    assert len(w0.dispatch_calls) == 1 and len(w1.dispatch_calls) == 1
    assert len(c0.dispatch_calls) == 0 and len(c1.dispatch_calls) == 0
    assert experts.slice_calls == [(0, 8), (8, 16)]
    assert experts.full_calls == []

    # Without a communication stream, capture keeps the expert pipeline.
    orig_run_ep = pf.run_expert_pipeline
    ep_called = []

    def _spy_ep(*args, **kwargs):
        ep_called.append(int(kwargs["a1"].shape[0]))
        return kwargs["output"]

    monkeypatch.setattr(pf, "run_expert_pipeline", _spy_ep)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    x_cg = torch.randn((16, hidden), dtype=torch.bfloat16)
    ids_cg = torch.randint(0, num_experts, (16, top_k), dtype=torch.int32)
    wts_cg = torch.full((16, top_k), 1.0 / top_k, dtype=torch.float32)
    mk_impl.apply(
        hidden_states=x_cg,
        w1=w1_t,
        w2=w2_t,
        topk_ids=ids_cg,
        topk_weights=wts_cg,
        global_num_experts=num_experts,
    )
    assert len(c0.dispatch_calls) == 0 and len(c1.dispatch_calls) == 0
    assert ep_called == [8, 8]
    assert orig_run_ep is not None


def test_hybrid_adaptive_asym_chunk0_and_dp_unequal_ranks(monkeypatch):
    """DP-lockstep adaptive + asymmetric chunk-0 split routes BOTH a large
    prefill rank and a small decode-only rank through `run_chunk_pipeline`
    with identical chunk counts and exact outputs."""
    hidden = 4096
    num_experts = 16
    cap = 1024
    top_k = 4

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_ADAPTIVE_CHUNKS", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_TARGET_CHUNKS", "4")
    monkeypatch.setenv(
        "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FIRST_CHUNK_MAX_TOKENS", "512"
    )

    w0 = _SimRdmaBuffer(capacity=cap, hidden=hidden, num_experts=num_experts // 2)
    w1 = _SimRdmaBuffer(capacity=cap, hidden=hidden, num_experts=num_experts // 2)
    c0 = _SimRdmaBuffer(capacity=cap, hidden=hidden, num_experts=num_experts)
    c1 = _SimRdmaBuffer(capacity=cap, hidden=hidden, num_experts=num_experts)
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=(w0, w1),
        max_tokens_per_rank=cap,
        num_dispatchers=1,
        expert_pipeline=True,
        chunk_pipeline_buffers=(c0, c1),
    )
    experts = _SimBatchedExperts()
    mk_impl = FusedMoEKernelModularImpl(pf, experts)
    # Simulate another DP rank holding 3072 tokens while local rank holds 4.
    monkeypatch.setattr(mk_impl, "_max_token_count_across_dp", lambda _m: 3072)

    x_small = torch.randn((4, hidden), dtype=torch.bfloat16)
    w1_t = torch.ones((num_experts, 8, hidden), dtype=torch.bfloat16) * 0.5
    w2_t = torch.zeros((num_experts, hidden, 4), dtype=torch.bfloat16)
    ids = torch.randint(0, num_experts, (4, top_k), dtype=torch.int32)
    wts = torch.full((4, top_k), 1.0 / top_k, dtype=torch.float32)

    out = mk_impl.apply(
        hidden_states=x_small,
        w1=w1_t,
        w2=w2_t,
        topk_ids=ids,
        topk_weights=wts,
        global_num_experts=num_experts,
    )
    assert isinstance(out, torch.Tensor)
    # 3072 with target=4, first_chunk_max=512 -> (512, 896, 896, 768) = 4 chunks.
    assert len(c0.dispatch_calls) + len(c1.dispatch_calls) == 4
    # Local 4 rows dispatched in chunk 0, empty (0-row) lockstep chunks 1..3.
    assert c0.dispatch_calls == [4, 0]
    assert c1.dispatch_calls == [0, 0]
    assert len(w0.dispatch_calls) == 0 and len(w1.dispatch_calls) == 0
    torch.testing.assert_close(out, x_small * 0.5, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("capturing", [False, True])
@pytest.mark.parametrize("duplex", [False, True])
def test_hybrid_streams_shared_on_moe_stream_pending_hooks_and_defer_last(
    monkeypatch, capturing: bool, duplex: bool
):
    """Verify hybrid chunk pipeline isolates `shared_experts` onto `moe_stream`
    when `DISPATCH_BEFORE_SHARED=always`, pops and invokes mHC / Engram SM
    reserve / post-MoE1 overlap callbacks with zero leak, and defers C(last)."""
    from vllm.model_executor.layers.fused_moe.prepare_finalize import (
        flashinfer_rdma as rdma_mod,
    )

    class _FakeStream:
        def __init__(self, name: str):
            self.name = name
            self.waits: list[Any] = []

        def wait_event(self, ev):
            self.waits.append(ev)

    class _FakeEvent:
        def __init__(self, enable_timing: bool = False):
            self.records: list[str] = []

        def record(self, stream=None):
            self.records.append(getattr(stream, "name", "default"))

    cur_stream_name = ["compute"]
    compute_s = _FakeStream("compute")
    disp_s = _FakeStream("disp")
    moe_s = _FakeStream("moe")
    comb_s = _FakeStream("comb") if duplex else None
    timeline: list[tuple[str, str]] = []

    @contextmanager
    def _fake_stream_ctx(s):
        prev = cur_stream_name[0]
        cur_stream_name[0] = getattr(s, "name", "default")
        try:
            yield
        finally:
            cur_stream_name[0] = prev

    class _TrackingShared(_SimSharedExperts):
        def __call__(self, hidden_states, order):
            timeline.append(("shared", cur_stream_name[0]))
            super().__call__(hidden_states, order)

    class _TrackingBuf(_SimRdmaBuffer):
        def dispatch(self, *args, **kwargs):
            timeline.append(("dispatch", cur_stream_name[0]))
            return super().dispatch(*args, **kwargs)

        def combine(self, *args, **kwargs):
            timeline.append(("combine", cur_stream_name[0]))
            return super().combine(*args, **kwargs)

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_DISPATCH_BEFORE_SHARED", "always")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_DEFER_LAST_COMBINE", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SPLIT_W2_MIN_TOKENS", "0")
    monkeypatch.setattr(rdma_mod, "current_stream", lambda: compute_s)
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)

    hidden = 4096
    num_experts = 16
    cap = 8
    w0 = _TrackingBuf(capacity=cap, hidden=hidden, num_experts=8)
    w1 = _TrackingBuf(capacity=cap, hidden=hidden, num_experts=8)
    buffers = tuple(
        _TrackingBuf(capacity=cap, hidden=hidden, num_experts=num_experts)
        for _ in range(3 if duplex else 2)
    )
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=(w0, w1),
        max_tokens_per_rank=cap,
        num_dispatchers=1,
        expert_pipeline=True,
        chunk_pipeline_buffers=buffers,
        chunk_pipeline_combine_stream=comb_s,  # type: ignore[arg-type]
        chunk_pipeline_comm_disjoint=duplex,
        chunk_pipeline_comm_stream=disp_s,  # type: ignore[arg-type]
        chunk_pipeline_moe_stream=moe_s,  # type: ignore[arg-type]
        chunk_pipeline_moe_green_sms=156 if duplex else 172,
    )
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None)
    pf._chunk_pipeline_accumulate_shared_output = True
    pf._chunk_pipeline_defer_last_combine = True

    experts = _SimBatchedExperts()
    se = _TrackingShared(scale=0.25)

    hook_events: list[str] = []
    register_pending_mhc_coefficients(
        lambda ev: hook_events.append(f"mhc:{cur_stream_name[0]}:{ev is not None}")
    )
    register_pending_engram_moe_sms_reserve(12)
    register_pending_post_moe1_overlap(
        lambda: hook_events.append(f"post_moe1:{cur_stream_name[0]}")
    )

    steps = 4 if duplex else (3 if capturing else 2)
    rows = steps * cap
    x = torch.randn((rows, hidden), dtype=torch.bfloat16)
    w1_t = torch.ones((num_experts, 8, hidden), dtype=torch.bfloat16) * 0.5
    w2_t = torch.zeros((num_experts, hidden, 4), dtype=torch.bfloat16)
    ids = torch.arange(rows * 4, dtype=torch.int32).view(rows, 4) % num_experts
    wts = torch.full((rows, 4), 0.25, dtype=torch.float32)

    try:
        out = FusedMoEKernelModularImpl(pf, experts).apply(
            hidden_states=x,
            w1=w1_t,
            w2=w2_t,
            topk_weights=wts,
            topk_ids=ids,
            global_num_experts=num_experts,
            shared_experts=se,
            shared_experts_input=x,
        )
        assert isinstance(out, torch.Tensor)
        dispatch = ("dispatch", "disp")
        combine = ("combine", "comb" if duplex else "disp")
        expected = [dispatch] * len(buffers)
        expected += [combine, dispatch] * (steps - len(buffers))
        expected += [combine] * len(buffers)
        assert [item for item in timeline if item[0] != "shared"] == expected
        torch.testing.assert_close(out, x * 0.75, rtol=0.01, atol=0)
        assert ("shared", "moe") in timeline
        if duplex:
            # D(3) reuses slot zero only after C(0) finishes on the other stream.
            assert pf._ev_chunk_c[0] in disp_s.waits
            assert pf._ev_chunk_c[0].records == ["comb"]
        assert experts.seen_num_sms == [144 if duplex else 160] * steps
        # Both mHC and post-MoE1 callbacks ran on compute_stream with zero leaks.
        assert hook_events == ["mhc:compute:True", "post_moe1:compute"]
        assert pop_pending_mhc_coefficients() is None
        assert pop_pending_engram_moe_sms_reserve() == 0
        assert pop_pending_post_moe1_overlap() is None
        assert has_pending_chunk_combine() is True
    finally:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        flush_pending_chunk_combine()
        pop_pending_mhc_coefficients()
        pop_pending_engram_moe_sms_reserve()
        pop_pending_post_moe1_overlap()
    assert pf._ev_chunk_c[steps - 1] in compute_s.waits


def test_all2all_utils_hybrid_wiring_2slot_3slot_fallback_and_draft_skip(monkeypatch):
    import vllm.model_executor.layers.fused_moe.all2all_utils as a2a_utils

    class _FakeGreenCtx:
        def __init__(
            self,
            *,
            comm_sms: int,
            compute_sms: int,
            disjoint_comm_sms: tuple[int, ...] = (),
        ):
            self.comm_sms = comm_sms
            self.compute_sms = compute_sms
            self.comm_stream = SimpleNamespace(name="green_comm")
            self.compute_stream = SimpleNamespace(name="green_compute")
            self.disjoint_comm_sms = disjoint_comm_sms
            self.has_disjoint_comm_ctxs = len(disjoint_comm_sms) >= 2
            self.disjoint_comm_streams = tuple(
                SimpleNamespace(name=f"green_disjoint_{i}")
                for i in range(len(disjoint_comm_sms))
            )
            self.lost_sms = 0
            self.backend = "fake"

    class _FakeA2AManager:
        def __init__(self, world_size: int = 8):
            self.world_size = world_size
            self.calls: list[dict[str, Any]] = []
            self.streams: dict[Any, Any] = {}

        def get_handle(self, kwargs: dict[str, Any]):
            self.calls.append(dict(kwargs))
            return _SimRdmaBuffer(
                capacity=kwargs["num_max_dispatch_tokens_per_rank"],
                hidden=kwargs["hidden"],
                num_experts=kwargs["num_experts"],
                num_ranks=self.world_size,
                dispatch_dtype="raw",
                dispatch_layout="mxfp8",
                dispatch_num_sms=kwargs.get("dispatch_num_sms", 16),
                combine_num_sms=kwargs.get("combine_num_sms", 16),
            )

        def get_pipeline_comm_stream(self, priority: int = -1, slot: int = 0):
            return self.streams.setdefault(slot, SimpleNamespace(name=f"pri_{slot}"))

        def get_dispatch_out_cache(self):
            return {}

    def _make_moe_cfg(
        *,
        num_experts: int = 400,
        experts_per_token: int = 8,
        max_num_tokens: int = 3072,
        ep_size: int = 8,
    ) -> FusedMoEConfig:
        p_cfg = FusedMoEParallelConfig(
            tp_size=1,
            tp_rank=0,
            pcp_size=1,
            pcp_rank=0,
            dp_size=ep_size,
            dp_rank=0,
            sp_size=1,
            ep_size=ep_size,
            ep_rank=0,
            use_ep=True,
            all2all_backend="flashinfer_rdma",
            enable_eplb=False,
        )
        return FusedMoEConfig(
            num_experts=num_experts,
            experts_per_token=experts_per_token,
            hidden_dim=5120,
            intermediate_size=2048,
            intermediate_size_per_partition=2048,
            num_local_experts=num_experts // ep_size,
            num_logical_experts=num_experts,
            activation=MoEActivation.SILU,
            device=torch.device("cpu"),
            moe_parallel_config=p_cfg,
            in_dtype=torch.bfloat16,
            max_num_tokens=max_num_tokens,
            routing_method=RoutingMethodType.DeepSeekV3,
        )

    fake_vllm_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(use_ubatching=False)
    )
    monkeypatch.setattr(a2a_utils, "get_current_vllm_config", lambda: fake_vllm_cfg)
    monkeypatch.setattr(
        FlashInferRdmaPrepareAndFinalize,
        "supports_combine_accumulate",
        staticmethod(lambda: True),
    )
    monkeypatch.setattr(a2a_utils, "get_or_create_compute_aux_stream", lambda: None)

    # Case 1: 2-slot shared GreenCtx (16 comm / 172 compute, b=3072, cap=1024).
    gctx_16 = _FakeGreenCtx(comm_sms=16, compute_sms=172)
    monkeypatch.setattr(
        a2a_utils.cuda_green_ctx,
        "maybe_create_comm_compute_green_ctx",
        lambda **kw: gctx_16,
    )
    monkeypatch.setattr(
        a2a_utils,
        "get_or_create_comm_green_streams",
        lambda count=2, priority=-1: (
            SimpleNamespace(name="gc0"),
            SimpleNamespace(name="gc1"),
        ),
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_HYBRID_CHUNK_PIPELINE", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_GREEN_CTX", "16")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS", "1024")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FULL_DUPLEX", "0")
    monkeypatch.setenv("VLLM_DSV41_OVERLAP_QKV_COMBINE", "2")
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_DISPATCH_NUM_CONTEXTS", raising=False)

    mgr1 = _FakeA2AManager(world_size=8)
    monkeypatch.setattr(a2a_utils, "get_ep_all2all_manager", lambda ep_group=None: mgr1)
    pf1 = a2a_utils.maybe_make_prepare_finalize(
        moe=_make_moe_cfg(), quant_config=FUSED_MOE_UNQUANTIZED_CONFIG
    )
    assert isinstance(pf1, FlashInferRdmaPrepareAndFinalize)
    assert pf1.supports_expert_pipeline() is True
    assert pf1.supports_chunk_pipeline() is True
    assert pf1._hybrid_chunk_pipeline is True
    assert len(pf1.buffers) == 2
    assert len(pf1._chunk_buffers) == 2
    assert pf1._chunk_comm_stream is gctx_16.comm_stream
    assert pf1._chunk_moe_stream is gctx_16.compute_stream
    assert pf1._chunk_moe_green_sms == 172
    # OVERLAP_QKV_COMBINE=2 keeps C(last) on comm GreenCtx (no full-SM stream).
    assert pf1._chunk_last_combine_stream is None
    assert pf1.supports_chunk_pipeline_capture()
    for key, value in (
        ("ADAPTIVE_CHUNKS", "1"),
        ("FIRST_CHUNK_RATIO", "0.5"),
        ("FIRST_CHUNK_MAX_TOKENS", "128"),
    ):
        with monkeypatch.context() as cfg:
            cfg.setenv(f"VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_{key}", value)
            assert not pf1.supports_chunk_pipeline_capture()
    # Verify slot IDs and capped dispatch_num_contexts=24 on full-E chunk handles.
    wave_calls = [c for c in mgr1.calls if c["num_experts"] == 200]
    chunk_calls = [c for c in mgr1.calls if c["num_experts"] == 400]
    assert [c["slot_id"] for c in wave_calls] == [0, 1]
    assert [c["slot_id"] for c in chunk_calls] == [4, 5]
    assert all(c["dispatch_num_contexts"] == 24 for c in chunk_calls)
    assert all(
        c["dispatch_num_sms"] == 16 and c["combine_num_sms"] == 16 for c in chunk_calls
    )

    # Case 2: Deadlock-prevention fallback when FULL_DUPLEX=1 exceeds 16-SM GreenCtx.
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FULL_DUPLEX", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_DISJOINT_GREEN_CTX", "0")
    mgr2 = _FakeA2AManager(world_size=8)
    monkeypatch.setattr(a2a_utils, "get_ep_all2all_manager", lambda ep_group=None: mgr2)
    pf2 = a2a_utils.maybe_make_prepare_finalize(
        moe=_make_moe_cfg(), quant_config=FUSED_MOE_UNQUANTIZED_CONFIG
    )
    assert isinstance(pf2, FlashInferRdmaPrepareAndFinalize)
    assert len(pf2._chunk_buffers) == 2
    assert pf2._chunk_combine_stream is None
    assert pf2._chunk_comm_disjoint is False

    # Case 3: 3-way hardware disjoint GreenCtx (16 disp + 16 comb + 156 moe).
    gctx_32 = _FakeGreenCtx(comm_sms=32, compute_sms=156, disjoint_comm_sms=(16, 16))
    monkeypatch.setattr(
        a2a_utils.cuda_green_ctx,
        "resolve_disjoint_comm_group_sms",
        lambda total, disp_sms=None, comb_sms=None: (16, 16),
    )
    monkeypatch.setattr(
        a2a_utils.cuda_green_ctx,
        "maybe_create_comm_compute_green_ctx",
        lambda **kw: gctx_32,
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_GREEN_CTX", "32")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FULL_DUPLEX", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_DISJOINT_GREEN_CTX", "1")
    mgr3 = _FakeA2AManager(world_size=8)
    monkeypatch.setattr(a2a_utils, "get_ep_all2all_manager", lambda ep_group=None: mgr3)
    pf3 = a2a_utils.maybe_make_prepare_finalize(
        moe=_make_moe_cfg(), quant_config=FUSED_MOE_UNQUANTIZED_CONFIG
    )
    assert isinstance(pf3, FlashInferRdmaPrepareAndFinalize)
    assert len(pf3._chunk_buffers) == 3
    assert pf3.supports_chunk_pipeline_capture()
    for attr, invalid in (
        ("_chunk_comm_disjoint", False),
        ("_chunk_comm_stream", None),
        ("_chunk_combine_stream", None),
        ("_chunk_moe_stream", None),
        ("_chunk_combine_stream", pf3._chunk_comm_stream),
        ("_chunk_moe_stream", pf3._chunk_combine_stream),
        ("_chunk_moe_stream", pf3._chunk_comm_stream),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(pf3, attr, invalid)
            assert not pf3.supports_chunk_pipeline_capture()
    assert pf3._chunk_comm_disjoint is True
    assert pf3._chunk_moe_green_sms == 156
    assert pf3._chunk_combine_stream is not None
    assert pf3._chunk_combine_stream is not pf3._chunk_comm_stream
    chunk_calls3 = [c for c in mgr3.calls if c["num_experts"] == 400]
    assert [c["slot_id"] for c in chunk_calls3] == [4, 5, 6]

    # Case 4: Draft layer (top_k=4, local_experts=8) skips hybrid chunk buffers.
    mgr4 = _FakeA2AManager(world_size=8)
    monkeypatch.setattr(a2a_utils, "get_ep_all2all_manager", lambda ep_group=None: mgr4)
    pf4 = a2a_utils.maybe_make_prepare_finalize(
        moe=_make_moe_cfg(num_experts=64, experts_per_token=4),
        quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
    )
    assert isinstance(pf4, FlashInferRdmaPrepareAndFinalize)
    assert pf4.supports_expert_pipeline() is True
    assert pf4.supports_chunk_pipeline() is False
    assert not pf4.supports_chunk_pipeline_capture()
    assert pf4._hybrid_chunk_pipeline is False
    assert len(mgr4.calls) == 2


def test_hybrid_prequantized_mxfp8_dispatch_path():
    """Pre-quantized MXFP8 rows (`VLLM_DSV41_MHC_FUSE_MXFP8=1`) flow directly
    through `ModularKernel.apply` -> `run_chunk_pipeline` on multi-chunk prefill
    with zero re-quantization."""
    hidden = 4096
    num_experts = 16
    cap = 8
    num_tokens = 24
    top_k = 4

    class _SimMxfp8Experts(_SimBatchedExperts):
        def input_quant_key(self):
            return kMxfp8Dynamic

        def apply(
            self,
            output: torch.Tensor,
            hidden_states: torch.Tensor,
            w1: torch.Tensor,
            w2: torch.Tensor,
            topk_weights: torch.Tensor,
            topk_ids: torch.Tensor,
            activation: MoEActivation,
            global_num_experts: int,
            expert_map: torch.Tensor | None,
            a1q_scale: torch.Tensor | None,
            a2_scale: torch.Tensor | None,
            workspace13: torch.Tensor,
            workspace2: torch.Tensor,
            expert_tokens_meta: Any,
            apply_router_weight_on_input: bool,
        ) -> torch.Tensor:
            assert hidden_states.dtype == torch.float8_e4m3fn
            assert a1q_scale is not None
            self.full_calls.append(int(w1.shape[0]))
            return self._compute(output, hidden_states, w1, expert_tokens_meta)

        def apply_with_num_sms(
            self, *, output, hidden_states, w1, a1q_scale, expert_tokens_meta, **kwargs
        ):
            assert hidden_states.dtype == torch.float8_e4m3fn
            assert a1q_scale is not None
            self.full_calls.append(int(w1.shape[0]))
            return self._compute(output, hidden_states, w1, expert_tokens_meta)

    w0 = _SimRdmaBuffer(
        capacity=cap,
        hidden=hidden,
        num_experts=8,
        dispatch_dtype="raw",
        dispatch_layout="mxfp8",
    )
    w1_b = _SimRdmaBuffer(
        capacity=cap,
        hidden=hidden,
        num_experts=8,
        dispatch_dtype="raw",
        dispatch_layout="mxfp8",
    )
    c0 = _SimRdmaBuffer(
        capacity=cap,
        hidden=hidden,
        num_experts=num_experts,
        dispatch_dtype="raw",
        dispatch_layout="mxfp8",
    )
    c1 = _SimRdmaBuffer(
        capacity=cap,
        hidden=hidden,
        num_experts=num_experts,
        dispatch_dtype="raw",
        dispatch_layout="mxfp8",
    )
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=(w0, w1_b),
        max_tokens_per_rank=cap,
        num_dispatchers=1,
        expert_pipeline=True,
        chunk_pipeline_buffers=(c0, c1),
    )
    experts = _SimMxfp8Experts()
    mk_impl = FusedMoEKernelModularImpl(pf, experts)

    x_bf16 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16) * 0.25
    x_fp8 = x_bf16.to(torch.float8_e4m3fn)
    x_scales = torch.full((num_tokens, hidden // 32), 127, dtype=torch.uint8)
    qa = QuantizedActivation(
        x_fp8, x_scales, torch.bfloat16, (num_tokens, hidden), kMxfp8Dynamic
    )
    w1_t = torch.ones((num_experts, 8, hidden), dtype=torch.bfloat16) * 0.5
    w2_t = torch.zeros((num_experts, hidden, 4), dtype=torch.bfloat16)
    ids = torch.randint(0, num_experts, (num_tokens, top_k), dtype=torch.int32)
    wts = torch.full((num_tokens, top_k), 1.0 / top_k, dtype=torch.float32)

    out = mk_impl.apply(
        hidden_states=qa,
        w1=w1_t,
        w2=w2_t,
        topk_ids=ids,
        topk_weights=wts,
        global_num_experts=num_experts,
    )
    assert isinstance(out, torch.Tensor)
    assert out.dtype == torch.bfloat16
    assert len(w0.dispatch_calls) == 0 and len(w1_b.dispatch_calls) == 0
    assert len(c0.dispatch_calls) + len(c1.dispatch_calls) == 3
    assert experts.full_calls == [16, 16, 16]
    torch.testing.assert_close(
        out, (x_fp8.to(torch.float32) * 0.5).to(torch.bfloat16), atol=2e-2, rtol=2e-2
    )
