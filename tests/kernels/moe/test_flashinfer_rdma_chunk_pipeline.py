# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import math
from dataclasses import dataclass
from typing import Any, NamedTuple
from unittest import mock

import pytest
import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.distributed.device_communicators.all2all import FlashInferRdmaAll2AllManager
from vllm.forward_context import (
    DPMetadata,
    ForwardContext,
    override_forward_context,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    maybe_make_prepare_finalize,
)
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
    FlashInferRdmaPrepareAndFinalize,
)
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExpertsOrder,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
)


class _SimDispatchResult(NamedTuple):
    data: torch.Tensor
    scales: torch.Tensor
    counts: torch.Tensor
    handle: Any
    recv_hook: Any


class _SimCombineResult(NamedTuple):
    data: torch.Tensor
    recv_hook: Any


def _ranges_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    if a[0] == a[1] or b[0] == b[1]:
        return False
    return a[0] < b[1] and b[0] < a[1]


def _tensor_range(t: torch.Tensor) -> tuple[int, int]:
    if t.numel() == 0:
        return (0, 0)
    start = t.data_ptr()
    return (start, start + t.numel() * t.element_size())


class _SimRdmaMoeAlltoAll:
    """CPU simulator of FlashInfer `RdmaMoeAlltoAll` with persistent `out=` and
    optional deferred combine reduction (to catch any cross-chunk aliasing)."""

    def __init__(
        self,
        *,
        capacity: int,
        hidden: int,
        num_experts: int,
        num_ranks: int = 1,
        dispatch_dtype: str = "bf16",
        communication_dtype: str = "bf16",
        combine_reduction: str = "fp32",
        dispatch_layout: Any = None,
        defer_combine: bool = False,
        timeline: list[tuple[str, ...]] | None = None,
        slot_name: str = "buf",
        active_stream_getter: Any = None,
    ):
        self.num_ranks = num_ranks
        self.num_max_dispatch_tokens_per_rank = capacity
        self.hidden = hidden
        self.num_experts = num_experts
        self.dispatch_dtype = dispatch_dtype
        self.communication_dtype = communication_dtype
        self.combine_reduction = combine_reduction
        self.dispatch_layout = dispatch_layout
        self.device = torch.device("cpu")
        self._defer_combine = defer_combine
        self._pending_combine: Any = None
        self._timeline = timeline
        self._slot_name = slot_name
        self._active_stream_getter = active_stream_getter
        self.dispatch_calls: list[dict[str, Any]] = []
        self.combine_calls: list[dict[str, Any]] = []

    def flush_pending_combine(self) -> None:
        if self._pending_combine is not None:
            fn = self._pending_combine
            self._pending_combine = None
            fn()

    def _stream_tag(self) -> str:
        if self._active_stream_getter is None:
            return "default"
        return str(self._active_stream_getter())

    def dispatch(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        *,
        x_scales: torch.Tensor | None = None,
        input_dtype: str = "bf16",
        output_dtype: str = "wire",
        nvfp4_global_scale: float = 256.0,
        topk_weights: torch.Tensor | None = None,
        out: tuple[torch.Tensor, ...] | None = None,
        return_recv_hook: bool = False,
    ) -> _SimDispatchResult:
        # Reusing this buffer for a new dispatch completes any deferred combine
        # that was ordered before it (simulating ev_c[c-2] completion).
        self.flush_pending_combine()
        if self._timeline is not None:
            self._timeline.append(
                ("dispatch", self._stream_tag(), self._slot_name, str(x.shape[0]))
            )
        assert topk_idx.dtype == torch.int32 and topk_idx.is_contiguous()
        assert x.is_contiguous()
        assert x.shape[0] == topk_idx.shape[0]
        assert x.shape[0] <= self.num_max_dispatch_tokens_per_rank
        if self.combine_reduction == "bf16_local_partial_planned":
            assert topk_weights is not None and topk_weights.dtype == torch.float32
        else:
            assert topk_weights is None

        local_experts = self.num_experts // self.num_ranks
        cap = self.num_ranks * self.num_max_dispatch_tokens_per_rank
        num_tokens, top_k = topk_idx.shape

        if self.dispatch_dtype == "raw":
            assert input_dtype == "raw" and x_scales is not None
            expected_shapes: tuple[tuple[int, ...], ...] = (
                (local_experts, cap, *x.shape[1:]),
                (local_experts, cap, *x_scales.shape[1:]),
                (local_experts,),
                (local_experts, cap),
                (local_experts, self.num_ranks),
            )
            expected_dtypes = (
                x.dtype,
                x_scales.dtype,
                torch.int32,
                torch.int32,
                torch.int64,
            )
        elif self.dispatch_dtype == "fp8" and output_dtype == "wire":
            expected_shapes = (
                (local_experts, cap, self.hidden),
                (local_experts, cap, self.hidden // 128),
                (local_experts,),
                (local_experts, cap),
                (local_experts, self.num_ranks),
            )
            expected_dtypes = (
                torch.uint8,
                torch.float32,
                torch.int32,
                torch.int32,
                torch.int64,
            )
        elif self.dispatch_dtype == "nvfp4" and output_dtype == "wire":
            expected_shapes = (
                (local_experts, cap, self.hidden // 2),
                (local_experts, cap, self.hidden // 16),
                (local_experts,),
                (local_experts, cap),
                (local_experts, self.num_ranks),
            )
            expected_dtypes = (
                torch.uint8,
                torch.uint8,
                torch.int32,
                torch.int32,
                torch.int64,
            )
        else:
            expected_shapes = (
                (local_experts, cap, self.hidden),
                (local_experts, cap, 0),
                (local_experts,),
                (local_experts, cap),
                (local_experts, self.num_ranks),
            )
            expected_dtypes = (
                torch.bfloat16,
                torch.uint8,
                torch.int32,
                torch.int32,
                torch.int64,
            )

        if out is not None:
            assert isinstance(out, (tuple, list)) and len(out) == 5
            for tensor, shape, dt in zip(
                out, expected_shapes, expected_dtypes, strict=True
            ):
                assert tuple(tensor.shape) == shape
                assert tensor.dtype == dt
                assert tensor.device == x.device
                assert tensor.is_contiguous()
            data, scales, counts, _, _ = out
            data.zero_()
            counts.zero_()
        else:
            data = torch.zeros(
                expected_shapes[0], dtype=expected_dtypes[0], device=x.device
            )
            scales = torch.empty(
                expected_shapes[1], dtype=expected_dtypes[1], device=x.device
            )
            counts = torch.zeros(
                expected_shapes[2], dtype=expected_dtypes[2], device=x.device
            )

        self.dispatch_calls.append(
            dict(
                num_tokens=num_tokens,
                topk_idx=topk_idx.clone(),
                return_recv_hook=return_recv_hook,
                output_dtype=output_dtype,
                out_ptrs=(
                    None if out is None else tuple(tensor.data_ptr() for tensor in out)
                ),
                data_range=_tensor_range(data),
            )
        )

        token_slots: list[tuple[int, int, int, int]] = []
        if self.num_ranks == 1 and self.dispatch_dtype == "bf16":
            for t in range(num_tokens):
                seen: set[int] = set()
                for k in range(top_k):
                    e = int(topk_idx[t, k].item())
                    if e < 0:
                        continue
                    assert 0 <= e < local_experts
                    assert e not in seen
                    seen.add(e)
                    slot = int(counts[e].item())
                    data[e, slot] = x[t]
                    counts[e] = slot + 1
                    token_slots.append((t, k, e, slot))

        handle = dict(
            owner=self,
            num_tokens=num_tokens,
            token_slots=token_slots,
            topk_idx=topk_idx.clone(),
            topk_weights=None if topk_weights is None else topk_weights.clone(),
        )
        hook = (lambda: None) if return_recv_hook else None
        return _SimDispatchResult(data, scales, counts, handle, hook)

    def combine(
        self,
        x: torch.Tensor,
        handle: Any,
        *,
        topk_idx: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
        global_scale: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        accumulate: bool = False,
        return_recv_hook: bool = False,
    ) -> _SimCombineResult:
        if self._timeline is not None:
            self._timeline.append(
                (
                    "combine",
                    self._stream_tag(),
                    self._slot_name,
                    str(handle["num_tokens"]),
                )
            )
        assert handle["owner"] is self
        local_experts = self.num_experts // self.num_ranks
        cap = self.num_ranks * self.num_max_dispatch_tokens_per_rank
        assert x.shape == (local_experts, cap, self.hidden)
        assert x.dtype == torch.bfloat16 and x.is_contiguous()
        if self.combine_reduction == "bf16_local_partial_planned":
            assert topk_idx is None and topk_weights is None and global_scale is None
            weights = handle["topk_weights"]
        else:
            assert topk_idx is not None and topk_weights is not None
            assert torch.equal(topk_idx, handle["topk_idx"])
            weights = topk_weights

        self.combine_calls.append(
            dict(
                num_tokens=handle["num_tokens"],
                return_recv_hook=return_recv_hook,
                accumulate=accumulate,
                in_ptr=x.data_ptr(),
                in_range=_tensor_range(x),
                out_ptr=None if out is None else out.data_ptr(),
            )
        )

        num_tokens = handle["num_tokens"]
        output = (
            torch.empty((num_tokens, self.hidden), dtype=torch.bfloat16)
            if out is None
            else out
        )

        # Capture live reference to `x` without cloning so deferred execution
        # catches any overwrite of `expert_out` by the next chunk's MoE!
        def _do_reduce() -> None:
            acc = (
                output.to(torch.float32).clone()
                if accumulate
                else torch.zeros((num_tokens, self.hidden), dtype=torch.float32)
            )
            for t, k, e, slot in handle["token_slots"]:
                acc[t] += float(weights[t, k].item()) * x[e, slot].to(torch.float32)
            output.copy_(acc.to(torch.bfloat16))

        if self._defer_combine:
            assert self._pending_combine is None, (
                "Previous combine on this slot was not flushed before overwrite"
            )
            self._pending_combine = _do_reduce
        else:
            _do_reduce()
        hook = (lambda: None) if return_recv_hook else None
        return _SimCombineResult(output, hook)


class _TrackingBatchedExperts(mk.FusedMoEExpertsModular):
    """Exact analytical batched MoE expert kernel that also poisons workspaces
    and records all buffer address ranges to detect any cross-chunk aliasing."""

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int,
        num_dispatchers: int,
        *,
        poison_workspaces: bool = False,
        timeline: list[tuple[str, ...]] | None = None,
        active_stream_getter: Any = None,
    ):
        super().__init__(
            moe_config=moe_config,
            quant_config=quant_config,
            max_num_tokens=max_num_tokens,
            num_dispatchers=num_dispatchers,
        )
        self.poison_workspaces = poison_workspaces
        self._timeline = timeline
        self._active_stream_getter = active_stream_getter
        self.apply_records: list[dict[str, Any]] = []

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.BatchedExperts

    @staticmethod
    def _supports_current_device() -> bool:
        return True

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(weight_key, activation_key) -> bool:
        return True

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return True

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return True

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceDelegate()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        assert self.max_num_tokens is not None and self.num_dispatchers is not None
        cap = self.max_num_tokens * self.num_dispatchers
        return (
            (local_num_experts, cap, N),
            (local_num_experts, cap, N),
            (local_num_experts, cap, K),
        )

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
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        assert expert_tokens_meta is not None
        assert expert_tokens_meta.expert_num_tokens is not None
        if self._timeline is not None:
            stream_tag = (
                "default"
                if self._active_stream_getter is None
                else str(self._active_stream_getter())
            )
            self._timeline.append(("moe", stream_tag, str(topk_ids.shape[0])))

        self.apply_records.append(
            dict(
                in_range=_tensor_range(hidden_states),
                ws13_range=_tensor_range(workspace13),
                ws2_range=_tensor_range(workspace2),
                out_range=_tensor_range(output),
                ws13_ptr=workspace13.data_ptr(),
                ws2_ptr=workspace2.data_ptr(),
                out_ptr=output.data_ptr(),
            )
        )

        # Exercise the exact GEMM1(ws13) -> ACT(ws2) -> GEMM2(output) write
        # order; poisoning ws13/ws2 catches any illegal cross-chunk overlap
        # with an in-flight combine reading the previous chunk's expert_out.
        if self.poison_workspaces:
            workspace13.fill_(999.0)
            workspace2.fill_(-777.0)

        counts = expert_tokens_meta.expert_num_tokens
        num_e = w1.shape[0]
        for e in range(num_e):
            n = int(counts[e].item())
            if n == 0:
                continue
            x_e = hidden_states[e, :n].to(torch.float32)
            gemm1 = x_e @ w1[e].to(torch.float32).T
            workspace13[e, :n] = gemm1.to(torch.bfloat16)
            act = torch.nn.functional.silu(workspace13[e, :n].to(torch.float32))
            workspace2[e, :n] = act.to(torch.bfloat16)
            mid = workspace2[e, :n].to(torch.float32)
            output[e, :n] = (mid @ w2[e].to(torch.float32).T).to(torch.bfloat16)


def _make_moe_config(
    *,
    num_experts: int = 8,
    top_k: int = 4,
    hidden: int = 4096,
    inter: int = 32,
    max_num_tokens: int = 16,
    ep_size: int = 1,
    enable_eplb: bool = False,
) -> FusedMoEConfig:
    pconf = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=ep_size,
        dp_rank=0,
        ep_size=ep_size,
        ep_rank=0,
        sp_size=1,
        use_ep=True,
        all2all_backend="flashinfer_rdma",
        enable_eplb=enable_eplb,
    )
    return FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=top_k,
        hidden_dim=hidden,
        intermediate_size=inter,
        num_local_experts=num_experts // ep_size,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.DeepSeekV3,
        in_dtype=torch.bfloat16,
        max_num_tokens=max_num_tokens,
        moe_parallel_config=pconf,
        moe_backend="humming",
    )


@pytest.mark.parametrize("num_chunks", [1, 2, 3, 4])
@pytest.mark.parametrize("combine_reduction", ["fp32", "bf16_local_partial_planned"])
@pytest.mark.parametrize("use_eplb", [False, True])
def test_chunk_pipeline_bit_exact_across_num_chunks(
    num_chunks: int,
    combine_reduction: str,
    use_eplb: bool,
):
    """Verify bit-exact equivalence between cross-chunk pipeline and serial
    chunking across num_chunks = 1, 2, 3, 4 (including non-divisible token
    counts, -1 padding slots, EPLB mapping, and single shared_experts call)."""
    torch.manual_seed(100 + num_chunks)
    chunk_cap = 4
    # Deliberately make the last chunk partial when num_chunks > 1.
    num_tokens = chunk_cap if num_chunks == 1 else (num_chunks - 1) * chunk_cap + 2
    top_k = 4
    hidden = 4096
    inter = 32
    num_experts = 8

    a1 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16) * 0.2
    w1 = torch.randn((num_experts, inter, hidden), dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16) * 0.05
    topk_ids = torch.stack(
        [torch.randperm(num_experts)[:top_k] for _ in range(num_tokens)]
    ).to(torch.int32)
    # Mark final token as padding (-1).
    topk_ids[-1, :] = -1
    topk_weights = torch.softmax(torch.randn((num_tokens, top_k)), dim=-1)
    g2p = torch.randperm(num_experts, dtype=torch.int32) if use_eplb else None

    moe_cfg = _make_moe_config(
        num_experts=num_experts,
        top_k=top_k,
        hidden=hidden,
        inter=inter,
        max_num_tokens=chunk_cap,
        enable_eplb=use_eplb,
    )

    # 1. Serial baseline
    serial_buf = _SimRdmaMoeAlltoAll(
        capacity=chunk_cap,
        hidden=hidden,
        num_experts=num_experts,
        combine_reduction=combine_reduction,
    )
    serial_pf = FlashInferRdmaPrepareAndFinalize(
        buffers=serial_buf,
        max_tokens_per_rank=chunk_cap,
        num_dispatchers=1,
        global_to_physical=g2p,
    )
    serial_experts = _TrackingBatchedExperts(
        moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, chunk_cap, 1
    )
    serial_kernel = mk.FusedMoEKernel(serial_pf, serial_experts)
    out_serial = serial_kernel.apply(
        a1,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=num_experts,
        expert_map=None,
        apply_router_weight_on_input=False,
    )
    assert isinstance(out_serial, torch.Tensor)

    # 2. Cross-chunk double-buffer pipeline
    buf0 = _SimRdmaMoeAlltoAll(
        capacity=chunk_cap,
        hidden=hidden,
        num_experts=num_experts,
        combine_reduction=combine_reduction,
    )
    buf1 = _SimRdmaMoeAlltoAll(
        capacity=chunk_cap,
        hidden=hidden,
        num_experts=num_experts,
        combine_reduction=combine_reduction,
    )
    pipe_pf = FlashInferRdmaPrepareAndFinalize(
        buffers=(buf0, buf1),
        max_tokens_per_rank=chunk_cap,
        num_dispatchers=1,
        global_to_physical=g2p,
        chunk_pipeline=True,
    )
    assert pipe_pf.supports_chunk_pipeline() is True
    assert pipe_pf.prefers_multi_stream_shared_experts() is False

    pipe_experts = _TrackingBatchedExperts(
        moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, chunk_cap, 1
    )
    pipe_kernel = mk.FusedMoEKernel(pipe_pf, pipe_experts)

    shared_calls: list[tuple[int, SharedExpertsOrder]] = []

    class _FakeSharedExperts:
        def uses_mk_internal_overlap(self, x: torch.Tensor) -> bool:
            return True

        def __call__(self, x: torch.Tensor, order: SharedExpertsOrder) -> None:
            shared_calls.append((x.shape[0], order))

    with mock.patch.object(
        pipe_pf, "run_chunk_pipeline", wraps=pipe_pf.run_chunk_pipeline
    ) as spy_pipe:
        out_pipe = pipe_kernel.apply(
            a1,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=num_experts,
            expert_map=None,
            apply_router_weight_on_input=False,
            shared_experts=_FakeSharedExperts(),  # type: ignore[arg-type]
            shared_experts_input=a1,
        )
        if num_chunks == 1:
            assert spy_pipe.call_count == 0
            assert len(buf0.dispatch_calls) == 1
            assert len(buf1.dispatch_calls) == 0
        else:
            assert spy_pipe.call_count == 1
            expected_even = (num_chunks + 1) // 2
            expected_odd = num_chunks // 2
            assert len(buf0.dispatch_calls) == expected_even
            assert len(buf1.dispatch_calls) == expected_odd
            assert len(buf0.combine_calls) == expected_even
            assert len(buf1.combine_calls) == expected_odd
            assert all(c["return_recv_hook"] is False for c in buf0.dispatch_calls)
            assert all(c["return_recv_hook"] is False for c in buf1.dispatch_calls)
            assert all(c["return_recv_hook"] is False for c in buf0.combine_calls)
            assert all(c["return_recv_hook"] is False for c in buf1.combine_calls)

    assert isinstance(out_pipe, torch.Tensor)
    # Bit-exact numerical match against serial chunking.
    assert torch.equal(out_pipe, out_serial)
    assert torch.all(out_pipe[-1] == 0)
    # Shared experts runs exactly once on full batch.
    assert shared_calls == [(num_tokens, SharedExpertsOrder.MK_INTERNAL_OVERLAPPED)]


def test_chunk_pipeline_dp_imbalanced_zero_token_trailing_chunks():
    """Verify DP lockstep when peer DP ranks require more chunks than local
    tokens (trailing 0-token chunks still participate in dispatch/combine)."""
    torch.manual_seed(2026)
    chunk_cap = 4
    num_local_tokens = 6  # local needs 2 chunks; DP peer has 14 -> 4 chunks
    top_k = 2
    hidden = 4096
    inter = 32
    num_experts = 8

    a1 = torch.randn((num_local_tokens, hidden), dtype=torch.bfloat16) * 0.2
    w1 = torch.randn((num_experts, inter, hidden), dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16) * 0.05
    topk_ids = torch.stack(
        [torch.randperm(num_experts)[:top_k] for _ in range(num_local_tokens)]
    ).to(torch.int32)
    topk_weights = torch.softmax(torch.randn((num_local_tokens, top_k)), dim=-1)
    moe_cfg = _make_moe_config(
        num_experts=num_experts,
        top_k=top_k,
        hidden=hidden,
        inter=inter,
        max_num_tokens=chunk_cap,
    )

    serial_buf = _SimRdmaMoeAlltoAll(
        capacity=chunk_cap, hidden=hidden, num_experts=num_experts
    )
    serial_kernel = mk.FusedMoEKernel(
        FlashInferRdmaPrepareAndFinalize(
            buffers=serial_buf, max_tokens_per_rank=chunk_cap, num_dispatchers=1
        ),
        _TrackingBatchedExperts(moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, chunk_cap, 1),
    )

    buf0 = _SimRdmaMoeAlltoAll(
        capacity=chunk_cap, hidden=hidden, num_experts=num_experts
    )
    buf1 = _SimRdmaMoeAlltoAll(
        capacity=chunk_cap, hidden=hidden, num_experts=num_experts
    )
    pipe_kernel = mk.FusedMoEKernel(
        FlashInferRdmaPrepareAndFinalize(
            buffers=(buf0, buf1),
            max_tokens_per_rank=chunk_cap,
            num_dispatchers=1,
            chunk_pipeline=True,
        ),
        _TrackingBatchedExperts(moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, chunk_cap, 1),
    )

    ctx = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        dp_metadata=DPMetadata(
            num_tokens_across_dp_cpu=torch.tensor([14, 6], dtype=torch.int32)
        ),
    )
    with override_forward_context(ctx):
        out_serial = serial_kernel.apply(
            a1,
            w1,
            w2,
            topk_weights,
            topk_ids,
            MoEActivation.SILU,
            num_experts,
            None,
            False,
        )
        out_pipe = pipe_kernel.apply(
            a1,
            w1,
            w2,
            topk_weights,
            topk_ids,
            MoEActivation.SILU,
            num_experts,
            None,
            False,
        )

    assert isinstance(out_serial, torch.Tensor) and isinstance(out_pipe, torch.Tensor)
    assert torch.equal(out_pipe, out_serial)
    # Chunk token counts: c0=4 (buf0), c1=2 (buf1), c2=0 (buf0), c3=0 (buf1)
    assert [c["num_tokens"] for c in buf0.dispatch_calls] == [4, 0]
    assert [c["num_tokens"] for c in buf1.dispatch_calls] == [2, 0]


def test_chunk_pipeline_zero_tensor_alias_corruption_with_deferred_combine():
    """Verify zero tensor aliasing across adjacent chunks: while C(c) still
    holds an unread live reference to expert_out[c%2], MoE(c+1) poisons its
    ws13, ws2, and writes expert_out[(c+1)%2] without corrupting C(c)."""
    torch.manual_seed(77)
    chunk_cap = 4
    num_chunks = 4
    num_tokens = chunk_cap * num_chunks
    top_k = 4
    hidden = 4096
    inter = 32
    num_experts = 8

    a1 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16) * 0.25
    w1 = torch.randn((num_experts, inter, hidden), dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16) * 0.05
    topk_ids = torch.stack(
        [torch.randperm(num_experts)[:top_k] for _ in range(num_tokens)]
    ).to(torch.int32)
    topk_weights = torch.softmax(torch.randn((num_tokens, top_k)), dim=-1)
    moe_cfg = _make_moe_config(
        num_experts=num_experts,
        top_k=top_k,
        hidden=hidden,
        inter=inter,
        max_num_tokens=chunk_cap,
    )

    serial_buf = _SimRdmaMoeAlltoAll(
        capacity=chunk_cap, hidden=hidden, num_experts=num_experts
    )
    serial_kernel = mk.FusedMoEKernel(
        FlashInferRdmaPrepareAndFinalize(
            buffers=serial_buf, max_tokens_per_rank=chunk_cap, num_dispatchers=1
        ),
        _TrackingBatchedExperts(moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, chunk_cap, 1),
    )
    out_serial = serial_kernel.apply(
        a1,
        w1,
        w2,
        topk_weights,
        topk_ids,
        MoEActivation.SILU,
        num_experts,
        None,
        False,
    )
    assert isinstance(out_serial, torch.Tensor)

    buf0 = _SimRdmaMoeAlltoAll(
        capacity=chunk_cap,
        hidden=hidden,
        num_experts=num_experts,
        defer_combine=True,
    )
    buf1 = _SimRdmaMoeAlltoAll(
        capacity=chunk_cap,
        hidden=hidden,
        num_experts=num_experts,
        defer_combine=True,
    )
    pipe_pf = FlashInferRdmaPrepareAndFinalize(
        buffers=(buf0, buf1),
        max_tokens_per_rank=chunk_cap,
        num_dispatchers=1,
        chunk_pipeline=True,
    )
    pipe_experts = _TrackingBatchedExperts(
        moe_cfg,
        FUSED_MOE_UNQUANTIZED_CONFIG,
        chunk_cap,
        1,
        poison_workspaces=True,
    )
    pipe_kernel = mk.FusedMoEKernel(pipe_pf, pipe_experts)
    out_pipe = pipe_kernel.apply(
        a1,
        w1,
        w2,
        topk_weights,
        topk_ids,
        MoEActivation.SILU,
        num_experts,
        None,
        False,
    )
    # Flush final two deferred combines (simulating wait_event(ev_c[-1])).
    buf0.flush_pending_combine()
    buf1.flush_pending_combine()

    assert isinstance(out_pipe, torch.Tensor)
    assert torch.equal(out_pipe, out_serial)

    # Check strict address-range disjointness between every adjacent chunk pair.
    assert len(pipe_experts.apply_records) == num_chunks
    for c in range(num_chunks - 1):
        rec_c = pipe_experts.apply_records[c]
        rec_next = pipe_experts.apply_records[c + 1]
        # C(c) reads out_range[c] concurrently with MoE(c+1) writing ws13/ws2/out.
        assert not _ranges_overlap(rec_c["out_range"], rec_next["ws13_range"])
        assert not _ranges_overlap(rec_c["out_range"], rec_next["ws2_range"])
        assert not _ranges_overlap(rec_c["out_range"], rec_next["out_range"])
        # D(c+1) writes in_range[c+1] concurrently with MoE(c) reading in_range[c].
        assert not _ranges_overlap(rec_c["in_range"], rec_next["in_range"])
        assert not _ranges_overlap(rec_c["out_range"], rec_next["in_range"])

    # Verify 2-slot memory efficiency: even chunks reuse slot 0, odd chunks slot 1,
    # and workspace2 is shared across chunks on compute_stream.
    assert (
        pipe_experts.apply_records[0]["out_ptr"]
        == pipe_experts.apply_records[2]["out_ptr"]
    )
    assert (
        pipe_experts.apply_records[1]["out_ptr"]
        == pipe_experts.apply_records[3]["out_ptr"]
    )
    assert (
        pipe_experts.apply_records[0]["out_ptr"]
        != pipe_experts.apply_records[1]["out_ptr"]
    )
    ws2_ptrs = {r["ws2_ptr"] for r in pipe_experts.apply_records}
    assert len(ws2_ptrs) == 1


@pytest.mark.parametrize("num_chunks", [2, 3, 4])
def test_chunk_pipeline_cuda_stream_and_event_ordering(monkeypatch, num_chunks: int):
    """Verify exact CUDA stream assignment and double-buffer event causality,
    including ev_c[c-1] before D(c+1) and ev_c[c-2] before MoE(c), with zero
    record_stream() calls."""
    timeline: list[tuple[str, ...]] = []
    active_stream: list[str] = ["compute"]

    class _FakeStream:
        def __init__(self, name: str):
            self.name = name

        def wait_event(self, event: Any) -> None:
            timeline.append(("wait", self.name, event.tag))

    class _FakeEvent:
        _counter = 0

        def __init__(self, enable_timing: bool = False):
            self.enable_timing = enable_timing
            self.idx = _FakeEvent._counter
            _FakeEvent._counter += 1
            self.tag = f"ev_{self.idx}"

        def record(self, stream: Any) -> None:
            timeline.append(("record", stream.name, self.tag))

    compute_stream = _FakeStream("compute")
    comm_stream = _FakeStream("comm")

    @contextlib.contextmanager
    def _fake_cuda_stream(s: _FakeStream):
        prev = active_stream[0]
        active_stream[0] = s.name
        try:
            yield
        finally:
            active_stream[0] = prev

    torch.manual_seed(11 + num_chunks)
    chunk_cap = 4
    num_tokens = chunk_cap * num_chunks
    top_k = 2
    hidden = 4096
    inter = 32
    num_experts = 8

    a1 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16) * 0.2
    w1 = torch.randn((num_experts, inter, hidden), dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16) * 0.05
    topk_ids = torch.stack(
        [torch.randperm(num_experts)[:top_k] for _ in range(num_tokens)]
    ).to(torch.int32)
    topk_weights = torch.softmax(torch.randn((num_tokens, top_k)), dim=-1)
    moe_cfg = _make_moe_config(
        num_experts=num_experts,
        top_k=top_k,
        hidden=hidden,
        inter=inter,
        max_num_tokens=chunk_cap,
    )

    buf0 = _SimRdmaMoeAlltoAll(
        capacity=chunk_cap,
        hidden=hidden,
        num_experts=num_experts,
        timeline=timeline,
        slot_name="slot0",
        active_stream_getter=lambda: active_stream[0],
    )
    buf1 = _SimRdmaMoeAlltoAll(
        capacity=chunk_cap,
        hidden=hidden,
        num_experts=num_experts,
        timeline=timeline,
        slot_name="slot1",
        active_stream_getter=lambda: active_stream[0],
    )
    # On a CUDA host the constructor creates the pipeline events; fake them
    # there too, so they record on the fake streams.
    with mock.patch("torch.cuda.Event", _FakeEvent):
        pf = FlashInferRdmaPrepareAndFinalize(
            buffers=(buf0, buf1),
            max_tokens_per_rank=chunk_cap,
            num_dispatchers=1,
            chunk_pipeline=True,
            pipeline_comm_stream=comm_stream,  # type: ignore[arg-type]
        )
    experts = _TrackingBatchedExperts(
        moe_cfg,
        FUSED_MOE_UNQUANTIZED_CONFIG,
        chunk_cap,
        1,
        timeline=timeline,
        active_stream_getter=lambda: active_stream[0],
    )
    kernel = mk.FusedMoEKernel(pf, experts)

    def _forbid_record_stream(self: torch.Tensor, stream: Any) -> None:
        raise AssertionError("record_stream must not be called with persistent out=")

    monkeypatch.setattr(torch.Tensor, "record_stream", _forbid_record_stream)

    class _FakeShared:
        def __call__(self, inp: Any, order: SharedExpertsOrder) -> None:
            timeline.append(("shared", active_stream[0], order.name))

    with (
        mock.patch.object(pf, "_use_pipeline_cuda_streams", return_value=True),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma."
            "current_stream",
            return_value=compute_stream,
        ),
        mock.patch("torch.cuda.stream", side_effect=_fake_cuda_stream),
        mock.patch("torch.cuda.Event", _FakeEvent),
    ):
        kernel.apply(
            a1,
            w1,
            w2,
            topk_weights,
            topk_ids,
            MoEActivation.SILU,
            num_experts,
            None,
            False,
            shared_experts=_FakeShared(),  # type: ignore[arg-type]
            shared_experts_input=a1,
        )

    assert pf._ev_prep_done is not None
    ev_prep = pf._ev_prep_done.tag  # type: ignore[attr-defined]
    ev_d = [e.tag for e in pf._ev_chunk_d[:num_chunks]]  # type: ignore[attr-defined]
    ev_moe = [e.tag for e in pf._ev_chunk_moe[:num_chunks]]  # type: ignore[attr-defined]
    ev_c = [e.tag for e in pf._ev_chunk_c[:num_chunks]]  # type: ignore[attr-defined]

    def _idx(entry: tuple[str, ...], start: int = 0) -> int:
        return timeline.index(entry, start)

    # 1. Prep -> D(0) on comm_stream -> shared_experts on compute_stream
    i_rec_prep = _idx(("record", "compute", ev_prep))
    i_wait_prep = _idx(("wait", "comm", ev_prep), i_rec_prep)
    i_d0 = _idx(("dispatch", "comm", "slot0", str(chunk_cap)), i_wait_prep)
    i_rec_d0 = _idx(("record", "comm", ev_d[0]), i_d0)
    i_shared = _idx(("shared", "compute", "MK_INTERNAL_OVERLAPPED"), i_rec_d0)

    # 2. Verify every chunk c's exact double-buffer barrier ordering.
    dispatch_indices: list[int] = [i_d0]
    moe_indices: list[int] = []
    combine_indices: list[int] = []
    cursor = i_shared

    for c in range(num_chunks):
        slot_name = f"slot{c % 2}"
        if c + 1 < num_chunks:
            next_slot_name = f"slot{(c + 1) % 2}"
            if c >= 1:
                # Double-buffer slot reuse: D(c+1) MUST wait for ev_c[c-1]!
                i_wait_prev_c = _idx(("wait", "comm", ev_c[c - 1]), cursor)
                cursor = i_wait_prev_c
            i_dn = _idx(("dispatch", "comm", next_slot_name, str(chunk_cap)), cursor)
            i_rec_dn = _idx(("record", "comm", ev_d[c + 1]), i_dn)
            dispatch_indices.append(i_dn)
            cursor = i_rec_dn

        if c >= 2:
            # Workspace/expert_out reuse: MoE(c) MUST wait for ev_c[c-2]!
            i_wait_c_m2 = _idx(("wait", "compute", ev_c[c - 2]), cursor)
            cursor = i_wait_c_m2

        i_wait_dc = _idx(("wait", "compute", ev_d[c]), cursor)
        i_moe = _idx(("moe", "compute", str(chunk_cap)), i_wait_dc)
        i_rec_moe = _idx(("record", "compute", ev_moe[c]), i_moe)
        i_wait_moe = _idx(("wait", "comm", ev_moe[c]), i_rec_moe)
        i_comb = _idx(("combine", "comm", slot_name, str(chunk_cap)), i_wait_moe)
        i_rec_c = _idx(("record", "comm", ev_c[c]), i_comb)
        moe_indices.append(i_moe)
        combine_indices.append(i_comb)
        cursor = i_rec_c

    # 3. Final join on compute_stream waiting for ev_c[num_chunks - 1].
    i_final_wait = _idx(("wait", "compute", ev_c[num_chunks - 1]), cursor)
    assert i_final_wait == len(timeline) - 1
    # Confirm D(c+1) is always enqueued BEFORE MoE(c) so they overlap on GPU.
    for c in range(num_chunks - 1):
        assert dispatch_indices[c + 1] < moe_indices[c]
    # Confirm C(c) is always enqueued BEFORE D(c+2) so slot reuse is strictly ordered.
    for c in range(num_chunks - 2):
        assert combine_indices[c] < dispatch_indices[c + 2]


@pytest.mark.parametrize("codec", ["bf16", "raw_mxfp8"])
def test_chunk_pipeline_shared_dispatch_out_cache_across_20_layers(
    monkeypatch, codec: str
):
    """Across 20 MoE layers sharing the manager's pipeline_dispatch_out_cache,
    persistent dispatch_out tensors are allocated ONCE (2 buffers total)."""

    @dataclass(frozen=True)
    class _Layout:
        data_bytes: int
        scale_bytes: int

    def _fake_a2a_init(self: Any, cpu_group: Any, tcp_store_group: Any = None) -> None:
        self.cpu_group = cpu_group
        self.world_size = 1

    with (
        mock.patch(
            "vllm.distributed.device_communicators.all2all."
            "has_flashinfer_rdma_moe_alltoall",
            return_value=True,
        ),
        mock.patch(
            "vllm.distributed.device_communicators.base_device_communicator."
            "All2AllManagerBase.__init__",
            _fake_a2a_init,
        ),
    ):
        mgr = FlashInferRdmaAll2AllManager(mock.MagicMock())

    chunk_cap = 4
    hidden = 4096
    num_experts = 8
    layout = (
        _Layout(data_bytes=hidden, scale_bytes=hidden // 32)
        if codec == "raw_mxfp8"
        else None
    )
    dtype_str = "raw" if codec == "raw_mxfp8" else "bf16"
    buf0 = _SimRdmaMoeAlltoAll(
        capacity=chunk_cap,
        hidden=hidden,
        num_experts=num_experts,
        dispatch_dtype=dtype_str,
        dispatch_layout=layout,
    )
    buf1 = _SimRdmaMoeAlltoAll(
        capacity=chunk_cap,
        hidden=hidden,
        num_experts=num_experts,
        dispatch_dtype=dtype_str,
        dispatch_layout=layout,
    )
    shared_cache = mgr.get_pipeline_dispatch_out_cache()

    real_empty = torch.empty
    data_alloc_count = 0

    def _counting_empty(shape: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal data_alloc_count
        if tuple(shape) == (num_experts, chunk_cap, hidden):
            data_alloc_count += 1
        return real_empty(shape, *args, **kwargs)

    monkeypatch.setattr(torch, "empty", _counting_empty)

    layers = [
        FlashInferRdmaPrepareAndFinalize(
            buffers=(buf0, buf1),
            max_tokens_per_rank=chunk_cap,
            num_dispatchers=1,
            chunk_pipeline=True,
            pipeline_dispatch_out_cache=shared_cache,
        )
        for _ in range(20)
    ]

    # Exactly 1 pair (2 buffers) allocated on layer 0; layers 1..19 hit cache.
    assert len(shared_cache) == 2
    assert data_alloc_count == 2
    for layer in layers[1:]:
        assert layer._pipeline_dispatch_out_cache is shared_cache

    # For bf16, also run forward through layer 0 and layer 19 and confirm zero
    # new dispatch_out allocations and identical buffer pointers.
    if codec == "bf16":
        moe_cfg = _make_moe_config(
            num_experts=num_experts,
            top_k=2,
            hidden=hidden,
            inter=32,
            max_num_tokens=chunk_cap,
        )
        experts = _TrackingBatchedExperts(
            moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, chunk_cap, 1
        )
        a1 = torch.randn((chunk_cap * 2, hidden), dtype=torch.bfloat16)
        w1 = torch.randn((num_experts, 32, hidden), dtype=torch.bfloat16) * 0.05
        w2 = torch.randn((num_experts, hidden, 32), dtype=torch.bfloat16) * 0.05
        topk_ids = torch.zeros((chunk_cap * 2, 2), dtype=torch.int32)
        topk_ids[:, 1] = 1
        topk_weights = torch.full((chunk_cap * 2, 2), 0.5, dtype=torch.float32)

        mk.FusedMoEKernel(layers[0], experts).apply(
            a1,
            w1,
            w2,
            topk_weights,
            topk_ids,
            MoEActivation.SILU,
            num_experts,
            None,
            False,
        )
        mk.FusedMoEKernel(layers[19], experts).apply(
            a1,
            w1,
            w2,
            topk_weights,
            topk_ids,
            MoEActivation.SILU,
            num_experts,
            None,
            False,
        )
        assert data_alloc_count == 2
        assert len(shared_cache) == 2
        assert buf0.dispatch_calls[0]["out_ptrs"] == buf0.dispatch_calls[1]["out_ptrs"]
        assert buf1.dispatch_calls[0]["out_ptrs"] == buf1.dispatch_calls[1]["out_ptrs"]

    mgr.destroy()
    assert len(mgr.get_pipeline_dispatch_out_cache()) == 0


@pytest.mark.parametrize("dispatch_dtype", ["bf16", "fp8", "nvfp4", "raw"])
def test_dbo_green_ctx_zero_preallocates_and_reuses_dispatch_out(
    monkeypatch, dispatch_dtype: str
):
    """Verify VLLM_DBO_GREEN_CTX=0 DBO eagerly pre-allocates persistent
    dispatch_out buffers in __init__ (shared across layers) and passes out=
    during _prepare instead of allocating after KV cache profiling."""

    @dataclass(frozen=True)
    class _Layout:
        data_bytes: int
        scale_bytes: int

    monkeypatch.setenv("VLLM_DBO_GREEN_CTX", "0")
    hidden = 4096
    chunk_cap = 4
    num_experts = 8
    layout = (
        _Layout(data_bytes=hidden, scale_bytes=hidden // 32)
        if dispatch_dtype == "raw"
        else None
    )
    shared_cache: dict[tuple[Any, ...], tuple[torch.Tensor, ...]] = {}
    buf0 = _SimRdmaMoeAlltoAll(
        capacity=chunk_cap,
        hidden=hidden,
        num_experts=num_experts,
        dispatch_dtype=dispatch_dtype,
        communication_dtype="nvfp4" if dispatch_dtype == "nvfp4" else "bf16",
        dispatch_layout=layout,
    )
    buf1 = _SimRdmaMoeAlltoAll(
        capacity=chunk_cap,
        hidden=hidden,
        num_experts=num_experts,
        dispatch_dtype=dispatch_dtype,
        communication_dtype="nvfp4" if dispatch_dtype == "nvfp4" else "bf16",
        dispatch_layout=layout,
    )

    layers = [
        FlashInferRdmaPrepareAndFinalize(
            buffers=(buf0, buf1),
            max_tokens_per_rank=chunk_cap,
            num_dispatchers=1,
            pipeline_dispatch_out_cache=shared_cache,
        )
        for _ in range(20)
    ]
    # Both DBO buffers pre-allocated even with VLLM_DBO_GREEN_CTX=0, shared
    # across all 20 layers (only 2 cache entries total).
    assert len(shared_cache) == 2
    expected_ptrs = {
        id(buf): tuple(t.data_ptr() for t in outs)
        for (buf_id, *_), outs in shared_cache.items()
        for buf in (buf0, buf1)
        if id(buf) == buf_id
    }
    assert set(expected_ptrs.keys()) == {id(buf0), id(buf1)}

    # Runtime _prepare under DBO with GREEN_CTX=0 must hit the exact
    # pre-allocated persistent out= buffers (zero new cache entries).
    a1 = torch.randn((chunk_cap, hidden), dtype=torch.bfloat16)
    topk_ids = torch.zeros((chunk_cap, 2), dtype=torch.int32)
    topk_ids[:, 1] = 1
    topk_weights = torch.full((chunk_cap, 2), 0.5, dtype=torch.float32)

    for ubatch_id, buf in ((0, buf0), (1, buf1)):
        with (
            mock.patch(
                "vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma."
                "dbo_enabled",
                return_value=True,
            ),
            mock.patch(
                "vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma."
                "dbo_current_ubatch_id",
                return_value=ubatch_id,
            ),
            mock.patch(
                "vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma."
                "dbo_green_ctx_streams",
                return_value=None,
            ),
        ):
            ret = layers[0].prepare_async(
                a1,
                topk_weights,
                topk_ids,
                num_experts,
                None,
                False,
                FUSED_MOE_UNQUANTIZED_CONFIG,
                defer_input_quant=True,
            )
            if isinstance(ret, tuple):
                hook, receiver = ret
                hook()
                receiver()
            else:
                ret()

        assert len(buf.dispatch_calls) == 1
        assert buf.dispatch_calls[0]["out_ptrs"] == expected_ptrs[id(buf)]

    # Zero new cache entries created at runtime across all codecs (including nvfp4/raw).
    assert len(shared_cache) == 2


def test_all2all_utils_chunk_pipeline_wiring_sm_clamping_and_no_green_ctx(monkeypatch):
    """Verify all2all_utils wiring for VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE=1:
    slot 0/1 buffers, high-priority comm_stream(priority=-1), shared dispatch_out
    cache, legacy SM clamping (ceil(E/sms) < 15), zero static GreenCtx creation,
    and safe fallback when DBO or expert_pipeline is active."""

    @dataclass(frozen=True)
    class _FullFakeConfig:
        communication_dtype: str = "nvfp4"
        communication_mode: str = "auto"
        traffic_class: int | None = None
        dispatch_mode: str | None = None
        combine_mode: str | None = None
        dispatch_num_sms: int | None = None
        combine_num_sms: int | None = None
        combine_reduction: str = "fp32"
        dispatch_dtype: str | None = None

    class _FakeAlltoAll:
        def __init__(self, **kw: Any):
            self.kw = kw

        def combine(
            self, x: Any, handle: Any, *, accumulate: bool = False, **kw: Any
        ) -> Any:
            return None

    fake_comm = mock.MagicMock()
    fake_comm.RdmaMoeAlltoAll = _FakeAlltoAll
    fake_comm.RdmaMoeAlltoAllConfig = _FullFakeConfig

    moe_cfg = _make_moe_config(
        num_experts=384,
        top_k=8,
        hidden=5120,
        inter=2304,
        max_num_tokens=12288,
        ep_size=4,
    )

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS", "3072")
    monkeypatch.setenv("VLLM_DBO_GREEN_CTX", "1")
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_COMM_SMS", raising=False)
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", raising=False)
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_COMM_MODE", raising=False)
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS", raising=False)
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_COMBINE_NUM_SMS", raising=False)

    fake_vllm_cfg = mock.MagicMock()
    fake_vllm_cfg.parallel_config.use_ubatching = False

    def _fake_a2a_init(self: Any, cpu_group: Any, tcp_store_group: Any = None) -> None:
        self.cpu_group = cpu_group
        self.world_size = 4

    created_streams: list[int] = []

    def _fake_cuda_stream(priority: int = 0) -> Any:
        created_streams.append(priority)
        return mock.MagicMock(priority=priority)

    with (
        mock.patch.dict("sys.modules", {"flashinfer.comm": fake_comm}),
        mock.patch(
            "vllm.distributed.device_communicators.all2all."
            "has_flashinfer_rdma_moe_alltoall",
            return_value=True,
        ),
        mock.patch(
            "vllm.distributed.device_communicators.base_device_communicator."
            "All2AllManagerBase.__init__",
            _fake_a2a_init,
        ),
        mock.patch.object(
            FlashInferRdmaAll2AllManager, "_get_device_num_sms", return_value=188
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.all2all_utils.get_current_vllm_config",
            return_value=fake_vllm_cfg,
        ),
        mock.patch(
            "vllm.utils.cuda_green_ctx.maybe_create_comm_compute_green_ctx",
            side_effect=AssertionError(
                "GreenCtx must NOT be created for chunk_pipeline"
            ),
        ),
        mock.patch("torch.cuda.is_available", return_value=True),
        mock.patch("torch.cuda.Stream", side_effect=_fake_cuda_stream),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma."
            "current_platform.is_cuda",
            return_value=False,
        ),
    ):
        mgr = FlashInferRdmaAll2AllManager(mock.MagicMock())

        # 1. Default COMM_SMS=32 on E=384, auto -> legacy 32 SMs (ceil(384/32)=12 < 15)
        pf = maybe_make_prepare_finalize(
            moe=moe_cfg,
            quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
            all2all_manager=mgr,
        )
        assert isinstance(pf, FlashInferRdmaPrepareAndFinalize)
        assert pf.supports_chunk_pipeline() is True
        assert pf.supports_expert_pipeline() is False
        assert pf._pipeline_dispatch_out_cache is mgr.get_pipeline_dispatch_out_cache()
        assert created_streams == [-1]
        assert pf._pipeline_comm_stream is mgr.get_pipeline_comm_stream(priority=-1)
        buf0, buf1 = pf.buffers
        assert buf0 is not buf1
        assert buf0.kw["num_experts"] == 384
        assert buf1.kw["num_experts"] == 384
        assert buf0.kw["num_max_dispatch_tokens_per_rank"] == 3072
        assert buf0.kw["config"].communication_mode == "legacy"
        assert buf0.kw["config"].dispatch_num_sms == 32
        assert buf0.kw["config"].combine_num_sms == 32
        assert math.ceil(384 / buf0.kw["config"].dispatch_num_sms) < 15

        # 2. COMM_SMS=24 on E=384, legacy -> clamped to 28 (ceil(384/28)=14 < 15)
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_COMM_SMS", "24")
        pf_24_legacy = maybe_make_prepare_finalize(
            moe=moe_cfg,
            quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
            all2all_manager=mgr,
        )
        assert isinstance(pf_24_legacy, FlashInferRdmaPrepareAndFinalize)
        assert pf_24_legacy.buffers[0].kw["config"].dispatch_num_sms == 28
        assert pf_24_legacy.buffers[0].kw["config"].combine_num_sms == 28
        assert math.ceil(384 / 28) == 14 < 15

        # 3. COMM_SMS=24 on E=384, coalesced -> honored at 24 SMs
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMM_MODE", "coalesced")
        pf_24_coal = maybe_make_prepare_finalize(
            moe=moe_cfg,
            quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
            all2all_manager=mgr,
        )
        assert isinstance(pf_24_coal, FlashInferRdmaPrepareAndFinalize)
        assert pf_24_coal.buffers[0].kw["config"].communication_mode == "coalesced"
        assert pf_24_coal.buffers[0].kw["config"].dispatch_num_sms == 24
        assert pf_24_coal.buffers[0].kw["config"].combine_num_sms == 24
        monkeypatch.delenv("VLLM_FLASHINFER_RDMA_COMM_MODE", raising=False)

        # 4. Explicit per-phase overrides supersede CHUNK_PIPELINE_COMM_SMS
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS", "40")
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMBINE_NUM_SMS", "32")
        pf_asym = maybe_make_prepare_finalize(
            moe=moe_cfg,
            quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
            all2all_manager=mgr,
        )
        assert isinstance(pf_asym, FlashInferRdmaPrepareAndFinalize)
        assert pf_asym.buffers[0].kw["config"].dispatch_num_sms == 40
        assert pf_asym.buffers[0].kw["config"].combine_num_sms == 32
        monkeypatch.delenv("VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS", raising=False)
        monkeypatch.delenv("VLLM_FLASHINFER_RDMA_COMBINE_NUM_SMS", raising=False)

        # 5. Incompatible with DBO -> disables chunk_pipeline and falls back to DBO
        monkeypatch.setenv("VLLM_DBO_GREEN_CTX", "0")
        fake_vllm_cfg.parallel_config.use_ubatching = True
        pf_dbo = maybe_make_prepare_finalize(
            moe=moe_cfg,
            quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
            all2all_manager=mgr,
        )
        assert isinstance(pf_dbo, FlashInferRdmaPrepareAndFinalize)
        assert pf_dbo.supports_chunk_pipeline() is False

        # 6. Incompatible with expert_pipeline -> keeps expert_pipeline
        fake_vllm_cfg.parallel_config.use_ubatching = False
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", "1")
        pf_ep = maybe_make_prepare_finalize(
            moe=moe_cfg,
            quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
            all2all_manager=mgr,
        )
        assert isinstance(pf_ep, FlashInferRdmaPrepareAndFinalize)
        assert pf_ep.supports_expert_pipeline() is True
        assert pf_ep.supports_chunk_pipeline() is False


def test_chunk_pipeline_capture_guard_and_fail_closed_configs(monkeypatch):
    """Verify CUDA Graph capture protection and fail-closed validation on all
    illegal configurations."""
    chunk_cap = 4
    hidden = 4096
    num_experts = 8
    buf0 = _SimRdmaMoeAlltoAll(
        capacity=chunk_cap, hidden=hidden, num_experts=num_experts
    )
    buf1 = _SimRdmaMoeAlltoAll(
        capacity=chunk_cap, hidden=hidden, num_experts=num_experts
    )

    # 1. Mutual exclusion & distinct-buffer invariants in __init__
    with pytest.raises(ValueError, match="mutually exclusive"):
        FlashInferRdmaPrepareAndFinalize(
            buffers=(buf0, buf1),
            max_tokens_per_rank=chunk_cap,
            num_dispatchers=1,
            expert_pipeline=True,
            chunk_pipeline=True,
        )
    with pytest.raises(ValueError, match="distinct"):
        FlashInferRdmaPrepareAndFinalize(
            buffers=buf0,
            max_tokens_per_rank=chunk_cap,
            num_dispatchers=1,
            chunk_pipeline=True,
        )
    with pytest.raises(ValueError, match="distinct"):
        FlashInferRdmaPrepareAndFinalize(
            buffers=(buf0, buf0),
            max_tokens_per_rank=chunk_cap,
            num_dispatchers=1,
            chunk_pipeline=True,
        )
    with pytest.raises(ValueError, match="distinct"):
        FlashInferRdmaPrepareAndFinalize(
            buffers=(buf0, buf1, buf0),
            max_tokens_per_rank=chunk_cap,
            num_dispatchers=1,
            chunk_pipeline=True,
        )
    buf2 = _SimRdmaMoeAlltoAll(
        capacity=chunk_cap, hidden=hidden, num_experts=num_experts
    )
    with pytest.raises(ValueError, match="length 2 or 3"):
        FlashInferRdmaPrepareAndFinalize(
            buffers=(buf0, buf1, buf2, buf0),
            max_tokens_per_rank=chunk_cap,
            num_dispatchers=1,
            chunk_pipeline=True,
        )
    with pytest.raises(ValueError, match="length 2"):
        FlashInferRdmaPrepareAndFinalize(
            buffers=(buf0, buf1, buf2),
            max_tokens_per_rank=chunk_cap,
            num_dispatchers=1,
            expert_pipeline=True,
        )

    # 2. Invalid SM env budgets fail-closed in all2all_utils
    moe_cfg_ep = _make_moe_config(
        num_experts=num_experts,
        top_k=2,
        hidden=hidden,
        inter=32,
        max_num_tokens=chunk_cap * 2,
        ep_size=4,
    )
    moe_cfg = _make_moe_config(
        num_experts=num_experts,
        top_k=2,
        hidden=hidden,
        inter=32,
        max_num_tokens=chunk_cap * 2,
    )
    fake_vllm_cfg = mock.MagicMock()
    fake_vllm_cfg.parallel_config.use_ubatching = False
    fake_mgr = mock.MagicMock()
    fake_mgr.world_size = 4

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE", "1")
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", raising=False)
    for bad_sms in ("0", "-4"):
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_COMM_SMS", bad_sms)
        with (
            mock.patch(
                "vllm.model_executor.layers.fused_moe.all2all_utils."
                "get_current_vllm_config",
                return_value=fake_vllm_cfg,
            ),
            pytest.raises(
                ValueError, match="VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_COMM_SMS"
            ),
        ):
            maybe_make_prepare_finalize(
                moe=moe_cfg_ep,
                quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
                all2all_manager=fake_mgr,
            )

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_COMM_SMS", "32")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS", "0")
    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.all2all_utils."
            "get_current_vllm_config",
            return_value=fake_vllm_cfg,
        ),
        pytest.raises(ValueError, match="SM budgets must be > 0"),
    ):
        maybe_make_prepare_finalize(
            moe=moe_cfg_ep,
            quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
            all2all_manager=fake_mgr,
        )
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS", raising=False)

    # 3. Direct run_chunk_pipeline fail-closed checks
    pf_off = FlashInferRdmaPrepareAndFinalize(
        buffers=buf0, max_tokens_per_rank=chunk_cap, num_dispatchers=1
    )
    pf_on = FlashInferRdmaPrepareAndFinalize(
        buffers=(buf0, buf1),
        max_tokens_per_rank=chunk_cap,
        num_dispatchers=1,
        chunk_pipeline=True,
    )
    experts = _TrackingBatchedExperts(
        moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, chunk_cap, 1
    )
    a1 = torch.randn((chunk_cap * 2, hidden), dtype=torch.bfloat16)
    w1 = torch.randn((num_experts, 32, hidden), dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((num_experts, hidden, 32), dtype=torch.bfloat16) * 0.05
    topk_ids = torch.zeros((chunk_cap * 2, 2), dtype=torch.int32)
    topk_weights = torch.full((chunk_cap * 2, 2), 0.5, dtype=torch.float32)
    out = torch.empty_like(a1)

    common_kw: dict[str, Any] = dict(
        output=out,
        a1=a1,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=num_experts,
        local_num_experts=num_experts,
        expert_map=None,
        fused_experts=experts,
        chunk_cap=chunk_cap,
        num_chunks=2,
    )

    with pytest.raises(RuntimeError, match="chunk_pipeline=True"):
        pf_off.run_chunk_pipeline(**common_kw)

    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma."
            "dbo_enabled",
            return_value=True,
        ),
        pytest.raises(RuntimeError, match="DBO"),
    ):
        pf_on.run_chunk_pipeline(**common_kw)

    with pytest.raises(ValueError, match="num_chunks >= 2"):
        pf_on.run_chunk_pipeline(**{**common_kw, "num_chunks": 1})

    with pytest.raises(ValueError, match="chunk_cap"):
        pf_on.run_chunk_pipeline(**{**common_kw, "chunk_cap": chunk_cap + 1})

    with pytest.raises(ValueError, match="bfloat16"):
        pf_on.run_chunk_pipeline(**{**common_kw, "a1": a1.to(torch.float16)})

    with pytest.raises(ValueError, match="Hidden size"):
        pf_on.run_chunk_pipeline(
            **{
                **common_kw,
                "a1": torch.randn((chunk_cap * 2, 1024), dtype=torch.bfloat16),
            }
        )

    with pytest.raises(ValueError, match="exceeds"):
        pf_on.run_chunk_pipeline(
            **{
                **common_kw,
                "a1": torch.randn((chunk_cap * 3, hidden), dtype=torch.bfloat16),
                "num_chunks": 2,
            }
        )

    # 4. CUDA Graph capture guard: _use_pipeline_cuda_streams returns False
    #    under capture, and modular_kernel falls back to serial chunking.
    pf_cap = FlashInferRdmaPrepareAndFinalize(
        buffers=(buf0, buf1),
        max_tokens_per_rank=chunk_cap,
        num_dispatchers=1,
        chunk_pipeline=True,
        pipeline_comm_stream=mock.MagicMock(),
    )
    fake_cuda_tensor = mock.MagicMock(is_cuda=True)
    with mock.patch("torch.cuda.is_current_stream_capturing", return_value=True):
        assert pf_cap._use_pipeline_cuda_streams(fake_cuda_tensor) is False
    with mock.patch("torch.cuda.is_current_stream_capturing", return_value=False):
        assert pf_cap._use_pipeline_cuda_streams(fake_cuda_tensor) is True

    # Under capture in modular_kernel, run_chunk_pipeline is bypassed cleanly.
    kernel = mk.FusedMoEKernel(pf_on, experts)
    with (
        mock.patch.object(
            pf_on,
            "run_chunk_pipeline",
            side_effect=AssertionError("must bypass during capture"),
        ),
        mock.patch("torch.cuda.is_current_stream_capturing", return_value=True),
        mock.patch.object(
            torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.modular_kernel.current_platform."
            "is_cpu",
            return_value=True,
        ),
    ):
        # Need distinct topk_ids per row so _SimRdmaMoeAlltoAll accepts them.
        valid_ids = torch.zeros((chunk_cap * 2, 2), dtype=torch.int32)
        valid_ids[:, 1] = 1
        out_cap = kernel.apply(
            a1,
            w1,
            w2,
            topk_weights,
            valid_ids,
            MoEActivation.SILU,
            num_experts,
            None,
            False,
        )
        assert isinstance(out_cap, torch.Tensor)


@pytest.mark.parametrize("num_chunks", [2, 3, 4, 6])
def test_chunk_pipeline_3slot_full_duplex_bit_exact_and_hazard_free(num_chunks: int):
    """3-slot full-duplex chunk pipeline must match monolithic MoE bit-for-bit,
    rotate across all 3 RDMA buffers cleanly with deferred combines, and keep
    only 2 workspace slots."""
    torch.manual_seed(17 + num_chunks)
    chunk_cap = 4
    num_tokens = chunk_cap * num_chunks - 1
    hidden = 4096
    inter = 32
    num_experts = 8
    top_k = 2

    a1 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16) * 0.2
    w1 = torch.randn((num_experts, inter, hidden), dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16) * 0.05
    topk_ids = torch.stack(
        [
            torch.arange(num_tokens, dtype=torch.int32) % num_experts,
            (torch.arange(num_tokens, dtype=torch.int32) + 3) % num_experts,
        ],
        dim=-1,
    )
    topk_weights = torch.softmax(torch.randn((num_tokens, top_k)), dim=-1)

    moe_cfg = _make_moe_config(
        num_experts=num_experts,
        top_k=top_k,
        hidden=hidden,
        inter=inter,
        max_num_tokens=num_tokens,
    )

    # Reference 2-slot output
    ref_bufs = tuple(
        _SimRdmaMoeAlltoAll(
            capacity=chunk_cap,
            hidden=hidden,
            num_experts=num_experts,
            slot_name=f"r{i}",
        )
        for i in range(2)
    )
    ref_pf = FlashInferRdmaPrepareAndFinalize(
        buffers=ref_bufs,
        max_tokens_per_rank=chunk_cap,
        num_dispatchers=1,
        chunk_pipeline=True,
    )
    ref_experts = _TrackingBatchedExperts(
        moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, chunk_cap, 1
    )
    ref_out = torch.empty_like(a1)
    ref_pf.run_chunk_pipeline(
        output=ref_out,
        a1=a1,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=num_experts,
        local_num_experts=num_experts,
        expert_map=None,
        fused_experts=ref_experts,
        chunk_cap=chunk_cap,
        num_chunks=num_chunks,
    )

    # 3-slot full-duplex with poisoned workspaces (and simulated CUDA stream/event
    # schedule verifying ev_c[c-2] -> MoE(c) and ev_c[c-1] -> D(c+2) ordering)
    timeline: list[tuple[str, ...]] = []
    fd_bufs = tuple(
        _SimRdmaMoeAlltoAll(
            capacity=chunk_cap,
            hidden=hidden,
            num_experts=num_experts,
            defer_combine=False,
            timeline=timeline,
            slot_name=f"fd{i}",
        )
        for i in range(3)
    )
    fd_pf = FlashInferRdmaPrepareAndFinalize(
        buffers=fd_bufs,
        max_tokens_per_rank=chunk_cap,
        num_dispatchers=1,
        chunk_pipeline=True,
    )
    fd_experts = _TrackingBatchedExperts(
        moe_cfg,
        FUSED_MOE_UNQUANTIZED_CONFIG,
        chunk_cap,
        1,
        poison_workspaces=True,
        timeline=timeline,
    )
    fd_out = torch.empty_like(a1)
    fd_pf.run_chunk_pipeline(
        output=fd_out,
        a1=a1,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=num_experts,
        local_num_experts=num_experts,
        expert_map=None,
        fused_experts=fd_experts,
        chunk_cap=chunk_cap,
        num_chunks=num_chunks,
    )

    torch.testing.assert_close(fd_out, ref_out, rtol=0.0, atol=0.0)
    assert sum(len(b.dispatch_calls) for b in fd_bufs) == num_chunks
    assert sum(len(b.combine_calls) for b in fd_bufs) == num_chunks
    if num_chunks >= 3:
        assert len(fd_bufs[2].dispatch_calls) >= 1
        assert len(fd_bufs[2].combine_calls) >= 1
    # Still only 2 unique workspace pointers across all chunks
    assert len({r["ws13_range"] for r in fd_experts.apply_records}) <= 2


def test_chunk_pipeline_3slot_cuda_stream_event_hazards():
    """Verify 3-slot full-duplex CUDA stream/event ordering:
    - D runs on disp_stream, C runs on distinct comb_stream, MoE on compute_stream
    - MoE(c) waits ev_c[c-2] (workspace slot) and ev_d[c] (dispatch slot)
    - D(k) for k>=3 waits ev_c[k-3] (RDMA buffer slot reuse)
    - C(c) waits ev_moe[c]
    - defer_last_combine=True waits ev_c[N-2] and registers PendingChunkCombine
      for ev_c[N-1] instead of blocking compute_stream on ev_c[N-1]."""
    from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
        flush_pending_chunk_combine,
        has_pending_chunk_combine,
        pop_pending_chunk_combine,
    )

    chunk_cap = 4
    num_chunks = 5
    num_tokens = chunk_cap * num_chunks
    hidden = 4096
    inter = 32
    num_experts = 8
    top_k = 2

    a1 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16) * 0.2
    w1 = torch.randn((num_experts, inter, hidden), dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16) * 0.05
    topk_ids = torch.stack(
        [
            torch.arange(num_tokens, dtype=torch.int32) % num_experts,
            (torch.arange(num_tokens, dtype=torch.int32) + 1) % num_experts,
        ],
        dim=-1,
    )
    topk_weights = torch.full((num_tokens, top_k), 0.5, dtype=torch.float32)
    moe_cfg = _make_moe_config(
        num_experts=num_experts,
        top_k=top_k,
        hidden=hidden,
        inter=inter,
        max_num_tokens=num_tokens,
    )

    event_log: list[tuple[str, str, str]] = []
    active_stream = ["compute"]

    class _FakeEvent:
        def __init__(self, name: str):
            self.name = name

        def record(self, stream: Any) -> None:
            event_log.append(("record", stream.name, self.name))

        def wait(self) -> None:
            event_log.append(("wait_fn", "compute", self.name))

    class _FakeStream:
        def __init__(self, name: str):
            self.name = name

        def wait_event(self, ev: _FakeEvent) -> None:
            event_log.append(("wait", self.name, ev.name))

    @contextlib.contextmanager
    def _fake_stream_ctx(s: _FakeStream):
        prev = active_stream[0]
        active_stream[0] = s.name
        try:
            yield
        finally:
            active_stream[0] = prev

    comp_s = _FakeStream("compute")
    disp_s = _FakeStream("disp")
    comb_s = _FakeStream("comb")
    timeline: list[tuple[str, ...]] = []
    bufs = tuple(
        _SimRdmaMoeAlltoAll(
            capacity=chunk_cap,
            hidden=hidden,
            num_experts=num_experts,
            timeline=timeline,
            slot_name=f"s{i}",
            active_stream_getter=lambda: active_stream[0],
        )
        for i in range(3)
    )
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=bufs,
        max_tokens_per_rank=chunk_cap,
        num_dispatchers=1,
        chunk_pipeline=True,
        pipeline_comm_stream=disp_s,  # type: ignore[arg-type]
        pipeline_combine_stream=comb_s,  # type: ignore[arg-type]
    )
    pf._ev_prep_done = _FakeEvent("ev_prep")  # type: ignore[assignment]
    pf._ev_rest_quant_done = _FakeEvent("ev_rest_q")  # type: ignore[assignment]
    ev_d: list[Any] = [_FakeEvent(f"ev_d{i}") for i in range(num_chunks)]
    ev_moe: list[Any] = [_FakeEvent(f"ev_moe{i}") for i in range(num_chunks)]
    ev_c: list[Any] = [_FakeEvent(f"ev_c{i}") for i in range(num_chunks)]
    pf._ev_chunk_d = ev_d
    pf._ev_chunk_moe = ev_moe
    pf._ev_chunk_c = ev_c

    experts = _TrackingBatchedExperts(
        moe_cfg,
        FUSED_MOE_UNQUANTIZED_CONFIG,
        chunk_cap,
        1,
        timeline=timeline,
        active_stream_getter=lambda: active_stream[0],
    )
    out = torch.empty_like(a1)
    with (
        mock.patch.object(pf, "_use_pipeline_cuda_streams", return_value=True),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma."
            "current_stream",
            return_value=comp_s,
        ),
        mock.patch("torch.cuda.stream", side_effect=_fake_stream_ctx),
    ):
        res = pf.run_chunk_pipeline(
            output=out,
            a1=a1,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=num_experts,
            local_num_experts=num_experts,
            expert_map=None,
            fused_experts=experts,
            chunk_cap=chunk_cap,
            num_chunks=num_chunks,
            defer_last_combine=True,
        )

    assert res is out
    # All dispatches ran on disp_stream, all combines on comb_stream, MoE on compute
    assert all(e[1] == "disp" for e in timeline if e[0] == "dispatch")
    assert all(e[1] == "comb" for e in timeline if e[0] == "combine")
    assert all(e[1] == "compute" for e in timeline if e[0] == "moe")
    # Buffer reuse hazard: D(3) waits ev_c0, D(4) waits ev_c1
    assert ("wait", "disp", "ev_c0") in event_log
    assert ("wait", "disp", "ev_c1") in event_log
    # Workspace reuse hazard: MoE(2..4) waits ev_c0..ev_c2
    for c in range(2, num_chunks):
        assert ("wait", "compute", f"ev_c{c - 2}") in event_log
    # Defer C(last): compute waited ev_c3 (penultimate), NOT ev_c4 (final)
    assert ("wait", "compute", "ev_c3") in event_log
    assert ("wait", "compute", "ev_c4") not in event_log
    assert has_pending_chunk_combine()
    pending = pop_pending_chunk_combine(res)
    assert pending is not None
    assert pending.ready_rows == (num_chunks - 1) * chunk_cap
    assert pending.done_event.name == "ev_c4"
    flush_pending_chunk_combine()


def test_chunk_pipeline_non_expert_tiled_sm_unclamp_and_full_duplex_wiring(monkeypatch):
    """Rank-packet MXFP8 dispatch and nvfp4_local_partial combine must honor
    16-24 SMs without legacy ceil(E/14)=28 clamping, and FULL_DUPLEX=1 must
    allocate 3 slots + independent dispatch/combine streams."""
    from types import SimpleNamespace

    created_handles: list[dict[str, Any]] = []
    created_streams: list[tuple[int, int]] = []

    class _FakeRdmaConfig:
        def __init__(self, **kw: Any):
            for k, v in kw.items():
                setattr(self, k, v)
            self.communication_mode = kw.get("communication_mode", "auto")
            self.dispatch_num_sms = kw.get("dispatch_num_sms")
            self.combine_num_sms = kw.get("combine_num_sms")

    class _FakeLayout:
        def __init__(self, data_bytes: int, scale_bytes: int):
            self.data_bytes = data_bytes
            self.scale_bytes = scale_bytes

    class _FakeRdmaHandle:
        def __init__(self, **kw: Any):
            self.kw = kw
            self.config = kw["config"]
            self.dispatch_dtype = (
                "raw" if hasattr(self.config, "dispatch_layout") else "bf16"
            )
            self.dispatch_layout = getattr(self.config, "dispatch_layout", None)
            self.combine_reduction = getattr(self.config, "combine_reduction", "fp32")
            self.communication_dtype = getattr(
                self.config, "communication_dtype", "bf16"
            )
            self.num_experts = kw["num_experts"]
            self.num_ranks = 4
            self.hidden = kw["hidden"]
            self.num_max_dispatch_tokens_per_rank = kw[
                "num_max_dispatch_tokens_per_rank"
            ]
            self.device = torch.device("cpu")
            created_handles.append(kw)

        def combine(self, *args: Any, accumulate: bool = False, **kwargs: Any):
            return None

    fake_comm_mod = SimpleNamespace(
        RdmaMoeAlltoAllConfig=_FakeRdmaConfig,
        RdmaDispatchLayout=_FakeLayout,
        RdmaMoeAlltoAll=_FakeRdmaHandle,
    )

    def _fake_a2a_init(self, cpu_group, tcp_store_group=None):
        self.cpu_group = cpu_group
        self.world_size = 4
        self.rank = 0
        self.dp_world_size = 4
        self.dp_rank = 0

    def _fake_cuda_stream(priority: int = 0):
        s = mock.MagicMock(name=f"stream_p{priority}_{len(created_streams)}")
        s.priority = priority
        created_streams.append((priority, len(created_streams)))
        return s

    moe_cfg = _make_moe_config(
        num_experts=384,
        top_k=6,
        hidden=5120,
        inter=2048,
        max_num_tokens=12288,
        ep_size=4,
    )
    fake_vllm_cfg = mock.MagicMock()
    fake_vllm_cfg.parallel_config.use_ubatching = False

    # MXFP8 Humming-like quant config so resolve_dispatch_dtype -> "mxfp8"
    fake_humming_cfg = SimpleNamespace(
        input_quant_mode=SimpleNamespace(
            should_quantize=True, has_group_scale=True, has_secondary_scale=False
        ),
        a_dtype="float8e4m3",
        as_dtype="float8e8m0",
        input_scale_group_size=32,
    )
    mxfp8_qcfg = SimpleNamespace(
        w1_humming_config=fake_humming_cfg,
        w1_hadamard_block_size=1,
        w1_input_scale=None,
        w1_input_scale_2=None,
        quant_dtype=None,
        block_shape=None,
    )

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FULL_DUPLEX", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_COMM_SMS", "16")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS", "2048")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_DISPATCH_DTYPE", "mxfp8")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMBINE_DTYPE", "nvfp4")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMBINE_REDUCTION", "nvfp4_local_partial")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMM_MODE", "legacy")
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", raising=False)
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS", raising=False)
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_COMBINE_NUM_SMS", raising=False)

    with (
        mock.patch.dict(
            "sys.modules",
            {"flashinfer": mock.MagicMock(), "flashinfer.comm": fake_comm_mod},
        ),
        mock.patch(
            "vllm.distributed.device_communicators.all2all."
            "has_flashinfer_rdma_moe_alltoall",
            return_value=True,
        ),
        mock.patch(
            "vllm.distributed.device_communicators.base_device_communicator."
            "All2AllManagerBase.__init__",
            _fake_a2a_init,
        ),
        mock.patch.object(
            FlashInferRdmaAll2AllManager, "_get_device_num_sms", return_value=188
        ),
        mock.patch.object(
            FlashInferRdmaAll2AllManager,
            "get_handle",
            side_effect=lambda kwargs: _FakeRdmaHandle(
                num_experts=kwargs["num_experts"],
                hidden=kwargs["hidden"],
                num_max_dispatch_tokens_per_rank=kwargs[
                    "num_max_dispatch_tokens_per_rank"
                ],
                config=FlashInferRdmaAll2AllManager._build_config(
                    kwargs["dispatch_dtype"],
                    kwargs["hidden"],
                    num_experts=kwargs["num_experts"],
                    capacity=kwargs["num_max_dispatch_tokens_per_rank"],
                    use_ubatching=kwargs["use_ubatching"],
                    dispatch_num_sms=kwargs.get("dispatch_num_sms"),
                    combine_num_sms=kwargs.get("combine_num_sms"),
                    device_num_sms=188,
                ),
            ),
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.all2all_utils.get_current_vllm_config",
            return_value=fake_vllm_cfg,
        ),
        mock.patch("torch.cuda.is_available", return_value=True),
        mock.patch("torch.cuda.Stream", side_effect=_fake_cuda_stream),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma."
            "current_platform.is_cuda",
            return_value=False,
        ),
    ):
        mgr = FlashInferRdmaAll2AllManager(mock.MagicMock())
        pf = maybe_make_prepare_finalize(
            moe=moe_cfg,
            quant_config=mxfp8_qcfg,  # type: ignore[arg-type]
            all2all_manager=mgr,
        )
        assert isinstance(pf, FlashInferRdmaPrepareAndFinalize)
        assert len(pf.buffers) == 3
        assert len({id(b) for b in pf.buffers}) == 3
        assert pf._pipeline_comm_stream is not None
        assert pf._pipeline_combine_stream is not None
        assert pf._pipeline_comm_stream is not pf._pipeline_combine_stream
        # Unclamped 16 SMs for both rank-packet dispatch and nvfp4_local_partial combine
        assert pf.buffers[0].config.dispatch_num_sms == 16
        assert pf.buffers[0].config.combine_num_sms == 16
        assert pf._chunk_pipeline_comm_sms == (16, 16)
        assert pf.supports_chunk_pipeline_combine_accumulate() is True


def test_chunk_pipeline_moe_sm_budget_and_humming_tuning_config(monkeypatch):
    """Verify auto/override SM budgeting for Humming persistent CTAs and
    Humming tuning_config num_sms injection without mutating base config."""
    import json

    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        _with_num_sms_in_tuning_config,
    )

    chunk_cap = 4
    hidden = 4096
    num_experts = 8
    bufs = tuple(
        _SimRdmaMoeAlltoAll(capacity=chunk_cap, hidden=hidden, num_experts=num_experts)
        for _ in range(3)
    )
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=bufs,
        max_tokens_per_rank=chunk_cap,
        num_dispatchers=1,
        chunk_pipeline=True,
        chunk_pipeline_comm_sms=(12, 16),
    )
    pf._device_sm_count[0] = 188
    cuda_dev = torch.device("cuda", 0)

    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MOE_SMS", raising=False)
    # 1-stream: c=0 reserves disp(12)->176, middle max(12,16)->172,
    # last reserves comb(16)->172.
    assert pf._resolve_chunk_moe_sms(0, 6, False, cuda_dev) == 176
    assert pf._resolve_chunk_moe_sms(2, 6, False, cuda_dev) == 172
    assert pf._resolve_chunk_moe_sms(5, 6, False, cuda_dev) == 172
    # 3-slot full-duplex: c=0 reserves disp(12)->176,
    # middle disp+comb(28)->160, last comb(16)->172.
    assert pf._resolve_chunk_moe_sms(0, 6, True, cuda_dev) == 176
    assert pf._resolve_chunk_moe_sms(2, 6, True, cuda_dev) == 160
    assert pf._resolve_chunk_moe_sms(5, 6, True, cuda_dev) == 172

    # Explicit override > 0 and 0 (uncapped)
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MOE_SMS", "164")
    assert pf._resolve_chunk_moe_sms(2, 6, True, cuda_dev) == 164
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MOE_SMS", "0")
    assert pf._resolve_chunk_moe_sms(2, 6, True, cuda_dev) is None

    # Humming tuning_config interval table injection does not mutate input
    base_cfg: list[list[Any]] = [
        [1, 64, {"block_m": 64, "use_pdl": True}],
        [65, 256, {"block_m": 128}],
    ]
    updated = _with_num_sms_in_tuning_config(base_cfg, 168)
    assert "num_sms" not in base_cfg[0][2]
    assert updated[0][2]["num_sms"] == 168
    assert updated[1][2]["num_sms"] == 168
    assert json.loads(json.dumps(updated)) == updated


def test_chunk_pipeline_fused_shared_accumulate_and_apply_with_num_sms(monkeypatch):
    """Chunk pipeline must accumulate routed outputs directly into ready
    shared_experts output via combine(..., accumulate=True) and forward
    num_sms into apply_with_num_sms when budgeted."""
    torch.manual_seed(99)
    chunk_cap = 4
    num_chunks = 3
    num_tokens = chunk_cap * num_chunks
    hidden = 4096
    inter = 32
    num_experts = 8
    top_k = 2

    a1 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16) * 0.2
    w1 = torch.randn((num_experts, inter, hidden), dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16) * 0.05
    topk_ids = torch.stack(
        [
            torch.arange(num_tokens, dtype=torch.int32) % num_experts,
            (torch.arange(num_tokens, dtype=torch.int32) + 1) % num_experts,
        ],
        dim=-1,
    )
    topk_weights = torch.softmax(torch.randn((num_tokens, top_k)), dim=-1)
    shared_tensor = torch.randn((num_tokens, hidden), dtype=torch.bfloat16) * 0.3

    moe_cfg = _make_moe_config(
        num_experts=num_experts,
        top_k=top_k,
        hidden=hidden,
        inter=inter,
        max_num_tokens=num_tokens,
    )

    class _FakeSharedExperts:
        def __init__(self, out_t: torch.Tensor):
            self._out: torch.Tensor | None = None
            self._template = out_t

        def __call__(self, x: Any, order: SharedExpertsOrder) -> None:
            assert order == SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
            self._out = self._template.clone()

        def pop_ready_output(self) -> torch.Tensor | None:
            out = self._out
            self._out = None
            return out

        def restore_output(self, out: torch.Tensor) -> None:
            self._out = out

    class _SmsRecordingExperts(_TrackingBatchedExperts):
        def __init__(self, *args: Any, **kwargs: Any):
            super().__init__(*args, **kwargs)
            self.recorded_num_sms: list[int | None] = []

        def apply_with_num_sms(
            self, *args: Any, num_sms: int | None = None, **kwargs: Any
        ):
            self.recorded_num_sms.append(num_sms)
            return self.apply(*args, **kwargs)

    # Compute routed-only reference
    buf_ref = tuple(
        _SimRdmaMoeAlltoAll(capacity=chunk_cap, hidden=hidden, num_experts=num_experts)
        for _ in range(2)
    )
    pf_ref = FlashInferRdmaPrepareAndFinalize(
        buffers=buf_ref,
        max_tokens_per_rank=chunk_cap,
        num_dispatchers=1,
        chunk_pipeline=True,
    )
    routed_only = torch.empty_like(a1)
    pf_ref.run_chunk_pipeline(
        output=routed_only,
        a1=a1,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=num_experts,
        local_num_experts=num_experts,
        expert_map=None,
        fused_experts=_TrackingBatchedExperts(
            moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, chunk_cap, 1
        ),
        chunk_cap=chunk_cap,
        num_chunks=num_chunks,
    )

    # Run with accumulate_shared_output=True and explicit MOE_SMS=168
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MOE_SMS", "168")
    buf_acc = tuple(
        _SimRdmaMoeAlltoAll(capacity=chunk_cap, hidden=hidden, num_experts=num_experts)
        for _ in range(2)
    )
    pf_acc = FlashInferRdmaPrepareAndFinalize(
        buffers=buf_acc,
        max_tokens_per_rank=chunk_cap,
        num_dispatchers=1,
        chunk_pipeline=True,
    )
    experts_sms = _SmsRecordingExperts(
        moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, chunk_cap, 1
    )
    fake_shared = _FakeSharedExperts(shared_tensor)
    scratch_out = torch.empty_like(a1)
    fused_out = pf_acc.run_chunk_pipeline(
        output=scratch_out,
        a1=a1,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=num_experts,
        local_num_experts=num_experts,
        expert_map=None,
        fused_experts=experts_sms,
        chunk_cap=chunk_cap,
        num_chunks=num_chunks,
        shared_experts=fake_shared,  # type: ignore[arg-type]
        shared_experts_input=a1,
        accumulate_shared_output=True,
    )
    assert fake_shared.pop_ready_output() is None
    assert fused_out is not scratch_out
    assert experts_sms.recorded_num_sms == [168, 168, 168]
    for b in buf_acc:
        for call in b.combine_calls:
            assert call["accumulate"] is True
    expected = (shared_tensor.float() + routed_only.float()).to(torch.bfloat16)
    torch.testing.assert_close(fused_out, expected, rtol=1e-2, atol=2e-2)


def test_chunk_pipeline_mxfp8_chunk0_first_and_shared_expert_reuse():
    """Chunk-0-first MXFP8 quantization must match monolithic quantization
    bit-for-bit and pass QuantizedActivation to prequantized shared_experts."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
        _quantize_mxfp8_packed,
    )
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

    torch.manual_seed(123)
    chunk_cap = 32
    num_chunks = 2
    num_tokens = 64  # > _SHARED_EXPERT_PREQUANT_MIN_ROWS (32)
    hidden = 4096
    num_experts = 4

    a1 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16) * 0.25
    ref_codes, ref_scales = _quantize_mxfp8_packed(a1)

    layout = SimpleNamespace(data_bytes=hidden, scale_bytes=hidden // 32)
    received_chunks: list[tuple[torch.Tensor, torch.Tensor]] = []

    class _RawCaptureBuf(_SimRdmaMoeAlltoAll):
        def dispatch(self, x, topk_idx, **kw):
            received_chunks.append((x.clone(), kw["x_scales"].clone()))
            return super().dispatch(x, topk_idx, **kw)

    bufs = tuple(
        _RawCaptureBuf(
            capacity=chunk_cap,
            hidden=hidden,
            num_experts=num_experts,
            dispatch_dtype="raw",
            dispatch_layout=layout,
        )
        for _ in range(2)
    )
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=bufs,
        max_tokens_per_rank=chunk_cap,
        num_dispatchers=1,
        chunk_pipeline=True,
    )

    seen_shared_inputs: list[Any] = []

    class _PrequantSharedExperts:
        def __init__(self):
            self._layer = SimpleNamespace(
                gate_up_proj=SimpleNamespace(prequantized_input=True)
            )
            self._out: torch.Tensor | None = None

        def __call__(self, x: Any, order: SharedExpertsOrder) -> None:
            seen_shared_inputs.append(x)
            self._out = torch.zeros((num_tokens, hidden), dtype=torch.bfloat16)

        def pop_ready_output(self):
            out = self._out
            self._out = None
            return out

    class _NoopBatchedExperts(_TrackingBatchedExperts):
        def apply(self, output, *args, **kwargs):
            output.zero_()
            return None

    moe_cfg = _make_moe_config(
        num_experts=num_experts,
        top_k=2,
        hidden=hidden,
        inter=32,
        max_num_tokens=num_tokens,
    )
    w1 = torch.zeros((num_experts, 64, hidden), dtype=torch.bfloat16)
    w2 = torch.zeros((num_experts, hidden, 32), dtype=torch.bfloat16)
    topk_ids = torch.zeros((num_tokens, 2), dtype=torch.int32)
    topk_ids[:, 1] = 1
    topk_weights = torch.full((num_tokens, 2), 0.5, dtype=torch.float32)

    pf.run_chunk_pipeline(
        output=torch.empty_like(a1),
        a1=a1,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=num_experts,
        local_num_experts=num_experts,
        expert_map=None,
        fused_experts=_NoopBatchedExperts(
            moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, chunk_cap, 1
        ),
        chunk_cap=chunk_cap,
        num_chunks=num_chunks,
        shared_experts=_PrequantSharedExperts(),  # type: ignore[arg-type]
        shared_experts_input=a1,
    )

    assert len(received_chunks) == 2
    cat_codes = torch.cat([c[0] for c in received_chunks], dim=0)
    cat_scales = torch.cat([c[1] for c in received_chunks], dim=0)
    assert torch.equal(cat_codes.view(torch.uint8), ref_codes.view(torch.uint8))
    assert torch.equal(cat_scales, ref_scales)

    assert len(seen_shared_inputs) == 1
    se_in = seen_shared_inputs[0]
    assert isinstance(se_in, QuantizedActivation)
    assert se_in.quant_key == kMxfp8Dynamic
    assert torch.equal(se_in.data.view(torch.uint8), ref_codes.view(torch.uint8))
    assert torch.equal(se_in.scale, ref_scales.view(torch.uint8))


def test_sm12x_prefill_mhc_zero_copy_and_deferred_combine_overlap():
    """Chunked `_sm12x_prefill_shifted_post_pre` must write directly into output
    slices (zero DtoD copy) and wait on a pending final-chunk combine ONLY
    immediately before the first chunk whose rows cross `ready_rows`."""
    from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
        PendingChunkCombine,
        flush_pending_chunk_combine,
        has_pending_chunk_combine,
        register_pending_chunk_combine,
    )
    from vllm.models.deepseek_v41.nvidia.ops.mhc import (
        SM12X_PREFILL_MHC_CHUNK_ROWS,
        _sm12x_prefill_shifted_post_pre,
    )

    num_tokens = SM12X_PREFILL_MHC_CHUNK_ROWS * 3 + 128  # 4 chunks (3200 rows)
    # Chunks 0, 1 are ready; wait fires before chunk 2.
    ready_rows = SM12X_PREFILL_MHC_CHUNK_ROWS * 2
    hc = 4
    hidden = 64

    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16)
    residual = torch.randn((num_tokens, hc, hidden), dtype=torch.bfloat16)
    post_mix = torch.randn((num_tokens, hc, 1), dtype=torch.float32)
    comb_mix = torch.randn((num_tokens, hc, hc), dtype=torch.float32)
    pre_mix = torch.randn((num_tokens, hc), dtype=torch.float32)
    fn = torch.randn((hc * (hc + 2), hc * hidden), dtype=torch.float32)
    hc_scale = torch.ones((3,), dtype=torch.float32)
    hc_base = torch.zeros((hc * (hc + 2),), dtype=torch.float32)
    norm_w = torch.ones((hidden,), dtype=torch.bfloat16)

    events: list[str] = []

    class _FakeEvent:
        def wait(self) -> None:
            events.append("wait_c_last")

    def _fake_post_collapse(
        x_c,
        residual_c,
        post_c,
        comb_c,
        pre_c,
        norm_w_c,
        norm_eps,
        write_aux=False,
        *,
        vecs_per_thread=1,
        residual_out=None,
        layer_input=None,
        aux=None,
    ):
        assert residual_out is not None and residual_out.is_contiguous()
        assert layer_input is not None and layer_input.is_contiguous()
        assert aux is not None and aux.is_contiguous()
        events.append(f"chunk_{x_c.shape[0]}")
        residual_out.copy_(residual_c + x_c.unsqueeze(1))
        layer_input.copy_(x_c * 2.0)
        if write_aux:
            aux.copy_(x_c)
        return residual_out, layer_input, aux

    def _fake_gemm(res_flat, fn_w, mixes, sqrsum, n_splits):
        mixes.fill_(1.0)
        sqrsum.fill_(2.0)

    def _fake_stats_finish(
        mixes,
        sqrsum,
        hc_scale_c,
        hc_base_c,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        rms_numel,
        *,
        post=None,
        comb=None,
        pre=None,
    ):
        assert post is not None and post.is_contiguous()
        assert comb is not None and comb.is_contiguous()
        assert pre is not None and pre.is_contiguous()
        post.fill_(0.25)
        comb.fill_(0.5)
        pre.fill_(0.75)
        return post, comb, pre

    register_pending_chunk_combine(
        PendingChunkCombine(
            tensor_data_ptr=x.data_ptr(),
            ready_rows=ready_rows,
            done_event=_FakeEvent(),
            keepalive=(x,),
        )
    )
    assert has_pending_chunk_combine()

    from types import SimpleNamespace

    fake_ampere_mhc = SimpleNamespace(
        mhc_post_collapse=_fake_post_collapse,
        mhc_stats_finish=_fake_stats_finish,
    )
    fake_mhc_warmup = SimpleNamespace(compute_mhc_pre_num_splits=lambda *a: 2)
    with (
        mock.patch.dict(
            "sys.modules",
            {
                "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.mhc.ops": (
                    fake_ampere_mhc
                ),
                "vllm.model_executor.kernels.mhc.warmup": fake_mhc_warmup,
            },
        ),
        mock.patch(
            "vllm.utils.deep_gemm.tf32_hc_prenorm_gemm",
            side_effect=_fake_gemm,
        ),
    ):
        res_out, post_out, comb_out, layer_out, pre_out, aux_out = (
            _sm12x_prefill_shifted_post_pre(
                x,
                residual,
                post_mix,
                comb_mix,
                fn,
                hc_scale,
                hc_base,
                1e-6,
                1e-6,
                1e-6,
                2.0,
                20,
                pre_mix,
                norm_w,
                1e-6,
                capture_aux=True,
            )
        )

    assert not has_pending_chunk_combine()
    # Chunks 0 and 1 ran BEFORE waiting on C(last); wait fired once before chunk 2.
    assert events == [
        f"chunk_{SM12X_PREFILL_MHC_CHUNK_ROWS}",
        f"chunk_{SM12X_PREFILL_MHC_CHUNK_ROWS}",
        "wait_c_last",
        f"chunk_{SM12X_PREFILL_MHC_CHUNK_ROWS}",
        "chunk_128",
    ]
    torch.testing.assert_close(res_out, residual + x.unsqueeze(1))
    torch.testing.assert_close(layer_out, x * 2.0)
    torch.testing.assert_close(aux_out, x)
    assert post_out.shape == (num_tokens, hc, 1)
    assert torch.all(post_out == 0.25)
    assert torch.all(comb_out == 0.5)
    assert torch.all(pre_out == 0.75)

    # Flush on unrelated tensor works defensively
    flush_called: list[bool] = []
    register_pending_chunk_combine(
        PendingChunkCombine(
            tensor_data_ptr=x.data_ptr(),
            ready_rows=ready_rows,
            done_event=mock.MagicMock(wait=lambda: flush_called.append(True)),
            keepalive=(x,),
        )
    )
    flush_pending_chunk_combine()
    assert flush_called == [True]
    assert not has_pending_chunk_combine()


def test_resolve_chunk_w13_w2_sms_split_budgets(monkeypatch):
    """2-slot chunk pipeline splits w13 (vs C(c-1)) and w2 (vs D(c+1)) SM caps."""
    buf0 = _SimRdmaMoeAlltoAll(capacity=64, hidden=128, num_experts=8)
    buf1 = _SimRdmaMoeAlltoAll(capacity=64, hidden=128, num_experts=8)
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=(buf0, buf1),
        max_tokens_per_rank=64,
        num_dispatchers=2,
        chunk_pipeline=True,
        chunk_pipeline_comm_sms=(14, 36),
    )
    pf._device_sm_count[0] = 188
    cuda0 = torch.device("cuda:0")

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MOE_SMS", "")
    assert pf._resolve_chunk_w13_w2_sms(0, 4, False, cuda0) == (174, 174)
    assert pf._resolve_chunk_w13_w2_sms(1, 4, False, cuda0) == (152, 174)
    assert pf._resolve_chunk_w13_w2_sms(2, 4, False, cuda0) == (152, 174)
    assert pf._resolve_chunk_w13_w2_sms(3, 4, False, cuda0) == (152, None)

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MOE_SMS", "160")
    assert pf._resolve_chunk_w13_w2_sms(1, 4, False, cuda0) == (160, 160)


def test_chunk_pipeline_green_ctx_wiring_and_clamping(monkeypatch):
    """CHUNK_PIPELINE_GREEN_CTX pins comm/moe streams and clamps D/C <= comm_sms."""
    from types import SimpleNamespace

    fake_comm_stream = object()
    fake_moe_stream = object()
    fake_primary_stream = object()
    fake_green_ctx = SimpleNamespace(
        comm_stream=fake_comm_stream,
        compute_stream=fake_moe_stream,
        comm_sms=32,
        compute_sms=156,
        lost_sms=0,
        backend="flashinfer",
    )

    seen_handles: list[dict[str, Any]] = []

    class _FakeAll2AllManager:
        world_size = 4

        def get_handle(self, args: dict[str, Any]):
            seen_handles.append(dict(args))
            return _SimRdmaMoeAlltoAll(
                capacity=args["num_max_dispatch_tokens_per_rank"],
                hidden=args["hidden"],
                num_experts=args["num_experts"],
            )

        def get_pipeline_comm_stream(self, priority: int = -1, channel: int = 0):
            return fake_primary_stream

        def get_pipeline_dispatch_out_cache(self):
            return {}

    moe = _make_moe_config(
        num_experts=16,
        top_k=2,
        hidden=128,
        inter=256,
        max_num_tokens=256,
        ep_size=4,
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FULL_DUPLEX", "0")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_GREEN_CTX", "32")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS", "40")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMBINE_NUM_SMS", "48")
    monkeypatch.setenv("VLLM_DSV41_OVERLAP_QKV_COMBINE", "0")

    fake_vllm_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(use_ubatching=False)
    )
    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.all2all_utils.get_current_vllm_config",
            return_value=fake_vllm_cfg,
        ),
        mock.patch(
            "vllm.utils.cuda_green_ctx.maybe_create_comm_compute_green_ctx",
            return_value=fake_green_ctx,
        ),
        mock.patch.object(
            FlashInferRdmaPrepareAndFinalize,
            "resolve_dispatch_dtype",
            return_value="bf16",
        ),
    ):
        pf = maybe_make_prepare_finalize(
            moe=moe,
            quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
            routing_tables=None,
            allow_new_interface=True,
            all2all_manager=_FakeAll2AllManager(),  # type: ignore[arg-type]
        )

    assert isinstance(pf, FlashInferRdmaPrepareAndFinalize)
    assert len(seen_handles) == 2
    assert all(h["dispatch_num_sms"] == 32 for h in seen_handles)
    assert all(h["combine_num_sms"] == 32 for h in seen_handles)
    assert pf._pipeline_comm_stream is fake_comm_stream
    assert pf._pipeline_moe_stream is fake_moe_stream
    assert pf._pipeline_moe_green_sms == 156
    assert pf._pipeline_last_combine_stream is fake_primary_stream


def test_sm12x_prefill_mhc_defer_tail_out_overlaps_caller_work():
    """defer_tail_out lets caller run row-independent Q/KV projections on [0:R]
    before waiting on deferred C(last) and finishing [R:M]."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
        PendingChunkCombine,
        has_pending_chunk_combine,
        register_pending_chunk_combine,
    )
    from vllm.models.deepseek_v41.nvidia.ops.mhc import (
        SM12X_PREFILL_MHC_CHUNK_ROWS,
        _sm12x_prefill_shifted_post_pre,
    )

    num_tokens = 3 * SM12X_PREFILL_MHC_CHUNK_ROWS + 128
    ready_rows = 2 * SM12X_PREFILL_MHC_CHUNK_ROWS + 64
    hc, hidden = 4, 32
    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16)
    residual = torch.randn((num_tokens, hc, hidden), dtype=torch.bfloat16)
    post_mix = torch.ones((num_tokens, hc, 1), dtype=torch.float32)
    comb_mix = torch.ones((num_tokens, hc, hc), dtype=torch.float32)
    pre_mix = torch.ones((num_tokens, hc), dtype=torch.float32)
    fn = torch.ones((hc * (hc + 2), hc * hidden), dtype=torch.float32)
    hc_scale = torch.ones((3,), dtype=torch.float32)
    hc_base = torch.zeros((hc * (hc + 2),), dtype=torch.float32)
    norm_w = torch.ones((hidden,), dtype=torch.bfloat16)

    events: list[str] = []

    class _FakeEvent:
        def wait(self, stream=None):
            events.append("wait_c_last")

    def _fake_post_collapse(
        x_c,
        residual_c,
        post_c,
        comb_c,
        pre_c,
        norm_w_c,
        norm_eps,
        write_aux=False,
        *,
        vecs_per_thread=1,
        residual_out=None,
        layer_input=None,
        aux=None,
    ):
        events.append(f"chunk_{x_c.shape[0]}")
        residual_out.copy_(residual_c + x_c.unsqueeze(1))
        layer_input.copy_(x_c * 2.0)
        if write_aux:
            aux.copy_(x_c)
        return residual_out, layer_input, aux

    def _fake_gemm(res_flat, fn_w, mixes, sqrsum, n_splits):
        mixes.fill_(1.0)
        sqrsum.fill_(2.0)

    def _fake_stats_finish(
        mixes,
        sqrsum,
        hc_scale_c,
        hc_base_c,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        rms_numel,
        *,
        post=None,
        comb=None,
        pre=None,
    ):
        post.fill_(0.25)
        comb.fill_(0.5)
        pre.fill_(0.75)
        return post, comb, pre

    register_pending_chunk_combine(
        PendingChunkCombine(
            tensor_data_ptr=x.data_ptr(),
            ready_rows=ready_rows,
            done_event=_FakeEvent(),
            keepalive=(x,),
        )
    )
    fake_ampere_mhc = SimpleNamespace(
        mhc_post_collapse=_fake_post_collapse,
        mhc_stats_finish=_fake_stats_finish,
    )
    fake_mhc_warmup = SimpleNamespace(compute_mhc_pre_num_splits=lambda *a: 2)
    deferred: list[Any] = []
    with (
        mock.patch.dict(
            "sys.modules",
            {
                "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.mhc.ops": (
                    fake_ampere_mhc
                ),
                "vllm.model_executor.kernels.mhc.warmup": fake_mhc_warmup,
            },
        ),
        mock.patch(
            "vllm.utils.deep_gemm.tf32_hc_prenorm_gemm",
            side_effect=_fake_gemm,
        ),
    ):
        res_out, post_out, comb_out, layer_out, pre_out, aux_out = (
            _sm12x_prefill_shifted_post_pre(
                x,
                residual,
                post_mix,
                comb_mix,
                fn,
                hc_scale,
                hc_base,
                1e-6,
                1e-6,
                1e-6,
                2.0,
                20,
                pre_mix,
                norm_w,
                1e-6,
                capture_aux=True,
                defer_tail_out=deferred,
            )
        )
        assert len(deferred) == 1
        out_ready_rows, finish_tail = deferred[0]
        assert out_ready_rows == ready_rows
        assert "wait_c_last" not in events
        torch.testing.assert_close(layer_out[:ready_rows], x[:ready_rows] * 2.0)
        events.append("caller_qkv_head")
        finish_tail()
        finish_tail()  # idempotent

    assert not has_pending_chunk_combine()
    assert events == [
        f"chunk_{SM12X_PREFILL_MHC_CHUNK_ROWS}",
        f"chunk_{SM12X_PREFILL_MHC_CHUNK_ROWS}",
        "chunk_64",
        "caller_qkv_head",
        "wait_c_last",
        f"chunk_{SM12X_PREFILL_MHC_CHUNK_ROWS}",
        "chunk_64",
    ]
    torch.testing.assert_close(res_out, residual + x.unsqueeze(1))
    torch.testing.assert_close(layer_out, x * 2.0)
    torch.testing.assert_close(aux_out, x)


def test_chunk_pipeline_green_ctx_split_first_last_w2_full_sm():
    """Under GreenCtx 2-slot chunk pipeline, chunks 0 and N-1 split w13 onto
    156-SM moe_stream and w2 onto full-188-SM compute_stream, with mandatory
    event barriers (D(1) before w2(0), ev_moe[0] before w13(1), C(N-2) before
    w2(N-1))."""
    chunk_cap = 4
    num_chunks = 4
    num_tokens = chunk_cap * num_chunks
    hidden = 4096
    inter = 32
    num_experts = 8
    top_k = 2

    a1 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16) * 0.2
    w1 = torch.randn((num_experts, inter, hidden), dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16) * 0.05
    topk_ids = torch.stack(
        [
            torch.arange(num_tokens, dtype=torch.int32) % num_experts,
            (torch.arange(num_tokens, dtype=torch.int32) + 1) % num_experts,
        ],
        dim=-1,
    )
    topk_weights = torch.full((num_tokens, top_k), 0.5, dtype=torch.float32)
    moe_cfg = _make_moe_config(
        num_experts=num_experts,
        top_k=top_k,
        hidden=hidden,
        inter=inter,
        max_num_tokens=num_tokens,
    )

    event_log: list[tuple[str, str, str]] = []
    active_stream = ["compute"]

    class _FakeEvent:
        def __init__(self, name: str):
            self.name = name

        def record(self, stream: Any) -> None:
            event_log.append(("record", stream.name, self.name))

        def wait(self) -> None:
            event_log.append(("wait_fn", "compute", self.name))

    class _FakeStream:
        def __init__(self, name: str):
            self.name = name

        def wait_event(self, ev: _FakeEvent) -> None:
            event_log.append(("wait", self.name, ev.name))

    @contextlib.contextmanager
    def _fake_stream_ctx(s: _FakeStream):
        prev = active_stream[0]
        active_stream[0] = s.name
        try:
            yield
        finally:
            active_stream[0] = prev

    comp_s = _FakeStream("compute")
    comm_s = _FakeStream("comm")
    moe_s = _FakeStream("moe")

    class _SplitExperts(_TrackingBatchedExperts):
        def __init__(self, *args: Any, **kwargs: Any):
            super().__init__(*args, **kwargs)
            self.split_calls: list[tuple[str, str, int | None]] = []

        def apply_w13_and_prepare_w2(
            self,
            *,
            hidden_states: torch.Tensor,
            w1: torch.Tensor,
            topk_ids: torch.Tensor,
            activation: MoEActivation,
            a1q_scale: torch.Tensor | None,
            workspace13: torch.Tensor,
            workspace2: torch.Tensor,
            expert_tokens_meta: mk.ExpertTokensMetadata | None,
            apply_router_weight_on_input: bool,
            num_sms: int | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, int, int]:
            self.split_calls.append(("w13", active_stream[0], num_sms))
            return hidden_states, a1q_scale, None, hidden_states.shape[0], hidden

        def apply_w2(
            self,
            *,
            output: torch.Tensor,
            w2_inputs: torch.Tensor,
            w2: torch.Tensor,
            w2_input_scale: torch.Tensor | None,
            w2_input_scale_2: torch.Tensor | None,
            valid_shape_m: int,
            hidden_dim: int,
            expert_tokens_meta: mk.ExpertTokensMetadata | None,
            num_sms: int | None = None,
        ) -> None:
            self.split_calls.append(("w2", active_stream[0], num_sms))
            output.copy_(w2_inputs)

        def apply_with_num_sms(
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
            expert_tokens_meta: mk.ExpertTokensMetadata | None,
            apply_router_weight_on_input: bool,
            *,
            num_sms: int | None = None,
            w2_num_sms: int | None = None,
        ) -> None:
            self.split_calls.append(("fused", active_stream[0], num_sms))
            output.copy_(hidden_states)

    bufs = tuple(
        _SimRdmaMoeAlltoAll(
            capacity=chunk_cap,
            hidden=hidden,
            num_experts=num_experts,
            slot_name=f"s{i}",
            active_stream_getter=lambda: active_stream[0],
        )
        for i in range(2)
    )
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=bufs,
        max_tokens_per_rank=chunk_cap,
        num_dispatchers=1,
        chunk_pipeline=True,
        pipeline_comm_stream=comm_s,  # type: ignore[arg-type]
        pipeline_moe_stream=moe_s,  # type: ignore[arg-type]
        pipeline_moe_green_sms=156,
    )
    pf._ev_prep_done = _FakeEvent("ev_prep")  # type: ignore[assignment]
    pf._ev_moe_entry = _FakeEvent("ev_moe_entry")  # type: ignore[assignment]
    pf._ev_w13_first = _FakeEvent("ev_w13_first")  # type: ignore[assignment]
    pf._ev_w13_last = _FakeEvent("ev_w13_last")  # type: ignore[assignment]
    pf._ev_rest_quant_done = _FakeEvent("ev_rest_q")  # type: ignore[assignment]
    ev_d: list[Any] = [_FakeEvent(f"ev_d{i}") for i in range(num_chunks)]
    ev_moe: list[Any] = [_FakeEvent(f"ev_moe{i}") for i in range(num_chunks)]
    ev_c: list[Any] = [_FakeEvent(f"ev_c{i}") for i in range(num_chunks)]
    pf._ev_chunk_d = ev_d
    pf._ev_chunk_moe = ev_moe
    pf._ev_chunk_c = ev_c

    experts = _SplitExperts(
        moe_cfg,
        FUSED_MOE_UNQUANTIZED_CONFIG,
        chunk_cap,
        1,
        active_stream_getter=lambda: active_stream[0],
    )
    out = torch.empty_like(a1)
    with (
        mock.patch.object(pf, "_use_pipeline_cuda_streams", return_value=True),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma."
            "current_stream",
            return_value=comp_s,
        ),
        mock.patch("torch.cuda.stream", side_effect=_fake_stream_ctx),
    ):
        pf.run_chunk_pipeline(
            output=out,
            a1=a1,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=num_experts,
            local_num_experts=num_experts,
            expert_map=None,
            fused_experts=experts,
            chunk_cap=chunk_cap,
            num_chunks=num_chunks,
            defer_last_combine=False,
        )

    assert experts.split_calls == [
        ("w13", "moe", 156),
        ("w2", "compute", None),
        ("fused", "moe", 156),
        ("fused", "moe", 156),
        ("w13", "moe", 156),
        ("w2", "compute", None),
    ]
    # c == 0 waits ev_w13_first & ev_d1 on compute_stream before full-SM w2(0).
    assert ("wait", "compute", "ev_w13_first") in event_log
    assert ("wait", "compute", "ev_d1") in event_log
    assert ("record", "compute", "ev_moe0") in event_log
    # c == 1 waits ev_moe0 on moe_stream to prevent workspace2 hazard.
    assert ("wait", "moe", "ev_moe0") in event_log
    # c == 3 waits ev_w13_last & ev_c2 on compute_stream before full-SM w2(3).
    assert ("wait", "compute", "ev_w13_last") in event_log
    assert ("wait", "compute", "ev_c2") in event_log
    assert ("record", "compute", "ev_moe3") in event_log


@pytest.mark.parametrize("full_duplex", [False, True])
def test_chunk_pipeline_single_chunk_opt_in(monkeypatch, full_duplex: bool):
    """D24 (#15): VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SINGLE_CHUNK=1 routes num_chunks==1
    through run_chunk_pipeline with D(0) on disp_stream, full-SM MoE(0) on
    compute_stream (no GreenCtx SM cap), and C(0) on comb_stream."""
    import vllm.envs as envs

    chunk_cap = 8
    num_tokens = 6
    hidden = 256
    inter = 32
    num_experts = 4
    top_k = 2
    torch.manual_seed(24 + int(full_duplex))
    a1 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16)
    w1 = torch.randn((num_experts, inter, hidden), dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16) * 0.05
    topk_ids = torch.stack(
        [
            torch.randperm(num_experts, dtype=torch.int32)[:top_k]
            for _ in range(num_tokens)
        ],
        dim=0,
    )
    topk_weights = torch.softmax(
        torch.randn((num_tokens, top_k), dtype=torch.float32), dim=-1
    )

    moe_cfg = _make_moe_config(
        num_experts=num_experts,
        top_k=top_k,
        hidden=hidden,
        inter=inter,
        max_num_tokens=chunk_cap,
    )
    active_stream = ["compute"]
    event_log: list[tuple[Any, ...]] = []
    timeline: list[tuple[str, ...]] = []

    class _FakeStream:
        def __init__(self, name: str) -> None:
            self.name = name

        def wait_event(self, ev: Any) -> None:
            event_log.append(("wait", self.name, ev.tag))

    class _FakeEvent:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def record(self, stream: Any) -> None:
            event_log.append(("record", stream.name, self.tag))

    @contextlib.contextmanager
    def _fake_stream_ctx(stream: Any):
        prev = active_stream[0]
        active_stream[0] = stream.name
        try:
            yield
        finally:
            active_stream[0] = prev

    comp_s = _FakeStream("compute")
    disp_s = _FakeStream("disp")
    comb_s = _FakeStream("comb")
    moe_s = _FakeStream("moe_green")

    num_slots = 3 if full_duplex else 2
    bufs = tuple(
        _SimRdmaMoeAlltoAll(
            capacity=chunk_cap,
            hidden=hidden,
            num_experts=num_experts,
            timeline=timeline,
            slot_name=f"s{i}",
            active_stream_getter=lambda: active_stream[0],
        )
        for i in range(num_slots)
    )
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=bufs,
        max_tokens_per_rank=chunk_cap,
        num_dispatchers=1,
        chunk_pipeline=True,
        pipeline_comm_stream=disp_s,  # type: ignore[arg-type]
        pipeline_combine_stream=comb_s if full_duplex else None,  # type: ignore[arg-type]
        pipeline_moe_stream=None if full_duplex else moe_s,  # type: ignore[arg-type]
        pipeline_moe_green_sms=None if full_duplex else 156,
        chunk_pipeline_comm_sms=(32, 32),
    )
    pf._ev_prep_done = _FakeEvent("ev_prep")  # type: ignore[assignment]
    pf._ev_rest_quant_done = _FakeEvent("ev_rest_q")  # type: ignore[assignment]
    ev_d: list[Any] = [_FakeEvent("ev_d0")]
    ev_moe: list[Any] = [_FakeEvent("ev_moe0")]
    ev_c: list[Any] = [_FakeEvent("ev_c0")]
    pf._ev_chunk_d = ev_d
    pf._ev_chunk_moe = ev_moe
    pf._ev_chunk_c = ev_c

    moe_calls: list[tuple[str, int | None]] = []

    class _RecordExperts(_TrackingBatchedExperts):
        def apply_with_num_sms(self, *args: Any, num_sms: int | None = None, **kw: Any):
            moe_calls.append((active_stream[0], num_sms))
            return super().apply(*args, **kw)

        def apply(self, *args: Any, **kw: Any):
            moe_calls.append((active_stream[0], None))
            return super().apply(*args, **kw)

    experts = _RecordExperts(moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, chunk_cap, 1)
    kernel = mk.FusedMoEKernel(pf, experts)

    # Default OFF: num_chunks==1 bypasses run_chunk_pipeline.
    monkeypatch.setattr(envs, "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SINGLE_CHUNK", False)
    with mock.patch.object(
        pf, "run_chunk_pipeline", wraps=pf.run_chunk_pipeline
    ) as spy:
        ref_out = kernel.apply(
            hidden_states=a1,
            w1=w1,
            w2=w2,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            activation=MoEActivation.SILU,
            global_num_experts=num_experts,
            expert_map=None,
            apply_router_weight_on_input=False,
        )
        assert spy.call_count == 0

    # Opt-in ON: num_chunks==1 enters run_chunk_pipeline with side-stream comm
    # and uncontended full-SM MoE(0) on compute_stream.
    timeline.clear()
    event_log.clear()
    moe_calls.clear()
    monkeypatch.setattr(envs, "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SINGLE_CHUNK", True)
    with (
        mock.patch.object(pf, "_use_pipeline_cuda_streams", return_value=True),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma."
            "current_stream",
            return_value=comp_s,
        ),
        mock.patch("torch.cuda.stream", side_effect=_fake_stream_ctx),
        mock.patch.object(pf, "run_chunk_pipeline", wraps=pf.run_chunk_pipeline) as spy,
    ):
        opt_out = kernel.apply(
            hidden_states=a1,
            w1=w1,
            w2=w2,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            activation=MoEActivation.SILU,
            global_num_experts=num_experts,
            expert_map=None,
            apply_router_weight_on_input=False,
        )
        assert spy.call_count == 1

    assert isinstance(ref_out, torch.Tensor) and isinstance(opt_out, torch.Tensor)
    assert torch.equal(opt_out, ref_out)
    assert moe_calls == [("compute", None)]
    assert timeline == [
        ("dispatch", "disp", "s0", str(num_tokens)),
        ("combine", "comb" if full_duplex else "disp", "s0", str(num_tokens)),
    ]
    assert ("wait", "compute", "ev_d0") in event_log
    assert ("record", "compute", "ev_moe0") in event_log
    assert ("wait", "compute", "ev_c0") in event_log


def _run_green_ctx_w2_overlap_scenario(
    monkeypatch: pytest.MonkeyPatch,
    *,
    num_chunks: int,
    chunk_cap: int = 4,
    chunk_sizes: tuple[int, ...] | None = None,
    split_w2_min_tokens: int = 0,
    defer_last: bool = False,
    shared_on_moe: bool = False,
    overlap_tail_shared: bool = False,
    use_shared_experts: bool = True,
) -> tuple[
    list[tuple[str, str, int | None]],
    list[tuple[str, ...]],
    torch.Tensor,
    torch.Tensor,
    Any,
]:
    """Run `run_chunk_pipeline` under mocked GreenCtx streams and return
    `(expert_calls, timeline, out, a1, pending_after)`."""
    from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
        flush_pending_chunk_combine,
        has_pending_chunk_combine,
        pop_pending_chunk_combine,
    )

    flush_pending_chunk_combine()
    monkeypatch.setenv(
        "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SPLIT_W2_MIN_TOKENS",
        str(split_w2_min_tokens),
    )
    monkeypatch.setenv(
        "VLLM_FLASHINFER_RDMA_DISPATCH_BEFORE_SHARED",
        "always" if shared_on_moe else "0",
    )
    monkeypatch.setenv(
        "VLLM_MOE_SHARED_EXPERT_OVERLAP_TAIL_COMBINE",
        "1" if overlap_tail_shared else "0",
    )
    monkeypatch.setenv(
        "VLLM_FLASHINFER_RDMA_DEFER_LAST_COMBINE",
        "1" if defer_last else "0",
    )

    num_tokens = sum(chunk_sizes) if chunk_sizes is not None else chunk_cap * num_chunks
    eff_cap = max(chunk_sizes) if chunk_sizes is not None else chunk_cap
    hidden = 4096
    inter = 32
    num_experts = 8
    top_k = 2

    torch.manual_seed(120 + num_chunks)
    a1 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16) * 0.2
    w1 = torch.randn((num_experts, inter, hidden), dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16) * 0.05
    topk_ids = torch.stack(
        [
            torch.arange(num_tokens, dtype=torch.int32) % num_experts,
            (torch.arange(num_tokens, dtype=torch.int32) + 1) % num_experts,
        ],
        dim=-1,
    )
    topk_weights = torch.full((num_tokens, top_k), 0.5, dtype=torch.float32)
    moe_cfg = _make_moe_config(
        num_experts=num_experts,
        top_k=top_k,
        hidden=hidden,
        inter=inter,
        max_num_tokens=num_tokens,
    )

    timeline: list[tuple[str, ...]] = []
    active_stream = ["compute"]

    class _FakeEvent:
        def __init__(self, name: str) -> None:
            self.name = name

        def record(self, stream: Any) -> None:
            timeline.append(("record", stream.name, self.name))

        def wait(self, stream: Any = None) -> None:
            target = stream.name if stream is not None else active_stream[0]
            timeline.append(("wait_ev", target, self.name))

    class _FakeStream:
        def __init__(self, name: str) -> None:
            self.name = name

        def wait_event(self, ev: _FakeEvent) -> None:
            timeline.append(("wait", self.name, ev.name))

    @contextlib.contextmanager
    def _fake_stream_ctx(s: _FakeStream):
        prev = active_stream[0]
        active_stream[0] = s.name
        try:
            yield
        finally:
            active_stream[0] = prev

    comp_s = _FakeStream("compute")
    comm_s = _FakeStream("comm")
    moe_s = _FakeStream("moe")
    last_comb_s = _FakeStream("last_comb")

    class _SplitTrackingExperts(_TrackingBatchedExperts):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.split_calls: list[tuple[str, str, int | None]] = []

        def apply_w13_and_prepare_w2(
            self,
            *,
            hidden_states: torch.Tensor,
            w1: torch.Tensor,
            topk_ids: torch.Tensor,
            activation: MoEActivation,
            a1q_scale: torch.Tensor | None,
            workspace13: torch.Tensor,
            workspace2: torch.Tensor,
            expert_tokens_meta: mk.ExpertTokensMetadata | None,
            apply_router_weight_on_input: bool,
            num_sms: int | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, int, int]:
            self.split_calls.append(("w13", active_stream[0], num_sms))
            timeline.append(("moe_w13", active_stream[0], str(num_sms)))
            return hidden_states, a1q_scale, None, hidden_states.shape[0], hidden

        def apply_w2(
            self,
            *,
            output: torch.Tensor,
            w2_inputs: torch.Tensor,
            w2: torch.Tensor,
            w2_input_scale: torch.Tensor | None,
            w2_input_scale_2: torch.Tensor | None,
            valid_shape_m: int,
            hidden_dim: int,
            expert_tokens_meta: mk.ExpertTokensMetadata | None,
            num_sms: int | None = None,
        ) -> None:
            self.split_calls.append(("w2", active_stream[0], num_sms))
            timeline.append(("moe_w2", active_stream[0], str(num_sms)))
            output.copy_(w2_inputs)

        def apply_with_num_sms(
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
            expert_tokens_meta: mk.ExpertTokensMetadata | None,
            apply_router_weight_on_input: bool,
            *,
            num_sms: int | None = None,
            w2_num_sms: int | None = None,
        ) -> None:
            self.split_calls.append(("fused", active_stream[0], num_sms))
            timeline.append(("moe_fused", active_stream[0], str(num_sms)))
            output.copy_(hidden_states)

    class _FakeSeparateSharedExperts:
        def __init__(self) -> None:
            from types import SimpleNamespace

            self._out: torch.Tensor | None = None
            self._layer = SimpleNamespace(gate_up_proj=None)

        def uses_mk_internal_overlap(self, _inp: Any) -> bool:
            return True

        def __call__(self, inp: torch.Tensor, order: SharedExpertsOrder) -> None:
            assert order == SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
            timeline.append(("shared_experts", active_stream[0]))
            self._out = inp.clone()

        def pop_ready_output(self) -> torch.Tensor | None:
            res = self._out
            self._out = None
            return res

        def restore_output(self, t: torch.Tensor) -> None:
            self._out = t

    bufs = tuple(
        _SimRdmaMoeAlltoAll(
            capacity=eff_cap,
            hidden=hidden,
            num_experts=num_experts,
            timeline=timeline,
            slot_name=f"s{i}",
            active_stream_getter=lambda: active_stream[0],
        )
        for i in range(2)
    )
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=bufs,
        max_tokens_per_rank=eff_cap,
        num_dispatchers=1,
        chunk_pipeline=True,
        pipeline_comm_stream=comm_s,  # type: ignore[arg-type]
        pipeline_moe_stream=moe_s,  # type: ignore[arg-type]
        pipeline_moe_green_sms=156,
        pipeline_last_combine_stream=last_comb_s,  # type: ignore[arg-type]
    )
    pf._chunk_pipeline_defer_separate_shared = defer_last
    pf._ev_prep_done = _FakeEvent("ev_prep")  # type: ignore[assignment]
    pf._ev_moe_entry = _FakeEvent("ev_moe_entry")  # type: ignore[assignment]
    pf._ev_w13_first = _FakeEvent("ev_w13_first")  # type: ignore[assignment]
    pf._ev_w13_last = _FakeEvent("ev_w13_last")  # type: ignore[assignment]
    pf._ev_shared_w2_done = _FakeEvent("ev_shared_tail")  # type: ignore[assignment]
    pf._ev_rest_quant_done = _FakeEvent("ev_rest_q")  # type: ignore[assignment]
    pf._ev_chunk_d = [_FakeEvent(f"ev_d{i}") for i in range(num_chunks)]  # type: ignore[assignment]
    pf._ev_chunk_moe = [_FakeEvent(f"ev_moe{i}") for i in range(num_chunks)]  # type: ignore[assignment]
    pf._ev_chunk_c = [_FakeEvent(f"ev_c{i}") for i in range(num_chunks)]  # type: ignore[assignment]

    experts = _SplitTrackingExperts(
        moe_cfg,
        FUSED_MOE_UNQUANTIZED_CONFIG,
        eff_cap,
        1,
        active_stream_getter=lambda: active_stream[0],
    )
    shared = _FakeSeparateSharedExperts() if use_shared_experts else None
    se_in = torch.ones((num_tokens, 64), dtype=torch.bfloat16) if shared else None
    out = torch.empty_like(a1)

    try:
        with (
            mock.patch.object(pf, "_use_pipeline_cuda_streams", return_value=True),
            mock.patch.object(pf, "_record_stream"),
            mock.patch(
                "vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma."
                "current_stream",
                return_value=comp_s,
            ),
            mock.patch("torch.cuda.stream", side_effect=_fake_stream_ctx),
        ):
            pf.run_chunk_pipeline(
                output=out,
                a1=a1,
                w1=w1,
                w2=w2,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=MoEActivation.SILU,
                global_num_experts=num_experts,
                local_num_experts=num_experts,
                expert_map=None,
                fused_experts=experts,
                chunk_cap=eff_cap,
                num_chunks=num_chunks,
                chunk_sizes=chunk_sizes,
                shared_experts=shared,  # type: ignore[arg-type]
                shared_experts_input=se_in,
                defer_last_combine=defer_last,
            )
        pending = (
            pop_pending_chunk_combine(out) if has_pending_chunk_combine() else None
        )
    finally:
        flush_pending_chunk_combine()

    return experts.split_calls, timeline, out, a1, pending


@pytest.mark.parametrize("num_chunks", [2, 3])
@pytest.mark.parametrize("defer_last", [False, True])
@pytest.mark.parametrize("shared_on_moe", [False, True])
def test_chunk_pipeline_green_ctx_w2_overlap_no_comm_wait_bubbles(
    monkeypatch: pytest.MonkeyPatch,
    num_chunks: int,
    defer_last: bool,
    shared_on_moe: bool,
):
    """With SPLIT_W2_MIN_TOKENS=0, both 2-chunk (C=1024) and 3-chunk (C=688)
    GreenCtx pipelines run W13 and W2 back-to-back on compute GreenCtx
    `moe_stream` without waiting on concurrent D(1) or C(last-1), while
    preserving exact data-dependency events before every chunk's Combine."""
    chunk_cap = 4
    calls, timeline, out, a1, pending = _run_green_ctx_w2_overlap_scenario(
        monkeypatch,
        num_chunks=num_chunks,
        chunk_cap=chunk_cap,
        split_w2_min_tokens=0,
        defer_last=defer_last,
        shared_on_moe=shared_on_moe,
    )

    # Every chunk executes W13 + W2 back-to-back on compute GreenCtx `moe` (156 SMs).
    assert calls == [("fused", "moe", 156)] * num_chunks

    # Bubbles #1 and #2 eliminated: compute_stream NEVER waits on ev_w13_* or
    # ev_d1 before W2, and moe_stream NEVER waits on ev_moe0 at c==1.
    assert ("wait", "compute", "ev_w13_first") not in timeline
    assert ("wait", "compute", "ev_w13_last") not in timeline
    assert ("wait", "compute", "ev_d1") not in timeline
    assert ("wait", "moe", "ev_moe0") not in timeline

    # Shared experts overlaps D(0) before MoE(0) on the expected stream.
    se_entry = ("shared_experts", "moe" if shared_on_moe else "compute")
    assert se_entry in timeline
    d0_idx = timeline.index(("dispatch", "comm", "s0", str(chunk_cap)))
    se_idx = timeline.index(se_entry)
    moe_indices = [
        i for i, e in enumerate(timeline) if e == ("moe_fused", "moe", "156")
    ]
    assert len(moe_indices) == num_chunks
    assert d0_idx < se_idx < moe_indices[0]

    # Exact per-chunk data-dependency ordering:
    #   wait(moe <- ev_d[c]) < moe(c) < record(moe, ev_moe[c])
    #   < wait(c_stream <- ev_moe[c]) < combine(c) < record(c_stream, ev_c[c])
    combine_indices = [i for i, e in enumerate(timeline) if e[0] == "combine"]
    assert len(combine_indices) == num_chunks
    for c in range(num_chunks):
        c_stream = "last_comb" if c == num_chunks - 1 else "comm"
        wait_d_idx = timeline.index(("wait", "moe", f"ev_d{c}"))
        rec_moe_idx = timeline.index(("record", "moe", f"ev_moe{c}"))
        wait_moe_idx = timeline.index(("wait", c_stream, f"ev_moe{c}"))
        rec_c_idx = timeline.index(("record", c_stream, f"ev_c{c}"))
        assert (
            wait_d_idx
            < moe_indices[c]
            < rec_moe_idx
            < wait_moe_idx
            < combine_indices[c]
            < rec_c_idx
        )
        if c >= 2:
            # Slot reuse guard before MoE(c) overwrites ws13/expert_out[c % 2].
            wait_reuse_idx = timeline.index(("wait", "moe", f"ev_c{c - 2}"))
            assert wait_reuse_idx < moe_indices[c]

    # Last combine on primary high-priority stream serializes behind C(last-1).
    wait_prev_c_idx = timeline.index(("wait", "last_comb", f"ev_c{num_chunks - 2}"))
    assert wait_prev_c_idx < combine_indices[-1]

    # Pipeline exit synchronization & deferred C(last) contract.
    last_ev_c = f"ev_c{num_chunks - 1}"
    prev_ev_c = f"ev_c{num_chunks - 2}"
    wait_moe_last_idx = timeline.index(("wait", "compute", f"ev_moe{num_chunks - 1}"))
    assert wait_moe_last_idx > combine_indices[-1]
    if defer_last:
        assert pending is not None
        assert pending.ready_rows == (num_chunks - 1) * chunk_cap
        assert pending.done_event.name == last_ev_c
        assert ("wait", "compute", last_ev_c) not in timeline
        # compute_stream waits on C(last-1) ONLY at exit (after MoE(last) & C(last)
        # enqueue), never before W2(last).
        wait_prev_exit_idx = timeline.index(("wait", "compute", prev_ev_c))
        assert wait_prev_exit_idx > wait_moe_last_idx
    else:
        assert pending is None
        assert ("wait", "compute", prev_ev_c) not in timeline
        assert timeline.index(("wait", "compute", last_ev_c)) > wait_moe_last_idx

    # Identity experts with top_k=2, weight=0.5 -> output == a1.
    torch.testing.assert_close(out, a1)


def test_chunk_pipeline_green_ctx_asymmetric_chunk_sizes_split_w2_per_chunk(
    monkeypatch: pytest.MonkeyPatch,
):
    """Positive SPLIT_W2_MIN_TOKENS gates c==0 and c==last independently by each
    boundary chunk's DP-consistent `chunk_sizes[c]` rather than global chunk_cap."""
    # Case 1: Asymmetric small chunk 0 (4 < 8) keeps W13+W2 fused on moe_stream
    # while large chunk 2 (8 >= 8) splits onto compute_stream.
    calls1, tl1, out1, a1_1, _ = _run_green_ctx_w2_overlap_scenario(
        monkeypatch,
        num_chunks=3,
        chunk_cap=8,
        chunk_sizes=(4, 8, 8),
        split_w2_min_tokens=8,
        defer_last=False,
    )
    assert calls1 == [
        ("fused", "moe", 156),
        ("fused", "moe", 156),
        ("w13", "moe", 156),
        ("w2", "compute", None),
    ]
    assert ("wait", "compute", "ev_d1") not in tl1
    assert ("wait", "moe", "ev_moe0") not in tl1
    assert ("record", "moe", "ev_moe0") in tl1
    assert ("wait", "compute", "ev_c1") in tl1
    assert ("record", "compute", "ev_moe2") in tl1
    torch.testing.assert_close(out1, a1_1)

    # Case 2: Large chunk 0 (8 >= 8) splits while small tail chunk 2 (4 < 8)
    # stays fused on moe_stream, and tail-overlap shared_experts does not emit a
    # redundant wait(moe <- ev_moe2) since W2(2) ran on moe_stream.
    calls2, tl2, out2, a1_2, _ = _run_green_ctx_w2_overlap_scenario(
        monkeypatch,
        num_chunks=3,
        chunk_cap=8,
        chunk_sizes=(8, 8, 4),
        split_w2_min_tokens=8,
        defer_last=False,
        overlap_tail_shared=True,
    )
    assert calls2 == [
        ("w13", "moe", 156),
        ("w2", "compute", None),
        ("fused", "moe", 156),
        ("fused", "moe", 156),
    ]
    assert ("wait", "compute", "ev_d1") in tl2
    assert ("record", "compute", "ev_moe0") in tl2
    assert ("wait", "moe", "ev_moe0") in tl2
    assert ("wait", "compute", "ev_c1") not in tl2
    assert ("record", "moe", "ev_moe2") in tl2
    assert ("wait", "moe", "ev_moe2") not in tl2
    torch.testing.assert_close(out2, a1_2)


def test_chunk_pipeline_tail_shared_overlap_vs_defer_last_combine(
    monkeypatch: pytest.MonkeyPatch,
):
    """VLLM_MOE_SHARED_EXPERT_OVERLAP_TAIL_COMBINE=1 moves shared_experts from
    the D(0) window to C(last) and forces C(last) synchronous (disabling
    deferred C(last) overlap for Kimi-K3.1)."""
    _, tl_tail, _, _, pending_tail = _run_green_ctx_w2_overlap_scenario(
        monkeypatch,
        num_chunks=2,
        chunk_cap=4,
        split_w2_min_tokens=0,
        defer_last=True,
        overlap_tail_shared=True,
    )
    assert pending_tail is None
    assert ("wait", "compute", "ev_c1") in tl_tail
    se_idx = tl_tail.index(("shared_experts", "moe"))
    comb_last_idx = max(i for i, e in enumerate(tl_tail) if e[0] == "combine")
    assert comb_last_idx < se_idx < tl_tail.index(("wait", "compute", "ev_c1"))

    # With tail shared overlap OFF, shared_experts runs during D(0) and C(last)
    # remains deferred.
    _, tl_head, _, _, pending_head = _run_green_ctx_w2_overlap_scenario(
        monkeypatch,
        num_chunks=2,
        chunk_cap=4,
        split_w2_min_tokens=0,
        defer_last=True,
        overlap_tail_shared=False,
    )
    assert pending_head is not None and pending_head.ready_rows == 4
    assert ("wait", "compute", "ev_c1") not in tl_head
    assert tl_head.index(("shared_experts", "compute")) < max(
        i for i, e in enumerate(tl_head) if e[0] == "combine"
    )
