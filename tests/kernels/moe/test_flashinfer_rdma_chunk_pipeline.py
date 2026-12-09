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
            acc = torch.zeros((num_tokens, self.hidden), dtype=torch.float32)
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
    with pytest.raises(ValueError, match="length 2"):
        FlashInferRdmaPrepareAndFinalize(
            buffers=(buf0, buf1, buf0),  # type: ignore[arg-type]
            max_tokens_per_rank=chunk_cap,
            num_dispatchers=1,
            chunk_pipeline=True,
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
