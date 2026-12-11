# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import math
from dataclasses import dataclass
from typing import Any, NamedTuple
from unittest import mock

import pytest
import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.distributed.device_communicators.all2all import FlashInferRdmaAll2AllManager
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
from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    BatchedHummingGroupedExperts,
    _disable_pdl_in_tuning_config,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
    FlashInferRdmaPrepareAndFinalize,
    split_wave_topk_ids,
)
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExpertsOrder,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
)
from vllm.model_executor.layers.quantization.utils.humming.moe import (
    make_humming_moe_quant_config,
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


class _SimRdmaMoeAlltoAll:
    """Exact single-rank CPU simulator of FlashInfer `RdmaMoeAlltoAll` with
    `combine(..., accumulate=True)` (0rz/flashinfer!70)."""

    def __init__(
        self,
        *,
        capacity: int,
        hidden: int,
        num_experts: int,
        combine_reduction: str = "fp32",
    ):
        self.num_ranks = 1
        self.num_max_dispatch_tokens_per_rank = capacity
        self.hidden = hidden
        self.num_experts = num_experts
        self.dispatch_dtype = "bf16"
        self.communication_dtype = "bf16"
        self.combine_reduction = combine_reduction
        self._pending = False
        self.dispatch_calls: list[dict[str, Any]] = []
        self.combine_calls: list[dict[str, Any]] = []
        self.hook_calls = 0

    def dispatch(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        *,
        input_dtype: str = "bf16",
        output_dtype: str = "wire",
        nvfp4_global_scale: float = 256.0,
        topk_weights: torch.Tensor | None = None,
        out: tuple[torch.Tensor, ...] | None = None,
        return_recv_hook: bool = False,
    ) -> _SimDispatchResult:
        if self._pending:
            raise RuntimeError("outstanding receive hook not invoked")
        assert x.dtype == torch.bfloat16 and x.is_contiguous()
        assert topk_idx.dtype == torch.int32 and topk_idx.is_contiguous()
        assert x.shape == (topk_idx.shape[0], self.hidden)
        assert x.shape[0] <= self.num_max_dispatch_tokens_per_rank
        if self.combine_reduction == "bf16_local_partial_planned":
            assert topk_weights is not None and topk_weights.dtype == torch.float32
        else:
            assert topk_weights is None

        num_tokens, top_k = topk_idx.shape
        cap = self.num_ranks * self.num_max_dispatch_tokens_per_rank
        expected_shapes = (
            (self.num_experts, cap, self.hidden),
            (self.num_experts, cap, 0),
            (self.num_experts,),
            (self.num_experts, cap),
            (self.num_experts, self.num_ranks),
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
                topk_idx=topk_idx.clone(),
                return_recv_hook=return_recv_hook,
                output_dtype=output_dtype,
                out_ptrs=(
                    None if out is None else tuple(tensor.data_ptr() for tensor in out)
                ),
            )
        )

        # Map (token, k) -> slot index inside expert e
        token_slots: list[tuple[int, int, int, int]] = []
        for t in range(num_tokens):
            seen: set[int] = set()
            for k in range(top_k):
                e = int(topk_idx[t, k].item())
                if e < 0:
                    continue
                assert 0 <= e < self.num_experts
                assert e not in seen, f"duplicate expert {e} for token {t}"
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
        hook = None
        if return_recv_hook:
            self._pending = True

            def _hook() -> None:
                self._pending = False
                self.hook_calls += 1

            hook = _hook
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
        accumulate: bool = False,
    ) -> _SimCombineResult:
        if self._pending:
            raise RuntimeError("outstanding receive hook not invoked")
        assert isinstance(accumulate, bool)
        if accumulate and out is None:
            raise ValueError("accumulate=True requires an explicit out tensor")
        assert handle["owner"] is self
        assert x.shape == (
            self.num_experts,
            self.num_ranks * self.num_max_dispatch_tokens_per_rank,
            self.hidden,
        )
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
                accumulate=accumulate,
                return_recv_hook=return_recv_hook,
                out_ptr=None if out is None else out.data_ptr(),
            )
        )

        num_tokens = handle["num_tokens"]
        output = (
            torch.empty((num_tokens, self.hidden), dtype=torch.bfloat16)
            if out is None
            else out
        )

        def _do_reduce() -> None:
            acc = (
                output.to(torch.float32).clone()
                if accumulate
                else torch.zeros((num_tokens, self.hidden), dtype=torch.float32)
            )
            for t, k, e, slot in handle["token_slots"]:
                acc[t] += float(weights[t, k].item()) * x[e, slot].to(torch.float32)
            output.copy_(acc.to(torch.bfloat16))

        if return_recv_hook:
            self._pending = True

            def _hook() -> None:
                self._pending = False
                self.hook_calls += 1
                _do_reduce()

            return _SimCombineResult(output, _hook)

        _do_reduce()
        return _SimCombineResult(output, None)


class _LinearSliceableBatchedExperts(mk.FusedMoEExpertsModular):
    """Exact analytical batched MoE expert kernel for CPU equivalence tests.

    Computes `y_e = (x_e @ w1_e) @ w2_e` per expert `e` on valid rows
    `[:expert_num_tokens[e]]` and supports `apply_expert_slice`.
    """

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int,
        num_dispatchers: int,
    ):
        super().__init__(
            moe_config=moe_config,
            quant_config=quant_config,
            max_num_tokens=max_num_tokens,
            num_dispatchers=num_dispatchers,
        )
        self.slice_calls: list[tuple[int, int, int, int, int]] = []
        self.recorded_num_sms: list[int | None] = []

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

    def supports_expert_slice(self) -> bool:
        return True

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

    def workspace_shapes_for_expert_slice(
        self,
        M: int,
        topk: int,
        activation: MoEActivation,
        num_slice_experts: int,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        assert self.max_num_tokens is not None and self.num_dispatchers is not None
        cap = self.max_num_tokens * self.num_dispatchers
        n = self.moe_config.intermediate_size_per_partition
        k = self.moe_config.hidden_dim
        return (
            (num_slice_experts, cap, n),
            (num_slice_experts, cap, n),
            (num_slice_experts, cap, k),
        )

    @staticmethod
    def _run_experts(
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1_slice: torch.Tensor,
        w2_slice: torch.Tensor,
        counts: torch.Tensor,
    ) -> None:
        num_e = w1_slice.shape[0]
        assert hidden_states.shape[0] == num_e
        assert output.shape[0] == num_e
        assert counts.shape == (num_e,)
        for e in range(num_e):
            n = int(counts[e].item())
            if n == 0:
                continue
            x_e = hidden_states[e, :n].to(torch.float32)
            mid = torch.nn.functional.silu(x_e @ w1_slice[e].to(torch.float32).T)
            output[e, :n] = (mid @ w2_slice[e].to(torch.float32).T).to(torch.bfloat16)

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
        self._run_experts(
            output, hidden_states, w1, w2, expert_tokens_meta.expert_num_tokens
        )

    def apply_expert_slice(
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
        expert_start: int,
        expert_end: int,
        num_sms: int | None = None,
    ) -> None:
        assert expert_tokens_meta is not None
        assert expert_tokens_meta.expert_num_tokens is not None
        self.recorded_num_sms.append(num_sms)
        self.slice_calls.append(
            (
                expert_start,
                expert_end,
                output.data_ptr(),
                workspace13.data_ptr(),
                workspace2.data_ptr(),
            )
        )
        self._run_experts(
            output,
            hidden_states,
            w1[expert_start:expert_end],
            w2[expert_start:expert_end],
            expert_tokens_meta.expert_num_tokens,
        )


def test_split_wave_topk_ids_partition_invariants_and_eplb():
    ep_size = 4
    num_local = 6
    half_local = num_local // 2
    num_global = ep_size * num_local

    # Mix valid ids across all ranks/halves plus -1 padding slots.
    topk_ids = torch.tensor(
        [
            [0, 2, 3, 5, 6, 11],
            [12, 14, 15, 17, 18, 23],
            [-1, 1, 4, -1, 20, 21],
        ],
        dtype=torch.int32,
    )
    g2p = torch.arange(num_global - 1, -1, -1, dtype=torch.int32)

    for mapping in (None, g2p):
        w0, w1 = split_wave_topk_ids(topk_ids, num_local, mapping)
        assert w0.shape == topk_ids.shape and w0.dtype == torch.int32
        assert w1.shape == topk_ids.shape and w1.dtype == torch.int32

        expected_phys = (
            topk_ids
            if mapping is None
            else torch.where(topk_ids >= 0, mapping[topk_ids.clamp(min=0)], topk_ids)
        )
        for t in range(topk_ids.shape[0]):
            for k in range(topk_ids.shape[1]):
                orig = int(expected_phys[t, k].item())
                v0 = int(w0[t, k].item())
                v1 = int(w1[t, k].item())
                if orig < 0:
                    assert v0 == -1 and v1 == -1
                else:
                    # Strictly mutually exclusive across Wave 0 and Wave 1.
                    assert (v0 >= 0) ^ (v1 >= 0)
                    if v0 >= 0:
                        assert 0 <= v0 < num_global // 2
                        reconstructed = (v0 // half_local) * num_local + (
                            v0 % half_local
                        )
                    else:
                        assert 0 <= v1 < num_global // 2
                        reconstructed = (
                            (v1 // half_local) * num_local
                            + half_local
                            + (v1 % half_local)
                        )
                    assert reconstructed == orig


@pytest.mark.parametrize("combine_reduction", ["fp32", "bf16_local_partial_planned"])
@pytest.mark.parametrize("use_eplb", [False, True])
def test_2wave_expert_pipeline_matches_monolithic_numerically(
    combine_reduction: str, use_eplb: bool
):
    torch.manual_seed(42)
    num_tokens = 12
    top_k = 6
    hidden = 4096
    inter = 64
    num_experts = 16  # single-rank EP=1 -> 16 local experts, 8 per wave

    a1 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16) * 0.2
    w1 = torch.randn((num_experts, inter, hidden), dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16) * 0.05

    # Distinct experts per token, with trailing padding tokens (-1).
    topk_ids = torch.stack([torch.randperm(num_experts)[:top_k] for _ in range(10)]).to(
        torch.int32
    )
    pad_ids = torch.full((2, top_k), -1, dtype=torch.int32)
    topk_ids = torch.cat([topk_ids, pad_ids], dim=0)
    topk_weights = torch.softmax(torch.randn((num_tokens, top_k)), dim=-1)
    g2p = torch.randperm(num_experts, dtype=torch.int32) if use_eplb else None

    pconf = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=1,
        dp_rank=0,
        ep_size=1,
        ep_rank=0,
        sp_size=1,
        use_ep=True,
        all2all_backend="flashinfer_rdma",
        enable_eplb=use_eplb,
    )
    moe_cfg = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=top_k,
        hidden_dim=hidden,
        intermediate_size=inter,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.DeepSeekV3,
        in_dtype=torch.bfloat16,
        max_num_tokens=num_tokens,
        moe_parallel_config=pconf,
        moe_backend="humming",
    )

    # Monolithic baseline
    mono_buf = _SimRdmaMoeAlltoAll(
        capacity=num_tokens,
        hidden=hidden,
        num_experts=num_experts,
        combine_reduction=combine_reduction,
    )
    mono_pf = FlashInferRdmaPrepareAndFinalize(
        buffers=mono_buf,
        max_tokens_per_rank=num_tokens,
        num_dispatchers=1,
        global_to_physical=g2p,
    )
    mono_experts = _LinearSliceableBatchedExperts(
        moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, num_tokens, 1
    )
    mono_kernel = mk.FusedMoEKernel(mono_pf, mono_experts)
    out_mono = mono_kernel.apply(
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
    assert isinstance(out_mono, torch.Tensor)

    # 2-Wave expert-partitioned pipeline
    buf0 = _SimRdmaMoeAlltoAll(
        capacity=num_tokens,
        hidden=hidden,
        num_experts=num_experts // 2,
        combine_reduction=combine_reduction,
    )
    buf1 = _SimRdmaMoeAlltoAll(
        capacity=num_tokens,
        hidden=hidden,
        num_experts=num_experts // 2,
        combine_reduction=combine_reduction,
    )
    pipe_pf = FlashInferRdmaPrepareAndFinalize(
        buffers=(buf0, buf1),
        max_tokens_per_rank=num_tokens,
        num_dispatchers=1,
        global_to_physical=g2p,
        expert_pipeline=True,
    )
    pipe_experts = _LinearSliceableBatchedExperts(
        moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, num_tokens, 1
    )
    pipe_kernel = mk.FusedMoEKernel(pipe_pf, pipe_experts)

    shared_calls: list[SharedExpertsOrder] = []

    def _fake_shared(inp: Any, order: SharedExpertsOrder) -> None:
        shared_calls.append(order)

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
        shared_experts=_fake_shared,  # type: ignore[arg-type]
        shared_experts_input=a1,
    )
    assert isinstance(out_pipe, torch.Tensor)

    # Verify numerical equivalence (Wave 0 + Wave 1 == Monolithic).
    # Wave 0 writes BF16 out, Wave 1 accumulates in FP32 onto that BF16 out,
    # so difference is bounded by <= 1 BF16 rounding step.
    torch.testing.assert_close(out_pipe, out_mono, atol=2e-2, rtol=2e-2)
    assert torch.all(out_pipe[-2:] == 0)

    # Verify dispatch / combine contract, pre-allocated out=, and non-cooperative
    # C0 hook.
    assert len(buf0.dispatch_calls) == 1
    assert len(buf1.dispatch_calls) == 1
    assert buf0.dispatch_calls[0]["return_recv_hook"] is False
    assert buf1.dispatch_calls[0]["return_recv_hook"] is False
    out_ptrs_0 = buf0.dispatch_calls[0]["out_ptrs"]
    out_ptrs_1 = buf1.dispatch_calls[0]["out_ptrs"]
    assert out_ptrs_0 is not None and out_ptrs_1 is not None
    # Non-empty tensors between Wave 0 and Wave 1 must be strictly disjoint.
    non_empty_0 = {p for p in out_ptrs_0 if p != 0}
    non_empty_1 = {p for p in out_ptrs_1 if p != 0}
    assert non_empty_0 and non_empty_0.isdisjoint(non_empty_1)
    assert len(buf0.combine_calls) == 1
    assert len(buf1.combine_calls) == 1
    assert buf0.combine_calls[0]["accumulate"] is False
    assert buf0.combine_calls[0]["return_recv_hook"] is True
    assert buf0.hook_calls == 1
    assert buf1.combine_calls[0]["accumulate"] is True
    assert buf1.combine_calls[0]["return_recv_hook"] is False
    assert buf0.combine_calls[0]["out_ptr"] == buf1.combine_calls[0]["out_ptr"]

    # Verify weight slice boundaries and buffer disjointness:
    # expert_out_0 must NOT alias workspace13, workspace2, or expert_out_1.
    assert len(pipe_experts.slice_calls) == 2
    s0_start, s0_end, out0_ptr, ws13_ptr, ws2_ptr = pipe_experts.slice_calls[0]
    s1_start, s1_end, out1_ptr, ws13_ptr_1, ws2_ptr_1 = pipe_experts.slice_calls[1]
    assert (s0_start, s0_end) == (0, num_experts // 2)
    assert (s1_start, s1_end) == (num_experts // 2, num_experts)
    assert out0_ptr not in (ws13_ptr, ws2_ptr, out1_ptr)
    assert ws13_ptr == ws13_ptr_1 and ws2_ptr == ws2_ptr_1
    assert shared_calls == [SharedExpertsOrder.MK_INTERNAL_OVERLAPPED]


def test_batched_humming_grouped_experts_slice_boundaries():
    """Verify BatchedHummingGroupedExperts.apply_expert_slice slices w1/w2 and
    all per-expert scale/zp/bias/alpha tensors and adjusts LayerConfig.num_experts."""

    @dataclass
    class _FakeMode:
        should_quantize: bool = False
        has_group_scale: bool = False
        has_secondary_scale: bool = False

    @dataclass(frozen=True)
    class _FakeDtype:
        num_bits: int = 16
        is_floating_point_type: bool = True

    @dataclass
    class _FakeLayerConfig:
        num_experts: int
        shape_n: int
        shape_k: int
        pad_shape_n: int = 0
        pad_shape_k: int = 0
        a_dtype: Any = None
        b_dtype: Any = None
        c_dtype: Any = None
        as_dtype: Any = None
        input_quant_mode: Any = None
        input_scale_group_size: int = 0

    bfloat16_dt = _FakeDtype(16)
    # 4-bit weights packed into the uint8 weight tensors below.
    uint4_dt = _FakeDtype(4, is_floating_point_type=False)
    mode = _FakeMode()
    local_e = 8
    half_e = 4
    max_tok = 4
    num_disp = 2
    hidden = 64
    inter = 32

    w1_cfg = _FakeLayerConfig(
        num_experts=local_e,
        shape_n=2 * inter,
        shape_k=hidden,
        a_dtype=bfloat16_dt,
        b_dtype=uint4_dt,
        c_dtype=bfloat16_dt,
        input_quant_mode=mode,
    )
    w2_cfg = _FakeLayerConfig(
        num_experts=local_e,
        shape_n=hidden,
        shape_k=inter,
        a_dtype=bfloat16_dt,
        b_dtype=uint4_dt,
        c_dtype=bfloat16_dt,
        input_quant_mode=mode,
    )

    w1_scale = torch.arange(local_e * 4, dtype=torch.float32).view(local_e, 4)
    w2_scale = torch.arange(local_e * 4, dtype=torch.float32).view(local_e, 4) + 100
    w1_zp = torch.arange(local_e * 2, dtype=torch.int32).view(local_e, 2)
    w2_zp = torch.arange(local_e * 2, dtype=torch.int32).view(local_e, 2) + 50
    w1_bias = torch.arange(local_e * 2 * inter, dtype=torch.bfloat16).view(
        local_e, 2 * inter
    )
    w2_bias = torch.arange(local_e * hidden, dtype=torch.bfloat16).view(local_e, hidden)
    w1_gscale = torch.arange(local_e, dtype=torch.float32) + 1.0
    w2_gscale = torch.arange(local_e, dtype=torch.float32) + 10.0

    qcfg = make_humming_moe_quant_config(
        quant_dtype=None,
        weight_dtype=torch.uint8,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w1_zp=w1_zp,
        w2_zp=w2_zp,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        w1_gscale=w1_gscale,
        w2_gscale=w2_gscale,
        humming_configs={"w13": w1_cfg, "w2": w2_cfg},  # type: ignore[dict-item]
    )

    pconf = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=2,
        dp_rank=0,
        ep_size=2,
        ep_rank=0,
        sp_size=1,
        use_ep=True,
        all2all_backend="flashinfer_rdma",
        enable_eplb=False,
    )
    moe_cfg = FusedMoEConfig(
        num_experts=local_e * 2,
        experts_per_token=2,
        hidden_dim=hidden,
        intermediate_size=inter,
        num_local_experts=local_e,
        num_logical_experts=local_e * 2,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.DeepSeekV3,
        in_dtype=torch.bfloat16,
        max_num_tokens=max_tok,
        moe_parallel_config=pconf,
        moe_backend="humming",
    )

    fake_dtypes = mock.MagicMock()
    fake_dtypes.bfloat16 = bfloat16_dt
    fake_gemm_type = mock.MagicMock()
    fake_gemm_type.value = "grouped_masked"
    fake_gemm_enum = mock.MagicMock()
    fake_gemm_enum.INDEXED = object()
    fake_gemm_enum.GROUPED_MASKED = fake_gemm_type

    recorded_forwards: list[dict[str, Any]] = []

    def _fake_humming_forward(cfg: Any, **kwargs: Any) -> torch.Tensor:
        recorded_forwards.append(dict(cfg=cfg, **kwargs))
        return kwargs["outputs"]

    fake_hm = mock.MagicMock()
    fake_hm.dtypes = fake_dtypes
    fake_hm.GemmType = fake_gemm_enum
    fake_hm.humming_forward = _fake_humming_forward
    fake_hm.get_heuristics_config = mock.MagicMock(
        return_value=[[0, 1024, {"block_shape": [16, 64, 64]}]]
    )

    def _fake_masked_act(
        inp: torch.Tensor, out: torch.Tensor, counts: torch.Tensor, params: Any
    ) -> torch.Tensor:
        # Verify row count matches half_e * max_tok * num_disp exactly.
        assert inp.shape[0] == half_e * max_tok * num_disp
        assert out.shape[0] == half_e * max_tok * num_disp
        assert counts.numel() == half_e
        return out

    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe._hm",
            fake_hm,
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe."
            "create_humming_locks",
            return_value=torch.zeros(8, dtype=torch.int32),
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe."
            "BatchedHummingGroupedExperts.humming_gemm_type",
            return_value=fake_gemm_type,
        ),
        mock.patch.dict("sys.modules", {"vllm.utils.humming": fake_hm}),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe."
            "has_humming",
            return_value=False,
        ),
    ):
        experts = BatchedHummingGroupedExperts(
            moe_config=moe_cfg,
            quant_config=qcfg,
            max_num_tokens=max_tok,
            num_dispatchers=num_disp,
        )

    assert experts.supports_expert_slice() is True
    ws1_s, ws2_s, out_s = experts.workspace_shapes_for_expert_slice(
        max_tok, 2, MoEActivation.SILU, half_e
    )
    assert out_s == (half_e, max_tok * num_disp, hidden)

    w1 = torch.arange(local_e * 2 * inter * hidden, dtype=torch.uint8).view(
        local_e, 2 * inter, hidden
    )
    w2 = torch.arange(local_e * hidden * inter, dtype=torch.uint8).view(
        local_e, hidden, inter
    )
    ws13 = torch.empty(ws1_s, dtype=torch.bfloat16)
    ws2 = torch.empty(ws2_s, dtype=torch.bfloat16)
    out0 = torch.empty(out_s, dtype=torch.bfloat16)
    out1 = torch.empty(out_s, dtype=torch.bfloat16)
    inp_wave = torch.zeros((half_e, max_tok * num_disp, hidden), dtype=torch.bfloat16)
    topk_ids = torch.zeros((max_tok, 2), dtype=torch.int32)
    topk_weights = torch.ones((max_tok, 2), dtype=torch.float32)
    counts = torch.ones((half_e,), dtype=torch.int32)
    meta = mk.ExpertTokensMetadata(expert_num_tokens=counts, expert_num_tokens_cpu=None)

    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe._hm",
            fake_hm,
        ),
        mock.patch(
            "vllm.model_executor.layers.quantization.utils.humming."
            "masked_activation.masked_activation_params",
            return_value="silu",
        ),
        mock.patch(
            "vllm.model_executor.layers.quantization.utils.humming."
            "masked_activation.masked_gated_activation",
            side_effect=_fake_masked_act,
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe."
            "has_humming",
            return_value=False,
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe."
            "get_forward_context",
            return_value=mock.MagicMock(dp_metadata=None),
        ),
    ):
        experts.apply_expert_slice(
            output=out0,
            hidden_states=inp_wave,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=local_e,
            expert_map=None,
            a1q_scale=None,
            a2_scale=None,
            workspace13=ws13,
            workspace2=ws2,
            expert_tokens_meta=meta,
            apply_router_weight_on_input=False,
            expert_start=0,
            expert_end=half_e,
        )
        experts.apply_expert_slice(
            output=out1,
            hidden_states=inp_wave,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=local_e,
            expert_map=None,
            a1q_scale=None,
            a2_scale=None,
            workspace13=ws13,
            workspace2=ws2,
            expert_tokens_meta=meta,
            apply_router_weight_on_input=False,
            expert_start=half_e,
            expert_end=local_e,
        )

    assert len(recorded_forwards) == 4
    w13_wave0, w2_wave0, w13_wave1, w2_wave1 = recorded_forwards
    # Wave 0: exact [0:half_e] zero-copy slices and num_experts == half_e.
    assert w13_wave0["cfg"].num_experts == half_e
    assert w2_wave0["cfg"].num_experts == half_e
    assert torch.equal(w13_wave0["weight"], w1[0:half_e])
    assert torch.equal(w2_wave0["weight"], w2[0:half_e])
    assert torch.equal(w13_wave0["weight_scale"], w1_scale[0:half_e])
    assert torch.equal(w2_wave0["weight_scale"], w2_scale[0:half_e])
    assert torch.equal(w13_wave0["zero_point"], w1_zp[0:half_e])
    assert torch.equal(w2_wave0["zero_point"], w2_zp[0:half_e])
    assert torch.equal(w13_wave0["bias"], w1_bias[0:half_e])
    assert torch.equal(w2_wave0["bias"], w2_bias[0:half_e])
    assert torch.equal(w13_wave0["weight_scale_2"], w1_gscale[0:half_e])
    assert torch.equal(w2_wave0["weight_scale_2"], w2_gscale[0:half_e])
    # Wave 1: exact [half_e:local_e] zero-copy slices and num_experts == half_e.
    assert w13_wave1["cfg"].num_experts == half_e
    assert w2_wave1["cfg"].num_experts == half_e
    assert torch.equal(w13_wave1["weight"], w1[half_e:local_e])
    assert torch.equal(w2_wave1["weight"], w2[half_e:local_e])
    assert torch.equal(w13_wave1["weight_scale"], w1_scale[half_e:local_e])
    assert torch.equal(w2_wave1["weight_scale"], w2_scale[half_e:local_e])
    assert torch.equal(w13_wave1["zero_point"], w1_zp[half_e:local_e])
    assert torch.equal(w2_wave1["zero_point"], w2_zp[half_e:local_e])
    assert torch.equal(w13_wave1["bias"], w1_bias[half_e:local_e])
    assert torch.equal(w2_wave1["bias"], w2_bias[half_e:local_e])
    assert torch.equal(w13_wave1["weight_scale_2"], w1_gscale[half_e:local_e])
    assert torch.equal(w2_wave1["weight_scale_2"], w2_gscale[half_e:local_e])


def test_all2all_utils_wires_asymmetric_sm_handles_and_fallbacks(monkeypatch):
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
            self,
            x: Any,
            handle: Any,
            *,
            accumulate: bool = False,
            **kw: Any,
        ) -> Any:
            return None

    fake_comm = mock.MagicMock()
    fake_comm.RdmaMoeAlltoAll = _FakeAlltoAll
    fake_comm.RdmaMoeAlltoAllConfig = _FullFakeConfig

    pconf = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=16,
        dp_rank=0,
        ep_size=16,
        ep_rank=0,
        sp_size=1,
        use_ep=True,
        all2all_backend="flashinfer_rdma",
        enable_eplb=False,
    )
    moe_cfg = FusedMoEConfig(
        num_experts=384,
        experts_per_token=6,
        hidden_dim=5120,
        intermediate_size=2304,
        num_local_experts=24,
        num_logical_experts=384,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.DeepSeekV3,
        in_dtype=torch.bfloat16,
        max_num_tokens=384,
        moe_parallel_config=pconf,
        moe_backend="humming",
    )

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", "1")
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_COMM_MODE", raising=False)
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_PIPELINE_FULL_SMS", raising=False)
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_PIPELINE_OVERLAP_SMS", raising=False)

    fake_vllm_cfg = mock.MagicMock()
    fake_vllm_cfg.parallel_config.use_ubatching = False

    def _fake_a2a_init(self: Any, cpu_group: Any, tcp_store_group: Any = None) -> None:
        self.cpu_group = cpu_group
        self.world_size = 16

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
    ):
        mgr = FlashInferRdmaAll2AllManager(mock.MagicMock())
        pf = maybe_make_prepare_finalize(
            moe=moe_cfg,
            quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
            all2all_manager=mgr,
        )
        assert isinstance(pf, FlashInferRdmaPrepareAndFinalize)
        assert pf.supports_expert_pipeline() is True
        assert pf._pipeline_dispatch_out_cache is mgr.get_pipeline_dispatch_out_cache()
        buf0, buf1 = pf.buffers
        assert buf0 is not buf1
        assert buf0.kw["num_experts"] == 192
        assert buf1.kw["num_experts"] == 192
        assert buf0.kw["config"].communication_mode == "legacy"
        assert buf0.kw["config"].dispatch_num_sms == 24
        assert buf0.kw["config"].combine_num_sms == 24
        assert buf1.kw["config"].dispatch_num_sms == 24
        assert buf1.kw["config"].combine_num_sms == 64
        assert math.ceil(192 / 24) < 15

        # Large expert count E_wave=512 clamps overlap_sms=24 -> 37 (ceil=14 < 15).
        cfg_large = FlashInferRdmaAll2AllManager._build_config(
            "bf16",
            num_experts=512,
            capacity=384,
            dispatch_num_sms=24,
            combine_num_sms=64,
            device_num_sms=188,
        )
        assert cfg_large.dispatch_num_sms == 37
        assert cfg_large.combine_num_sms == 64
        assert math.ceil(512 / cfg_large.dispatch_num_sms) == 14 < 15

        # Fallback to monolithic when DBO is enabled.
        fake_vllm_cfg.parallel_config.use_ubatching = True
        pf_dbo = maybe_make_prepare_finalize(
            moe=moe_cfg,
            quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
            all2all_manager=mgr,
        )
        assert isinstance(pf_dbo, FlashInferRdmaPrepareAndFinalize)
        assert pf_dbo.supports_expert_pipeline() is False
        assert pf_dbo.buffers[0].kw["num_experts"] == 384

        # Fallback to monolithic when combine lacks `accumulate` parameter.
        fake_vllm_cfg.parallel_config.use_ubatching = False

        class _OldAlltoAll:
            def __init__(self, **kw: Any):
                self.kw = kw

            def combine(self, x: Any, handle: Any, *, out: Any = None) -> Any:
                return None

        fake_comm.RdmaMoeAlltoAll = _OldAlltoAll
        pf_old = maybe_make_prepare_finalize(
            moe=moe_cfg,
            quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
            all2all_manager=mgr,
        )
        assert isinstance(pf_old, FlashInferRdmaPrepareAndFinalize)
        assert pf_old.supports_expert_pipeline() is False


def test_2wave_pipeline_reuses_dispatch_out_across_layers_without_record_stream(
    monkeypatch,
):
    """Persistent wave dispatch output buffers are shared across MoE layers via
    the manager cache, cleared on destroy(), and never invoke record_stream."""
    torch.manual_seed(7)
    num_tokens = 8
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
    topk_weights = torch.softmax(torch.randn((num_tokens, top_k)), dim=-1)

    pconf = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=1,
        dp_rank=0,
        ep_size=1,
        ep_rank=0,
        sp_size=1,
        use_ep=True,
        all2all_backend="flashinfer_rdma",
        enable_eplb=False,
    )
    moe_cfg = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=top_k,
        hidden_dim=hidden,
        intermediate_size=inter,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.DeepSeekV3,
        in_dtype=torch.bfloat16,
        max_num_tokens=num_tokens,
        moe_parallel_config=pconf,
        moe_backend="humming",
    )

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

    buf0 = _SimRdmaMoeAlltoAll(
        capacity=num_tokens, hidden=hidden, num_experts=num_experts // 2
    )
    buf1 = _SimRdmaMoeAlltoAll(
        capacity=num_tokens, hidden=hidden, num_experts=num_experts // 2
    )
    shared_cache = mgr.get_pipeline_dispatch_out_cache()
    layer0_pf = FlashInferRdmaPrepareAndFinalize(
        buffers=(buf0, buf1),
        max_tokens_per_rank=num_tokens,
        num_dispatchers=1,
        expert_pipeline=True,
        pipeline_dispatch_out_cache=shared_cache,
    )
    layer1_pf = FlashInferRdmaPrepareAndFinalize(
        buffers=(buf0, buf1),
        max_tokens_per_rank=num_tokens,
        num_dispatchers=1,
        expert_pipeline=True,
        pipeline_dispatch_out_cache=shared_cache,
    )
    experts = _LinearSliceableBatchedExperts(
        moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, num_tokens, 1
    )
    kernel0 = mk.FusedMoEKernel(layer0_pf, experts)
    kernel1 = mk.FusedMoEKernel(layer1_pf, experts)

    def _forbid_record_stream(self: torch.Tensor, stream: Any) -> None:
        raise AssertionError("record_stream must not be called in 2-wave pipeline")

    monkeypatch.setattr(torch.Tensor, "record_stream", _forbid_record_stream)

    out0 = kernel0.apply(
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
    out1 = kernel1.apply(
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
    assert isinstance(out0, torch.Tensor) and isinstance(out1, torch.Tensor)
    torch.testing.assert_close(out0, out1)

    # Both layers reuse the exact same persistent wave dispatch buffers.
    assert len(shared_cache) == 2
    assert buf0.dispatch_calls[0]["out_ptrs"] == buf0.dispatch_calls[1]["out_ptrs"]
    assert buf1.dispatch_calls[0]["out_ptrs"] == buf1.dispatch_calls[1]["out_ptrs"]
    non_empty_0 = {p for p in buf0.dispatch_calls[0]["out_ptrs"] if p != 0}
    non_empty_1 = {p for p in buf1.dispatch_calls[0]["out_ptrs"] if p != 0}
    assert non_empty_0 and non_empty_0.isdisjoint(non_empty_1)

    mgr.destroy()
    assert len(mgr.get_pipeline_dispatch_out_cache()) == 0


def test_get_wave_dispatch_out_codec_layouts_and_capture_guard():
    """Verify exact 5-tensor shapes/dtypes for all FlashInfer dispatch codecs
    (raw MXFP8, bf16, fp8, nvfp4) and ensure capture-pool tensors are never
    cached on `self` or the manager cache."""

    @dataclass(frozen=True)
    class _Layout:
        data_bytes: int
        scale_bytes: int

    class _CodecBuf:
        def __init__(
            self,
            dispatch_dtype: str,
            *,
            communication_dtype: str = "bf16",
            dispatch_layout: Any = None,
            hidden: int = 5120,
            num_experts: int = 192,
            num_ranks: int = 16,
            device: torch.device | None = None,
        ):
            self.dispatch_dtype = dispatch_dtype
            self.communication_dtype = communication_dtype
            self.dispatch_layout = dispatch_layout
            self.hidden = hidden
            self.num_experts = num_experts
            self.num_ranks = num_ranks
            self.device = device or torch.device("cpu")

        def dispatch(self, x: Any, topk_idx: Any, *, out: Any = None, **kw: Any) -> Any:
            return None

    local_e = 12
    world_size = 16
    max_tok = 4
    cap = world_size * max_tok
    hidden = 5120
    dev = torch.device("cpu")

    # 1. Raw MXFP8 opaque dispatch (with scales)
    raw_buf = _CodecBuf(
        "raw",
        dispatch_layout=_Layout(data_bytes=hidden, scale_bytes=hidden // 32),
    )
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=(raw_buf, _CodecBuf("bf16")),
        max_tokens_per_rank=max_tok,
        num_dispatchers=world_size,
        expert_pipeline=True,
    )
    raw_x = torch.empty((2, hidden), dtype=torch.float8_e4m3fn)
    raw_scales = torch.empty((2, hidden // 128), dtype=torch.int32)
    out_raw = pf._get_wave_dispatch_out(
        raw_buf,
        local_experts=local_e,
        hidden_size=hidden,
        output_dtype="wire",
        device=dev,
        raw_x=raw_x,
        raw_scales=raw_scales,
    )
    assert out_raw is not None and len(out_raw) == 5
    assert tuple(t.shape for t in out_raw) == (
        (local_e, cap, hidden),
        (local_e, cap, hidden // 128),
        (local_e,),
        (local_e, cap),
        (local_e, world_size),
    )
    assert tuple(t.dtype for t in out_raw) == (
        torch.float8_e4m3fn,
        torch.int32,
        torch.int32,
        torch.int32,
        torch.int64,
    )

    # 2. Raw opaque dispatch without scales
    raw_no_scale_buf = _CodecBuf(
        "raw", dispatch_layout=_Layout(data_bytes=hidden, scale_bytes=0)
    )
    out_raw_ns = pf._get_wave_dispatch_out(
        raw_no_scale_buf,
        local_experts=local_e,
        hidden_size=hidden,
        output_dtype="wire",
        device=dev,
        raw_x=raw_x,
    )
    assert out_raw_ns is not None
    assert out_raw_ns[1].shape == (local_e, cap, 0)
    assert out_raw_ns[1].dtype == torch.uint8

    # 3. FP8 wire vs FP8 dequantized to BF16
    fp8_buf = _CodecBuf("fp8")
    out_fp8_wire = pf._get_wave_dispatch_out(
        fp8_buf,
        local_experts=local_e,
        hidden_size=hidden,
        output_dtype="wire",
        device=dev,
    )
    assert out_fp8_wire is not None
    assert (out_fp8_wire[0].shape, out_fp8_wire[0].dtype) == (
        (local_e, cap, hidden),
        torch.uint8,
    )
    assert (out_fp8_wire[1].shape, out_fp8_wire[1].dtype) == (
        (local_e, cap, hidden // 128),
        torch.float32,
    )
    out_fp8_bf16 = pf._get_wave_dispatch_out(
        fp8_buf,
        local_experts=local_e,
        hidden_size=hidden,
        output_dtype="bf16",
        device=dev,
    )
    assert out_fp8_bf16 is not None
    assert (out_fp8_bf16[0].shape, out_fp8_bf16[0].dtype) == (
        (local_e, cap, hidden),
        torch.bfloat16,
    )
    assert (out_fp8_bf16[1].shape, out_fp8_bf16[1].dtype) == (
        (local_e, cap, 0),
        torch.uint8,
    )

    # 4. NVFP4 wire vs NVFP4 dequantized to BF16
    nvfp4_buf = _CodecBuf("nvfp4", communication_dtype="nvfp4")
    out_nvfp4_wire = pf._get_wave_dispatch_out(
        nvfp4_buf,
        local_experts=local_e,
        hidden_size=hidden,
        output_dtype="wire",
        device=dev,
    )
    assert out_nvfp4_wire is not None
    assert (out_nvfp4_wire[0].shape, out_nvfp4_wire[0].dtype) == (
        (local_e, cap, hidden // 2),
        torch.uint8,
    )
    assert (out_nvfp4_wire[1].shape, out_nvfp4_wire[1].dtype) == (
        (local_e, cap, hidden // 16),
        torch.uint8,
    )

    # 5. Eager NVFP4 combine global_scale pre-allocation in __init__
    pf_nvfp4 = FlashInferRdmaPrepareAndFinalize(
        buffers=(nvfp4_buf, _CodecBuf("nvfp4", communication_dtype="nvfp4")),
        max_tokens_per_rank=max_tok,
        num_dispatchers=world_size,
        nvfp4_global_scale=128.0,
        expert_pipeline=True,
    )
    assert pf_nvfp4._combine_global_scale is not None
    assert pf_nvfp4._combine_global_scale.shape == (local_e, cap, 1)
    assert float(pf_nvfp4._combine_global_scale[0, 0, 0].item()) == 128.0

    # 6. CUDA Graph capture guard: allocations during capture must NOT be cached
    capture_cache: dict[tuple[Any, ...], tuple[torch.Tensor, ...]] = {}
    cuda_dev = torch.device("cuda", 0)
    real_empty = torch.empty
    real_full = torch.full

    def _cpu_empty(
        shape: Any, *, dtype: Any = None, device: Any = None
    ) -> torch.Tensor:
        return real_empty(shape, dtype=dtype, device=torch.device("cpu"))

    def _cpu_full(
        shape: Any, fill_value: Any, *, dtype: Any = None, device: Any = None
    ) -> torch.Tensor:
        return real_full(shape, fill_value, dtype=dtype, device=torch.device("cpu"))

    with (
        mock.patch("torch.cuda.is_current_stream_capturing", return_value=True),
        mock.patch("torch.empty", side_effect=_cpu_empty),
        mock.patch("torch.full", side_effect=_cpu_full),
    ):
        pf_cap = FlashInferRdmaPrepareAndFinalize(
            buffers=(
                _CodecBuf("bf16", communication_dtype="nvfp4", device=cuda_dev),
                _CodecBuf("bf16", communication_dtype="nvfp4", device=cuda_dev),
            ),
            max_tokens_per_rank=max_tok,
            num_dispatchers=world_size,
            expert_pipeline=True,
            pipeline_dispatch_out_cache=capture_cache,
        )
        assert pf_cap._combine_global_scale is None
        out_cap = pf_cap._get_wave_dispatch_out(
            pf_cap.buffers[0],
            local_experts=local_e,
            hidden_size=hidden,
            output_dtype="bf16",
            device=cuda_dev,
        )
        assert out_cap is not None
        assert len(capture_cache) == 0

        gs_cap = pf_cap._get_combine_global_scale_for_shape((local_e, cap, 1), cuda_dev)
        assert gs_cap.shape == (local_e, cap, 1)
        assert pf_cap._combine_global_scale is None


def test_expert_pipeline_forbids_silent_monolithic_fallback():
    """Verify half-expert pipeline instances raise explicitly instead of
    silently falling through to monolithic prepare()/finalize() with full
    [0, E) topk_ids."""
    num_tokens = 4
    top_k = 2
    hidden = 4096
    inter = 32
    num_experts = 8

    a1 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16)
    w1 = torch.randn((num_experts, inter, hidden), dtype=torch.bfloat16)
    w2 = torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, 4], [1, 5], [2, 6], [3, 7]], dtype=torch.int32)
    topk_weights = torch.full((num_tokens, top_k), 0.5, dtype=torch.float32)

    pconf = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=1,
        dp_rank=0,
        ep_size=1,
        ep_rank=0,
        sp_size=1,
        use_ep=True,
        all2all_backend="flashinfer_rdma",
        enable_eplb=False,
    )
    moe_cfg = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=top_k,
        hidden_dim=hidden,
        intermediate_size=inter,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.DeepSeekV3,
        in_dtype=torch.bfloat16,
        max_num_tokens=num_tokens,
        moe_parallel_config=pconf,
        moe_backend="humming",
    )

    buf0 = _SimRdmaMoeAlltoAll(
        capacity=num_tokens, hidden=hidden, num_experts=num_experts // 2
    )
    buf1 = _SimRdmaMoeAlltoAll(
        capacity=num_tokens, hidden=hidden, num_experts=num_experts // 2
    )
    pipe_pf = FlashInferRdmaPrepareAndFinalize(
        buffers=(buf0, buf1),
        max_tokens_per_rank=num_tokens,
        num_dispatchers=1,
        expert_pipeline=True,
    )
    experts = _LinearSliceableBatchedExperts(
        moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, num_tokens, 1
    )
    kernel = mk.FusedMoEKernel(pipe_pf, experts)

    # Direct monolithic prepare/finalize calls must raise RuntimeError.
    with pytest.raises(RuntimeError, match="run_expert_pipeline"):
        pipe_pf.prepare(
            a1,
            topk_weights,
            topk_ids,
            num_experts,
            None,
            False,
            FUSED_MOE_UNQUANTIZED_CONFIG,
        )
    with pytest.raises(RuntimeError, match="run_expert_pipeline"):
        pipe_pf.finalize(
            torch.empty_like(a1),
            torch.empty((num_experts // 2, num_tokens, hidden), dtype=torch.bfloat16),
            topk_weights,
            topk_ids,
            False,
            TopKWeightAndReduceDelegate(),
        )

    # Unsupported modular-kernel flags must raise NotImplementedError rather
    # than falling through to monolithic prepare() with full [0, E) ids.
    with pytest.raises(NotImplementedError, match="apply_router_weight_on_input"):
        kernel.apply(
            a1,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=num_experts,
            expert_map=None,
            apply_router_weight_on_input=True,
        )
    with pytest.raises(NotImplementedError, match="fused EPLB state"):
        kernel.apply(
            a1,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=num_experts,
            expert_map=None,
            apply_router_weight_on_input=False,
            eplb_state=mock.MagicMock(),
        )
    with (
        mock.patch.object(experts, "supports_expert_slice", return_value=False),
        pytest.raises(NotImplementedError, match="does not support expert slicing"),
    ):
        kernel.apply(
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
    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.modular_kernel.dbo_enabled",
            return_value=True,
        ),
        pytest.raises(NotImplementedError, match="DBO is enabled"),
    ):
        kernel.apply(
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
    # No dispatch should have occurred on half-expert buf0 in any rejected path.
    assert len(buf0.dispatch_calls) == 0


def test_batched_humming_expert_slice_disables_pdl_to_prevent_tensor_map_race():
    """Sliced BatchedHummingGroupedExperts calls must force `use_pdl=False` in
    both the Humming tuning config JSON and forward/input kwargs so back-to-back
    GROUPED_MASKED launches (Wave 0 w2 -> Wave 1 w13) cannot race on the
    transient `tensor_map_buffer` before `griddepcontrol.wait()`. Monolithic
    `apply()` must keep its heuristic `use_pdl=True` untouched."""
    src_cfg: list[list[Any]] = [
        [0, 160, {"block_shape": [16, 256, 64], "use_pdl": True}],
        [160, 1 << 30, {"block_shape": [32, 256, 64], "use_pdl": True}],
    ]
    disabled = _disable_pdl_in_tuning_config(src_cfg)
    assert all(cfg["use_pdl"] is False for _, _, cfg in disabled)
    # Must not mutate cached heuristic interval dicts in place.
    assert all(cfg["use_pdl"] is True for _, _, cfg in src_cfg)

    local_e = 6
    half_e = local_e // 2
    max_tok = 4
    num_disp = 2
    hidden = 64
    inter = 32

    @dataclass(frozen=True)
    class _FakeDType:
        num_bits: int
        is_floating_point_type: bool = True

    @dataclass
    class _FakeInputQuantMode:
        should_quantize: bool = False
        has_group_scale: bool = False
        has_secondary_scale: bool = False

    @dataclass
    class _FakeLayerConfig:
        num_experts: int
        shape_n: int
        shape_k: int
        pad_shape_n: int
        pad_shape_k: int
        a_dtype: _FakeDType
        b_dtype: _FakeDType
        c_dtype: _FakeDType
        as_dtype: _FakeDType
        input_quant_mode: _FakeInputQuantMode
        input_scale_group_size: int = 0

    bf16_dt = _FakeDType(num_bits=16)
    fp4_dt = _FakeDType(num_bits=4)
    qmode = _FakeInputQuantMode()
    w1_cfg = _FakeLayerConfig(
        num_experts=local_e,
        shape_n=2 * inter,
        shape_k=hidden,
        pad_shape_n=0,
        pad_shape_k=0,
        a_dtype=bf16_dt,
        b_dtype=fp4_dt,
        c_dtype=bf16_dt,
        as_dtype=bf16_dt,
        input_quant_mode=qmode,
    )
    w2_cfg = _FakeLayerConfig(
        num_experts=local_e,
        shape_n=hidden,
        shape_k=inter,
        pad_shape_n=0,
        pad_shape_k=0,
        a_dtype=bf16_dt,
        b_dtype=fp4_dt,
        c_dtype=bf16_dt,
        as_dtype=bf16_dt,
        input_quant_mode=qmode,
    )

    qcfg = make_humming_moe_quant_config(
        quant_dtype=None,
        weight_dtype=torch.uint8,
        w1_scale=torch.ones((local_e, 2 * inter), dtype=torch.float32),
        w2_scale=torch.ones((local_e, hidden), dtype=torch.float32),
        humming_configs={"w13": w1_cfg, "w2": w2_cfg},  # type: ignore[dict-item]
    )
    pconf = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=2,
        dp_rank=0,
        ep_size=2,
        ep_rank=0,
        sp_size=1,
        use_ep=True,
        all2all_backend="flashinfer_rdma",
        enable_eplb=False,
    )
    moe_cfg = FusedMoEConfig(
        num_experts=local_e * 2,
        experts_per_token=2,
        hidden_dim=hidden,
        intermediate_size=inter,
        num_local_experts=local_e,
        num_logical_experts=local_e * 2,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.DeepSeekV3,
        in_dtype=torch.bfloat16,
        max_num_tokens=max_tok,
        moe_parallel_config=pconf,
        moe_backend="humming",
    )

    fake_dtypes = mock.MagicMock()
    fake_dtypes.bfloat16 = bf16_dt
    fake_gemm_type = mock.MagicMock()
    fake_gemm_type.value = "grouped_masked"
    fake_gemm_enum = mock.MagicMock()
    fake_gemm_enum.INDEXED = object()
    fake_gemm_enum.GROUPED_MASKED = fake_gemm_type

    heuristic_intervals: list[list[Any]] = [
        [0, 160, {"block_shape": [16, 64, 64], "use_pdl": True}],
        [160, 1 << 30, {"block_shape": [32, 64, 64], "use_pdl": True}],
    ]
    recorded_forwards: list[dict[str, Any]] = []

    def _fake_humming_forward(cfg: Any, **kwargs: Any) -> torch.Tensor:
        recorded_forwards.append(dict(cfg=cfg, **kwargs))
        return kwargs["outputs"]

    fake_hm = mock.MagicMock()
    fake_hm.dtypes = fake_dtypes
    fake_hm.GemmType = fake_gemm_enum
    fake_hm.humming_forward = _fake_humming_forward
    fake_hm.get_heuristics_config = mock.MagicMock(return_value=heuristic_intervals)

    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe._hm",
            fake_hm,
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe."
            "create_humming_locks",
            return_value=torch.zeros(8, dtype=torch.int32),
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe."
            "BatchedHummingGroupedExperts.humming_gemm_type",
            return_value=fake_gemm_type,
        ),
        mock.patch.dict("sys.modules", {"vllm.utils.humming": fake_hm}),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe."
            "has_humming",
            return_value=True,
        ),
    ):
        experts = BatchedHummingGroupedExperts(
            moe_config=moe_cfg,
            quant_config=qcfg,
            max_num_tokens=max_tok,
            num_dispatchers=num_disp,
        )

    w1 = torch.zeros((local_e, 2 * inter, hidden), dtype=torch.uint8)
    w2 = torch.zeros((local_e, hidden, inter), dtype=torch.uint8)
    topk_ids = torch.zeros((max_tok, 2), dtype=torch.int32)
    topk_weights = torch.ones((max_tok, 2), dtype=torch.float32)

    ws1_full, ws2_full, out_full = experts._workspace_shapes(
        max_tok, 2, MoEActivation.SILU
    )
    ws1_half, ws2_half, out_half = experts.workspace_shapes_for_expert_slice(
        max_tok, 2, MoEActivation.SILU, half_e
    )

    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe._hm",
            fake_hm,
        ),
        mock.patch.dict("sys.modules", {"vllm.utils.humming": fake_hm}),
        mock.patch(
            "vllm.model_executor.layers.quantization.utils.humming."
            "masked_activation.masked_activation_params",
            return_value="silu",
        ),
        mock.patch(
            "vllm.model_executor.layers.quantization.utils.humming."
            "masked_activation.masked_gated_activation",
            side_effect=lambda inp, out, counts, params: out,
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe."
            "has_humming",
            return_value=True,
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe."
            "get_forward_context",
            return_value=mock.MagicMock(dp_metadata=None),
        ),
    ):
        # Monolithic apply() retains heuristic use_pdl=True.
        experts.apply(
            output=torch.empty(out_full, dtype=torch.bfloat16),
            hidden_states=torch.zeros(out_full, dtype=torch.bfloat16),
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=local_e * 2,
            expert_map=None,
            a1q_scale=None,
            a2_scale=None,
            workspace13=torch.empty(ws1_full, dtype=torch.bfloat16),
            workspace2=torch.empty(ws2_full, dtype=torch.bfloat16),
            expert_tokens_meta=mk.ExpertTokensMetadata(
                expert_num_tokens=torch.ones((local_e,), dtype=torch.int32),
                expert_num_tokens_cpu=None,
            ),
            apply_router_weight_on_input=False,
        )
        # Sliced Wave 0 & Wave 1 must both disable PDL on w13 and w2.
        for start, end in ((0, half_e), (half_e, local_e)):
            experts.apply_expert_slice(
                output=torch.empty(out_half, dtype=torch.bfloat16),
                hidden_states=torch.zeros(out_half, dtype=torch.bfloat16),
                w1=w1,
                w2=w2,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=MoEActivation.SILU,
                global_num_experts=local_e * 2,
                expert_map=None,
                a1q_scale=None,
                a2_scale=None,
                workspace13=torch.empty(ws1_half, dtype=torch.bfloat16),
                workspace2=torch.empty(ws2_half, dtype=torch.bfloat16),
                expert_tokens_meta=mk.ExpertTokensMetadata(
                    expert_num_tokens=torch.ones((half_e,), dtype=torch.int32),
                    expert_num_tokens_cpu=None,
                ),
                apply_router_weight_on_input=False,
                expert_start=start,
                expert_end=end,
            )

    assert len(recorded_forwards) == 6
    mono_calls = recorded_forwards[:2]
    sliced_calls = recorded_forwards[2:]
    for call in mono_calls:
        parsed = json.loads(call["tuning_config"])
        assert all(cfg["use_pdl"] is True for _, _, cfg in parsed)
        assert call["use_pdl"] is None
    for call in sliced_calls:
        parsed = json.loads(call["tuning_config"])
        assert all(cfg["use_pdl"] is False for _, _, cfg in parsed)
        assert call["use_pdl"] is False
    # Fallback path when has_humming() is False must also disable PDL.
    with mock.patch(
        "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe.has_humming",
        return_value=False,
    ):
        experts._sliced_tuning_config_strs.clear()
        fallback_parsed = json.loads(
            experts._get_tuning_config_str("w13", half_e, disable_pdl=True)
        )
        assert all(cfg["use_pdl"] is False for _, _, cfg in fallback_parsed)
    # Original heuristic table must remain unmutated.
    assert all(cfg["use_pdl"] is True for _, _, cfg in heuristic_intervals)


@pytest.mark.parametrize("split_c1_env", ["0", "1"])
def test_2wave_dual_comm_streams_overlap_c1_send_with_c0_recv_and_l2_prefetch(
    monkeypatch, split_c1_env
):
    """Verify 2-wave dual high-priority comm streams:
    1. D0 runs on comm_stream_0 (overlap_sms) and D1 waits _ev_d0_done on
       comm_stream_1.
    2. L2 prefetcher is invoked ONLY for Wave 0's w1[:half_local] (and scale)
       after shared_experts during D0, and joined right after MoE0 (never
       during combine).
    3. Default (`VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_SPLIT_C1=0`): C1 waits on
       `_ev_c0_done` before launching monolithic `C1` (`return_recv_hook=False`),
       then `_ev_c1_done` rejoins `compute_stream`. With `SPLIT_C1=1`, `C1_send`
       fires at `_ev_moe1_done` before waiting on `_ev_c0_done` for `C1_recv`.
    """
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_SPLIT_C1", split_c1_env)
    torch.manual_seed(11)
    num_tokens = 6
    top_k = 4
    hidden = 4096
    inter = 32
    num_experts = 8

    a1 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16) * 0.2
    w1 = torch.randn((num_experts, inter, hidden), dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16) * 0.05
    w1_scale = torch.ones((num_experts, 1), dtype=torch.float32)
    topk_ids = torch.stack(
        [torch.randperm(num_experts)[:top_k] for _ in range(num_tokens)]
    ).to(torch.int32)
    topk_weights = torch.softmax(torch.randn((num_tokens, top_k)), dim=-1)

    pconf = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=2,
        dp_rank=0,
        ep_size=2,
        ep_rank=0,
        sp_size=1,
        use_ep=True,
        all2all_backend="flashinfer_rdma",
        enable_eplb=False,
    )
    moe_cfg = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=top_k,
        hidden_dim=hidden,
        intermediate_size=inter,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.DeepSeekV3,
        in_dtype=torch.bfloat16,
        max_num_tokens=num_tokens,
        moe_parallel_config=pconf,
        moe_backend="humming",
    )

    timeline: list[str] = []
    stream_stack: list[str] = ["compute"]

    class _FakeStream:
        def __init__(self, name: str) -> None:
            self.name = name

        def wait_event(self, ev: Any) -> None:
            timeline.append(f"{self.name}.wait({ev.name})")

    class _FakeEvent:
        def __init__(self, name: str) -> None:
            self.name = name

        def record(self, stream: Any) -> None:
            timeline.append(f"{stream.name}.record({self.name})")

    class _FakeStreamCtx:
        def __init__(self, stream: Any) -> None:
            self.stream = stream

        def __enter__(self) -> None:
            stream_stack.append(self.stream.name)

        def __exit__(self, *_args: Any) -> None:
            stream_stack.pop()

    class _TracingRdmaBuf(_SimRdmaMoeAlltoAll):
        def __init__(self, label: str, **kw: Any) -> None:
            super().__init__(**kw)
            self.label = label

        def dispatch(self, x: torch.Tensor, topk_idx: torch.Tensor, **kw: Any):
            timeline.append(f"{stream_stack[-1]}:{self.label}.dispatch")
            return super().dispatch(x, topk_idx, **kw)

        def combine(self, x: torch.Tensor, handle: Any, **kw: Any):
            timeline.append(
                f"{stream_stack[-1]}:{self.label}.combine_send("
                f"hook={kw.get('return_recv_hook')},acc={kw.get('accumulate')})"
            )
            res = super().combine(x, handle, **kw)
            orig_hook = res.recv_hook
            if orig_hook is not None:

                def _traced_hook() -> None:
                    timeline.append(f"{stream_stack[-1]}:{self.label}.combine_recv")
                    orig_hook()

                return _SimCombineResult(data=res.data, recv_hook=_traced_hook)
            return res

    compute_s = _FakeStream("compute")
    comm0_s = _FakeStream("comm0")
    comm1_s = _FakeStream("comm1")

    buf0 = _TracingRdmaBuf(
        "buf0", capacity=num_tokens, hidden=hidden, num_experts=num_experts // 2
    )
    buf1 = _TracingRdmaBuf(
        "buf1", capacity=num_tokens, hidden=hidden, num_experts=num_experts // 2
    )
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=(buf0, buf1),
        max_tokens_per_rank=num_tokens,
        num_dispatchers=1,
        expert_pipeline=True,
        pipeline_comm_stream=comm0_s,  # type: ignore[arg-type]
        pipeline_comm_stream_wave1=comm1_s,  # type: ignore[arg-type]
    )
    pf._ev_prep_done = _FakeEvent("ev_prep")  # type: ignore[assignment]
    pf._ev_d0_done = _FakeEvent("ev_d0")  # type: ignore[assignment]
    pf._ev_d1_done = _FakeEvent("ev_d1")  # type: ignore[assignment]
    pf._ev_moe0_done = _FakeEvent("ev_moe0")  # type: ignore[assignment]
    pf._ev_moe1_done = _FakeEvent("ev_moe1")  # type: ignore[assignment]
    pf._ev_c0_done = _FakeEvent("ev_c0")  # type: ignore[assignment]
    pf._ev_c1_done = _FakeEvent("ev_c1")  # type: ignore[assignment]

    qcfg = FusedMoEQuantConfig.make(
        quant_dtype=None,
        w1_scale=w1_scale,
    )
    experts = _LinearSliceableBatchedExperts(moe_cfg, qcfg, num_tokens, 1)

    orig_apply_slice = experts.apply_expert_slice

    def _traced_apply_slice(*args: Any, **kw: Any) -> None:
        timeline.append(
            f"{stream_stack[-1]}:MoE({kw['expert_start']}:{kw['expert_end']})"
        )
        orig_apply_slice(*args, **kw)

    monkeypatch.setattr(experts, "apply_expert_slice", _traced_apply_slice)

    prefetch_calls: list[tuple[tuple[int, ...], ...]] = []

    class _FakeL2Prefetcher:
        def fork(self, tensors: Any, table: Any = None) -> bool:
            shapes = tuple(tuple(t.shape) for t in tensors if t is not None)
            prefetch_calls.append(shapes)
            timeline.append(f"{stream_stack[-1]}:l2_prefetch.fork")
            return True

        def join(self) -> None:
            timeline.append(f"{stream_stack[-1]}:l2_prefetch.join")

    class _FakeShared:
        def __call__(self, inp: Any, order: Any) -> None:
            timeline.append(f"{stream_stack[-1]}:shared_experts")

    # Force CUDA stream scheduling branch while executing CPU math.
    class _CudaFlagTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    a1_cuda_like = a1.as_subclass(_CudaFlagTensor)

    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.prepare_finalize."
            "flashinfer_rdma.current_stream",
            return_value=compute_s,
        ),
        mock.patch("torch.cuda.stream", _FakeStreamCtx),
    ):
        out = pf.run_expert_pipeline(
            output=torch.empty_like(a1),
            a1=a1_cuda_like,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=num_experts,
            local_num_experts=num_experts,
            expert_map=None,
            fused_experts=experts,
            shared_experts=_FakeShared(),  # type: ignore[arg-type]
            shared_experts_input=a1,
            l2_prefetcher=_FakeL2Prefetcher(),
        )

    assert out.shape == a1.shape
    # Verify Wave 0 L2 prefetch only targets w1[:half_local] and w1_scale[:half_local].
    expected_prefetch = ((num_experts // 2, inter, hidden), (num_experts // 2, 1))
    assert prefetch_calls == [expected_prefetch]
    assert timeline.index("compute:shared_experts") < timeline.index(
        "compute:l2_prefetch.fork"
    )
    assert timeline.index("compute:MoE(0:4)") < timeline.index(
        "compute:l2_prefetch.join"
    )
    # Verify dual-stream D0/D1 and C1_send || C0_recv ordering.
    assert "comm0:buf0.dispatch" in timeline
    assert "comm1.wait(ev_d0)" in timeline
    assert "comm1:buf1.dispatch" in timeline
    assert "comm0:buf0.combine_recv" in timeline
    assert "comm0.record(ev_c0)" in timeline
    idx_wait_c0 = timeline.index("comm1.wait(ev_c0)")
    idx_join_c1 = timeline.index("compute.wait(ev_c1)")
    if split_c1_env == "1":
        idx_c1_send = timeline.index("comm1:buf1.combine_send(hook=True,acc=True)")
        idx_c1_recv = timeline.index("comm1:buf1.combine_recv")
        assert idx_c1_send < idx_wait_c0 < idx_c1_recv < idx_join_c1
    else:
        idx_c1_mono = timeline.index("comm1:buf1.combine_send(hook=False,acc=True)")
        assert "comm1:buf1.combine_recv" not in timeline
        assert idx_wait_c0 < idx_c1_mono < idx_join_c1


def test_expert_pipeline_2wave_humming_sm_budgeting(monkeypatch):
    """Verify 2-wave Humming SM-budgeting resolution, capability detection,
    BatchedHummingGroupedExperts.apply_expert_slice(num_sms=...) forwarding,
    and run_expert_pipeline wave-0/wave-1 SM cap wiring."""
    torch.manual_seed(23)
    num_tokens = 4
    top_k = 2
    hidden = 4096
    inter = 32
    num_experts = 8

    buf0 = _SimRdmaMoeAlltoAll(
        capacity=num_tokens, hidden=hidden, num_experts=num_experts // 2
    )
    buf1 = _SimRdmaMoeAlltoAll(
        capacity=num_tokens, hidden=hidden, num_experts=num_experts // 2
    )
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=(buf0, buf1),
        max_tokens_per_rank=num_tokens,
        num_dispatchers=1,
        expert_pipeline=True,
    )
    pf._device_sm_count[0] = 188
    cuda_dev = torch.device("cuda", 0)
    cpu_dev = torch.device("cpu")

    # 1. _resolve_expert_pipeline_moe_sms auto mode, floor clamp, and overrides.
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_PIPELINE_MOE_SMS", raising=False)
    assert pf._resolve_expert_pipeline_moe_sms(24, cuda_dev) == 164
    assert pf._resolve_expert_pipeline_moe_sms(16, cuda_dev) == 172
    assert pf._resolve_expert_pipeline_moe_sms(120, cuda_dev) == 94
    assert pf._resolve_expert_pipeline_moe_sms(0, cuda_dev) is None
    assert pf._resolve_expert_pipeline_moe_sms(24, cpu_dev) is None

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PIPELINE_MOE_SMS", "156")
    assert pf._resolve_expert_pipeline_moe_sms(24, cuda_dev) == 156
    assert pf._resolve_expert_pipeline_moe_sms(24, cpu_dev) == 156

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PIPELINE_MOE_SMS", "0")
    assert pf._resolve_expert_pipeline_moe_sms(24, cuda_dev) is None

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PIPELINE_MOE_SMS", "-4")
    assert pf._resolve_expert_pipeline_moe_sms(24, cuda_dev) is None

    # 2. _supports_expert_slice_num_sms detection across signatures.
    class _LegacySliceExperts:
        def apply_expert_slice(
            self,
            output: torch.Tensor,
            *,
            expert_start: int,
            expert_end: int,
        ) -> None:
            del output, expert_start, expert_end

    class _KwargsSliceExperts:
        def apply_expert_slice(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

    assert pf._supports_expert_slice_num_sms(_LegacySliceExperts()) is False
    assert pf._supports_expert_slice_num_sms(_KwargsSliceExperts()) is True

    # 3. BatchedHummingGroupedExperts.apply_expert_slice forwards num_sms.
    humming = BatchedHummingGroupedExperts.__new__(BatchedHummingGroupedExperts)
    assert pf._supports_expert_slice_num_sms(humming) is True
    forwarded: list[dict[str, Any]] = []
    monkeypatch.setattr(
        humming,
        "_apply_experts",
        lambda **kwargs: forwarded.append(kwargs),
    )
    dummy = torch.empty((1,), dtype=torch.bfloat16)
    humming.apply_expert_slice(
        output=dummy,
        hidden_states=dummy,
        w1=dummy,
        w2=dummy,
        topk_weights=dummy,
        topk_ids=dummy,
        activation=MoEActivation.SILU,
        global_num_experts=num_experts // 2,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=dummy,
        workspace2=dummy,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
        expert_start=0,
        expert_end=num_experts // 2,
        num_sms=164,
    )
    assert len(forwarded) == 1
    assert forwarded[0]["expert_slice"] == (0, num_experts // 2)
    assert forwarded[0]["num_sms"] == 164

    # 4. run_expert_pipeline passes num_sms to Wave 0 and Wave 1 apply_expert_slice
    #    when use_cuda_streams is active and skips it for legacy backends.
    a1 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16) * 0.2
    w1 = torch.randn((num_experts, inter, hidden), dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16) * 0.05
    topk_ids = torch.stack(
        [torch.randperm(num_experts)[:top_k] for _ in range(num_tokens)]
    ).to(torch.int32)
    topk_weights = torch.softmax(torch.randn((num_tokens, top_k)), dim=-1)

    pconf = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=2,
        dp_rank=0,
        ep_size=2,
        ep_rank=0,
        sp_size=1,
        use_ep=True,
        all2all_backend="flashinfer_rdma",
        enable_eplb=False,
    )
    moe_cfg = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=top_k,
        hidden_dim=hidden,
        intermediate_size=inter,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.DeepSeekV3,
        in_dtype=torch.bfloat16,
        max_num_tokens=num_tokens,
        moe_parallel_config=pconf,
        moe_backend="humming",
    )

    class _NoopStream:
        def wait_event(self, _ev: Any) -> None:
            pass

    class _NoopEvent:
        def record(self, _stream: Any) -> None:
            pass

    class _NoopStreamCtx:
        def __init__(self, _stream: Any) -> None:
            pass

        def __enter__(self) -> None:
            pass

        def __exit__(self, *_args: Any) -> None:
            pass

    class _CudaFlagTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    def _make_cuda_pf() -> FlashInferRdmaPrepareAndFinalize:
        p = FlashInferRdmaPrepareAndFinalize(
            buffers=(
                _SimRdmaMoeAlltoAll(
                    capacity=num_tokens, hidden=hidden, num_experts=num_experts // 2
                ),
                _SimRdmaMoeAlltoAll(
                    capacity=num_tokens, hidden=hidden, num_experts=num_experts // 2
                ),
            ),
            max_tokens_per_rank=num_tokens,
            num_dispatchers=1,
            expert_pipeline=True,
            pipeline_comm_stream=_NoopStream(),  # type: ignore[arg-type]
            pipeline_comm_stream_wave1=_NoopStream(),  # type: ignore[arg-type]
        )
        p._ev_prep_done = _NoopEvent()  # type: ignore[assignment]
        p._ev_d0_done = _NoopEvent()  # type: ignore[assignment]
        p._ev_d1_done = _NoopEvent()  # type: ignore[assignment]
        p._ev_moe0_done = _NoopEvent()  # type: ignore[assignment]
        p._ev_moe1_done = _NoopEvent()  # type: ignore[assignment]
        p._ev_c0_done = _NoopEvent()  # type: ignore[assignment]
        p._ev_c1_done = _NoopEvent()  # type: ignore[assignment]
        return p

    a1_cuda_like = a1.as_subclass(_CudaFlagTensor)
    experts = _LinearSliceableBatchedExperts(
        moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, num_tokens, 1
    )

    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.prepare_finalize."
            "flashinfer_rdma.current_stream",
            return_value=_NoopStream(),
        ),
        mock.patch("torch.cuda.stream", _NoopStreamCtx),
    ):
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PIPELINE_MOE_SMS", "164")
        _make_cuda_pf().run_expert_pipeline(
            output=torch.empty_like(a1),
            a1=a1_cuda_like,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=num_experts,
            local_num_experts=num_experts,
            expert_map=None,
            fused_experts=experts,
        )
        assert experts.recorded_num_sms == [164, 164]

        experts.recorded_num_sms.clear()
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PIPELINE_MOE_SMS", "0")
        _make_cuda_pf().run_expert_pipeline(
            output=torch.empty_like(a1),
            a1=a1_cuda_like,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=num_experts,
            local_num_experts=num_experts,
            expert_map=None,
            fused_experts=experts,
        )
        assert experts.recorded_num_sms == [None, None]

        # Legacy backend without num_sms in apply_expert_slice must not fail.
        class _NoNumSmsExperts:
            def __init__(self, inner: _LinearSliceableBatchedExperts) -> None:
                self._inner = inner
                self.quant_config = inner.quant_config
                self.expects_unquantized_inputs = inner.expects_unquantized_inputs
                self.a2_scale = inner.a2_scale

            def supports_expert_slice(self) -> bool:
                return True

            def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
                return self._inner.finalize_weight_and_reduce_impl()

            def workspace_shapes_for_expert_slice(
                self, *args: Any, **kwargs: Any
            ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
                return self._inner.workspace_shapes_for_expert_slice(*args, **kwargs)

            def workspace_dtype(self, in_dtype: torch.dtype) -> torch.dtype:
                return self._inner.workspace_dtype(in_dtype)

            def apply_expert_slice(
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
                expert_start: int,
                expert_end: int,
            ) -> None:
                self._inner.apply_expert_slice(
                    output=output,
                    hidden_states=hidden_states,
                    w1=w1,
                    w2=w2,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    activation=activation,
                    global_num_experts=global_num_experts,
                    expert_map=expert_map,
                    a1q_scale=a1q_scale,
                    a2_scale=a2_scale,
                    workspace13=workspace13,
                    workspace2=workspace2,
                    expert_tokens_meta=expert_tokens_meta,
                    apply_router_weight_on_input=apply_router_weight_on_input,
                    expert_start=expert_start,
                    expert_end=expert_end,
                )

        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PIPELINE_MOE_SMS", "164")
        legacy_pf = _make_cuda_pf()
        legacy_experts = _NoNumSmsExperts(experts)
        assert legacy_pf._supports_expert_slice_num_sms(legacy_experts) is False
        out_legacy = legacy_pf.run_expert_pipeline(
            output=torch.empty_like(a1),
            a1=a1_cuda_like,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=num_experts,
            local_num_experts=num_experts,
            expert_map=None,
            fused_experts=legacy_experts,  # type: ignore[arg-type]
        )
        assert out_legacy.shape == a1.shape

        # Hardware GreenCtx mode: MoE0/MoE1 run on moe_stream with
        # pipeline_moe_green_sms, C1 runs on full-SM pipeline_last_combine_stream,
        # and split_c1 stays active even when comm_stream_1 aliases comm_stream_0.
        experts.recorded_num_sms.clear()
        monkeypatch.delenv("VLLM_FLASHINFER_RDMA_PIPELINE_MOE_SMS", raising=False)
        comm0 = _NoopStream()
        moe_s = _NoopStream()
        c1_s = _NoopStream()
        pf_gc = FlashInferRdmaPrepareAndFinalize(
            buffers=(
                _SimRdmaMoeAlltoAll(
                    capacity=num_tokens, hidden=hidden, num_experts=num_experts // 2
                ),
                _SimRdmaMoeAlltoAll(
                    capacity=num_tokens, hidden=hidden, num_experts=num_experts // 2
                ),
            ),
            max_tokens_per_rank=num_tokens,
            num_dispatchers=1,
            expert_pipeline=True,
            pipeline_comm_stream=comm0,  # type: ignore[arg-type]
            pipeline_comm_stream_wave1=comm0,  # type: ignore[arg-type]
            pipeline_moe_stream=moe_s,  # type: ignore[arg-type]
            pipeline_moe_green_sms=164,
            pipeline_last_combine_stream=c1_s,  # type: ignore[arg-type]
        )
        pf_gc._ev_prep_done = _NoopEvent()  # type: ignore[assignment]
        pf_gc._ev_moe_entry = _NoopEvent()  # type: ignore[assignment]
        pf_gc._ev_d0_done = _NoopEvent()  # type: ignore[assignment]
        pf_gc._ev_d1_done = _NoopEvent()  # type: ignore[assignment]
        pf_gc._ev_moe0_done = _NoopEvent()  # type: ignore[assignment]
        pf_gc._ev_moe1_done = _NoopEvent()  # type: ignore[assignment]
        pf_gc._ev_c0_done = _NoopEvent()  # type: ignore[assignment]
        pf_gc._ev_c1_done = _NoopEvent()  # type: ignore[assignment]

        out_gc = pf_gc.run_expert_pipeline(
            output=torch.empty_like(a1),
            a1=a1_cuda_like,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=num_experts,
            local_num_experts=num_experts,
            expert_map=None,
            fused_experts=experts,
        )
        assert out_gc.shape == a1.shape
        assert experts.recorded_num_sms == [164, 164]
        # Default D10B (SPLIT_C1=0) runs monolithic C0 & C1 under GreenCtx.
        assert pf_gc.buffers[0].combine_calls[0]["return_recv_hook"] is False
        assert pf_gc.buffers[1].combine_calls[0]["return_recv_hook"] is False

        # Explicit SPLIT_C1=1 retains split C0 & C1 recv hooks under GreenCtx.
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_SPLIT_C1", "1")
        out_gc_split = pf_gc.run_expert_pipeline(
            output=torch.empty_like(a1),
            a1=a1_cuda_like,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=num_experts,
            local_num_experts=num_experts,
            expert_map=None,
            fused_experts=experts,
        )
        assert out_gc_split.shape == a1.shape
        assert pf_gc.buffers[0].combine_calls[1]["return_recv_hook"] is True
        assert pf_gc.buffers[1].combine_calls[1]["return_recv_hook"] is True


@pytest.mark.parametrize(
    ("num_tokens", "prequant_flag", "expect_quantized"),
    [
        (36, True, True),
        (32, True, False),
        (36, False, False),
    ],
)
def test_expert_pipeline_mxfp8_shared_expert_reuse(
    num_tokens: int,
    prequant_flag: bool,
    expect_quantized: bool,
) -> None:
    """`run_expert_pipeline` must pass QuantizedActivation(kMxfp8Dynamic) to
    prequantized shared_experts when M > 32, and keep BF16 when M <= 32 or
    when `gate_up_proj.prequantized_input` is False."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
        _SHARED_EXPERT_PREQUANT_MIN_ROWS,
        _quantize_mxfp8_packed,
    )
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

    assert _SHARED_EXPERT_PREQUANT_MIN_ROWS == 32
    torch.manual_seed(42)
    hidden = 4096
    num_experts = 4
    capacity = 64
    a1 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16) * 0.25
    ref_codes, ref_scales = _quantize_mxfp8_packed(a1)
    layout = SimpleNamespace(data_bytes=hidden, scale_bytes=hidden // 32)

    class _RawWaveSimBuf(_SimRdmaMoeAlltoAll):
        def __init__(self, *, capacity: int, hidden: int, num_experts: int) -> None:
            super().__init__(capacity=capacity, hidden=hidden, num_experts=num_experts)
            self.dispatch_dtype = "raw"
            self.dispatch_layout: Any = layout

        def dispatch(  # type: ignore[override]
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
            assert input_dtype == "raw" and x_scales is not None
            assert out is not None and len(out) == 5
            data, scales, counts, _, _ = out
            counts.zero_()
            token_slots: list[tuple[int, int, int, int]] = []
            for t in range(x.shape[0]):
                for k in range(topk_idx.shape[1]):
                    e = int(topk_idx[t, k].item())
                    if e < 0:
                        continue
                    slot = int(counts[e].item())
                    data[e, slot] = x[t]
                    scales[e, slot] = x_scales[t]
                    counts[e] = slot + 1
                    token_slots.append((t, k, e, slot))
            handle = dict(
                owner=self,
                num_tokens=x.shape[0],
                token_slots=token_slots,
                topk_idx=topk_idx.clone(),
                topk_weights=None if topk_weights is None else topk_weights.clone(),
            )
            return _SimDispatchResult(data, scales, counts, handle, None)

    class _NoopSliceExperts(_LinearSliceableBatchedExperts):
        @staticmethod
        def _run_experts(
            output: torch.Tensor,
            hidden_states: torch.Tensor,
            w1_slice: torch.Tensor,
            w2_slice: torch.Tensor,
            counts: torch.Tensor,
        ) -> None:
            output.zero_()

    seen_shared_inputs: list[Any] = []

    class _FakeSharedExperts:
        def __init__(self) -> None:
            self._layer = SimpleNamespace(
                gate_up_proj=SimpleNamespace(prequantized_input=prequant_flag)
            )
            self._out: torch.Tensor | None = None

        def __call__(self, x: Any, order: SharedExpertsOrder) -> None:
            assert order == SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
            seen_shared_inputs.append(x)
            self._out = torch.zeros((num_tokens, hidden), dtype=torch.bfloat16)

        def pop_ready_output(self) -> torch.Tensor | None:
            out = self._out
            self._out = None
            return out

    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=(
            _RawWaveSimBuf(
                capacity=capacity, hidden=hidden, num_experts=num_experts // 2
            ),
            _RawWaveSimBuf(
                capacity=capacity, hidden=hidden, num_experts=num_experts // 2
            ),
        ),
        max_tokens_per_rank=capacity,
        num_dispatchers=1,
        expert_pipeline=True,
    )
    pconf = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=1,
        dp_rank=0,
        ep_size=1,
        ep_rank=0,
        sp_size=1,
        use_ep=True,
        all2all_backend="flashinfer_rdma",
        enable_eplb=False,
    )
    moe_cfg = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=2,
        hidden_dim=hidden,
        intermediate_size=32,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.DeepSeekV3,
        in_dtype=torch.bfloat16,
        max_num_tokens=capacity,
        moe_parallel_config=pconf,
        moe_backend="humming",
    )
    w1 = torch.zeros((num_experts, 64, hidden), dtype=torch.bfloat16)
    w2 = torch.zeros((num_experts, hidden, 32), dtype=torch.bfloat16)
    topk_ids = torch.zeros((num_tokens, 2), dtype=torch.int32)
    topk_ids[:, 1] = 2
    topk_weights = torch.full((num_tokens, 2), 0.5, dtype=torch.float32)

    pf.run_expert_pipeline(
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
        fused_experts=_NoopSliceExperts(
            moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, capacity, 1
        ),
        shared_experts=_FakeSharedExperts(),  # type: ignore[arg-type]
        shared_experts_input=a1,
    )

    assert len(seen_shared_inputs) == 1
    se_in = seen_shared_inputs[0]
    if expect_quantized:
        assert isinstance(se_in, QuantizedActivation)
        assert se_in.quant_key == kMxfp8Dynamic
        assert torch.equal(se_in.data.view(torch.uint8), ref_codes.view(torch.uint8))
        assert torch.equal(se_in.scale, ref_scales.view(torch.uint8))
    else:
        assert se_in is a1


@pytest.mark.parametrize(
    ("chunk_pipe", "expert_pipe", "expect_prequant"),
    [
        (False, True, True),
        (True, False, True),
        (False, False, False),
    ],
)
def test_dsv41_moe_take_mxfp8_rows_enables_prequant_for_expert_pipeline(
    chunk_pipe: bool,
    expert_pipe: bool,
    expect_prequant: bool,
) -> None:
    """`DeepseekV4MoE.take_mxfp8_rows` must enable `gate_up.prequantized_input`
    when `prepare_finalize` supports either chunk or expert RDMA pipeline with
    `kMxfp8Dynamic` routed inputs."""
    from types import SimpleNamespace

    from vllm.model_executor.kernels.linear.mxfp8.b12x import B12xMxfp8LinearKernel
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
    from vllm.models.deepseek_v41.nvidia.model import DeepseekV4MoE

    gate_up = SimpleNamespace(
        quant_method=SimpleNamespace(kernel=object.__new__(B12xMxfp8LinearKernel)),
        prequantized_input=False,
    )
    moe_kernel = SimpleNamespace(
        prepare_finalize=SimpleNamespace(
            supports_chunk_pipeline=lambda: chunk_pipe,
            supports_expert_pipeline=lambda: expert_pipe,
        ),
        fused_experts=SimpleNamespace(input_quant_key=lambda: kMxfp8Dynamic),
    )
    fake_moe = SimpleNamespace(
        shared_experts=SimpleNamespace(gate_up_proj=gate_up),
        experts=SimpleNamespace(
            routed_input_quant_key=None,
            routed_experts=SimpleNamespace(
                quant_method=SimpleNamespace(moe_kernel=moe_kernel)
            ),
        ),
        token_parallel_row_codec="bf16",
        _nvfp4_a1_gscale=lambda: None,
    )
    DeepseekV4MoE.take_mxfp8_rows(fake_moe)  # type: ignore[arg-type]
    assert gate_up.prequantized_input is expect_prequant


def test_expert_pipeline_d10_accumulate_shared_and_deferred_mhc(monkeypatch) -> None:
    """D10A + D10B: verify C0/C1 accumulate directly into `shared_experts`
    ready output (eliminating post-C1 add) and deferred `mhc_coefficients`
    fires during D0 right after `shared_experts`."""
    from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
        pop_pending_mhc_coefficients,
        register_pending_mhc_coefficients,
    )

    torch.manual_seed(31)
    num_tokens, top_k, hidden, inter, num_experts = 6, 4, 64, 32, 8
    a1 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16) * 0.2
    shared_val = torch.randn((num_tokens, hidden), dtype=torch.bfloat16) * 0.5
    w1 = torch.randn((num_experts, inter, hidden), dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16) * 0.05
    topk_ids = torch.stack(
        [torch.randperm(num_experts)[:top_k] for _ in range(num_tokens)]
    ).to(torch.int32)
    topk_weights = torch.softmax(torch.randn((num_tokens, top_k)), dim=-1)

    pconf = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=2,
        dp_rank=0,
        ep_size=2,
        ep_rank=0,
        sp_size=1,
        use_ep=True,
        all2all_backend="flashinfer_rdma",
        enable_eplb=False,
    )
    moe_cfg = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=top_k,
        hidden_dim=hidden,
        intermediate_size=inter,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.DeepSeekV3,
        in_dtype=torch.bfloat16,
        max_num_tokens=num_tokens,
        moe_parallel_config=pconf,
        moe_backend="humming",
    )
    buf0 = _SimRdmaMoeAlltoAll(
        capacity=num_tokens, hidden=hidden, num_experts=num_experts // 2
    )
    buf1 = _SimRdmaMoeAlltoAll(
        capacity=num_tokens, hidden=hidden, num_experts=num_experts // 2
    )
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=(buf0, buf1),
        max_tokens_per_rank=num_tokens,
        num_dispatchers=1,
        expert_pipeline=True,
    )
    assert pf.supports_expert_pipeline_combine_accumulate() is True
    experts = _LinearSliceableBatchedExperts(
        moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, num_tokens, 1
    )

    # Reference: routed-only output + shared_val.
    routed_only = pf.run_expert_pipeline(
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
        fused_experts=experts,
    )
    expected_total = (routed_only.float() + shared_val.float()).to(torch.bfloat16)

    # D10B accumulate directly into shared_experts ready buffer + D10A deferred mHC.
    events: list[str] = []
    ready_buf = shared_val.clone()

    class _FakeSharedAccum:
        def __init__(self, buf: torch.Tensor) -> None:
            self._buf: torch.Tensor | None = None
            self._src = buf
            self.restored = False

        def __call__(self, _inp: Any, _order: Any) -> None:
            events.append("shared_experts")
            self._buf = self._src

        def pop_ready_output(self) -> torch.Tensor | None:
            out = self._buf
            self._buf = None
            return out

        def restore_output(self, tensor: torch.Tensor) -> None:
            self.restored = True
            self._buf = tensor

    fake_shared = _FakeSharedAccum(ready_buf)
    register_pending_mhc_coefficients(lambda ev: events.append(f"mhc_cb:{ev}"))
    pf._expert_pipeline_accumulate_shared_output = True
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ACCUMULATE_SHARED", "1")
    out_accum = pf.run_expert_pipeline(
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
        fused_experts=experts,
        shared_experts=fake_shared,  # type: ignore[arg-type]
        shared_experts_input=a1,
    )
    assert out_accum is ready_buf
    assert not fake_shared.restored
    assert buf0.combine_calls[-1]["accumulate"] is True
    assert buf1.combine_calls[-1]["accumulate"] is True
    assert buf0.combine_calls[-1]["out_ptr"] == ready_buf.data_ptr()
    assert buf1.combine_calls[-1]["out_ptr"] == ready_buf.data_ptr()
    torch.testing.assert_close(out_accum, expected_total, atol=2e-2, rtol=2e-2)
    assert events == ["shared_experts", "mhc_cb:None"]
    assert pop_pending_mhc_coefficients() is None


def test_all2all_utils_expert_pipeline_green_ctx_no_unbound_local_error(
    monkeypatch,
) -> None:
    """Regression: `maybe_make_prepare_finalize` must not hit UnboundLocalError
    when `VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_GREEN_CTX > 0` (previously
    triggered by a shadowing local import inside the `elif use_chunk_pipeline:`
    branch)."""
    from types import SimpleNamespace

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_GREEN_CTX", "32")
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_PIPELINE_OVERLAP_SMS", raising=False)
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PIPELINE_FULL_SMS", "128")

    pconf = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=2,
        dp_rank=0,
        ep_size=2,
        ep_rank=0,
        sp_size=1,
        use_ep=True,
        all2all_backend="flashinfer_rdma",
        enable_eplb=False,
    )
    moe = FusedMoEConfig(
        num_experts=384,
        experts_per_token=8,
        hidden_dim=5120,
        intermediate_size=2304,
        num_local_experts=192,
        num_logical_experts=384,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.DeepSeekV3,
        in_dtype=torch.bfloat16,
        max_num_tokens=512,
        moe_parallel_config=pconf,
        moe_backend="humming",
    )

    fake_comm0 = SimpleNamespace(name="comm0")
    fake_comm1 = SimpleNamespace(name="comm1")
    fake_moe_s = SimpleNamespace(name="moe")
    fake_c1_s = SimpleNamespace(name="c1")
    fake_green_ctx = SimpleNamespace(
        comm_sms=32,
        compute_sms=156,
        lost_sms=0,
        backend="cuda_driver",
        comm_stream=fake_comm0,
        compute_stream=fake_moe_s,
    )
    seen_handles: list[dict[str, Any]] = []

    class _FakeA2AManager:
        def get_handle(self, args: dict[str, Any]) -> Any:
            seen_handles.append(dict(args))
            return _SimRdmaMoeAlltoAll(
                capacity=int(args["num_max_dispatch_tokens_per_rank"]),
                hidden=int(args["hidden"]),
                num_experts=int(args["num_experts"]),
            )

        def get_pipeline_comm_stream(self, *, priority: int = -1, slot: int = 0) -> Any:
            del priority, slot
            return fake_c1_s

    fake_vllm_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(use_ubatching=False)
    )
    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.all2all_utils."
            "get_current_vllm_config",
            return_value=fake_vllm_cfg,
        ),
        mock.patch(
            "vllm.utils.cuda_green_ctx.maybe_create_comm_compute_green_ctx",
            return_value=fake_green_ctx,
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.all2all_utils."
            "get_or_create_comm_green_streams",
            return_value=(fake_comm0, fake_comm1),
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
            all2all_manager=_FakeA2AManager(),  # type: ignore[arg-type]
        )

    assert isinstance(pf, FlashInferRdmaPrepareAndFinalize)
    assert pf.supports_expert_pipeline() is True
    assert len(seen_handles) == 2
    assert seen_handles[0]["dispatch_num_sms"] == 32
    assert seen_handles[0]["combine_num_sms"] == 32
    assert seen_handles[1]["dispatch_num_sms"] == 32
    assert seen_handles[1]["combine_num_sms"] == 128
    assert pf._pipeline_comm_stream is fake_comm0
    assert pf._pipeline_comm_stream_wave1 is fake_comm1
    assert pf._pipeline_moe_stream is fake_moe_s
    assert pf._pipeline_moe_green_sms == 156
    assert pf._pipeline_last_combine_stream is fake_c1_s
