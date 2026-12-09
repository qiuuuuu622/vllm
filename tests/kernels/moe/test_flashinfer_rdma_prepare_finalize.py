# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass
from typing import Any, NamedTuple
from unittest import mock

import pytest
import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.distributed.device_communicators.all2all import FlashInferRdmaAll2AllManager
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
    RDMA_FP8_QUANT_BLOCK_SHAPE,
    FlashInferRdmaPrepareAndFinalize,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
)


class _FakeDispatchResult(NamedTuple):
    data: torch.Tensor
    scales: torch.Tensor
    counts: torch.Tensor
    handle: Any
    recv_hook: Any


class _FakeCombineResult(NamedTuple):
    data: torch.Tensor
    recv_hook: Any


class _FakeRdmaBuffer:
    def __init__(
        self,
        *,
        world_size: int = 8,
        capacity: int = 16,
        hidden: int = 4096,
        num_experts: int = 288,
        dispatch_dtype: str = "fp8",
        communication_dtype: str = "bf16",
        combine_reduction: str = "fp32",
    ):
        self.num_ranks = world_size
        self.num_max_dispatch_tokens_per_rank = capacity
        self.hidden = hidden
        self.num_experts = num_experts
        self.dispatch_dtype = dispatch_dtype
        self.communication_dtype = communication_dtype
        self.combine_reduction = combine_reduction
        self._pending = False
        self.closed = False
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
        return_recv_hook: bool = False,
    ) -> _FakeDispatchResult:
        if self._pending:
            raise RuntimeError("outstanding receive hook not invoked")
        assert x.dtype == torch.bfloat16 and x.is_contiguous()
        assert topk_idx.dtype == torch.int32 and topk_idx.is_contiguous()
        assert x.shape[0] <= self.num_max_dispatch_tokens_per_rank
        if self.combine_reduction == "bf16_local_partial_planned":
            assert topk_weights is not None and topk_weights.dtype == torch.float32
        else:
            assert topk_weights is None

        self.dispatch_calls.append(
            dict(
                x=x,
                topk_idx=topk_idx.clone(),
                input_dtype=input_dtype,
                output_dtype=output_dtype,
                nvfp4_global_scale=nvfp4_global_scale,
                topk_weights=None if topk_weights is None else topk_weights.clone(),
                return_recv_hook=return_recv_hook,
            )
        )
        local_experts = self.num_experts // self.num_ranks
        cap = self.num_ranks * self.num_max_dispatch_tokens_per_rank
        if output_dtype == "wire" and self.dispatch_dtype == "fp8":
            data = torch.zeros(
                (local_experts, cap, self.hidden), dtype=torch.uint8, device=x.device
            )
            scales = torch.ones(
                (local_experts, cap, self.hidden // 128),
                dtype=torch.float32,
                device=x.device,
            )
        else:
            data = torch.zeros(
                (local_experts, cap, self.hidden),
                dtype=torch.bfloat16,
                device=x.device,
            )
            scales = torch.empty(
                (local_experts, cap, 0), dtype=torch.uint8, device=x.device
            )
        counts = torch.ones(local_experts, dtype=torch.int32, device=x.device)
        handle = ("handle", len(self.dispatch_calls))

        hook = None
        if return_recv_hook:
            self._pending = True

            def _hook() -> None:
                self._pending = False
                self.hook_calls += 1

            hook = _hook
        return _FakeDispatchResult(data, scales, counts, handle, hook)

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
    ) -> _FakeCombineResult:
        if self._pending:
            raise RuntimeError("outstanding receive hook not invoked")
        assert x.dtype == torch.bfloat16 and x.is_contiguous()
        if self.combine_reduction == "bf16_local_partial_planned":
            assert topk_idx is None and topk_weights is None and global_scale is None
        else:
            assert topk_idx is not None and topk_idx.dtype == torch.int32
            assert topk_weights is not None and topk_weights.dtype == torch.float32
            if self.communication_dtype == "nvfp4":
                assert global_scale is not None
                assert global_scale.shape == (x.shape[0], x.shape[1], 1)
                assert global_scale.dtype == torch.float32
            else:
                assert global_scale is None
        self.combine_calls.append(
            dict(
                x=x,
                handle=handle,
                topk_idx=None if topk_idx is None else topk_idx.clone(),
                topk_weights=None if topk_weights is None else topk_weights.clone(),
                global_scale=global_scale,
                out=out,
                return_recv_hook=return_recv_hook,
            )
        )
        assert out is not None
        out.fill_(1.0)
        hook = None
        if return_recv_hook:
            self._pending = True

            def _hook() -> None:
                self._pending = False
                self.hook_calls += 1

            hook = _hook
        return _FakeCombineResult(out, hook)

    def close(self) -> None:
        self.closed = True


def test_hidden_size_roundup_and_capacity_alignment():
    assert (
        FlashInferRdmaPrepareAndFinalize.maybe_roundup_layer_hidden_size(2048) == 4096
    )
    assert (
        FlashInferRdmaPrepareAndFinalize.maybe_roundup_layer_hidden_size(4096) == 4096
    )
    assert (
        FlashInferRdmaPrepareAndFinalize.maybe_roundup_layer_hidden_size(5000) == 5120
    )
    assert (
        FlashInferRdmaPrepareAndFinalize.maybe_roundup_layer_hidden_size(7168) == 7168
    )
    with pytest.raises(ValueError, match="maximum supported hidden size"):
        FlashInferRdmaPrepareAndFinalize.maybe_roundup_layer_hidden_size(8192)

    for world_size in (1, 2, 3, 4, 8):
        for raw in (1, 2, 3, 5, 16, 33, 64):
            aligned = FlashInferRdmaPrepareAndFinalize.align_capacity(raw, world_size)
            assert aligned >= raw
            assert (world_size * aligned) % 4 == 0


def test_prepare_and_finalize_defer_input_quant_humming_path():
    buf = _FakeRdmaBuffer(
        world_size=8,
        capacity=16,
        hidden=4096,
        num_experts=288,
        dispatch_dtype="fp8",
        communication_dtype="bf16",
    )
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=buf, max_tokens_per_rank=16, num_dispatchers=8
    )
    assert pf.activation_format == mk.FusedMoEActivationFormat.BatchedExperts
    assert pf.topk_indices_dtype() == torch.int32
    assert pf.max_num_tokens_per_rank() == 16
    assert pf.num_dispatchers() == 8
    assert pf.output_is_reduced()
    assert pf.supports_async()

    a1 = torch.randn((12, 4096), dtype=torch.bfloat16)
    topk_ids = torch.randint(0, 288, (12, 8), dtype=torch.int64)
    topk_weights = torch.rand((12, 8), dtype=torch.bfloat16)
    quant_config = FUSED_MOE_UNQUANTIZED_CONFIG

    hook, receiver = pf.prepare_async(
        a1=a1,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        num_experts=288,
        expert_map=None,
        apply_router_weight_on_input=False,
        quant_config=quant_config,
        defer_input_quant=True,
    )
    assert buf.dispatch_calls[-1]["output_dtype"] == "bf16"
    assert buf.dispatch_calls[-1]["topk_idx"].dtype == torch.int32
    hook()
    expert_x, expert_scales, meta, out_ids, out_weights = receiver()
    assert expert_x.dtype == torch.bfloat16
    assert expert_x.shape == (36, 128, 4096)
    assert expert_scales is None
    assert meta is not None and meta.expert_num_tokens is not None
    assert meta.expert_num_tokens.shape == (36,)
    assert out_ids is None and out_weights is None

    fused_out = torch.randn((36, 128, 4096), dtype=torch.bfloat16)
    output = torch.empty((12, 4096), dtype=torch.bfloat16)
    c_hook, c_recv = pf.finalize_async(
        output=output,
        fused_expert_output=fused_out,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        apply_router_weight_on_input=False,
        weight_and_reduce_impl=TopKWeightAndReduceDelegate(),
    )
    assert c_hook is not None
    c_hook()
    c_recv()
    assert buf.combine_calls[-1]["global_scale"] is None
    assert buf.combine_calls[-1]["topk_weights"].dtype == torch.float32
    assert torch.all(output == 1.0)


def test_nvfp4_wire_dispatch_and_combine_global_scale_cached():
    buf = _FakeRdmaBuffer(
        world_size=4,
        capacity=8,
        hidden=4096,
        num_experts=32,
        dispatch_dtype="nvfp4",
        communication_dtype="nvfp4",
    )
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=buf,
        max_tokens_per_rank=8,
        num_dispatchers=4,
        nvfp4_global_scale=128.0,
    )
    a1 = torch.randn((4, 4096), dtype=torch.bfloat16)
    topk_ids = torch.randint(0, 32, (4, 4), dtype=torch.int32)
    topk_weights = torch.rand((4, 4), dtype=torch.float32)
    quant_config = FUSED_MOE_UNQUANTIZED_CONFIG
    fused_out = torch.randn((8, 32, 4096), dtype=torch.bfloat16)
    output = torch.empty((4, 4096), dtype=torch.bfloat16)

    for _ in range(2):
        pf.prepare(
            a1,
            topk_weights,
            topk_ids,
            32,
            None,
            False,
            quant_config,
            defer_input_quant=True,
        )
        pf.finalize(
            output,
            fused_out,
            topk_weights,
            topk_ids,
            False,
            TopKWeightAndReduceDelegate(),
        )

    assert buf.dispatch_calls[0]["nvfp4_global_scale"] == 128.0
    gs0 = buf.combine_calls[0]["global_scale"]
    gs1 = buf.combine_calls[1]["global_scale"]
    assert gs0 is gs1
    assert gs0.shape == (8, 32, 1)
    assert torch.all(gs0 == 128.0)


def test_fp8_block128_wire_passthrough():
    buf = _FakeRdmaBuffer(
        world_size=4,
        capacity=8,
        hidden=4096,
        num_experts=32,
        dispatch_dtype="fp8",
        communication_dtype="bf16",
    )
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=buf, max_tokens_per_rank=8, num_dispatchers=4
    )
    a1 = torch.randn((4, 4096), dtype=torch.bfloat16)
    topk_ids = torch.randint(0, 32, (4, 2), dtype=torch.int32)
    topk_weights = torch.rand((4, 2), dtype=torch.float32)
    fp8_dtype = torch.float8_e4m3fn
    quant_config = FusedMoEQuantConfig.make(
        quant_dtype=fp8_dtype, block_shape=RDMA_FP8_QUANT_BLOCK_SHAPE
    )
    with mock.patch(
        "vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma."
        "current_platform.fp8_dtype",
        return_value=fp8_dtype,
    ):
        expert_x, expert_scales, _, _, _ = pf.prepare(
            a1,
            topk_weights,
            topk_ids,
            32,
            None,
            False,
            quant_config,
            defer_input_quant=False,
        )
    assert buf.dispatch_calls[-1]["output_dtype"] == "wire"
    assert expert_x.dtype == fp8_dtype
    assert expert_scales is not None and expert_scales.shape == (8, 32, 32)


def test_auto_dispatch_dtype_keeps_expert_input_precision():
    resolve = FlashInferRdmaPrepareAndFinalize.resolve_dispatch_dtype
    fp8_dtype = torch.float8_e4m3fn
    fp8_block = FusedMoEQuantConfig.make(
        quant_dtype=fp8_dtype, block_shape=RDMA_FP8_QUANT_BLOCK_SHAPE
    )
    fp8_per_token = FusedMoEQuantConfig.make(
        quant_dtype=fp8_dtype, per_act_token_quant=True
    )
    with mock.patch(
        "vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma."
        "current_platform.fp8_dtype",
        return_value=fp8_dtype,
    ):
        assert resolve("auto", fp8_block) == "fp8"
        assert resolve("auto", fp8_per_token) == "bf16"
        assert resolve("auto", FUSED_MOE_UNQUANTIZED_CONFIG) == "bf16"
        assert resolve("auto", None) == "bf16"
        assert resolve("fp8", FUSED_MOE_UNQUANTIZED_CONFIG) == "fp8"
        assert resolve("nvfp4", fp8_block) == "nvfp4"


def test_eplb_global_to_physical_preserves_negative_sentinels():
    buf = _FakeRdmaBuffer(world_size=4, capacity=4, hidden=4096, num_experts=16)
    g2p = torch.arange(15, -1, -1, dtype=torch.int64)
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=buf,
        max_tokens_per_rank=4,
        num_dispatchers=4,
        global_to_physical=g2p,
    )
    a1 = torch.randn((2, 4096), dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, -1], [3, 15]], dtype=torch.int32)
    topk_weights = torch.ones((2, 2), dtype=torch.float32)
    pf.prepare(
        a1, topk_weights, topk_ids, 16, None, False, FUSED_MOE_UNQUANTIZED_CONFIG, True
    )
    expected = torch.tensor([[15, -1], [12, 0]], dtype=torch.int32)
    assert torch.equal(buf.dispatch_calls[-1]["topk_idx"], expected)

    fused_out = torch.zeros((4, 16, 4096), dtype=torch.bfloat16)
    out = torch.empty((2, 4096), dtype=torch.bfloat16)
    pf.finalize(
        out, fused_out, topk_weights, topk_ids, False, TopKWeightAndReduceDelegate()
    )
    assert torch.equal(buf.combine_calls[-1]["topk_idx"], expected)


def test_planned_bf16_reduction_uses_dispatch_weights():
    buf = _FakeRdmaBuffer(
        world_size=4,
        capacity=4,
        hidden=4096,
        num_experts=16,
        dispatch_dtype="bf16",
        communication_dtype="bf16",
        combine_reduction="bf16_local_partial_planned",
    )
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=buf, max_tokens_per_rank=4, num_dispatchers=4
    )
    a1 = torch.randn((2, 4096), dtype=torch.bfloat16)
    topk_ids = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    topk_weights = torch.tensor([[0.6, 0.4], [0.7, 0.3]], dtype=torch.float32)
    pf.prepare(
        a1, topk_weights, topk_ids, 16, None, False, FUSED_MOE_UNQUANTIZED_CONFIG, True
    )
    assert torch.equal(buf.dispatch_calls[-1]["topk_weights"], topk_weights)
    fused_out = torch.zeros((4, 16, 4096), dtype=torch.bfloat16)
    out = torch.empty((2, 4096), dtype=torch.bfloat16)
    pf.finalize(
        out, fused_out, topk_weights, topk_ids, False, TopKWeightAndReduceDelegate()
    )
    assert buf.combine_calls[-1]["topk_idx"] is None
    assert buf.combine_calls[-1]["topk_weights"] is None


def test_dbo_two_ubatch_buffers_do_not_conflict():
    buf0 = _FakeRdmaBuffer(world_size=4, capacity=4, hidden=4096, num_experts=16)
    buf1 = _FakeRdmaBuffer(world_size=4, capacity=4, hidden=4096, num_experts=16)
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=(buf0, buf1), max_tokens_per_rank=4, num_dispatchers=4
    )
    a1 = torch.randn((2, 4096), dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    topk_weights = torch.ones((2, 2), dtype=torch.float32)
    qc = FUSED_MOE_UNQUANTIZED_CONFIG

    with mock.patch(
        "vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma."
        "dbo_current_ubatch_id",
        side_effect=[0, 1],
    ):
        hook0, recv0 = pf.prepare_async(
            a1, topk_weights, topk_ids, 16, None, False, qc, True
        )
        # ubatch 1 dispatches before ubatch 0's receive hook executes
        hook1, recv1 = pf.prepare_async(
            a1, topk_weights, topk_ids, 16, None, False, qc, True
        )

    assert buf0._pending and buf1._pending
    hook0()
    recv0()
    hook1()
    recv1()
    assert not buf0._pending and not buf1._pending


def test_manager_config_caching_and_destroy(monkeypatch):
    @dataclass(frozen=True)
    class _FakeConfig:
        communication_dtype: str = "nvfp4"
        communication_mode: str = "auto"
        traffic_class: int | None = None
        combine_reduction: str = "fp32"
        dispatch_dtype: str | None = None

    created: list[Any] = []

    class _FakeAlltoAll:
        def __init__(self, **kw):
            self.kw = kw
            self.closed = False
            created.append(self)

        def close(self):
            self.closed = True

    fake_comm = mock.MagicMock()
    fake_comm.RdmaMoeAlltoAll = _FakeAlltoAll
    fake_comm.RdmaMoeAlltoAllConfig = _FakeConfig

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMBINE_DTYPE", "bf16")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMM_MODE", "auto")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_TRAFFIC_CLASS", "106")

    fake_group = mock.MagicMock()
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
            lambda self, cpu_group, tcp_store_group=None: setattr(
                self, "cpu_group", cpu_group
            ),
        ),
    ):
        mgr = FlashInferRdmaAll2AllManager(fake_group)
        args = dict(num_max_dispatch_tokens_per_rank=64, hidden=4096, num_experts=288)
        h0 = mgr.get_handle({**args, "dispatch_dtype": "fp8", "slot_id": 0})
        h0_again = mgr.get_handle({**args, "dispatch_dtype": "fp8", "slot_id": 0})
        h1 = mgr.get_handle({**args, "dispatch_dtype": "fp8", "slot_id": 1})
        h_bf16 = mgr.get_handle({**args, "dispatch_dtype": "bf16", "slot_id": 0})
        assert h0 is h0_again
        assert len({id(h) for h in (h0, h1, h_bf16)}) == 3
        assert len(created) == 3
        assert h0.kw["config"] == _FakeConfig(
            communication_dtype="bf16",
            communication_mode="auto",
            traffic_class=106,
            combine_reduction="fp32",
            dispatch_dtype="fp8",
        )
        assert h_bf16.kw["config"].dispatch_dtype is None
        mgr.destroy()
        assert all(h.closed for h in created)


def test_manager_config_optional_rdma_tuning_overrides(monkeypatch, caplog_vllm):
    @dataclass(frozen=True)
    class _FullConfig:
        communication_dtype: str = "bf16"
        communication_mode: str = "auto"
        traffic_class: int | None = None
        combine_reduction: str = "fp32"
        dispatch_dtype: str | None = None
        dispatch_mode: str | None = None
        combine_mode: str | None = None
        dispatch_num_sms: int | None = None
        combine_num_sms: int | None = None
        dispatch_num_contexts: int | None = None
        combine_num_contexts: int | None = None

    @dataclass(frozen=True)
    class _LegacyConfig:
        communication_dtype: str = "bf16"
        communication_mode: str = "auto"
        traffic_class: int | None = None
        combine_reduction: str = "fp32"
        dispatch_dtype: str | None = None

    for var in (
        "VLLM_FLASHINFER_RDMA_DISPATCH_MODE",
        "VLLM_FLASHINFER_RDMA_COMBINE_MODE",
        "VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS",
        "VLLM_FLASHINFER_RDMA_COMBINE_NUM_SMS",
        "VLLM_FLASHINFER_RDMA_DISPATCH_NUM_CONTEXTS",
        "VLLM_FLASHINFER_RDMA_COMBINE_NUM_CONTEXTS",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMBINE_DTYPE", "bf16")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMM_MODE", "legacy")
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_TRAFFIC_CLASS", raising=False)

    fake_comm = mock.MagicMock()
    fake_comm.RdmaMoeAlltoAllConfig = _FullConfig

    with mock.patch.dict("sys.modules", {"flashinfer.comm": fake_comm}):
        # All 6 overrides explicitly set.
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_DISPATCH_MODE", " COALESCED ")
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMBINE_MODE", "legacy")
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS", "16")
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMBINE_NUM_SMS", "8")
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_DISPATCH_NUM_CONTEXTS", "4")
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMBINE_NUM_CONTEXTS", "2")
        cfg_full = FlashInferRdmaAll2AllManager._build_config("fp8")
        assert cfg_full == _FullConfig(
            communication_dtype="bf16",
            communication_mode="legacy",
            traffic_class=None,
            combine_reduction="fp32",
            dispatch_dtype="fp8",
            dispatch_mode="coalesced",
            combine_mode="legacy",
            dispatch_num_sms=16,
            combine_num_sms=8,
            dispatch_num_contexts=4,
            combine_num_contexts=2,
        )

        # Partial overrides + whitespace/empty treated as unset.
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_DISPATCH_MODE", "   ")
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMBINE_MODE", "coalesced")
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS", "")
        monkeypatch.delenv("VLLM_FLASHINFER_RDMA_COMBINE_NUM_SMS")
        monkeypatch.delenv("VLLM_FLASHINFER_RDMA_DISPATCH_NUM_CONTEXTS")
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMBINE_NUM_CONTEXTS", "3")
        cfg_partial = FlashInferRdmaAll2AllManager._build_config("bf16")
        assert cfg_partial == _FullConfig(
            communication_dtype="bf16",
            communication_mode="legacy",
            traffic_class=None,
            combine_reduction="fp32",
            dispatch_dtype=None,
            dispatch_mode=None,
            combine_mode="coalesced",
            dispatch_num_sms=None,
            combine_num_sms=None,
            dispatch_num_contexts=None,
            combine_num_contexts=3,
        )

        # Backward compatibility with older FlashInfer builds lacking the fields.
        fake_comm.RdmaMoeAlltoAllConfig = _LegacyConfig
        with caplog_vllm.at_level("WARNING"):
            cfg_legacy = FlashInferRdmaAll2AllManager._build_config("fp8")
        assert cfg_legacy == _LegacyConfig(
            communication_dtype="bf16",
            communication_mode="legacy",
            traffic_class=None,
            combine_reduction="fp32",
            dispatch_dtype="fp8",
        )
        assert any("does not support" in r.message for r in caplog_vllm.records)

        # Auto mode + explicit overrides resolves communication_mode='legacy'
        # (FlashInfer forbids auto + explicit launch/mode overrides).
        fake_comm.RdmaMoeAlltoAllConfig = _FullConfig
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMM_MODE", "auto")
        monkeypatch.delenv("VLLM_FLASHINFER_RDMA_DISPATCH_MODE", raising=False)
        monkeypatch.delenv("VLLM_FLASHINFER_RDMA_COMBINE_MODE", raising=False)
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_DISPATCH_NUM_SMS", "12")
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_DISPATCH_NUM_CONTEXTS", "32")
        monkeypatch.setenv("VLLM_FLASHINFER_RDMA_COMBINE_NUM_CONTEXTS", "24")
        caplog_vllm.clear()
        with caplog_vllm.at_level("WARNING"):
            cfg_target = FlashInferRdmaAll2AllManager._build_config(
                "fp8", num_local_experts=48
            )
            cfg_draft = FlashInferRdmaAll2AllManager._build_config(
                "fp8", num_local_experts=16
            )
        assert cfg_target.communication_mode == "legacy"
        assert cfg_target.dispatch_num_sms == 12
        assert cfg_target.dispatch_num_contexts == 32
        assert cfg_target.combine_num_contexts == 24
        # Smaller draft MoE clamps contexts to num_local_experts=16.
        assert cfg_draft.communication_mode == "legacy"
        assert cfg_draft.dispatch_num_contexts == 16
        assert cfg_draft.combine_num_contexts == 16
        assert any("cannot be combined" in r.message for r in caplog_vllm.records)
        assert any("Clamping FlashInfer RDMA" in r.message for r in caplog_vllm.records)

        # End-to-end get_handle clamps per-model num_local_experts (Target vs
        # Draft sharing one EP8 manager) and logs backend_info() on rank 0.
        created: list[Any] = []

        class _FakeAlltoAll:
            def __init__(self, **kw):
                self.kw = kw
                created.append(self)

            def backend_info(self):
                return {
                    "dispatch_mode": self.kw["config"].dispatch_mode or "legacy",
                    "dispatch_num_contexts": self.kw["config"].dispatch_num_contexts,
                    "num_experts": self.kw["num_experts"],
                }

            def close(self):
                pass

        fake_comm.RdmaMoeAlltoAll = _FakeAlltoAll

        def _fake_base_init(self, cpu_group, tcp_store_group=None):
            self.cpu_group = cpu_group
            self.rank = 0
            self.world_size = 8

        with (
            mock.patch(
                "vllm.distributed.device_communicators.all2all."
                "has_flashinfer_rdma_moe_alltoall",
                return_value=True,
            ),
            mock.patch(
                "vllm.distributed.device_communicators.base_device_communicator."
                "All2AllManagerBase.__init__",
                _fake_base_init,
            ),
            caplog_vllm.at_level("INFO"),
        ):
            mgr = FlashInferRdmaAll2AllManager(mock.MagicMock())
            h_target = mgr.get_handle(
                dict(
                    num_max_dispatch_tokens_per_rank=64,
                    hidden=5120,
                    num_experts=384,
                    dispatch_dtype="fp8",
                )
            )
            h_draft = mgr.get_handle(
                dict(
                    num_max_dispatch_tokens_per_rank=64,
                    hidden=5120,
                    num_experts=128,
                    dispatch_dtype="fp8",
                )
            )
            assert h_target.kw["config"].dispatch_num_contexts == 32
            assert h_draft.kw["config"].dispatch_num_contexts == 16
            assert h_draft.kw["config"].combine_num_contexts == 16
            assert any(
                "FlashInfer RDMA MoE AlltoAll initialized" in r.message
                for r in caplog_vllm.records
            )


def test_fused_moe_config_uses_batched_format_for_flashinfer_rdma():
    pconf = FusedMoEParallelConfig(
        tp_size=2,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=4,
        dp_rank=0,
        ep_size=8,
        ep_rank=0,
        sp_size=2,
        use_ep=True,
        all2all_backend="flashinfer_rdma",
        enable_eplb=True,
    )
    assert pconf.use_fi_rdma_kernels
    assert pconf.needs_round_robin_routing_tables
    moe_cfg = FusedMoEConfig(
        num_experts=288,
        experts_per_token=8,
        hidden_dim=4096,
        intermediate_size=2048,
        num_local_experts=36,
        num_logical_experts=288,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.DeepSeekV3,
        in_dtype=torch.bfloat16,
        max_num_tokens=128,
        moe_parallel_config=pconf,
        moe_backend="humming",
    )
    assert moe_cfg.use_fi_rdma_kernels
    assert moe_cfg.activation_format == mk.FusedMoEActivationFormat.BatchedExperts


def test_parallel_config_and_maybe_make_prepare_finalize(monkeypatch):
    from vllm.config.parallel import ParallelConfig, _resolve_all2all_backend
    from vllm.model_executor.layers.fused_moe.all2all_utils import (
        maybe_make_prepare_finalize,
    )

    with mock.patch(
        "vllm.utils.flashinfer.has_flashinfer_rdma_moe_alltoall",
        return_value=True,
    ):
        pc_ep = ParallelConfig(
            data_parallel_size=4,
            tensor_parallel_size=2,
            enable_expert_parallel=True,
            all2all_backend="flashinfer_rdma",
        )
        assert _resolve_all2all_backend(pc_ep) == "flashinfer_rdma"
        assert pc_ep.use_sequence_parallel_moe
        assert pc_ep.use_batched_dp_moe

        pc_no_ep = ParallelConfig(
            data_parallel_size=1,
            tensor_parallel_size=2,
            enable_expert_parallel=False,
            all2all_backend="flashinfer_rdma",
        )
        assert _resolve_all2all_backend(pc_no_ep) == "allgather_reducescatter"

    with (
        mock.patch(
            "vllm.utils.flashinfer.has_flashinfer_rdma_moe_alltoall",
            return_value=False,
        ),
        pytest.raises(ValueError, match="flashinfer_rdma"),
    ):
        ParallelConfig(
            data_parallel_size=4,
            tensor_parallel_size=2,
            enable_expert_parallel=True,
            all2all_backend="flashinfer_rdma",
        )

    pconf = FusedMoEParallelConfig(
        tp_size=2,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=4,
        dp_rank=0,
        ep_size=8,
        ep_rank=0,
        sp_size=2,
        use_ep=True,
        all2all_backend="flashinfer_rdma",
        enable_eplb=True,
    )
    moe_cfg = FusedMoEConfig(
        num_experts=288,
        experts_per_token=8,
        hidden_dim=4096,
        intermediate_size=2048,
        num_local_experts=36,
        num_logical_experts=288,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.DeepSeekV3,
        in_dtype=torch.bfloat16,
        max_num_tokens=128,
        moe_parallel_config=pconf,
        moe_backend="humming",
    )

    fake_mgr = mock.MagicMock()
    fake_mgr.world_size = 8
    buf0 = _FakeRdmaBuffer(world_size=8, capacity=64)
    buf1 = _FakeRdmaBuffer(world_size=8, capacity=64)
    fake_mgr.get_handle.side_effect = [buf0, buf1]

    fake_vllm_cfg = mock.MagicMock()
    fake_vllm_cfg.parallel_config.use_ubatching = True
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_DISPATCH_DTYPE", raising=False)
    with mock.patch(
        "vllm.model_executor.layers.fused_moe.all2all_utils.get_current_vllm_config",
        return_value=fake_vllm_cfg,
    ):
        pf = maybe_make_prepare_finalize(
            moe=moe_cfg,
            quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
            all2all_manager=fake_mgr,
        )

    assert isinstance(pf, FlashInferRdmaPrepareAndFinalize)
    assert pf.max_num_tokens_per_rank() == 64
    assert pf.buffers == (buf0, buf1)
    assert fake_mgr.get_handle.call_count == 2
    handle_args = [call.args[0] for call in fake_mgr.get_handle.call_args_list]
    assert [a["slot_id"] for a in handle_args] == [0, 1]
    assert all(a["dispatch_dtype"] == "bf16" for a in handle_args)


def test_nvfp4_oracle_selects_batched_humming_for_flashinfer_rdma():
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        BatchedHummingGroupedExperts,
    )
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
        NvFp4MoeBackend,
        select_nvfp4_moe_backend,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kNvfp4Dynamic,
        kNvfp4Static,
    )

    pconf = FusedMoEParallelConfig(
        tp_size=2,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=4,
        dp_rank=0,
        ep_size=8,
        ep_rank=0,
        sp_size=2,
        use_ep=True,
        all2all_backend="flashinfer_rdma",
        enable_eplb=True,
    )
    moe_cfg = FusedMoEConfig(
        num_experts=288,
        experts_per_token=8,
        hidden_dim=4096,
        intermediate_size=2048,
        num_local_experts=36,
        num_logical_experts=288,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.DeepSeekV3,
        in_dtype=torch.bfloat16,
        max_num_tokens=128,
        moe_parallel_config=pconf,
        moe_backend="humming",
    )
    moe_cfg.swiglu_limit = 10.0

    fake_gemm_type = mock.MagicMock()
    fake_gemm_type.value = "grouped_masked"
    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.oracle.nvfp4."
            "NvFp4MoEKernelOracle.maybe_skip_for_requantization_source",
            return_value=None,
        ),
        mock.patch.object(
            BatchedHummingGroupedExperts, "_supports_current_device", return_value=True
        ),
        mock.patch.object(
            BatchedHummingGroupedExperts,
            "humming_gemm_type",
            return_value=fake_gemm_type,
        ),
    ):
        backend, kernel_cls = select_nvfp4_moe_backend(
            moe_cfg, kNvfp4Static, kNvfp4Dynamic
        )
    assert backend == NvFp4MoeBackend.HUMMING
    assert kernel_cls is BatchedHummingGroupedExperts
