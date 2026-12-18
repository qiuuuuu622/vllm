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
            if (
                self.communication_dtype == "nvfp4"
                and self.combine_reduction != "nvfp4_local_partial"
            ):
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
    with mock.patch.object(
        FlashInferRdmaPrepareAndFinalize,
        "runtime_supported_hidden_sizes",
        return_value=(3584, 4096, 5120, 6144, 7168),
    ):
        assert (
            FlashInferRdmaPrepareAndFinalize.maybe_roundup_layer_hidden_size(2048)
            == 3584
        )
        assert (
            FlashInferRdmaPrepareAndFinalize.maybe_roundup_layer_hidden_size(3584)
            == 3584
        )
        assert (
            FlashInferRdmaPrepareAndFinalize.maybe_roundup_layer_hidden_size(4096)
            == 4096
        )
        assert (
            FlashInferRdmaPrepareAndFinalize.maybe_roundup_layer_hidden_size(5000)
            == 5120
        )
        assert (
            FlashInferRdmaPrepareAndFinalize.maybe_roundup_layer_hidden_size(7168)
            == 7168
        )
        with pytest.raises(ValueError, match="maximum supported hidden size"):
            FlashInferRdmaPrepareAndFinalize.maybe_roundup_layer_hidden_size(8192)

    with mock.patch.object(
        FlashInferRdmaPrepareAndFinalize,
        "runtime_supported_hidden_sizes",
        return_value=(4096, 5120, 6144, 7168),
    ):
        assert (
            FlashInferRdmaPrepareAndFinalize.maybe_roundup_layer_hidden_size(3584)
            == 4096
        )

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

    prep_ret = pf.prepare_async(
        a1=a1,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        num_experts=288,
        expert_map=None,
        apply_router_weight_on_input=False,
        quant_config=quant_config,
        defer_input_quant=True,
    )
    assert isinstance(prep_ret, tuple)
    hook, receiver = prep_ret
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
    fin_ret = pf.finalize_async(
        output=output,
        fused_expert_output=fused_out,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        apply_router_weight_on_input=False,
        weight_and_reduce_impl=TopKWeightAndReduceDelegate(),
    )
    assert isinstance(fin_ret, tuple)
    c_hook, c_recv = fin_ret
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


def test_nvfp4_local_partial_reduction_skips_global_scale():
    buf = _FakeRdmaBuffer(
        world_size=4,
        capacity=8,
        hidden=4096,
        num_experts=32,
        dispatch_dtype="nvfp4",
        communication_dtype="nvfp4",
        combine_reduction="nvfp4_local_partial",
    )
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=buf, max_tokens_per_rank=8, num_dispatchers=4
    )
    assert pf._combine_global_scale is None
    a1 = torch.randn((4, 4096), dtype=torch.bfloat16)
    topk_ids = torch.randint(0, 32, (4, 4), dtype=torch.int32)
    topk_weights = torch.rand((4, 4), dtype=torch.float32)
    pf.prepare(
        a1, topk_weights, topk_ids, 32, None, False, FUSED_MOE_UNQUANTIZED_CONFIG, True
    )
    assert buf.dispatch_calls[-1]["topk_weights"] is None
    fused_out = torch.randn((8, 32, 4096), dtype=torch.bfloat16)
    out = torch.empty((4, 4096), dtype=torch.bfloat16)
    pf.finalize(
        out, fused_out, topk_weights, topk_ids, False, TopKWeightAndReduceDelegate()
    )
    assert buf.combine_calls[-1]["global_scale"] is None
    assert pf._combine_global_scale is None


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
        prep0 = pf.prepare_async(a1, topk_weights, topk_ids, 16, None, False, qc, True)
        assert isinstance(prep0, tuple)
        hook0, recv0 = prep0
        # ubatch 1 dispatches before ubatch 0's receive hook executes
        prep1 = pf.prepare_async(a1, topk_weights, topk_ids, 16, None, False, qc, True)
        assert isinstance(prep1, tuple)
        hook1, recv1 = prep1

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


def test_shared_experts_order_for_flashinfer_rdma_and_eplb(monkeypatch):
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
        SharedExperts,
        SharedExpertsOrder,
    )

    pconf = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=8,
        dp_rank=0,
        ep_size=8,
        ep_rank=0,
        sp_size=1,
        use_ep=True,
        all2all_backend="flashinfer_rdma",
        enable_eplb=True,
    )
    moe_cfg = FusedMoEConfig(
        num_experts=256,
        experts_per_token=8,
        hidden_dim=5120,
        intermediate_size=2304,
        num_local_experts=32,
        num_logical_experts=256,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.DeepSeekV3,
        in_dtype=torch.bfloat16,
        max_num_tokens=512,
        moe_parallel_config=pconf,
        moe_backend="humming",
    )
    buf = _FakeRdmaBuffer(world_size=8, capacity=512, hidden=5120, num_experts=256)
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=buf, max_tokens_per_rank=512, num_dispatchers=8
    )

    monkeypatch.setenv("VLLM_DISABLE_SHARED_EXPERTS_STREAM", "0")
    monkeypatch.setenv("VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD", "256")
    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.runner.shared_experts.aux_stream",
            return_value=object(),
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.runner.shared_experts."
            "torch.cuda.Event",
            side_effect=lambda: object(),
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.runner.shared_experts."
            "current_platform.is_cuda_alike",
            return_value=True,
        ),
    ):
        se = SharedExperts(
            torch.nn.Identity(),
            moe_config=moe_cfg,
            enable_dbo=False,
            mk_can_overlap_shared_experts=lambda: pf.supports_async(),
            mk_prefers_multi_stream_shared_experts=(
                lambda: pf.prefers_multi_stream_shared_experts()
            ),
        )
        # EPLB on flashinfer_rdma must not disable overlap.
        assert not se._disable_shared_experts_overlap

        decode_x = torch.empty((144, 5120), dtype=torch.bfloat16)
        prefill_x = torch.empty((512, 5120), dtype=torch.bfloat16)

        # Non-DBO decode (<= threshold): MULTI_STREAM_OVERLAPPED
        assert (
            se._determine_shared_experts_order(decode_x)
            == SharedExpertsOrder.MULTI_STREAM_OVERLAPPED
        )
        assert not se.uses_mk_internal_overlap(decode_x)

        # Non-DBO prefill (> threshold): falls back to MK_INTERNAL_OVERLAPPED
        assert (
            se._determine_shared_experts_order(prefill_x)
            == SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
        )
        assert se.uses_mk_internal_overlap(prefill_x)

        # DBO active: falls back to MK_INTERNAL_OVERLAPPED
        with mock.patch(
            "vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma."
            "dbo_enabled",
            return_value=True,
        ):
            assert not pf.prefers_multi_stream_shared_experts()
            assert (
                se._determine_shared_experts_order(decode_x)
                == SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
            )

        # Other async backends (default prefers_multi_stream=False): unchanged
        se_other = SharedExperts(
            torch.nn.Identity(),
            moe_config=moe_cfg,
            enable_dbo=False,
            mk_can_overlap_shared_experts=lambda: True,
        )
        assert (
            se_other._determine_shared_experts_order(decode_x)
            == SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
        )

    # Disabling shared experts stream reverts flashinfer_rdma to MK_INTERNAL_OVERLAPPED
    monkeypatch.setenv("VLLM_DISABLE_SHARED_EXPERTS_STREAM", "1")
    with mock.patch(
        "vllm.model_executor.layers.fused_moe.runner.shared_experts."
        "current_platform.is_cuda_alike",
        return_value=True,
    ):
        se_disabled = SharedExperts(
            torch.nn.Identity(),
            moe_config=moe_cfg,
            enable_dbo=False,
            mk_can_overlap_shared_experts=lambda: pf.supports_async(),
            mk_prefers_multi_stream_shared_experts=(
                lambda: pf.prefers_multi_stream_shared_experts()
            ),
        )
        assert (
            se_disabled._determine_shared_experts_order(decode_x)
            == SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
        )


class _DummyBatchedExperts(mk.FusedMoEExpertsModular):
    def __init__(self, moe_config: FusedMoEConfig, max_num_tokens: int):
        super().__init__(
            moe_config=moe_config,
            quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
            max_num_tokens=max_num_tokens,
            num_dispatchers=moe_config.moe_parallel_config.ep_size,
        )
        self.apply_calls = 0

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

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.BatchedExperts

    def supports_chunking(self) -> bool:
        return False

    def supports_expert_map(self) -> bool:
        return False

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
        out_shape = (local_num_experts, self.max_num_tokens * self.num_dispatchers, K)
        return (1,), (1,), out_shape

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
        self.apply_calls += 1
        # Scale dispatched rows by 2.0 so combine verifies numerical propagation.
        output.copy_(hidden_states * 2.0)


class _ExactFakeRdmaBuffer(_FakeRdmaBuffer):
    """Fake RDMA buffer that round-trips token rows accurately for chunking tests."""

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
        res = super().dispatch(
            x,
            topk_idx,
            input_dtype=input_dtype,
            output_dtype=output_dtype,
            nvfp4_global_scale=nvfp4_global_scale,
            topk_weights=topk_weights,
            return_recv_hook=return_recv_hook,
        )
        # Store exact per-token inputs in expert 0 rows [0:M] for exact combine.
        if x.shape[0] > 0:
            res.data[0, : x.shape[0]].copy_(x)
        return _FakeDispatchResult(
            res.data, res.scales, res.counts, (x.shape[0],), res.recv_hook
        )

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
        res = super().combine(
            x,
            handle,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            global_scale=global_scale,
            out=out,
            return_recv_hook=return_recv_hook,
        )
        assert out is not None and topk_weights is not None
        m = handle[0]
        assert out.shape[0] == m
        if m > 0:
            scale = topk_weights.sum(dim=1, keepdim=True).to(out.dtype)
            out.copy_(x[0, :m] * scale)
        return res


def _make_rdma_modular_kernel(
    *, capacity: int = 8, world_size: int = 2, num_experts: int = 4, hidden: int = 4096
):
    pconf = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=world_size,
        dp_rank=0,
        ep_size=world_size,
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
        intermediate_size=2048,
        num_local_experts=num_experts // world_size,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.DeepSeekV3,
        in_dtype=torch.bfloat16,
        max_num_tokens=capacity,
        moe_parallel_config=pconf,
        moe_backend="humming",
    )
    buf = _ExactFakeRdmaBuffer(
        world_size=world_size,
        capacity=capacity,
        hidden=hidden,
        num_experts=num_experts,
        dispatch_dtype="bf16",
        communication_dtype="bf16",
    )
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=buf, max_tokens_per_rank=capacity, num_dispatchers=world_size
    )
    experts = _DummyBatchedExperts(moe_cfg, max_num_tokens=capacity)
    kernel = mk.FusedMoEKernel(pf, experts)
    return kernel, pf, buf, experts


def test_modular_kernel_single_launch_sync_vs_async_for_flashinfer_rdma():
    kernel, pf, buf, _ = _make_rdma_modular_kernel(capacity=8)
    w1 = torch.empty((2, 4096, 4096), dtype=torch.bfloat16)
    w2 = torch.empty((2, 4096, 2048), dtype=torch.bfloat16)
    a1 = torch.randn((4, 4096), dtype=torch.bfloat16)
    topk_ids = torch.zeros((4, 2), dtype=torch.int32)
    topk_weights = torch.full((4, 2), 0.5, dtype=torch.float32)

    # 1. Non-DBO with no MK_INTERNAL_OVERLAPPED shared experts -> single launch (False)
    out = kernel.apply(
        a1, w1, w2, topk_weights, topk_ids, MoEActivation.SILU, 4, None, False
    )
    assert isinstance(out, torch.Tensor)
    torch.testing.assert_close(out, a1 * 2.0)
    assert buf.dispatch_calls[-1]["return_recv_hook"] is False
    assert buf.combine_calls[-1]["return_recv_hook"] is False
    assert buf.hook_calls == 0

    # 2. Non-DBO with MK_INTERNAL_OVERLAPPED shared experts -> sync prepare,
    #    async combine so shared experts run between send and recv hook.
    shared_calls: list[int] = []

    class _FakeSharedExperts:
        def uses_mk_internal_overlap(self, x: torch.Tensor) -> bool:
            return True

        def __call__(self, x: torch.Tensor, order: Any) -> None:
            shared_calls.append(x.shape[0])

    kernel.apply(
        a1,
        w1,
        w2,
        topk_weights,
        topk_ids,
        MoEActivation.SILU,
        4,
        None,
        False,
        shared_experts=_FakeSharedExperts(),  # type: ignore[arg-type]
        shared_experts_input=a1,
    )
    assert buf.dispatch_calls[-1]["return_recv_hook"] is False
    assert buf.combine_calls[-1]["return_recv_hook"] is True
    assert buf.hook_calls == 1
    assert shared_calls == [4]

    # 3. DBO active -> both prepare and combine use return_recv_hook=True and yield
    yields: list[str] = []
    registered: list[Any] = []

    def _register(hook: Any) -> None:
        registered.append(hook)

    def _yield() -> None:
        yields.append("yield")
        while registered:
            registered.pop(0)()

    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.modular_kernel.dbo_enabled",
            return_value=True,
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma."
            "dbo_enabled",
            return_value=True,
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.modular_kernel.dbo_register_recv_hook",
            side_effect=_register,
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.modular_kernel.dbo_yield",
            side_effect=_yield,
        ),
    ):
        kernel.apply(
            a1, w1, w2, topk_weights, topk_ids, MoEActivation.SILU, 4, None, False
        )

    assert buf.dispatch_calls[-1]["return_recv_hook"] is True
    assert buf.combine_calls[-1]["return_recv_hook"] is True
    assert len(yields) == 2


def test_rdma_max_chunk_tokens_cap_and_dp_dbo_lockstep_chunking(monkeypatch):
    from vllm.forward_context import (
        DPMetadata,
        ForwardContext,
        override_forward_context,
    )
    from vllm.model_executor.layers.fused_moe.all2all_utils import (
        maybe_make_prepare_finalize,
    )
    from vllm.v1.worker.ubatch_utils import UBatchSlice

    # 1. VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS caps buffer capacity in all2all_utils
    pconf = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=8,
        dp_rank=0,
        ep_size=8,
        ep_rank=0,
        sp_size=1,
        use_ep=True,
        all2all_backend="flashinfer_rdma",
        enable_eplb=False,
    )
    moe_cfg = FusedMoEConfig(
        num_experts=256,
        experts_per_token=8,
        hidden_dim=5120,
        intermediate_size=2304,
        num_local_experts=32,
        num_logical_experts=256,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.DeepSeekV3,
        in_dtype=torch.bfloat16,
        max_num_tokens=4096,
        moe_parallel_config=pconf,
        moe_backend="humming",
    )
    fake_mgr = mock.MagicMock()
    fake_mgr.world_size = 8
    fake_mgr.get_handle.return_value = _FakeRdmaBuffer(
        world_size=8, capacity=1024, hidden=5120, num_experts=256
    )
    fake_vllm_cfg = mock.MagicMock()
    fake_vllm_cfg.parallel_config.use_ubatching = False

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS", "1024")
    with mock.patch(
        "vllm.model_executor.layers.fused_moe.all2all_utils.get_current_vllm_config",
        return_value=fake_vllm_cfg,
    ):
        capped_pf = maybe_make_prepare_finalize(
            moe=moe_cfg,
            quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
            all2all_manager=fake_mgr,
        )
    assert isinstance(capped_pf, FlashInferRdmaPrepareAndFinalize)
    assert capped_pf.max_num_tokens_per_rank() == 1024
    assert (
        fake_mgr.get_handle.call_args.args[0]["num_max_dispatch_tokens_per_rank"]
        == 1024
    )

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS", "-1")
    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.all2all_utils."
            "get_current_vllm_config",
            return_value=fake_vllm_cfg,
        ),
        pytest.raises(ValueError, match="VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS"),
    ):
        maybe_make_prepare_finalize(
            moe=moe_cfg,
            quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
            all2all_manager=fake_mgr,
        )
    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS", raising=False)

    # 2. DP-lockstep chunking: local rank has 10 tokens while peer DP rank has 25
    #    with capacity=8 -> both ranks run ceil(25 / 8) = 4 chunks ([8, 2, 0, 0]).
    kernel, _, buf, experts = _make_rdma_modular_kernel(capacity=8)
    w1 = torch.empty((2, 4096, 4096), dtype=torch.bfloat16)
    w2 = torch.empty((2, 4096, 2048), dtype=torch.bfloat16)
    a1 = torch.randn((10, 4096), dtype=torch.bfloat16)
    topk_ids = torch.zeros((10, 2), dtype=torch.int32)
    topk_weights = torch.rand((10, 2), dtype=torch.float32)

    shared_calls: list[int] = []

    class _FakeSharedExperts:
        def uses_mk_internal_overlap(self, x: torch.Tensor) -> bool:
            return True

        def __call__(self, x: torch.Tensor, order: Any) -> None:
            shared_calls.append(x.shape[0])

    dp_meta = DPMetadata(
        num_tokens_across_dp_cpu=torch.tensor([25, 10], dtype=torch.int32),
    )
    ctx = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        dp_metadata=dp_meta,
    )
    with override_forward_context(ctx):
        out = kernel.apply(
            a1,
            w1,
            w2,
            topk_weights,
            topk_ids,
            MoEActivation.SILU,
            4,
            None,
            False,
            shared_experts=_FakeSharedExperts(),  # type: ignore[arg-type]
            shared_experts_input=a1,
        )

    assert isinstance(out, torch.Tensor)
    expected = (a1 * 2.0) * topk_weights.sum(dim=1, keepdim=True).to(a1.dtype)
    torch.testing.assert_close(out, expected)
    assert [c["x"].shape[0] for c in buf.dispatch_calls] == [8, 2, 0, 0]
    assert len(buf.combine_calls) == 4
    assert experts.apply_calls == 4
    # Shared experts must execute exactly once on the final chunk.
    assert shared_calls == [10]

    # 3. DBO lockstep: odd split u0=8, u1=9 with capacity=8 -> both run 2 chunks.
    kernel_dbo, _, buf_dbo, _ = _make_rdma_modular_kernel(capacity=8)
    slices = [
        UBatchSlice(slice(0, 1), slice(0, 8)),
        UBatchSlice(slice(0, 1), slice(8, 17)),
    ]
    a1_u0 = torch.randn((8, 4096), dtype=torch.bfloat16)
    ids_u0 = torch.zeros((8, 2), dtype=torch.int32)
    w_u0 = torch.full((8, 2), 0.5, dtype=torch.float32)
    ctx_u0 = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        dp_metadata=DPMetadata(
            num_tokens_across_dp_cpu=torch.tensor([8, 8], dtype=torch.int32),
        ),
        ubatch_slices=slices,
    )
    registered: list[Any] = []
    yields = 0

    def _dbo_yield() -> None:
        nonlocal yields
        yields += 1
        while registered:
            registered.pop(0)()

    with (
        override_forward_context(ctx_u0),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.modular_kernel.dbo_enabled",
            return_value=True,
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma."
            "dbo_enabled",
            return_value=True,
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.modular_kernel.dbo_register_recv_hook",
            side_effect=registered.append,
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.modular_kernel.dbo_yield",
            side_effect=_dbo_yield,
        ),
    ):
        out_u0 = kernel_dbo.apply(
            a1_u0, w1, w2, w_u0, ids_u0, MoEActivation.SILU, 4, None, False
        )

    assert isinstance(out_u0, torch.Tensor)
    torch.testing.assert_close(out_u0, a1_u0 * 2.0)
    assert [c["x"].shape[0] for c in buf_dbo.dispatch_calls] == [8, 0]
    assert yields == 4


def test_batched_humming_skips_dead_w13_quant_workspace_and_clamps_valid_m():
    from types import SimpleNamespace

    from vllm.forward_context import (
        DPMetadata,
        ForwardContext,
        override_forward_context,
    )
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        BatchedHummingGroupedExperts,
    )

    experts = BatchedHummingGroupedExperts.__new__(BatchedHummingGroupedExperts)
    experts.num_experts = 32
    experts.global_num_experts = 256
    experts.max_num_tokens = 1024
    experts.num_dispatchers = 8
    experts._gate_up_dim = 4608
    experts._intermediate_dim = 2304
    experts._hidden_dim = 5120
    experts._gate_up_input_width = 5120
    experts._down_input_width = 2304
    experts._a_torch_dtype = torch.float8_e4m3fn
    experts._down_a_torch_dtype = torch.float8_e4m3fn
    experts._c_torch_dtype = torch.bfloat16
    experts._w13_group_scale = (40, torch.int32)
    experts._w2_group_scale = (18, torch.int32)
    experts._indexed_input = False
    experts.skip_w13_input_quant_workspace = False
    experts.moe_config = SimpleNamespace(in_dtype=torch.bfloat16, experts_per_token=8)
    experts.quant_config = FUSED_MOE_UNQUANTIZED_CONFIG

    ws1_before, ws2_before, out_shape = experts._workspace_shapes(
        1024, 8, MoEActivation.SILU
    )
    assert out_shape == (32, 8192, 5120)

    # Wire-quantized opaque MXFP8 buffer enables skip_w13_input_quant_workspace
    buf_mxfp8 = _FakeRdmaBuffer(
        world_size=8,
        capacity=1024,
        hidden=5120,
        num_experts=256,
        dispatch_dtype="raw",
        communication_dtype="nvfp4",
    )
    buf_mxfp8.dispatch_layout = SimpleNamespace(  # type: ignore[attr-defined]
        data_bytes=5120, scale_bytes=160
    )
    pf_mxfp8 = FlashInferRdmaPrepareAndFinalize(
        buffers=buf_mxfp8, max_tokens_per_rank=1024, num_dispatchers=8
    )
    pf_mxfp8.post_init_setup(experts)
    assert experts.skip_w13_input_quant_workspace is True

    ws1_after, ws2_after, _ = experts._workspace_shapes(1024, 8, MoEActivation.SILU)
    assert ws1_after == ws1_before
    # Dropping dead quanted_gate_up_input + w13_group_scales cuts ws2 by >50%.
    assert ws2_after[0] < ws2_before[0] // 2

    # prepare_buffers produces gate_up_output, quanted_down_input, w2_group_scales
    # and omits the dead w13 buffers (tested at small scale to keep CPU RAM tiny).
    experts.num_experts = 2
    experts.max_num_tokens = 4
    experts.num_dispatchers = 2
    ws1_s, ws2_s, _ = experts._workspace_shapes(4, 2, MoEActivation.SILU)
    bufs = experts.prepare_buffers(
        torch.empty(ws1_s, dtype=torch.bfloat16),
        torch.empty(ws2_s, dtype=torch.bfloat16),
        4,
        2,
        MoEActivation.SILU,
    )
    assert "gate_up_output" in bufs
    assert "quanted_down_input" in bufs
    assert "w2_group_scales" in bufs
    assert "quanted_gate_up_input" not in bufs
    assert "w13_group_scales" not in bufs

    # BF16 wire buffer leaves skip_w13_input_quant_workspace False.
    experts.skip_w13_input_quant_workspace = False
    buf_bf16 = _FakeRdmaBuffer(
        world_size=8, capacity=1024, hidden=5120, num_experts=256, dispatch_dtype="bf16"
    )
    pf_bf16 = FlashInferRdmaPrepareAndFinalize(
        buffers=buf_bf16, max_tokens_per_rank=1024, num_dispatchers=8
    )
    pf_bf16.post_init_setup(experts)
    assert experts.skip_w13_input_quant_workspace is False

    # get_global_valid_shape_m clamps DP token sum to batched chunk capacity.
    experts.max_num_tokens = 1024
    experts.num_dispatchers = 8
    dp_meta = DPMetadata(
        num_tokens_across_dp_cpu=torch.full((8,), 4096, dtype=torch.int32),
    )
    ctx = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        dp_metadata=dp_meta,
    )
    with override_forward_context(ctx):
        valid_m = experts.get_global_valid_shape_m(torch.zeros((1024, 8)))
    assert valid_m == 1024 * 8 * 8


def test_dbo_green_ctx_zero_comm_stream_and_capture_safety(monkeypatch):
    """Verify FlashInferRdma DBO comm_stream overlap under VLLM_DBO_GREEN_CTX=0:
    1. Enabled for BOTH eager and FULL CUDA Graph capture/replay when
       VLLM_FLASHINFER_RDMA_DBO_COMM_STREAM=1 and a distinct comm_stream exists.
    2. Opt-out via VLLM_FLASHINFER_RDMA_DBO_COMM_STREAM=0 restores single-stream
       recv_hook mode.
    3. During CUDA Graph capture, tensor.record_stream() is never invoked,
       persistent dispatch_out is reused, and combine_reduction="nvfp4_local_partial"
       passes global_scale=None without allocating.
    4. With VLLM_DBO_GREEN_CTX=1, capture keeps single-stream recv_hook mode.
    """
    from vllm.model_executor.layers.fused_moe.prepare_finalize import (
        flashinfer_rdma as fr_mod,
    )

    class _CudaFlagTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    buf0 = _FakeRdmaBuffer(
        world_size=4,
        capacity=4,
        hidden=4096,
        num_experts=16,
        dispatch_dtype="bf16",
        communication_dtype="nvfp4",
        combine_reduction="nvfp4_local_partial",
    )
    buf1 = _FakeRdmaBuffer(
        world_size=4,
        capacity=4,
        hidden=4096,
        num_experts=16,
        dispatch_dtype="bf16",
        communication_dtype="nvfp4",
        combine_reduction="nvfp4_local_partial",
    )
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=(buf0, buf1), max_tokens_per_rank=4, num_dispatchers=4
    )
    a1 = torch.randn((2, 4096), dtype=torch.bfloat16).as_subclass(_CudaFlagTensor)
    topk_ids = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    topk_weights = torch.ones((2, 2), dtype=torch.float32)

    monkeypatch.setattr(fr_mod.envs, "VLLM_DBO_GREEN_CTX", False)
    monkeypatch.setattr(fr_mod.envs, "VLLM_FLASHINFER_RDMA_DBO_COMM_STREAM", True)
    monkeypatch.setattr(fr_mod, "dbo_enabled", lambda: True)
    monkeypatch.setattr(fr_mod, "dbo_green_ctx_streams", lambda: None)
    monkeypatch.setattr(fr_mod, "dbo_has_comm_stream", lambda: True)
    monkeypatch.setattr(fr_mod, "dbo_current_ubatch_id", lambda: 0)

    # 1. Both eager and capture return True with GREEN_CTX=0.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert pf._should_use_dbo_comm_stream(True, a1) is True
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert pf._should_use_dbo_comm_stream(True, a1) is True

    # 2. Opt-out via env disables comm_stream.
    monkeypatch.setattr(fr_mod.envs, "VLLM_FLASHINFER_RDMA_DBO_COMM_STREAM", False)
    assert pf._should_use_dbo_comm_stream(True, a1) is False
    monkeypatch.setattr(fr_mod.envs, "VLLM_FLASHINFER_RDMA_DBO_COMM_STREAM", True)

    # 3. GREEN_CTX=1 preserves eager-only behavior (capture stays False).
    monkeypatch.setattr(fr_mod.envs, "VLLM_DBO_GREEN_CTX", True)
    monkeypatch.setattr(fr_mod, "dbo_green_ctx_streams", lambda: ("comm", "comp"))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert pf._should_use_dbo_comm_stream(True, a1) is True
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert pf._should_use_dbo_comm_stream(True, a1) is False

    # 4. End-to-end prepare_async + finalize_async under GREEN_CTX=0 capture:
    #    zero record_stream calls, return_recv_hook=False, global_scale=None,
    #    and proper comm/compute handoff calls.
    monkeypatch.setattr(fr_mod.envs, "VLLM_DBO_GREEN_CTX", False)
    monkeypatch.setattr(fr_mod, "dbo_green_ctx_streams", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    events: list[str] = []
    monkeypatch.setattr(
        fr_mod, "dbo_switch_to_comm_sync", lambda: events.append("switch_comm_sync")
    )
    monkeypatch.setattr(
        fr_mod, "dbo_switch_to_comm", lambda: events.append("switch_comm")
    )
    monkeypatch.setattr(
        fr_mod, "dbo_switch_to_compute", lambda: events.append("switch_compute")
    )
    monkeypatch.setattr(
        fr_mod,
        "dbo_yield_and_switch_from_comm_to_compute",
        lambda: events.append("yield_comm_to_compute"),
    )
    monkeypatch.setattr(fr_mod, "current_stream", lambda: object())

    def _forbid_record_stream(self: torch.Tensor, stream: Any) -> None:
        raise AssertionError("record_stream must be skipped during graph capture")

    monkeypatch.setattr(torch.Tensor, "record_stream", _forbid_record_stream)

    prep_ret = pf.prepare_async(
        a1, topk_weights, topk_ids, 16, None, False, FUSED_MOE_UNQUANTIZED_CONFIG, True
    )
    assert callable(prep_ret)  # No recv_hook tuple when using comm_stream
    assert buf0.dispatch_calls[-1]["return_recv_hook"] is False
    prep_ret()

    out = torch.empty((2, 4096), dtype=torch.bfloat16).as_subclass(_CudaFlagTensor)
    fused_out = torch.randn((4, 16, 4096), dtype=torch.bfloat16)
    fin_ret = pf.finalize_async(
        out, fused_out, topk_weights, topk_ids, False, TopKWeightAndReduceDelegate()
    )
    assert callable(fin_ret)
    assert buf0.combine_calls[-1]["return_recv_hook"] is False
    assert buf0.combine_calls[-1]["global_scale"] is None
    fin_ret()

    assert events == [
        "switch_comm_sync",
        "yield_comm_to_compute",
        "switch_comm_sync",
        "switch_compute",
        "switch_comm",
        "yield_comm_to_compute",
    ]
