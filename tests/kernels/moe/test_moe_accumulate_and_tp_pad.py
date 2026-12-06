# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for in-place shared-output accumulation in SM12x CuTe-DSL MoE and
zero-copy TP-aligned row padding for `sp_reduce_scatter`."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_sm12x_moe import (
    FlashInferCuteDSLSm12xExperts,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
    MoEPrepareAndFinalizeNoDPEPModular,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.router.zero_expert_router import (
    ZeroExpertRouter,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceContiguous,
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp8Dynamic,
    kNvfp4Dynamic,
)
from vllm.models.common.ops import sequence_parallel as sp_ops
from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer_cutedsl_sm12x_moe_nvfp4
from vllm.utils.math_utils import round_up

_requires_sm12x_moe = pytest.mark.skipif(
    not (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
        and has_flashinfer_cutedsl_sm12x_moe_nvfp4()
    ),
    reason="Requires SM120 CUDA GPU with FlashInfer SM12x CuTe-DSL NVFP4 MoE",
)


def _make_cpu_vllm_config() -> VllmConfig:
    return VllmConfig(device_config=DeviceConfig(device="cpu"))


def _make_moe_config(
    *,
    hidden_dim: int = 128,
    inter_dim: int = 64,
    num_experts: int = 4,
    topk: int = 2,
    tp_size: int = 1,
    pcp_size: int = 1,
    is_lora_enabled: bool = False,
    skip_final_all_reduce: bool = True,
    device: str = "cpu",
) -> FusedMoEConfig:
    pconf = FusedMoEParallelConfig(
        tp_size=tp_size,
        pcp_size=pcp_size,
        dp_size=1,
        ep_size=1,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=1,
        use_ep=False,
        all2all_backend="allgather_reducescatter",
        enable_eplb=False,
    )
    return FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=topk,
        hidden_dim=hidden_dim,
        intermediate_size=inter_dim,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device=device,
        routing_method=RoutingMethodType.TopK,
        moe_parallel_config=pconf,
        in_dtype=torch.bfloat16,
        is_lora_enabled=is_lora_enabled,
        skip_final_all_reduce=skip_final_all_reduce,
    )


def _make_nvfp4_quant_config(num_experts: int = 4) -> FusedMoEQuantConfig:
    return FusedMoEQuantConfig.make(
        quant_dtype="nvfp4",
        w1_scale=torch.ones((num_experts, 128, 8), dtype=torch.float8_e4m3fn),
        w2_scale=torch.ones((num_experts, 128, 4), dtype=torch.float8_e4m3fn),
        a1_gscale=torch.ones((1,), dtype=torch.float32),
        a2_gscale=torch.ones((1,), dtype=torch.float32),
        g1_alphas=torch.ones((num_experts,), dtype=torch.float32),
        g2_alphas=torch.ones((num_experts,), dtype=torch.float32),
    )


class _DummyAccumExperts(mk.FusedMoEExpertsModular):
    """CPU-runnable modular experts that model hardware scatter-add into `output`."""

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        *,
        can_accumulate: bool = True,
        noop_finalize: bool = True,
        delta_fn=None,
    ) -> None:
        super().__init__(moe_config=moe_config, quant_config=quant_config)
        self._can_accumulate = can_accumulate
        self._noop_finalize = noop_finalize
        self._delta_fn = delta_fn
        self.apply_calls: list[dict[str, object]] = []

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        return True

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        del weight_key, activation_key
        return True

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        del activation
        return True

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        del moe_parallel_config
        return True

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    def input_quant_key(self) -> QuantKey | None:
        return kNvfp4Dynamic

    def output_hidden_dim(self, hidden_dim: int) -> int:
        del hidden_dim
        return self.moe_config.hidden_dim

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return (
            TopKWeightAndReduceNoOP()
            if self._noop_finalize
            else TopKWeightAndReduceContiguous()
        )

    def supports_accumulate_into_output(self) -> bool:
        return self._can_accumulate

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
        del N, K, global_num_experts, local_num_experts, expert_tokens_meta, activation
        h = self.moe_config.hidden_dim
        out_shape = (M, h) if self._noop_finalize else (M, topk, h)
        return (M * h,), (M * h,), out_shape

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
        accumulate_output: bool = False,
    ) -> None:
        del (
            w1,
            w2,
            activation,
            global_num_experts,
            expert_map,
            a1q_scale,
            a2_scale,
            expert_tokens_meta,
            apply_router_weight_on_input,
        )
        # Simulate FC1 scatter overwriting workspace13 to prove disjointness.
        if workspace13.numel() > 0:
            workspace13.fill_(77.0)
        if workspace2.numel() > 0:
            workspace2.fill_(88.0)

        m = hidden_states.shape[0]
        if self._delta_fn is not None:
            delta = self._delta_fn(hidden_states, topk_weights, topk_ids)
        else:
            w_sum = topk_weights.sum(dim=-1, keepdim=True).to(output.dtype)
            delta = (
                torch.arange(1, m + 1, dtype=output.dtype, device=output.device)
                .unsqueeze(1)
                .expand(m, self.moe_config.hidden_dim)
                * w_sum
            )

        self.apply_calls.append(
            {
                "accumulate_output": accumulate_output,
                "output_ptr": output.data_ptr(),
                "output_shape": tuple(output.shape),
                "output_before": output.clone(),
                "ws13_overlaps_output": mk._tensors_overlap(output, workspace13),
            }
        )
        if not accumulate_output:
            output.zero_()
        output.add_(delta)


class _DummyQuantMethod(FusedMoEMethodBase):
    def __init__(
        self,
        moe_config: FusedMoEConfig,
        moe_kernel: mk.FusedMoEKernel,
        quant_config: FusedMoEQuantConfig,
    ) -> None:
        super().__init__(moe_config)
        self.moe_kernel = moe_kernel
        self.moe_quant_config = quant_config

    def create_weights(self, *args, **kwargs):
        pass

    def get_fused_moe_quant_config(self, layer: RoutedExperts) -> FusedMoEQuantConfig:
        del layer
        assert self.moe_quant_config is not None
        return self.moe_quant_config

    def supports_accumulate_into_output(self) -> bool:
        return (
            self.moe_kernel is not None
            and self.moe_kernel.supports_accumulate_into_output()
        )

    def _apply_routed(
        self,
        layer: RoutedExperts,
        x: torch.Tensor | QuantizedActivation,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts,
        shared_experts_input,
        eplb_state=None,
        output: torch.Tensor | None = None,
        accumulate_output: bool = False,
    ) -> torch.Tensor:
        assert self.moe_kernel is not None
        res = self.moe_kernel.apply(
            x,
            layer.w13_weight,
            layer.w2_weight,
            topk_weights,
            topk_ids,
            activation=layer.activation,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
            eplb_state=eplb_state,
            output=output,
            accumulate_output=accumulate_output,
        )
        assert isinstance(res, torch.Tensor)
        return res

    def apply(
        self,
        layer: torch.nn.Module,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        assert isinstance(layer, RoutedExperts)
        return self._apply_routed(layer, *args, **kwargs)


class _FakeSharedMLP(torch.nn.Module):
    """Deterministic shared expert that records the exact returned tensor ptr."""

    def __init__(self, hidden_dim: int, *, fill_tail_garbage: bool = False) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.fill_tail_garbage = fill_tail_garbage
        self.last_output_ptr: int | None = None
        self.last_input_rows: int | None = None

    def forward(self, x: torch.Tensor | QuantizedActivation) -> torch.Tensor:
        if isinstance(x, QuantizedActivation):
            rows = x.orig_shape[0]
            dtype = x.orig_dtype
            device = x.data.device
            base = x.data.float().mean(dim=-1, keepdim=True)
        else:
            rows = x.shape[0]
            dtype = x.dtype
            device = x.device
            base = x.float().mean(dim=-1, keepdim=True)
        self.last_input_rows = rows
        cols = torch.linspace(0.25, 1.5, self.hidden_dim, device=device).unsqueeze(0)
        out = (base + cols).to(dtype).contiguous()
        if self.fill_tail_garbage and rows > 0:
            # Put distinct non-zero values in every row so tail zeroing is verified.
            out = out + 3.5
        self.last_output_ptr = out.data_ptr()
        return out


class _StubRouter:
    def __init__(self, top_k: int = 2) -> None:
        self.top_k = top_k
        self.eplb_state = None
        self._routing_replay_out = None

    def select_experts(
        self,
        *,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        topk_indices_dtype: torch.dtype | None,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del router_logits, input_ids
        m = hidden_states.shape[0]
        dtype = topk_indices_dtype or torch.int32
        weights = torch.full(
            (m, self.top_k),
            0.5 / self.top_k,
            dtype=torch.float32,
            device=hidden_states.device,
        )
        ids = (
            torch.arange(self.top_k, dtype=dtype, device=hidden_states.device)
            .unsqueeze(0)
            .expand(m, -1)
            .contiguous()
        )
        return weights, ids


def _make_stub_runner(
    *,
    layer_name: str,
    hidden_dim: int = 128,
    inter_dim: int = 64,
    num_experts: int = 4,
    topk: int = 2,
    can_accumulate: bool = True,
    with_shared: bool = True,
    fill_tail_garbage: bool = False,
    routed_scaling_factor: float = 1.0,
    routed_output_transform: torch.nn.Module | None = None,
    output_is_reduced: bool = False,
    is_lora_enabled: bool = False,
    pcp_size: int = 1,
    router=None,
) -> tuple[MoERunner, _DummyAccumExperts, _FakeSharedMLP | None]:
    moe_config = _make_moe_config(
        hidden_dim=hidden_dim,
        inter_dim=inter_dim,
        num_experts=num_experts,
        topk=topk,
        pcp_size=pcp_size,
        is_lora_enabled=is_lora_enabled,
        skip_final_all_reduce=True,
        device="cpu",
    )
    qcfg = _make_nvfp4_quant_config(num_experts)

    class _PF(MoEPrepareAndFinalizeNoDPEPModular):
        def output_is_reduced(self) -> bool:
            return output_is_reduced

    experts = _DummyAccumExperts(moe_config, qcfg, can_accumulate=can_accumulate)
    moe_kernel = mk.FusedMoEKernel(_PF(), experts)
    qmethod = _DummyQuantMethod(moe_config, moe_kernel, qcfg)

    routed = object.__new__(RoutedExperts)
    torch.nn.Module.__init__(routed)
    routed.moe_config = moe_config
    routed.quant_method = qmethod
    routed.activation = MoEActivation.SILU
    routed.global_num_experts = num_experts
    routed._expert_map = None
    routed.expert_mask = None
    routed.apply_router_weight_on_input = False
    routed.w13_weight = torch.zeros((num_experts, 2 * inter_dim, hidden_dim // 2))
    routed.w2_weight = torch.zeros((num_experts, hidden_dim, inter_dim // 2))

    shared_mlp = (
        _FakeSharedMLP(hidden_dim, fill_tail_garbage=fill_tail_garbage)
        if with_shared
        else None
    )
    runner = MoERunner(
        layer_name=layer_name,
        moe_config=moe_config,
        router=router if router is not None else _StubRouter(top_k=topk),
        routed_experts=routed,
        shared_experts=shared_mlp,
        routed_output_transform=routed_output_transform,
        routed_scaling_factor=routed_scaling_factor,
    )
    return runner, experts, shared_mlp


@pytest.mark.cpu_test
def test_supports_accumulate_into_output_gating() -> None:
    """Verify every capability precondition on `FusedMoEKernel`."""
    moe_config = _make_moe_config(device="cpu")
    qcfg = _make_nvfp4_quant_config()

    sm12x_experts = FlashInferCuteDSLSm12xExperts(moe_config, qcfg)
    assert sm12x_experts.supports_accumulate_into_output() is True

    pf_ok = MoEPrepareAndFinalizeNoDPEPModular()
    assert pf_ok.supports_accumulate_into_output() is True
    assert mk.FusedMoEKernel(pf_ok, sm12x_experts).supports_accumulate_into_output()

    # Non-accumulating experts -> False.
    non_accum = _DummyAccumExperts(moe_config, qcfg, can_accumulate=False)
    assert not mk.FusedMoEKernel(pf_ok, non_accum).supports_accumulate_into_output()

    # Non-noop TopKWeightAndReduce -> False.
    non_noop = _DummyAccumExperts(
        moe_config, qcfg, can_accumulate=True, noop_finalize=False
    )
    assert not mk.FusedMoEKernel(pf_ok, non_noop).supports_accumulate_into_output()

    # Prepare/finalize that declines accumulation -> False.
    class _PFNoAccum(MoEPrepareAndFinalizeNoDPEPModular):
        def supports_accumulate_into_output(self) -> bool:
            return False

    assert not mk.FusedMoEKernel(
        _PFNoAccum(), sm12x_experts
    ).supports_accumulate_into_output()

    # Pre-reduced finalize -> False.
    class _PFReduced(MoEPrepareAndFinalizeNoDPEPModular):
        def output_is_reduced(self) -> bool:
            return True

    assert not mk.FusedMoEKernel(
        _PFReduced(), sm12x_experts
    ).supports_accumulate_into_output()

    # Async finalize (overlapped shared experts) -> False.
    class _PFAsync(MoEPrepareAndFinalizeNoDPEPModular):
        def supports_async(self) -> bool:
            return True

    assert not mk.FusedMoEKernel(
        _PFAsync(), sm12x_experts
    ).supports_accumulate_into_output()


@pytest.mark.cpu_test
def test_sm12x_experts_apply_accumulate_skips_zero_and_guards_ws13_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`FlashInferCuteDSLSm12xExperts.apply(..., accumulate_output=True)` must:
    1) skip `output.zero_()` and preserve pre-populated `output` into FC2;
    2) reject `output` aliasing `workspace13` when scattering FC1 inputs;
    3) handle `m == 0` cleanly."""
    from vllm.model_executor.layers.fused_moe.experts import (
        flashinfer_cutedsl_sm12x_moe as sm12x_mod,
    )

    hidden_dim, inter_dim, e_local, topk, m = 128, 64, 4, 2, 5
    moe_config = _make_moe_config(
        hidden_dim=hidden_dim,
        inter_dim=inter_dim,
        num_experts=e_local,
        topk=topk,
        device="cpu",
    )
    qcfg = _make_nvfp4_quant_config(e_local)
    experts = FlashInferCuteDSLSm12xExperts(moe_config, qcfg)

    class _ActivationType:
        Swiglu = "swiglu"
        Situ = "situ"
        Relu2 = "relu2"

    routed_delta = torch.arange(m * hidden_dim, dtype=torch.bfloat16).reshape(
        m, hidden_dim
    ) * torch.tensor(0.125, dtype=torch.bfloat16)
    seen_out_before_fc2: list[torch.Tensor] = []

    def _fake_fc2(*_args, out: torch.Tensor, **_kw):
        seen_out_before_fc2.append(out.clone())
        # Emulate hardware `red.global.add.noftz.v4.bf16x2` accumulating into `out`.
        out.add_(routed_delta[: out.shape[0]])

    fc1_mod = SimpleNamespace(
        ActivationType=_ActivationType,
        out_sf_shape=lambda total_pairs, inter, _e: (total_pairs, inter // 16),
        select_tactic=lambda **_kw: ((128, 128, 128), False),
        is_swapab=lambda _tile: False,
        cute_dsl_sm12x_fc1_act_q1_nvfp4=lambda *_a, **_kw: None,
    )
    fc2_mod = SimpleNamespace(
        select_tile=lambda **_kw: (128, 128, 128),
        is_swapab=lambda _tile: False,
        cute_dsl_sm12x_fc2_finalize_nvfp4=_fake_fc2,
    )
    q0_mod = SimpleNamespace(
        Nvfp4RouteMetaWorkspace=lambda *args: args,
        Nvfp4DecodeRouteMetaWorkspace=lambda *args: args,
        nvfp4_route_meta_triton=lambda *_a, **_kw: None,
        build_nvfp4_worklist=lambda *_a, **_kw: None,
        compute_padded_offset=lambda total_pairs, _e, _align: total_pairs,
    )

    class _FakeScatterKernel:
        def __getitem__(self, _grid):
            # Overwrite workspace13 outputs (`args[4]`, `args[5]`) to prove
            # non-aliasing.
            def _launch(*args, **_kw):
                args[4].fill_(9)
                args[5].fill_(7)

            return _launch

    monkeypatch.setattr(sm12x_mod, "_sm12x_modules", lambda: (fc1_mod, fc2_mod, q0_mod))
    monkeypatch.setattr(
        sm12x_mod, "_scatter_prequant_nvfp4_kernel", _FakeScatterKernel()
    )
    monkeypatch.setattr(sm12x_mod, "dbo_enabled", lambda: False)

    ws13_shape, ws2_shape, _ = experts.workspace_shapes(
        m,
        2 * inter_dim,
        hidden_dim // 2,
        topk,
        e_local,
        e_local,
        None,
        MoEActivation.SILU,
    )
    w1 = torch.zeros((e_local, 2 * inter_dim, hidden_dim // 2), dtype=torch.uint8)
    w2 = torch.zeros((e_local, hidden_dim, inter_dim // 2), dtype=torch.uint8)
    a1q = torch.zeros((m, hidden_dim // 2), dtype=torch.uint8)
    a1q_scale = torch.zeros((m, hidden_dim // 16), dtype=torch.uint8)
    topk_weights = torch.full((m, topk), 0.5, dtype=torch.float32)
    topk_ids = torch.zeros((m, topk), dtype=torch.int32)
    ws13 = torch.zeros(ws13_shape, dtype=torch.bfloat16)
    ws2 = torch.zeros(ws2_shape, dtype=torch.bfloat16)

    # 1) accumulate_output=False zeroes pre-existing contents before FC2.
    base = torch.full((m, hidden_dim), 2.5, dtype=torch.bfloat16)
    out_fresh = base.clone()
    experts.apply(
        out_fresh,
        a1q,
        w1,
        w2,
        topk_weights,
        topk_ids,
        MoEActivation.SILU,
        e_local,
        None,
        a1q_scale,
        None,
        ws13,
        ws2,
        None,
        False,
        accumulate_output=False,
    )
    assert torch.equal(seen_out_before_fc2[-1], torch.zeros_like(base))
    assert torch.equal(out_fresh, routed_delta)

    # 2) accumulate_output=True preserves `base` and accumulates into it in place.
    out_accum = base.clone()
    experts.apply(
        out_accum,
        a1q,
        w1,
        w2,
        topk_weights,
        topk_ids,
        MoEActivation.SILU,
        e_local,
        None,
        a1q_scale,
        None,
        ws13,
        ws2,
        None,
        False,
        accumulate_output=True,
    )
    assert torch.equal(seen_out_before_fc2[-1], base)
    assert torch.equal(out_accum, base + routed_delta)

    # 3) Aliasing `output` with `workspace13` when scattering must raise ValueError.
    common = torch.full((max(ws13.numel(), m * hidden_dim),), 3.0, dtype=torch.bfloat16)
    aliased_out = common[: m * hidden_dim].view(m, hidden_dim)
    aliased_ws13 = common[: ws13.numel()].view(ws13_shape)
    with pytest.raises(ValueError, match="disjoint from `workspace13`"):
        experts.apply(
            aliased_out,
            a1q,
            w1,
            w2,
            topk_weights,
            topk_ids,
            MoEActivation.SILU,
            e_local,
            None,
            a1q_scale,
            None,
            aliased_ws13,
            ws2,
            None,
            False,
            accumulate_output=True,
        )

    # 4) m == 0 with accumulate_output=True is a clean no-op.
    empty_out = torch.empty((0, hidden_dim), dtype=torch.bfloat16)
    experts.apply(
        empty_out,
        torch.empty((0, hidden_dim // 2), dtype=torch.uint8),
        w1,
        w2,
        torch.empty((0, topk), dtype=torch.float32),
        torch.empty((0, topk), dtype=torch.int32),
        MoEActivation.SILU,
        e_local,
        None,
        torch.empty((0, hidden_dim // 16), dtype=torch.uint8),
        None,
        torch.empty((0,), dtype=torch.bfloat16),
        torch.empty((0,), dtype=torch.bfloat16),
        None,
        False,
        accumulate_output=True,
    )


@pytest.mark.cpu_test
def test_modular_kernel_rejects_ws13_overlap_on_accumulate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`FusedMoEKernelModularImpl._fused_experts` must raise if caller `output`
    overlaps `workspace13` or `workspace2` when `accumulate_output=True`."""
    moe_config = _make_moe_config(hidden_dim=128, inter_dim=64, device="cpu")
    qcfg = _make_nvfp4_quant_config()
    experts = _DummyAccumExperts(moe_config, qcfg, can_accumulate=True)
    kernel = mk.FusedMoEKernel(MoEPrepareAndFinalizeNoDPEPModular(), experts)
    impl = kernel.impl
    assert isinstance(impl, mk.FusedMoEKernelModularImpl)

    m = 4
    shared_buf = torch.ones((m, 128), dtype=torch.bfloat16)
    ws2 = torch.zeros((m * 128,), dtype=torch.bfloat16)
    monkeypatch.setattr(
        impl,
        "_allocate_buffers",
        lambda *_a, **_kw: (shared_buf.reshape(-1), ws2, shared_buf, False),
    )

    with pytest.raises(ValueError, match="disjoint from workspace13 and workspace2"):
        impl._fused_experts(
            in_dtype=torch.bfloat16,
            a1q=torch.zeros((m, 64), dtype=torch.uint8),
            a1q_scale=torch.zeros((m, 8), dtype=torch.uint8),
            w1=torch.zeros((4, 128, 64), dtype=torch.uint8),
            w2=torch.zeros((4, 128, 32), dtype=torch.uint8),
            topk_weights=torch.full((m, 2), 0.5, dtype=torch.float32),
            topk_ids=torch.zeros((m, 2), dtype=torch.int32),
            activation=MoEActivation.SILU,
            global_num_experts=4,
            local_num_experts=4,
            expert_map=None,
            apply_router_weight_on_input=False,
            expert_tokens_meta=None,
            output_alias=shared_buf,
            accumulate_output=True,
        )


@pytest.mark.cpu_test
@pytest.mark.parametrize("use_prequant", [False, True])
@pytest.mark.parametrize("num_tokens", [0, 7])
def test_moe_runner_in_place_shared_accumulation_equivalence(
    use_prequant: bool,
    num_tokens: int,
) -> None:
    """In-place accumulation into `shared_output` matches separate
    `shared_output + fused_output` bit-for-bit across BF16 and pre-quantized
    inputs, preserving `shared_output`'s buffer identity and non-aliasing."""
    vllm_config = _make_cpu_vllm_config()
    hidden_dim = 128
    with set_current_vllm_config(vllm_config):
        runner_fused, experts_fused, shared_fused = _make_stub_runner(
            layer_name="layer.0.fused", hidden_dim=hidden_dim, can_accumulate=True
        )
        runner_ref, experts_ref, _ = _make_stub_runner(
            layer_name="layer.0.ref", hidden_dim=hidden_dim, can_accumulate=False
        )
        vllm_config.compilation_config.static_forward_context = {
            runner_fused.layer_name: runner_fused,
            runner_ref.layer_name: runner_ref,
        }

        from vllm.forward_context import set_forward_context

        x_bf16 = torch.randn((num_tokens, hidden_dim), dtype=torch.bfloat16)
        router_logits = torch.randn((num_tokens, 4), dtype=torch.float32)
        if use_prequant:
            routed_in: torch.Tensor | QuantizedActivation = QuantizedActivation(
                data=torch.zeros((num_tokens, hidden_dim // 2), dtype=torch.uint8),
                scale=torch.zeros((num_tokens, hidden_dim // 16), dtype=torch.uint8),
                orig_dtype=torch.bfloat16,
                orig_shape=torch.Size((num_tokens, hidden_dim)),
                quant_key=kNvfp4Dynamic,
            )
            shared_in: torch.Tensor | QuantizedActivation | None = QuantizedActivation(
                data=torch.ones((num_tokens, hidden_dim), dtype=torch.float8_e4m3fn),
                scale=torch.ones((num_tokens, hidden_dim // 32), dtype=torch.uint8),
                orig_dtype=torch.bfloat16,
                orig_shape=torch.Size((num_tokens, hidden_dim)),
                quant_key=kMxfp8Dynamic,
            )
        else:
            routed_in = x_bf16
            shared_in = None

        with set_forward_context(None, vllm_config):
            out_fused = runner_fused(
                routed_in, router_logits, shared_experts_input=shared_in
            )
            out_ref = runner_ref(
                routed_in, router_logits, shared_experts_input=shared_in
            )

    assert torch.equal(out_fused, out_ref)
    assert shared_fused is not None
    assert out_fused.data_ptr() == shared_fused.last_output_ptr
    if num_tokens > 0:
        assert len(experts_fused.apply_calls) == 1
        assert experts_fused.apply_calls[0]["accumulate_output"] is True
        assert experts_fused.apply_calls[0]["ws13_overlaps_output"] is False
        assert (
            experts_fused.apply_calls[0]["output_ptr"] == shared_fused.last_output_ptr
        )
        assert experts_ref.apply_calls[0]["accumulate_output"] is False


@pytest.mark.cpu_test
def test_moe_runner_accumulation_gating_safety() -> None:
    """Verify `routed_scaling_factor != 1`, `routed_output_transform`,
    pre-reduced output, LoRA, PCP, and `ZeroExpertRouter` all gate cleanly."""
    vllm_config = _make_cpu_vllm_config()
    hidden_dim = 128
    m = 5
    with set_current_vllm_config(vllm_config):
        # 1) routed_scaling_factor != 1.0 must NOT accumulate into shared_output
        #    so the scale multiplies only the routed contribution.
        runner_scaled, experts_scaled, _ = _make_stub_runner(
            layer_name="layer.scaled",
            hidden_dim=hidden_dim,
            can_accumulate=True,
            routed_scaling_factor=2.5,
        )
        runner_scaled_ref, _, _ = _make_stub_runner(
            layer_name="layer.scaled_ref",
            hidden_dim=hidden_dim,
            can_accumulate=False,
            routed_scaling_factor=2.5,
        )
        assert not runner_scaled.supports_accumulate_into_shared_output()
        assert not runner_scaled.supports_padded_output_rows()

        # 2) routed_output_transform present -> disabled.
        class _ScaleTransform(torch.nn.Module):
            reduce_commutative = True

            def forward(self, t: torch.Tensor) -> torch.Tensor:
                return t * 0.5

        runner_xform, _, _ = _make_stub_runner(
            layer_name="layer.xform",
            hidden_dim=hidden_dim,
            can_accumulate=True,
            routed_output_transform=_ScaleTransform(),
        )
        assert not runner_xform.supports_accumulate_into_shared_output()

        # 3) pre-reduced fused output -> disabled.
        runner_red, _, _ = _make_stub_runner(
            layer_name="layer.red",
            hidden_dim=hidden_dim,
            can_accumulate=True,
            output_is_reduced=True,
        )
        assert not runner_red.supports_accumulate_into_shared_output()

        # 4) LoRA enabled -> disabled.
        runner_lora, _, _ = _make_stub_runner(
            layer_name="layer.lora",
            hidden_dim=hidden_dim,
            can_accumulate=True,
            is_lora_enabled=True,
        )
        assert not runner_lora.supports_accumulate_into_shared_output()

        # 5) PCP > 1 -> disabled.
        runner_pcp, _, _ = _make_stub_runner(
            layer_name="layer.pcp",
            hidden_dim=hidden_dim,
            can_accumulate=True,
            pcp_size=2,
        )
        assert not runner_pcp.supports_accumulate_into_shared_output()

        # 6) ZeroExpertRouter -> unpadded accumulation works; padded rows disabled.
        zero_bias = torch.full((m, hidden_dim), 1.25, dtype=torch.bfloat16)

        class _FakeZeroRouter(ZeroExpertRouter):
            def __init__(self) -> None:
                self.top_k = 2
                self.eplb_state = None
                self._routing_replay_out = None
                self._zero_expert_output = None

            def select_experts(
                self,
                hidden_states: torch.Tensor,
                router_logits: torch.Tensor,
                topk_indices_dtype: torch.dtype | None = None,
                *,
                input_ids: torch.Tensor | None = None,
                skip_eplb: bool = False,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                del router_logits, input_ids, skip_eplb
                self._zero_expert_output = zero_bias.clone()
                return (
                    torch.full((hidden_states.shape[0], 2), 0.25, dtype=torch.float32),
                    torch.zeros(
                        (hidden_states.shape[0], 2),
                        dtype=topk_indices_dtype or torch.int32,
                    ),
                )

        runner_zero, experts_zero, _ = _make_stub_runner(
            layer_name="layer.zero",
            hidden_dim=hidden_dim,
            can_accumulate=True,
            router=_FakeZeroRouter(),
        )
        runner_zero_ref, _, _ = _make_stub_runner(
            layer_name="layer.zero_ref",
            hidden_dim=hidden_dim,
            can_accumulate=False,
            router=_FakeZeroRouter(),
        )
        assert runner_zero.supports_accumulate_into_shared_output()
        assert not runner_zero.supports_padded_output_rows()

        vllm_config.compilation_config.static_forward_context = {
            runner_scaled.layer_name: runner_scaled,
            runner_scaled_ref.layer_name: runner_scaled_ref,
            runner_zero.layer_name: runner_zero,
            runner_zero_ref.layer_name: runner_zero_ref,
        }

        from vllm.forward_context import set_forward_context

        x = torch.randn((m, hidden_dim), dtype=torch.bfloat16)
        logits = torch.randn((m, 4), dtype=torch.float32)
        with set_forward_context(None, vllm_config):
            out_scaled = runner_scaled(x, logits)
            out_scaled_ref = runner_scaled_ref(x, logits)
            out_zero = runner_zero(x, logits)
            out_zero_ref = runner_zero_ref(x, logits)

    assert torch.equal(out_scaled, out_scaled_ref)
    assert experts_scaled.apply_calls[0]["accumulate_output"] is False
    assert torch.equal(out_zero, out_zero_ref)
    assert experts_zero.apply_calls[0]["accumulate_output"] is True


@pytest.mark.cpu_test
@pytest.mark.parametrize("num_tokens", [19, 16])
@pytest.mark.parametrize("with_shared", [True, False])
def test_moe_runner_tp_padded_output_skips_f_pad_in_sp_reduce_scatter(
    monkeypatch: pytest.MonkeyPatch,
    num_tokens: int,
    with_shared: bool,
) -> None:
    """`MoERunner.forward(..., output_row_multiple=tp_size)` returns a
    zero-padded `[round_up(M, tp_size), H]` buffer (both with and without
    shared experts), allowing `sp_reduce_scatter` to skip `F.pad` completely."""
    tp_size = 8
    hidden_dim = 128
    padded_m = round_up(num_tokens, tp_size)
    vllm_config = _make_cpu_vllm_config()

    with set_current_vllm_config(vllm_config):
        runner_pad, experts_pad, shared_pad = _make_stub_runner(
            layer_name="layer.pad",
            hidden_dim=hidden_dim,
            can_accumulate=True,
            with_shared=with_shared,
            fill_tail_garbage=True,
        )
        runner_ref, _, _ = _make_stub_runner(
            layer_name="layer.ref",
            hidden_dim=hidden_dim,
            can_accumulate=False,
            with_shared=with_shared,
            fill_tail_garbage=True,
        )
        vllm_config.compilation_config.static_forward_context = {
            runner_pad.layer_name: runner_pad,
            runner_ref.layer_name: runner_ref,
        }

        from vllm.forward_context import set_forward_context

        x_full = torch.randn((padded_m, hidden_dim), dtype=torch.bfloat16)
        x_real = x_full[:num_tokens].contiguous()
        logits = torch.randn((num_tokens, 4), dtype=torch.float32)

        with set_forward_context(None, vllm_config):
            out_pad = runner_pad(
                x_real,
                logits,
                shared_experts_input=x_full if with_shared else None,
                output_row_multiple=tp_size,
            )
            out_ref = runner_ref(x_real, logits)

    assert out_pad.shape == (padded_m, hidden_dim)
    assert torch.equal(out_pad[:num_tokens], out_ref)
    if padded_m > num_tokens:
        assert torch.count_nonzero(out_pad[num_tokens:]) == 0

    assert experts_pad.apply_calls[0]["output_shape"] == (num_tokens, hidden_dim)
    assert experts_pad.apply_calls[0]["accumulate_output"] is with_shared
    if with_shared:
        assert shared_pad is not None
        assert out_pad.data_ptr() == shared_pad.last_output_ptr
        assert experts_pad.apply_calls[0]["output_ptr"] == shared_pad.last_output_ptr

    # Poison `F.pad` and verify `sp_reduce_scatter(out_pad)` never calls it.
    rs_seen: list[torch.Tensor] = []

    def _fake_rs(t: torch.Tensor) -> torch.Tensor:
        rs_seen.append(t)
        return t[: t.shape[0] // tp_size]

    monkeypatch.setattr(sp_ops, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(sp_ops, "_reduce_scatter", _fake_rs)
    monkeypatch.setattr(
        F,
        "pad",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("sp_reduce_scatter must skip F.pad for TP-aligned MoE out")
        ),
    )
    sharded = sp_ops.sp_reduce_scatter(out_pad)
    assert rs_seen == [out_pad]
    assert sharded.shape == (padded_m // tp_size, hidden_dim)


@pytest.mark.cpu_test
def test_moe_runner_aux_stream_overlap_fallback_with_padded_shared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If shared experts run overlapped on aux stream with padded rows,
    `_maybe_combine` waits cleanly, adds into `shared_output[:m]`, and zeroes
    trailing rows without shape mismatch."""
    tp_size = 8
    num_tokens = 19
    padded_m = round_up(num_tokens, tp_size)
    hidden_dim = 128
    vllm_config = _make_cpu_vllm_config()

    with set_current_vllm_config(vllm_config):
        runner, experts, shared_mlp = _make_stub_runner(
            layer_name="layer.overlap",
            hidden_dim=hidden_dim,
            can_accumulate=True,
            with_shared=True,
            fill_tail_garbage=True,
        )
        runner_ref, _, _ = _make_stub_runner(
            layer_name="layer.overlap_ref",
            hidden_dim=hidden_dim,
            can_accumulate=False,
            with_shared=True,
            fill_tail_garbage=True,
        )
        shared_runner = runner.shared_experts
        assert shared_runner is not None and shared_mlp is not None

        waited: list[bool] = []

        def _fake_maybe_forward_async(inp):
            # Simulate aux-stream launch populating `_output[0]`.
            shared_runner._output[0] = shared_mlp(inp)
            return True

        monkeypatch.setattr(
            shared_runner, "maybe_forward_async", _fake_maybe_forward_async
        )
        monkeypatch.setattr(shared_runner, "wait", lambda: waited.append(True))
        monkeypatch.setattr(shared_runner, "forward", lambda *_a, **_kw: None)

        x_full = torch.randn((padded_m, hidden_dim), dtype=torch.bfloat16)
        x_real = x_full[:num_tokens].contiguous()
        logits = torch.randn((num_tokens, 4), dtype=torch.float32)

        from vllm.forward_context import set_forward_context

        with set_forward_context(None, vllm_config):
            out = runner(
                x_real,
                logits,
                shared_experts_input=x_full,
                output_row_multiple=tp_size,
            )
            out_ref = runner_ref(x_real, logits)

    assert waited == [True]
    assert experts.apply_calls[0]["accumulate_output"] is False
    assert out.shape == (padded_m, hidden_dim)
    assert torch.equal(out[:num_tokens], out_ref)
    assert torch.count_nonzero(out[num_tokens:]) == 0


@pytest.mark.cpu_test
@pytest.mark.parametrize("num_tokens", [19, 16])
@pytest.mark.parametrize("with_shared", [True, False])
def test_dsv41_forward_token_parallel_nvfp4_padded_skips_f_pad(
    monkeypatch: pytest.MonkeyPatch,
    num_tokens: int,
    with_shared: bool,
) -> None:
    """`DeepseekV4MoE.forward_token_parallel(..., output_row_multiple=tp_size)`
    unpacks padded NVFP4 rows for shared experts while routing only `num_tokens`
    rows, producing a TP-aligned zero-padded output that skips `F.pad` in
    `sp_reduce_scatter`."""
    from vllm.models.deepseek_v41.nvidia import model as dsv41_model

    tp_size = 8
    hidden_dim = 128
    top_k = 2
    padded_m = round_up(num_tokens, tp_size)
    local_m = padded_m // tp_size
    vllm_config = _make_cpu_vllm_config()

    with set_current_vllm_config(vllm_config):
        runner, experts, shared_mlp = _make_stub_runner(
            layer_name="layer.tp.nvfp4",
            hidden_dim=hidden_dim,
            topk=top_k,
            can_accumulate=True,
            with_shared=with_shared,
            fill_tail_garbage=True,
        )
        runner_ref, _, _ = _make_stub_runner(
            layer_name="layer.tp.ref",
            hidden_dim=hidden_dim,
            topk=top_k,
            can_accumulate=False,
            with_shared=with_shared,
            fill_tail_garbage=True,
        )

        class _Front:
            def __init__(self) -> None:
                self._given: tuple[torch.Tensor, torch.Tensor] | None = None

            def takes_given(self, _experts) -> bool:
                return True

            @contextmanager
            def given(self, w: torch.Tensor, ids: torch.Tensor):
                self._given = (w, ids)
                try:
                    yield
                finally:
                    self._given = None

            def __call__(self, _runner, _rows, _logits, _input_ids):
                return self._given

        front = _Front()
        runner.routing_front = front

        moe = object.__new__(dsv41_model.DeepseekV4MoE)
        torch.nn.Module.__init__(moe)
        moe.gate_outside_runner = True
        moe.routing_front = front
        moe.shared_experts = shared_mlp
        moe.experts = runner
        moe.gate = lambda t: (torch.zeros((t.shape[0], 4), dtype=torch.float32), None)
        moe.use_native_mega_moe = False
        moe.takes_mxfp8_rows = False
        moe.takes_nvfp4_rows = True
        moe.takes_nvfp4_token_rows = False
        moe._nvfp4_shared_mxfp8 = True
        moe.defers_finalize = lambda _n: False  # type: ignore[method-assign]

        # Simulate TP all-gather returning `padded_m` rows (tp_size copies).
        monkeypatch.setattr(
            dsv41_model, "nvfp4_gathers_on_ring", lambda _x, _k, **_kw: True
        )
        monkeypatch.setattr(
            dsv41_model, "sp_all_gather", lambda t: t.repeat(tp_size, 1).contiguous()
        )
        monkeypatch.setattr(dsv41_model.envs, "VLLM_MOE_SKIP_PADDING", False)

        x_local = torch.randn((local_m, hidden_dim), dtype=torch.bfloat16)
        from vllm.forward_context import set_forward_context

        with set_forward_context(None, vllm_config):
            out = moe.forward_token_parallel(
                x_local, num_tokens, input_ids=None, output_row_multiple=tp_size
            )
            # Compute unpadded reference via `runner_ref` on the same unpacked rows.
            runner_ref.routing_front = front
            moe_ref = object.__new__(dsv41_model.DeepseekV4MoE)
            torch.nn.Module.__init__(moe_ref)
            moe_ref.gate_outside_runner = True
            moe_ref.routing_front = front
            moe_ref.shared_experts = (
                runner_ref.shared_experts._layer
                if runner_ref.shared_experts is not None
                else None
            )
            moe_ref.experts = runner_ref
            moe_ref.gate = moe.gate
            moe_ref.use_native_mega_moe = False
            moe_ref.takes_mxfp8_rows = False
            moe_ref.takes_nvfp4_rows = True
            moe_ref.takes_nvfp4_token_rows = False
            moe_ref._nvfp4_shared_mxfp8 = True
            moe_ref.defers_finalize = lambda _n: False  # type: ignore[method-assign]
            out_ref = moe_ref.forward_token_parallel(
                x_local, num_tokens, input_ids=None, output_row_multiple=1
            )

    assert isinstance(out, torch.Tensor) and isinstance(out_ref, torch.Tensor)
    assert out.shape == (padded_m, hidden_dim)
    assert out_ref.shape == (num_tokens, hidden_dim)
    assert torch.equal(out[:num_tokens], out_ref)
    if padded_m > num_tokens:
        assert torch.count_nonzero(out[num_tokens:]) == 0
    # Routed experts always processed only the `num_tokens` real rows.
    assert experts.apply_calls[0]["output_shape"] == (num_tokens, hidden_dim)
    if with_shared:
        assert shared_mlp is not None
        assert shared_mlp.last_input_rows == padded_m
        assert out.data_ptr() == shared_mlp.last_output_ptr

    # Verify `sp_reduce_scatter(out)` skips `F.pad`.
    monkeypatch.setattr(sp_ops, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(sp_ops, "_reduce_scatter", lambda t: t[: t.shape[0] // tp_size])
    monkeypatch.setattr(
        F,
        "pad",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("sp_reduce_scatter must skip F.pad for TP-aligned MoE out")
        ),
    )
    sharded = sp_ops.sp_reduce_scatter(out)
    assert sharded.shape == (local_m, hidden_dim)


@pytest.mark.cpu_test
@pytest.mark.parametrize("with_shared", [True, False])
def test_dsv41_forward_token_parallel_bf16_fallback_padded_skips_f_pad(
    monkeypatch: pytest.MonkeyPatch,
    with_shared: bool,
) -> None:
    """When `gather_mode is None` (plain BF16 all-gather), `forward_token_parallel`
    still emits a zero-padded `[round_up(M, tp_size), H]` tensor so
    `sp_reduce_scatter` skips `F.pad`."""
    from vllm.models.deepseek_v41.nvidia import model as dsv41_model

    tp_size = 8
    num_tokens = 19
    hidden_dim = 128
    padded_m = round_up(num_tokens, tp_size)
    local_m = padded_m // tp_size
    vllm_config = _make_cpu_vllm_config()

    with set_current_vllm_config(vllm_config):
        runner, experts, shared_mlp = _make_stub_runner(
            layer_name="layer.tp.bf16",
            hidden_dim=hidden_dim,
            can_accumulate=True,
            with_shared=with_shared,
            fill_tail_garbage=True,
        )
        runner_ref, _, _ = _make_stub_runner(
            layer_name="layer.tp.bf16.ref",
            hidden_dim=hidden_dim,
            can_accumulate=False,
            with_shared=with_shared,
            fill_tail_garbage=True,
        )

        moe = object.__new__(dsv41_model.DeepseekV4MoE)
        torch.nn.Module.__init__(moe)
        moe.gate_outside_runner = True
        moe.routing_front = None
        moe.shared_experts = shared_mlp
        moe.experts = runner
        moe.gate = lambda t: (torch.zeros((t.shape[0], 4), dtype=torch.float32), None)
        moe.use_native_mega_moe = False
        moe.takes_mxfp8_rows = False
        moe.takes_nvfp4_rows = False
        moe.takes_nvfp4_token_rows = False
        moe._nvfp4_shared_mxfp8 = False
        moe.defers_finalize = lambda _n: False  # type: ignore[method-assign]

        monkeypatch.setattr(
            dsv41_model, "sp_all_gather", lambda t: t.repeat(tp_size, 1).contiguous()
        )

        x_local = torch.randn((local_m, hidden_dim), dtype=torch.bfloat16)
        from vllm.forward_context import set_forward_context

        vllm_config.compilation_config.static_forward_context = {
            runner.layer_name: runner,
            runner_ref.layer_name: runner_ref,
        }
        with set_forward_context(None, vllm_config):
            out = moe.forward_token_parallel(
                x_local, num_tokens, input_ids=None, output_row_multiple=tp_size
            )
            full_bf16 = x_local.repeat(tp_size, 1)[:num_tokens].contiguous()
            out_ref = runner_ref(
                full_bf16, torch.zeros((num_tokens, 4), dtype=torch.float32)
            )

    assert isinstance(out, torch.Tensor)
    assert out.shape == (padded_m, hidden_dim)
    assert torch.equal(out[:num_tokens], out_ref)
    assert torch.count_nonzero(out[num_tokens:]) == 0
    assert experts.apply_calls[0]["output_shape"] == (num_tokens, hidden_dim)

    monkeypatch.setattr(sp_ops, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(sp_ops, "_reduce_scatter", lambda t: t[: t.shape[0] // tp_size])
    monkeypatch.setattr(
        F,
        "pad",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("sp_reduce_scatter must skip F.pad for TP-aligned MoE out")
        ),
    )
    assert sp_ops.sp_reduce_scatter(out).shape == (local_m, hidden_dim)


@_requires_sm12x_moe
@pytest.mark.parametrize("num_tokens", [8, 256])
def test_sm12x_gpu_accumulate_into_shared_output_numerical_equivalence(
    num_tokens: int,
) -> None:
    """On SM120 GPU, `FlashInferCuteDSLSm12xExperts` with `accumulate_output=True`
    into a pre-filled BF16 `shared_output` matches `shared_output + routed`
    across both decode (`gather=True`) and prefill (`gather=False`) regimes."""
    from flashinfer import fp4_quantize

    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
        NvFp4MoeBackend,
        convert_to_nvfp4_moe_kernel_format,
        make_nvfp4_moe_kernel,
        make_nvfp4_moe_quant_config,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager("cuda")
    torch.manual_seed(42 + num_tokens)
    device = torch.device("cuda")
    hidden_dim, inter_dim, num_experts, topk = 512, 256, 8, 2

    def _quant_w(w: torch.Tensor):
        e, n, k = w.shape
        w_q = torch.empty((e, n, k // 2), dtype=torch.uint8, device=device)
        w_sf = torch.empty((e, n, k // 16), dtype=torch.float8_e4m3fn, device=device)
        w_s2 = torch.empty((e,), dtype=torch.float32, device=device)
        for i in range(e):
            amax = w[i].abs().max().float().clamp(min=1e-6)
            gs = (448.0 * 6.0) / amax
            q, sf = fp4_quantize(w[i], gs.reshape(1), is_sf_swizzled_layout=False)
            w_q[i] = q
            w_sf[i] = sf.view(torch.float8_e4m3fn).reshape(n, k // 16)
            w_s2[i] = 1.0 / gs
        return w_q, w_sf, w_s2

    w13_bf16 = (
        torch.randn(
            (num_experts, 2 * inter_dim, hidden_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        * 0.1
    )
    w2_bf16 = (
        torch.randn(
            (num_experts, hidden_dim, inter_dim), dtype=torch.bfloat16, device=device
        )
        * 0.1
    )
    w13_q, w13_sf, w13_s2 = _quant_w(w13_bf16)
    w2_q, w2_sf, w2_s2 = _quant_w(w2_bf16)

    x_bf16 = torch.randn((num_tokens, hidden_dim), dtype=torch.bfloat16, device=device)
    a1_gs = ((448.0 * 6.0) / x_bf16.abs().max().float().clamp(min=1e-6)).reshape(1)
    a2_gs = torch.ones((1,), dtype=torch.float32, device=device)

    moe_config = _make_moe_config(
        hidden_dim=hidden_dim,
        inter_dim=inter_dim,
        num_experts=num_experts,
        topk=topk,
        device="cuda",
    )
    layer = torch.nn.Module()
    layer.activation = moe_config.activation  # type: ignore[assignment]
    layer.moe_config = moe_config  # type: ignore[assignment]
    w13_k, w13_sf_k, w13_s2_k, a13_s_k, w2_k, w2_sf_k, w2_s2_k, a2_s_k = (
        convert_to_nvfp4_moe_kernel_format(
            nvfp4_backend=NvFp4MoeBackend.FLASHINFER_CUTEDSL,
            layer=layer,
            w13=w13_q.clone(),
            w13_scale=w13_sf.clone(),
            w13_scale_2=w13_s2.clone(),
            a13_scale=(1.0 / a1_gs).expand(num_experts).clone(),
            w2=w2_q.clone(),
            w2_scale=w2_sf.clone(),
            w2_scale_2=w2_s2.clone(),
            a2_scale=(1.0 / a2_gs).expand(num_experts).clone(),
            is_act_and_mul=moe_config.is_act_and_mul,
        )
    )
    qcfg = make_nvfp4_moe_quant_config(
        backend=NvFp4MoeBackend.FLASHINFER_CUTEDSL,
        w13_scale=w13_sf_k,
        w2_scale=w2_sf_k,
        w13_scale_2=w13_s2_k,
        w2_scale_2=w2_s2_k,
        a13_scale=a13_s_k,
        a2_scale=a2_s_k,
        swiglu_limit=moe_config.swiglu_limit,
    )
    kernel = make_nvfp4_moe_kernel(
        qcfg,
        moe_config,
        FlashInferCuteDSLSm12xExperts,
        NvFp4MoeBackend.FLASHINFER_CUTEDSL,
    )
    assert kernel.supports_accumulate_into_output()

    x_q, x_sf = fp4_quantize(x_bf16, a1_gs, is_sf_swizzled_layout=False)
    x_pack = QuantizedActivation(
        x_q,
        x_sf.view(torch.float8_e4m3fn).reshape(num_tokens, hidden_dim // 16),
        torch.bfloat16,
        torch.Size((num_tokens, hidden_dim)),
        kNvfp4Dynamic,
    )
    topk_weights = torch.softmax(
        torch.randn((num_tokens, topk), device=device), dim=-1
    ).float()
    topk_ids = torch.randint(
        0, num_experts, (num_tokens, topk), dtype=torch.int32, device=device
    )

    shared_base = (
        torch.randn((num_tokens, hidden_dim), dtype=torch.bfloat16, device=device) * 0.5
    )
    accum_buf = shared_base.clone()

    routed_only = kernel.apply(
        x_pack,
        w13_k,
        w2_k,
        topk_weights,
        topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=num_experts,
        expert_map=None,
        apply_router_weight_on_input=False,
    )
    accum_out = kernel.apply(
        x_pack,
        w13_k,
        w2_k,
        topk_weights,
        topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=num_experts,
        expert_map=None,
        apply_router_weight_on_input=False,
        output=accum_buf,
        accumulate_output=True,
    )
    assert isinstance(routed_only, torch.Tensor) and isinstance(accum_out, torch.Tensor)
    assert accum_out.data_ptr() == accum_buf.data_ptr()
    # Hardware BF16 atomic reduction differs from a final BF16 add by at most 1-2 ULPs.
    torch.testing.assert_close(
        accum_out, shared_base + routed_only, atol=2e-2, rtol=2e-2
    )
