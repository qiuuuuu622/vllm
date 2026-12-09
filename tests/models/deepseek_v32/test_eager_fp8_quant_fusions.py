# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dispatch and contract tests for DeepSeek eager FP8 activation fusions."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import vllm.model_executor.layers.fusion.fused_act_quant as faq_mod
import vllm.model_executor.models.deepseek_v2 as ds2_mod
from vllm.config import (
    DeviceConfig,
    VllmConfig,
    get_current_vllm_config,
    set_current_vllm_config,
)
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutedScaleMode,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEKernelModularImpl,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts
from vllm.model_executor.layers.fusion.quant_activation import (
    FP8_E4M3_MIN_SCALE,
    QuantizedActivation,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
)


@pytest.fixture(autouse=True)
def _vllm_config_context():
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        yield


def _make_qa(x: torch.Tensor) -> QuantizedActivation:
    return QuantizedActivation(
        data=torch.zeros(x.shape, dtype=torch.float8_e4m3fn, device=x.device),
        scale=torch.full(
            (x.shape[0], 1), FP8_E4M3_MIN_SCALE, dtype=torch.float32, device=x.device
        ),
        orig_dtype=x.dtype,
        orig_shape=x.shape,
        quant_key=kFp8DynamicTokenSym,
    )


class _DummyLinear(torch.nn.Module):
    def __init__(
        self,
        out_dim: int,
        *,
        fp8: bool = True,
        requires_unquantized: bool = False,
        input_is_parallel: bool = True,
    ) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.requires_unquantized_input = requires_unquantized
        self.input_is_parallel = input_is_parallel
        if fp8:
            self._input_quant_key = kFp8DynamicTokenSym
        self.seen: list[torch.Tensor | QuantizedActivation] = []

    def forward(self, x: torch.Tensor | QuantizedActivation):
        self.seen.append(x)
        if isinstance(x, QuantizedActivation):
            rows, dtype, dev = x.orig_shape[0], x.orig_dtype, x.data.device
        else:
            rows, dtype, dev = x.shape[0], x.dtype, x.device
        return torch.ones((rows, self.out_dim), dtype=dtype, device=dev), None


def test_deepseek_v2_mlp_explicit_quant_activation_and_act_quant(monkeypatch):
    """DeepseekV2MLP takes QuantizedActivation directly and delegates act+quant."""
    assert not hasattr(ds2_mod.DeepseekV2MLP, "set_prequant")
    assert not hasattr(ds2_mod.DeepseekV2MLP, "clear_prequant")

    mlp = object.__new__(ds2_mod.DeepseekV2MLP)
    torch.nn.Module.__init__(mlp)
    mlp.gate_up_proj = _DummyLinear(16, fp8=True)
    mlp.down_proj = _DummyLinear(8, fp8=True)
    mlp.act_fn = SiluAndMul()

    act_calls: list[tuple[torch.nn.Module, torch.Tensor, torch.nn.Module]] = []

    def _fake_maybe(act_fn, x, linear):
        act_calls.append((act_fn, x, linear))
        return _make_qa(torch.empty((x.shape[0], x.shape[1] // 2), dtype=x.dtype))

    monkeypatch.setattr(ds2_mod, "maybe_fused_act_quant", _fake_maybe)

    x = torch.randn(4, 8, dtype=torch.bfloat16)
    qa = _make_qa(x)

    out_qa = mlp(qa)
    assert out_qa.shape == (4, 8)
    assert mlp.gate_up_proj.seen[-1] is qa
    assert isinstance(mlp.down_proj.seen[-1], QuantizedActivation)
    assert len(act_calls) == 1

    out_plain = mlp(x)
    assert out_plain.shape == (4, 8)
    assert mlp.gate_up_proj.seen[-1] is x
    assert len(act_calls) == 2


@pytest.mark.parametrize("mk_overlap", [False, True])
def test_moe_runner_explicit_shared_experts_quant_activation(mk_overlap):
    """QuantizedActivation flows explicitly through MoERunner -> SharedExperts
    (NO_OVERLAP and MK_INTERNAL_OVERLAPPED) -> DeepseekV2MLP."""
    shared_mlp = object.__new__(ds2_mod.DeepseekV2MLP)
    torch.nn.Module.__init__(shared_mlp)
    shared_mlp.gate_up_proj = _DummyLinear(32, fp8=True)
    shared_mlp.down_proj = _DummyLinear(16, fp8=True)
    shared_mlp.act_fn = SiluAndMul()

    parallel_cfg = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=1,
        dp_rank=0,
        ep_size=1,
        ep_rank=0,
        sp_size=1,
        use_ep=False,
        all2all_backend="naive",
        enable_eplb=False,
    )
    moe_cfg = FusedMoEConfig(
        num_experts=4,
        experts_per_token=2,
        hidden_dim=16,
        intermediate_size=16,
        intermediate_size_per_partition=16,
        num_local_experts=4,
        num_logical_experts=4,
        activation=MoEActivation.SILU,
        device="cpu",
        routing_method=RoutingMethodType.Renormalize,
        moe_parallel_config=parallel_cfg,
        in_dtype=torch.bfloat16,
        max_num_tokens=16,
        is_lora_enabled=False,
    )
    shared = SharedExperts(
        shared_mlp,
        moe_config=moe_cfg,
        enable_dbo=False,
        mk_can_overlap_shared_experts=lambda: mk_overlap,
    )

    mk_impl = object.__new__(FusedMoEKernelModularImpl)
    mk_impl.prepare_finalize = SimpleNamespace(
        supports_async=lambda: mk_overlap,
        supports_dbo=lambda: False,
        finalize=lambda *a, **kw: None,
        finalize_async=lambda *a, **kw: (None, lambda: None),
    )
    mk_impl.fused_experts = SimpleNamespace(
        finalize_weight_and_reduce_impl=lambda: None,
    )
    mk_impl.l2_prefetcher = None

    def _forward_modular(
        x,
        topk_weights,
        topk_ids,
        shared_experts=None,
        shared_experts_input=None,
        eplb_state=None,
    ):
        assert eplb_state is None
        out = torch.zeros_like(x)
        if mk_overlap:
            return mk_impl._finalize(
                out,
                out,
                x,
                topk_weights,
                topk_ids,
                False,
                shared_experts,
                shared_experts_input,
            )
        return out

    runner = object.__new__(MoERunner)
    torch.nn.Module.__init__(runner)
    runner.moe_config = moe_cfg
    runner.routed_input_transform = None
    runner.routed_output_transform = None
    runner.routed_scaling_factor = 1.0
    runner.routed_scale_mode = RoutedScaleMode.ROUTER
    runner.gate = None
    runner.shared_expert_gate = None
    runner.routing_front = None
    runner._shared_experts = shared
    runner.layer_name = "test.moe"
    runner._forward_entry = lambda *a, **kw: pytest.fail(
        "QuantizedActivation must bypass custom-op _forward_entry"
    )
    runner.router = SimpleNamespace(
        eplb_state=None,
        select_experts=lambda **kw: (
            torch.ones((kw["hidden_states"].shape[0], 2), dtype=torch.float32),
            torch.zeros((kw["hidden_states"].shape[0], 2), dtype=torch.int32),
        ),
    )
    runner.routed_experts = SimpleNamespace(
        _ensure_moe_quant_config_init=lambda: None,
        quant_method=SimpleNamespace(
            is_monolithic=False,
            supports_internal_mk=True,
            skip_forward_padding=True,
            has_unpadded_output=False,
            topk_indices_dtype=torch.int32,
            moe_kernel=None,
        ),
        forward_modular=_forward_modular,
    )

    x = torch.randn(4, 16, dtype=torch.bfloat16)
    qa = _make_qa(x)
    with set_forward_context(None, get_current_vllm_config()):
        out = runner(hidden_states=x, router_logits=x, shared_experts_input=qa)
    assert out.shape == (4, 16)
    assert shared_mlp.gate_up_proj.seen[-1] is qa


def test_fused_act_quant_support_guards(monkeypatch):
    """Support predicate checks LoRA, scale_ub, input_is_parallel, batch invariance."""
    act = SiluAndMul()
    x = torch.randn(4, 32, dtype=torch.bfloat16)
    linear = _DummyLinear(16, fp8=True)

    monkeypatch.setattr(faq_mod, "HAS_TRITON", True)
    monkeypatch.setattr(faq_mod, "consumer_quant_fp8_uses_cuda", lambda _: True)
    monkeypatch.setattr(faq_mod.envs, "VLLM_BATCH_INVARIANT", False)

    # CPU tensor is rejected by x.is_cuda.
    assert not faq_mod._silu_and_mul_fp8_dynamic_token_supported(act, x, linear)

    # LoRA hides key in maybe_fused_act_quant via requires_unquantized_input.
    lora_lin = _DummyLinear(16, fp8=True, requires_unquantized=True)
    res = faq_mod.maybe_fused_act_quant(act, x, lora_lin)
    assert isinstance(res, torch.Tensor)

    # input_is_parallel=False or input_scale_ub disables dynamic token fusion.
    linear_non_par = _DummyLinear(16, fp8=True, input_is_parallel=False)
    assert not faq_mod._silu_and_mul_fp8_dynamic_token_supported(act, x, linear_non_par)
    linear.input_scale_ub = torch.tensor([1.0])
    assert not faq_mod._silu_and_mul_fp8_dynamic_token_supported(act, x, linear)
