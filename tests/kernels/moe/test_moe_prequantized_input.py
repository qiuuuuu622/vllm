# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A caller's pre-quantized MoE input through the modular kernel (CPU)."""

import pytest
import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
    MoEPrepareAndFinalizeNoDPEPModular,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.passthrough import (
    PassThroughPrepareAndFinalize,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kMxfp8Dynamic,
)

TOKENS, HIDDEN, TOP_K = 4, 64, 2


def _moe_config() -> FusedMoEConfig:
    parallel = FusedMoEParallelConfig(
        tp_size=1,
        pcp_size=1,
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
        num_experts=4,
        experts_per_token=TOP_K,
        hidden_dim=HIDDEN,
        intermediate_size=32,
        num_local_experts=4,
        num_logical_experts=4,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.DeepSeekV3,
        moe_parallel_config=parallel,
        in_dtype=torch.bfloat16,
        max_num_tokens=64,
        swiglu_limit=None,
    )


class _MxfpExperts(mk.FusedMoEExpertsModular):
    """Records the operands `apply` sees and writes ones."""

    def __init__(self, moe_config, quant_config):
        super().__init__(moe_config, quant_config)
        self.seen: tuple[torch.Tensor, torch.Tensor | None] | None = None

    def input_quant_key(self):
        return kMxfp8Dynamic

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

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
    def _supports_quant_scheme(w, a) -> bool:
        return True

    @staticmethod
    def _supports_activation(act) -> bool:
        return True

    @staticmethod
    def _supports_parallel_config(cfg) -> bool:
        return True

    def workspace_shapes(self, M, N, K, *args, **kwargs):
        return (0,), (0,), (M, K)

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
            TopKWeightAndReduceNoOP,
        )

        return TopKWeightAndReduceNoOP()

    def apply(
        self,
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation,
        global_num_experts,
        expert_map,
        a1q_scale,
        a2_scale,
        workspace13,
        workspace2,
        expert_tokens_meta,
        apply_router_weight_on_input,
    ):
        self.seen = (hidden_states, a1q_scale)
        output.fill_(1)


def _rows() -> QuantizedActivation:
    codes = torch.randn(TOKENS, HIDDEN).to(torch.float8_e4m3fn)
    scales = torch.randint(100, 140, (TOKENS, HIDDEN // 32), dtype=torch.uint8)
    return QuantizedActivation(
        codes, scales, torch.bfloat16, codes.shape, kMxfp8Dynamic
    )


def _apply(kernel: mk.FusedMoEKernel, x: torch.Tensor | QuantizedActivation):
    return kernel.apply(
        hidden_states=x,
        w1=torch.zeros(4, 64, HIDDEN, dtype=torch.bfloat16),
        w2=torch.zeros(4, HIDDEN, 32, dtype=torch.bfloat16),
        topk_weights=torch.ones(TOKENS, TOP_K),
        topk_ids=torch.zeros(TOKENS, TOP_K, dtype=torch.int32),
        activation=MoEActivation.SILU,
        global_num_experts=4,
        expert_map=None,
        apply_router_weight_on_input=False,
    )


def test_experts_take_the_callers_codes_and_scales():
    experts = _MxfpExperts(_moe_config(), mk.FusedMoEQuantConfig.make())
    kernel = mk.FusedMoEKernel(MoEPrepareAndFinalizeNoDPEPModular(), experts)
    assert kernel.input_quant_key() == kMxfp8Dynamic

    rows = _rows()
    out = _apply(kernel, rows)

    assert experts.seen is not None
    codes, scales = experts.seen
    assert codes is rows.data and scales is rows.scale
    # The output takes the dtype the rows were quantized from.
    assert out.dtype == torch.bfloat16 and out.shape == (TOKENS, HIDDEN)
    assert bool((out == 1).all())


def test_prepare_without_passthrough_takes_no_quantized_input():
    experts = _MxfpExperts(_moe_config(), mk.FusedMoEQuantConfig.make())
    kernel = mk.FusedMoEKernel(PassThroughPrepareAndFinalize(), experts)
    assert kernel.input_quant_key() is None
    with pytest.raises(AssertionError):
        _apply(kernel, _rows())


def test_quantized_input_of_another_key_is_refused():
    experts = _MxfpExperts(_moe_config(), mk.FusedMoEQuantConfig.make())
    kernel = mk.FusedMoEKernel(MoEPrepareAndFinalizeNoDPEPModular(), experts)
    rows = _rows()
    rows.quant_key = kFp8Dynamic128Sym
    with pytest.raises(AssertionError):
        _apply(kernel, rows)
