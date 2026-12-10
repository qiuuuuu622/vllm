# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for FlashInferCuteDSLSm12xExperts (SM12x pre-quantized NVFP4 MoE)."""

import types

import pytest
import torch
import torch.nn.functional as F

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_sm12x_moe import (
    FlashInferCuteDSLSm12xExperts,
)
from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe import (
    FlashInferExperts,
)
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
    NvFp4MoeBackend,
    convert_to_nvfp4_moe_kernel_format,
    make_nvfp4_moe_kernel,
    make_nvfp4_moe_quant_config,
    select_nvfp4_moe_backend,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kNvfp4Dynamic,
    kNvfp4DynamicToken,
    kNvfp4Static,
)
from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer_cutedsl_sm12x_moe_nvfp4
from vllm.v1.worker.workspace import init_workspace_manager

_requires_sm12x_moe = pytest.mark.skipif(
    not (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
        and has_flashinfer_cutedsl_sm12x_moe_nvfp4()
    ),
    reason="Requires SM120 CUDA GPU with FlashInfer SM12x CuTe-DSL NVFP4 MoE",
)


@pytest.fixture(scope="module")
def _init_workspace():
    init_workspace_manager("cuda")


def _make_moe_config(
    *,
    num_experts: int = 8,
    num_local_experts: int | None = None,
    topk: int = 2,
    hidden_dim: int = 512,
    inter_dim: int = 256,
    ep_size: int = 1,
    activation: MoEActivation = MoEActivation.SILU,
    in_dtype: torch.dtype = torch.bfloat16,
    moe_backend: str = "auto",
    swiglu_limit: float | None = None,
    swiglu_alpha: float | None = None,
    has_bias: bool = False,
    activation_situ_beta: float | None = None,
    all2all_backend: str = "allgather_reducescatter",
) -> FusedMoEConfig:
    local_e = num_experts // ep_size if num_local_experts is None else num_local_experts
    pconf = FusedMoEParallelConfig(
        tp_size=1,
        pcp_size=1,
        dp_size=ep_size,
        ep_size=ep_size,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=1,
        use_ep=ep_size > 1,
        all2all_backend=all2all_backend,
        enable_eplb=False,
    )
    return FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=topk,
        hidden_dim=hidden_dim,
        intermediate_size=inter_dim,
        num_local_experts=local_e,
        num_logical_experts=num_experts,
        activation=activation,
        device="cuda",
        routing_method=RoutingMethodType.TopK,
        moe_parallel_config=pconf,
        in_dtype=in_dtype,
        moe_backend=moe_backend,
        swiglu_limit=swiglu_limit,
        swiglu_alpha=swiglu_alpha,
        has_bias=has_bias,
        activation_situ_beta=activation_situ_beta,
    )


def _quantize_nvfp4_weights(w: torch.Tensor):
    from flashinfer import fp4_quantize

    e, n, k = w.shape
    w_q = torch.empty((e, n, k // 2), dtype=torch.uint8, device=w.device)
    w_sf = torch.empty((e, n, k // 16), dtype=torch.float8_e4m3fn, device=w.device)
    w_s2 = torch.empty((e,), dtype=torch.float32, device=w.device)
    for i in range(e):
        amax = w[i].abs().max().float().clamp(min=1e-6)
        gs = (448.0 * 6.0) / amax
        q, sf = fp4_quantize(w[i], gs.reshape(1), is_sf_swizzled_layout=False)
        w_q[i] = q
        w_sf[i] = sf.view(torch.float8_e4m3fn).reshape(n, k // 16)
        w_s2[i] = 1.0 / gs
    return w_q, w_sf, w_s2


def _fp32_moe_ref(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    activation: MoEActivation,
    expert_map: torch.Tensor | None = None,
    swiglu_limit: float | None = None,
    apply_router_weight_on_input: bool = False,
) -> torch.Tensor:
    m, h = x.shape
    out = torch.zeros((m, h), dtype=torch.float32, device=x.device)
    xf = x.float()
    ids = expert_map[topk_ids] if expert_map is not None else topk_ids
    for tok in range(m):
        for slot in range(topk_ids.shape[1]):
            e = int(ids[tok, slot].item())
            if e < 0:
                continue
            wt = float(topk_weights[tok, slot].item())
            inp = xf[tok] * wt if apply_router_weight_on_input else xf[tok]
            proj = inp @ w1[e].float().t()
            if activation == MoEActivation.RELU2_NO_MUL:
                act = F.relu(proj).square()
            else:
                gate, up = proj.chunk(2, dim=-1)
                if swiglu_limit is not None:
                    gate = gate.clamp(max=swiglu_limit)
                    up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
                act = F.silu(gate) * up
            y = act @ w2[e].float().t()
            out[tok] += y if apply_router_weight_on_input else y * wt
    return out


def _build_kernel(
    backend: NvFp4MoeBackend,
    experts_cls: type[mk.FusedMoEExperts],
    moe_config: FusedMoEConfig,
    w1_q: torch.Tensor,
    w1_sf: torch.Tensor,
    w1_s2: torch.Tensor,
    a1_s: torch.Tensor,
    w2_q: torch.Tensor,
    w2_sf: torch.Tensor,
    w2_s2: torch.Tensor,
    a2_s: torch.Tensor,
    *,
    experts_only: bool = False,
):
    layer = torch.nn.Module()
    layer.activation = moe_config.activation
    layer.moe_config = moe_config
    w13, w13_sf, w13_s2, a13_s, w2, w2_sf_p, w2_s2_p, a2_s_p = (
        convert_to_nvfp4_moe_kernel_format(
            nvfp4_backend=backend,
            layer=layer,
            w13=w1_q.clone(),
            w13_scale=w1_sf.clone(),
            w13_scale_2=w1_s2.clone(),
            a13_scale=a1_s.clone(),
            w2=w2_q.clone(),
            w2_scale=w2_sf.clone(),
            w2_scale_2=w2_s2.clone(),
            a2_scale=a2_s.clone(),
            is_act_and_mul=moe_config.is_act_and_mul,
        )
    )
    layer.w13_weight_scale_2 = torch.nn.Parameter(w13_s2, requires_grad=False)
    layer.w2_weight_scale_2 = torch.nn.Parameter(w2_s2_p, requires_grad=False)
    layer.w13_input_scale = torch.nn.Parameter(a13_s, requires_grad=False)
    layer.w2_input_scale = torch.nn.Parameter(a2_s_p, requires_grad=False)
    qcfg = make_nvfp4_moe_quant_config(
        backend=backend,
        w13_scale=w13_sf,
        w2_scale=w2_sf_p,
        w13_scale_2=layer.w13_weight_scale_2,
        w2_scale_2=layer.w2_weight_scale_2,
        a13_scale=layer.w13_input_scale,
        a2_scale=layer.w2_input_scale,
        swiglu_limit=moe_config.swiglu_limit,
    )
    if experts_only:
        experts = experts_cls(moe_config, qcfg)
        experts.process_weights_after_loading(layer)
        return experts, w13, w2
    kernel = make_nvfp4_moe_kernel(qcfg, moe_config, experts_cls, backend)
    kernel.fused_experts.process_weights_after_loading(layer)
    return kernel, w13, w2


@_requires_sm12x_moe
@pytest.mark.usefixtures("_init_workspace")
def test_oracle_selection_and_guards():
    with set_current_vllm_config(
        VllmConfig(parallel_config=ParallelConfig(pipeline_parallel_size=1))
    ):
        for moe_backend in ("auto", "flashinfer_cutedsl"):
            cfg = _make_moe_config(swiglu_limit=10.0, moe_backend=moe_backend)
            backend, cls = select_nvfp4_moe_backend(cfg, kNvfp4Static, kNvfp4Dynamic)
            assert backend == NvFp4MoeBackend.FLASHINFER_CUTEDSL
            assert cls is FlashInferCuteDSLSm12xExperts

        # Unsupported configs must be rejected by FlashInferCuteDSLSm12xExperts.
        bad_configs = [
            (_make_moe_config(in_dtype=torch.float16), kNvfp4Dynamic),
            (_make_moe_config(has_bias=True), kNvfp4Dynamic),
            (_make_moe_config(swiglu_alpha=1.702), kNvfp4Dynamic),
            (_make_moe_config(hidden_dim=192), kNvfp4Dynamic),
            (_make_moe_config(inter_dim=136), kNvfp4Dynamic),
            (_make_moe_config(activation=MoEActivation.SITU), kNvfp4Dynamic),
            (_make_moe_config(), kNvfp4DynamicToken),
            (
                _make_moe_config(ep_size=4, all2all_backend="deepep_low_latency"),
                kNvfp4Dynamic,
            ),
        ]
        for bad_cfg, act_key in bad_configs:
            ok, _ = FlashInferCuteDSLSm12xExperts.is_supported_config(
                FlashInferCuteDSLSm12xExperts,
                bad_cfg,
                kNvfp4Static,
                act_key,
                bad_cfg.activation_format,
            )
            assert not ok


@_requires_sm12x_moe
@pytest.mark.usefixtures("_init_workspace")
@pytest.mark.parametrize("m", [1, 16, 512])
@pytest.mark.parametrize("activation", [MoEActivation.SILU, MoEActivation.RELU2_NO_MUL])
@pytest.mark.parametrize("swiglu_limit", [None, 10.0])
def test_sm12x_parity_vs_cutlass_and_fp32(m, activation, swiglu_limit):
    if activation != MoEActivation.SILU and swiglu_limit is not None:
        pytest.skip("swiglu_limit applies only to SILU")
    torch.manual_seed(42)
    e, h, inter, topk = 8, 512, 256, 2
    n1 = 2 * inter if activation.is_gated else inter
    x = torch.randn((m, h), dtype=torch.bfloat16, device="cuda") * 0.5
    w1 = torch.randn((e, n1, h), dtype=torch.bfloat16, device="cuda") * 0.1
    w2 = torch.randn((e, h, inter), dtype=torch.bfloat16, device="cuda") * 0.1
    w1_q, w1_sf, w1_s2 = _quantize_nvfp4_weights(w1)
    w2_q, w2_sf, w2_s2 = _quantize_nvfp4_weights(w2)
    a1_s = torch.full((e,), x.abs().max().float() / (448.0 * 6.0), device="cuda")
    a2_s = torch.full((e,), 16.0 / (448.0 * 6.0), device="cuda")

    scores = torch.randn((m, e), dtype=torch.float32, device="cuda")
    topk_weights, topk_ids = torch.topk(torch.softmax(scores, dim=-1), topk, dim=-1)

    with set_current_vllm_config(
        VllmConfig(parallel_config=ParallelConfig(pipeline_parallel_size=1))
    ):
        cfg = _make_moe_config(
            num_experts=e,
            topk=topk,
            hidden_dim=h,
            inter_dim=inter,
            activation=activation,
            swiglu_limit=swiglu_limit,
        )
        sm12x_k, sm_w1, sm_w2 = _build_kernel(
            NvFp4MoeBackend.FLASHINFER_CUTEDSL,
            FlashInferCuteDSLSm12xExperts,
            cfg,
            w1_q,
            w1_sf,
            w1_s2,
            a1_s,
            w2_q,
            w2_sf,
            w2_s2,
            a2_s,
        )
        cut_k, cu_w1, cu_w2 = _build_kernel(
            NvFp4MoeBackend.FLASHINFER_CUTLASS,
            FlashInferExperts,
            cfg,
            w1_q,
            w1_sf,
            w1_s2,
            a1_s,
            w2_q,
            w2_sf,
            w2_s2,
            a2_s,
        )
        out_sm12x = sm12x_k.apply(
            hidden_states=x,
            w1=sm_w1,
            w2=sm_w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=activation,
            global_num_experts=e,
            expert_map=None,
            apply_router_weight_on_input=False,
        )
        out_cutlass = cut_k.apply(
            hidden_states=x,
            w1=cu_w1,
            w2=cu_w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=activation,
            global_num_experts=e,
            expert_map=None,
            apply_router_weight_on_input=False,
        )
        ref = _fp32_moe_ref(
            x, w1, w2, topk_ids, topk_weights, activation, None, swiglu_limit
        )

    assert not torch.isnan(out_sm12x).any()
    cos_vs_cutlass = F.cosine_similarity(
        out_sm12x.float().flatten(), out_cutlass.float().flatten(), dim=0
    ).item()
    cos_vs_fp32 = F.cosine_similarity(
        out_sm12x.float().flatten(), ref.flatten(), dim=0
    ).item()
    assert cos_vs_cutlass > 0.995, f"cos_vs_cutlass={cos_vs_cutlass}"
    assert cos_vs_fp32 > 0.96, f"cos_vs_fp32={cos_vs_fp32}"


@_requires_sm12x_moe
@pytest.mark.usefixtures("_init_workspace")
@pytest.mark.parametrize("m", [16, 512])
def test_ep_expert_map_all_nonlocal_and_poisoned_workspace(m):
    from flashinfer import fp4_quantize

    torch.manual_seed(7)
    e_global, e_local, h, inter, topk = 16, 4, 512, 256, 2
    x = torch.randn((m, h), dtype=torch.bfloat16, device="cuda") * 0.5
    w1 = torch.randn((e_local, 2 * inter, h), dtype=torch.bfloat16, device="cuda") * 0.1
    w2 = torch.randn((e_local, h, inter), dtype=torch.bfloat16, device="cuda") * 0.1
    w1_q, w1_sf, w1_s2 = _quantize_nvfp4_weights(w1)
    w2_q, w2_sf, w2_s2 = _quantize_nvfp4_weights(w2)
    a1_s = torch.full((e_local,), x.abs().max().float() / (448.0 * 6.0), device="cuda")
    a2_s = torch.full((e_local,), 16.0 / (448.0 * 6.0), device="cuda")

    expert_map = torch.full((e_global,), -1, dtype=torch.int32, device="cuda")
    expert_map[4:8] = torch.arange(e_local, dtype=torch.int32, device="cuda")
    topk_ids = torch.randint(0, e_global, (m, topk), dtype=torch.int64, device="cuda")
    topk_weights = torch.rand((m, topk), dtype=torch.bfloat16, device="cuda")

    with set_current_vllm_config(
        VllmConfig(parallel_config=ParallelConfig(pipeline_parallel_size=1))
    ):
        cfg = _make_moe_config(
            num_experts=e_global,
            num_local_experts=e_local,
            topk=topk,
            hidden_dim=h,
            inter_dim=inter,
            ep_size=4,
            swiglu_limit=10.0,
        )
        # Exercise apply() directly with poisoned 0xFF workspaces.
        experts, sm_w1, sm_w2 = _build_kernel(
            NvFp4MoeBackend.FLASHINFER_CUTEDSL,
            FlashInferCuteDSLSm12xExperts,
            cfg,
            w1_q,
            w1_sf,
            w1_s2,
            a1_s,
            w2_q,
            w2_sf,
            w2_s2,
            a2_s,
            experts_only=True,
        )
        a1_gs = experts.a1_gscale[:1]
        x_q, x_sf = fp4_quantize(x, a1_gs, is_sf_swizzled_layout=False)
        ws13_shape, ws2_shape, out_shape = experts.workspace_shapes(
            m, 2 * inter, h // 2, topk, e_global, e_local, None, MoEActivation.SILU
        )
        ws13 = torch.empty(ws13_shape, dtype=torch.bfloat16, device="cuda")
        ws2 = torch.empty(ws2_shape, dtype=torch.bfloat16, device="cuda")
        ws13.view(torch.uint8).fill_(0xFF)
        ws2.view(torch.uint8).fill_(0xFF)
        out = torch.full(out_shape, float("nan"), dtype=torch.bfloat16, device="cuda")

        experts.apply(
            out,
            x_q,
            sm_w1,
            sm_w2,
            topk_weights,
            topk_ids,
            MoEActivation.SILU,
            e_global,
            expert_map,
            x_sf,
            None,
            ws13,
            ws2,
            None,
            False,
        )
        ref = _fp32_moe_ref(
            x,
            w1,
            w2,
            topk_ids,
            topk_weights.float(),
            MoEActivation.SILU,
            expert_map,
            10.0,
        )
        assert not torch.isnan(out).any()
        cos = F.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
        assert cos > 0.96, f"EP poisoned workspace cos={cos}"

        # All non-local routes must produce exact zeros.
        nonlocal_ids = torch.zeros((m, topk), dtype=torch.int32, device="cuda")
        out_zero = torch.full(
            out_shape, float("nan"), dtype=torch.bfloat16, device="cuda"
        )
        experts.apply(
            out_zero,
            x_q,
            sm_w1,
            sm_w2,
            topk_weights.float(),
            nonlocal_ids,
            MoEActivation.SILU,
            e_global,
            expert_map,
            x_sf,
            None,
            ws13,
            ws2,
            None,
            False,
        )
        assert torch.count_nonzero(out_zero).item() == 0

        # Out-of-bounds / sentinel topk_ids (-1 and >= e_global) from dummy or
        # padded EP batches must not trigger index_select OOB asserts.
        oob_ids = topk_ids.clone()
        oob_ids[0::2, 0] = -1
        oob_ids[1::2, 1] = e_global
        out_oob = torch.full(
            out_shape, float("nan"), dtype=torch.bfloat16, device="cuda"
        )
        experts.apply(
            out_oob,
            x_q,
            sm_w1,
            sm_w2,
            topk_weights.float(),
            oob_ids,
            MoEActivation.SILU,
            e_global,
            expert_map,
            x_sf,
            None,
            ws13,
            ws2,
            None,
            False,
        )
        assert not torch.isnan(out_oob).any()
        safe_oob_ids = oob_ids.clamp(0, e_global - 1)
        mapped_oob = expert_map[safe_oob_ids]
        mapped_oob = torch.where((oob_ids >= 0) & (oob_ids < e_global), mapped_oob, -1)
        ref_oob = _fp32_moe_ref(
            x,
            w1,
            w2,
            mapped_oob,
            topk_weights.float(),
            MoEActivation.SILU,
            None,
            10.0,
        )
        cos_oob = F.cosine_similarity(
            out_oob.float().flatten(), ref_oob.flatten(), dim=0
        ).item()
        assert cos_oob > 0.96, f"EP OOB sentinel topk_ids cos={cos_oob}"


@_requires_sm12x_moe
@pytest.mark.usefixtures("_init_workspace")
def test_apply_router_weight_on_input_and_cuda_graph_and_dbo():
    torch.manual_seed(99)
    e, h, inter, topk = 8, 512, 256, 1
    m = 512
    x = torch.randn((m, h), dtype=torch.bfloat16, device="cuda") * 0.5
    w1 = torch.randn((e, 2 * inter, h), dtype=torch.bfloat16, device="cuda") * 0.1
    w2 = torch.randn((e, h, inter), dtype=torch.bfloat16, device="cuda") * 0.1
    w1_q, w1_sf, w1_s2 = _quantize_nvfp4_weights(w1)
    w2_q, w2_sf, w2_s2 = _quantize_nvfp4_weights(w2)
    a1_s = torch.full((e,), x.abs().max().float() / (448.0 * 6.0), device="cuda")
    a2_s = torch.full((e,), 16.0 / (448.0 * 6.0), device="cuda")
    topk_ids = torch.randint(0, e, (m, topk), dtype=torch.int32, device="cuda")
    topk_weights = torch.full((m, topk), 0.35, dtype=torch.float32, device="cuda")

    with set_current_vllm_config(
        VllmConfig(parallel_config=ParallelConfig(pipeline_parallel_size=1))
    ):
        cfg = _make_moe_config(num_experts=e, topk=topk, hidden_dim=h, inter_dim=inter)
        kernel, sm_w1, sm_w2 = _build_kernel(
            NvFp4MoeBackend.FLASHINFER_CUTEDSL,
            FlashInferCuteDSLSm12xExperts,
            cfg,
            w1_q,
            w1_sf,
            w1_s2,
            a1_s,
            w2_q,
            w2_sf,
            w2_s2,
            a2_s,
        )
        # Verify apply_router_weight_on_input=True is not double-weighted.
        out_rw = kernel.apply(
            hidden_states=x,
            w1=sm_w1,
            w2=sm_w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=e,
            expert_map=None,
            apply_router_weight_on_input=True,
        )
        ref_rw = _fp32_moe_ref(
            x, w1, w2, topk_ids, topk_weights, MoEActivation.SILU, None, None, True
        )
        cos_rw = F.cosine_similarity(
            out_rw.float().flatten(), ref_rw.flatten(), dim=0
        ).item()
        assert cos_rw > 0.96, f"apply_router_weight_on_input cos={cos_rw}"

        # CUDA Graph capture + replay for both prefill (TMA) and decode (gather).
        for cg_m in (16, m):
            static_x = x[:cg_m].clone()
            static_ids = topk_ids[:cg_m].clone()
            static_wts = topk_weights[:cg_m].clone()
            _ = kernel.apply(
                hidden_states=static_x,
                w1=sm_w1,
                w2=sm_w2,
                topk_weights=static_wts,
                topk_ids=static_ids,
                activation=MoEActivation.SILU,
                global_num_experts=e,
                expert_map=None,
                apply_router_weight_on_input=False,
            )
            torch.accelerator.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                static_out = kernel.apply(
                    hidden_states=static_x,
                    w1=sm_w1,
                    w2=sm_w2,
                    topk_weights=static_wts,
                    topk_ids=static_ids,
                    activation=MoEActivation.SILU,
                    global_num_experts=e,
                    expert_map=None,
                    apply_router_weight_on_input=False,
                )
            new_x = torch.randn_like(static_x) * 0.5
            new_ids = torch.randint(
                0, e, (cg_m, topk), dtype=torch.int32, device="cuda"
            )
            static_x.copy_(new_x)
            static_ids.copy_(new_ids)
            g.replay()
            eager_out = kernel.apply(
                hidden_states=new_x,
                w1=sm_w1,
                w2=sm_w2,
                topk_weights=static_wts,
                topk_ids=new_ids,
                activation=MoEActivation.SILU,
                global_num_experts=e,
                expert_map=None,
                apply_router_weight_on_input=False,
            )
            torch.accelerator.synchronize()
            assert (
                F.cosine_similarity(
                    static_out.float().flatten(), eager_out.float().flatten(), dim=0
                ).item()
                > 0.9999
            )

        # Interleaved 2-ubatch DBO isolation on separate streams + workspaces.
        from flashinfer import fp4_quantize

        experts = kernel.fused_experts
        a1_gs = experts.a1_gscale[:1]
        x_a, x_b = torch.randn_like(x) * 0.5, torch.randn_like(x) * 0.5
        ids_a = torch.randint(0, e, (m, topk), dtype=torch.int32, device="cuda")
        ids_b = torch.randint(0, e, (m, topk), dtype=torch.int32, device="cuda")
        ref_a = kernel.apply(
            hidden_states=x_a,
            w1=sm_w1,
            w2=sm_w2,
            topk_weights=topk_weights,
            topk_ids=ids_a,
            activation=MoEActivation.SILU,
            global_num_experts=e,
            expert_map=None,
            apply_router_weight_on_input=False,
        )
        ref_b = kernel.apply(
            hidden_states=x_b,
            w1=sm_w1,
            w2=sm_w2,
            topk_weights=topk_weights,
            topk_ids=ids_b,
            activation=MoEActivation.SILU,
            global_num_experts=e,
            expert_map=None,
            apply_router_weight_on_input=False,
        )
        ws13_s, ws2_s, out_s = experts.workspace_shapes(
            m, 2 * inter, h // 2, topk, e, e, None, MoEActivation.SILU
        )
        s_a, s_b = torch.cuda.Stream(), torch.cuda.Stream()
        xq_a, sf_a = fp4_quantize(x_a, a1_gs, is_sf_swizzled_layout=False)
        xq_b, sf_b = fp4_quantize(x_b, a1_gs, is_sf_swizzled_layout=False)
        ws13_a = torch.empty(ws13_s, dtype=torch.bfloat16, device="cuda")
        ws2_a = torch.empty(ws2_s, dtype=torch.bfloat16, device="cuda")
        out_a = torch.empty(out_s, dtype=torch.bfloat16, device="cuda")
        ws13_b = torch.empty(ws13_s, dtype=torch.bfloat16, device="cuda")
        ws2_b = torch.empty(ws2_s, dtype=torch.bfloat16, device="cuda")
        out_b = torch.empty(out_s, dtype=torch.bfloat16, device="cuda")
        torch.accelerator.synchronize()
        with torch.cuda.stream(s_a):
            experts.apply(
                out_a,
                xq_a,
                sm_w1,
                sm_w2,
                topk_weights,
                ids_a,
                MoEActivation.SILU,
                e,
                None,
                sf_a,
                None,
                ws13_a,
                ws2_a,
                None,
                False,
            )
        with torch.cuda.stream(s_b):
            experts.apply(
                out_b,
                xq_b,
                sm_w1,
                sm_w2,
                topk_weights,
                ids_b,
                MoEActivation.SILU,
                e,
                None,
                sf_b,
                None,
                ws13_b,
                ws2_b,
                None,
                False,
            )
        torch.accelerator.synchronize()
        assert (
            F.cosine_similarity(
                out_a.float().flatten(), ref_a.float().flatten(), dim=0
            ).item()
            > 0.9999
        )
        assert (
            F.cosine_similarity(
                out_b.float().flatten(), ref_b.float().flatten(), dim=0
            ).item()
            > 0.9999
        )


@_requires_sm12x_moe
@pytest.mark.usefixtures("_init_workspace")
def test_flashinfer_cutlass_forwards_tune_max_num_tokens(monkeypatch):
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
    from vllm.model_executor.layers.fused_moe.utils import fi_moe_largest_bucket

    cfg = _make_moe_config(num_experts=8, topk=2, hidden_dim=512, inter_dim=256)
    cfg.max_num_tokens = 16384
    experts = FlashInferExperts(cfg, FusedMoEQuantConfig.make())
    captured = {}

    def fake_cutlass(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.experts."
        "flashinfer_cutlass_moe.flashinfer_cutlass_fused_moe",
        fake_cutlass,
    )
    experts.apply(
        output=torch.empty((1, 512), device="cuda", dtype=torch.bfloat16),
        hidden_states=torch.empty((1, 512), device="cuda", dtype=torch.bfloat16),
        w1=torch.empty((8, 512, 512), device="cuda", dtype=torch.bfloat16),
        w2=torch.empty((8, 512, 256), device="cuda", dtype=torch.bfloat16),
        topk_weights=torch.ones((1, 2), device="cuda", dtype=torch.float32),
        topk_ids=torch.zeros((1, 2), device="cuda", dtype=torch.int32),
        activation=MoEActivation.SILU,
        global_num_experts=8,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=None,
        workspace2=None,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )
    assert captured["tune_max_num_tokens"] == fi_moe_largest_bucket(cfg)
    assert captured["tune_max_num_tokens"] >= 16384


@_requires_sm12x_moe
@pytest.mark.usefixtures("_init_workspace")
def test_sm12x_dbo_reserves_comm_sms_on_persistent_grids(monkeypatch):
    """Under DBO, persistent SM12x MoE fc1/fc2 grids leave `_DBO_COMM_RESERVED_SMS`
    SMs free for comm_stream while preserving numerical parity."""
    from vllm.model_executor.layers.fused_moe.experts import (
        flashinfer_cutedsl_sm12x_moe as sm12x_mod,
    )

    torch.manual_seed(225)
    e, h, inter, topk, m = 8, 512, 256, 2, 512
    x = torch.randn((m, h), dtype=torch.bfloat16, device="cuda") * 0.5
    w1 = torch.randn((e, 2 * inter, h), dtype=torch.bfloat16, device="cuda") * 0.1
    w2 = torch.randn((e, h, inter), dtype=torch.bfloat16, device="cuda") * 0.1
    w1_q, w1_sf, w1_s2 = _quantize_nvfp4_weights(w1)
    w2_q, w2_sf, w2_s2 = _quantize_nvfp4_weights(w2)
    a1_s = torch.full((e,), x.abs().max().float() / (448.0 * 6.0), device="cuda")
    a2_s = torch.full((e,), 16.0 / (448.0 * 6.0), device="cuda")
    scores = torch.randn((m, e), dtype=torch.float32, device="cuda")
    topk_weights, topk_ids = torch.topk(torch.softmax(scores, dim=-1), topk, dim=-1)

    with set_current_vllm_config(
        VllmConfig(parallel_config=ParallelConfig(pipeline_parallel_size=1))
    ):
        cfg = _make_moe_config(
            num_experts=e, topk=topk, hidden_dim=h, inter_dim=inter, swiglu_limit=10.0
        )
        kernel, sm_w1, sm_w2 = _build_kernel(
            NvFp4MoeBackend.FLASHINFER_CUTEDSL,
            FlashInferCuteDSLSm12xExperts,
            cfg,
            w1_q,
            w1_sf,
            w1_s2,
            a1_s,
            w2_q,
            w2_sf,
            w2_s2,
            a2_s,
        )
        experts = kernel.fused_experts
        assert isinstance(experts, FlashInferCuteDSLSm12xExperts)
        fc1_mod, fc2_mod, _ = sm12x_mod._sm12x_modules()

        seen_grids: list[tuple[str, int]] = []
        orig_fc1_ck = fc1_mod.compiled_kernel
        orig_fc2_ck = fc2_mod.compiled_kernel

        def _wrap_fc1(*args, **kwargs):
            seen_grids.append(("fc1", kwargs["grid_x"]))
            return orig_fc1_ck(*args, **kwargs)

        def _wrap_fc2(*args, **kwargs):
            seen_grids.append(("fc2", kwargs["grid_x"]))
            return orig_fc2_ck(*args, **kwargs)

        monkeypatch.setattr(fc1_mod, "compiled_kernel", _wrap_fc1)
        monkeypatch.setattr(fc2_mod, "compiled_kernel", _wrap_fc2)

        monkeypatch.setattr(sm12x_mod, "dbo_enabled", lambda *_a: False)
        monkeypatch.delenv("FLASHINFER_MOE_RESERVED_SMS", raising=False)
        out_full = kernel.apply(
            hidden_states=x,
            w1=sm_w1,
            w2=sm_w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=e,
            expert_map=None,
            apply_router_weight_on_input=False,
        )
        full_grids = list(seen_grids)
        seen_grids.clear()

        monkeypatch.setenv("FLASHINFER_MOE_RESERVED_SMS", "8")
        out_env = kernel.apply(
            hidden_states=x,
            w1=sm_w1,
            w2=sm_w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=e,
            expert_map=None,
            apply_router_weight_on_input=False,
        )
        env_grids = list(seen_grids)
        seen_grids.clear()
        monkeypatch.delenv("FLASHINFER_MOE_RESERVED_SMS", raising=False)

        monkeypatch.setattr(sm12x_mod, "dbo_enabled", lambda *_a: True)
        out_dbo = kernel.apply(
            hidden_states=x,
            w1=sm_w1,
            w2=sm_w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=e,
            expert_map=None,
            apply_router_weight_on_input=False,
        )
        dbo_grids = list(seen_grids)

    expected_dbo_sms = experts.num_sms - sm12x_mod._DBO_COMM_RESERVED_SMS
    assert dbo_grids == [("fc1", expected_dbo_sms), ("fc2", expected_dbo_sms)]
    assert env_grids == [("fc1", experts.num_sms - 8), ("fc2", experts.num_sms - 8)]
    assert all(g == experts.num_sms for _, g in full_grids)
    assert not torch.isnan(out_env).any()
    assert not torch.isnan(out_dbo).any()
    cos_env = F.cosine_similarity(
        out_env.float().flatten(), out_full.float().flatten(), dim=0
    ).item()
    assert cos_env > 0.9999, f"Env reserved-SM MoE cos={cos_env}"
    cos = F.cosine_similarity(
        out_dbo.float().flatten(), out_full.float().flatten(), dim=0
    ).item()
    assert cos > 0.9999, f"DBO reserved-SM MoE cos={cos}"


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("fc1_has_param", "fc2_has_param", "expected"),
    [
        (True, True, True),
        (False, True, False),
        (True, False, False),
        (False, False, False),
    ],
)
def test_has_flashinfer_cutedsl_sm12x_moe_nvfp4_requires_reserved_sms(
    monkeypatch: pytest.MonkeyPatch,
    fc1_has_param: bool,
    fc2_has_param: bool,
    expected: bool,
):
    """Older FlashInfer builds without `reserved_sms` must not be selected."""
    import vllm.utils.flashinfer as fi_utils

    def _with_reserved_sms(a, reserved_sms=None): ...

    def _without_reserved_sms(a): ...

    def _route(a): ...

    submodules = {
        "flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_fp4_fc1_act_q1": (
            types.SimpleNamespace(
                cute_dsl_sm12x_fc1_act_q1_nvfp4=(
                    _with_reserved_sms if fc1_has_param else _without_reserved_sms
                )
            )
        ),
        "flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_fp4_fc2_finalize": (
            types.SimpleNamespace(
                cute_dsl_sm12x_fc2_finalize_nvfp4=(
                    _with_reserved_sms if fc2_has_param else _without_reserved_sms
                )
            )
        ),
        "flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_fp4_q0_route_triton": (
            types.SimpleNamespace(nvfp4_route_meta_triton=_route)
        ),
    }
    monkeypatch.setattr(fi_utils, "has_flashinfer_cutedsl", lambda: True)
    monkeypatch.setattr(fi_utils, "_get_submodule", submodules.get)
    fi_utils.has_flashinfer_cutedsl_sm12x_moe_nvfp4.cache_clear()
    try:
        assert fi_utils.has_flashinfer_cutedsl_sm12x_moe_nvfp4() is expected
    finally:
        fi_utils.has_flashinfer_cutedsl_sm12x_moe_nvfp4.cache_clear()


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("dbo_on", "env_val", "expected_reserved", "expected_effective_grid"),
    [
        (False, None, None, 156),
        (False, "8", None, 148),
        (True, None, 8, 148),
    ],
)
def test_sm12x_apply_forwards_none_when_dbo_disabled_so_env_applies(
    monkeypatch: pytest.MonkeyPatch,
    dbo_on: bool,
    env_val: str | None,
    expected_reserved: int | None,
    expected_effective_grid: int,
):
    """When DBO is disabled, `apply()` must pass `reserved_sms=None` (not `0`)
    so FlashInfer honors `FLASHINFER_MOE_RESERVED_SMS`."""
    import os

    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
    from vllm.model_executor.layers.fused_moe.experts import (
        flashinfer_cutedsl_sm12x_moe as sm12x_mod,
    )

    if env_val is None:
        monkeypatch.delenv("FLASHINFER_MOE_RESERVED_SMS", raising=False)
    else:
        monkeypatch.setenv("FLASHINFER_MOE_RESERVED_SMS", env_val)

    num_sms = 156
    recorded: list[tuple[str, int | None, int]] = []

    def _effective_grid(reserved_sms: int | None) -> int:
        res = (
            int(os.environ.get("FLASHINFER_MOE_RESERVED_SMS", "0"))
            if reserved_sms is None
            else reserved_sms
        )
        return num_sms - res

    class _ActivationType:
        Swiglu = "swiglu"
        Situ = "situ"
        Relu2 = "relu2"

    fc1_mod = types.SimpleNamespace(
        ActivationType=_ActivationType,
        out_sf_shape=lambda total_pairs, inter, e: (total_pairs, inter // 16),
        select_tactic=lambda **_kw: ((16, 128, 128), True),
        is_swapab=lambda _tile: False,
        cute_dsl_sm12x_fc1_act_q1_nvfp4=lambda *args, reserved_sms=None, **kw: (
            recorded.append(("fc1", reserved_sms, _effective_grid(reserved_sms)))
        ),
    )
    fc2_mod = types.SimpleNamespace(
        select_tile=lambda **_kw: (16, 128, 128),
        is_swapab=lambda _tile: False,
        cute_dsl_sm12x_fc2_finalize_nvfp4=lambda *args, reserved_sms=None, **kw: (
            recorded.append(("fc2", reserved_sms, _effective_grid(reserved_sms)))
        ),
    )
    q0_mod = types.SimpleNamespace(
        Nvfp4RouteMetaWorkspace=lambda *args: args,
        Nvfp4DecodeRouteMetaWorkspace=lambda *args: args,
        nvfp4_route_meta_triton=lambda *args, **kw: None,
        compute_padded_offset=lambda total_pairs, e, align: total_pairs,
    )
    monkeypatch.setattr(sm12x_mod, "_sm12x_modules", lambda: (fc1_mod, fc2_mod, q0_mod))
    monkeypatch.setattr(sm12x_mod, "dbo_enabled", lambda *_a: dbo_on)

    cfg = _make_moe_config(num_experts=4, topk=2, hidden_dim=128, inter_dim=128)
    qcfg = FusedMoEQuantConfig.make(
        quant_dtype="nvfp4",
        w1_scale=torch.ones((4, 256, 8), dtype=torch.uint8),
        w2_scale=torch.ones((4, 128, 8), dtype=torch.uint8),
        a1_gscale=torch.ones((4,), dtype=torch.float32),
        a2_gscale=torch.ones((4,), dtype=torch.float32),
        g1_alphas=torch.ones((4,), dtype=torch.float32),
        g2_alphas=torch.ones((4,), dtype=torch.float32),
    )
    experts = FlashInferCuteDSLSm12xExperts(cfg, qcfg)
    experts.num_sms = num_sms

    m = 4
    ws13_shape, ws2_shape, out_shape = experts.workspace_shapes(
        m, 256, 64, 2, 4, 4, None, MoEActivation.SILU
    )
    experts.apply(
        output=torch.empty(out_shape, dtype=torch.bfloat16),
        hidden_states=torch.zeros((m, 64), dtype=torch.uint8),
        w1=torch.zeros((4, 256, 64), dtype=torch.uint8),
        w2=torch.zeros((4, 128, 64), dtype=torch.uint8),
        topk_weights=torch.ones((m, 2), dtype=torch.float32),
        topk_ids=torch.zeros((m, 2), dtype=torch.int32),
        activation=MoEActivation.SILU,
        global_num_experts=4,
        expert_map=None,
        a1q_scale=torch.zeros((m, 8), dtype=torch.uint8),
        a2_scale=None,
        workspace13=torch.empty(ws13_shape, dtype=torch.bfloat16),
        workspace2=torch.empty(ws2_shape, dtype=torch.bfloat16),
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )
    assert recorded == [
        ("fc1", expected_reserved, expected_effective_grid),
        ("fc2", expected_reserved, expected_effective_grid),
    ]


def _swizzle_blockscale_cpu(scale: torch.Tensor) -> torch.Tensor:
    """CPU-safe mirror of `nvfp4_utils.swizzle_blockscale` for unit tests."""
    from vllm.utils.math_utils import round_up

    b, m, k = scale.shape
    m_pad = round_up(m, 128)
    k_pad = round_up(k, 4)
    padded = torch.zeros((b, m_pad, k_pad), dtype=scale.dtype, device=scale.device)
    padded[:, :m, :k] = scale
    swizzled = (
        padded.reshape(b, m_pad // 128, 4, 32, k_pad // 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
    )
    return swizzled.reshape(b, m_pad, k_pad)


def _unswizzle_blockscale_cpu(
    swizzled: torch.Tensor, rows: int, cols: int
) -> torch.Tensor:
    b, m_pad, k_pad = swizzled.shape
    unswizzled = (
        swizzled.reshape(b, m_pad // 128, k_pad // 4, 32, 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .reshape(b, m_pad, k_pad)
    )
    return unswizzled[:, :rows, :cols]


@pytest.mark.cpu_test
def test_sm12x_supports_non_128_aligned_inter_and_prequant_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SM12x CuTe-DSL experts accept 16-aligned intermediates (padded to 128 at
    weight prep), reject non-16-aligned values, and declare `kNvfp4Dynamic`."""
    monkeypatch.setattr(
        FlashInferCuteDSLSm12xExperts,
        "_supports_current_device",
        staticmethod(lambda: True),
    )
    for inter in (64, 128, 192, 288, 384):
        cfg = _make_moe_config(hidden_dim=5120, inter_dim=inter)
        ok, reason = FlashInferCuteDSLSm12xExperts.is_supported_config(
            FlashInferCuteDSLSm12xExperts,
            cfg,
            kNvfp4Static,
            kNvfp4Dynamic,
            cfg.activation_format,
        )
        assert ok, f"inter={inter} unexpectedly rejected: {reason}"

    for bad_inter in (0, 8, 136, 280):
        cfg = _make_moe_config(hidden_dim=5120, inter_dim=bad_inter)
        ok, _ = FlashInferCuteDSLSm12xExperts.is_supported_config(
            FlashInferCuteDSLSm12xExperts,
            cfg,
            kNvfp4Static,
            kNvfp4Dynamic,
            cfg.activation_format,
        )
        assert not ok, f"inter={bad_inter} should be rejected"

    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig

    cfg = _make_moe_config(num_experts=4, topk=2, hidden_dim=5120, inter_dim=384)
    qcfg = FusedMoEQuantConfig.make(
        quant_dtype="nvfp4",
        w1_scale=torch.ones((4, 768, 320), dtype=torch.uint8),
        w2_scale=torch.ones((4, 5120, 24), dtype=torch.uint8),
        a1_gscale=torch.ones((4,), dtype=torch.float32),
        a2_gscale=torch.ones((4,), dtype=torch.float32),
        g1_alphas=torch.ones((4,), dtype=torch.float32),
        g2_alphas=torch.ones((4,), dtype=torch.float32),
    )
    experts = FlashInferCuteDSLSm12xExperts(cfg, qcfg)
    assert experts.input_quant_key() == kNvfp4Dynamic
    # Must report full hidden_dim even when called with packed FP4 K//2.
    assert experts.output_hidden_dim(2560) == 5120
    assert experts.output_hidden_dim(5120) == 5120


@pytest.mark.cpu_test
@pytest.mark.parametrize("activation", [MoEActivation.SILU, MoEActivation.RELU2_NO_MUL])
def test_sm12x_prepare_pads_288_to_384_exact_algebraic_parity(
    activation: MoEActivation,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero-padding `inter=288 -> 384` preserves gate/up halves independently,
    produces aligned 128x4 swizzled scales, and is bit-exact through FC1 ->
    activation -> NVFP4 group-16 requant -> FC2."""
    import torch.nn.functional as F

    from vllm.model_executor.layers.fused_moe import config as moe_config_mod
    from vllm.model_executor.layers.quantization.utils import (
        flashinfer_fp4_moe as fi_fp4_mod,
    )
    from vllm.models.deepseek_v41.nvidia.ops.nvfp4_row_gather import (
        _dequantize_nvfp4_cpu,
        _quantize_nvfp4_cpu,
    )

    monkeypatch.setattr(fi_fp4_mod, "swizzle_blockscale", _swizzle_blockscale_cpu)
    monkeypatch.setattr(moe_config_mod.current_platform, "is_cuda_alike", lambda: True)

    torch.manual_seed(42)
    e, h, inter = 2, 256, 288
    gated = activation.is_gated
    w1_rows = 2 * inter if gated else inter

    w13 = torch.randint(0, 256, (e, w1_rows, h // 2), dtype=torch.uint8)
    w13_scale = torch.randint(
        0x28, 0x48, (e, w1_rows, h // 16), dtype=torch.uint8
    ).view(torch.float8_e4m3fn)
    w2 = torch.randint(0, 256, (e, h, inter // 2), dtype=torch.uint8)
    w2_scale = torch.randint(0x28, 0x48, (e, h, inter // 16), dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    w13_scale_2 = torch.full((e,), 0.25, dtype=torch.float32)
    w2_scale_2 = torch.full((e,), 0.5, dtype=torch.float32)
    a13_scale = torch.full((e,), 0.125, dtype=torch.float32)
    a2_scale = torch.full((e,), 0.25, dtype=torch.float32)

    moe_config = _make_moe_config(
        num_experts=e,
        topk=1,
        hidden_dim=h,
        inter_dim=inter,
        activation=activation,
    )
    layer = types.SimpleNamespace(activation=activation, moe_config=moe_config)

    (
        pw13,
        pw13_scale,
        _,
        _,
        pw2,
        pw2_scale,
        _,
        _,
    ) = fi_fp4_mod.prepare_nvfp4_moe_layer_for_flashinfer_cutedsl_sm12x(
        layer,
        w13,
        w13_scale,
        w13_scale_2,
        a13_scale,
        w2,
        w2_scale,
        w2_scale_2,
        a2_scale,
    )

    padded_inter = 384
    padded_w1_rows = 2 * padded_inter if gated else padded_inter
    assert moe_config.intermediate_size_per_partition == padded_inter
    assert pw13.shape == (e, padded_w1_rows, h // 2)
    assert pw13_scale.shape == (e, padded_w1_rows, h // 16)
    assert pw2.shape == (e, h, padded_inter // 2)
    assert pw2_scale.shape == (e, h, padded_inter // 16)

    pw13_sf_lin = _unswizzle_blockscale_cpu(pw13_scale, padded_w1_rows, h // 16)
    pw2_sf_lin = _unswizzle_blockscale_cpu(pw2_scale, h, padded_inter // 16)

    if gated:
        assert torch.equal(pw13[:, :inter], w13[:, :inter])
        assert torch.equal(pw13[:, padded_inter : padded_inter + inter], w13[:, inter:])
        assert (pw13[:, inter:padded_inter] == 0).all()
        assert (pw13[:, padded_inter + inter :] == 0).all()
        assert torch.equal(
            pw13_sf_lin[:, :inter].view(torch.uint8),
            w13_scale[:, :inter].view(torch.uint8),
        )
        assert torch.equal(
            pw13_sf_lin[:, padded_inter : padded_inter + inter].view(torch.uint8),
            w13_scale[:, inter:].view(torch.uint8),
        )
        assert (pw13_sf_lin[:, inter:padded_inter].view(torch.uint8) == 0).all()
        assert (pw13_sf_lin[:, padded_inter + inter :].view(torch.uint8) == 0).all()
    else:
        assert torch.equal(pw13[:, :inter], w13)
        assert (pw13[:, inter:] == 0).all()
        assert torch.equal(
            pw13_sf_lin[:, :inter].view(torch.uint8),
            w13_scale.view(torch.uint8),
        )
        assert (pw13_sf_lin[:, inter:].view(torch.uint8) == 0).all()

    assert torch.equal(pw2[:, :, : inter // 2], w2)
    assert (pw2[:, :, inter // 2 :] == 0).all()
    assert torch.equal(
        pw2_sf_lin[:, :, : inter // 16].view(torch.uint8),
        w2_scale.view(torch.uint8),
    )
    assert (pw2_sf_lin[:, :, inter // 16 :].view(torch.uint8) == 0).all()

    # Exact end-to-end algebraic parity (FC1 -> activation -> NVFP4 group-16 -> FC2).
    x = torch.randn(4, h, dtype=torch.bfloat16).float()
    gscale = torch.tensor([4.0], dtype=torch.float32)

    def _run_expert_ref(
        w1_t: torch.Tensor,
        w1_sf: torch.Tensor,
        w2_t: torch.Tensor,
        w2_sf: torch.Tensor,
        n_inter: int,
    ) -> torch.Tensor:
        w1_f = _dequantize_nvfp4_cpu(w1_t[0], w1_sf[0], torch.tensor([1.0]))
        w2_f = _dequantize_nvfp4_cpu(w2_t[0], w2_sf[0], torch.tensor([1.0]))
        fc1 = x @ w1_f.T
        if gated:
            act = F.silu(fc1[:, :n_inter]) * fc1[:, n_inter:]
        else:
            act = F.relu(fc1).square()
        act_q, act_sf = _quantize_nvfp4_cpu(act.bfloat16(), gscale)
        act_deq = _dequantize_nvfp4_cpu(act_q, act_sf, gscale)
        return act_deq @ w2_f.T

    ref_unpadded = _run_expert_ref(w13, w13_scale, w2, w2_scale, inter)
    ref_padded = _run_expert_ref(pw13, pw13_sf_lin, pw2, pw2_sf_lin, padded_inter)
    assert torch.equal(ref_padded, ref_unpadded)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("inter", "expect_padded", "expect_empty_cache_calls"),
    [
        (288, True, 1),
        (256, False, 0),
    ],
)
def test_nvfp4_process_weights_releases_old_unpadded_storage_and_empties_cache(
    inter: int,
    expect_padded: bool,
    expect_empty_cache_calls: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Padding `288 -> 384` in `ModelOptNvFp4FusedMoE.process_weights_after_loading`
    must drop all references to old unpadded weight tensors, swizzle the smaller
    `w2_scale` before `w13_scale`, and call `torch.accelerator.empty_cache()`
    per layer (while in-place aligned layers skip `empty_cache()`)."""
    import gc
    import weakref

    import vllm.device_allocator as device_allocator_mod
    from vllm.model_executor.layers.fused_moe import config as moe_config_mod
    from vllm.model_executor.layers.fused_moe.oracle import nvfp4 as nvfp4_oracle
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptNvFp4FusedMoE,
    )
    from vllm.model_executor.layers.quantization.utils import (
        flashinfer_fp4_moe as fi_fp4_mod,
    )

    swizzle_nbytes: list[int] = []

    def _recording_swizzle(scale: torch.Tensor) -> torch.Tensor:
        swizzle_nbytes.append(scale.numel() * scale.element_size())
        return _swizzle_blockscale_cpu(scale)

    empty_cache_calls = 0
    cumem_release_calls = 0

    def _recording_empty_cache() -> None:
        nonlocal empty_cache_calls
        empty_cache_calls += 1

    def _recording_cumem_release(*, rotate_active: bool = False) -> int:
        nonlocal cumem_release_calls
        assert rotate_active is False
        cumem_release_calls += 1
        return 0

    monkeypatch.setattr(fi_fp4_mod, "swizzle_blockscale", _recording_swizzle)
    monkeypatch.setattr(moe_config_mod.current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(
        nvfp4_oracle,
        "current_platform",
        types.SimpleNamespace(
            is_cuda=lambda: True,
            is_device_capability_family=lambda f: f == 120,
        ),
    )
    monkeypatch.setattr(torch.accelerator, "empty_cache", _recording_empty_cache)
    monkeypatch.setattr(
        device_allocator_mod,
        "release_mem_allocator_cached_memory",
        _recording_cumem_release,
    )

    e, h = 2, 256
    moe_config = _make_moe_config(
        num_experts=e,
        topk=1,
        hidden_dim=h,
        inter_dim=inter,
        activation=MoEActivation.SILU,
    )
    layer = torch.nn.Module()
    layer.activation = MoEActivation.SILU
    layer.moe_config = moe_config
    layer.w13_weight = torch.nn.Parameter(
        torch.randint(0, 256, (e, 2 * inter, h // 2), dtype=torch.uint8),
        requires_grad=False,
    )
    layer.w13_weight_scale = torch.nn.Parameter(
        torch.ones((e, 2 * inter, h // 16), dtype=torch.float8_e4m3fn),
        requires_grad=False,
    )
    layer.w13_weight_scale_2 = torch.nn.Parameter(
        torch.full((e, 2), 0.25, dtype=torch.float32),
        requires_grad=False,
    )
    layer.w13_input_scale = torch.nn.Parameter(
        torch.full((e,), 0.125, dtype=torch.float32),
        requires_grad=False,
    )
    layer.w2_weight = torch.nn.Parameter(
        torch.randint(0, 256, (e, h, inter // 2), dtype=torch.uint8),
        requires_grad=False,
    )
    layer.w2_weight_scale = torch.nn.Parameter(
        torch.ones((e, h, inter // 16), dtype=torch.float8_e4m3fn),
        requires_grad=False,
    )
    layer.w2_weight_scale_2 = torch.nn.Parameter(
        torch.full((e,), 0.5, dtype=torch.float32),
        requires_grad=False,
    )
    layer.w2_input_scale = torch.nn.Parameter(
        torch.full((e,), 0.25, dtype=torch.float32),
        requires_grad=False,
    )

    old_w13_ptr = layer.w13_weight.data_ptr()
    old_refs = [
        weakref.ref(layer.w13_weight.data),
        weakref.ref(layer.w13_weight_scale.data),
        weakref.ref(layer.w2_weight.data),
        weakref.ref(layer.w2_weight_scale.data),
    ]

    method = object.__new__(ModelOptNvFp4FusedMoE)
    method.moe = moe_config
    method.nvfp4_backend = NvFp4MoeBackend.FLASHINFER_CUTEDSL
    method.use_a16 = False
    method.per_token_activation = False
    method.csf_scales = False
    method.uses_input_scales = True
    monkeypatch.setattr(method, "_build_moe_kernel", lambda _layer: None)

    method.process_weights_after_loading(layer)  # type: ignore[arg-type]
    gc.collect()

    assert empty_cache_calls == expect_empty_cache_calls
    assert cumem_release_calls == expect_empty_cache_calls
    assert len(swizzle_nbytes) == 2
    assert swizzle_nbytes[0] < swizzle_nbytes[1]

    if expect_padded:
        assert layer.w13_weight.shape == (e, 2 * 384, h // 2)
        assert layer.w2_weight.shape == (e, h, 384 // 2)
        assert layer.w13_weight.data_ptr() != old_w13_ptr
        assert all(ref() is None for ref in old_refs)
    else:
        assert layer.w13_weight.shape == (e, 2 * 256, h // 2)
        assert layer.w13_weight.data_ptr() == old_w13_ptr


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("local_num_experts", "topk", "ep_size"),
    [
        (384, 6, 1),  # DeepSeek-V4.1 TP8
        (48, 6, 8),  # DeepSeek-V4.1 EP8
        (384, 8, 1),  # Kimi-K3 TP8
        (256, 8, 1),  # 256-expert top-8 MoE
        (8, 2, 1),  # Small MoE (Mixtral-like)
        (7, 6, 1),  # Non-divisible expert/topk ratio
        (1, 1, 1),  # Single-expert degenerate case
    ],
)
def test_sm12x_moe_warmup_token_counts_cover_all_m_per_expert_bands(
    local_num_experts: int,
    topk: int,
    ep_size: int,
) -> None:
    """Derived warmup token counts hit every `m_per_expert` regime and the TMA
    crossover without hardcoding model-specific token sizes."""
    import math

    from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_sm12x_moe import (  # noqa: E501
        _TMA_ROWS_PER_EXPERT_THRESHOLD,
        sm12x_moe_warmup_token_counts,
    )

    counts = sm12x_moe_warmup_token_counts(
        local_num_experts=local_num_experts,
        topk=topk,
        ep_size=ep_size,
    )
    assert counts[0] == 1
    assert counts == tuple(sorted(set(counts)))

    tma_rows = _TMA_ROWS_PER_EXPERT_THRESHOLD * local_num_experts
    non_tma_mpe: set[int] = set()
    has_tma = False
    for m in counts:
        est_local_rows = max(1, (m * topk + ep_size - 1) // ep_size)
        if est_local_rows >= tma_rows:
            has_tma = True
        else:
            non_tma_mpe.add(math.ceil(est_local_rows / local_num_experts))

    assert has_tma, f"missing TMA band for E={local_num_experts}, topk={topk}"
    assert any(v <= 8 for v in non_tma_mpe)
    assert any(8 < v <= 16 for v in non_tma_mpe)
    assert any(16 < v <= 24 for v in non_tma_mpe)
    assert any(24 < v <= 32 for v in non_tma_mpe)
    assert any(32 < v < 48 for v in non_tma_mpe)
    assert any(48 <= v <= 64 for v in non_tma_mpe)

    # Verify optional max_num_tokens cap and validation.
    capped = sm12x_moe_warmup_token_counts(
        local_num_experts=local_num_experts,
        topk=topk,
        ep_size=ep_size,
        max_num_tokens=64,
    )
    assert max(capped) == 64
    assert sm12x_moe_warmup_token_counts(local_num_experts, topk, ep_size, 0) == ()
    with pytest.raises(ValueError):
        sm12x_moe_warmup_token_counts(0, topk, ep_size)


def _make_sm12x_warmup_layer(
    *,
    e_local: int = 16,
    topk: int = 6,
    hidden_dim: int = 256,
    inter_dim: int = 128,
    num_sms: int = 188,
    ep_size: int = 1,
) -> tuple[FlashInferCuteDSLSm12xExperts, torch.nn.Module]:
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig

    cfg = _make_moe_config(
        num_experts=e_local * ep_size,
        num_local_experts=e_local,
        topk=topk,
        hidden_dim=hidden_dim,
        inter_dim=inter_dim,
        ep_size=ep_size,
        activation=MoEActivation.SILU,
    )
    qcfg = FusedMoEQuantConfig.make(
        quant_dtype="nvfp4",
        w1_scale=torch.ones(
            (e_local, 2 * inter_dim, hidden_dim // 16), dtype=torch.uint8
        ),
        w2_scale=torch.ones((e_local, hidden_dim, inter_dim // 16), dtype=torch.uint8),
        a1_gscale=torch.ones((e_local,), dtype=torch.float32),
        a2_gscale=torch.ones((e_local,), dtype=torch.float32),
        g1_alphas=torch.ones((e_local,), dtype=torch.float32),
        g2_alphas=torch.ones((e_local,), dtype=torch.float32),
    )
    experts = FlashInferCuteDSLSm12xExperts(cfg, qcfg)
    experts.num_sms = num_sms
    layer = torch.nn.Module()
    layer.activation = MoEActivation.SILU
    layer.w13_weight = torch.nn.Parameter(
        torch.zeros((e_local, 2 * inter_dim, hidden_dim // 2), dtype=torch.uint8),
        requires_grad=False,
    )
    layer.w2_weight = torch.nn.Parameter(
        torch.zeros((e_local, hidden_dim, inter_dim // 2), dtype=torch.uint8),
        requires_grad=False,
    )
    return experts, layer


@pytest.mark.cpu_test
@pytest.mark.parametrize("enable_dbo", [False, True])
def test_sm12x_moe_cutedsl_warmup_registers_deduplicates_and_covers_dbo(
    enable_dbo: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `FlashInferCuteDSLSm12xExperts` registers with `cutedsl_warmup`,
    deduplicates across layers, warms every heuristic FC1/FC2 band with small
    probe scratch, and covers DBO SM-reserved persistent kernels when enabled."""
    import math
    import weakref

    from vllm.model_executor.layers.fused_moe.experts import (
        flashinfer_cutedsl_sm12x_moe as sm12x_mod,
    )
    from vllm.model_executor.warmup import cutedsl_warmup as cutedsl_warmup_mod

    fc1_launches: list[tuple[tuple[int, int, int], bool, int | None, int]] = []
    fc2_launches: list[tuple[tuple[int, int, int], int | None, int]] = []
    scatter_calls: list[int] = []
    worklist_calls: list[int] = []

    class _ActivationType:
        Swiglu = "swiglu"
        Situ = "situ"
        Relu2 = "relu2"

    def _select_fc1_tactic(
        *, total_rows: int, num_experts: int, **_kw
    ) -> tuple[tuple[int, int, int], bool]:
        mpe = math.ceil(total_rows / num_experts)
        if mpe <= 32:
            return (8, 64, 128), True
        return (32, 128, 128), True

    def _select_fc2_tile(
        *, total_rows: int, num_experts: int, **_kw
    ) -> tuple[int, int, int]:
        mpe = math.ceil(total_rows / num_experts)
        if mpe <= 16:
            return (8, 128, 128)
        if mpe <= 24:
            return (32, 128, 128)
        if mpe < 48:
            return (64, 128, 128)
        return (128, 128, 128)

    def _fake_fc1(
        a_q: torch.Tensor,
        _a_sf: torch.Tensor,
        _w1: torch.Tensor,
        _w1_sf: torch.Tensor,
        _offs: torch.Tensor,
        _g1: torch.Tensor,
        _a1: torch.Tensor,
        _a2: torch.Tensor,
        *,
        tile: tuple[int, int, int],
        token_map: torch.Tensor | None,
        reserved_sms: int | None = None,
        **_kw,
    ) -> None:
        fc1_launches.append(
            (tile, token_map is not None, reserved_sms, int(a_q.shape[0]))
        )

    def _fake_fc2(
        _q: torch.Tensor,
        _sf: torch.Tensor,
        _w2: torch.Tensor,
        _w2_sf: torch.Tensor,
        _offs: torch.Tensor,
        _tmap: torch.Tensor,
        _tw: torch.Tensor,
        _g2: torch.Tensor,
        _a2: torch.Tensor,
        m: int,
        *,
        tile: tuple[int, int, int],
        reserved_sms: int | None = None,
        **_kw,
    ) -> None:
        fc2_launches.append((tile, reserved_sms, int(m)))

    fc1_mod = types.SimpleNamespace(
        ActivationType=_ActivationType,
        out_sf_shape=lambda total_pairs, inter, _e: (total_pairs, inter // 16),
        select_tactic=_select_fc1_tactic,
        is_swapab=lambda tile: tile[0] < 16,
        cute_dsl_sm12x_fc1_act_q1_nvfp4=_fake_fc1,
    )
    fc2_mod = types.SimpleNamespace(
        select_tile=_select_fc2_tile,
        is_swapab=lambda tile: tile[0] < 16,
        cute_dsl_sm12x_fc2_finalize_nvfp4=_fake_fc2,
    )
    q0_mod = types.SimpleNamespace(
        Nvfp4RouteMetaWorkspace=lambda *args: args,
        Nvfp4DecodeRouteMetaWorkspace=lambda *args: args,
        nvfp4_route_meta_triton=lambda *_args, **_kw: None,
        build_nvfp4_worklist=lambda _offs, _wl, _wc, tile_m, **_kw: (
            worklist_calls.append(int(tile_m))
        ),
        compute_padded_offset=lambda total_pairs, _e, _align: total_pairs,
    )

    class _FakeScatterKernel:
        def __getitem__(self, _grid: tuple[int, ...]):
            return lambda *args, **_kw: scatter_calls.append(int(args[6]))

    monkeypatch.setattr(sm12x_mod, "_sm12x_modules", lambda: (fc1_mod, fc2_mod, q0_mod))
    monkeypatch.setattr(
        sm12x_mod,
        "_scatter_prequant_nvfp4_kernel",
        _FakeScatterKernel(),
    )
    providers: weakref.WeakSet[object] = weakref.WeakSet()
    monkeypatch.setattr(cutedsl_warmup_mod, "_CUTEDSL_WARMUP_PROVIDERS", providers)
    monkeypatch.setattr(
        cutedsl_warmup_mod,
        "current_platform",
        types.SimpleNamespace(is_cuda=lambda: True),
    )
    monkeypatch.setattr(
        sm12x_mod,
        "current_platform",
        types.SimpleNamespace(is_cuda=lambda: False),
    )
    monkeypatch.setattr(cutedsl_warmup_mod, "is_global_first_rank", lambda: False)
    monkeypatch.setattr(
        cutedsl_warmup_mod.torch.accelerator, "synchronize", lambda: None
    )

    vllm_config = types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(enable_dbo=enable_dbo, ubatch_size=1),
        kernel_config=types.SimpleNamespace(enable_cutedsl_warmup=True),
    )
    # Capture config at init (like real model load), then run warmup with no
    # active vllm_config context (like kernel_warmup).
    monkeypatch.setattr(
        sm12x_mod, "get_current_vllm_config_or_none", lambda: vllm_config
    )
    experts1, layer1 = _make_sm12x_warmup_layer(e_local=16, topk=6)
    experts2, layer2 = _make_sm12x_warmup_layer(e_local=16, topk=6)
    experts1.process_weights_after_loading(layer1)
    experts2.process_weights_after_loading(layer2)
    monkeypatch.setattr(sm12x_mod, "get_current_vllm_config_or_none", lambda: None)

    cutedsl_warmup_mod.cutedsl_warmup()

    expected_sms = (None, sm12x_mod._DBO_COMM_RESERVED_SMS) if enable_dbo else (None,)
    expected_fc1 = {
        ((8, 64, 128), True, None, 1),
        *(
            ((32, 128, 128), True, sms, sm12x_mod._PERSISTENT_WARMUP_TOKENS)
            for sms in expected_sms
        ),
        *(
            ((128, 128, 128), False, sms, sm12x_mod._PERSISTENT_WARMUP_TOKENS * 6)
            for sms in expected_sms
        ),
    }
    expected_fc2 = {
        ((8, 128, 128), None, 1),
        *(
            ((32, 128, 128), sms, sm12x_mod._PERSISTENT_WARMUP_TOKENS)
            for sms in expected_sms
        ),
        *(
            ((64, 128, 128), sms, sm12x_mod._PERSISTENT_WARMUP_TOKENS)
            for sms in expected_sms
        ),
        *(
            ((128, 128, 128), sms, sm12x_mod._PERSISTENT_WARMUP_TOKENS)
            for sms in expected_sms
        ),
    }

    assert set(fc1_launches) == expected_fc1
    assert len(fc1_launches) == len(expected_fc1)
    assert set(fc2_launches) == expected_fc2
    assert len(fc2_launches) == len(expected_fc2)
    assert len(scatter_calls) == len(expected_sms)
    assert worklist_calls == [8]


@pytest.mark.cpu_test
def test_sm12x_moe_cutedsl_warmup_respects_toggle_and_freed_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Warmup respects `enable_cutedsl_warmup=False` and skips layers whose
    weights were freed (e.g. `prefill_context_kv_only` draft models)."""
    import weakref

    from vllm.model_executor.layers.fused_moe.experts import (
        flashinfer_cutedsl_sm12x_moe as sm12x_mod,
    )
    from vllm.model_executor.warmup import cutedsl_warmup as cutedsl_warmup_mod

    class _ActivationType:
        Swiglu = "swiglu"
        Situ = "situ"
        Relu2 = "relu2"

    fc1_mod = types.SimpleNamespace(
        ActivationType=_ActivationType,
        out_sf_shape=lambda total_pairs, inter, _e: (total_pairs, inter // 16),
        select_tactic=lambda **_kw: ((32, 128, 128), True),
        is_swapab=lambda _tile: False,
    )
    fc2_mod = types.SimpleNamespace(
        select_tile=lambda **_kw: (64, 128, 128),
        is_swapab=lambda _tile: False,
    )
    q0_mod = types.SimpleNamespace()
    monkeypatch.setattr(sm12x_mod, "_sm12x_modules", lambda: (fc1_mod, fc2_mod, q0_mod))
    monkeypatch.setattr(
        sm12x_mod, "current_platform", types.SimpleNamespace(is_cuda=lambda: False)
    )
    monkeypatch.setattr(
        cutedsl_warmup_mod, "_CUTEDSL_WARMUP_PROVIDERS", weakref.WeakSet()
    )

    disabled_cfg = types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(enable_dbo=False, ubatch_size=1),
        kernel_config=types.SimpleNamespace(enable_cutedsl_warmup=False),
    )
    enabled_cfg = types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(enable_dbo=False, ubatch_size=1),
        kernel_config=types.SimpleNamespace(enable_cutedsl_warmup=True),
    )
    monkeypatch.setattr(
        sm12x_mod, "get_current_vllm_config_or_none", lambda: disabled_cfg
    )
    experts_off, layer_off = _make_sm12x_warmup_layer()
    experts_off.process_weights_after_loading(layer_off)
    monkeypatch.setattr(sm12x_mod, "get_current_vllm_config_or_none", lambda: None)
    assert experts_off.get_cutedsl_warmup_compile_units() == ()

    monkeypatch.setattr(
        sm12x_mod, "get_current_vllm_config_or_none", lambda: enabled_cfg
    )
    experts_on, layer_on = _make_sm12x_warmup_layer()
    experts_on.process_weights_after_loading(layer_on)
    monkeypatch.setattr(sm12x_mod, "get_current_vllm_config_or_none", lambda: None)
    assert len(experts_on.get_cutedsl_warmup_compile_units()) > 0
    monkeypatch.setattr(
        sm12x_mod, "get_current_vllm_config_or_none", lambda: disabled_cfg
    )
    assert experts_on.get_cutedsl_warmup_compile_units() == ()
    monkeypatch.setattr(sm12x_mod, "get_current_vllm_config_or_none", lambda: None)

    # Freed weights (0-element parameter) must yield no units cleanly.
    layer_on.w13_weight = torch.nn.Parameter(
        torch.empty(0, dtype=torch.uint8), requires_grad=False
    )
    assert experts_on.get_cutedsl_warmup_compile_units() == ()


def _scatter_prequant_nvfp4_ref(
    x_q: torch.Tensor,
    x_sf: torch.Tensor,
    dst_rows: torch.Tensor,
    sf_dst_rows: torch.Tensor,
    q_out: torch.Tensor,
    sf_out: torch.Tensor,
    sf_col_tiles: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Byte-level reference matching `_scatter_prequant_nvfp4_kernel`."""
    q_ref = q_out.clone()
    sf_ref = sf_out.clone()
    sf_flat = sf_ref.reshape(-1)
    num_tokens, top_k = int(dst_rows.shape[0]), int(dst_rows.shape[1])
    sf_k = int(x_sf.shape[1])
    for tok in range(num_tokens):
        for k in range(top_k):
            dst_row = int(dst_rows[tok, k].item())
            if dst_row < 0:
                continue
            sf_dst_row = int(sf_dst_rows[tok, k].item())
            q_ref[dst_row] = x_q[tok]
            row_tile = sf_dst_row // 128
            row_in = sf_dst_row - row_tile * 128
            row_blk = row_in // 32
            row_grp = row_in - row_blk * 32
            base_tile = row_tile * sf_col_tiles
            row_sub = row_grp * 16 + row_blk * 4
            for col in range(sf_k):
                col_tile = col // 4
                col_in = col - col_tile * 4
                sf_flat[(base_tile + col_tile) * 512 + row_sub + col_in] = x_sf[
                    tok, col
                ]
    return q_ref, sf_ref


@pytest.mark.cpu_test
def test_scatter_prequant_nvfp4_launcher_flags_and_sm12x_zero_copy_apply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `scatter_prequant_nvfp4` alignment/grid dispatch, `uses_scatter_input`
    crossover, and zero-copy strided pass-through in `FlashInferCuteDSLSm12xExperts`."""
    from vllm.model_executor.layers.fused_moe.experts import (
        flashinfer_cutedsl_sm12x_moe as sm12x_mod,
    )
    from vllm.models.deepseek_v41.nvidia.ops.nvfp4_row_gather import row_bytes

    launches: list[tuple[tuple[int, ...], tuple[object, ...], dict[str, object]]] = []

    class _CaptureScatter:
        def __getitem__(self, grid: tuple[int, ...]):
            def _call(*args: object, **kwargs: object) -> None:
                launches.append((grid, args, kwargs))

            return _call

    monkeypatch.setattr(sm12x_mod, "_scatter_prequant_nvfp4_kernel", _CaptureScatter())

    # 1) Production DeepSeek-V4.1 zero-copy strided packed shape (H=5120, top_k=6).
    m, hidden, top_k = 17, 5120, 6
    packed_k, sf_k = hidden // 2, hidden // 16
    stride = row_bytes(hidden, top_k)
    raw = torch.zeros((m, stride), dtype=torch.uint8)
    x_q = raw[:, :packed_k]
    x_sf = raw[:, packed_k : packed_k + sf_k]
    dst_rows = torch.zeros((m, top_k), dtype=torch.int32)
    sf_dst_rows = torch.zeros((m, top_k), dtype=torch.int32)
    q_out = torch.empty((m * top_k, packed_k), dtype=torch.uint8)
    sf_out = torch.empty((256, sf_k), dtype=torch.uint8)

    sm12x_mod.scatter_prequant_nvfp4(x_q, x_sf, dst_rows, sf_dst_rows, q_out, sf_out)
    assert len(launches) == 1
    grid, args, kw = launches[-1]
    assert grid == (m,)
    assert args[6] == m
    assert args[7] == stride and args[8] == stride
    assert args[9] == top_k and args[10] == packed_k and args[11] == sf_k
    assert args[12] == hidden // 64
    assert kw["VEC_Q"] is True and kw["VEC_SF"] is True
    assert kw["ALIGN16_Q"] is (x_q.data_ptr() % 16 == 0 and q_out.data_ptr() % 16 == 0)
    assert kw["BLOCK_K"] == 512 and kw["BLOCK_SF"] == 128
    assert kw["num_warps"] == 4

    # 2) 4-byte-aligned (non-16-byte-aligned) stride disables ALIGN16_Q cleanly.
    raw4 = torch.zeros((m, packed_k + sf_k + 4), dtype=torch.uint8)
    sm12x_mod.scatter_prequant_nvfp4(
        raw4[:, :packed_k],
        raw4[:, packed_k : packed_k + sf_k],
        dst_rows,
        sf_dst_rows,
        q_out,
        sf_out,
    )
    _, _, kw4 = launches[-1]
    assert kw4["VEC_Q"] is True and kw4["VEC_SF"] is True
    assert kw4["ALIGN16_Q"] is False

    # 3) Non-4-byte-aligned shape falls back to byte path.
    raw_odd = torch.zeros((3, 19 + 7 + 3), dtype=torch.uint8)
    sm12x_mod.scatter_prequant_nvfp4(
        raw_odd[:, :19],
        raw_odd[:, 19:26],
        torch.zeros((3, 2), dtype=torch.int32),
        torch.zeros((3, 2), dtype=torch.int32),
        torch.empty((6, 19), dtype=torch.uint8),
        torch.empty((128, 8), dtype=torch.uint8),
    )
    _, _, kw_odd = launches[-1]
    assert kw_odd["VEC_Q"] is False and kw_odd["VEC_SF"] is False
    assert kw_odd["ALIGN16_Q"] is False

    # 4) num_tokens == 0 skips launch; non-contiguous last dim fails loudly.
    before = len(launches)
    sm12x_mod.scatter_prequant_nvfp4(
        torch.empty((0, packed_k), dtype=torch.uint8),
        torch.empty((0, sf_k), dtype=torch.uint8),
        torch.empty((0, top_k), dtype=torch.int32),
        torch.empty((0, top_k), dtype=torch.int32),
        torch.empty((0, packed_k), dtype=torch.uint8),
        torch.empty((0, sf_k), dtype=torch.uint8),
    )
    assert len(launches) == before
    with pytest.raises(AssertionError, match="contiguous last dim"):
        sm12x_mod.scatter_prequant_nvfp4(
            torch.zeros((packed_k, 2), dtype=torch.uint8).t(),
            torch.zeros((2, sf_k), dtype=torch.uint8),
            torch.zeros((2, top_k), dtype=torch.int32),
            torch.zeros((2, top_k), dtype=torch.int32),
            torch.empty((2 * top_k, packed_k), dtype=torch.uint8),
            torch.empty((128, sf_k), dtype=torch.uint8),
        )

    # 5) `uses_scatter_input` matches TMA crossover across EP1 and EP8.
    experts_ep1, _ = _make_sm12x_warmup_layer(e_local=384, topk=6, ep_size=1)
    assert experts_ep1.uses_scatter_input(0) is True
    assert experts_ep1.uses_scatter_input(4095) is False
    assert experts_ep1.uses_scatter_input(4096) is True

    experts_ep8, _ = _make_sm12x_warmup_layer(e_local=48, topk=6, ep_size=8)
    assert experts_ep8.uses_scatter_input(4094) is False
    assert experts_ep8.uses_scatter_input(4095) is True

    # 6) `apply` passes strided views zero-copy when gather=False, and makes
    #    contiguous inputs when gather=True.
    experts_small, _ = _make_sm12x_warmup_layer(
        e_local=4, topk=2, hidden_dim=256, inter_dim=128
    )
    fc1_seen: list[tuple[bool, bool, int, int]] = []
    gather_flag = [False]

    class _Act:
        Swiglu = "swiglu"
        Situ = "situ"
        Relu2 = "relu2"

    fc1_mod = types.SimpleNamespace(
        ActivationType=_Act,
        out_sf_shape=lambda total_pairs, inter, _e: (total_pairs, inter // 16),
        select_tactic=lambda **_kw: (
            ((32, 128, 128), True) if gather_flag[0] else ((128, 128, 128), False)
        ),
        is_swapab=lambda _tile: False,
        cute_dsl_sm12x_fc1_act_q1_nvfp4=lambda a_q, a_sf, *_a, **_kw: fc1_seen.append(
            (a_q.is_contiguous(), a_sf.is_contiguous(), a_q.data_ptr(), a_sf.data_ptr())
        ),
    )
    fc2_mod = types.SimpleNamespace(
        select_tile=lambda **_kw: (128, 128, 128),
        is_swapab=lambda _tile: False,
        cute_dsl_sm12x_fc2_finalize_nvfp4=lambda *_a, **_kw: None,
    )
    q0_mod = types.SimpleNamespace(
        Nvfp4RouteMetaWorkspace=lambda *a: a,
        Nvfp4DecodeRouteMetaWorkspace=lambda *a: a,
        nvfp4_route_meta_triton=lambda *_a, **_kw: None,
        build_nvfp4_worklist=lambda *_a, **_kw: None,
        compute_padded_offset=lambda total_pairs, _e, _a: total_pairs,
    )
    monkeypatch.setattr(sm12x_mod, "_sm12x_modules", lambda: (fc1_mod, fc2_mod, q0_mod))
    monkeypatch.setattr(sm12x_mod, "dbo_enabled", lambda: False)

    m_s, h_s, inter_s, e_s, k_s = 5, 256, 128, 4, 2
    rb_s = row_bytes(h_s, k_s)
    packed_s = torch.zeros((m_s, rb_s), dtype=torch.uint8)
    strided_q = packed_s[:, : h_s // 2]
    strided_sf = packed_s[:, h_s // 2 : h_s // 2 + h_s // 16].view(torch.float8_e4m3fn)
    assert not strided_q.is_contiguous() and not strided_sf.is_contiguous()

    ws13_shape, ws2_shape, _ = experts_small.workspace_shapes(
        m_s, 2 * inter_s, h_s // 2, k_s, e_s, e_s, None, MoEActivation.SILU
    )
    w1 = torch.zeros((e_s, 2 * inter_s, h_s // 2), dtype=torch.uint8)
    w2 = torch.zeros((e_s, h_s, inter_s // 2), dtype=torch.uint8)
    topk_w = torch.full((m_s, k_s), 0.5, dtype=torch.float32)
    topk_i = torch.zeros((m_s, k_s), dtype=torch.int32)
    ws13 = torch.zeros(ws13_shape, dtype=torch.bfloat16)
    ws2 = torch.zeros(ws2_shape, dtype=torch.bfloat16)
    out = torch.zeros((m_s, h_s), dtype=torch.bfloat16)

    launches.clear()
    gather_flag[0] = False
    experts_small.apply(
        out,
        strided_q,
        w1,
        w2,
        topk_w,
        topk_i,
        MoEActivation.SILU,
        e_s,
        None,
        strided_sf,
        None,
        ws13,
        ws2,
        None,
        False,
    )
    assert len(launches) == 1
    seen_q, seen_sf = launches[0][1][0], launches[0][1][1]
    assert isinstance(seen_q, torch.Tensor) and isinstance(seen_sf, torch.Tensor)
    assert seen_q.data_ptr() == strided_q.data_ptr()
    assert seen_sf.data_ptr() == strided_sf.data_ptr()
    assert seen_q.stride(0) == rb_s and seen_sf.stride(0) == rb_s

    gather_flag[0] = True
    fc1_seen.clear()
    experts_small.apply(
        out,
        strided_q,
        w1,
        w2,
        topk_w,
        topk_i,
        MoEActivation.SILU,
        e_s,
        None,
        strided_sf,
        None,
        ws13,
        ws2,
        None,
        False,
    )
    assert fc1_seen == [
        (True, True, fc1_seen[0][2], fc1_seen[0][3]),
    ]


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("num_tokens", "top_k", "packed_k", "sf_k", "stride_pad"),
    [
        (1, 6, 128, 16, 0),  # contiguous M=1
        (7, 6, 128, 16, 48),  # zero-copy strided 16B aligned (row_bytes=192)
        (5, 7, 128, 16, 4),  # 4B-aligned non-16B-aligned stride (ALIGN16_Q=False)
        (4, 3, 19, 7, 3),  # non-4-aligned byte fallback (VEC_Q=VEC_SF=False)
        (6, 1, 256, 32, 32),  # top_k=1, multi-block
    ],
)
def test_scatter_prequant_nvfp4_kernel_bit_exact_via_triton_interpreter(
    num_tokens: int,
    top_k: int,
    packed_k: int,
    sf_k: int,
    stride_pad: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Execute the real `_scatter_prequant_nvfp4_kernel` via Triton's CPU
    interpreter across contiguous, zero-copy strided, 4B-aligned, byte-fallback,
    masked `dst_row < 0`, and multi-128-tile `sf_dst_rows` layouts."""
    triton_interp = pytest.importorskip("triton.runtime.interpreter")
    triton_lang = pytest.importorskip("triton.language")

    from vllm.model_executor.layers.fused_moe.experts import (
        flashinfer_cutedsl_sm12x_moe as sm12x_mod,
    )

    raw_fn = getattr(
        sm12x_mod._scatter_prequant_nvfp4_kernel,
        "fn",
        sm12x_mod._scatter_prequant_nvfp4_kernel,
    )
    monkeypatch.setattr(sm12x_mod, "tl", triton_lang)
    monkeypatch.setattr(
        sm12x_mod,
        "_scatter_prequant_nvfp4_kernel",
        triton_interp.InterpretedFunction(raw_fn),
    )

    g = torch.Generator().manual_seed(300 + num_tokens * 31 + top_k * 7 + packed_k)
    sf_col_tiles = (sf_k + 3) // 4
    row_stride = packed_k + sf_k + stride_pad
    raw = torch.randint(
        0, 256, (num_tokens, row_stride), generator=g, dtype=torch.uint8
    )
    x_q = raw[:, :packed_k]
    x_sf = raw[:, packed_k : packed_k + sf_k]

    dst_rows = torch.full((num_tokens, top_k), -1, dtype=torch.int32)
    sf_dst_rows = torch.full((num_tokens, top_k), -1, dtype=torch.int32)
    cur = 0
    for tok in range(num_tokens):
        # Leave one middle token completely masked when num_tokens >= 4 to
        # exercise the all-negative early exit path.
        if num_tokens >= 4 and tok == num_tokens // 2:
            continue
        for k in range(top_k):
            if (tok + k) % 3 == 1 and num_tokens > 1 and top_k > 1:
                continue
            dst_rows[tok, k] = cur
            # Spread across multiple 128-row tiles, 32-row blocks, and groups.
            sf_dst_rows[tok, k] = (cur // 5) * 128 + ((cur * 37 + 11) % 128)
            cur += 1

    total_pairs = max(cur, num_tokens * top_k)
    max_sf_row = int(sf_dst_rows.max().item()) if cur > 0 else 0
    padded_rows = ((max_sf_row + 128) // 128) * 128

    q_init = torch.full((total_pairs, packed_k), 0xA5, dtype=torch.uint8)
    sf_init = torch.full((padded_rows, sf_col_tiles * 4), 0x5A, dtype=torch.uint8)
    q_ref, sf_ref = _scatter_prequant_nvfp4_ref(
        x_q, x_sf, dst_rows, sf_dst_rows, q_init, sf_init, sf_col_tiles
    )

    q_out = q_init.clone()
    sf_out = sf_init.clone()
    sm12x_mod.scatter_prequant_nvfp4(
        x_q,
        x_sf,
        dst_rows,
        sf_dst_rows,
        q_out,
        sf_out,
        sf_col_tiles=sf_col_tiles,
    )
    assert torch.equal(q_out, q_ref)
    assert torch.equal(sf_out, sf_ref)

    # Cross-check swizzled scale tile against `_swizzle_blockscale_cpu` for
    # every written `sf_dst_row` when `sf_k % 4 == 0`.
    if sf_k % 4 == 0 and cur > 0:
        unswizzled = _unswizzle_blockscale_cpu(
            sf_out.unsqueeze(0), padded_rows, sf_k
        ).squeeze(0)
        for tok in range(num_tokens):
            for k in range(top_k):
                if int(dst_rows[tok, k].item()) >= 0:
                    sd = int(sf_dst_rows[tok, k].item())
                    assert torch.equal(unswizzled[sd], x_sf[tok])
