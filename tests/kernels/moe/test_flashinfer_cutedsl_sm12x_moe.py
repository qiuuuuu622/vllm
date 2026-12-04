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
            (_make_moe_config(inter_dim=192), kNvfp4Dynamic),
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
