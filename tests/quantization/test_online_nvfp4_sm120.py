# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for online per-token NVFP4 (W4A4) MoE on SM120 via Humming."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.quantization import QuantizationConfigArgs
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    BatchedHummingGroupedExperts,
    HummingGroupedExperts,
    HummingIndexedExperts,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import ExpertTokensMetadata
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
    NvFp4MoeBackend,
    convert_to_nvfp4_moe_kernel_format,
    make_nvfp4_moe_quant_config,
    select_nvfp4_moe_backend,
)
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptNvFp4Config,
    ModelOptNvFp4FusedMoE,
)
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.model_executor.layers.quantization.online.nvfp4 import (
    Nvfp4OnlineMoEMethod,
    _quantize_moe_weight_to_nvfp4,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kNvfp4Dynamic,
    kNvfp4DynamicToken,
    kNvfp4Static,
)
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_humming
from vllm.v1.worker.workspace import init_workspace_manager

IS_SM120_WITH_HUMMING = (
    current_platform.is_cuda()
    and current_platform.is_device_capability_family(120)
    and has_humming()
)
L45_TARGETS = {r"re:^model\.layers\.45\.mlp\.experts$": "nvfp4_per_token"}


def _make_moe_config(
    *,
    num_experts: int = 288,
    num_local_experts: int = 72,
    ep_size: int = 4,
    dp_size: int = 1,
    all2all_backend: str = "allgather_reducescatter",
    enable_eplb: bool = False,
    moe_backend: str = "auto",
) -> FusedMoEConfig:
    p_cfg = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=dp_size,
        dp_rank=0,
        ep_size=ep_size,
        ep_rank=0,
        sp_size=1,
        use_ep=ep_size > 1,
        all2all_backend=all2all_backend,
        enable_eplb=enable_eplb,
    )
    return FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=8,
        hidden_dim=4096,
        intermediate_size=2048,
        num_local_experts=num_local_experts,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device="cuda",
        routing_method=RoutingMethodType.Renormalize,
        moe_parallel_config=p_cfg,
        in_dtype=torch.bfloat16,
        moe_backend=moe_backend,
    )


def _ref_swiglu_moe_fp32(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    inter = w2.shape[2]
    x_f = x.float()
    out = torch.zeros_like(x_f)
    for e in range(w13.shape[0]):
        mask = topk_ids == e
        if mask.any():
            tok_idx, k_idx = mask.nonzero(as_tuple=True)
            h13 = x_f[tok_idx] @ w13[e].float().t()
            ye = (F.silu(h13[:, :inter]) * h13[:, inter:]) @ w2[e].float().t()
            out.index_add_(
                0, tok_idx, ye * topk_weights[tok_idx, k_idx].float().unsqueeze(-1)
            )
    return out


def test_humming_executed_activation_key_nvfp4_per_token(monkeypatch) -> None:
    monkeypatch.delenv("VLLM_HUMMING_INPUT_QUANT_CONFIG", raising=False)
    executed = HummingGroupedExperts.executed_activation_key

    monkeypatch.setattr(
        current_platform, "is_device_capability_family", lambda f: f == 120
    )
    assert executed(kNvfp4Static, kNvfp4DynamicToken) == kNvfp4DynamicToken
    assert executed(kNvfp4Static, kNvfp4Dynamic) is None
    assert executed(kNvfp4Static, None) is None

    monkeypatch.setattr(
        current_platform, "is_device_capability_family", lambda f: f == 90
    )
    assert executed(kNvfp4Static, kNvfp4DynamicToken) is None


class _FakeHummingInputSchema:
    """Humming's input schema, reduced to the config it is built from."""

    def __init__(self, **config) -> None:
        self.config = config

    @classmethod
    def from_config(cls, config: dict) -> "_FakeHummingInputSchema":
        return cls(**config)


@pytest.mark.parametrize(
    ("capability", "use_a16", "per_token", "env_cfg", "expected", "warns"),
    [
        # W4A4 checkpoint, nothing requested (6000D GLM decode): W4A16.
        (120, False, False, None, "bf16", True),
        # PRO 6000 DSv4.1 decode: the env skips the experts, W4A16.
        (120, False, False, '{"ignore": ["experts"]}', "bf16", False),
        # An input schema in the env is an explicit W4A8 request.
        (120, False, False, '{"dtype": "float8e4m3"}', "float8e4m3", False),
        # quantization_config.moe.activation=nvfp4_per_token runs W4A4 and
        # takes precedence over the env.
        (120, False, True, None, "nvfp4_per_token", False),
        (120, False, True, '{"ignore": ["experts"]}', "nvfp4_per_token", False),
        # W4A16 checkpoint or nvfp4_weight_only.
        (120, True, False, None, "bf16", False),
        (100, False, False, None, "bf16", False),
    ],
)
def test_humming_nvfp4_activation_is_explicit(
    monkeypatch, capability, use_a16, per_token, env_cfg, expected, warns
) -> None:
    """The activation precision of SM120 Humming NVFP4 MoE comes from explicit
    configuration; a W4A4 checkpoint defaults to W4A16 with a warning."""
    import vllm.utils.humming as humming_facade
    from vllm.model_executor.layers.fused_moe.oracle import nvfp4 as nvfp4_oracle
    from vllm.model_executor.layers.quantization.utils import humming
    from vllm.model_executor.layers.quantization.utils.humming import moe

    monkeypatch.setattr(
        current_platform, "is_device_capability_family", lambda f: f == capability
    )
    if env_cfg is None:
        monkeypatch.delenv("VLLM_HUMMING_INPUT_QUANT_CONFIG", raising=False)
    else:
        monkeypatch.setenv("VLLM_HUMMING_INPUT_QUANT_CONFIG", env_cfg)
    monkeypatch.setitem(
        humming_facade.__dict__, "HummingInputSchema", _FakeHummingInputSchema
    )
    monkeypatch.setitem(
        humming_facade.__dict__,
        "BaseWeightSchema",
        Mock(from_config=Mock(return_value=None)),
    )
    monkeypatch.setattr(
        humming,
        "quant_key_to_input_schema",
        lambda key: _FakeHummingInputSchema(key=key),
    )
    resolved: dict = {}

    def convert(layer, *, quant_config, input_schema, allow_input_schema_fallback):
        # The real schema resolution, which consults the env when the layer's
        # request leaves the schema open.
        _, resolved["schema"], _, resolved["allow_fallback"] = (
            moe._resolve_moe_schemas_and_sublayers(
                layer,
                quant_config=quant_config,
                sublayer_configs={},
                input_schema=input_schema,
                allow_input_schema_fallback=allow_input_schema_fallback,
            )
        )

    monkeypatch.setattr(humming, "convert_to_humming_moe_kernel_format", convert)
    logger = Mock()
    monkeypatch.setattr(nvfp4_oracle, "logger", logger)

    layer = SimpleNamespace(
        layer_name="model.layers.3.ffn.experts",
        **{
            f"{w}_{name}": torch.empty(1)
            for w in ("w13", "w2")
            for name in ("weight", "weight_scale", "weight_scale_2")
        },
    )
    convert_to_nvfp4_moe_kernel_format(
        nvfp4_backend=NvFp4MoeBackend.HUMMING,
        layer=layer,
        w13=layer.w13_weight,
        w13_scale=layer.w13_weight_scale,
        w13_scale_2=layer.w13_weight_scale_2,
        a13_scale=None,
        w2=layer.w2_weight,
        w2_scale=layer.w2_weight_scale,
        w2_scale_2=layer.w2_weight_scale_2,
        a2_scale=None,
        is_act_and_mul=True,
        use_a16=use_a16,
        per_token_activation=per_token,
    )

    config = resolved["schema"].config
    if "key" in config:
        assert config["key"] == kNvfp4DynamicToken
        actual = "nvfp4_per_token"
    else:
        actual = config.get("dtype", "bf16")
    assert actual == expected
    assert logger.warning_once.called is warns
    if per_token:
        assert resolved["allow_fallback"] is False
    if env_cfg is None:
        # The experts report the activations they are converted for.
        requested = (
            None if use_a16 else kNvfp4DynamicToken if per_token else kNvfp4Dynamic
        )
        executed = HummingIndexedExperts.executed_activation_key(
            kNvfp4Static, requested
        )
        assert (executed is None) == (actual == "bf16")


def test_nvfp4_per_token_rejects_non_blackwell(monkeypatch) -> None:
    monkeypatch.setattr(
        current_platform, "is_device_capability_family", lambda f: f == 90
    )
    moe = _make_moe_config(num_experts=4, num_local_experts=4, ep_size=1)
    with pytest.raises(ValueError, match="SM100 or SM120"):
        Nvfp4OnlineMoEMethod(moe=moe, activation_quant_key=kNvfp4DynamicToken)


@pytest.mark.skipif(not IS_SM120_WITH_HUMMING, reason="Requires SM120 + Humming.")
def test_nvfp4_per_token_backend_selection_sm120(monkeypatch) -> None:
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", "1")
    monkeypatch.delenv("VLLM_HUMMING_INPUT_QUANT_CONFIG", raising=False)

    with set_current_vllm_config(VllmConfig()):
        monkeypatch.setenv("VLLM_HUMMING_MOE_GEMM_TYPE", "auto")
        prefill_cfg = _make_moe_config(
            ep_size=4, num_local_experts=72, moe_backend="auto"
        )
        assert select_nvfp4_moe_backend(
            prefill_cfg, kNvfp4Static, kNvfp4DynamicToken
        ) == (
            NvFp4MoeBackend.HUMMING,
            HummingGroupedExperts,
        )

        monkeypatch.setenv("VLLM_HUMMING_MOE_GEMM_TYPE", "indexed")
        assert select_nvfp4_moe_backend(
            prefill_cfg, kNvfp4Static, kNvfp4DynamicToken
        ) == (
            NvFp4MoeBackend.HUMMING,
            HummingIndexedExperts,
        )

        # Checkpoint NVFP4 (L1-44) stays on FlashInfer CUTLASS.
        assert (
            select_nvfp4_moe_backend(prefill_cfg, kNvfp4Static, kNvfp4Dynamic)[0]
            == NvFp4MoeBackend.FLASHINFER_CUTLASS
        )

        # Decode EP12 (humming + flashinfer_rdma + EPLB).
        monkeypatch.setenv("VLLM_HUMMING_MOE_GEMM_TYPE", "auto")
        decode_cfg = _make_moe_config(
            ep_size=12,
            dp_size=3,
            num_local_experts=25,
            all2all_backend="flashinfer_rdma",
            enable_eplb=True,
            moe_backend="humming",
        )
        assert select_nvfp4_moe_backend(
            decode_cfg, kNvfp4Static, kNvfp4DynamicToken
        ) == (
            NvFp4MoeBackend.HUMMING,
            BatchedHummingGroupedExperts,
        )


@pytest.mark.skipif(not IS_SM120_WITH_HUMMING, reason="Requires SM120 + Humming.")
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_modelopt_nvfp4_targets_layer45_nvfp4_per_token(monkeypatch) -> None:
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", "1")
    with set_current_vllm_config(VllmConfig()):
        quant_cfg = ModelOptNvFp4Config(
            is_checkpoint_nvfp4_serialized=True, exclude_modules=["*layers.45*"]
        )
        quant_cfg.online_quantization_config = OnlineQuantizationConfig(
            QuantizationConfigArgs(targets=L45_TARGETS)
        )
        common = dict(
            num_experts=4,
            top_k=2,
            hidden_size=256,
            intermediate_size=256,
            params_dtype=torch.bfloat16,
            quant_config=quant_cfg,
        )
        l44 = FusedMoEFactory(
            **common, prefix="model.layers.44.mlp.experts"
        ).routed_experts
        l45 = FusedMoEFactory(
            **common, prefix="model.layers.45.mlp.experts"
        ).routed_experts
        assert isinstance(l44.quant_method, ModelOptNvFp4FusedMoE)
        assert l44.quant_method.nvfp4_backend == NvFp4MoeBackend.FLASHINFER_CUTLASS
        assert isinstance(l45.quant_method, Nvfp4OnlineMoEMethod)
        assert l45.quant_method.activation_quant_key == kNvfp4DynamicToken
        assert l45.quant_method.nvfp4_backend == NvFp4MoeBackend.HUMMING


@pytest.mark.skipif(not IS_SM120_WITH_HUMMING, reason="Requires SM120 + Humming.")
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
@pytest.mark.parametrize("gemm_type", ["grouped_contiguous", "indexed"])
@torch.inference_mode()
def test_online_nvfp4_per_token_sm120_numeric_eplb_reload_cudagraph(
    gemm_type: str, monkeypatch
) -> None:
    from vllm.utils.humming import InputQuantizationMode
    from vllm.utils.humming import dtypes as h_dtypes

    monkeypatch.setenv("VLLM_HUMMING_MOE_GEMM_TYPE", gemm_type)
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", "1")
    init_workspace_manager(torch.device("cuda"))
    vllm_config = VllmConfig()

    e_num, top_k, hidden, inter = 4, 2, 512, 256
    torch.manual_seed(0)
    w13_bf16 = (
        torch.randn(e_num, 2 * inter, hidden, dtype=torch.bfloat16, device="cuda")
        * 0.05
    )
    w2_bf16 = (
        torch.randn(e_num, hidden, inter, dtype=torch.bfloat16, device="cuda") * 0.05
    )

    with set_current_vllm_config(vllm_config), set_forward_context(None, vllm_config):
        online_cfg = OnlineQuantizationConfig(
            QuantizationConfigArgs(targets=L45_TARGETS)
        )
        layer = FusedMoEFactory(
            num_experts=e_num,
            top_k=top_k,
            hidden_size=hidden,
            intermediate_size=inter,
            params_dtype=torch.bfloat16,
            quant_config=online_cfg,
            prefix="model.layers.45.mlp.experts",
        ).routed_experts
        method = layer.quant_method
        assert isinstance(method, Nvfp4OnlineMoEMethod)
        assert method.nvfp4_backend == NvFp4MoeBackend.HUMMING and method.supports_eplb

        layer.w13_weight = torch.nn.Parameter(w13_bf16.clone(), requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2_bf16.clone(), requires_grad=False)
        method.process_weights_after_loading(layer)

        for sub in ("w13", "w2"):
            assert layer.input_schemas[sub].a_dtype == h_dtypes.float4e2m1
            assert (
                layer.input_schemas[sub].input_quant_mode
                == InputQuantizationMode.DynamicGroupToken
            )
        assert layer.w13_input_scale is None and layer.w2_input_scale is None

        eplb_weights = layer.get_expert_weights()
        assert len(eplb_weights) >= 6
        assert all(w.shape[0] == e_num and w.is_contiguous() for w in eplb_weights)

        m = 64
        topv, topk_ids = torch.topk(torch.randn(m, e_num, device="cuda"), top_k, dim=-1)
        topk_ids, topk_weights = topk_ids.to(torch.int32), F.softmax(topv, dim=-1)
        for scale in (1.0, 50.0):
            x = torch.randn(m, hidden, dtype=torch.bfloat16, device="cuda") * scale
            out = layer.forward_modular(x, topk_weights, topk_ids)
            assert isinstance(out, torch.Tensor)
            ref = _ref_swiglu_moe_fp32(x, w13_bf16, w2_bf16, topk_ids, topk_weights)
            assert (
                F.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0) >= 0.97
            )

        x_buf = torch.randn(m, hidden, dtype=torch.bfloat16, device="cuda")
        _ = layer.forward_modular(x_buf, topk_weights, topk_ids)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_out = layer.forward_modular(x_buf, topk_weights, topk_ids)
        assert isinstance(graph_out, torch.Tensor)
        x_buf.normal_()
        eager_raw = layer.forward_modular(x_buf, topk_weights, topk_ids)
        assert isinstance(eager_raw, torch.Tensor)
        eager_out = eager_raw.clone()
        graph.replay()
        torch.accelerator.synchronize()
        assert torch.equal(graph_out, eager_out)

        orig_kernel = method.moe_kernel
        method._quantize_weights(layer, -w13_bf16, w2_bf16)
        method._setup_kernel(layer)
        assert method.moe_kernel is orig_kernel
        reloaded = layer.forward_modular(x_buf, topk_weights, topk_ids)
        assert isinstance(reloaded, torch.Tensor)
        ref_new = _ref_swiglu_moe_fp32(
            x_buf, -w13_bf16, w2_bf16, topk_ids, topk_weights
        )
        assert (
            F.cosine_similarity(reloaded.float().flatten(), ref_new.flatten(), dim=0)
            >= 0.97
        )


@pytest.mark.skipif(not IS_SM120_WITH_HUMMING, reason="Requires SM120 + Humming.")
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
@torch.inference_mode()
def test_online_nvfp4_per_token_sm120_batched_decode_cudagraph(monkeypatch) -> None:
    """Decode path (BatchedHummingGroupedExperts + CUDA Graph) runs W4A4 per-token."""
    from vllm.utils.humming import InputQuantizationMode
    from vllm.utils.humming import dtypes as h_dtypes

    monkeypatch.setenv("VLLM_HUMMING_MOE_GEMM_TYPE", "grouped_masked")
    vllm_config = VllmConfig()
    e_local, hidden, inter, top_k, cap = 4, 512, 256, 2, 32

    torch.manual_seed(1)
    w13_bf16 = (
        torch.randn(e_local, 2 * inter, hidden, dtype=torch.bfloat16, device="cuda")
        * 0.05
    )
    w2_bf16 = (
        torch.randn(e_local, hidden, inter, dtype=torch.bfloat16, device="cuda") * 0.05
    )

    with set_current_vllm_config(vllm_config), set_forward_context(None, vllm_config):
        layer = FusedMoEFactory(
            num_experts=e_local,
            top_k=top_k,
            hidden_size=hidden,
            intermediate_size=inter,
            params_dtype=torch.bfloat16,
            prefix="model.layers.45.mlp.experts",
        ).routed_experts
        w13, w13_s, w13_s2 = _quantize_moe_weight_to_nvfp4(w13_bf16, 1)
        w2, w2_s, w2_s2 = _quantize_moe_weight_to_nvfp4(w2_bf16, 1)
        for name, t in (
            ("w13_weight", w13),
            ("w13_weight_scale", w13_s),
            ("w13_weight_scale_2", w13_s2),
            ("w2_weight", w2),
            ("w2_weight_scale", w2_s),
            ("w2_weight_scale_2", w2_s2),
        ):
            layer.register_parameter(name, torch.nn.Parameter(t, requires_grad=False))

        convert_to_nvfp4_moe_kernel_format(
            nvfp4_backend=NvFp4MoeBackend.HUMMING,
            layer=layer,
            w13=layer.w13_weight,
            w13_scale=layer.w13_weight_scale,
            w13_scale_2=layer.w13_weight_scale_2,
            a13_scale=None,
            w2=layer.w2_weight,
            w2_scale=layer.w2_weight_scale,
            w2_scale_2=layer.w2_weight_scale_2,
            a2_scale=None,
            is_act_and_mul=True,
            per_token_activation=True,
        )
        assert layer.input_schemas["w13"].a_dtype == h_dtypes.float4e2m1
        assert (
            layer.input_schemas["w13"].input_quant_mode
            == InputQuantizationMode.DynamicGroupToken
        )
        mqc = make_nvfp4_moe_quant_config(
            backend=NvFp4MoeBackend.HUMMING,
            w13_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            w13_scale_2=layer.w13_weight_scale_2,
            w2_scale_2=layer.w2_weight_scale_2,
            a13_scale=None,
            a2_scale=None,
            layer=layer,
        )
        experts = BatchedHummingGroupedExperts(
            layer.moe_config, mqc, max_num_tokens=cap, num_dispatchers=1
        )
        ws1_s, ws2_s, out_s = experts.workspace_shapes(
            cap, inter, hidden, top_k, e_local, e_local, None, MoEActivation.SILU
        )
        ws1, ws2 = (
            torch.empty(ws1_s, dtype=torch.bfloat16, device="cuda"),
            torch.empty(ws2_s, dtype=torch.bfloat16, device="cuda"),
        )
        out = torch.zeros(out_s, dtype=torch.bfloat16, device="cuda")
        x_b = torch.randn(e_local, cap, hidden, dtype=torch.bfloat16, device="cuda")
        ent = torch.tensor([8, 12, 4, 16], dtype=torch.int32, device="cuda")
        tk_ids = torch.zeros((cap, top_k), dtype=torch.int32, device="cuda")
        tk_w = torch.ones((cap, top_k), dtype=torch.float32, device="cuda") / top_k
        meta = ExpertTokensMetadata(expert_num_tokens=ent, expert_num_tokens_cpu=None)

        def run():
            experts.apply(
                output=out,
                hidden_states=x_b,
                w1=layer.w13_weight,
                w2=layer.w2_weight,
                topk_weights=tk_w,
                topk_ids=tk_ids,
                activation=MoEActivation.SILU,
                global_num_experts=e_local,
                expert_map=None,
                a1q_scale=None,
                a2_scale=None,
                workspace13=ws1,
                workspace2=ws2,
                expert_tokens_meta=meta,
                apply_router_weight_on_input=False,
            )

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        x_b.normal_()
        out.zero_()
        run()
        eager = out.clone()
        out.zero_()
        graph.replay()
        torch.accelerator.synchronize()

        outs, refs = [], []
        for e in range(e_local):
            n = int(ent[e].item())
            assert torch.equal(out[e, :n], eager[e, :n])
            h13 = x_b[e, :n].float() @ w13_bf16[e].float().t()
            refs.append(
                (F.silu(h13[:, :inter]) * h13[:, inter:]) @ w2_bf16[e].float().t()
            )
            outs.append(out[e, :n].float())
        assert (
            F.cosine_similarity(
                torch.cat(outs).flatten(), torch.cat(refs).flatten(), dim=0
            )
            >= 0.97
        )
