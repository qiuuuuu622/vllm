# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for opt-in `VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ`.

Covers:
1. Default-OFF exact zero-diff behavior & env / `NOT_COMPILE_FACTORS` registration.
2. Exact stream/event fork-join ordering (`down_proj -> _quantize_mxfp8_packed_into`
   on `_down_proj_stream` || `gate -> router.select_experts` on main stream).
3. Single-invocation proof (`select_experts` and `_quantize_mxfp8_packed_into`
   each executed once, zero-copy `QuantizedActivation` handoff into
   `FlashInferRdmaPrepareAndFinalize._prepare`).
4. Bit-exact preservation of `renormalize`, `scoring_func`,
   `e_score_correction_bias`, `routed_scaling_factor`, `num_expert_group`,
   `topk_group`, `top_k`, `topk_indices_dtype`, and `is_padding`.
5. Fallback when dispatch dtype != raw MXFP8 (`bf16`, `nvfp4`, wire `fp8`,
   `dispatch_layout=None`), prefill (`num_tokens > 256`), monolithic / B300,
   `torch.compile`, `BreakableCUDAGraphCapture`, padding/LoRA/EPLB/third-party
   `routing_front`, and exception unwinding.
6. `#67` Rule #3 compliance: zero bare `is_current_stream_capturing()` in new
   paths and identical dispatch across eager, CUDA Graph warmup, and capture.
"""

from __future__ import annotations

import ast
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import vllm.envs as envs
import vllm.forward_context as forward_context
from vllm.config import CUDAGraphMode
from vllm.envs_compile_factors import COMPILE_FACTORS, NOT_COMPILE_FACTORS
from vllm.forward_context import (
    ForwardContext,
    cudagraph_capture_warmup,
)
from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutedScaleMode,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize import (
    flashinfer_rdma as fi_rdma,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
    FlashInferRdmaPrepareAndFinalize,
)
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
    GroupedTopKRouter,
)
from vllm.model_executor.layers.fused_moe.router.routing_simulator_router import (
    RoutingSimulatorRouter,
)
from vllm.model_executor.layers.fused_moe.router.zero_expert_router import (
    ZeroExpertRouter,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.kimi_k3.nvidia import model as k3_model
from vllm.models.kimi_k3.nvidia.latent_moe_runner import LatentMoERunner
from vllm.models.kimi_k3.nvidia.model import KimiMoE, _OverlapRoutingFront

_VLLM_ROOT = Path(__file__).resolve().parents[3]


class _FakeCudaTensor(torch.Tensor):
    """CPU-backed tensor advertising `is_cuda=True` for unit tests."""

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True

    def record_stream(self, stream: Any) -> None:  # type: ignore[override]
        return None


def _as_fake_cuda(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(_FakeCudaTensor)


class _TraceEvent:
    def __init__(self, name: str, log: list[str], stream_ref: list[str]) -> None:
        self.name = name
        self.log = log
        self.stream_ref = stream_ref

    def record(self, stream: Any = None) -> None:
        cur = self.stream_ref[0] if stream is None else getattr(stream, "name", "aux")
        self.log.append(f"{self.name}.record@{cur}")

    def wait(self, stream: Any = None) -> None:
        cur = self.stream_ref[0] if stream is None else getattr(stream, "name", "aux")
        self.log.append(f"{self.name}.wait@{cur}")


class _FakeStream:
    def __init__(self, name: str = "aux") -> None:
        self.name = name


class _SimRdmaBuffer:
    """Minimal FlashInfer RdmaMoeAlltoAll stand-in for CPU prepare/finalize."""

    def __init__(
        self,
        *,
        capacity: int = 64,
        hidden: int = 3584,
        num_experts: int = 32,
        dispatch_dtype: str = "raw",
        dispatch_layout: str | None = "mxfp8",
    ) -> None:
        self.capacity = capacity
        self.hidden = hidden
        self.num_experts = num_experts
        self.num_ranks = 1
        self.dispatch_dtype = dispatch_dtype
        self.dispatch_layout = dispatch_layout
        self.combine_dtype = "bf16"
        self.combine_reduction = "none"
        self.device = torch.device("cpu")
        self.dispatched: list[dict[str, Any]] = []

    def dispatch(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        x_scales: torch.Tensor | None = None,
        input_dtype: str = "bf16",
        output_dtype: str = "wire",
        nvfp4_global_scale: float | None = None,
        topk_weights: torch.Tensor | None = None,
        return_recv_hook: bool = False,
        out: Any = None,
        compact: bool = False,
    ) -> Any:
        self.dispatched.append(
            {
                "x": x.clone(),
                "x_ptr": x.data_ptr(),
                "x_scales": None if x_scales is None else x_scales.clone(),
                "x_scales_ptr": None if x_scales is None else x_scales.data_ptr(),
                "topk_ids": topk_ids.clone(),
                "input_dtype": input_dtype,
                "output_dtype": output_dtype,
                "topk_weights": None if topk_weights is None else topk_weights.clone(),
            }
        )
        m, h = x.shape
        counts = torch.zeros((self.num_experts,), dtype=torch.int32)
        wire_dtype = (
            torch.uint8
            if self.dispatch_dtype == "fp8" and x_scales is None
            else x.dtype
        )
        data_3d = torch.zeros((self.num_experts, m, h), dtype=wire_dtype)
        if wire_dtype == x.dtype:
            data_3d[0] = x
        scales_3d = (
            torch.zeros(
                (self.num_experts, m, x_scales.shape[-1]), dtype=x_scales.dtype
            )
            if x_scales is not None
            else torch.empty((self.num_experts, m, 0), dtype=torch.uint8)
        )
        if x_scales is not None:
            scales_3d[0] = x_scales
        return SimpleNamespace(
            data=data_3d,
            scales=scales_3d,
            counts=counts,
            handle=SimpleNamespace(tokens=m, hidden=h),
            recv_hook=(lambda: None) if return_recv_hook else None,
        )

    def combine(
        self,
        expert_out: torch.Tensor,
        handle: Any,
        *,
        out: torch.Tensor,
        topk_idx: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
        global_scale: torch.Tensor | None = None,
        return_recv_hook: bool = False,
        accumulate: bool = False,
    ) -> Any:
        # Deterministic output derived from dispatched activations + routing
        # so end-to-end 0-ULP parity checks validate every piece.
        last = self.dispatched[-1]
        x_f32 = last["x"].to(torch.float32)
        if last["x_scales"] is not None:
            sc_u8 = last["x_scales"].view(torch.uint8)
            exp = (sc_u8.to(torch.int32) << 23).view(torch.float32)
            x_f32 = (x_f32.view(x_f32.shape[0], -1, 32) * exp.unsqueeze(-1)).view_as(
                x_f32
            )
        w_sum = (
            topk_weights.to(torch.float32).sum(dim=-1, keepdim=True)
            if topk_weights is not None
            else torch.ones((x_f32.shape[0], 1), dtype=torch.float32)
        )
        id_mix = (
            topk_idx.to(torch.float32).sum(dim=-1, keepdim=True) * 1e-3
            if topk_idx is not None
            else 0.0
        )
        val = (x_f32 * (w_sum + id_mix)).to(out.dtype)
        if accumulate:
            out.add_(val)
        else:
            out.copy_(val)
        return SimpleNamespace(recv_hook=(lambda: None) if return_recv_hook else None)


class _DummyBatchedExperts(mk.FusedMoEExpertsModular):
    """Minimal modular BatchedExperts advertising `kMxfp8Dynamic`."""

    def __init__(self, moe_config: Any, quant_config: FusedMoEQuantConfig) -> None:
        super().__init__(
            moe_config, quant_config, max_num_tokens=256, num_dispatchers=1
        )
        self._lora_context = None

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
    def _supports_parallel_config(moe_parallel_config) -> bool:
        return True

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.BatchedExperts

    def input_quant_key(self):
        return kMxfp8Dynamic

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
        expert_tokens_meta,
        activation: MoEActivation,
    ):
        return (
            (local_num_experts, M, N),
            (local_num_experts, M, N // 2),
            (local_num_experts, M, K),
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
        expert_tokens_meta,
        apply_router_weight_on_input: bool,
    ):
        output.zero_()
        return None


def _build_kimi_moe_harness(
    *,
    hidden_size: int = 512,
    latent_size: int = 3584,
    num_experts: int = 32,
    top_k: int = 4,
    num_expert_group: int = 1,
    topk_group: int = 1,
    renormalize: bool = True,
    scoring_func: str = "sigmoid",
    routed_scaling_factor: float = 2.5,
    dispatch_dtype: str = "raw",
    dispatch_layout: str | None = "mxfp8",
    hidden_dim_override: int | None = None,
    is_monolithic: bool = False,
    apply_router_weight_on_input: bool = False,
    is_lora_enabled: bool = False,
    pcp_size: int = 1,
    do_naive_dispatch_combine: bool = False,
    stream_log: list[str] | None = None,
    stream_ref: list[str] | None = None,
    seed: int = 17,
) -> tuple[KimiMoE, _SimRdmaBuffer, list[str]]:
    torch.manual_seed(seed)
    log = stream_log if stream_log is not None else []
    cur_stream = stream_ref if stream_ref is not None else ["main"]

    moe = KimiMoE.__new__(KimiMoE)
    torch.nn.Module.__init__(moe)
    moe.use_mega_moe = False
    moe.use_latent_moe = True
    moe.moe_hidden_size = latent_size
    moe.moe_renormalize = renormalize
    moe.num_expert_group = num_expert_group
    moe.topk_group = topk_group
    moe.moe_router_activation_func = scoring_func
    moe.routed_scaling_factor = routed_scaling_factor
    moe.shared_experts = None
    moe._can_share_mxfp8_input = False
    moe._can_share_humming_mxfp8_input = False
    moe._can_down_proj_mxfp8_input = False
    moe._down_proj_stream = _FakeStream("aux")
    moe._down_proj_events = (
        _TraceEvent("ev0", log, cur_stream),
        _TraceEvent("ev1", log, cur_stream),
    )

    gate_w = torch.randn((num_experts, hidden_size), dtype=torch.float32) * 0.1
    bias = torch.randn((num_experts,), dtype=torch.float32) * 0.05

    class _Gate(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.e_score_correction_bias = torch.nn.Parameter(bias.clone())

        def forward(self, x: torch.Tensor):
            log.append(f"gate@{cur_stream[0]}")
            logits = torch.matmul(x.to(torch.float32), gate_w.t())
            return _as_fake_cuda(logits), None

    down_w = torch.randn((latent_size, hidden_size), dtype=torch.bfloat16) * 0.05

    class _DownProj(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            log.append(f"down_proj@{cur_stream[0]}")
            out = torch.matmul(x.to(torch.bfloat16), down_w.t())
            return _as_fake_cuda(out), None

    up_w = torch.randn((hidden_size, latent_size), dtype=torch.bfloat16) * 0.05

    class _UpXform(torch.nn.Module):
        reduce_commutative = True
        accumulates_residual = False

        def forward(self, x: torch.Tensor):
            return torch.matmul(x.to(torch.bfloat16), up_w.t())

    moe.gate = _Gate()
    moe.routed_expert_down_proj = _DownProj()
    moe.routed_output_transform = _UpXform()

    buf = _SimRdmaBuffer(
        capacity=256,
        hidden=latent_size,
        num_experts=num_experts,
        dispatch_dtype=dispatch_dtype,
        dispatch_layout=dispatch_layout,
    )
    pf = FlashInferRdmaPrepareAndFinalize(
        buffers=buf,
        max_tokens_per_rank=256,
        num_dispatchers=1,
    )
    moe_parallel_config = FusedMoEParallelConfig(
        tp_size=1,
        pcp_size=pcp_size,
        dp_size=2 if do_naive_dispatch_combine else 1,
        ep_size=1,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=1,
        use_ep=True,
        all2all_backend="flashinfer_rdma",
        enable_eplb=False,
    )
    moe_config = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=top_k,
        hidden_dim=latent_size if hidden_dim_override is None else hidden_dim_override,
        hidden_dim_unpadded=latent_size,
        intermediate_size=8,
        intermediate_size_per_partition=8,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.DeepSeekV3,
        moe_parallel_config=moe_parallel_config,
        in_dtype=torch.bfloat16,
        max_num_tokens=256,
        is_lora_enabled=is_lora_enabled,
    )
    quant_config = FUSED_MOE_UNQUANTIZED_CONFIG
    fused_experts = _DummyBatchedExperts(moe_config, quant_config)
    moe_kernel = mk.FusedMoEKernel(pf, fused_experts)

    router = GroupedTopKRouter(
        top_k=top_k,
        global_num_experts=num_experts,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        renormalize=renormalize,
        scoring_func=scoring_func,
        routed_scaling_factor=routed_scaling_factor,
        e_score_correction_bias=moe.gate.e_score_correction_bias,
        skip_padding=True,
    )

    class _QuantMethod:
        def __init__(self) -> None:
            self.is_monolithic = is_monolithic
            self.moe_kernel = moe_kernel
            self.moe_quant_config = quant_config
            self.topk_indices_dtype = pf.topk_indices_dtype()
            self.skip_forward_padding = True
            self.has_unpadded_output = False
            self.supports_internal_mk = not do_naive_dispatch_combine
            self.mk_can_overlap_shared_experts = False
            self.mk_prefers_multi_stream_shared_experts = False

        def supports_accumulate_into_output(self) -> bool:
            return False

        def apply(
            self,
            *,
            layer,
            x,
            topk_weights,
            topk_ids,
            shared_experts,
            shared_experts_input,
            eplb_state=None,
            output=None,
            accumulate_output=False,
        ):
            return moe_kernel.apply(
                hidden_states=x,
                w1=layer.w13_weight,
                w2=layer.w2_weight,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=MoEActivation.SILU,
                global_num_experts=num_experts,
                expert_map=None,
                apply_router_weight_on_input=apply_router_weight_on_input,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
                eplb_state=eplb_state,
                output=output,
                accumulate_output=accumulate_output,
            )

    class _RoutedExperts(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.quant_method = _QuantMethod()
            self.apply_router_weight_on_input = apply_router_weight_on_input
            self.w13_weight = torch.empty((num_experts, 16, latent_size))
            self.w2_weight = torch.empty((num_experts, latent_size, 8))
            self.activation = MoEActivation.SILU
            self.expert_map = None
            self.global_num_experts = num_experts

        def _ensure_moe_quant_config_init(self) -> None:
            return None

        def forward_modular(
            self,
            x,
            topk_weights,
            topk_ids,
            shared_experts=None,
            shared_experts_input=None,
            eplb_state=None,
            output=None,
            accumulate_output=False,
        ):
            return self.quant_method.apply(
                layer=self,
                x=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
                eplb_state=eplb_state,
                output=output,
                accumulate_output=accumulate_output,
            )

    runner = MoERunner.__new__(MoERunner)
    torch.nn.Module.__init__(runner)
    runner.moe_config = moe_config
    runner.router = router
    runner.routed_experts = _RoutedExperts()
    runner.routed_input_transform = None
    runner.routed_output_transform = moe.routed_output_transform
    runner.routed_scaling_factor = 1.0
    runner.routed_scale_mode = RoutedScaleMode.ROUTER
    runner.gate = None
    runner.shared_expert_gate = None
    runner.enable_dbo = False
    runner.routing_front = None
    runner._defer_last_combine_to_next_mhc = False
    runner._defer_wave_add_to_next_mhc = False
    runner._defer_chunk_combine_separate_shared_mode = 0
    runner._is_pre_engram_layer = False
    runner._fse_fuse_gate = False
    runner._combined_gate_weight = None
    runner._shared_experts = None
    runner.layer_name = "layers.0.block_sparse_moe.experts"
    runner._forward_entry = lambda h, r, s, i, _name, _unpad: runner._forward_impl(
        h, r, s, i
    )
    runner._single_output_forward_entry = runner._forward_entry
    moe.experts = runner
    return moe, buf, log


@contextmanager
def _patch_fake_cuda_runtime(
    monkeypatch: pytest.MonkeyPatch,
    stream_ref: list[str],
    *,
    is_padding: torch.Tensor | None = None,
):
    """Patch `torch.cuda.stream`, `ForwardContext`, and CPU MXFP8 quantizer."""

    @contextmanager
    def _fake_stream_ctx(s: Any):
        prev = stream_ref[0]
        stream_ref[0] = getattr(s, "name", "aux")
        try:
            yield
        finally:
            stream_ref[0] = prev

    from vllm.model_executor.layers.quantization.utils import (
        mxfp8_activation as mxfp8_act,
    )

    orig_quantize_rows = mxfp8_act.quantize_mxfp8_rows

    def _cpu_quantize_rows(x, codes=None, scales=None):
        # `_FakeCudaTensor` advertises `is_cuda=True`; run the bit-exact
        # PyTorch reference on its underlying CPU storage.
        return orig_quantize_rows(
            x.as_subclass(torch.Tensor),
            None if codes is None else codes.as_subclass(torch.Tensor),
            None if scales is None else scales.as_subclass(torch.Tensor),
        )

    fc = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        is_padding=is_padding,
    )
    monkeypatch.setattr(forward_context, "_forward_context", fc)
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
    monkeypatch.setattr(fi_rdma, "quantize_mxfp8_rows", _cpu_quantize_rows)
    monkeypatch.setattr(
        fi_rdma,
        "_dequantize_fp8_wire_batched",
        lambda x, scales, counts: x.to(torch.bfloat16),
    )
    monkeypatch.setattr(
        fi_rdma,
        "_dequantize_nvfp4_wire_batched",
        lambda x, scales, counts, gscale: x.to(torch.bfloat16),
    )
    monkeypatch.setattr(
        k3_model.current_platform, "is_cuda", lambda: False, raising=False
    )
    monkeypatch.setattr(
        forward_context,
        "current_platform",
        SimpleNamespace(is_current_stream_capturing=lambda: False),
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.router.grouped_topk_router."
        "current_platform.is_cuda",
        lambda: False,
    )
    yield


def test_env_default_off_and_not_compile_factors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = "VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ"
    monkeypatch.delenv(name, raising=False)
    assert name in envs.environment_variables
    assert name in NOT_COMPILE_FACTORS
    assert name not in COMPILE_FACTORS
    assert envs.VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ is False
    assert name not in envs.compile_factors()

    for truthy in ("1", "true", "TRUE", "yes", "on"):
        monkeypatch.setenv(name, truthy)
        assert envs.VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ is True
        assert name not in envs.compile_factors()

    for falsy in ("0", "false", "", "no", "off"):
        monkeypatch.setenv(name, falsy)
        assert envs.VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ is False

    # Static AST audit: zero undeclared env reads across all touched runtime files.
    upstream = frozenset(
        line.strip()
        for line in (_VLLM_ROOT / "tests/upstream_env_names.txt")
        .read_text()
        .splitlines()
        if line.strip() and not line.startswith("#")
    )
    declared = COMPILE_FACTORS.keys() | NOT_COMPILE_FACTORS.keys()
    read_calls = (
        "environ.get",
        "environ.setdefault",
        "environ.pop",
        "getenv",
        "is_set",
    )
    for rel in (
        "vllm/model_executor/layers/fused_moe/prepare_finalize/flashinfer_rdma.py",
        "vllm/models/kimi_k3/nvidia/latent_moe_runner.py",
        "vllm/models/kimi_k3/nvidia/model.py",
    ):
        tree = ast.parse((_VLLM_ROOT / rel).read_text())
        for node in ast.walk(tree):
            env_name: str | None = None
            if isinstance(node, ast.Attribute) and node.attr.isupper():
                base = node.value
                if (
                    isinstance(base, ast.Name)
                    and base.id in ("envs", "_envs", "vllm_envs")
                ) or (
                    isinstance(base, ast.Attribute)
                    and ast.unparse(base) == "vllm.envs"
                ):
                    env_name = node.attr
            elif (
                isinstance(node, ast.Call)
                and ast.unparse(node.func).endswith(read_calls)
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                env_name = node.args[0].value
            elif (
                isinstance(node, ast.Subscript)
                and ast.unparse(node.value).endswith("environ")
                and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)
            ):
                env_name = node.slice.value
            if env_name is not None:
                assert env_name in declared or env_name in upstream, (
                    f"Undeclared env read {env_name!r} in {rel}"
                )


def test_flashinfer_rdma_supports_prequantized_input_flag_gating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_buf = _SimRdmaBuffer(dispatch_dtype="raw", dispatch_layout="mxfp8")
    bf16_buf = _SimRdmaBuffer(dispatch_dtype="bf16", dispatch_layout=None)
    nvfp4_buf = _SimRdmaBuffer(dispatch_dtype="nvfp4", dispatch_layout=None)
    fp8_buf = _SimRdmaBuffer(dispatch_dtype="fp8", dispatch_layout=None)
    raw_no_layout = _SimRdmaBuffer(dispatch_dtype="raw", dispatch_layout=None)

    pf_mono_raw = FlashInferRdmaPrepareAndFinalize(
        buffers=raw_buf, max_tokens_per_rank=64, num_dispatchers=1
    )
    pf_mono_bf16 = FlashInferRdmaPrepareAndFinalize(
        buffers=bf16_buf, max_tokens_per_rank=64, num_dispatchers=1
    )
    pf_mono_nvfp4 = FlashInferRdmaPrepareAndFinalize(
        buffers=nvfp4_buf, max_tokens_per_rank=64, num_dispatchers=1
    )
    pf_mono_fp8 = FlashInferRdmaPrepareAndFinalize(
        buffers=fp8_buf, max_tokens_per_rank=64, num_dispatchers=1
    )
    pf_mono_no_layout = FlashInferRdmaPrepareAndFinalize(
        buffers=raw_no_layout, max_tokens_per_rank=64, num_dispatchers=1
    )
    pf_chunk_raw = FlashInferRdmaPrepareAndFinalize(
        buffers=(
            _SimRdmaBuffer(dispatch_dtype="raw", dispatch_layout="mxfp8"),
            _SimRdmaBuffer(dispatch_dtype="raw", dispatch_layout="mxfp8"),
        ),
        max_tokens_per_rank=64,
        num_dispatchers=1,
        chunk_pipeline=True,
    )
    pf_chunk_mixed = FlashInferRdmaPrepareAndFinalize(
        buffers=(
            _SimRdmaBuffer(dispatch_dtype="raw", dispatch_layout="mxfp8"),
            bf16_buf,
        ),
        max_tokens_per_rank=64,
        num_dispatchers=1,
        chunk_pipeline=True,
    )

    # Flag OFF -> exact zero-diff defaults.
    monkeypatch.setenv("VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ", "0")
    monkeypatch.setenv("VLLM_PREFILL_QUANT_FUSION", "0")
    assert pf_mono_raw.supports_prequantized_input() is False
    assert pf_chunk_raw.supports_prequantized_input() is False

    # Flag ON -> raw MXFP8 enabled, non-MXFP8 & mixed remain strictly False.
    monkeypatch.setenv("VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ", "1")
    assert pf_mono_raw.supports_prequantized_input() is True
    assert pf_chunk_raw.supports_prequantized_input() is True
    assert pf_mono_bf16.supports_prequantized_input() is False
    assert pf_mono_nvfp4.supports_prequantized_input() is False
    assert pf_mono_fp8.supports_prequantized_input() is False
    assert pf_mono_no_layout.supports_prequantized_input() is False
    assert pf_chunk_mixed.supports_prequantized_input() is False


def test_default_off_zero_diff_and_single_call_overlap_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream_ref = ["main"]
    log_off: list[str] = []
    moe_off, buf_off, _ = _build_kimi_moe_harness(
        stream_log=log_off, stream_ref=stream_ref, seed=123
    )
    log_on: list[str] = []
    moe_on, buf_on, _ = _build_kimi_moe_harness(
        stream_log=log_on, stream_ref=stream_ref, seed=123
    )

    torch.manual_seed(999)
    x = _as_fake_cuda(torch.randn((16, 512), dtype=torch.bfloat16))

    with _patch_fake_cuda_runtime(monkeypatch, stream_ref):
        # Count router.select_experts and quantize calls in both runs.
        counts = {
            "select_off": 0,
            "select_on": 0,
            "quant_into_on": 0,
            "quant_pack_on": 0,
        }

        orig_sel_off = moe_off.experts.router.select_experts

        def _spy_sel_off(*a, **kw):
            counts["select_off"] += 1
            log_off.append(f"select_experts@{stream_ref[0]}")
            return orig_sel_off(*a, **kw)

        monkeypatch.setattr(moe_off.experts.router, "select_experts", _spy_sel_off)

        monkeypatch.setenv("VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ", "0")
        out_off = moe_off(x)
        assert moe_off.experts.routing_front is None
        assert counts["select_off"] == 1
        # Baseline: gate on main, down_proj on aux, join, THEN select_experts on main.
        assert log_off == [
            "ev0.record@main",
            "gate@main",
            "ev0.wait@aux",
            "down_proj@aux",
            "ev1.record@aux",
            "ev1.wait@main",
            "select_experts@main",
        ]

        orig_sel_on = moe_on.experts.router.select_experts

        def _spy_sel_on(*a, **kw):
            counts["select_on"] += 1
            log_on.append(f"select_experts@{stream_ref[0]}")
            return orig_sel_on(*a, **kw)

        orig_quant_into = k3_model._quantize_mxfp8_packed_into
        quant_ptrs: dict[str, int] = {}

        def _spy_quant_into(inp, out_q, out_s):
            counts["quant_into_on"] += 1
            log_on.append(f"quantize_mxfp8@{stream_ref[0]}")
            quant_ptrs["x_q"] = out_q.data_ptr()
            quant_ptrs["x_scales"] = out_s.data_ptr()
            return orig_quant_into(inp, out_q, out_s)

        orig_quant_pack = fi_rdma._quantize_mxfp8_packed

        def _spy_quant_pack(inp):
            counts["quant_pack_on"] += 1
            return orig_quant_pack(inp)

        monkeypatch.setattr(moe_on.experts.router, "select_experts", _spy_sel_on)
        monkeypatch.setattr(k3_model, "_quantize_mxfp8_packed_into", _spy_quant_into)
        monkeypatch.setattr(fi_rdma, "_quantize_mxfp8_packed", _spy_quant_pack)

        monkeypatch.setenv("VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ", "1")
        out_on = moe_on(x)

        # Exact single invocation: neither topk nor quantize runs twice!
        assert counts["select_on"] == 1
        assert counts["quant_into_on"] == 1
        assert counts["quant_pack_on"] == 0

        # Exact fork/join stream ordering:
        # aux: down_proj -> quantize_mxfp8; main: gate -> select_experts -> join.
        assert log_on == [
            "ev0.record@main",
            "ev0.wait@aux",
            "down_proj@aux",
            "quantize_mxfp8@aux",
            "ev1.record@aux",
            "gate@main",
            "select_experts@main",
            "ev1.wait@main",
        ]

        # Zero-copy handoff into FlashInferRdmaPrepareAndFinalize._prepare!
        d_off = buf_off.dispatched[-1]
        d_on = buf_on.dispatched[-1]
        assert d_on["x_ptr"] == quant_ptrs["x_q"]
        assert d_on["x_scales_ptr"] == quant_ptrs["x_scales"]

        # 0-ULP bit-exact parity on every dispatched tensor and final output!
        assert torch.equal(d_on["x"].view(torch.uint8), d_off["x"].view(torch.uint8))
        assert torch.equal(d_on["x_scales"], d_off["x_scales"])
        assert torch.equal(d_on["topk_ids"], d_off["topk_ids"])
        assert torch.equal(out_on, out_off)


@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("scoring_func", ["sigmoid", "softmax"])
@pytest.mark.parametrize("routed_scaling_factor", [1.0, 2.5])
@pytest.mark.parametrize(
    ("num_expert_group", "topk_group"),
    [(1, 1), (4, 2)],
)
@pytest.mark.parametrize("with_padding_mask", [False, True])
def test_router_parameters_and_padding_mask_bit_exact(
    monkeypatch: pytest.MonkeyPatch,
    renormalize: bool,
    scoring_func: str,
    routed_scaling_factor: float,
    num_expert_group: int,
    topk_group: int,
    with_padding_mask: bool,
) -> None:
    stream_ref = ["main"]
    moe_off, buf_off, _ = _build_kimi_moe_harness(
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        renormalize=renormalize,
        scoring_func=scoring_func,
        routed_scaling_factor=routed_scaling_factor,
        stream_ref=stream_ref,
        seed=77,
    )
    moe_on, buf_on, _ = _build_kimi_moe_harness(
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        renormalize=renormalize,
        scoring_func=scoring_func,
        routed_scaling_factor=routed_scaling_factor,
        stream_ref=stream_ref,
        seed=77,
    )
    torch.manual_seed(314)
    x = _as_fake_cuda(torch.randn((8, 512), dtype=torch.bfloat16))
    pad_mask = torch.tensor(
        [False, False, False, False, False, True, True, True], dtype=torch.bool
    )

    with _patch_fake_cuda_runtime(
        monkeypatch, stream_ref, is_padding=pad_mask if with_padding_mask else None
    ):
        if with_padding_mask:
            monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "1")
        else:
            monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "0")

        monkeypatch.setenv("VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ", "0")
        out_off = moe_off(x)

        monkeypatch.setenv("VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ", "1")
        out_on = moe_on(x)

    assert torch.equal(
        buf_on.dispatched[-1]["topk_ids"], buf_off.dispatched[-1]["topk_ids"]
    )
    assert torch.equal(
        buf_on.dispatched[-1]["x"].view(torch.uint8),
        buf_off.dispatched[-1]["x"].view(torch.uint8),
    )
    assert torch.equal(
        buf_on.dispatched[-1]["x_scales"], buf_off.dispatched[-1]["x_scales"]
    )
    assert torch.equal(out_on, out_off)
    if with_padding_mask:
        assert (buf_on.dispatched[-1]["topk_ids"][5:] == -1).all()


@pytest.mark.parametrize(
    ("dispatch_dtype", "dispatch_layout"),
    [
        ("bf16", None),
        ("nvfp4", None),
        ("fp8", None),
        ("raw", None),
    ],
)
def test_non_mxfp8_dispatch_skips_prequant_but_overlaps_topk(
    monkeypatch: pytest.MonkeyPatch,
    dispatch_dtype: str,
    dispatch_layout: str | None,
) -> None:
    stream_ref = ["main"]
    log: list[str] = []
    moe, buf, _ = _build_kimi_moe_harness(
        dispatch_dtype=dispatch_dtype,
        dispatch_layout=dispatch_layout,
        stream_log=log,
        stream_ref=stream_ref,
        seed=55,
    )
    torch.manual_seed(55)
    x = _as_fake_cuda(torch.randn((8, 512), dtype=torch.bfloat16))

    quant_calls = 0
    select_calls = 0
    seen_routed_inputs: list[Any] = []

    orig_sel = moe.experts.router.select_experts

    def _spy_sel(*a, **kw):
        nonlocal select_calls
        select_calls += 1
        log.append(f"select_experts@{stream_ref[0]}")
        return orig_sel(*a, **kw)

    def _spy_quant(*a, **kw):
        nonlocal quant_calls
        quant_calls += 1
        raise AssertionError("Must NOT prequantize MXFP8 when dispatch != mxfp8")

    orig_fwd = moe.experts.forward

    def _spy_experts_fwd(*, hidden_states, router_logits, shared_experts_input=None):
        seen_routed_inputs.append(hidden_states)
        return orig_fwd(
            hidden_states=hidden_states,
            router_logits=router_logits,
            shared_experts_input=shared_experts_input,
        )

    with _patch_fake_cuda_runtime(monkeypatch, stream_ref):
        monkeypatch.setattr(moe.experts.router, "select_experts", _spy_sel)
        monkeypatch.setattr(k3_model, "_quantize_mxfp8_packed_into", _spy_quant)
        monkeypatch.setattr(moe.experts, "forward", _spy_experts_fwd)
        monkeypatch.setenv("VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ", "1")

        out = moe(x)

    assert out.shape == x.shape
    assert quant_calls == 0
    assert select_calls == 1
    assert len(seen_routed_inputs) == 1
    assert isinstance(seen_routed_inputs[0], torch.Tensor)
    assert not isinstance(seen_routed_inputs[0], QuantizedActivation)
    assert seen_routed_inputs[0].dtype == torch.bfloat16
    assert buf.dispatched[-1]["input_dtype"] == "bf16"
    assert buf.dispatched[-1]["x_scales"] is None
    assert log == [
        "ev0.record@main",
        "ev0.wait@aux",
        "down_proj@aux",
        "ev1.record@aux",
        "gate@main",
        "select_experts@main",
        "ev1.wait@main",
    ]


def test_current_stream_zero_arg_and_record_cross_stream_eager_vs_warmup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `current_stream()` is called with 0 args and `_record_cross_stream`
    records in eager mode while skipping during warmup/capture (#67 Rule #3)."""
    recorded: list[tuple[int, Any]] = []

    class _MockCudaStream:
        name = "aux"

    class _TrackedCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

        def record_stream(self, stream: Any) -> None:  # type: ignore[override]
            recorded.append((self.data_ptr(), stream))

    monkeypatch.setattr(torch.cuda, "Stream", _MockCudaStream)
    fake_stream = _MockCudaStream()
    t_plain = torch.zeros((4, 8), dtype=torch.bfloat16).as_subclass(_TrackedCudaTensor)
    qa = QuantizedActivation(
        data=torch.zeros((4, 8), dtype=torch.float8_e4m3fn).as_subclass(
            _TrackedCudaTensor
        ),
        scale=torch.zeros((4, 1), dtype=torch.int32).as_subclass(_TrackedCudaTensor),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((4, 8)),
        quant_key=kMxfp8Dynamic,
    )

    monkeypatch.setattr(
        forward_context,
        "current_platform",
        SimpleNamespace(is_current_stream_capturing=lambda: False),
    )
    k3_model._record_cross_stream(t_plain, fake_stream)
    k3_model._record_cross_stream(qa, fake_stream)
    assert len(recorded) == 3

    recorded.clear()
    with cudagraph_capture_warmup(CUDAGraphMode.FULL):
        k3_model._record_cross_stream(t_plain, fake_stream)
        k3_model._record_cross_stream(qa, fake_stream)
    assert recorded == []

    # Verify zero-arg `current_stream()` call inside `_overlap_router_topk_and_down_proj_quant`.
    stream_ref = ["main"]
    moe, _, _ = _build_kimi_moe_harness(stream_ref=stream_ref, dispatch_dtype="bf16", dispatch_layout=None)
    moe._down_proj_stream = fake_stream
    called_zero_arg = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        k3_model,
        "current_stream",
        lambda: called_zero_arg.append(True) or fake_stream,
    )
    x = _as_fake_cuda(torch.randn((4, 512), dtype=torch.bfloat16))
    with _patch_fake_cuda_runtime(monkeypatch, stream_ref):
        monkeypatch.setenv("VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ", "1")
        moe(x)
    assert called_zero_arg == [True]


def test_safety_guards_prefill_b300_compile_padding_lora_and_routing_front(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ", "1")
    stream_ref = ["main"]

    # 1. Prefill (>256 tokens): falls back to sequential, never prequantizes.
    moe_pre, _, _ = _build_kimi_moe_harness(stream_ref=stream_ref)
    x_pre = _as_fake_cuda(torch.randn((257, 512), dtype=torch.bfloat16))
    with _patch_fake_cuda_runtime(monkeypatch, stream_ref):
        routed_pre, _, topk_pre = moe_pre._maybe_overlap_router_and_down_proj(x_pre)
    assert not isinstance(routed_pre, QuantizedActivation)
    assert topk_pre is None

    # 2. Monolithic experts (B300 TRTLLM): both predicates False.
    moe_b300, _, _ = _build_kimi_moe_harness(is_monolithic=True)
    x8 = _as_fake_cuda(torch.randn((8, 512), dtype=torch.bfloat16))
    assert moe_b300._can_precompute_modular_routing() is False
    assert moe_b300._can_prequantize_routed_mxfp8_on_down_proj(x8) is False

    # 3. Hidden dim mismatch (padding required): prequant False, routing True.
    moe_pad, _, _ = _build_kimi_moe_harness(hidden_dim_override=4096)
    assert moe_pad._can_precompute_modular_routing() is True
    assert moe_pad._can_prequantize_routed_mxfp8_on_down_proj(x8) is False

    # 4. apply_router_weight_on_input / LoRA: prequant False.
    moe_rw, _, _ = _build_kimi_moe_harness(apply_router_weight_on_input=True)
    assert moe_rw._can_prequantize_routed_mxfp8_on_down_proj(x8) is False

    moe_lora, _, _ = _build_kimi_moe_harness(is_lora_enabled=True)
    assert moe_lora._can_prequantize_routed_mxfp8_on_down_proj(x8) is False

    # 5. Naive dispatch or PCP>1: both predicates False.
    moe_naive, _, _ = _build_kimi_moe_harness(do_naive_dispatch_combine=True)
    assert moe_naive._can_precompute_modular_routing() is False
    assert moe_naive._can_prequantize_routed_mxfp8_on_down_proj(x8) is False

    moe_pcp, _, _ = _build_kimi_moe_harness(pcp_size=2)
    assert moe_pcp._can_precompute_modular_routing() is False
    assert moe_pcp._can_prequantize_routed_mxfp8_on_down_proj(x8) is False

    # 6. capture_fn / _routing_replay_out / third-party routing_front /
    #    RoutingSimulatorRouter / ZeroExpertRouter / fused EPLB: routing False.
    moe_g, _, _ = _build_kimi_moe_harness()
    moe_g.experts.router.capture_fn = lambda _ids: None
    assert moe_g._can_precompute_modular_routing() is False
    moe_g.experts.router.capture_fn = None

    moe_g.experts.router._routing_replay_out = torch.empty((8, 4), dtype=torch.int16)
    assert moe_g._can_precompute_modular_routing() is False
    moe_g.experts.router._routing_replay_out = None

    third_party_front = lambda *a, **kw: None
    moe_g.experts.routing_front = third_party_front
    assert moe_g._can_precompute_modular_routing() is False
    moe_g.experts.routing_front = None

    moe_g.experts.router.eplb_state = object()
    monkeypatch.setattr(
        moe_g.experts.routed_experts.quant_method.moe_kernel.prepare_finalize,
        "supports_fused_eplb",
        lambda: True,
    )
    assert moe_g._can_precompute_modular_routing() is False
    moe_g.experts.router.eplb_state = None

    moe_g.experts.router = RoutingSimulatorRouter.__new__(RoutingSimulatorRouter)
    assert moe_g._can_precompute_modular_routing() is False
    moe_g.experts.router = ZeroExpertRouter.__new__(ZeroExpertRouter)
    assert moe_g._can_precompute_modular_routing() is False

    # 7. torch.compiler.is_compiling() or BreakableCUDAGraphCapture bypasses overlap.
    moe_c, _, _ = _build_kimi_moe_harness(stream_ref=stream_ref)
    with _patch_fake_cuda_runtime(monkeypatch, stream_ref):
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        r_comp, _, t_comp = moe_c._maybe_overlap_router_and_down_proj(x8)
        assert not isinstance(r_comp, QuantizedActivation)
        assert t_comp is None
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)

        from vllm.compilation import breakable_cudagraph as bcg

        monkeypatch.setattr(bcg.BreakableCUDAGraphCapture, "is_active", lambda: True)
        r_bcg, _, t_bcg = moe_c._maybe_overlap_router_and_down_proj(x8)
        assert not isinstance(r_bcg, QuantizedActivation)
        assert t_bcg is None


def test_exception_unwinding_always_joins_events_and_clears_routing_front(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ", "1")
    stream_ref = ["main"]
    log: list[str] = []
    moe, _, _ = _build_kimi_moe_harness(stream_log=log, stream_ref=stream_ref)
    x = _as_fake_cuda(torch.randn((4, 512), dtype=torch.bfloat16))

    # Exception in quantize on aux stream still records ev1 and waits ev1 on main.
    with _patch_fake_cuda_runtime(monkeypatch, stream_ref):
        monkeypatch.setattr(
            k3_model,
            "_quantize_mxfp8_packed_into",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom-aux")),
        )
        with pytest.raises(RuntimeError, match="boom-aux"):
            moe._maybe_overlap_router_and_down_proj(x)
    assert "ev1.record@aux" in log
    assert "ev1.wait@main" in log

    # Exception inside experts clears thread-local routing handoff slot.
    front = _OverlapRoutingFront()
    tw = torch.ones((4, 4), dtype=torch.float32)
    ti = torch.zeros((4, 4), dtype=torch.int32)
    with pytest.raises(RuntimeError, match="boom-experts"):
        with front.given(tw, ti):
            raise RuntimeError("boom-experts")
    assert front(moe.experts, x, x, None) is None


def test_latent_moe_runner_bypasses_fused_path_for_quantized_hidden_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = LatentMoERunner.__new__(LatentMoERunner)
    torch.nn.Module.__init__(runner)
    monkeypatch.setattr(runner, "_use_fused_path", lambda: True)

    called: list[str] = []
    monkeypatch.setattr(
        runner,
        "_fused_forward",
        lambda *a, **kw: called.append("fused") or torch.zeros((2, 4)),
    )
    monkeypatch.setattr(
        MoERunner,
        "forward",
        lambda self, *a, **kw: called.append("super") or torch.zeros((2, 4)),
    )
    qa = QuantizedActivation(
        data=torch.empty((2, 4), dtype=torch.float8_e4m3fn),
        scale=torch.empty((2, 1), dtype=torch.int32),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((2, 4)),
        quant_key=kMxfp8Dynamic,
    )
    runner.forward(qa, torch.zeros((2, 8)))
    assert called == ["super"]


def test_rule3_no_bare_is_current_stream_capturing_and_warmup_capture_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # AST check: zero executable references to `is_current_stream_capturing`
    # in any new/modified function or class.
    model_tree = ast.parse(
        (_VLLM_ROOT / "vllm/models/kimi_k3/nvidia/model.py").read_text()
    )
    rdma_tree = ast.parse(
        (
            _VLLM_ROOT
            / "vllm/model_executor/layers/fused_moe/prepare_finalize/flashinfer_rdma.py"
        ).read_text()
    )

    def _collect_refs(node: ast.AST) -> set[str]:
        refs: set[str] = set()
        for child in ast.walk(node):
            if isinstance(child, ast.Attribute):
                refs.add(child.attr)
            elif isinstance(child, ast.Name):
                refs.add(child.id)
        return refs

    checked = 0
    targets_model = {
        "_OverlapRoutingFront",
        "_record_cross_stream",
        "_can_precompute_modular_routing",
        "_can_prequantize_routed_mxfp8_on_down_proj",
        "_ensure_overlap_routing_front",
        "_overlap_router_topk_and_down_proj_quant",
        "_maybe_overlap_router_and_down_proj",
    }
    for node in ast.walk(model_tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.ClassDef))
            and node.name in targets_model
        ):
            assert "is_current_stream_capturing" not in _collect_refs(node), (
                f"Rule #3 violation: {node.name} must not call bare "
                "is_current_stream_capturing()"
            )
            checked += 1
    assert checked == len(targets_model)

    rdma_checked = 0
    for node in ast.walk(rdma_tree):
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "supports_prequantized_input"
        ):
            assert "is_current_stream_capturing" not in _collect_refs(node)
            rdma_checked += 1
    assert rdma_checked == 1

    # Runtime check: eager, CUDA Graph warmup, and capture take the EXACT same
    # overlap dispatch path with bit-exact outputs.
    monkeypatch.setenv("VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ", "1")
    stream_ref = ["main"]
    x = _as_fake_cuda(torch.randn((16, 512), dtype=torch.bfloat16))
    outputs: dict[str, torch.Tensor] = {}
    logs: dict[str, list[str]] = {}
    for mode in ("eager", "warmup", "capture"):
        log: list[str] = []
        moe, _, _ = _build_kimi_moe_harness(
            stream_log=log, stream_ref=stream_ref, seed=42
        )
        with ExitStack() as stack:
            stack.enter_context(_patch_fake_cuda_runtime(monkeypatch, stream_ref))
            if mode == "warmup":
                stack.enter_context(cudagraph_capture_warmup(CUDAGraphMode.FULL))
            elif mode == "capture":
                patch = stack.enter_context(monkeypatch.context())
                patch.setattr(
                    forward_context,
                    "current_platform",
                    SimpleNamespace(is_current_stream_capturing=lambda: True),
                )
            outputs[mode] = moe(x)
            logs[mode] = list(log)

    assert logs["warmup"] == logs["capture"] == logs["eager"]
    assert torch.equal(outputs["warmup"], outputs["eager"])
    assert torch.equal(outputs["capture"], outputs["eager"])
