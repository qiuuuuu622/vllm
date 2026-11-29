# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SM120 native W4A4 NVFP4 Cake MegaMoE (`flashinfer_moe_ep_cake*`).

CPU tests cover:
- Backend registration, passthrough all2all binding, and model validation.
- SM120 capability, quantization, geometry, clamp, and EPLB gating (and zero
  regression for `moe_backend="auto"`).
- Exact scale math (`input_norm_const`, `fc1_alpha`, `fc2_alpha`,
  `fc1_norm_const`) against a reference ModelOpt NVFP4 MoE forward, including
  gate/up `w13_weight_scale_2` mismatch folding into `w2`.
- `combine_dtype` (`bf16`/`int8`), `row_schedule`, `transport_table`, and
  `swiglu_limit` forwarding to `Sm120_Nvfp4_Nvfp4_Bf16_Cake_MegaMoeConfig`.
- `stage_inputs(..., compile_tokens_per_rank=..., rows_by_rank=...)` and
  `compute_staged(output=None)` forwarding for DP, DP+SP, heterogeneous/empty
  ranks, outer CUDA graph capture, and legacy `stage_inputs` signatures.
- `kernel_weights()` / `expert_weight_views()` `(L + 1)` scale-segment aliasing.
- End-to-end `Glm5NextMoE` dispatch (routed layers + MTP layer 45, separate
  `shared_experts`) with a mocked `MoEEpMegaLayer`.

The SM120 CUDA integration test runs on real SM120 GPUs when FlashInfer with
`Sm120_Nvfp4_Nvfp4_Bf16_Cake_MegaMoeConfig` is installed, and skips cleanly
otherwise.
"""

from __future__ import annotations

import math
import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.config import DeviceConfig, KernelConfig, VllmConfig, set_current_vllm_config
from vllm.config.kernel import (
    FLASHINFER_MOE_EP_BACKENDS,
    FLASHINFER_MOE_EP_CAKE,
    FLASHINFER_MOE_EP_CAKE_NVFP4,
    FLASHINFER_MOE_EP_CUTEDSL,
    FLASHINFER_MOE_EP_DEEP_GEMM,
    MEGA_MOE_BACKENDS,
    NATIVE_MEGA_MOE_BACKENDS,
    PASSTHROUGH_ALL2ALL_BACKEND,
    bind_passthrough_all2all_backend,
    validate_flashinfer_moe_ep_model,
)
from vllm.forward_context import DPMetadata, set_forward_context
from vllm.model_executor.layers.fused_moe import flashinfer_moe_ep as fi_ep
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
    nvfp4_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts import (
    flashinfer_moe_ep as fi_experts,
)
from vllm.model_executor.layers.fused_moe.experts.flashinfer_moe_ep import (
    FlashInferMoeEpExperts,
    calibrated_nvfp4_epilogue,
    epilogue_from_quant_config,
)
from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep import (
    FlashInferMoeEp,
    FlashInferMoeEpEpilogue,
    FlashInferMoeEpWeights,
    resolve_cake_combine_dtype,
    resolve_cake_max_tokens_per_rank,
    resolve_cake_row_schedule,
    resolve_cake_transport_table,
)
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
    NvFp4MoeBackend,
    backend_to_kernel_cls,
    convert_to_nvfp4_moe_kernel_format,
    map_nvfp4_backend,
    select_nvfp4_moe_backend,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.passthrough import (
    PassThroughPrepareAndFinalize,
)
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptNvFp4Config,
    ModelOptNvFp4FusedMoE,
    fold_w13_global_scale_into_w2,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
    kMxfp4Static,
    kNvfp4Dynamic,
    kNvfp4Static,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability

CAKE_BACKENDS = (FLASHINFER_MOE_EP_CAKE, FLASHINFER_MOE_EP_CAKE_NVFP4)


# ---------------------------------------------------------------------------
# Pure-CPU reference helpers for NVFP4 scale math parity
# ---------------------------------------------------------------------------

_E2M1_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32
)


def _e2m1_quantize(scaled: torch.Tensor) -> torch.Tensor:
    mag = scaled.abs()
    code = (
        (mag > 0.25).to(torch.int32)
        + (mag > 1.25).to(torch.int32)
        + (mag > 2.5).to(torch.int32)
        + (mag > 5.0).to(torch.int32)
        + (mag >= 0.75).to(torch.int32)
        + (mag >= 1.75).to(torch.int32)
        + (mag >= 3.5).to(torch.int32)
    )
    return code | (torch.signbit(scaled).to(torch.int32) << 3)


def _nvfp4_quantize_ref(
    values: torch.Tensor, norm_const: float | torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference matching FlashInfer `FI#8634` `nvfp4_quantize_torch`."""
    shape = values.shape
    blocks = values.float().reshape(*shape[:-1], shape[-1] // 16, 16)
    norm = (
        float(norm_const)
        if isinstance(norm_const, (int, float))
        else norm_const.to(blocks.device, torch.float32)
    )
    raw = (blocks.abs().amax(dim=-1) * (1.0 / 6.0)) * norm
    scale = raw.clamp(max=448.0).to(torch.float8_e4m3fn)
    scale_f = scale.float()
    inv = torch.where(
        scale_f > 0, norm * torch.reciprocal(scale_f), torch.zeros_like(scale_f)
    )
    nibbles = _e2m1_quantize(blocks * inv.unsqueeze(-1)).reshape(shape)
    packed = (nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)).to(torch.uint8)
    return packed, scale


def _nvfp4_dequant_ref(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    raw = packed.view(torch.uint8)
    codes = (
        torch.stack((raw & 15, raw >> 4), dim=-1)
        .reshape(*raw.shape[:-1], raw.shape[-1] * 2)
        .long()
    )
    vals = _E2M1_TABLE[codes & 7] * (1.0 - 2.0 * (codes >> 3).float())
    return vals * scale.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)


def _make_cake_moe_ns(
    moe_backend: str = FLASHINFER_MOE_EP_CAKE_NVFP4, **overrides: Any
) -> SimpleNamespace:
    fields: dict[str, Any] = dict(
        moe_backend=moe_backend,
        num_experts=288,
        num_local_experts=18,
        experts_per_token=8,
        hidden_dim=4096,
        intermediate_size=2048,
        max_num_tokens=256,
        moe_parallel_config=SimpleNamespace(
            use_ep=True,
            ep_size=16,
            tp_size=1,
            dp_size=4,
            sp_size=4,
            pcp_size=1,
            use_batched_activation_format=False,
        ),
        is_act_and_mul=True,
        activation=MoEActivation.SILU,
        has_hash_routing=False,
        require_decomposed_backend=False,
        routing_method=RoutingMethodType.DeepSeekV3,
        router_logits_dtype=torch.float32,
        is_lora_enabled=False,
        skip_final_all_reduce=False,
        in_dtype=torch.bfloat16,
        has_bias=False,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        activation_situ_beta=None,
        activation_situ_linear_beta=None,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _is_supported(moe: Any, weight_key: Any, activation_key: Any) -> tuple[bool, str]:
    supported, reason = FlashInferMoeEpExperts.is_supported_config(
        FlashInferMoeEpExperts,
        moe,
        weight_key,
        activation_key,
        mk.FusedMoEActivationFormat.Standard,
    )
    return supported, reason or ""


@dataclass(frozen=True)
class _FakeTransformedCakeWeights:
    """Matches FlashInfer `TransformedCakeNvfp4MegaWeights` tensor contract."""

    w1_fp4: torch.Tensor
    w1_sfb: torch.Tensor
    w2_fp4: torch.Tensor
    w2_sfb: torch.Tensor
    w1_b8: torch.Tensor
    w2_b8: torch.Tensor
    hidden_size: int
    intermediate_size: int
    local_experts: int
    has_shared_expert: bool = False


class _FakeCakeConfig:
    """Mirrors `FI#8634` `Sm120_Nvfp4_Nvfp4_Bf16_Cake_MegaMoeConfig` validation."""

    def __init__(
        self,
        *,
        intermediate_size: int = 2048,
        top_k: int = 8,
        gate_up_clamp: float | None = None,
        fast_math: bool = True,
        apply_routing_weights_before_fc2: bool = True,
        combine_dtype: str | None = None,
        row_schedule: str = "auto",
        transport_table: Any = "all_gin",
        knobs: dict | None = None,
        input_norm_const: float = 1.0,
        fc1_alpha: torch.Tensor | None = None,
        fc2_alpha: torch.Tensor | None = None,
        fc1_norm_const: torch.Tensor | None = None,
    ) -> None:
        if gate_up_clamp is not None and (
            isinstance(gate_up_clamp, bool)
            or not math.isfinite(gate_up_clamp)
            or gate_up_clamp <= 0
            or float(gate_up_clamp) != int(gate_up_clamp)
        ):
            raise ValueError(
                f"gate_up_clamp must be a positive integer, got {gate_up_clamp!r}"
            )
        if not apply_routing_weights_before_fc2:
            raise ValueError("apply_routing_weights_before_fc2 must be True")
        codec = "bf16" if combine_dtype is None else combine_dtype
        if codec not in ("bf16", "int8"):
            raise ValueError(f"invalid combine_dtype {codec!r}")
        if row_schedule not in ("auto", "m64", "m128"):
            raise ValueError(f"invalid row_schedule {row_schedule!r}")
        if not math.isfinite(input_norm_const) or input_norm_const <= 0:
            raise ValueError(f"invalid input_norm_const {input_norm_const!r}")
        self.intermediate_size = intermediate_size
        self.top_k = top_k
        self.swiglu_limit = 0 if gate_up_clamp is None else int(gate_up_clamp)
        self.gate_up_clamp = float(self.swiglu_limit) if self.swiglu_limit else None
        self.fast_math = fast_math
        self.apply_routing_weights_before_fc2 = apply_routing_weights_before_fc2
        self.combine_dtype = codec
        self.return_codec = codec
        self.row_schedule = row_schedule
        self.transport_table = transport_table
        self.knobs = knobs
        self.input_norm_const = input_norm_const
        self.fc1_alpha = fc1_alpha
        self.fc2_alpha = fc2_alpha
        self.fc1_norm_const = fc1_norm_const


def _install_fake_cake_api(
    monkeypatch: pytest.MonkeyPatch,
    *,
    ep_world_size: int = 4,
    ep_rank: int = 0,
    accept_rows_by_rank: bool = True,
    output_value: float = 0.0,
    output_fn: Any | None = None,
) -> dict[str, Any]:
    """Patch `_load_flashinfer_moe_ep_api` and EP group with a Cake mock."""
    state: dict[str, Any] = {
        "init_calls": [],
        "warmup_calls": [],
        "stage_calls": [],
        "compute_staged_calls": [],
        "forward_calls": [],
        "destroyed": False,
    }

    class FakeMegaLayer:
        supports_output_view = True

        def __init__(self, bootstrap, fleet_params, weight_pack, backend) -> None:
            state["init_calls"].append((bootstrap, fleet_params, weight_pack, backend))
            self._fleet_params = fleet_params
            self._backend = backend
            local = fleet_params.num_experts // bootstrap.world_size
            hidden = fleet_params.token_hidden_size
            inter = backend.megakernel.intermediate_size
            w1_fp4 = torch.zeros(local, 2 * inter, hidden // 2, dtype=torch.uint8)
            w2_fp4 = torch.zeros(local, hidden, inter // 2, dtype=torch.uint8)
            w1_sfb = (
                torch.arange(
                    (local + 1) * (hidden // 64) * (2 * inter // 16) * 16,
                    dtype=torch.int32,
                )
                .view(torch.uint32)
                .reshape(-1, 16)
            )
            w2_sfb = (
                torch.arange(
                    (local + 1) * (inter // 64) * (hidden // 16) * 16,
                    dtype=torch.int32,
                )
                .view(torch.uint32)
                .reshape(-1, 16)
            )
            self._transformed = _FakeTransformedCakeWeights(
                w1_fp4=w1_fp4,
                w1_sfb=w1_sfb,
                w2_fp4=w2_fp4,
                w2_sfb=w2_sfb,
                w1_b8=torch.zeros(2 * inter, hidden, dtype=torch.uint8),
                w2_b8=torch.zeros(hidden, inter, dtype=torch.uint8),
                hidden_size=hidden,
                intermediate_size=inter,
                local_experts=local,
                has_shared_expert=False,
            )
            self._last_staged: Any = None

        def warmup(self, tensors, workspace=None) -> None:
            state["warmup_calls"].append((tensors, workspace))

        def compute_staged(self, *, output=None) -> torch.Tensor:
            state["compute_staged_calls"].append(output)
            assert self._last_staged is not None
            h = self._last_staged.hidden_states
            return (
                output_fn(h)
                if output_fn is not None
                else torch.full_like(h, output_value)
            )

        def forward(
            self, tensors, workspace=None, return_workspace_view: bool = False
        ) -> torch.Tensor:
            assert (
                tensors.hidden_states.shape[0] <= self._fleet_params.max_tokens_per_rank
            )
            state["forward_calls"].append((tensors, workspace, return_workspace_view))
            h = tensors.hidden_states
            return (
                output_fn(h)
                if output_fn is not None
                else torch.full_like(h, output_value)
            )

        def destroy(self) -> None:
            state["destroyed"] = True

    def _stage_with_rows(
        self,
        t,
        *,
        workspace=None,
        compile_tokens_per_rank=None,
        rows_by_rank=None,
    ) -> None:
        assert t.hidden_states.shape[0] <= self._fleet_params.max_tokens_per_rank
        if compile_tokens_per_rank is not None:
            assert compile_tokens_per_rank <= self._fleet_params.max_tokens_per_rank
        self._last_staged = t
        state["stage_calls"].append(
            (t, workspace, compile_tokens_per_rank, rows_by_rank)
        )

    def _stage_legacy(
        self,
        t,
        *,
        workspace=None,
        compile_tokens_per_rank=None,
    ) -> None:
        self._last_staged = t
        state["stage_calls"].append((t, workspace, compile_tokens_per_rank, None))

    stage_fn: Any = _stage_with_rows if accept_rows_by_rank else _stage_legacy
    FakeMegaLayer.stage_inputs = stage_fn  # type: ignore[attr-defined]

    @dataclass(frozen=True)
    class FakePrequantized:
        w13: torch.Tensor
        w2: torch.Tensor
        w13_scale: torch.Tensor
        w2_scale: torch.Tensor

    @dataclass
    class FakeTensors:
        hidden_states: torch.Tensor
        topk_ids: torch.Tensor
        topk_weights: torch.Tensor
        fc1_alpha: torch.Tensor | None = None
        fc2_alpha: torch.Tensor | None = None
        fc1_norm_const: torch.Tensor | None = None

    fake_api = SimpleNamespace(
        BootstrapConfig=lambda **kw: SimpleNamespace(**kw),
        FleetParams=lambda **kw: SimpleNamespace(**kw),
        MegaConfig=lambda **kw: SimpleNamespace(**kw),
        MoEEpMegaLayer=FakeMegaLayer,
        MoEEpTensors=FakeTensors,
        MoEWeightPack=lambda **kw: SimpleNamespace(**kw),
        PrequantizedMoEWeights=FakePrequantized,
        Sm120Nvfp4CakeMegaMoeConfig=_FakeCakeConfig,
    )
    monkeypatch.setattr(fi_ep, "_load_flashinfer_moe_ep_api", lambda: fake_api)
    monkeypatch.setattr(fi_ep, "_current_capability", lambda: (12, 0))
    monkeypatch.setattr(
        fi_ep,
        "get_ep_group",
        lambda: SimpleNamespace(
            world_size=ep_world_size, rank_in_group=ep_rank, device_group=None
        ),
    )
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    return state


@pytest.fixture
def sm120_host(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    config = SimpleNamespace(
        weight_transfer_config=None,
        parallel_config=SimpleNamespace(enable_dbo=False, enable_eplb=False),
        kernel_config=KernelConfig(moe_backend=FLASHINFER_MOE_EP_CAKE_NVFP4),
        additional_config={},
    )
    monkeypatch.setattr(fi_ep, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(fi_ep, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(fi_ep, "_current_capability", lambda: (12, 0))
    monkeypatch.setattr(
        fi_ep.current_platform,
        "get_device_capability",
        lambda: DeviceCapability(12, 0),
    )
    return config


# ---------------------------------------------------------------------------
# 1. Registration, passthrough binding, and zero auto-selection regression
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", CAKE_BACKENDS)
def test_cake_backend_registration_and_passthrough_binding(backend: str) -> None:
    assert backend in FLASHINFER_MOE_EP_BACKENDS
    assert backend in MEGA_MOE_BACKENDS
    assert backend not in NATIVE_MEGA_MOE_BACKENDS

    spec = fi_ep.flashinfer_moe_ep_backend_spec(backend)
    assert spec.kernel == "cake"
    assert spec.weight_formats == frozenset({"nvfp4"})

    assert map_nvfp4_backend(backend) is NvFp4MoeBackend.FLASHINFER_MOE_EP_CAKE
    assert backend_to_kernel_cls(NvFp4MoeBackend.FLASHINFER_MOE_EP_CAKE) == [
        FlashInferMoeEpExperts
    ]

    # Passthrough all2all auto-binds and rejects explicit non-default all2all.
    parallel = SimpleNamespace(all2all_backend="allgather_reducescatter")
    bind_passthrough_all2all_backend(backend, parallel)
    assert parallel.all2all_backend == PASSTHROUGH_ALL2ALL_BACKEND
    with pytest.raises(ValueError, match="cannot be paired"):
        bind_passthrough_all2all_backend(
            backend, SimpleNamespace(all2all_backend="deepep_v2")
        )

    # Not gated to DeepSeek-V4 only; GLM-5.3 architectures pass.
    for arch in (
        "Glm5NextForCausalLM",
        "Glm5NextForConditionalGeneration",
        "Glm5NextMTP",
    ):
        validate_flashinfer_moe_ep_model(backend, [arch])

    # KernelConfig accepts and normalizes the backend and Cake options.
    kc = KernelConfig(
        moe_backend=backend.upper().replace("_", "-"),
        flashinfer_moe_ep_combine_dtype="INT8",
        flashinfer_moe_ep_row_schedule="M64",
    )
    assert kc.moe_backend == backend
    assert kc.flashinfer_moe_ep_combine_dtype == "int8"
    assert kc.flashinfer_moe_ep_row_schedule == "m64"


def test_nvfp4_kernel_format_passes_cake_weights_through() -> None:
    w13, w13_s, w13_s2, a13_s, w2, w2_s, w2_s2, a2_s = (
        torch.arange(4.0).reshape(2, 2) + i for i in range(8)
    )
    tensors = (w13, w13_s, w13_s2, a13_s, w2, w2_s, w2_s2, a2_s)
    converted = convert_to_nvfp4_moe_kernel_format(
        NvFp4MoeBackend.FLASHINFER_MOE_EP_CAKE,
        SimpleNamespace(),
        w13,
        w13_s,
        w13_s2,
        a13_s,
        w2,
        w2_s,
        w2_s2,
        a2_s,
        is_act_and_mul=True,
    )
    assert all(out is src for out, src in zip(converted, tensors))


def test_auto_selection_does_not_auto_pick_cake_on_sm120(
    monkeypatch: pytest.MonkeyPatch, sm120_host: SimpleNamespace
) -> None:
    """Cake is strictly opt-in; `moe_backend="auto"` must not select it."""
    selected: list[NvFp4MoeBackend] = []

    def fake_try(self, backend):
        selected.append(backend)
        if backend == NvFp4MoeBackend.EMULATION:
            return object, None
        return None, "disabled"

    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.oracle.nvfp4.NvFp4MoEKernelOracle.try_backend",
        fake_try,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.oracle.nvfp4.NvFp4MoEKernelOracle.maybe_skip_for_requantization_source",
        staticmethod(lambda: None),
    )
    moe = _make_cake_moe_ns(
        moe_backend="auto",
        activation_format=mk.FusedMoEActivationFormat.Standard,
    )
    backend, _ = select_nvfp4_moe_backend(moe, kNvfp4Static, kNvfp4Dynamic)
    assert backend == NvFp4MoeBackend.EMULATION
    assert NvFp4MoeBackend.FLASHINFER_MOE_EP_CAKE not in selected


# ---------------------------------------------------------------------------
# 2. Capability, quant, geometry, clamp, and EPLB validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", CAKE_BACKENDS)
@pytest.mark.parametrize("ep_size", [8, 16])
@pytest.mark.parametrize("swiglu_limit", [None, 0, 0.0, 7.0, 10])
def test_sm120_cake_accepts_glm53_geometry_and_eplb(
    sm120_host: SimpleNamespace,
    backend: str,
    ep_size: int,
    swiglu_limit: float | None,
) -> None:
    sm120_host.parallel_config.enable_eplb = True
    moe = _make_cake_moe_ns(
        moe_backend=backend,
        swiglu_limit=swiglu_limit,
        moe_parallel_config=SimpleNamespace(
            use_ep=True,
            ep_size=ep_size,
            use_batched_activation_format=False,
        ),
    )
    assert fi_ep.is_sm120_device()
    assert fi_ep.supports_current_device()
    assert _is_supported(moe, kNvfp4Static, kNvfp4Dynamic) == (True, "")


def test_sm120_capability_and_backend_matrix(
    monkeypatch: pytest.MonkeyPatch, sm120_host: SimpleNamespace
) -> None:
    # On SM120: Cake NVFP4 passes; CuTeDSL and DeepGEMM are rejected.
    _, reason = _is_supported(
        _make_cake_moe_ns(FLASHINFER_MOE_EP_CUTEDSL), kNvfp4Static, kNvfp4Dynamic
    )
    assert "CuTeDSL kernel on SM120" in reason

    _, reason = _is_supported(
        _make_cake_moe_ns(
            FLASHINFER_MOE_EP_DEEP_GEMM, routing_method=RoutingMethodType.DeepseekV4
        ),
        kMxfp4Static,
        None,
    )
    assert "MXFP4 weights on this GPU" in reason

    # Non-SM120 GPUs reject Cake.
    for cap in ((9, 0), (10, 0), (10, 3), (10, 7)):
        monkeypatch.setattr(fi_ep, "_current_capability", lambda c=cap: c)
        monkeypatch.setattr(
            fi_ep.current_platform,
            "get_device_capability",
            lambda c=cap: DeviceCapability(*c),
        )
        supported, reason = _is_supported(
            _make_cake_moe_ns(FLASHINFER_MOE_EP_CAKE_NVFP4),
            kNvfp4Static,
            kNvfp4Dynamic,
        )
        assert not supported and "Cake kernel requires SM120" in reason


@pytest.mark.parametrize(
    "overrides, weight_key, act_key, expected_substr",
    [
        ({}, kNvfp4Static, None, "A16 activations"),
        ({}, kMxfp4Static, None, "MXFP4 weights"),
        ({}, kFp8Static128BlockSym, kFp8Dynamic128Sym, "FP8_BLOCK weights"),
        ({"hidden_dim": 3584}, kNvfp4Static, kNvfp4Dynamic, "hidden_dim 3584"),
        ({"hidden_dim": 8192}, kNvfp4Static, kNvfp4Dynamic, "hidden_dim 8192"),
        (
            {"hidden_dim": 7680, "experts_per_token": 10},
            kNvfp4Static,
            kNvfp4Dynamic,
            "hidden_dim 7680",
        ),
        (
            {"intermediate_size": 192},
            kNvfp4Static,
            kNvfp4Dynamic,
            "intermediate_size 192",
        ),
        ({"experts_per_token": 17}, kNvfp4Static, kNvfp4Dynamic, "top_k 17"),
        (
            {
                "moe_parallel_config": SimpleNamespace(
                    use_ep=True, ep_size=1, use_batched_activation_format=False
                )
            },
            kNvfp4Static,
            kNvfp4Dynamic,
            "EP world size 1",
        ),
        (
            {
                "num_experts": 288,
                "moe_parallel_config": SimpleNamespace(
                    use_ep=True, ep_size=2, use_batched_activation_format=False
                ),
            },
            kNvfp4Static,
            kNvfp4Dynamic,
            "144 local experts",
        ),
        (
            {"swiglu_limit": 7.5},
            kNvfp4Static,
            kNvfp4Dynamic,
            "non-integer swiglu_limit",
        ),
        (
            {"swiglu_limit": -1.0},
            kNvfp4Static,
            kNvfp4Dynamic,
            "non-integer swiglu_limit",
        ),
    ],
)
def test_sm120_cake_validation_rejects_invalid_configs(
    sm120_host: SimpleNamespace,
    overrides: dict[str, Any],
    weight_key: Any,
    act_key: Any,
    expected_substr: str,
) -> None:
    moe = _make_cake_moe_ns(FLASHINFER_MOE_EP_CAKE_NVFP4, **overrides)
    supported, reason = _is_supported(moe, weight_key, act_key)
    assert not supported and expected_substr in reason


def test_sm120_cake_rejects_apply_router_weight_on_input(
    monkeypatch: pytest.MonkeyPatch, sm120_host: SimpleNamespace
) -> None:
    moe = _make_cake_moe_ns(FLASHINFER_MOE_EP_CAKE_NVFP4)
    quant_config = nvfp4_moe_quant_config(
        g1_alphas=torch.ones(2),
        g2_alphas=torch.ones(2),
        a1_gscale=torch.ones(2),
        a2_gscale=torch.ones(2),
        w1_scale=torch.ones(2, 4, 1),
        w2_scale=torch.ones(2, 2, 1),
    )
    layer = SimpleNamespace(
        expert_map_manager=SimpleNamespace(placement_strategy="linear"),
        apply_router_weight_on_input=True,
    )
    with pytest.raises(ValueError, match="apply_router_weight_on_input"):
        FlashInferMoeEpExperts(moe, quant_config).process_weights_after_loading(layer)


# ---------------------------------------------------------------------------
# 3. Exact NVFP4 scale math & gate/up global-scale mismatch fold parity
# ---------------------------------------------------------------------------


def _reference_modelopt_nvfp4_moe(
    x: torch.Tensor,
    w13_q: torch.Tensor,
    w13_sf: torch.Tensor,
    w13_gs: torch.Tensor,  # [E, 2] (gate, up)
    w2_q: torch.Tensor,
    w2_sf: torch.Tensor,
    w2_gs: torch.Tensor,  # [E]
    w13_in_scale: torch.Tensor,  # scalar
    w2_in_scale: torch.Tensor,  # scalar
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    """Reference ModelOpt W4A4 NVFP4 MoE forward (separate gate/up gs)."""
    # Quantize activation x with global_scale = 1 / w13_in_scale
    xq, x_sf = _nvfp4_quantize_ref(x, 1.0 / float(w13_in_scale))
    x_dq = _nvfp4_dequant_ref(xq, x_sf) * float(w13_in_scale)

    out = torch.zeros_like(x, dtype=torch.float32)
    inter = w2_q.shape[2] * 2
    for t in range(x.shape[0]):
        for k in range(topk_ids.shape[1]):
            e = int(topk_ids[t, k])
            rw = float(topk_weights[t, k])
            w13_dq = _nvfp4_dequant_ref(w13_q[e], w13_sf[e])
            gate_w = w13_dq[:inter] * w13_gs[e, 0]
            up_w = w13_dq[inter:] * w13_gs[e, 1]
            gate = x_dq[t : t + 1] @ gate_w.T
            up = x_dq[t : t + 1] @ up_w.T
            h = F.silu(gate) * up * rw
            hq, h_sf = _nvfp4_quantize_ref(h, 1.0 / float(w2_in_scale))
            h_dq = _nvfp4_dequant_ref(hq, h_sf) * float(w2_in_scale)
            w2_dq = _nvfp4_dequant_ref(w2_q[e], w2_sf[e]) * w2_gs[e]
            out[t : t + 1] += h_dq @ w2_dq.T
    return out


def _reference_cake_nvfp4_moe(
    x: torch.Tensor,
    w13_q: torch.Tensor,
    w13_sf: torch.Tensor,
    w2_q: torch.Tensor,
    w2_sf: torch.Tensor,
    epilogue: FlashInferMoeEpEpilogue,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    """Reference of FlashInfer `FI#8634` SM120 Cake NVFP4 kernel numerics."""
    assert epilogue.fc1_alpha is not None
    assert epilogue.fc2_alpha is not None
    assert epilogue.fc1_norm_const is not None

    xq, x_sf = _nvfp4_quantize_ref(x, epilogue.input_norm_const)
    x_mma = _nvfp4_dequant_ref(xq, x_sf)

    out = torch.zeros_like(x, dtype=torch.float32)
    inter = w2_q.shape[2] * 2
    for t in range(x.shape[0]):
        for k in range(topk_ids.shape[1]):
            e = int(topk_ids[t, k])
            rw = float(topk_weights[t, k])
            w13_mma = _nvfp4_dequant_ref(w13_q[e], w13_sf[e])
            fc1 = (x_mma[t : t + 1] @ w13_mma.T) * epilogue.fc1_alpha[e]
            h = F.silu(fc1[:, :inter]) * fc1[:, inter:] * rw
            hq, h_sf = _nvfp4_quantize_ref(h, float(epilogue.fc1_norm_const[e]))
            h_mma = _nvfp4_dequant_ref(hq, h_sf)
            w2_mma = _nvfp4_dequant_ref(w2_q[e], w2_sf[e])
            out[t : t + 1] += (h_mma @ w2_mma.T) * epilogue.fc2_alpha[e]
    return out


@pytest.mark.parametrize("gate_up_ratio", [1.0, 0.25, 0.5, 2.0, 4.0])
def test_cake_nvfp4_scale_math_matches_modelopt_reference(
    monkeypatch: pytest.MonkeyPatch, gate_up_ratio: float
) -> None:
    """Prove exact `fc1_alpha` / `fc2_alpha` / `fc1_norm_const` /
    `input_norm_const` equivalence against ModelOpt NVFP4 MoE, including when
    w1 and w3 carry different `weight_scale_2` values."""
    monkeypatch.setattr(
        fi_experts, "get_ep_group", lambda: SimpleNamespace(world_size=1)
    )
    torch.manual_seed(42)
    num_experts, hidden, inter, num_tokens, top_k = 4, 64, 32, 6, 2
    x = torch.randn(num_tokens, hidden) * 0.5
    topk_ids = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [1, 3]])
    topk_weights = torch.full((num_tokens, top_k), 0.5, dtype=torch.float32)

    w13_real = torch.randn(num_experts, 2 * inter, hidden) * 0.2
    w2_real = torch.randn(num_experts, hidden, inter) * 0.2
    gs_gate = torch.tensor([0.004, 0.008, 0.006, 0.010], dtype=torch.float32)
    gs_up = gs_gate * gate_up_ratio
    w13_gs = torch.stack((gs_gate, gs_up), dim=1)
    w2_gs = torch.tensor([0.005, 0.009, 0.007, 0.011], dtype=torch.float32)

    # Quantize each weight half against its own ModelOpt global scale.
    w13_q_list, w13_sf_list = [], []
    for e in range(num_experts):
        gq, gsf = _nvfp4_quantize_ref(w13_real[e, :inter], 1.0 / float(gs_gate[e]))
        uq, usf = _nvfp4_quantize_ref(w13_real[e, inter:], 1.0 / float(gs_up[e]))
        w13_q_list.append(torch.cat((gq, uq), dim=0))
        w13_sf_list.append(torch.cat((gsf, usf), dim=0))
    w13_q = torch.stack(w13_q_list)
    w13_sf = torch.stack(w13_sf_list)

    w2_q_list, w2_sf_list = [], []
    for e in range(num_experts):
        q, sf = _nvfp4_quantize_ref(w2_real[e], 1.0 / float(w2_gs[e]))
        w2_q_list.append(q)
        w2_sf_list.append(sf)
    w2_q = torch.stack(w2_q_list)
    w2_sf = torch.stack(w2_sf_list)

    # Calibrated activation input scales (ModelOpt convention: amax / (6 * 448)).
    w13_in = torch.full((num_experts, 2), 2e-3, dtype=torch.float32)
    w2_in = torch.full((num_experts,), 1.5e-3, dtype=torch.float32)

    ref_out = _reference_modelopt_nvfp4_moe(
        x,
        w13_q,
        w13_sf,
        w13_gs,
        w2_q,
        w2_sf,
        w2_gs,
        w13_in.amax(),
        w2_in.amax(),
        topk_ids,
        topk_weights,
    )

    # Run the exact vLLM ModelOpt fold + Cake epilogue calibration pipeline.
    w13_gs_cake = w13_gs.clone()
    w2_gs_cake = w2_gs.clone()
    w2_in_cake = w2_in.clone()
    if not torch.allclose(w13_gs_cake[:, 0], w13_gs_cake[:, 1]):
        ratio = fold_w13_global_scale_into_w2(w13_gs_cake, w2_gs_cake)
        safe_ratio = torch.where(ratio > 0, ratio, torch.ones_like(ratio))
        w2_in_cake.div_(safe_ratio)
    g1 = w13_gs_cake[:, 0].contiguous()
    g2 = w2_gs_cake.contiguous()

    quant_config = nvfp4_moe_quant_config(
        g1_alphas=g1,
        g2_alphas=g2,
        a1_gscale=1.0 / w13_in,
        a2_gscale=1.0 / w2_in_cake,
        w1_scale=w13_sf,
        w2_scale=w2_sf,
    )
    base_epilogue = epilogue_from_quant_config(quant_config)
    epilogue = calibrated_nvfp4_epilogue(
        base_epilogue, w13_in, w2_in_cake, label="SM120 Cake"
    )

    # Verify exact algebraic formulas and in-place aliasing for EPLB.
    assert epilogue.fc1_alpha is not None and epilogue.fc2_alpha is not None
    assert epilogue.fc1_norm_const is not None
    assert epilogue.fc1_alpha.data_ptr() == g1.data_ptr()
    assert epilogue.fc2_alpha.data_ptr() == g2.data_ptr()
    expected_w13_amax = float(w13_in.amax())
    expected_w2_amax = float(w2_in_cake.amax())
    assert epilogue.input_norm_const == pytest.approx(1.0 / expected_w13_amax)
    torch.testing.assert_close(
        epilogue.fc1_alpha, gs_gate * expected_w13_amax, rtol=1e-6, atol=0.0
    )
    torch.testing.assert_close(
        epilogue.fc2_alpha,
        w2_gs * gate_up_ratio * expected_w2_amax,
        rtol=1e-6,
        atol=0.0,
    )
    torch.testing.assert_close(
        epilogue.fc1_norm_const,
        torch.full((num_experts,), 1.0 / expected_w2_amax),
        rtol=1e-6,
        atol=0.0,
    )

    cake_out = _reference_cake_nvfp4_moe(
        x, w13_q, w13_sf, w2_q, w2_sf, epilogue, topk_ids, topk_weights
    )
    # Uniform ratio => bitwise/near-exact match; even with dynamic requant of
    # h/ratio, cancelling ratio in fc2_alpha and w2_in_cake keeps exact scale.
    torch.testing.assert_close(cake_out, ref_out, rtol=1e-5, atol=1e-5)

    # Without the fold, mismatched gate/up scales drift catastrophically.
    if gate_up_ratio != 1.0:
        unfolded_epilogue = calibrated_nvfp4_epilogue(
            FlashInferMoeEpEpilogue(fc1_alpha=gs_gate.clone(), fc2_alpha=w2_gs.clone()),
            w13_in,
            w2_in,
            label="SM120 Cake",
        )
        unfolded_out = _reference_cake_nvfp4_moe(
            x, w13_q, w13_sf, w2_q, w2_sf, unfolded_epilogue, topk_ids, topk_weights
        )
        assert (unfolded_out - ref_out).abs().max() > 0.2 * ref_out.abs().max()


# ---------------------------------------------------------------------------
# 4. Config forwarding: combine_dtype, row_schedule, transport_table, clamp
# ---------------------------------------------------------------------------


def test_cake_config_option_precedence_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VLLM_FLASHINFER_MOE_EP_COMBINE_DTYPE", raising=False)
    monkeypatch.delenv("VLLM_FLASHINFER_MOE_EP_CAKE_TRANSPORT_TABLE", raising=False)

    cfg = SimpleNamespace(
        kernel_config=KernelConfig(
            flashinfer_moe_ep_combine_dtype="bf16",
            flashinfer_moe_ep_row_schedule="auto",
        ),
        additional_config={},
    )
    assert resolve_cake_combine_dtype(cfg) == "bf16"
    assert resolve_cake_row_schedule(cfg) == "auto"
    assert resolve_cake_transport_table(cfg) == "auto"

    # KernelConfig sets int8 / m64.
    cfg.kernel_config.flashinfer_moe_ep_combine_dtype = "int8"
    cfg.kernel_config.flashinfer_moe_ep_row_schedule = "m64"
    assert resolve_cake_combine_dtype(cfg) == "int8"
    assert resolve_cake_row_schedule(cfg) == "m64"

    # additional_config overrides KernelConfig.
    cfg.additional_config = {
        "flashinfer_moe_ep_combine_dtype": "bf16",
        "flashinfer_moe_ep_row_schedule": "m128",
        "flashinfer_moe_ep_cake_transport_table": "all_gin",
    }
    assert resolve_cake_combine_dtype(cfg) == "bf16"
    assert resolve_cake_row_schedule(cfg) == "m128"
    assert resolve_cake_transport_table(cfg) == "all_gin"

    # Environment variable has top precedence.
    monkeypatch.setenv("VLLM_FLASHINFER_MOE_EP_COMBINE_DTYPE", "int8")
    monkeypatch.setenv("VLLM_FLASHINFER_MOE_EP_CAKE_TRANSPORT_TABLE", "tuned")
    assert resolve_cake_combine_dtype(cfg) == "int8"
    assert resolve_cake_transport_table(cfg) == "tuned"

    # Invalid values raise ValueError.
    monkeypatch.setenv("VLLM_FLASHINFER_MOE_EP_COMBINE_DTYPE", "fp8")
    with pytest.raises(ValueError, match="flashinfer_moe_ep_combine_dtype"):
        resolve_cake_combine_dtype(cfg)

    monkeypatch.delenv("VLLM_FLASHINFER_MOE_EP_COMBINE_DTYPE", raising=False)
    cfg.additional_config = {"flashinfer_moe_ep_row_schedule": "m32"}
    with pytest.raises(ValueError, match="flashinfer_moe_ep_row_schedule"):
        resolve_cake_row_schedule(cfg)


@pytest.mark.parametrize("combine_dtype", ["bf16", "int8"])
@pytest.mark.parametrize("row_schedule", ["auto", "m64", "m128"])
@pytest.mark.parametrize(
    "swiglu_limit, expected_clamp",
    [(None, None), (0, None), (0.0, None), (10.0, 10.0)],
)
def test_cake_adapter_forwards_config_and_weights(
    monkeypatch: pytest.MonkeyPatch,
    combine_dtype: str,
    row_schedule: str,
    swiglu_limit: float | None,
    expected_clamp: float | None,
) -> None:
    monkeypatch.delenv("VLLM_FLASHINFER_MOE_EP_COMBINE_DTYPE", raising=False)
    monkeypatch.delenv("VLLM_FLASHINFER_MOE_EP_CAKE_TRANSPORT_TABLE", raising=False)
    state = _install_fake_cake_api(monkeypatch, ep_world_size=4)
    vllm_config = SimpleNamespace(
        kernel_config=KernelConfig(
            moe_backend=FLASHINFER_MOE_EP_CAKE_NVFP4,
            flashinfer_moe_ep_combine_dtype=combine_dtype,
            flashinfer_moe_ep_row_schedule=row_schedule,
        ),
        additional_config={"flashinfer_moe_ep_cake_transport_table": "all_lsa"},
    )
    monkeypatch.setattr(fi_ep, "get_current_vllm_config_or_none", lambda: vllm_config)

    moe = _make_cake_moe_ns(
        FLASHINFER_MOE_EP_CAKE_NVFP4,
        num_experts=16,
        hidden_dim=1024,
        intermediate_size=256,
        experts_per_token=4,
        swiglu_limit=swiglu_limit,
    )
    local = 4
    w13 = torch.zeros(local, 512, 512, dtype=torch.uint8)
    w2 = torch.zeros(local, 1024, 128, dtype=torch.uint8)
    w13_s = torch.ones(local, 512, 64, dtype=torch.float8_e4m3fn)
    w2_s = torch.ones(local, 1024, 16, dtype=torch.float8_e4m3fn)
    epilogue = FlashInferMoeEpEpilogue(
        input_norm_const=250.0,
        fc1_alpha=torch.ones(local),
        fc2_alpha=torch.ones(local),
        fc1_norm_const=torch.full((local,), 100.0),
    )

    adapter = FlashInferMoeEp(
        moe,
        FlashInferMoeEpWeights(w13=w13, w2=w2, w13_scale=w13_s, w2_scale=w2_s),
        epilogue,
        apply_topk_in_fc1=True,
        weight_format="nvfp4",
    )

    ((_, fleet_params, weight_pack, mega_config),) = state["init_calls"]
    mk_cfg = mega_config.megakernel
    assert isinstance(mk_cfg, _FakeCakeConfig)
    assert mk_cfg.combine_dtype == combine_dtype
    assert mk_cfg.return_codec == combine_dtype
    assert mk_cfg.row_schedule == row_schedule
    assert mk_cfg.transport_table == "all_lsa"
    assert mk_cfg.gate_up_clamp == expected_clamp
    assert mk_cfg.swiglu_limit == (0 if expected_clamp is None else int(expected_clamp))
    assert mk_cfg.apply_routing_weights_before_fc2 is True
    assert mk_cfg.input_norm_const == pytest.approx(250.0)
    assert mk_cfg.fc1_alpha is None
    assert mk_cfg.fc2_alpha is None
    assert mk_cfg.fc1_norm_const is None
    assert mega_config.quantize_input is True
    assert mega_config.preprocess_weights is True
    assert weight_pack.w13 is w13 and weight_pack.w2 is w2
    assert weight_pack.w13_scale is w13_s and weight_pack.w2_scale is w2_s
    assert fleet_params.num_experts == 16
    assert adapter.topk_indices_dtype == torch.int64
    adapter.destroy()
    assert state["destroyed"]


def test_missing_cake_config_raises_clear_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_cake_api(monkeypatch, ep_world_size=4)
    old_loader = fi_ep._load_flashinfer_moe_ep_api
    api = old_loader()
    api.Sm120Nvfp4CakeMegaMoeConfig = None
    monkeypatch.setattr(fi_ep, "_load_flashinfer_moe_ep_api", lambda: api)
    moe = _make_cake_moe_ns(FLASHINFER_MOE_EP_CAKE_NVFP4)
    dummy = torch.zeros(1, dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="Sm120_Nvfp4_Nvfp4_Bf16_Cake_MegaMoeConfig"):
        FlashInferMoeEp(
            moe,
            FlashInferMoeEpWeights(dummy, dummy, dummy, dummy),
            apply_topk_in_fc1=True,
            weight_format="nvfp4",
        )


# ---------------------------------------------------------------------------
# 5. rows_by_rank, compile_tokens_per_rank, and outer CUDA graph capture
# ---------------------------------------------------------------------------


def test_cake_forwards_rows_by_rank_for_dp_sp_and_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _install_fake_cake_api(monkeypatch, ep_world_size=4, output_value=3.0)
    moe = _make_cake_moe_ns(
        FLASHINFER_MOE_EP_CAKE_NVFP4,
        num_experts=16,
        hidden_dim=1024,
        intermediate_size=256,
        experts_per_token=4,
        max_num_tokens=512,
    )
    local = 4
    dummy = torch.zeros(local, 1, dtype=torch.uint8)
    epilogue = FlashInferMoeEpEpilogue(
        input_norm_const=4.0,
        fc1_alpha=torch.full((local,), 0.25),
        fc2_alpha=torch.full((local,), 0.5),
        fc1_norm_const=torch.full((local,), 2.0),
    )
    adapter = FlashInferMoeEp(
        moe,
        FlashInferMoeEpWeights(dummy, dummy, dummy, dummy),
        epilogue,
        apply_topk_in_fc1=True,
        weight_format="nvfp4",
    )

    x = torch.zeros(16, 1024, dtype=torch.bfloat16)
    topk_ids = torch.zeros(16, 4, dtype=torch.int32)
    topk_weights = torch.ones(16, 4, dtype=torch.bfloat16)

    # (a) Eager without forward context -> falls back to forward().
    monkeypatch.setattr(fi_ep, "_is_stream_capturing", lambda: False)
    out = adapter(x, topk_ids, topk_weights)
    assert out.shape == (16, 1024)
    assert len(state["forward_calls"]) == 1
    assert len(state["stage_calls"]) == 0
    t_fwd = state["forward_calls"][0][0]
    assert t_fwd.topk_ids.dtype == torch.int64
    assert t_fwd.topk_weights.dtype == torch.float32
    assert t_fwd.fc1_alpha is epilogue.fc1_alpha
    assert t_fwd.fc2_alpha is epilogue.fc2_alpha
    assert t_fwd.fc1_norm_const is epilogue.fc1_norm_const

    # (b) DP-only heterogeneous batch (with 0-token ranks) -> stage_inputs.
    vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    vllm_config.parallel_config.data_parallel_size = 4
    with set_forward_context(
        None,
        vllm_config,
        num_tokens=16,
        num_tokens_across_dp=torch.tensor([16, 0, 128, 0], dtype=torch.int32),
    ):
        out = adapter(x, topk_ids, topk_weights)
    assert (out == 3.0).all()
    assert len(state["stage_calls"]) == 1
    assert len(state["compute_staged_calls"]) == 1
    assert state["compute_staged_calls"][0] is None
    _, _, bound, rows_by_rank = state["stage_calls"][0]
    assert bound == 128
    assert rows_by_rank == (16, 0, 128, 0)

    # (c) DP2 x SP2 = EP4: both local_sizes and fallback expansion.
    vllm_config_sp = VllmConfig(device_config=DeviceConfig(device="cpu"))
    vllm_config_sp.parallel_config.data_parallel_size = 2
    with set_forward_context(
        None,
        vllm_config_sp,
        num_tokens=31,
        num_tokens_across_dp=torch.tensor([31, 64], dtype=torch.int32),
    ):
        # Without local_sizes: expands [31, 64] by SP=2 -> (16, 16, 32, 32).
        adapter(x, topk_ids, topk_weights)
        _, _, bound_sp, rows_sp = state["stage_calls"][-1]
        assert bound_sp == 32
        assert rows_sp == (16, 16, 32, 32)

        # With explicit dp_metadata.local_sizes (as MoERunner sets it).
        dp_meta: DPMetadata = fi_ep.get_forward_context().dp_metadata
        with dp_meta.sp_local_sizes(sequence_parallel_size=2, pcp_size=1, use_ep=True):
            adapter(x, topk_ids, topk_weights)
        _, _, bound_ls, rows_ls = state["stage_calls"][-1]
        assert bound_ls == 32
        assert rows_ls == (16, 16, 32, 32)

    # (d) Outer CUDA graph capture without dp_metadata -> uses uniform bucket.
    monkeypatch.setattr(fi_ep, "_is_stream_capturing", lambda: True)
    adapter(x, topk_ids, topk_weights)
    _, _, bound_cap, rows_cap = state["stage_calls"][-1]
    assert bound_cap == 16
    assert rows_cap == (16, 16, 16, 16)


def test_cake_supports_legacy_stage_inputs_without_rows_by_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _install_fake_cake_api(
        monkeypatch, ep_world_size=2, accept_rows_by_rank=False, output_value=1.0
    )
    moe = _make_cake_moe_ns(
        FLASHINFER_MOE_EP_CAKE_NVFP4,
        num_experts=8,
        hidden_dim=1024,
        intermediate_size=256,
        experts_per_token=2,
    )
    dummy = torch.zeros(4, 1, dtype=torch.uint8)
    adapter = FlashInferMoeEp(
        moe,
        FlashInferMoeEpWeights(dummy, dummy, dummy, dummy),
        apply_topk_in_fc1=True,
        weight_format="nvfp4",
    )
    assert adapter._stage_accepts_rows_by_rank is False

    vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    vllm_config.parallel_config.data_parallel_size = 2
    x = torch.zeros(4, 1024, dtype=torch.bfloat16)
    topk_ids = torch.zeros(4, 2, dtype=torch.int32)
    topk_weights = torch.ones(4, 2, dtype=torch.float32)
    with set_forward_context(
        None,
        vllm_config,
        num_tokens=4,
        num_tokens_across_dp=torch.tensor([4, 12], dtype=torch.int32),
    ):
        adapter(x, topk_ids, topk_weights)
    assert len(state["stage_calls"]) == 1
    _, _, bound, rows_by_rank = state["stage_calls"][0]
    assert bound == 12 and rows_by_rank is None


# ---------------------------------------------------------------------------
# 6. kernel_weights() & EPLB views on TransformedCakeNvfp4MegaWeights
# ---------------------------------------------------------------------------


def test_cake_kernel_weights_slice_routed_segments_and_preserve_shared_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_cake_api(monkeypatch, ep_world_size=4)
    moe = _make_cake_moe_ns(
        FLASHINFER_MOE_EP_CAKE_NVFP4,
        num_experts=16,
        hidden_dim=1024,
        intermediate_size=256,
        experts_per_token=4,
    )
    local = 4
    dummy = torch.zeros(local, 1, dtype=torch.uint8)
    fc1_alpha = torch.tensor([1.0, 2.0, 3.0, 4.0])
    fc2_alpha = torch.tensor([5.0, 6.0, 7.0, 8.0])
    fc1_norm = torch.full((local,), 10.0)
    adapter = FlashInferMoeEp(
        moe,
        FlashInferMoeEpWeights(dummy, dummy, dummy, dummy),
        FlashInferMoeEpEpilogue(
            input_norm_const=2.0,
            fc1_alpha=fc1_alpha,
            fc2_alpha=fc2_alpha,
            fc1_norm_const=fc1_norm,
        ),
        apply_topk_in_fc1=True,
        weight_format="nvfp4",
    )

    assert adapter._mega_layer is not None
    tw = adapter._mega_layer._transformed
    w1_fp4, w1_sf, w2_fp4, w2_sf = adapter.kernel_weights()
    assert all(
        t.dtype == torch.uint8 and t.is_contiguous()
        for t in (w1_fp4, w1_sf, w2_fp4, w2_sf)
    )
    assert w1_fp4.shape == (local, 512, 512)
    assert w2_fp4.shape == (local, 1024, 128)
    assert w1_sf.shape[0] == local and w1_sf.numel() == local * 512 * (1024 // 16)
    assert w2_sf.shape[0] == local and w2_sf.numel() == local * 1024 * (256 // 16)
    assert w1_fp4.data_ptr() == tw.w1_fp4.data_ptr()
    assert w1_sf.data_ptr() == tw.w1_sfb.data_ptr()
    assert w2_fp4.data_ptr() == tw.w2_fp4.data_ptr()
    assert w2_sf.data_ptr() == tw.w2_sfb.data_ptr()

    # Simulate EPLB swapping local experts 0 and 1 via expert_weight_views():
    # routed segments mutate in place; trailing shared-expert segment stays intact.
    w1_rpe = tw.w1_sfb.shape[0] // (local + 1)
    w2_rpe = tw.w2_sfb.shape[0] // (local + 1)
    w1_tail_before = tw.w1_sfb[local * w1_rpe :].clone()
    w2_tail_before = tw.w2_sfb[local * w2_rpe :].clone()
    w1_e0_before = tw.w1_sfb[:w1_rpe].clone()
    w1_e1_before = tw.w1_sfb[w1_rpe : 2 * w1_rpe].clone()

    for view in adapter.expert_weight_views():
        tmp = view[0].clone()
        view[0].copy_(view[1])
        view[1].copy_(tmp)

    assert torch.equal(tw.w1_sfb[:w1_rpe], w1_e1_before)
    assert torch.equal(tw.w1_sfb[w1_rpe : 2 * w1_rpe], w1_e0_before)
    assert torch.equal(tw.w1_sfb[local * w1_rpe :], w1_tail_before)
    assert torch.equal(tw.w2_sfb[local * w2_rpe :], w2_tail_before)
    assert fc1_alpha[0].item() == 2.0 and fc1_alpha[1].item() == 1.0
    assert fc2_alpha[0].item() == 6.0 and fc2_alpha[1].item() == 5.0


# ---------------------------------------------------------------------------
# 7. Glm5NextMoE dispatch (42 routed layers + MTP layer 45, separate shared)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "prefix, swiglu_limit",
    [
        ("model.layers.3.mlp", None),
        ("model.layers.45.mlp", 10.0),
    ],
    ids=["routed-layer-3", "mtp-layer-45"],
)
def test_glm5next_moe_dispatch_with_mocked_cake_mega_layer(
    monkeypatch: pytest.MonkeyPatch,
    prefix: str,
    swiglu_limit: float | None,
) -> None:
    """Verify `Glm5NextMoE` routes through `FusedMoEFactory` ->
    `ModelOptNvFp4FusedMoE` -> `FlashInferMoeEpExperts` -> `FlashInferMoeEp`
    with separate `shared_experts`, for both base routed layers and MTP layer 45."""
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.fused_moe import all2all_utils

    # Glm5Next's multimodal wrapper imports glm4_1v -> transformers glm4v image
    # processor -> torchvision, which is absent in minimal CPU test venvs.
    if "torchvision" not in sys.modules:
        try:
            import torchvision  # noqa: F401
        except ImportError:
            tv = types.ModuleType("torchvision")
            tv_t = types.ModuleType("torchvision.transforms")
            tv_v2 = types.ModuleType("torchvision.transforms.v2")
            tv_v2_f = types.ModuleType("torchvision.transforms.v2.functional")
            tv_io = types.ModuleType("torchvision.io")
            tv.transforms = tv_t  # type: ignore[attr-defined]
            tv_t.v2 = tv_v2  # type: ignore[attr-defined]
            tv_v2.functional = tv_v2_f  # type: ignore[attr-defined]
            tv.io = tv_io  # type: ignore[attr-defined]
            for mod_name, mod_obj in (
                ("torchvision", tv),
                ("torchvision.transforms", tv_t),
                ("torchvision.transforms.v2", tv_v2),
                ("torchvision.transforms.v2.functional", tv_v2_f),
                ("torchvision.io", tv_io),
            ):
                monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    from vllm.models.glm5next.common import model as glm_mod
    from vllm.v1.worker.workspace import init_workspace_manager

    state = _install_fake_cake_api(monkeypatch, ep_world_size=4, output_value=2.0)

    vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    vllm_config.model_config = SimpleNamespace(dtype=torch.bfloat16)
    vllm_config.parallel_config.data_parallel_size = 4
    vllm_config.parallel_config.tensor_parallel_size = 1
    vllm_config.parallel_config.enable_expert_parallel = True
    vllm_config.parallel_config.all2all_backend = PASSTHROUGH_ALL2ALL_BACKEND
    vllm_config.kernel_config.moe_backend = FLASHINFER_MOE_EP_CAKE_NVFP4
    vllm_config.kernel_config.flashinfer_moe_ep_combine_dtype = "int8"
    vllm_config.kernel_config.flashinfer_moe_ep_row_schedule = "m64"
    vllm_config.scheduler_config.max_num_batched_tokens = 256

    fake_ep_group = SimpleNamespace(
        world_size=4,
        rank_in_group=0,
        device_group=SimpleNamespace(size=lambda: 4),
    )
    fake_tp_group = SimpleNamespace(
        world_size=1, rank_in_group=0, all_reduce=lambda t: t
    )
    fake_dp_group = SimpleNamespace(world_size=4, rank_in_group=0)
    fake_pcp_group = SimpleNamespace(world_size=1, rank_in_group=0)

    monkeypatch.setattr(parallel_state, "_TP", fake_tp_group)
    monkeypatch.setattr(parallel_state, "_DP", fake_dp_group)
    monkeypatch.setattr(parallel_state, "_EP", fake_ep_group)
    monkeypatch.setattr(parallel_state, "_PCP", fake_pcp_group)
    # Single-process CPU test: bypass dist.all_reduce inside epilogue calibration.
    monkeypatch.setattr(
        fi_experts, "get_ep_group", lambda: SimpleNamespace(world_size=1)
    )
    monkeypatch.setattr(
        fi_ep.current_platform,
        "get_device_capability",
        lambda: DeviceCapability(12, 0),
    )
    monkeypatch.setattr(
        all2all_utils,
        "maybe_make_prepare_finalize",
        lambda *args, **kwargs: PassThroughPrepareAndFinalize(),
    )
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)

    # Minimal ModelOpt NVFP4 quant config (linear shared_experts excluded so
    # Glm5NextMLP stays BF16 CPU-executable without CUDA linear kernels).
    quant_config = ModelOptNvFp4Config(
        is_checkpoint_nvfp4_serialized=True,
        kv_cache_quant_algo=None,
        exclude_modules=[f"{prefix}.shared_experts"],
        group_size=16,
    )
    # Scaled-down valid Cake geometry (H=1024, I=256, E=16 -> 4/rank, top_k=4).
    text_cfg = SimpleNamespace(
        hidden_size=1024,
        moe_intermediate_size=256,
        n_routed_experts=16,
        n_shared_experts=1,
        num_experts_per_tok=4,
        norm_topk_prob=True,
        n_group=1,
        topk_group=1,
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        routed_scaling_factor=2.5,
        hidden_act="silu",
        swiglu_limit=swiglu_limit,
        router_dtype="float32",
    )

    init_workspace_manager(torch.device("cpu"))
    with set_current_vllm_config(vllm_config):
        moe_module = glm_mod.Glm5NextMoE(
            config=text_cfg,
            parallel_config=vllm_config.parallel_config,
            quant_config=quant_config,
            prefix=prefix,
        )
        assert not moe_module.use_mega_moe
        assert moe_module.shared_experts is not None

        routed = moe_module.experts.routed_experts
        assert isinstance(routed.quant_method, ModelOptNvFp4FusedMoE)
        assert (
            routed.quant_method.nvfp4_backend is NvFp4MoeBackend.FLASHINFER_MOE_EP_CAKE
        )
        assert routed.quant_method.experts_cls is FlashInferMoeEpExperts

        # Populate valid scales (including a gate/up mismatch on expert 0).
        with torch.no_grad():
            routed.w13_weight.zero_()
            routed.w2_weight.zero_()
            routed.w13_weight_scale.fill_(1.0)
            routed.w2_weight_scale.fill_(1.0)
            routed.w13_weight_scale_2.fill_(0.01)
            routed.w13_weight_scale_2[0, 1] = 0.02  # ratio=2.0 on expert 0
            routed.w2_weight_scale_2.fill_(0.05)
            routed.w13_input_scale.fill_(0.004)
            routed.w2_input_scale.fill_(0.002)
            moe_module.gate.weight.data = torch.zeros_like(
                moe_module.gate.weight.data, dtype=torch.bfloat16
            )
            moe_module.gate.e_score_correction_bias.zero_()

        routed.quant_method.process_weights_after_loading(routed)

        # Verify Cake config & scale folding reached the mocked MegaLayer.
        assert len(state["init_calls"]) == 1
        assert len(state["warmup_calls"]) == 1
        _, _, _, mega_cfg = state["init_calls"][0]
        assert mega_cfg.megakernel.combine_dtype == "int8"
        assert mega_cfg.megakernel.row_schedule == "m64"
        assert mega_cfg.megakernel.gate_up_clamp == swiglu_limit
        assert mega_cfg.megakernel.input_norm_const == pytest.approx(1.0 / 0.004)
        # Expert 0 had ratio=2 folded into w2_weight_scale_2 (0.05 * 2 = 0.10)
        # and w2_input_scale[0] divided by 2 (0.001), while other experts kept
        # 0.002 -> w2_amax stays 0.002, fc2_alpha[0] = 0.10 * 0.002.
        assert routed.quant_method.moe_kernel is not None
        fused_experts = routed.quant_method.moe_kernel.fused_experts
        assert isinstance(fused_experts, FlashInferMoeEpExperts)
        adapter = fused_experts._adapter
        assert adapter is not None
        assert adapter._epilogue is not None
        assert adapter._epilogue.fc2_alpha is not None
        assert adapter._epilogue.fc2_alpha[0].item() == pytest.approx(0.10 * 0.002)
        assert adapter._epilogue.fc2_alpha[1].item() == pytest.approx(0.05 * 0.002)

        # Replace shared_experts forward with deterministic +5.0 contribution
        # so we verify routed (+2.0) + shared (+5.0) = +7.0 through Glm5NextMoE.
        monkeypatch.setattr(
            moe_module.shared_experts,
            "forward",
            lambda x: torch.full_like(x, 5.0),
        )
        # Stub fused_grouped_topk on CPU (the real op is CUDA-only).
        monkeypatch.setattr(
            "vllm.model_executor.layers.fused_moe.router.grouped_topk_router.fused_grouped_topk",
            lambda hidden_states, gating_output, topk, *args, **kwargs: (
                torch.full(
                    (hidden_states.shape[0], topk),
                    1.0 / topk,
                    dtype=torch.float32,
                ),
                torch.arange(topk, dtype=torch.int32)
                .unsqueeze(0)
                .expand(hidden_states.shape[0], topk)
                .contiguous(),
            ),
        )

        x = torch.zeros(6, 1024, dtype=torch.bfloat16)
        with set_forward_context(
            None,
            vllm_config,
            num_tokens=6,
            num_tokens_across_dp=torch.tensor([6, 0, 24, 0], dtype=torch.int32),
        ):
            out = moe_module(x)

        assert out.shape == (6, 1024)
        assert out.dtype == torch.bfloat16
        assert torch.equal(out, torch.full_like(x, 7.0))
        assert len(state["stage_calls"]) == 1
        _, _, bound, rows_by_rank = state["stage_calls"][0]
        assert bound == 24
        assert rows_by_rank == (6, 0, 24, 0)


def test_glm5next_moe_cpu_device_bypasses_cuda_custom_op_on_cuda_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulate a CUDA host (`current_platform.is_cpu() == False`) running a
    CPU-device `Glm5NextMoE` unit test: `MoERunner._select_forward()` must pick
    the Python `_moe_forward_shared` entry instead of the CUDA-keyed custom op
    `torch.ops.vllm.moe_forward_shared`."""
    from vllm.model_executor.layers.fused_moe.runner import moe_runner as mr_mod

    monkeypatch.setattr(mr_mod.current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(mr_mod.current_platform, "is_tpu", lambda: False)
    monkeypatch.setattr(
        torch.ops.vllm,
        "moe_forward_shared",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            NotImplementedError(
                "Could not run 'vllm::moe_forward_shared' with arguments from "
                "the 'CPU' backend."
            )
        ),
    )
    test_glm5next_moe_dispatch_with_mocked_cake_mega_layer(
        monkeypatch, "model.layers.3.mlp", None
    )


# ---------------------------------------------------------------------------
# 7b. Unquantized BF16 MoE (e.g. MTP layer 45) under FlashInfer MoE-EP
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("moe_backend", sorted(FLASHINFER_MOE_EP_BACKENDS))
def test_unquantized_moe_falls_through_from_flashinfer_moe_ep_and_uses_ag_rs(
    monkeypatch: pytest.MonkeyPatch,
    moe_backend: str,
) -> None:
    """Unquantized layers (e.g. GLM-5.3-Flash MTP layer 45 excluded from NVFP4)
    fall through to auto unquantized experts and receive AgRs/NoDPEP
    prepare/finalize instead of PassThroughPrepareAndFinalize."""
    from vllm.distributed.device_communicators.all2all import (
        AgRsAll2AllManager,
        PassThroughAll2AllManager,
    )
    from vllm.model_executor.layers.fused_moe import all2all_utils
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
    from vllm.model_executor.layers.fused_moe.oracle import unquantized as oracle_unq
    from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
        UnquantizedMoeBackend,
        make_unquantized_moe_kernel,
        select_unquantized_moe_backend,
    )
    from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
        MoEPrepareAndFinalizeNaiveDPEPModular,
    )
    from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
        MoEPrepareAndFinalizeNoDPEPModular,
    )

    assert issubclass(PassThroughAll2AllManager, AgRsAll2AllManager)
    assert FlashInferMoeEpExperts.uses_passthrough_all2all() is True
    assert TritonExperts.uses_passthrough_all2all() is False

    # Simulate an SM120 CUDA host so _get_priority_backends runs its CUDA path.
    monkeypatch.setattr(oracle_unq.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(oracle_unq.current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(oracle_unq.current_platform, "is_tpu", lambda: False)
    monkeypatch.setattr(oracle_unq.current_platform, "is_out_of_tree", lambda: False)
    monkeypatch.setattr(
        oracle_unq.current_platform,
        "is_device_capability_family",
        lambda _fam: False,
    )
    monkeypatch.setattr(
        oracle_unq.current_platform,
        "get_device_capability",
        lambda: DeviceCapability(12, 0),
    )
    monkeypatch.setattr(
        TritonExperts, "_supports_current_device", staticmethod(lambda: True)
    )

    # DP+EP (use_all2all_kernels=True) under passthrough -> NaiveDPEP (AgRs).
    parallel_dp_ep = FusedMoEParallelConfig(
        tp_size=1,
        pcp_size=1,
        dp_size=8,
        ep_size=8,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=1,
        use_ep=True,
        all2all_backend=PASSTHROUGH_ALL2ALL_BACKEND,
        enable_eplb=False,
    )
    moe_dp_ep = FusedMoEConfig(
        num_experts=288,
        experts_per_token=8,
        hidden_dim=4096,
        intermediate_size=2048,
        num_local_experts=36,
        num_logical_experts=288,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.DeepSeekV3,
        moe_parallel_config=parallel_dp_ep,
        in_dtype=torch.bfloat16,
        moe_backend=moe_backend,
        max_num_tokens=16384,
        swiglu_limit=None,
    )
    backend, experts_cls = select_unquantized_moe_backend(moe_dp_ep)
    assert backend != UnquantizedMoeBackend.NONE
    assert experts_cls is not None
    assert not experts_cls.uses_passthrough_all2all()

    monkeypatch.setattr(
        all2all_utils,
        "get_ep_all2all_manager",
        lambda: SimpleNamespace(world_size=8),
    )
    kernel_dp_ep = make_unquantized_moe_kernel(
        quant_config=FusedMoEConfig.make_quant_config()
        if hasattr(FusedMoEConfig, "make_quant_config")
        else mk.FusedMoEQuantConfig.make(),
        moe_config=moe_dp_ep,
        backend=UnquantizedMoeBackend.TRITON,
        experts_cls=TritonExperts,
    )
    assert isinstance(
        kernel_dp_ep.prepare_finalize, MoEPrepareAndFinalizeNaiveDPEPModular
    )
    assert kernel_dp_ep.prepare_finalize.num_dispatchers() == 8
    assert kernel_dp_ep.prepare_finalize.is_sequence_parallel is False

    # DP4 x SP4 = EP16 -> NaiveDPEP with is_sequence_parallel=True.
    parallel_sp_ep = FusedMoEParallelConfig(
        tp_size=4,
        pcp_size=1,
        dp_size=4,
        ep_size=16,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=4,
        use_ep=True,
        all2all_backend=PASSTHROUGH_ALL2ALL_BACKEND,
        enable_eplb=False,
    )
    moe_sp_ep = FusedMoEConfig(
        num_experts=288,
        experts_per_token=8,
        hidden_dim=4096,
        intermediate_size=2048,
        num_local_experts=18,
        num_logical_experts=288,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.DeepSeekV3,
        moe_parallel_config=parallel_sp_ep,
        in_dtype=torch.bfloat16,
        moe_backend=moe_backend,
        max_num_tokens=16384,
        swiglu_limit=None,
    )
    monkeypatch.setattr(
        all2all_utils,
        "get_ep_all2all_manager",
        lambda: SimpleNamespace(world_size=16),
    )
    kernel_sp_ep = make_unquantized_moe_kernel(
        quant_config=mk.FusedMoEQuantConfig.make(),
        moe_config=moe_sp_ep,
        backend=UnquantizedMoeBackend.TRITON,
        experts_cls=TritonExperts,
    )
    assert isinstance(
        kernel_sp_ep.prepare_finalize, MoEPrepareAndFinalizeNaiveDPEPModular
    )
    assert kernel_sp_ep.prepare_finalize.num_dispatchers() == 16
    assert kernel_sp_ep.prepare_finalize.is_sequence_parallel is True

    # TP-only EP (use_all2all_kernels=False) -> NoDPEP (TP all-reduce path).
    parallel_tp_ep = FusedMoEParallelConfig(
        tp_size=8,
        pcp_size=1,
        dp_size=1,
        ep_size=8,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=1,
        use_ep=True,
        all2all_backend=PASSTHROUGH_ALL2ALL_BACKEND,
        enable_eplb=False,
    )
    moe_tp_ep = FusedMoEConfig(
        num_experts=288,
        experts_per_token=8,
        hidden_dim=4096,
        intermediate_size=2048,
        num_local_experts=36,
        num_logical_experts=288,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.DeepSeekV3,
        moe_parallel_config=parallel_tp_ep,
        in_dtype=torch.bfloat16,
        moe_backend=moe_backend,
        max_num_tokens=16384,
        swiglu_limit=None,
    )
    kernel_tp_ep = make_unquantized_moe_kernel(
        quant_config=mk.FusedMoEQuantConfig.make(),
        moe_config=moe_tp_ep,
        backend=UnquantizedMoeBackend.TRITON,
        experts_cls=TritonExperts,
    )
    assert isinstance(kernel_tp_ep.prepare_finalize, MoEPrepareAndFinalizeNoDPEPModular)

    # Passthrough experts still get PassThroughPrepareAndFinalize.
    pf_mega = all2all_utils.maybe_make_prepare_finalize(
        moe=moe_dp_ep,
        quant_config=mk.FusedMoEQuantConfig.make(),
        allow_new_interface=True,
        use_passthrough=FlashInferMoeEpExperts.uses_passthrough_all2all(),
    )
    assert isinstance(pf_mega, PassThroughPrepareAndFinalize)


def test_passthrough_all2all_manager_supports_ag_rs_and_rejects_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PassThroughAll2AllManager delegates dispatch/combine to AgRs without
    allocating buffers, while get_handle() still raises."""
    from vllm.distributed.device_communicators import all2all as a2a_mod
    from vllm.distributed.device_communicators.all2all import PassThroughAll2AllManager

    calls: list[tuple[str, Any]] = []

    class _FakeGroup:
        world_size = 2
        rank_in_group = 0
        device_communicator = None

        def all_gatherv(self, tensors, dim=0, sizes=None):
            calls.append(("all_gatherv", sizes))
            return [torch.cat([t, t], dim=dim) for t in tensors]

        def reduce_scatterv_into_output(self, x, out, dim=0, sizes=None):
            calls.append(("reduce_scatterv_into_output", sizes))
            out.copy_(x[: out.shape[0]])
            return out

    fake_ep = _FakeGroup()
    fake_dp = _FakeGroup()
    monkeypatch.setattr(a2a_mod, "get_ep_group", lambda: fake_ep)
    monkeypatch.setattr(a2a_mod, "get_dp_group", lambda: fake_dp)
    monkeypatch.setattr(a2a_mod, "get_pcp_group", lambda: SimpleNamespace(world_size=1))

    def _fake_base_init(self, cpu_group, tcp_store_group=None) -> None:
        self.dp_world_size = 2
        self.tp_group = SimpleNamespace(world_size=1)

    monkeypatch.setattr(a2a_mod.All2AllManagerBase, "__init__", _fake_base_init)

    mgr = PassThroughAll2AllManager(cpu_group=None)
    with pytest.raises(RuntimeError, match="passthrough has no all2all handle"):
        mgr.get_handle({})

    vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    vllm_config.parallel_config.data_parallel_size = 2
    x = torch.ones(4, 8, dtype=torch.bfloat16)
    topk_w = torch.ones(4, 2, dtype=torch.float32)
    topk_i = torch.zeros(4, 2, dtype=torch.int32)
    with set_forward_context(
        None,
        vllm_config,
        num_tokens=4,
        num_tokens_across_dp=torch.tensor([4, 4], dtype=torch.int32),
    ):
        dp_meta = a2a_mod.get_forward_context().dp_metadata
        assert dp_meta is not None
        dp_meta.local_sizes = [4, 4]
        dispatched = mgr.dispatch(x, topk_w, topk_i, is_sequence_parallel=False)
        assert len(dispatched) == 3
        gx = dispatched[0]
        assert gx.shape == (8, 8)
        out = torch.empty_like(x)
        mgr.combine_into_output(gx, out, is_sequence_parallel=False)
        assert torch.equal(out, x)
    assert calls == [
        ("all_gatherv", [4, 4]),
        ("reduce_scatterv_into_output", [4, 4]),
    ]


def test_modular_kernel_m_full_zero_respects_uses_passthrough_all2all() -> None:
    """With all2all_backend='passthrough', M_full == 0 returns early for
    non-passthrough fallback experts, but still invokes passthrough experts."""
    parallel = FusedMoEParallelConfig(
        tp_size=1,
        pcp_size=1,
        dp_size=8,
        ep_size=8,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=1,
        use_ep=True,
        all2all_backend=PASSTHROUGH_ALL2ALL_BACKEND,
        enable_eplb=False,
    )
    moe = FusedMoEConfig(
        num_experts=16,
        experts_per_token=2,
        hidden_dim=64,
        intermediate_size=32,
        num_local_experts=2,
        num_logical_experts=16,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.DeepSeekV3,
        moe_parallel_config=parallel,
        in_dtype=torch.bfloat16,
        moe_backend=FLASHINFER_MOE_EP_CAKE_NVFP4,
        max_num_tokens=64,
        swiglu_limit=None,
    )

    class _DummyExperts(mk.FusedMoEExpertsModular):
        _uses_pt = False

        def __init__(self, moe_config, quant_config):
            super().__init__(moe_config, quant_config)
            self.apply_calls = 0

        @staticmethod
        def uses_passthrough_all2all() -> bool:
            return _DummyExperts._uses_pt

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

        def apply(self, output, *args, **kwargs):
            self.apply_calls += 1

    quant_cfg = mk.FusedMoEQuantConfig.make()
    empty_a = torch.empty(0, 64, dtype=torch.bfloat16)
    w1 = torch.zeros(2, 64, 64, dtype=torch.bfloat16)
    w2 = torch.zeros(2, 64, 32, dtype=torch.bfloat16)
    topk_w = torch.empty(0, 2, dtype=torch.float32)
    topk_i = torch.empty(0, 2, dtype=torch.int32)

    _DummyExperts._uses_pt = False
    exp_non_pt = _DummyExperts(moe, quant_cfg)
    kernel_non_pt = mk.FusedMoEKernel(PassThroughPrepareAndFinalize(), exp_non_pt)
    res_non_pt = kernel_non_pt.apply(
        hidden_states=empty_a,
        w1=w1,
        w2=w2,
        topk_weights=topk_w,
        topk_ids=topk_i,
        activation=MoEActivation.SILU,
        global_num_experts=16,
        expert_map=None,
        apply_router_weight_on_input=False,
    )
    assert isinstance(res_non_pt, torch.Tensor) and res_non_pt.shape == (0, 64)
    assert exp_non_pt.apply_calls == 0

    _DummyExperts._uses_pt = True
    exp_pt = _DummyExperts(moe, quant_cfg)
    kernel_pt = mk.FusedMoEKernel(PassThroughPrepareAndFinalize(), exp_pt)
    res_pt = kernel_pt.apply(
        hidden_states=empty_a,
        w1=w1,
        w2=w2,
        topk_weights=topk_w,
        topk_ids=topk_i,
        activation=MoEActivation.SILU,
        global_num_experts=16,
        expert_map=None,
        apply_router_weight_on_input=False,
    )
    assert isinstance(res_pt, torch.Tensor) and res_pt.shape == (0, 64)
    assert exp_pt.apply_calls == 1


def test_glm5next_mtp_layer45_unquantized_bf16_under_cake_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduce GLM-5.3-Flash-NVFP4 MTP layer 45 (routed experts excluded to
    BF16) under `--moe-backend flashinfer_moe_ep_cake_nvfp4`: layer startup
    succeeds and builds a NaiveDPEP (AgRs) kernel instead of crashing."""
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.fused_moe import all2all_utils
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
    from vllm.model_executor.layers.fused_moe.oracle import unquantized as oracle_unq
    from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
        MoEPrepareAndFinalizeNaiveDPEPModular,
    )
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
        UnquantizedFusedMoEMethod,
    )

    if "torchvision" not in sys.modules:
        try:
            import torchvision  # noqa: F401
        except ImportError:
            tv = types.ModuleType("torchvision")
            tv_t = types.ModuleType("torchvision.transforms")
            tv_v2 = types.ModuleType("torchvision.transforms.v2")
            tv_v2_f = types.ModuleType("torchvision.transforms.v2.functional")
            tv_io = types.ModuleType("torchvision.io")
            tv.transforms = tv_t  # type: ignore[attr-defined]
            tv_t.v2 = tv_v2  # type: ignore[attr-defined]
            tv_v2.functional = tv_v2_f  # type: ignore[attr-defined]
            tv.io = tv_io  # type: ignore[attr-defined]
            for mod_name, mod_obj in (
                ("torchvision", tv),
                ("torchvision.transforms", tv_t),
                ("torchvision.transforms.v2", tv_v2),
                ("torchvision.transforms.v2.functional", tv_v2_f),
                ("torchvision.io", tv_io),
            ):
                monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    from vllm.models.glm5next.common import model as glm_mod

    vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    vllm_config.model_config = SimpleNamespace(dtype=torch.bfloat16)
    vllm_config.parallel_config.data_parallel_size = 8
    vllm_config.parallel_config.tensor_parallel_size = 1
    vllm_config.parallel_config.enable_expert_parallel = True
    vllm_config.parallel_config.all2all_backend = PASSTHROUGH_ALL2ALL_BACKEND
    vllm_config.kernel_config.moe_backend = FLASHINFER_MOE_EP_CAKE_NVFP4
    vllm_config.scheduler_config.max_num_batched_tokens = 16384

    monkeypatch.setattr(
        parallel_state,
        "_TP",
        SimpleNamespace(world_size=1, rank_in_group=0, all_reduce=lambda t: t),
    )
    monkeypatch.setattr(
        parallel_state, "_DP", SimpleNamespace(world_size=8, rank_in_group=0)
    )
    monkeypatch.setattr(
        parallel_state,
        "_EP",
        SimpleNamespace(
            world_size=8,
            rank_in_group=0,
            device_group=SimpleNamespace(size=lambda: 8),
        ),
    )
    monkeypatch.setattr(
        parallel_state, "_PCP", SimpleNamespace(world_size=1, rank_in_group=0)
    )
    monkeypatch.setattr(oracle_unq.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(oracle_unq.current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(oracle_unq.current_platform, "is_tpu", lambda: False)
    monkeypatch.setattr(oracle_unq.current_platform, "is_out_of_tree", lambda: False)
    monkeypatch.setattr(
        oracle_unq.current_platform, "is_device_capability_family", lambda _f: False
    )
    monkeypatch.setattr(
        oracle_unq.current_platform,
        "get_device_capability",
        lambda: DeviceCapability(12, 0),
    )
    monkeypatch.setattr(
        TritonExperts, "_supports_current_device", staticmethod(lambda: True)
    )
    monkeypatch.setattr(
        all2all_utils, "get_ep_all2all_manager", lambda: SimpleNamespace(world_size=8)
    )

    quant_config = ModelOptNvFp4Config(
        is_checkpoint_nvfp4_serialized=True,
        kv_cache_quant_algo=None,
        exclude_modules=["model.layers.45.mlp"],
        group_size=16,
    )
    text_cfg = SimpleNamespace(
        hidden_size=1024,
        moe_intermediate_size=256,
        n_routed_experts=16,
        n_shared_experts=1,
        num_experts_per_tok=4,
        norm_topk_prob=True,
        n_group=1,
        topk_group=1,
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        routed_scaling_factor=2.5,
        hidden_act="silu",
        swiglu_limit=None,
        router_dtype="float32",
    )

    with set_current_vllm_config(vllm_config):
        mtp_moe = glm_mod.Glm5NextMoE(
            config=text_cfg,
            parallel_config=vllm_config.parallel_config,
            quant_config=quant_config,
            prefix="model.layers.45.mlp",
        )
        routed = mtp_moe.experts.routed_experts
        assert isinstance(routed.quant_method, UnquantizedFusedMoEMethod)
        routed.quant_method.process_weights_after_loading(routed)
        assert routed.quant_method.moe_kernel is not None
        assert isinstance(
            routed.quant_method.moe_kernel.prepare_finalize,
            MoEPrepareAndFinalizeNaiveDPEPModular,
        )


@pytest.mark.parametrize(
    "backend",
    [FLASHINFER_MOE_EP_CAKE, FLASHINFER_MOE_EP_CAKE_NVFP4],
)
def test_nvfp4_weight_only_falls_back_to_humming_under_cake_and_passthrough(
    sm120_host: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
) -> None:
    """Layer 45 nvfp4_weight_only (W4A16) must fall back cleanly to Humming
    with NaiveDPEP (AgRs) under all2all_backend='passthrough' instead of
    crashing or forcing BF16, and nvfp4_per_token also falls through cleanly."""
    from vllm.model_executor.layers.fused_moe import all2all_utils
    from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_moe import (
        FlashInferCuteDSLExperts,
    )
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingGroupedExperts,
    )
    from vllm.model_executor.layers.fused_moe.oracle import nvfp4 as oracle_nvfp4
    from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
        MoEPrepareAndFinalizeNaiveDPEPModular,
    )
    from vllm.model_executor.layers.quantization.online.nvfp4 import (
        Nvfp4OnlineMoEMethod,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kNvfp4DynamicToken,
    )

    del sm120_host
    monkeypatch.setattr(
        oracle_nvfp4,
        "prioritize_humming",
        lambda bs: (
            [NvFp4MoeBackend.HUMMING] + [b for b in bs if b != NvFp4MoeBackend.HUMMING]
        ),
    )
    monkeypatch.setattr(
        HummingGroupedExperts,
        "_supports_current_device",
        staticmethod(lambda: True),
    )
    monkeypatch.setattr(
        all2all_utils, "get_ep_all2all_manager", lambda: SimpleNamespace(world_size=12)
    )

    vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    vllm_config.parallel_config.data_parallel_size = 3
    vllm_config.parallel_config.tensor_parallel_size = 4
    vllm_config.parallel_config.enable_expert_parallel = True
    vllm_config.parallel_config.all2all_backend = PASSTHROUGH_ALL2ALL_BACKEND
    vllm_config.kernel_config.moe_backend = backend

    parallel = FusedMoEParallelConfig(
        tp_size=4,
        pcp_size=1,
        dp_size=3,
        ep_size=12,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=4,
        use_ep=True,
        all2all_backend=PASSTHROUGH_ALL2ALL_BACKEND,
        enable_eplb=True,
    )
    moe = FusedMoEConfig(
        num_experts=300,
        experts_per_token=8,
        hidden_dim=4096,
        intermediate_size=2048,
        num_local_experts=25,
        num_logical_experts=288,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.DeepSeekV3,
        moe_parallel_config=parallel,
        in_dtype=torch.bfloat16,
        max_num_tokens=16384,
        moe_backend=backend,
        swiglu_limit=None,
    )

    with set_current_vllm_config(vllm_config):
        # Online nvfp4_weight_only (Layer 45 MTP) -> falls back to Humming W4A16.
        online_method = Nvfp4OnlineMoEMethod(moe=moe, activation_quant_key=None)
        assert online_method.nvfp4_backend == NvFp4MoeBackend.HUMMING
        assert online_method.experts_cls is HummingGroupedExperts
        assert not online_method.experts_cls.uses_passthrough_all2all()

        pf = all2all_utils.maybe_make_prepare_finalize(
            moe,
            quant_config=None,
            allow_new_interface=True,
            use_monolithic=online_method.experts_cls.is_monolithic(),
            use_passthrough=online_method.experts_cls.uses_passthrough_all2all(),
        )
        assert isinstance(pf, MoEPrepareAndFinalizeNaiveDPEPModular)

        # Unsupported reasons explicitly report both A16 and per-token activations.
        reasons_a16 = fi_ep.flashinfer_moe_ep_unsupported_reasons(
            moe, kNvfp4Static, None
        )
        assert any("A16 activations" in r for r in reasons_a16)
        reasons_tok = fi_ep.flashinfer_moe_ep_unsupported_reasons(
            moe, kNvfp4Static, kNvfp4DynamicToken
        )
        assert any("per-token activations" in r for r in reasons_tok)

        # Per-token NVFP4 activation (e.g. nvfp4_per_token override) falls through
        # from FlashInfer MoE-EP rather than crashing on the explicit backend name.
        monkeypatch.setattr(
            FlashInferCuteDSLExperts,
            "is_supported_config",
            staticmethod(lambda *a, **kw: (True, None)),
        )
        monkeypatch.setattr(
            HummingGroupedExperts,
            "_supports_current_device",
            staticmethod(lambda: False),
        )
        pt_backend, pt_cls = select_nvfp4_moe_backend(
            moe, kNvfp4Static, kNvfp4DynamicToken
        )
        assert pt_backend == NvFp4MoeBackend.FLASHINFER_CUTEDSL
        assert pt_cls is FlashInferCuteDSLExperts


# ---------------------------------------------------------------------------
# 7c. Cake workspace token budget, SP sharding, and rank-uniform chunking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ep_world_size, sp_size, max_num_tokens, expected_cap",
    [
        (4, 1, 16384, 2048),
        (8, 1, 16384, 1024),
        (8, 2, 16384, 1024),
        (12, 4, 16384, 640),
        (12, 4, 512, 128),  # sp_max_tokens=128 < default_cap=640
        (16, 1, 16384, 512),
        (16, 4, 16384, 512),
        (32, 1, 16384, 256),
        (16, 4, 1024, 256),  # sp_max_tokens=256 < default_cap=512
        (8, 1, 256, 256),  # small batch does not over-allocate
    ],
)
def test_cake_workspace_max_tokens_scales_with_ep_and_sp(
    monkeypatch: pytest.MonkeyPatch,
    ep_world_size: int,
    sp_size: int,
    max_num_tokens: int,
    expected_cap: int,
) -> None:
    monkeypatch.delenv("VLLM_FLASHINFER_MOE_EP_CAKE_MAX_TOKENS", raising=False)
    moe = _make_cake_moe_ns(
        FLASHINFER_MOE_EP_CAKE_NVFP4,
        max_num_tokens=max_num_tokens,
        moe_parallel_config=SimpleNamespace(
            use_ep=True,
            ep_size=ep_world_size,
            tp_size=sp_size,
            dp_size=max(1, ep_world_size // sp_size),
            sp_size=sp_size,
            pcp_size=1,
            use_batched_activation_format=False,
        ),
    )
    assert (
        resolve_cake_max_tokens_per_rank(moe, ep_world_size, vllm_config=None)
        == expected_cap
    )


def test_cake_workspace_max_tokens_override_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    moe = _make_cake_moe_ns(
        FLASHINFER_MOE_EP_CAKE_NVFP4,
        max_num_tokens=16384,
        moe_parallel_config=SimpleNamespace(sp_size=1),
    )
    cfg = SimpleNamespace(additional_config={"flashinfer_moe_ep_cake_max_tokens": 2048})
    monkeypatch.delenv("VLLM_FLASHINFER_MOE_EP_CAKE_MAX_TOKENS", raising=False)
    assert resolve_cake_max_tokens_per_rank(moe, 16, vllm_config=cfg) == 2048

    monkeypatch.setenv("VLLM_FLASHINFER_MOE_EP_CAKE_MAX_TOKENS", "768")
    assert resolve_cake_max_tokens_per_rank(moe, 16, vllm_config=cfg) == 768

    monkeypatch.setenv("VLLM_FLASHINFER_MOE_EP_CAKE_MAX_TOKENS", "0")
    with pytest.raises(ValueError, match="flashinfer_moe_ep_cake_max_tokens"):
        resolve_cake_max_tokens_per_rank(moe, 16, vllm_config=None)

    monkeypatch.setenv("VLLM_FLASHINFER_MOE_EP_CAKE_MAX_TOKENS", "40000")
    with pytest.raises(ValueError, match="32640"):
        resolve_cake_max_tokens_per_rank(moe, 16, vllm_config=None)

    monkeypatch.delenv("VLLM_FLASHINFER_MOE_EP_CAKE_MAX_TOKENS", raising=False)
    bad_cfg = SimpleNamespace(
        additional_config={"flashinfer_moe_ep_cake_max_tokens": True}
    )
    with pytest.raises(ValueError, match="positive integer"):
        resolve_cake_max_tokens_per_rank(moe, 16, vllm_config=bad_cfg)


def test_cake_chunked_execution_scheduled_and_eager_preserves_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a batch exceeds Cake's bounded workspace capacity, every EP rank
    runs the same chunk count, exhausted/idle ranks submit 0-row chunks without
    deadlock, and output rows match single-launch execution exactly."""
    monkeypatch.setenv("VLLM_FLASHINFER_MOE_EP_CAKE_MAX_TOKENS", "32")
    state = _install_fake_cake_api(
        monkeypatch,
        ep_world_size=4,
        output_fn=lambda h: h + 1.0,
    )
    moe = _make_cake_moe_ns(
        FLASHINFER_MOE_EP_CAKE_NVFP4,
        num_experts=16,
        hidden_dim=1024,
        intermediate_size=256,
        experts_per_token=4,
        max_num_tokens=256,
        moe_parallel_config=SimpleNamespace(sp_size=1),
    )
    dummy = torch.zeros(4, 1, dtype=torch.uint8)
    adapter = FlashInferMoeEp(
        moe,
        FlashInferMoeEpWeights(dummy, dummy, dummy, dummy),
        apply_topk_in_fc1=True,
        weight_format="nvfp4",
    )
    assert adapter._max_num_tokens == 32
    assert state["init_calls"][0][1].max_tokens_per_rank == 32

    # (a) Scheduled heterogeneous DP batch: rank 0 has 50 rows, rank 1 has 0,
    # rank 2 has 80 rows, rank 3 has 10 -> bound=80 -> 3 chunks (32, 32, 16).
    x = torch.arange(50 * 1024, dtype=torch.bfloat16).reshape(50, 1024)
    topk_ids = torch.zeros(50, 4, dtype=torch.int32)
    topk_weights = torch.ones(50, 4, dtype=torch.float32)

    vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    vllm_config.parallel_config.data_parallel_size = 4
    with set_forward_context(
        None,
        vllm_config,
        num_tokens=50,
        num_tokens_across_dp=torch.tensor([50, 0, 80, 10], dtype=torch.int32),
    ):
        out = adapter(x, topk_ids, topk_weights)

    assert torch.equal(out, x + 1.0)
    assert len(state["stage_calls"]) == 3
    recorded = [
        (t.hidden_states.shape[0], bound, rows)
        for t, _, bound, rows in state["stage_calls"]
    ]
    assert recorded == [
        (32, 32, (32, 0, 32, 10)),
        (18, 32, (18, 0, 32, 0)),
        (0, 16, (0, 0, 16, 0)),
    ]

    # (b) Idle rank (rank 1 with 0 local rows) still participates in all 3 chunks.
    state["stage_calls"].clear()
    empty_x = torch.empty(0, 1024, dtype=torch.bfloat16)
    empty_ids = torch.empty(0, 4, dtype=torch.int32)
    empty_w = torch.empty(0, 4, dtype=torch.float32)
    vllm_config_idle = VllmConfig(device_config=DeviceConfig(device="cpu"))
    vllm_config_idle.parallel_config.data_parallel_size = 4
    vllm_config_idle.parallel_config.data_parallel_rank = 1
    with set_forward_context(
        None,
        vllm_config_idle,
        num_tokens=0,
        num_tokens_across_dp=torch.tensor([50, 0, 80, 10], dtype=torch.int32),
    ):
        out_idle = adapter(empty_x, empty_ids, empty_w)
    assert out_idle.shape == (0, 1024)
    assert [(t.hidden_states.shape[0], b) for t, _, b, _ in state["stage_calls"]] == [
        (0, 32),
        (0, 32),
        (0, 16),
    ]

    # (c) Unscheduled eager batch exceeding cap -> chunks via forward().
    monkeypatch.setattr(fi_ep, "_is_stream_capturing", lambda: False)
    state["forward_calls"].clear()
    x_eager = torch.arange(70 * 1024, dtype=torch.bfloat16).reshape(70, 1024)
    out_eager = adapter(
        x_eager,
        torch.zeros(70, 4, dtype=torch.int32),
        torch.ones(70, 4, dtype=torch.float32),
    )
    assert torch.equal(out_eager, x_eager + 1.0)
    assert [t.hidden_states.shape[0] for t, _, _ in state["forward_calls"]] == [
        32,
        32,
        6,
    ]


# ---------------------------------------------------------------------------
# 8. Real FlashInfer #8634 / 0rz/flashinfer#5 CPU contract verification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("combine_dtype", ["bf16", "int8"])
@pytest.mark.parametrize("swiglu_limit", [None, 10.0])
def test_cake_adapter_matches_real_flashinfer_api_contract(
    monkeypatch: pytest.MonkeyPatch,
    combine_dtype: str,
    swiglu_limit: float | None,
) -> None:
    """Construct the real FlashInfer `Sm120_Nvfp4_Nvfp4_Bf16_Cake_MegaMoeConfig`,
    `PrequantizedMoEWeights`, and `TransformedCakeNvfp4MegaWeights` on CPU to
    catch any API/layout drift against `FI#8634` / `0rz/flashinfer#5`."""
    moe_ep = pytest.importorskip("flashinfer.moe_ep")
    cake_cfg_cls = getattr(moe_ep, "Sm120_Nvfp4_Nvfp4_Bf16_Cake_MegaMoeConfig", None)
    if cake_cfg_cls is None:
        pytest.skip(
            "Installed FlashInfer lacks Sm120_Nvfp4_Nvfp4_Bf16_Cake_MegaMoeConfig"
        )
    assert cake_cfg_cls is not None

    from flashinfer.moe_ep.backends.mega.kernel.sm120.nvfp4_nvfp4_bf16_cake import (
        preprocess_nvfp4_mega_weights,
    )

    assert fi_ep._stage_inputs_accepts_rows_by_rank(moe_ep.MoEEpMegaLayer.stage_inputs)

    layer_args: list[tuple] = []

    class CapturingMegaLayer:
        supports_output_view = True

        def __init__(self, bootstrap, fleet_params, weight_pack, backend) -> None:
            layer_args.append((bootstrap, fleet_params, weight_pack, backend))
            self._transformed = preprocess_nvfp4_mega_weights(
                weight_pack,
                hidden_size=fleet_params.token_hidden_size,
                intermediate_size=backend.megakernel.intermediate_size,
            )

        def stage_inputs(
            self, t, *, workspace=None, compile_tokens_per_rank=None, rows_by_rank=None
        ) -> None:
            pass

        def destroy(self) -> None:
            pass

    monkeypatch.delenv("VLLM_FLASHINFER_MOE_EP_COMBINE_DTYPE", raising=False)
    monkeypatch.delenv("VLLM_FLASHINFER_MOE_EP_CAKE_TRANSPORT_TABLE", raising=False)
    monkeypatch.setattr(moe_ep, "MoEEpMegaLayer", CapturingMegaLayer)
    monkeypatch.setattr(fi_ep, "_current_capability", lambda: (12, 0))
    monkeypatch.setattr(
        fi_ep,
        "get_ep_group",
        lambda: SimpleNamespace(world_size=4, rank_in_group=0, device_group=None),
    )
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    vllm_config = SimpleNamespace(
        kernel_config=KernelConfig(
            moe_backend=FLASHINFER_MOE_EP_CAKE_NVFP4,
            flashinfer_moe_ep_combine_dtype=combine_dtype,
            flashinfer_moe_ep_row_schedule="auto",
        ),
        additional_config={},
    )
    monkeypatch.setattr(fi_ep, "get_current_vllm_config_or_none", lambda: vllm_config)

    local, hidden, inter = 4, 1024, 256
    moe = _make_cake_moe_ns(
        FLASHINFER_MOE_EP_CAKE_NVFP4,
        num_experts=16,
        hidden_dim=hidden,
        intermediate_size=inter,
        experts_per_token=4,
        swiglu_limit=swiglu_limit,
    )
    w13 = torch.zeros(local, 2 * inter, hidden // 2, dtype=torch.uint8)
    w2 = torch.zeros(local, hidden, inter // 2, dtype=torch.uint8)
    w13_s = torch.ones(local, 2 * inter, hidden // 16, dtype=torch.float8_e4m3fn)
    w2_s = torch.ones(local, hidden, inter // 16, dtype=torch.float8_e4m3fn)

    adapter = FlashInferMoeEp(
        moe,
        FlashInferMoeEpWeights(w13=w13, w2=w2, w13_scale=w13_s, w2_scale=w2_s),
        FlashInferMoeEpEpilogue(input_norm_const=128.0),
        apply_topk_in_fc1=True,
        weight_format="nvfp4",
    )
    ((_, _, weight_pack, mega_cfg),) = layer_args
    assert isinstance(weight_pack, moe_ep.PrequantizedMoEWeights)
    assert isinstance(mega_cfg.megakernel, cake_cfg_cls)
    assert mega_cfg.megakernel.combine_dtype == combine_dtype
    assert mega_cfg.megakernel.return_codec == combine_dtype
    assert mega_cfg.megakernel.gate_up_clamp == swiglu_limit
    assert mega_cfg.megakernel.swiglu_limit == (0 if swiglu_limit is None else 10)
    assert mega_cfg.megakernel.input_norm_const == pytest.approx(128.0)

    assert adapter._mega_layer is not None
    tw = adapter._mega_layer._transformed
    assert isinstance(tw, moe_ep.TransformedCakeNvfp4MegaWeights)
    w1_fp4, w1_sf, w2_fp4, w2_sf = adapter.kernel_weights()
    assert w1_fp4.shape == (local, 2 * inter, hidden // 2)
    assert w2_fp4.shape == (local, hidden, inter // 2)
    assert w1_sf.shape[0] == local and w1_sf.numel() == w13_s.numel()
    assert w2_sf.shape[0] == local and w2_sf.numel() == w2_s.numel()
    assert w1_sf.data_ptr() == tw.w1_sfb.data_ptr()
    assert w2_sf.data_ptr() == tw.w2_sfb.data_ptr()
    adapter.destroy()


@pytest.mark.parametrize(
    "ep_world_size, num_experts, expected_cap",
    [(8, 288, 1024), (12, 300, 640), (16, 288, 512)],
)
def test_cake_real_flashinfer_workspace_footprint_bounded_for_glm53(
    monkeypatch: pytest.MonkeyPatch,
    ep_world_size: int,
    num_experts: int,
    expected_cap: int,
) -> None:
    """Verify against real FlashInfer `cake_geometry` that GLM-5.3-Flash
    (H=4096, I=2048, E=288/300, K=8) stays under 4 GiB/GPU total shared
    workspace (NCCL symmetric windows + scratch) on EP8, EP12, and EP16, and
    pools a single workspace across layers with distinct `input_norm_const`."""
    moe_ep = pytest.importorskip("flashinfer.moe_ep")
    cake_cfg_cls = getattr(moe_ep, "Sm120_Nvfp4_Nvfp4_Bf16_Cake_MegaMoeConfig", None)
    if cake_cfg_cls is None:
        pytest.skip(
            "Installed FlashInfer lacks Sm120_Nvfp4_Nvfp4_Bf16_Cake_MegaMoeConfig"
        )
    assert cake_cfg_cls is not None

    from flashinfer.moe_ep.backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_cake import (
        cake_backend,
        cake_geometry,
    )
    from flashinfer.moe_ep.backends.mega.kernel.sm120.nvfp4_nvfp4_bf16_cake import (
        Sm120Nvfp4Nvfp4CakeMegaKernelBackend,
    )

    monkeypatch.delenv("VLLM_FLASHINFER_MOE_EP_CAKE_MAX_TOKENS", raising=False)
    moe = _make_cake_moe_ns(
        FLASHINFER_MOE_EP_CAKE_NVFP4,
        num_experts=num_experts,
        num_local_experts=num_experts // ep_world_size,
        experts_per_token=8,
        hidden_dim=4096,
        intermediate_size=2048,
        max_num_tokens=16384,
        moe_parallel_config=SimpleNamespace(sp_size=1),
    )
    cap = resolve_cake_max_tokens_per_rank(moe, ep_world_size, vllm_config=None)
    assert cap == expected_cap

    params = cake_geometry.KernelParams(
        ranks=ep_world_size,
        experts=num_experts,
        top_k=8,
        max_rows=cake_geometry.kernel_max_rows(cap),
        hidden=4096,
        intermediate=2048,
        shared_expert=False,
        return_codec=0,  # bf16
        act_codec=1,  # nvfp4
    )
    desc = cake_geometry.describe_kernel(params)
    inst = desc["instances"]["m128_copier"]
    nccl_gib = cake_geometry.window_bytes(params) / (1024**3)
    scratch_gib = sum(
        math.prod(shape) * dtype.itemsize
        for _, dtype, shape, _ in cake_backend.scratch_specs(
            inst["constants"],
            task_gate_u64=bool(inst["flags"]["_TASK_GATE_U64"]),
        )
    ) / (1024**3)
    assert nccl_gib < 2.2
    assert nccl_gib + scratch_gib < 3.6

    # Distinct per-layer input_norm_const must share the same workspace pool key.
    fp = moe_ep.FleetParams(
        num_experts=num_experts, max_tokens_per_rank=cap, token_hidden_size=4096
    )
    boot = moe_ep.BootstrapConfig(
        world_size=ep_world_size, rank=0, process_group=None, device=0
    )
    b0 = Sm120Nvfp4Nvfp4CakeMegaKernelBackend(
        cake_cfg_cls(
            intermediate_size=2048,
            top_k=8,
            combine_dtype="bf16",
            input_norm_const=100.0,
        )
    )
    b1 = Sm120Nvfp4Nvfp4CakeMegaKernelBackend(
        cake_cfg_cls(
            intermediate_size=2048,
            top_k=8,
            combine_dtype="bf16",
            input_norm_const=250.0,
        )
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    b0._ep_bootstrap = boot
    b1._ep_bootstrap = boot
    assert b0._workspace_pool_key(fp) == b1._workspace_pool_key(fp)


# ---------------------------------------------------------------------------
# 9. Real SM120 GPU integration & parity test (skipped on non-SM120 / old FI)
# ---------------------------------------------------------------------------


def _has_sm120_cake_nvfp4() -> bool:
    if not current_platform.is_device_capability(120):
        return False
    try:
        import flashinfer.moe_ep as moe_ep
    except ImportError:
        return False
    return hasattr(moe_ep, "Sm120_Nvfp4_Nvfp4_Bf16_Cake_MegaMoeConfig")


def _sm120_cake_worker(
    env: dict[str, str],
    world_size: int,
    combine_dtype: str,
) -> None:
    from tests.distributed.eplb_utils import set_env_vars_and_device
    from vllm.distributed.parallel_state import ensure_model_parallel_initialized

    set_env_vars_and_device(env)
    vllm_config = VllmConfig()
    vllm_config.parallel_config.data_parallel_size = world_size
    vllm_config.parallel_config.enable_expert_parallel = True
    vllm_config.parallel_config.all2all_backend = PASSTHROUGH_ALL2ALL_BACKEND
    vllm_config.parallel_config.data_parallel_rank = int(env["RANK"])
    vllm_config.kernel_config.moe_backend = FLASHINFER_MOE_EP_CAKE_NVFP4
    vllm_config.kernel_config.flashinfer_moe_ep_combine_dtype = combine_dtype

    num_experts = 288 if world_size >= 4 else 128
    hidden, inter, top_k = 4096, 2048, 8
    num_tokens = 4

    with set_current_vllm_config(vllm_config):
        ensure_model_parallel_initialized(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        rank = torch.distributed.get_rank()
        device = torch.device(f"cuda:{rank}")
        local = num_experts // world_size
        parallel = FusedMoEParallelConfig.make(
            tp_size_=1,
            pcp_size_=1,
            dp_size_=world_size,
            sp_size_=1,
            vllm_parallel_config=vllm_config.parallel_config,
        )
        moe = FusedMoEConfig(
            num_experts=num_experts,
            experts_per_token=top_k,
            hidden_dim=hidden,
            intermediate_size=inter,
            num_local_experts=local,
            num_logical_experts=num_experts,
            activation=MoEActivation.SILU,
            device=device,
            routing_method=RoutingMethodType.DeepSeekV3,
            moe_parallel_config=parallel,
            in_dtype=torch.bfloat16,
            moe_backend=FLASHINFER_MOE_EP_CAKE_NVFP4,
            max_num_tokens=128,
            swiglu_limit=None,
        )
        supported, reason = FlashInferMoeEpExperts.is_supported_config(
            FlashInferMoeEpExperts,
            moe,
            kNvfp4Static,
            kNvfp4Dynamic,
            mk.FusedMoEActivationFormat.Standard,
        )
        assert supported, reason

        # Build exact-grid NVFP4 weights: gate=6, up=1, x=2 -> h = silu(12)*2*w.
        w13 = torch.zeros(
            local, 2 * inter, hidden // 2, dtype=torch.uint8, device=device
        )
        w2 = torch.zeros(local, hidden, inter // 2, dtype=torch.uint8, device=device)
        e2m1_6 = fi_ep._E2M1_LUT.index(6.0)
        e2m1_1 = fi_ep._E2M1_LUT.index(1.0)
        e2m1_2 = fi_ep._E2M1_LUT.index(2.0)
        for t in range(num_tokens):
            w13[:, 0, (16 * t) // 2] = e2m1_6
            w13[:, inter, (16 * t) // 2] = e2m1_1
        for loc in range(local):
            exp = rank * local + loc
            w2[loc, exp, 0] = e2m1_2
            w2[loc, exp, 1] = e2m1_6
        w13_scale = torch.ones(
            local, 2 * inter, hidden // 16, dtype=torch.float8_e4m3fn, device=device
        )
        w2_scale = torch.ones(
            local, hidden, inter // 16, dtype=torch.float8_e4m3fn, device=device
        )

        g1 = torch.ones(local, dtype=torch.float32, device=device)
        g2 = torch.ones(local, dtype=torch.float32, device=device)
        epilogue = calibrated_nvfp4_epilogue(
            FlashInferMoeEpEpilogue(fc1_alpha=g1, fc2_alpha=g2),
            torch.full((local, 2), 0.25, device=device),
            torch.full((local,), 0.5, device=device),
            label="SM120 Cake",
        )
        adapter = FlashInferMoeEp(
            moe,
            FlashInferMoeEpWeights(w13, w2, w13_scale, w2_scale),
            epilogue,
            apply_topk_in_fc1=True,
            weight_format="nvfp4",
        )
        try:
            adapter.warmup()
            x = torch.zeros(num_tokens, hidden, dtype=torch.bfloat16, device=device)
            for t in range(num_tokens):
                x[t, 16 * t] = 2.0
                x[t, 16 * t + 1] = 6.0
            base = (
                torch.arange(num_tokens, device=device) + rank * num_tokens
            ) % num_experts
            stride = num_experts // top_k
            topk_ids = (
                (base[:, None] + torch.arange(top_k, device=device)[None, :] * stride)
                % num_experts
            ).to(torch.int32)
            topk_weights = torch.full(
                (num_tokens, top_k), 0.5, dtype=torch.float32, device=device
            )

            # Eager bucketed forward with rows_by_rank hint.
            with (
                torch.inference_mode(),
                set_forward_context(
                    None,
                    vllm_config,
                    num_tokens=num_tokens,
                    num_tokens_across_dp=torch.full(
                        (world_size,), num_tokens, dtype=torch.int32
                    ),
                ),
            ):
                eager_out = adapter(x, topk_ids, topk_weights).clone()
            torch.accelerator.synchronize()

            # Outer CUDA Graph capture + replay must match eager bits.
            graph = torch.cuda.CUDAGraph()
            with (
                torch.inference_mode(),
                set_forward_context(
                    None,
                    vllm_config,
                    num_tokens=num_tokens,
                    num_tokens_across_dp=torch.full(
                        (world_size,), num_tokens, dtype=torch.int32
                    ),
                ),
                torch.cuda.graph(graph),
            ):
                captured = adapter(x, topk_ids, topk_weights)
            graph.replay()
            torch.accelerator.synchronize()
            assert torch.equal(captured, eager_out)
        finally:
            adapter.destroy()


@pytest.mark.skipif(
    not _has_sm120_cake_nvfp4(),
    reason=(
        "Requires SM120 GPU and FlashInfer with "
        "Sm120_Nvfp4_Nvfp4_Bf16_Cake_MegaMoeConfig"
    ),
)
@pytest.mark.parametrize("combine_dtype", ["bf16", "int8"])
@pytest.mark.parametrize("world_size", [2, 4])
def test_sm120_cake_nvfp4_gpu_parity_and_cudagraph(
    world_size: int, combine_dtype: str
) -> None:
    from tests.distributed.eplb_utils import distributed_run

    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"Need at least {world_size} SM120 GPUs")
    distributed_run(_sm120_cake_worker, world_size, combine_dtype)
