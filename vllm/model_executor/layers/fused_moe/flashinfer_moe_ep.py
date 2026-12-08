# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import inspect
import math
import os
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import torch

import vllm.envs as envs
from vllm.config import get_current_vllm_config, get_current_vllm_config_or_none
from vllm.config.kernel import (
    FLASHINFER_MOE_EP_BACKENDS,
    FLASHINFER_MOE_EP_CAKE,
    FLASHINFER_MOE_EP_CAKE_NVFP4,
    FLASHINFER_MOE_EP_CUTEDSL,
    FLASHINFER_MOE_EP_DEEP_GEMM,
    FlashInferMoeEpCombineDtype,
    FlashInferMoeEpRowSchedule,
)
from vllm.distributed import get_ep_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
    kMxfp4Static,
    kNvfp4DynamicToken,
    kNvfp4Static,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import _import_deep_gemm

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEQuantConfig,
    )
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

logger = init_logger(__name__)

FlashInferMoeEpKernel = Literal["cutedsl", "deep_gemm", "cake"]
FlashInferMoeEpWeightFormat = Literal["nvfp4", "mxfp4", "fp8_block"]
Sm90WeightFormat = Literal["fp8_block", "mxfp4"]
_WEIGHT_FORMATS: dict[QuantKey | None, FlashInferMoeEpWeightFormat] = {
    kNvfp4Static: "nvfp4",
    kMxfp4Static: "mxfp4",
    kFp8Static128BlockSym: "fp8_block",
}

# FP4 weights run on the Blackwell megakernels (SM107 included) and on SM120
# via the Cake W4A4 NVFP4 megakernel. Block FP8 and MXFP4 weights run on the
# Hopper pull-style CuTeDSL megakernels with FP8 activations.
_SM90_CAPABILITY = (9, 0)
_BLACKWELL_CAPABILITIES = frozenset({(10, 0), (10, 3)})
_SM107_CAPABILITY = (10, 7)
_SM120_CAPABILITY = (12, 0)
_FORMAT_CAPABILITIES: dict[FlashInferMoeEpWeightFormat, frozenset[tuple[int, int]]] = {
    "nvfp4": _BLACKWELL_CAPABILITIES | {_SM107_CAPABILITY, _SM120_CAPABILITY},
    "mxfp4": _BLACKWELL_CAPABILITIES | {_SM107_CAPABILITY, _SM90_CAPABILITY},
    "fp8_block": frozenset({_SM90_CAPABILITY}),
}
_SUPPORTED_CAPABILITIES = frozenset().union(*_FORMAT_CAPABILITIES.values())
_SM107_ROUTE_CHECK_ENV = "FLASHINFER_SM107_MEGA_CHECK_ROUTES"
_CAKE_COMBINE_DTYPES: frozenset[str] = frozenset({"bf16", "int8"})
_CAKE_ROW_SCHEDULES: frozenset[str] = frozenset({"auto", "m64", "m128"})
# Cake's symmetric NCCL windows and scratch scale with EP * max_tokens_per_rank.
# Targeting EP * cap <= 8192 (1024 on EP8, 512 on EP16) bounds the shared
# workspace to ~3.4 GiB/GPU on GLM-5.3-Flash (bf16 combine) while keeping all
# decode batches inside a single launch; larger batches chunk across EP ranks.
_CAKE_DEFAULT_TOTAL_TOKENS = 8192
_CAKE_MIN_DEFAULT_TOKENS_PER_RANK = 128
_CAKE_MAX_TOKENS_PER_RANK_ABI = 32640


def _current_capability() -> tuple[int, int] | None:
    capability = current_platform.get_device_capability()
    if capability is None:
        return None
    return capability.major, capability.minor


def supports_current_device() -> bool:
    return _current_capability() in _SUPPORTED_CAPABILITIES


def is_sm107_device() -> bool:
    return _current_capability() == _SM107_CAPABILITY


def is_sm120_device() -> bool:
    return _current_capability() == _SM120_CAPABILITY


def _is_stream_capturing() -> bool:
    return torch.cuda.is_available() and bool(torch.cuda.is_current_stream_capturing())


def _additional_config_value(vllm_config: Any, key: str) -> Any:
    if vllm_config is None:
        return None
    additional = getattr(vllm_config, "additional_config", None)
    if isinstance(additional, dict):
        return additional.get(key)
    return None


def resolve_cake_combine_dtype(
    vllm_config: Any = None,
) -> FlashInferMoeEpCombineDtype:
    """Resolve Cake SM120 MegaMoE combine wire codec (`"bf16"` or `"int8"`)."""
    if vllm_config is None:
        vllm_config = get_current_vllm_config_or_none()
    raw = envs.VLLM_FLASHINFER_MOE_EP_COMBINE_DTYPE
    if raw is None:
        raw = _additional_config_value(vllm_config, "flashinfer_moe_ep_combine_dtype")
    if raw is None and vllm_config is not None:
        kernel_config = getattr(vllm_config, "kernel_config", None)
        raw = getattr(kernel_config, "flashinfer_moe_ep_combine_dtype", None)
    value = "bf16" if raw is None else str(raw).strip().lower()
    if value not in _CAKE_COMBINE_DTYPES:
        raise ValueError(
            "flashinfer_moe_ep_combine_dtype must be one of "
            f"{sorted(_CAKE_COMBINE_DTYPES)}, got {raw!r}"
        )
    return cast(FlashInferMoeEpCombineDtype, value)


def resolve_cake_row_schedule(
    vllm_config: Any = None,
) -> FlashInferMoeEpRowSchedule:
    """Resolve Cake SM120 MegaMoE row schedule (`"auto"`, `"m64"`, or `"m128"`)."""
    if vllm_config is None:
        vllm_config = get_current_vllm_config_or_none()
    raw = _additional_config_value(vllm_config, "flashinfer_moe_ep_row_schedule")
    if raw is None and vllm_config is not None:
        kernel_config = getattr(vllm_config, "kernel_config", None)
        raw = getattr(kernel_config, "flashinfer_moe_ep_row_schedule", None)
    value = "auto" if raw is None else str(raw).strip().lower()
    if value not in _CAKE_ROW_SCHEDULES:
        raise ValueError(
            "flashinfer_moe_ep_row_schedule must be one of "
            f"{sorted(_CAKE_ROW_SCHEDULES)}, got {raw!r}"
        )
    return cast(FlashInferMoeEpRowSchedule, value)


def resolve_cake_transport_table(vllm_config: Any = None) -> str | tuple[int, ...]:
    """Resolve Cake SM120 MegaMoE transport table (`"auto"` default)."""
    if vllm_config is None:
        vllm_config = get_current_vllm_config_or_none()
    raw = envs.VLLM_FLASHINFER_MOE_EP_CAKE_TRANSPORT_TABLE
    if raw is None:
        raw = _additional_config_value(
            vllm_config, "flashinfer_moe_ep_cake_transport_table"
        )
    if raw is None:
        return "auto"
    if isinstance(raw, list):
        return tuple(raw)
    return raw


def _max_local_tokens_per_rank(moe: FusedMoEConfig) -> int:
    sp_size = max(1, int(getattr(moe.moe_parallel_config, "sp_size", 1)))
    return (moe.max_num_tokens + sp_size - 1) // sp_size


def resolve_cake_max_tokens_per_rank(
    moe: FusedMoEConfig,
    ep_world_size: int,
    vllm_config: Any = None,
) -> int:
    """Resolve per-rank token capacity sized into Cake's shared workspace."""
    sp_max_tokens = _max_local_tokens_per_rank(moe)
    if vllm_config is None:
        vllm_config = get_current_vllm_config_or_none()
    raw = envs.VLLM_FLASHINFER_MOE_EP_CAKE_MAX_TOKENS
    if raw is None:
        raw = _additional_config_value(vllm_config, "flashinfer_moe_ep_cake_max_tokens")
    if raw is not None:
        if isinstance(raw, bool):
            raise ValueError(
                "flashinfer_moe_ep_cake_max_tokens must be a positive integer, "
                f"got {raw!r}"
            )
        try:
            cap = int(raw)
        except (TypeError, ValueError) as err:
            raise ValueError(
                "flashinfer_moe_ep_cake_max_tokens must be a positive integer, "
                f"got {raw!r}"
            ) from err
        if cap <= 0 or cap > _CAKE_MAX_TOKENS_PER_RANK_ABI:
            raise ValueError(
                "flashinfer_moe_ep_cake_max_tokens must be in "
                f"[1, {_CAKE_MAX_TOKENS_PER_RANK_ABI}], got {cap}"
            )
    else:
        ep = max(1, int(ep_world_size))
        aligned = (
            (_CAKE_DEFAULT_TOTAL_TOKENS // ep)
            // _CAKE_MIN_DEFAULT_TOKENS_PER_RANK
            * _CAKE_MIN_DEFAULT_TOKENS_PER_RANK
        )
        cap = max(_CAKE_MIN_DEFAULT_TOKENS_PER_RANK, aligned)
    return min(sp_max_tokens, cap, _CAKE_MAX_TOKENS_PER_RANK_ABI)


def _resolve_cake_gate_up_clamp(swiglu_limit: float | None) -> float | None:
    """Validate and normalize `swiglu_limit` for Cake SM120 (`None`/0 -> unclamped)."""
    if swiglu_limit is None:
        return None
    if (
        isinstance(swiglu_limit, bool)
        or not isinstance(swiglu_limit, (int, float))
        or not math.isfinite(swiglu_limit)
        or swiglu_limit < 0
        or float(swiglu_limit) != int(swiglu_limit)
    ):
        raise ValueError(
            "SM120 Cake MegaMoE requires swiglu_limit to be None, 0, or a "
            f"positive whole number, got {swiglu_limit!r}"
        )
    return float(int(swiglu_limit)) if swiglu_limit > 0 else None


def _stage_inputs_accepts_rows_by_rank(stage_fn: Any) -> bool:
    if stage_fn is None:
        return False
    try:
        params = inspect.signature(stage_fn).parameters
    except (TypeError, ValueError):
        return False
    return "rows_by_rank" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def sm90_weight_format(quant_config: FusedMoEQuantConfig) -> Sm90WeightFormat | None:
    """Weight format for the current Hopper device, if supported."""
    if _current_capability() != _SM90_CAPABILITY:
        return None
    if quant_config.use_fp8_w8a8 and quant_config.is_block_quantized:
        return "fp8_block"
    if quant_config.weight_quant_dtype == "mxfp4":
        return "mxfp4"
    return None


_E2M1_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


@dataclass(frozen=True, slots=True)
class FlashInferMoeEpBackendSpec:
    kernel: FlashInferMoeEpKernel
    weight_formats: frozenset[FlashInferMoeEpWeightFormat]


@dataclass(frozen=True, slots=True)
class FlashInferMoeEpWeights:
    w13: torch.Tensor
    w2: torch.Tensor
    w13_scale: torch.Tensor | None = None
    w2_scale: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class FlashInferMoeEpEpilogue:
    input_norm_const: float = 1.0
    fc1_alpha: torch.Tensor | None = None
    fc2_alpha: torch.Tensor | None = None
    fc1_norm_const: torch.Tensor | None = None


_BACKEND_SPECS = {
    FLASHINFER_MOE_EP_CUTEDSL: FlashInferMoeEpBackendSpec(
        kernel="cutedsl",
        weight_formats=frozenset({"nvfp4", "mxfp4", "fp8_block"}),
    ),
    FLASHINFER_MOE_EP_DEEP_GEMM: FlashInferMoeEpBackendSpec(
        kernel="deep_gemm",
        weight_formats=frozenset({"mxfp4"}),
    ),
    FLASHINFER_MOE_EP_CAKE: FlashInferMoeEpBackendSpec(
        kernel="cake",
        weight_formats=frozenset({"nvfp4"}),
    ),
    FLASHINFER_MOE_EP_CAKE_NVFP4: FlashInferMoeEpBackendSpec(
        kernel="cake",
        weight_formats=frozenset({"nvfp4"}),
    ),
}

assert frozenset(_BACKEND_SPECS) == FLASHINFER_MOE_EP_BACKENDS


def is_flashinfer_moe_ep_backend(moe_backend: str) -> bool:
    return moe_backend in _BACKEND_SPECS


def flashinfer_moe_ep_backend_spec(
    moe_backend: str,
) -> FlashInferMoeEpBackendSpec:
    try:
        return _BACKEND_SPECS[moe_backend]
    except KeyError:
        raise ValueError(
            f"{moe_backend!r} is not a FlashInfer MoE-EP backend; expected "
            f"one of {sorted(_BACKEND_SPECS)}"
        ) from None


def flashinfer_moe_ep_unsupported_reasons(
    moe: FusedMoEConfig,
    weight_key: QuantKey | None,
    activation_key: QuantKey | None,
) -> tuple[str, ...]:
    """Deployment constraints of the megakernel beyond the framework's checks.

    `activation_key` is `None` for MXFP4 checkpoints (the kernel quantizes
    bf16 activations itself) but marks a W4A16 recipe for NVFP4 weights.
    """
    spec = flashinfer_moe_ep_backend_spec(moe.moe_backend)
    capability = _current_capability()
    unsupported: list[str] = []
    weight_format = _WEIGHT_FORMATS.get(weight_key)
    if weight_format is None:
        unsupported.append(f"weight scheme {weight_key}")
    elif weight_format not in spec.weight_formats:
        unsupported.append(f"{weight_format.upper()} weights")
    elif spec.kernel == "cake" and capability != _SM120_CAPABILITY:
        unsupported.append("FlashInfer Cake kernel requires SM120")
    elif capability not in _FORMAT_CAPABILITIES[weight_format]:
        unsupported.append(f"{weight_format.upper()} weights on this GPU")
    elif spec.kernel == "cutedsl" and capability == _SM120_CAPABILITY:
        unsupported.append("FlashInfer CuTeDSL kernel on SM120")
    elif spec.kernel == "deep_gemm" and capability == _SM90_CAPABILITY:
        unsupported.append("FlashInfer DeepGEMM kernel on Hopper")
    elif spec.kernel == "deep_gemm" and capability not in _BLACKWELL_CAPABILITIES:
        unsupported.append(f"{weight_format.upper()} weights on this GPU")
    if weight_key == kNvfp4Static and activation_key is None:
        unsupported.append("A16 activations with NVFP4 weights")
    if weight_key == kNvfp4Static and activation_key == kNvfp4DynamicToken:
        unsupported.append("per-token activations with NVFP4 weights")
    if weight_key == kFp8Static128BlockSym and activation_key != kFp8Dynamic128Sym:
        unsupported.append(f"activation scheme {activation_key} with block FP8")
    if moe.skip_final_all_reduce:
        unsupported.append("skip_final_all_reduce")
    if moe.in_dtype != torch.bfloat16:
        unsupported.append(f"activation dtype {moe.in_dtype}")
    if moe.has_bias:
        unsupported.append("expert bias")
    if moe.swiglu_alpha is not None or moe.swiglu_beta is not None:
        unsupported.append("custom SwiGLU alpha or beta")
    if spec.kernel == "cake":
        top_k = getattr(moe, "experts_per_token", None)
        if top_k is not None and not (1 <= top_k <= 16):
            unsupported.append(f"top_k {top_k} (requires 1..16)")
        hidden_dim = getattr(moe, "hidden_dim", None)
        if hidden_dim is not None:
            max_hidden = 7168 if (top_k is not None and top_k > 9) else 7680
            if hidden_dim <= 0 or hidden_dim % 1024 != 0 or hidden_dim > max_hidden:
                unsupported.append(
                    f"hidden_dim {hidden_dim} (requires multiple of 1024 "
                    f"up to {max_hidden})"
                )
        intermediate_size = getattr(moe, "intermediate_size", None)
        if intermediate_size is not None and (
            intermediate_size <= 0 or intermediate_size % 128 != 0
        ):
            unsupported.append(
                f"intermediate_size {intermediate_size} (requires multiple of 128)"
            )
        ep_size = getattr(moe.moe_parallel_config, "ep_size", None)
        if ep_size is not None and not (2 <= ep_size <= 32):
            unsupported.append(f"EP world size {ep_size} (requires 2..32)")
        num_experts = getattr(moe, "num_experts", None)
        if num_experts is not None:
            if num_experts <= 0 or num_experts > 1024:
                unsupported.append(f"num_experts {num_experts} (requires 1..1024)")
            elif ep_size is not None and ep_size > 0:
                if num_experts % ep_size != 0:
                    unsupported.append(
                        f"num_experts {num_experts} not divisible by ep_size {ep_size}"
                    )
                elif num_experts // ep_size > 128:
                    unsupported.append(
                        f"{num_experts // ep_size} local experts per rank (max 128)"
                    )
        swiglu_limit = getattr(moe, "swiglu_limit", None)
        if swiglu_limit is not None:
            try:
                _resolve_cake_gate_up_clamp(swiglu_limit)
            except ValueError:
                unsupported.append(f"non-integer swiglu_limit {swiglu_limit}")
    if (
        spec.kernel == "deep_gemm"
        and moe.routing_method is not RoutingMethodType.DeepseekV4
    ):
        unsupported.append(f"routing method {moe.routing_method.name}")

    vllm_config = get_current_vllm_config()
    if vllm_config.weight_transfer_config is not None:
        unsupported.append("runtime weight transfer")
    if vllm_config.parallel_config.enable_dbo:
        unsupported.append("dual batch overlap")
    # FlashInfer keeps a per-expert scale of the Hopper MXFP4 weights outside
    # the layer parameters, where EPLB cannot move it.
    if vllm_config.parallel_config.enable_eplb and (
        spec.kernel == "deep_gemm"
        or (weight_format == "mxfp4" and capability == _SM90_CAPABILITY)
    ):
        unsupported.append("EPLB")
    elif is_sm107_device() and vllm_config.parallel_config.enable_eplb:
        unsupported.append("EPLB on SM107")
    return tuple(unsupported)


def validate_flashinfer_moe_ep_layer(layer: RoutedExperts) -> None:
    if layer.expert_map_manager.placement_strategy != "linear":
        raise ValueError(
            f"{layer.moe_config.moe_backend} requires contiguous linear "
            "expert placement"
        )


def apply_topk_in_fc1(
    moe: FusedMoEConfig,
    *,
    apply_router_weight_on_input: bool = False,
) -> bool:
    return (
        apply_router_weight_on_input
        or moe.routing_method is RoutingMethodType.DeepseekV4
    )


def _dequant_mxfp4_ue8m0_gran32(
    packed: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    raw = packed.view(torch.uint8)
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=raw.device)
    values = torch.empty(
        raw.shape[0],
        raw.shape[1] * 2,
        dtype=torch.float32,
        device=raw.device,
    )
    values[:, ::2] = lut[(raw & 0x0F).to(torch.int64)]
    values[:, 1::2] = lut[(raw >> 4).to(torch.int64)]
    encoded_scale = (
        scale
        if scale.dtype == torch.float8_e8m0fnu
        else scale.view(torch.float8_e8m0fnu)
    )
    decoded_scale = encoded_scale.float()
    return (values * decoded_scale.repeat_interleave(32, dim=-1)).to(torch.bfloat16)


def _dequant_mxfp4_experts(
    weight: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    num_experts, output_size, packed_input_size = weight.shape
    result = torch.empty(
        num_experts,
        output_size,
        packed_input_size * 2,
        dtype=torch.bfloat16,
        device=weight.device,
    )
    for expert_id in range(num_experts):
        result[expert_id] = _dequant_mxfp4_ue8m0_gran32(
            weight[expert_id], scale[expert_id]
        )
    return result


def mxfp4_moe_ep_weights(
    moe_backend: str,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
) -> FlashInferMoeEpWeights:
    spec = flashinfer_moe_ep_backend_spec(moe_backend)
    if (
        spec.kernel == "deep_gemm"
        or is_sm107_device()
        or _current_capability() == _SM90_CAPABILITY
    ):
        return FlashInferMoeEpWeights(w13, w2, w13_scale, w2_scale)
    return FlashInferMoeEpWeights(
        w13=_dequant_mxfp4_experts(w13, w13_scale),
        w2=_dequant_mxfp4_experts(w2, w2_scale),
    )


# The SM90 FP8 megakernel folds SwiGLU over FC1 rows ordered
# [pair, {gate, up}, _SM90_GATE_UP_INTERLEAVE].
_SM90_GATE_UP_INTERLEAVE = 8
_FP8_BLOCK = 128
# The SM90 FP8 megakernel runs its whole token buffer, with a launch geometry
# picked for that size, so small batches get small buffers of their own.
_SM90_WORKSPACE_CAPACITIES = (64, 256, 1024)


def sm90_fp8_block_moe_ep_weights(
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reorder block-FP8 `w13` (gate rows, then up rows) for the SM90 kernel.

    After the gate/up interleave a 128-row scale block holds 64 gate and 64 up
    rows from two checkpoint blocks. Both take the larger of the two scales and
    the other half is rescaled. Power-of-two scales make that an exponent
    shift, so only values that drop out of the E4M3 normal range round.

    Args:
        w13: `(E, 2 * I, H)` E4M3 weights.
        w13_scale: `(E, 2 * I / 128, H / 128)` float32 dequantization scales.

    Returns:
        The `(E, 2 * I, H)` weights in kernel row order and their
        `(E, 2 * I / 128, H / 128)` scales.

    """
    num_experts, two_i, hidden = w13.shape
    intermediate = two_i // 2
    num_blocks = intermediate // _FP8_BLOCK
    assert intermediate % _FP8_BLOCK == 0 and hidden % _FP8_BLOCK == 0, w13.shape
    assert w13_scale.shape == (num_experts, 2 * num_blocks, hidden // _FP8_BLOCK)
    gate_scale, up_scale = w13_scale.split(num_blocks, dim=1)
    shared_scale = torch.maximum(gate_scale, up_scale)
    out = torch.empty_like(w13)
    # One expert at a time bounds the float32 temporaries.
    for expert in range(num_experts):
        scale = torch.stack((gate_scale[expert], up_scale[expert]))
        ratio = (scale / shared_scale[expert]).repeat_interleave(_FP8_BLOCK, 1)
        ratio = ratio.repeat_interleave(_FP8_BLOCK, 2)
        halves = w13[expert].view(2, intermediate, hidden).float() * ratio
        out[expert] = (
            halves.to(w13.dtype)
            .view(2, intermediate // _SM90_GATE_UP_INTERLEAVE, -1, hidden)
            .transpose(0, 1)
            .reshape(two_i, hidden)
        )
    return out, shared_scale.repeat_interleave(2, dim=1).contiguous()


class _FlashInferMoeEpApi:
    def __init__(self) -> None:
        try:
            import flashinfer.moe_ep as moe_ep
            from flashinfer.moe_ep import (
                BootstrapConfig,
                DeepGemmMegaMoeConfig,
                FleetParams,
                MegaConfig,
                MoEEpMegaLayer,
                MoEEpTensors,
                MoEWeightPack,
                Nvfp4CutedslMegaMoeConfig,
                PrequantizedMoEWeights,
                Sm90_Fp8_Mxfp4_Bf16_PullCutedsl_MegaMoeConfig,
                Sm90PullFp8MegaMoeConfig,
                Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
                Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
            )
        except ImportError as err:
            raise RuntimeError(
                "FlashInfer MoE-EP requires the public API shipped with "
                "FlashInfer 0.7.3 or newer"
            ) from err

        self.BootstrapConfig = BootstrapConfig
        self.DeepGemmMegaMoeConfig = DeepGemmMegaMoeConfig
        self.FleetParams = FleetParams
        self.MegaConfig = MegaConfig
        self.MoEEpMegaLayer = MoEEpMegaLayer
        self.MoEEpTensors = MoEEpTensors
        self.MoEWeightPack = MoEWeightPack
        self.Nvfp4CutedslMegaMoeConfig = Nvfp4CutedslMegaMoeConfig
        self.PrequantizedMoEWeights = PrequantizedMoEWeights
        self.Sm90PullFp8MegaMoeConfig = Sm90PullFp8MegaMoeConfig
        self.Sm90Mxfp4MegaMoeConfig = Sm90_Fp8_Mxfp4_Bf16_PullCutedsl_MegaMoeConfig
        self.Sm107Nvfp4MegaMoeConfig = Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig
        self.Sm107Mxfp4MegaMoeConfig = Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig
        self.Sm120Nvfp4CakeMegaMoeConfig = getattr(
            moe_ep, "Sm120_Nvfp4_Nvfp4_Bf16_Cake_MegaMoeConfig", None
        )


def _load_flashinfer_moe_ep_api() -> _FlashInferMoeEpApi:
    return _FlashInferMoeEpApi()


def _expose_deep_gemm_to_flashinfer() -> None:
    deep_gemm = _import_deep_gemm()
    if deep_gemm is None:
        raise RuntimeError(
            "FlashInfer MoE-EP DeepGEMM requires a usable DeepGEMM installation"
        )
    sys.modules.setdefault("deep_gemm", deep_gemm)


class FlashInferMoeEp:
    def __init__(
        self,
        moe: FusedMoEConfig,
        weights: FlashInferMoeEpWeights,
        epilogue: FlashInferMoeEpEpilogue | None = None,
        *,
        apply_topk_in_fc1: bool,
        weight_format: FlashInferMoeEpWeightFormat,
    ) -> None:
        spec = flashinfer_moe_ep_backend_spec(moe.moe_backend)
        if spec.kernel == "deep_gemm":
            _expose_deep_gemm_to_flashinfer()
        api = _load_flashinfer_moe_ep_api()
        if epilogue is None:
            epilogue = FlashInferMoeEpEpilogue()
        ep_group = get_ep_group()
        # The CuTeDSL megakernels broadcast the NVSHMEM unique id over this group
        # once at start-up, which needs no NCCL communicator for the EP group.
        # DeepGEMM gets the group in get_symm_buffer_for_mega_moe: the device
        # group, as in vLLM's own DeepGEMM MegaMoE.
        process_group = (
            ep_group.cpu_group if spec.kernel == "cutedsl" else ep_group.device_group
        )
        bootstrap = api.BootstrapConfig(
            world_size=ep_group.world_size,
            rank=ep_group.rank_in_group,
            process_group=process_group,
            device=torch.accelerator.current_device_index(),
        )
        capability = _current_capability()
        sm107 = capability == _SM107_CAPABILITY
        is_cake = spec.kernel == "cake"
        vllm_config = get_current_vllm_config_or_none() if is_cake else None
        max_tokens_per_rank = (
            resolve_cake_max_tokens_per_rank(
                moe, ep_group.world_size, vllm_config=vllm_config
            )
            if is_cake
            else moe.max_num_tokens
        )
        fleet_params = api.FleetParams(
            num_experts=moe.num_experts,
            max_tokens_per_rank=max_tokens_per_rank,
            token_hidden_size=moe.hidden_dim,
        )
        sm90_format: Sm90WeightFormat | None = (
            "fp8_block"
            if weight_format == "fp8_block"
            else (
                "mxfp4"
                if capability == _SM90_CAPABILITY and weight_format == "mxfp4"
                else None
            )
        )
        sm107_mxfp4 = sm107 and weight_format == "mxfp4"
        if sm107 and moe.routing_method is RoutingMethodType.DeepseekV4:
            # The DeepSeek-V4 router can return non-finite scores on valid routes,
            # which FlashInfer 0.7.3's SM107 route check turns into a device assert.
            os.environ.setdefault(_SM107_ROUTE_CHECK_ENV, "0")
        if is_cake:
            cake_config_cls = api.Sm120Nvfp4CakeMegaMoeConfig
            if cake_config_cls is None:
                raise RuntimeError(
                    "FlashInfer SM120 Cake NVFP4 MegaMoE requires "
                    "Sm120_Nvfp4_Nvfp4_Bf16_Cake_MegaMoeConfig "
                    "(FlashInfer PR #8634 / 0rz/flashinfer#5)"
                )
            megakernel = cake_config_cls(
                intermediate_size=moe.intermediate_size,
                top_k=moe.experts_per_token,
                gate_up_clamp=_resolve_cake_gate_up_clamp(moe.swiglu_limit),
                fast_math=True,
                apply_routing_weights_before_fc2=True,
                combine_dtype=resolve_cake_combine_dtype(vllm_config),
                row_schedule=resolve_cake_row_schedule(vllm_config),
                transport_table=resolve_cake_transport_table(vllm_config),
                knobs=None,
                input_norm_const=epilogue.input_norm_const,
                fc1_alpha=None,
                fc2_alpha=None,
                fc1_norm_const=None,
            )
        elif sm90_format == "fp8_block":
            megakernel = api.Sm90PullFp8MegaMoeConfig(
                intermediate_size=moe.intermediate_size,
                top_k=moe.experts_per_token,
                fp8_scale_mode="blockwise",
                gate_up_clamp=moe.swiglu_limit,
            )
        elif sm90_format == "mxfp4":
            megakernel = api.Sm90Mxfp4MegaMoeConfig(
                intermediate_size=moe.intermediate_size,
                top_k=moe.experts_per_token,
                gate_up_clamp=moe.swiglu_limit,
            )
        elif spec.kernel == "cutedsl":
            scale_kwargs: dict[str, Any] = {}
            if sm107_mxfp4:
                # MXFP4 weights with MXFP8 activations, which have no global scales.
                config_cls = api.Sm107Mxfp4MegaMoeConfig
            else:
                config_cls = (
                    api.Sm107Nvfp4MegaMoeConfig
                    if sm107
                    else api.Nvfp4CutedslMegaMoeConfig
                )
                scale_kwargs = {
                    "input_norm_const": epilogue.input_norm_const,
                    "fc1_alpha": None,
                    "fc2_alpha": None,
                    "fc1_norm_const": None,
                }
            # In-kernel fc2 reduce keeps its default (off).
            megakernel = config_cls(
                intermediate_size=moe.intermediate_size,
                top_k=moe.experts_per_token,
                gate_up_clamp=moe.swiglu_limit,
                fast_math=True,
                apply_routing_weights_before_fc2=apply_topk_in_fc1,
                combine_dtype="bf16",
                knobs=None,
                **scale_kwargs,
            )
        else:
            megakernel = api.DeepGemmMegaMoeConfig(
                intermediate_size=moe.intermediate_size,
                top_k=moe.experts_per_token,
                activation_clamp=moe.swiglu_limit,
                fast_math=True,
            )
        if sm90_format == "fp8_block":
            # The oracle already put w13 in the kernel's row order
            # (sm90_fp8_block_moe_ep_weights); the kernel reads (E, K, N) views
            # with K contiguous.
            assert weights.w13_scale is not None and weights.w2_scale is not None
            weight_pack = None
            backend = api.MegaConfig(
                megakernel=megakernel,
                quantize_input=True,
                preprocess_weights=False,
                transformed_weights=(
                    (weights.w13.transpose(1, 2), weights.w13_scale, None, None),
                    (weights.w2.transpose(1, 2), weights.w2_scale, None, None),
                ),
            )
        else:
            w13_scale, w2_scale = weights.w13_scale, weights.w2_scale
            if sm107_mxfp4:
                # FlashInfer takes the MXFP4 block scales typed as E8M0.
                assert w13_scale is not None and w2_scale is not None
                w13_scale = w13_scale.view(torch.float8_e8m0fnu)
                w2_scale = w2_scale.view(torch.float8_e8m0fnu)
            # Packed SM90 MXFP4 and SM120 Cake NVFP4 go in verbatim as
            # PrequantizedMoEWeights so FlashInfer transforms them directly
            # without requantizing.
            use_prequantized = sm90_format == "mxfp4" or (
                is_cake and w13_scale is not None and w2_scale is not None
            )
            weight_pack_cls = (
                api.PrequantizedMoEWeights if use_prequantized else api.MoEWeightPack
            )
            weight_pack = weight_pack_cls(
                w13=weights.w13,
                w2=weights.w2,
                w13_scale=w13_scale,
                w2_scale=w2_scale,
            )
            backend = api.MegaConfig(
                megakernel=megakernel,
                quantize_input=True,
                preprocess_weights=True,
            )

        self._moe_ep_tensors_cls = api.MoEEpTensors
        self._mega_layer: Any | None = api.MoEEpMegaLayer(
            bootstrap,
            fleet_params,
            weight_pack,
            backend,
        )
        # Created collectively, in the same order on every EP rank.
        self._workspaces: list[tuple[int, Any]] = []
        if sm90_format is not None:
            self._workspaces = [
                (capacity, self._mega_layer.create_workspace(capacity))
                for capacity in _SM90_WORKSPACE_CAPACITIES
                if capacity < moe.max_num_tokens
            ]
        self._device = weights.w13.device
        self._hidden_size = moe.hidden_dim
        self._max_num_tokens = max_tokens_per_rank
        self._max_input_tokens = (
            _max_local_tokens_per_rank(moe) if is_cake else moe.max_num_tokens
        )
        self._num_experts = moe.num_experts
        self._top_k = moe.experts_per_token
        self._ep_world_size = ep_group.world_size
        self._epilogue: FlashInferMoeEpEpilogue | None = epilogue
        # SM107 uses FlashInfer's owned output, which reduces only the live rows.
        self._return_workspace_view = (
            moe.routing_method is RoutingMethodType.DeepseekV4
            and not sm107
            and not is_cake
        )
        self._sm90_format = sm90_format
        self._is_cake = is_cake
        self._stage_accepts_rows_by_rank = (
            _stage_inputs_accepts_rows_by_rank(
                getattr(self._mega_layer, "stage_inputs", None)
            )
            if is_cake
            else False
        )
        if is_cake:
            logger.info_once(
                "FlashInfer MoE-EP megakernel: %s "
                "(workspace max_tokens_per_rank=%d, ep_world_size=%d)",
                type(megakernel).__name__,
                max_tokens_per_rank,
                ep_group.world_size,
            )
        else:
            logger.info_once(
                "FlashInfer MoE-EP megakernel: %s", type(megakernel).__name__
            )

    @property
    def can_overlap_shared_experts(self) -> bool:
        return False

    @property
    def output_is_reduced(self) -> bool:
        return True

    @property
    def topk_indices_dtype(self) -> torch.dtype:
        # SM90 MXFP4 and SM120 Cake kernels take int64 expert ids.
        return (
            torch.int64
            if (self._sm90_format == "mxfp4" or self._is_cake)
            else torch.int32
        )

    @property
    def is_monolithic(self) -> bool:
        return False

    def _tensors(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> Any:
        epilogue = cast(FlashInferMoeEpEpilogue, self._epilogue)
        return self._moe_ep_tensors_cls(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            fc1_alpha=epilogue.fc1_alpha,
            fc2_alpha=epilogue.fc2_alpha,
            fc1_norm_const=epilogue.fc1_norm_const,
        )

    def _ep_rows_from_dp_metadata(self, dp_metadata: Any) -> tuple[int, ...] | None:
        local_sizes = getattr(dp_metadata, "local_sizes", None)
        if local_sizes is not None and len(local_sizes) == self._ep_world_size:
            return tuple(int(v) for v in local_sizes)
        dp_tokens = getattr(dp_metadata, "num_tokens_across_dp_cpu", None)
        if dp_tokens is None:
            return None
        counts = [int(v) for v in dp_tokens.tolist()]
        if not counts:
            return None
        if len(counts) == self._ep_world_size:
            return tuple(counts)
        if self._ep_world_size % len(counts) == 0:
            sp = self._ep_world_size // len(counts)
            return tuple((c + sp - 1) // sp for c in counts for _ in range(sp))
        return None

    def _cake_schedule(
        self, local_num_tokens: int
    ) -> tuple[int, tuple[int, ...]] | None:
        """Rank-uniform `(compile_tokens_per_rank, rows_by_rank)` for Cake.

        Uses DP/SP metadata when available so Cake skips its per-layer host-sync
        routing all-gather and picks the row schedule from actual per-rank rows.
        During CUDA graph capture without DP metadata, every rank captures the
        same bucket size.
        """
        if is_forward_context_available():
            dp_metadata = get_forward_context().dp_metadata
            if dp_metadata is not None:
                rows = self._ep_rows_from_dp_metadata(dp_metadata)
                if rows is not None:
                    return max(max(rows), local_num_tokens), rows
        if _is_stream_capturing():
            rows = (local_num_tokens,) * self._ep_world_size
            return local_num_tokens, rows
        return None

    def _stage_cake_inputs(
        self,
        tensors: Any,
        *,
        compile_tokens_per_rank: int,
        rows_by_rank: tuple[int, ...],
    ) -> None:
        assert self._mega_layer is not None
        if self._stage_accepts_rows_by_rank:
            self._mega_layer.stage_inputs(
                tensors,
                compile_tokens_per_rank=compile_tokens_per_rank,
                rows_by_rank=rows_by_rank,
            )
        else:
            self._mega_layer.stage_inputs(
                tensors,
                compile_tokens_per_rank=compile_tokens_per_rank,
            )

    def _cake_global_max_rows(self, local_rows: int) -> int:
        if self._ep_world_size <= 1 or not torch.distributed.is_initialized():
            return local_rows
        ep_group = get_ep_group()
        device_group = getattr(ep_group, "device_group", None)
        if not isinstance(device_group, torch.distributed.ProcessGroup):
            return local_rows
        rows_tensor = torch.tensor([local_rows], dtype=torch.int64, device=self._device)
        torch.distributed.all_reduce(
            rows_tensor,
            op=torch.distributed.ReduceOp.MAX,
            group=device_group,
        )
        return int(rows_tensor.item())

    def _run_cake_chunked_scheduled(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        bound: int,
        rows_by_rank: tuple[int, ...],
    ) -> torch.Tensor:
        assert self._mega_layer is not None
        local_rows = hidden_states.shape[0]
        cap = self._max_num_tokens
        out = torch.empty_like(hidden_states)
        for start in range(0, bound, cap):
            if start < local_rows:
                end = min(local_rows, start + cap)
                chunk_tensors = self._tensors(
                    hidden_states[start:end],
                    topk_ids[start:end],
                    topk_weights[start:end],
                )
            else:
                end = start
                chunk_tensors = self._tensors(
                    hidden_states[:0], topk_ids[:0], topk_weights[:0]
                )
            chunk_rows = tuple(max(0, min(r - start, cap)) for r in rows_by_rank)
            chunk_bound = max(max(chunk_rows), end - start)
            self._stage_cake_inputs(
                chunk_tensors,
                compile_tokens_per_rank=chunk_bound,
                rows_by_rank=chunk_rows,
            )
            chunk_out = self._mega_layer.compute_staged(output=None)
            if end > start:
                out[start:end].copy_(chunk_out)
        return out

    def _run_cake_chunked_eager(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        global_max_rows: int,
    ) -> torch.Tensor:
        assert self._mega_layer is not None
        local_rows = hidden_states.shape[0]
        cap = self._max_num_tokens
        out = torch.empty_like(hidden_states)
        for start in range(0, global_max_rows, cap):
            if start < local_rows:
                end = min(local_rows, start + cap)
                chunk_tensors = self._tensors(
                    hidden_states[start:end],
                    topk_ids[start:end],
                    topk_weights[start:end],
                )
            else:
                end = start
                chunk_tensors = self._tensors(
                    hidden_states[:0], topk_ids[:0], topk_weights[:0]
                )
            chunk_out = self._mega_layer.forward(
                chunk_tensors,
                workspace=None,
                return_workspace_view=False,
            )
            if end > start:
                out[start:end].copy_(chunk_out)
        return out

    def __call__(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        if self._mega_layer is None:
            raise RuntimeError("FlashInfer MoE-EP layer was destroyed")
        local_rows = hidden_states.shape[0]
        if not self._is_cake and local_rows > self._max_num_tokens:
            raise ValueError(
                f"FlashInfer MoE-EP got {local_rows} tokens, but "
                f"the workspace supports at most {self._max_num_tokens}"
            )
        topk_ids_cast = topk_ids.to(self.topk_indices_dtype)
        if self._is_cake:
            if topk_weights.dtype != torch.float32:
                topk_weights = topk_weights.to(torch.float32)
            schedule = self._cake_schedule(local_rows)
            if schedule is not None:
                bound, rows_by_rank = schedule
                if bound <= self._max_num_tokens:
                    tensors = self._tensors(hidden_states, topk_ids_cast, topk_weights)
                    self._stage_cake_inputs(
                        tensors,
                        compile_tokens_per_rank=bound,
                        rows_by_rank=rows_by_rank,
                    )
                    return self._mega_layer.compute_staged(output=None)
                return self._run_cake_chunked_scheduled(
                    hidden_states,
                    topk_ids_cast,
                    topk_weights,
                    bound=bound,
                    rows_by_rank=rows_by_rank,
                )
            if local_rows > self._max_num_tokens or (
                self._max_input_tokens > self._max_num_tokens
            ):
                global_max_rows = self._cake_global_max_rows(local_rows)
                if global_max_rows > self._max_num_tokens:
                    return self._run_cake_chunked_eager(
                        hidden_states,
                        topk_ids_cast,
                        topk_weights,
                        global_max_rows=global_max_rows,
                    )
            tensors = self._tensors(hidden_states, topk_ids_cast, topk_weights)
            return self._mega_layer.forward(
                tensors,
                workspace=None,
                return_workspace_view=False,
            )
        tensors = self._tensors(hidden_states, topk_ids_cast, topk_weights)
        return self._mega_layer.forward(
            tensors,
            workspace=self._workspace(),
            return_workspace_view=self._return_workspace_view
            and getattr(self._mega_layer, "supports_output_view", False),
        )

    def _workspace(self) -> Any | None:
        """The smallest workspace that fits the batch on every EP rank.

        All ranks must use the same buffer, so without the DP-wide token
        counts this falls back to the default workspace.
        """
        if not self._workspaces or not is_forward_context_available():
            return None
        dp_metadata = get_forward_context().dp_metadata
        if dp_metadata is None:
            return None
        num_tokens = int(dp_metadata.num_tokens_across_dp_cpu.max())
        for capacity, workspace in self._workspaces:
            if num_tokens <= capacity:
                return workspace
        return None

    @torch.inference_mode()
    def warmup(self) -> None:
        if self._mega_layer is None:
            return
        hidden_states = torch.zeros(
            1,
            self._hidden_size,
            dtype=torch.bfloat16,
            device=self._device,
        )
        topk_ids = (
            torch.arange(
                self._top_k, dtype=self.topk_indices_dtype, device=self._device
            )
            .mul_(self._num_experts // self._top_k)
            .view(1, self._top_k)
        )
        topk_weights = torch.full(
            (1, self._top_k),
            1.0 / self._top_k,
            dtype=torch.float32,
            device=self._device,
        )
        tensors = self._tensors(hidden_states, topk_ids, topk_weights)
        self._mega_layer.warmup(tensors)
        for _, workspace in self._workspaces:
            self._mega_layer.warmup(tensors, workspace=workspace)

    def kernel_weights(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Kernel-resident fc1 weight, fc1 scales, fc2 weight, fc2 scales.

        Contiguous per-expert views alias the memory read by the megakernel.
        FP4 data and scales use uint8. Block-FP8 weights keep FP8.
        """
        layer = self._mega_layer
        if layer is None:
            raise RuntimeError("FlashInfer MoE-EP layer was destroyed")
        get_weights = getattr(layer, "get_transformed_weights", None)
        # FlashInfer 0.7.3–0.7.5 predate the public accessor.
        transformed = get_weights() if get_weights is not None else layer._transformed
        if self._is_cake:
            # TransformedCakeNvfp4MegaWeights stores routed weights in
            # w1_fp4 [L, 2I, H/2] / w2_fp4 [L, H, I/2] and scale vectors in
            # w1_sfb / w2_sfb over (L + 1) segments (the trailing segment holds
            # the shared expert / filler). Expose the L routed segments as
            # contiguous uint8 views aliasing the kernel's TMA buffers.
            local = transformed.local_experts
            w1_sf_rows = transformed.w1_sfb.shape[0] // (local + 1)
            w2_sf_rows = transformed.w2_sfb.shape[0] // (local + 1)
            fc1_sf = (
                transformed.w1_sfb[: local * w1_sf_rows]
                .view(local, w1_sf_rows, -1)
                .view(torch.uint8)
            )
            fc2_sf = (
                transformed.w2_sfb[: local * w2_sf_rows]
                .view(local, w2_sf_rows, -1)
                .view(torch.uint8)
            )
            return (
                _expert_major_bytes(transformed.w1_fp4),
                fc1_sf,
                _expert_major_bytes(transformed.w2_fp4),
                fc2_sf,
            )
        # The SM90 legs end in two scale slots: unused by blockwise FP8, while
        # MXFP4 keeps a per-expert scale there (hence no EPLB).
        (fc1_weight, fc1_sf, *_), (fc2_weight, fc2_sf, *_) = transformed
        # Block-FP8 weights keep their dtype, so the layer holds the kernel's
        # FP8 runtime layout that preprocessed-weight loading rebuilds from.
        as_bytes = self._sm90_format != "fp8_block"
        return (
            _expert_major_bytes(fc1_weight, as_bytes),
            _expert_major_bytes(fc1_sf, as_bytes),
            _expert_major_bytes(fc2_weight, as_bytes),
            _expert_major_bytes(fc2_sf, as_bytes),
        )

    def expert_weight_views(self) -> tuple[torch.Tensor, ...]:
        """Kernel weight views and per-expert epilogue tensors."""
        epilogue = cast(FlashInferMoeEpEpilogue, self._epilogue)
        vectors = (epilogue.fc1_alpha, epilogue.fc2_alpha, epilogue.fc1_norm_const)
        return (*self.kernel_weights(), *(v for v in vectors if v is not None))

    def destroy(self) -> None:
        mega_layer = self._mega_layer
        if mega_layer is None:
            return
        mega_layer.destroy()
        self._mega_layer = None
        self._workspaces = []
        self._epilogue = None

    def __del__(self) -> None:
        # Avoid contextlib.suppress here: module globals may already be None
        # during interpreter shutdown.
        try:  # noqa: SIM105
            self.destroy()
        except Exception:
            pass


def _expert_major_bytes(tensor: torch.Tensor, as_bytes: bool = True) -> torch.Tensor:
    """Contiguous storage of a per-expert kernel tensor, 1-byte dtypes as uint8
    unless `as_bytes` is False.

    The CuTeDSL kernel keeps (E, K, N) transpose views over (E, N, K) storage.
    """
    if not tensor.is_contiguous():
        tensor = tensor.transpose(1, 2)
    if not tensor.is_contiguous():
        raise ValueError(f"expert tensor is not expert-major: {tensor.stride()}")
    if as_bytes and tensor.element_size() == 1:
        return tensor.view(torch.uint8)
    return tensor
