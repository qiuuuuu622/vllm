# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer's SM120 nosync MegaMoE as the routed experts of a DP+EP decode
instance (`KernelConfig.flashinfer_moe_ep_nosync`).

`sm120_mxfp4_mxfp8_bf16_nosync` runs a layer's routed experts as one
persistent kernel: it exchanges the routes, sends each token's MXFP8 row to the
ranks holding its experts (PCIe peer-to-peer stores, or NCCL GIN puts over the
NIC), runs FC1, clamped SwiGLU and FC2 there, and sums the BF16 partials it
gets back with the routing weights. Its workspace holds at most 224 tokens per
rank, and a group spans at most 32 ranks.

`FlashInferNosyncMoE` runs the kernel as a plain `MoEEpMegaLayer` in place of
the layer's modular kernel. The layer keeps its experts in the kernel's layout
only, and a call with more tokens on some rank than the workspace holds runs
as chunks, the same number on every rank (`num_chunks`). Decode steps stay
small, so only P/D decode instances (KV consumers) use it.

Adapted from vllm-project/vllm#69147.
"""

from __future__ import annotations

import inspect
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch

from vllm.config import get_current_vllm_config_or_none
from vllm.config.kernel import (
    FlashInferMoeEpNosyncActivation,
    FlashInferMoeEpNosyncTransport,
)
from vllm.distributed import get_ep_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.platforms import current_platform
from vllm.utils.flashinfer import (
    has_flashinfer_moe_ep_nosync,
    has_flashinfer_moe_ep_nosync_activation,
)
from vllm.utils.import_utils import _get_runtime_nccl_version

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig, VllmConfig
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

logger = init_logger(__name__)

# Limits of the kernel (flashinfer/moe_ep/backends/mega/kernel/sm120/
# mxfp4_mxfp8_bf16_nosync). Groups of more than 8 ranks load its 32-rank build,
# which holds fewer experts per rank.
_CAPABILITY = (12, 0)
_MAX_RANKS = 32
_ONE_HOST_BUILD_RANKS = 8
_MAX_LOCAL_EXPERTS = 256
_MAX_LOCAL_EXPERTS_WIDE = 64
_MAX_TOP_K = 8
_MAX_HIDDEN = 7936
_ALIGNMENT = 256
# GIN puts need the NCCL Device API; NCCL takes the traffic class of their
# queue pairs from the first of these variables that is set.
_GIN_MIN_NCCL_VERSION = 23007  # 2.30.7
_GIN_TRAFFIC_CLASS_ENVS = ("NCCL_GIN_IB_TC", "NCCL_IB_TC")
# The routed experts' parameters, in the order of `NosyncMegaWeights`.
_EXPERT_PARAMS = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")


@dataclass(frozen=True)
class NosyncSettings:
    """`KernelConfig.flashinfer_moe_ep_nosync*` and the parallel options the
    kernel depends on, read while the model is built."""

    transport: FlashInferMoeEpNosyncTransport
    max_tokens_per_rank: int
    activation: FlashInferMoeEpNosyncActivation = "mxfp8"
    microbatching: bool = False
    elastic_ep: bool = False

    @property
    def uses_gin(self) -> bool:
        """Whether some pairs of ranks may talk over NCCL GIN."""
        return self.transport != "p2p"


def kv_role_reason(kv_transfer_config: KVTransferConfig | None) -> str | None:
    """Why an instance is not a P/D decode instance (a KV consumer only), or
    None when it is."""
    if kv_transfer_config is None or not kv_transfer_config.is_kv_transfer_instance:
        return "no KV transfer"
    if kv_transfer_config.is_kv_producer:
        return "a KV producer"
    if not kv_transfer_config.is_kv_consumer:
        return "no KV consumer"
    return None


def nosync_settings(vllm_config: VllmConfig | None = None) -> NosyncSettings | None:
    """The opt-in of the current config, or None when it is off or this is not
    a decode instance."""
    if vllm_config is None:
        vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None or not getattr(
        vllm_config.kernel_config, "flashinfer_moe_ep_nosync", False
    ):
        return None
    kernel_config = vllm_config.kernel_config
    role = kv_role_reason(vllm_config.kv_transfer_config)
    if role is not None:
        logger.warning_once(
            "flashinfer_moe_ep_nosync runs on P/D decode instances (KV consumers "
            "only), and this instance is %s: its routed experts keep the "
            "configured MoE path, since prefills would run in calls of at most "
            "224 tokens per rank.",
            role,
        )
        return None
    parallel_config = vllm_config.parallel_config
    return NosyncSettings(
        transport=kernel_config.flashinfer_moe_ep_nosync_transport,
        max_tokens_per_rank=kernel_config.flashinfer_moe_ep_nosync_max_tokens,
        activation=kernel_config.flashinfer_moe_ep_nosync_activation,
        microbatching=parallel_config.use_ubatching,
        elastic_ep=parallel_config.enable_elastic_ep,
    )


def log_nosync_off(subject: str, reasons: Sequence[str], *, info: bool = False) -> None:
    """Say once why `subject` keeps the configured MoE path."""
    log = logger.info_once if info else logger.warning_once
    log(
        "flashinfer_moe_ep_nosync: %s keep the configured MoE path (%s).",
        subject,
        "; ".join(reasons),
    )


def device_capability() -> tuple[int, int] | None:
    """This GPU's compute capability."""
    capability = current_platform.get_device_capability()
    return None if capability is None else (capability.major, capability.minor)


def capability_reason(capability: tuple[int, int] | None) -> str:
    """The reason a GPU of another compute capability gives."""
    found = "unknown" if capability is None else f"{capability[0]}.{capability[1]}"
    return f"compute capability {found}, needs 12.0"


def deployment_unsupported_reasons(
    moe: FusedMoEConfig,
    settings: NosyncSettings,
    *,
    capability: tuple[int, int] | None,
    spans_hosts: bool,
) -> tuple[str, ...]:
    """Why the deployment's MoE layers cannot run the kernel; empty when they
    can. Every input is the same on every EP rank, so all ranks agree."""
    reasons: list[str] = []
    if capability != _CAPABILITY:
        reasons.append(capability_reason(capability))
    parallel = moe.moe_parallel_config
    ep_size = parallel.ep_size
    if not parallel.use_all2all_kernels:
        reasons.append("no expert-parallel all2all, needs DP+EP")
    elif ep_size > _MAX_RANKS:
        reasons.append(f"{ep_size} EP ranks, at most {_MAX_RANKS}")
    if parallel.pcp_size > 1:
        reasons.append("prefill context parallelism")
    if parallel.enable_eplb or moe.num_experts != moe.num_logical_experts:
        reasons.append("EPLB")
    if settings.microbatching:
        reasons.append("microbatching (DBO)")
    if settings.elastic_ep:
        reasons.append("elastic EP")
    if moe.is_lora_enabled:
        reasons.append("LoRA")
    if moe.activation != MoEActivation.SILU:
        reasons.append(f"{moe.activation.value} activation, needs SwiGLU")
    if moe.swiglu_alpha is not None or moe.swiglu_beta is not None:
        reasons.append("SwiGLU alpha or beta")
    if moe.has_bias:
        reasons.append("expert bias")
    if moe.in_dtype != torch.bfloat16:
        reasons.append(f"{moe.in_dtype} activations, needs bfloat16")
    if moe.experts_per_token > _MAX_TOP_K:
        reasons.append(f"top-{moe.experts_per_token} routing, at most {_MAX_TOP_K}")
    if moe.hidden_dim % _ALIGNMENT or moe.hidden_dim > _MAX_HIDDEN:
        reasons.append(
            f"hidden size {moe.hidden_dim}, needs a multiple of {_ALIGNMENT} "
            f"up to {_MAX_HIDDEN}"
        )
    if moe.intermediate_size_per_partition % _ALIGNMENT:
        reasons.append(
            f"intermediate size {moe.intermediate_size_per_partition}, needs a "
            f"multiple of {_ALIGNMENT}"
        )
    local_experts, remainder = divmod(moe.num_experts, ep_size)
    max_local = (
        _MAX_LOCAL_EXPERTS
        if ep_size <= _ONE_HOST_BUILD_RANKS
        else _MAX_LOCAL_EXPERTS_WIDE
    )
    if remainder:
        reasons.append(f"{moe.num_experts} experts over {ep_size} EP ranks")
    elif local_experts > max_local:
        reasons.append(
            f"{local_experts} experts per rank, at most {max_local} with "
            f"{ep_size} ranks"
        )
    if settings.transport == "p2p" and spans_hosts:
        reasons.append("transport 'p2p' across hosts, needs 'auto' or 'nic'")
    return tuple(reasons)


def runtime_unsupported_reasons(settings: NosyncSettings) -> tuple[str, ...]:
    """What this process lacks to run the kernel with `settings`."""
    reasons: list[str] = []
    if not has_flashinfer_moe_ep_nosync():
        reasons.append("FlashInfer without sm120_mxfp4_mxfp8_bf16_nosync")
    elif (
        settings.activation != "mxfp8" and not has_flashinfer_moe_ep_nosync_activation()
    ):
        reasons.append(
            "FlashInfer without sm120_mxfp4_mxfp8_bf16_nosync "
            f"activation={settings.activation!r}"
        )
    if settings.uses_gin:
        version = _get_runtime_nccl_version()
        if version is None or version < _GIN_MIN_NCCL_VERSION:
            found = (
                "unknown"
                if version is None
                else f"{version // 10000}.{version // 100 % 100}.{version % 100}"
            )
            reasons.append(f"NCCL {found}, GIN needs 2.30.7 or newer")
        process_group_nccl = getattr(torch.distributed, "ProcessGroupNCCL", None)
        if not hasattr(process_group_nccl, "_comm_ptr"):
            reasons.append("ProcessGroupNCCL without _comm_ptr, which GIN needs")
    return tuple(reasons)


def layer_unsupported_reasons(layer: RoutedExperts) -> tuple[str, ...]:
    """Why a layer's experts cannot run the kernel; empty when they can."""
    reasons: list[str] = []
    if layer.expert_placement_strategy != "linear":
        reasons.append(f"{layer.expert_placement_strategy} expert placement")
    if layer.apply_router_weight_on_input:
        reasons.append("router weights applied to the input")
    return tuple(reasons)


def unsupported_reasons(
    layer: RoutedExperts, settings: NosyncSettings
) -> tuple[str, ...]:
    """Every reason a layer cannot run the kernel; empty when it can."""
    moe = layer.moe_config
    spans_hosts = (
        settings.transport == "p2p"
        and moe.moe_parallel_config.use_all2all_kernels
        and ep_group_spans_hosts()
    )
    return (
        deployment_unsupported_reasons(
            moe, settings, capability=device_capability(), spans_hosts=spans_hosts
        )
        + layer_unsupported_reasons(layer)
        + runtime_unsupported_reasons(settings)
    )


def warn_if_gin_traffic_class_unset(settings: NosyncSettings) -> None:
    """GIN queue pairs take no traffic class from the kernel. On the port's
    default, lossy class, FC2 partials get dropped under load and the layer
    stalls (flashinfer#9657), so ask for the lossless one."""
    if not settings.uses_gin or any(os.environ.get(n) for n in _GIN_TRAFFIC_CLASS_ENVS):
        return
    logger.warning_once(
        "flashinfer_moe_ep_nosync: transport %r may send over NCCL GIN, but "
        "neither NCCL_GIN_IB_TC nor NCCL_IB_TC is set, so its RoCE queue pairs "
        "use the port's default traffic class, where dropped FC2 partials stall "
        "the layer. Set one of them to the lossless class "
        "(VLLM_FLASHINFER_RDMA_TRAFFIC_CLASS does not apply to this kernel).",
        settings.transport,
    )


def ep_group_spans_hosts() -> bool:
    """Whether the EP group spans hosts, as its all2all manager found at start
    (True when the group has none)."""
    communicator = get_ep_group().device_communicator
    manager = getattr(communicator, "all2all_manager", None)
    return bool(getattr(manager, "internode", True))


def nosync_expert_weights(layer: torch.nn.Module) -> Any:
    """The kernel's layout of a layer's MXFP4 experts (FlashInfer's
    `NosyncMegaWeights`).

    The parameters hold the checkpoint layout: packed E2M1 `[E, 2I, H/2]` gate
    rows then up rows and `[E, H, I/2]`, UE8M0 scales per 32. The kernel
    interleaves the gate and up rows per 16 and regroups the scales, in new
    tensors; `w2` keeps the parameter's storage.
    """
    import flashinfer.moe_ep as fi

    w13, w2, w13_scale, w2_scale = (getattr(layer, n).data for n in _EXPERT_PARAMS)
    return fi.preprocess_sm120_mxfp4_mxfp8_nosync_mega_weights(
        fi.PrequantizedMoEWeights(
            w13=w13, w2=w2, w13_scale=w13_scale, w2_scale=w2_scale
        ),
        hidden_size=w13.shape[2] * 2,
        intermediate_size=w2.shape[2] * 2,
    )


def bind_expert_weights(layer: torch.nn.Module, weights: Any) -> None:
    """Make the layer's expert parameters the kernel's tensors, which releases
    the checkpoint layout: the layer holds one copy of its experts, the one the
    kernel reads, and weight snapshots save and restore it in place."""
    tensors = (weights.w13, weights.w2, weights.w13_scale, weights.w2_scale)
    for name, tensor in zip(_EXPERT_PARAMS, tensors):
        getattr(layer, name).data = tensor


def max_rank_tokens(num_tokens: int, cpu_group: Any, ep_size: int) -> int:
    """The largest token count any EP rank has in this call, the same on every
    rank.

    DP and SP steps carry every DP rank's token count, synchronized before the
    step (`DPMetadata`). A CUDA graph keeps the chunk count of its capture:
    every rank captures the same padded sizes, and before each step the DP
    ranks agree on the graph mode and pad to the same size, so every rank
    replays a FULL_DECODE_ONLY bucket with the same calls, and an eager step
    decides from the same synchronized counts. Other eager calls ask the EP
    group with one host all-reduce.
    """
    if is_forward_context_available():
        dp_metadata = get_forward_context().dp_metadata
        if dp_metadata is not None:
            return int(dp_metadata.num_tokens_across_dp_cpu.max())
    if ep_size == 1 or current_platform.is_current_stream_capturing():
        return num_tokens
    largest = torch.tensor([num_tokens], dtype=torch.int64)
    torch.distributed.all_reduce(
        largest, op=torch.distributed.ReduceOp.MAX, group=cpu_group
    )
    return int(largest.item())


def _config_accepts_activation(config_cls: Any) -> bool:
    """Whether FlashInfer's nosync megakernel config accepts `activation=`."""
    try:
        params = inspect.signature(config_cls).parameters
    except (TypeError, ValueError):
        return False
    return "activation" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


class FlashInferNosyncMoE:
    """A MoE layer's routed experts on the nosync kernel.

    The layers share one workspace, which the first `warmup` allocates. Both
    and every kernel call are collective over the EP group: all ranks build and
    warm up the same layers in the same order and make the same calls.
    """

    def __init__(
        self, moe: FusedMoEConfig, settings: NosyncSettings, weights: Any
    ) -> None:
        import flashinfer.moe_ep as fi

        ep_group = get_ep_group()
        # Fixed for the process: CUDA graphs capture the workspace's buffers.
        self.capacity = min(settings.max_tokens_per_rank, moe.max_num_tokens)
        limit = moe.swiglu_limit
        megakernel_cls: Any = fi.Sm120_Mxfp4_Mxfp8_Bf16_Nosync_MegaMoeConfig
        megakernel_kwargs: dict[str, Any] = {
            "intermediate_size": weights.w2.shape[2] * 2,
            "top_k": moe.experts_per_token,
            "swiglu_limit": math.inf if limit is None else float(limit),
            "transport": settings.transport,
        }
        if settings.activation != "mxfp8" or _config_accepts_activation(megakernel_cls):
            megakernel_kwargs["activation"] = settings.activation
        self._layer = fi.MoEEpMegaLayer(
            fi.BootstrapConfig(
                world_size=ep_group.world_size,
                rank=ep_group.rank_in_group,
                device=torch.accelerator.current_device_index(),
                process_group=ep_group.device_group,
            ),
            fi.FleetParams(
                num_experts=moe.num_experts,
                max_tokens_per_rank=self.capacity,
                token_hidden_size=moe.hidden_dim,
            ),
            # No source pack: FlashInfer takes the transformed weights instead.
            cast(Any, None),
            fi.MegaConfig(
                megakernel=megakernel_cls(**megakernel_kwargs),
                quantize_input=True,
                preprocess_weights=False,
                transformed_weights=weights,
            ),
        )
        self._tensors = fi.MoEEpTensors
        self._cpu_group = ep_group.cpu_group
        self._ep_size = ep_group.world_size

    def warmup(self) -> None:
        """Run one call so that CUDA graphs can capture the kernel.

        A kernel gives up on peers that do not arrive within 30 s, so the ranks
        first finish their queued work and meet.
        """
        torch.accelerator.synchronize()
        torch.distributed.barrier(group=self._cpu_group)
        self._layer.warmup()

    def num_chunks(self, num_tokens: int) -> int:
        """The kernel calls every rank makes for this call: enough for the
        rank with the most tokens, at least one."""
        bound = max_rank_tokens(num_tokens, self._cpu_group, self._ep_size)
        return max(1, -(-bound // self.capacity))

    def apply(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """The routed experts' weighted sum for this rank's rows.

        Chunk `c` takes rows `[c * capacity, (c + 1) * capacity)`; a rank with
        fewer rows passes short or empty chunks, which the kernel takes (it
        runs one masked row for a rank without tokens). The kernel writes each
        chunk's rows into the output directly.
        """
        rows = hidden_states.shape[0]
        chunks = self.num_chunks(rows)
        if rows > chunks * self.capacity:
            raise RuntimeError(
                f"{rows} rows on this rank exceed the {chunks} nosync MegaMoE "
                f"calls of {self.capacity} tokens its peers agreed on"
            )
        topk_ids = topk_ids.to(torch.int64)
        topk_weights = topk_weights.to(torch.float32)
        output = torch.empty_like(hidden_states)
        for chunk in range(chunks):
            start = min(chunk * self.capacity, rows)
            end = min(start + self.capacity, rows)
            self._layer.forward(
                self._tensors(
                    hidden_states=hidden_states[start:end],
                    topk_ids=topk_ids[start:end],
                    topk_weights=topk_weights[start:end],
                    output=output[start:end],
                )
            )
        return output
