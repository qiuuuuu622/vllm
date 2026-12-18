# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 quantization methods on NVIDIA GPUs before SM100.

`DeepseekV4FP8Config` asks this module, on CUDA only, for the methods of
the MXFP8 linear layers and of the MXFP4 routed experts:

- On A100 (SM80) and H100 (SM90, except at TP1) the MXFP8 linear layers run
  as BF16 GEMMs on weights dequantized once at load, and decode steps of a few
  rows on an FP8 GEMV kernel that reads a packed copy of the FP8 weights.
- On A100 and H100 the Marlin MXFP4 experts pad the per-rank intermediate
  size to a multiple of 64 instead of 128, and leave their top-k reduction to
  the next mHC boundary. vLLM picks the experts' backend: Marlin on A100,
  Humming on H100 unless `--moe-backend marlin` is given.
- On SM120 DP+EP decode instances with `flashinfer_moe_ep_nosync`, the target
  model's MXFP4 experts run on FlashInfer's nosync MegaMoE alone.

Every other GPU gets the stock methods.
"""

from __future__ import annotations

import copy
import functools
from typing import TYPE_CHECKING, Any, cast

import regex as re
import torch

from vllm.config import get_current_vllm_config, get_current_vllm_config_or_none
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    HummingIndexedExperts,
)
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
    MarlinExperts,
    fused_marlin_moe,
)
from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_nosync import (
    FlashInferNosyncMoE,
    NosyncSettings,
    bind_expert_weights,
    capability_reason,
    device_capability,
    expert_weight_bytes,
    log_nosync_off,
    nosync_expert_weights,
    nosync_settings,
    prequantized_expert_weights,
    unsupported_reasons,
    warn_if_gin_traffic_class_unset,
)
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptNvFp4Config,
    ModelOptNvFp4FusedMoE,
)
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp8Dynamic,
)
from vllm.model_executor.utils import is_weights_pre_processed
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up

if TYPE_CHECKING:
    from vllm.distributed.eplb.eplb_state import EplbLayerState
    from vllm.model_executor.layers.fused_moe import FusedMoEConfig, RoutedExperts
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEParallelConfig,
        FusedMoEQuantConfig,
    )
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        ExpertTokensMetadata,
        FusedMoEExperts,
    )
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
        SharedExperts,
        SharedExpertsInput,
    )
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod

logger = init_logger(__name__)

# The decoder layer index in a routed-experts layer's name.
_LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def mxfp8_linear_as_bf16() -> bool:
    """Whether the MXFP8 linear layers run as BF16 GEMMs: on A100 (SM80) and
    H100 (SM90), whose MXFP8 kernels (Marlin, Humming) are slower than cuBLAS
    on the weights dequantized once at load at decode sizes. SM80 always does
    (its attention reads the BF16 `wo_a` weight); SM90 only when no MXFP8
    linear backend is requested explicitly and not at TP1, where every rank
    holds whole dense layers and the BF16 copy and the GEMV's packed copy cost
    12.4 GiB per GPU for DeepSeek-V4.1-Flash, against about 1% of decode time."""
    if current_platform.is_device_capability(80):
        return True
    if not current_platform.is_device_capability(90):
        return False
    if get_tensor_model_parallel_world_size() == 1:
        return False
    kernel_config = get_current_vllm_config().kernel_config
    overrides = kernel_config.linear_backend_per_quant or {}
    return (overrides.get("mxfp8") or kernel_config.linear_backend) == "auto"


# Decode steps of at most this many rows run the MXFP8 linear layers on the
# FP8 GEMV (`model_executor/kernels/linear/decode_gemv.py`), which reads the
# FP8 weights, half the bytes of the BF16 copy. Larger steps and prefill keep
# cuBLAS on the BF16 copy. On H100 at TP8 a layer's dense GEMMs take 0.65x
# cuBLAS's time at 6 rows, 0.71x at 12 and 0.77x at 24, and about the same
# time at 48. The packed copy costs N x K bytes per layer (about 29 MB per
# decoder layer, 1.2 GB per GPU at TP8), taken from the KV cache.
GEMV_MAX_ROWS = 24


def pack_for_gemv(
    weight: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The GEMV kernel's copy of an MXFP8 weight `[N, K]` with row-expanded
    UE8M0 scales `[N, K / 32]`, or None for a weight it cannot take: a
    shape that is not whole 32 x 32 blocks, scales that differ within a block's
    rows, or a scale above `2^7`."""
    from .specialized_decode.ampere.gemv import GROUP, MAX_SCALE_CODE, pack_weight

    n, k = weight.shape
    if weight.element_size() != 1 or n % GROUP or k % GROUP:
        return None
    codes = scales[:n, : k // GROUP].contiguous().view(torch.uint8)
    blocks = codes.view(n // GROUP, GROUP, k // GROUP)
    if not torch.equal(blocks, blocks[:, :1].expand_as(blocks)):
        return None
    if int(codes.max()) > MAX_SCALE_CODE:
        return None
    return pack_weight(weight, codes)


@functools.cache
def bf16_mxfp8_linear_method_cls() -> type[ModelOptLinearMethod]:
    """`ModelOptLinearMethod` with the MXFP8 weights dequantized to BF16 at
    load (the emulation kernel) instead of the platform's MXFP8 kernel, and
    decode steps of at most `GEMV_MAX_ROWS` rows on the FP8 GEMV kernel."""
    from vllm.model_executor.kernels.linear.decode_gemv import (
        DecodeGemvPolicy,
        apply_decode_gemv,
        attach_decode_gemv,
        restore_decode_gemv,
    )
    from vllm.model_executor.kernels.linear.mxfp8.emulation import (
        EmulationMxfp8LinearKernel,
    )
    from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
        Mxfp8LinearLayerConfig,
    )
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptLinearMethod,
    )

    policy = DecodeGemvPolicy(max_rows=GEMV_MAX_ROWS)

    class DecodeGemvMxfp8LinearKernel(EmulationMxfp8LinearKernel):
        """BF16 cuBLAS on the weights dequantized at load, and the FP8 GEMV
        on a packed copy of the FP8 weights for small decode steps."""

        def restore_pre_processed_weights(self, layer: torch.nn.Module) -> None:
            if self.config.bmm_batch_size is None:
                restore_decode_gemv(layer, policy, super().apply_weights)

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            if is_weights_pre_processed():
                self.restore_pre_processed_weights(layer)
                return
            weight, scales = layer.weight, layer.weight_scale
            assert isinstance(weight, torch.Tensor)
            assert isinstance(scales, torch.Tensor)
            if self.config.bmm_batch_size is None:
                attach_decode_gemv(
                    layer, weight.data, scales.data, policy, super().apply_weights
                )
            super().process_weights_after_loading(layer)

        def apply_weights(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if bias is None and (out := apply_decode_gemv(layer, x)) is not None:
                return out
            return super().apply_weights(layer, x, bias)

    class BF16Mxfp8LinearMethod(ModelOptLinearMethod):
        """The MXFP8 linear layer as a BF16 GEMM on dequantized weights."""

        # As declared by `ModelOptLinearMethod`, which holds any selected
        # kernel; mypy would otherwise type it from the assignment below.
        kernel: Any

        def create_weights(self, layer, *args, **kwargs) -> None:
            super().create_weights(layer, *args, **kwargs)
            logger.info_once(
                "DeepSeek-V4.1 MXFP8 linear layers: BF16 GEMMs on weights "
                "dequantized at load, FP8 GEMV up to %d rows, in place of %s",
                GEMV_MAX_ROWS,
                type(self.kernel).__name__,
            )
            self.kernel = DecodeGemvMxfp8LinearKernel(
                Mxfp8LinearLayerConfig(
                    weight_shape=self.fmt.kernel_weight_shape(layer),
                    bmm_batch_size=getattr(layer, "bmm_batch_size", None),
                )
            )

    return BF16Mxfp8LinearMethod


def mxfp8_linear_method_cls() -> type[ModelOptLinearMethod]:
    """The method of the MXFP8 linear layers (`mxfp8_linear_as_bf16`)."""
    if mxfp8_linear_as_bf16():
        return bf16_mxfp8_linear_method_cls()
    from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod

    return ModelOptLinearMethod


@functools.cache
def _identity_index(device: torch.device, length: int) -> torch.Tensor:
    """`arange(length)` as INT32 on `device`, one copy per process: a
    weight reload rebuilds the experts, and the captured CUDA graphs keep
    reading this address."""
    return torch.arange(length, dtype=torch.int32, device=device)


class DeferringMarlinExperts(MarlinExperts):
    """Marlin's experts that can leave the top-k reduction to the next mHC
    boundary's fused all-reduce (`AllReduceMHC.finalize`), as SM100's
    TRT-LLM-Gen experts do: when the layer's config defers a call, GEMM2
    writes its rows unweighted, one per route, and the boundary weights and
    sums them and adds the shared output inside the all-reduce. The rows are
    in route order, so the boundary's row index is the identity: one copy
    per device (`_identity_index`) serves every deferred call (Marlin's
    `post_gemm2_hook` path would build it with a kernel per call)."""

    route_index: torch.Tensor | None = None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Take the deferred calls' row index, outside any CUDA graph."""
        super().process_weights_after_loading(layer)
        if self.moe_config.use_deferred_moe_finalize:
            max_num_tokens = self.moe_config.defer_moe_finalize_max_num_tokens
            assert max_num_tokens > 0 and self.w1_scale is not None
            self.route_index = _identity_index(
                self.w1_scale.device, max_num_tokens * self.moe_config.experts_per_token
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
        expert_tokens_meta: ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> UnfinalizedMoEOutput | None:
        # The layer routes the output by the same answer, so a call it defers
        # must defer.
        if not self.moe_config.should_defer_moe_finalize(hidden_states.shape[0]):
            super().apply(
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
            )
            return None
        if (
            self.post_gemm2_hook is not None
            or self._lora_context is not None
            or apply_router_weight_on_input
            or expert_map is not None
        ):
            raise NotImplementedError(
                "A deferred Marlin call takes no post-GEMM2 hook, LoRA, router "
                "weights on the input or expert map."
            )
        assert self.w1_scale is not None and self.w2_scale is not None
        assert self.route_index is not None
        routes: list[torch.Tensor] = []
        # As MarlinExperts.apply, but GEMM2 leaves its rows unweighted and
        # moe_sum keeps them.
        fused_marlin_moe(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            bias1=self.w1_bias,
            bias2=self.w2_bias,
            w1_scale=self.w1_scale,
            w2_scale=self.w2_scale,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            global_scale1=self.g1_alphas,
            global_scale2=self.g2_alphas,
            w1_zeros=self.w1_zp,
            w2_zeros=self.w2_zp,
            quant_type_id=self.quant_type_id,
            global_num_experts=global_num_experts,
            activation=activation,
            activation_func=self.activation,
            activation_config=self.activation_config,
            moe_sum=lambda rows, *_: routes.append(rows),
            output=output,
            # Swapped as in MarlinExperts.apply (see workspace_shapes).
            intermediate_cache13=workspace2,
            intermediate_cache2=workspace13,
            mul_topk_weights_in_gemm2=False,
        )
        num_routes = topk_ids.numel()
        return UnfinalizedMoEOutput(
            gemm2_permuted=routes[0].view(num_routes, -1),
            expert_weights=topk_weights,
            expanded_idx_to_permuted_idx=self.route_index[:num_routes].view_as(
                topk_ids
            ),
            route_major=True,
        )


class DeferringHummingExperts(HummingIndexedExperts):
    """Humming's indexed experts that can leave the top-k reduction to the
    next mHC boundary's all-reduce on SM12x, FlashInfer's PCIe IPC
    all-reduce with the MoE output formed in it (`ops/mhc.py`,
    `moe_all_reduce`): when the layer's config defers a call, the GEMM2 rows,
    one per route and unweighted, go to the boundary with the routing weights
    and ids, and the all-reduce weights, sums and adds the shared output. The
    rows are in route order (`DeferringMarlinExperts`)."""

    route_index: torch.Tensor | None = None
    # TopkAlign and moe_align finish writing the routing before any dependent
    # launches, so each Humming kernel (input processing, GEMM1, activation,
    # GEMM2) can start during its producer's tail.
    use_pdl = True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Take the deferred calls' row index, outside any CUDA graph."""
        super().process_weights_after_loading(layer)
        if self.moe_config.use_deferred_moe_finalize:
            max_num_tokens = self.moe_config.defer_moe_finalize_max_num_tokens
            assert max_num_tokens > 0
            self.route_index = _identity_index(
                torch.device(self.moe_config.device),
                max_num_tokens * self.moe_config.experts_per_token,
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
        expert_tokens_meta: ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
        a1q_scale2: torch.Tensor | None = None,
    ) -> UnfinalizedMoEOutput | None:
        # The layer routes the output by the same answer, so a call it defers
        # must defer.
        if not self.moe_config.should_defer_moe_finalize(hidden_states.shape[0]):
            super().apply(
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
                a1q_scale2=a1q_scale2,
            )
            return None
        if expert_map is not None or apply_router_weight_on_input:
            raise NotImplementedError(
                "A deferred Humming call takes no expert map or router weights "
                "on the input."
            )
        assert self.route_index is not None
        routes = self.routes(
            hidden_states,
            w1,
            w2,
            topk_ids,
            activation,
            expert_map,
            a1q_scale,
            workspace13,
            workspace2,
            expert_tokens_meta,
            apply_router_weight_on_input,
            a1q_scale2=a1q_scale2,
        )
        num_routes = topk_ids.numel()
        return UnfinalizedMoEOutput(
            gemm2_permuted=routes.view(num_routes, -1),
            expert_weights=topk_weights,
            expanded_idx_to_permuted_idx=self.route_index[:num_routes].view_as(
                topk_ids
            ),
            route_major=True,
            route_ids=topk_ids,
        )


class HummingMxfp4MoEMethod(Mxfp4MoEMethod):
    """The MXFP4 routed experts on SM12x: prefer Humming under
    `moe_backend="auto"` so SM12x MXFP4 layers (including MTP/DSpark draft
    layers) run native MXFP8 W4A8 (`HummingGroupedExperts` for EP non-batched,
    `BatchedHummingGroupedExperts` for batched EP, and `DeferringHummingExperts`
    when indexed experts are selected) instead of falling through to
    `DeepGemmFP4Experts`.

    With `flashinfer_moe_ep_nosync` on a DP+EP decode instance, the target
    model's layers run on FlashInfer's SM120 nosync MegaMoE instead
    (`FlashInferNosyncMoE`): their experts take its layout, and they get no
    Humming weights or modular kernel. A layer the kernel cannot serve keeps
    Humming alone, and so do the DSpark/MTP draft layers, which hold their own
    experts."""

    _nosync_settings: NosyncSettings | None = None
    _nosync: FlashInferNosyncMoE | None = None
    # DSpark/MTP draft layers come after the target's (`DeepseekV4MoE`).
    _num_target_layers: int | None = None

    def __init__(self, moe: FusedMoEConfig, activation_key: QuantKey | None = None):
        super().__init__(moe, activation_key=activation_key)
        if self.experts_cls is HummingIndexedExperts:
            self.experts_cls = DeferringHummingExperts
        vllm_config = get_current_vllm_config_or_none()
        self._nosync_settings = nosync_settings(vllm_config)
        self._num_target_layers = getattr(
            getattr(getattr(vllm_config, "model_config", None), "hf_config", None),
            "num_hidden_layers",
            None,
        )

    @property
    def supports_internal_mk(self) -> bool:
        # The nosync kernel exchanges the tokens itself: the runner must not
        # gather the DP ranks' rows around it.
        return self._nosync is not None or super().supports_internal_mk

    def _is_draft_layer(self, layer_name: str) -> bool:
        match = _LAYER_INDEX_RE.search(layer_name)
        return (
            match is not None
            and self._num_target_layers is not None
            and int(match.group(1)) >= self._num_target_layers
        )

    def _uses_nosync(self, layer: RoutedExperts) -> bool:
        """Whether the layer's experts go to the nosync kernel: a target model
        layer of a decode instance that opted in, with nothing in the
        deployment, the process or the layer ruling it out."""
        settings = self._nosync_settings
        if settings is None:
            return False
        if self._is_draft_layer(layer.layer_name):
            log_nosync_off(
                "the DSpark/MTP draft layers",
                ("their own experts; the nosync kernel serves the target model's",),
                info=True,
            )
            return False
        reasons = unsupported_reasons(layer, settings)
        if reasons:
            log_nosync_off("the routed experts", reasons)
            return False
        if is_weights_pre_processed():
            raise ValueError(
                "flashinfer_moe_ep_nosync rearranges the checkpoint's MXFP4 routed "
                "experts at load and cannot take weights processed elsewhere (the "
                "IPC weight cache, a kernel-format reload): load the checkpoint or "
                "turn flashinfer_moe_ep_nosync off"
            )
        return True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        experts = cast("RoutedExperts", layer)
        if self._nosync is not None:
            raise NotImplementedError(
                "reloading weights is not supported with flashinfer_moe_ep_nosync"
            )
        if not self._uses_nosync(experts):
            super().process_weights_after_loading(experts)
            return
        settings = self._nosync_settings
        assert settings is not None
        weights = (
            prequantized_expert_weights(experts)
            if settings.unified_hybrid
            else nosync_expert_weights(experts)
        )
        try:
            nosync = FlashInferNosyncMoE(self.moe, settings, weights)
        except ValueError as error:  # FlashInfer's own geometry checks
            log_nosync_off("the routed experts", (str(error),))
            del weights
            super().process_weights_after_loading(experts)
            return
        bound_weights = (
            nosync.transformed_weights() if settings.unified_hybrid else weights
        )
        bind_expert_weights(experts, bound_weights)
        expert_bytes = expert_weight_bytes(bound_weights)
        del weights, bound_weights
        warn_if_gin_traffic_class_unset(settings)
        nosync.warmup()
        self._nosync = nosync
        if settings.unified_hybrid:
            logger.info_once(
                "flashinfer_moe_ep_nosync: the routed experts run on FlashInfer's "
                "unified hybrid SM120 MegaMoE over %d EP ranks "
                "(cake cap=%d, return_codec=%r, transport_table=%r; "
                "nosync cap=%d, activation=%r; shared FP4 weights); "
                "each layer holds %.0f MiB in the kernel's layout.",
                self.moe.ep_size,
                nosync.capacity,
                settings.cake_return_codec,
                settings.resolved_cake_transport_table,
                nosync.nosync_capacity,
                settings.activation,
                expert_bytes / 2**20,
            )
        else:
            logger.info_once(
                "flashinfer_moe_ep_nosync: the routed experts run on FlashInfer's "
                "SM120 nosync MegaMoE over %d EP ranks (transport %r, activation %r) "
                "in calls of up to %d tokens per rank, larger batches in chunks; "
                "each layer holds its experts once, %.0f MiB in the kernel's layout.",
                self.moe.ep_size,
                settings.transport,
                settings.activation,
                nosync.capacity,
                expert_bytes / 2**20,
            )

    def get_fused_moe_quant_config(
        self, layer: RoutedExperts
    ) -> FusedMoEQuantConfig | None:
        # The nosync kernel quantizes its input itself: no modular kernel.
        if self._nosync is not None:
            return None
        return super().get_fused_moe_quant_config(layer)

    def apply(  # type: ignore[override]
        self,
        layer: RoutedExperts,
        x: torch.Tensor | QuantizedActivation,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: SharedExpertsInput | None,
        eplb_state: EplbLayerState | None = None,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        if self._nosync is not None:
            # No modular kernel: the rows arrive unquantized (no
            # `routed_input_quant_key`), and the runner runs the shared experts.
            assert isinstance(x, torch.Tensor)
            return self._nosync.apply(x, topk_weights, topk_ids)
        return super().apply(
            layer,
            x,  # type: ignore[arg-type]  # its modular kernel takes both
            topk_weights,
            topk_ids,
            shared_experts,
            shared_experts_input,
            eplb_state,
        )

    def _select_backend(
        self,
    ) -> tuple[Mxfp4MoeBackend, type[FusedMoEExperts] | None]:
        if self.moe.moe_backend == "auto":
            from vllm.utils.import_utils import has_humming

            if has_humming():
                from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
                    select_deepseek_v4_mxfp4_moe_backend,
                )

                probe_moe = copy.copy(self.moe)
                probe_moe.moe_backend = "humming"
                try:
                    return select_deepseek_v4_mxfp4_moe_backend(
                        probe_moe, activation_key=self.activation_key
                    )
                except ValueError:
                    pass
        return super()._select_backend()


class HummingModelOptNvFp4MoEMethod(ModelOptNvFp4FusedMoE):
    """The NVFP4 routed experts on SM12x: when Humming's indexed experts are
    selected, upgrade to `DeferringHummingExperts` so top-k finalize and
    shared-expert add fuse into the next mHC boundary's all-reduce.

    The class name MUST contain ``"ModelOpt"`` because
    ``RoutedExperts.weight_loader`` dispatches ModelOpt NVFP4 scale loading via
    ``"ModelOpt" in base_quant_method.__class__.__name__``."""

    def __init__(
        self,
        quant_config: ModelOptNvFp4Config,
        moe_config: FusedMoEConfig,
        scale_encoding: str | None = None,
    ) -> None:
        super().__init__(quant_config, moe_config, scale_encoding=scale_encoding)
        if self.experts_cls is HummingIndexedExperts:
            self.experts_cls = DeferringHummingExperts


class MarlinMxfp4MoEMethod(Mxfp4MoEMethod):
    """The MXFP4 routed experts on SM80 and SM90: with the Marlin backend, the
    per-rank intermediate size is padded to a multiple of 64 instead of 128.

    Marlin's MXFP4 path rounds the intermediate size up to 128, but Marlin
    needs only 64, its smallest N tile of GEMM1 and K tile of GEMM2 (as
    `marlin_moe_padded_intermediate` states). At TP8 the 2304-wide experts
    leave 288 columns per rank: 384 with 128, so a quarter of every expert's
    bytes are zeros, and 320 with 64. The padded weights are zero, so the
    products are unchanged; only FP32 summation orders change (GEMM2's K
    split, and how the GEMMs split their work across SMs).

    The backend is vLLM's choice: Marlin on SM80; on SM90, Humming with block
    FP8 activations unless `--moe-backend marlin` is given."""

    def __init__(self, moe: FusedMoEConfig, activation_key: QuantKey | None = None):
        super().__init__(moe, activation_key=activation_key)
        if (
            current_platform.is_device_capability(90)
            or current_platform.is_device_capability(80)
        ) and self.experts_cls is MarlinExperts:
            # SM90 fuses the TP all-reduce into the mHC boundaries and SM80
            # reduces at them with its own kernel; both can take the top-k
            # reduction too.
            self.experts_cls = DeferringMarlinExperts

    def maybe_roundup_sizes(
        self,
        hidden_size: int,
        intermediate_size_per_partition: int,
        act_dtype: torch.dtype,
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> tuple[int, int]:
        """The stock sizes, except the Marlin intermediate size (class
        docstring)."""
        hidden_size, rounded = super().maybe_roundup_sizes(
            hidden_size, intermediate_size_per_partition, act_dtype, moe_parallel_config
        )
        if self.mxfp4_backend == Mxfp4MoeBackend.MARLIN:
            rounded = round_up(intermediate_size_per_partition, 64)
        return hidden_size, rounded


def mxfp4_moe_method(moe: FusedMoEConfig) -> Mxfp4MoEMethod:
    """The method of the MXFP4 routed experts: `MarlinMxfp4MoEMethod`
    on A100 (SM80) and H100 (SM90), `HummingMxfp4MoEMethod` on SM12x, the
    stock method elsewhere, with the checkpoint's MXFP8 activation."""
    method_cls: type[Mxfp4MoEMethod] = Mxfp4MoEMethod
    if current_platform.is_device_capability(
        80
    ) or current_platform.is_device_capability(90):
        method_cls = MarlinMxfp4MoEMethod
    elif current_platform.is_device_capability_family(120):
        method_cls = HummingMxfp4MoEMethod
    if method_cls is not HummingMxfp4MoEMethod and nosync_settings() is not None:
        log_nosync_off("the routed experts", (capability_reason(device_capability()),))
    return method_cls(moe, activation_key=kMxfp8Dynamic)


def nvfp4_moe_method(
    quant_config: ModelOptNvFp4Config,
    moe: FusedMoEConfig,
) -> ModelOptNvFp4FusedMoE:
    """The method of the NVFP4 routed experts: `HummingModelOptNvFp4MoEMethod`
    on SM12x (upgrading `HummingIndexedExperts` to `DeferringHummingExperts`),
    the stock `ModelOptNvFp4FusedMoE` elsewhere."""
    if nosync_settings() is not None:
        log_nosync_off(
            "the NVFP4 routed experts", ("the nosync kernel takes MXFP4 weights",)
        )
    if current_platform.is_device_capability_family(120):
        return HummingModelOptNvFp4MoEMethod(quant_config=quant_config, moe_config=moe)
    return ModelOptNvFp4FusedMoE(quant_config=quant_config, moe_config=moe)
