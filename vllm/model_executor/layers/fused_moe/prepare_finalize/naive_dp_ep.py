# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch

import vllm.envs as envs
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.distributed import get_ep_group
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.moe_permute_unpermute import (
    moe_permute_unpermute_supported,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
    flush_pending_chunk_combine,
)
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExperts,
    SharedExpertsInput,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceContiguous,
    TopKWeightAndReduceDelegate,
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import (
    moe_kernel_quantize_input,
    restore_dispatched_scale_layout,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
    quantize_mxfp8_rows,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_ag_codec import (
    pack_bf16_to_nvfp4_ag,
    pack_mxfp8_to_nvfp4_ag,
    unpack_nvfp4_ag_to_humming_mxfp8,
)
from vllm.platforms import current_platform
from vllm.v1.worker.ubatching import (
    dbo_enabled,
    dbo_switch_to_comm_sync,
    dbo_yield_and_switch_from_comm_to_compute,
)

_HUMMING_MXFP8_GROUP_SIZE = 32
# Collective total-token floor for NVFP4 MoE AG compression (e.g. DP8 >= 64
# tokens/rank -> >= 2.6 MiB MXFP8 AG). Keeps low-M decode on exact zero-dequant
# MXFP8 over PCIe IPC oneshot with zero transcode launch overhead.
_NVFP4_MOE_AG_MIN_TOTAL_TOKENS = 512


def _should_use_nvfp4_moe_ag(
    a1: torch.Tensor,
    quant_config: FusedMoEQuantConfig | None,
    *,
    a1_scale: torch.Tensor | None,
    defer_input_quant: bool,
    lora_active: bool,
    total_tokens: int | None = None,
) -> bool:
    """Collective-deterministic gate for block-16 NVFP4 MoE AG wire compression.

    Engages only when ``VLLM_AG_PCIE_DMA_CODEC=fp4_ring`` is explicitly set,
    the MoE backend consumes dynamic group-32 Humming MXFP8 inputs, hidden width
    is 128-element aligned, and collective ``total_tokens`` (when known) meets
    ``_NVFP4_MOE_AG_MIN_TOTAL_TOKENS``.
    """
    if (
        envs.VLLM_AG_PCIE_DMA_CODEC.strip().lower() != "fp4_ring"
        or envs.VLLM_BATCH_INVARIANT
        or lora_active
        or a1.ndim != 2
        or a1.shape[-1] <= 0
        or a1.shape[-1] % (_HUMMING_MXFP8_GROUP_SIZE * 4) != 0
        or not _takes_humming_mxfp8_input(quant_config)
        or not bool(moe_permute_unpermute_supported())
    ):
        return False
    if total_tokens is not None and total_tokens < _NVFP4_MOE_AG_MIN_TOTAL_TOKENS:
        return False
    if a1_scale is not None:
        return (
            a1.dtype == torch.float8_e4m3fn
            and a1_scale.ndim == 2
            and a1_scale.shape[0] == a1.shape[0]
            and a1_scale.shape[1] * a1_scale.element_size()
            == a1.shape[-1] // _HUMMING_MXFP8_GROUP_SIZE
        )
    return defer_input_quant and a1.dtype == torch.bfloat16


def _get_collective_ag_total_tokens(
    num_local_tokens: int, *, is_sequence_parallel: bool
) -> int | None:
    """Query collective sum(sizes) across DP/EP ranks when AG/RS metadata exists."""
    try:
        ep_group = get_ep_group()
        ep_comm = getattr(ep_group, "device_communicator", None)
        a2a_mgr = getattr(ep_comm, "all2all_manager", None)
        get_sizes = getattr(a2a_mgr, "get_comm_group_and_sizes", None)
        if callable(get_sizes):
            _, sizes = get_sizes(
                num_local_tokens, is_sequence_parallel=is_sequence_parallel
            )
            return sum(int(s) for s in sizes)
    except Exception:
        return None
    return None


def _takes_humming_mxfp8_input(quant_config: FusedMoEQuantConfig | None) -> bool:
    """Whether Humming experts consume dynamic group-32 UE8M0 MXFP8 inputs."""
    if quant_config is None:
        return False
    w1_cfg = getattr(quant_config, "w1_humming_config", None)
    if w1_cfg is None:
        return False
    hadamard = getattr(quant_config, "w1_hadamard_block_size", 1)
    if hadamard is not None and hadamard > 1:
        return False
    if (
        getattr(quant_config, "w1_input_scale", None) is not None
        or getattr(quant_config, "w1_input_scale_2", None) is not None
    ):
        return False
    mode = getattr(w1_cfg, "input_quant_mode", None)
    if mode is None or not (
        getattr(mode, "should_quantize", False)
        and getattr(mode, "has_group_scale", False)
        and not getattr(mode, "has_secondary_scale", False)
    ):
        return False
    return (
        str(getattr(w1_cfg, "a_dtype", "")) == "float8e4m3"
        and str(getattr(w1_cfg, "as_dtype", "")) == "float8e8m0"
        and getattr(w1_cfg, "input_scale_group_size", 0) == _HUMMING_MXFP8_GROUP_SIZE
    )


def _can_prequant_humming_mxfp8(
    a1: torch.Tensor,
    quant_config: FusedMoEQuantConfig | None,
) -> bool:
    """Whether BF16 `a1` can be losslessly pre-quantized to Humming MXFP8 before
    the EP all-gather to halve dispatch wire bytes."""
    return (
        a1.is_cuda
        and a1.dtype == torch.bfloat16
        and a1.ndim == 2
        and a1.shape[-1] % (_HUMMING_MXFP8_GROUP_SIZE * 4) == 0
        and _takes_humming_mxfp8_input(quant_config)
        and bool(moe_permute_unpermute_supported())
    )


def _quantize_humming_mxfp8_packed(
    a1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[M, H]` BF16 tokens into Humming's MXFP8 layout:
    `float8_e4m3fn [M, H]` + packed `int32 [M, H // 128]` (4 UE8M0 bytes
    per int32, low byte first)."""
    src = a1 if a1.stride(1) == 1 else a1.contiguous()
    num_rows, hidden = src.shape
    packed_groups = hidden // (_HUMMING_MXFP8_GROUP_SIZE * 4)
    a1q = torch.empty((num_rows, hidden), dtype=torch.float8_e4m3fn, device=src.device)
    a1q_scale = torch.empty(
        (num_rows, packed_groups), dtype=torch.int32, device=src.device
    )
    if num_rows > 0:
        quantize_mxfp8_rows(src, a1q, a1q_scale.view(torch.uint8))
    return a1q, a1q_scale


@dataclass(slots=True)
class _PreparedLocalInputs:
    a1q: torch.Tensor
    scales: list[torch.Tensor] | None
    a1q_scale_orig: torch.Tensor | None
    raw_scale_passthrough: bool
    restore_scale_dtype: torch.dtype | None
    nvfp4_ag_hidden: int = 0


def _quantize_and_setup_dispatch(
    a1: torch.Tensor,
    quant_config: FusedMoEQuantConfig,
    defer_input_quant: bool = False,
) -> tuple[torch.Tensor, list[torch.Tensor] | None, torch.Tensor | None]:
    # Defer input quantization to the MoE kernel.
    if defer_input_quant:
        a1q = a1
        a1q_scale = None
    else:
        input_sf = (
            quant_config.a1_gscale
            if quant_config.use_nvfp4_w4a4
            else quant_config.a1_scale
        )

        # NOTE: swizzling pads the scales to multiple of 128
        # which makes the scales tensor different shape than
        # the hidden states, breaking the A2A kernel. So, we
        # delay the swizzling until after the A2A.
        a1q, a1q_scale = moe_kernel_quantize_input(
            a1,
            input_sf,
            quant_dtype=quant_config.quant_dtype,
            per_act_token_quant=quant_config.per_act_token_quant,
            block_shape=quant_config.block_shape,
            is_scale_swizzled=False,
            mx_alignment=quant_config.mx_alignment,
        )

    # Skip gathering scales if we have static quantization
    # (the scale is a scalar, replicated on all ranks) or
    # if quantization is deferred.
    skip_gather_scales = a1q_scale is None or a1q_scale.ndim == 0
    scales = None if skip_gather_scales else [a1q_scale]

    return a1q, scales, a1q_scale


def _unwrap_scale_and_prepare_for_moe(
    scales: list[torch.Tensor] | None,
    quant_config: FusedMoEQuantConfig,
) -> torch.Tensor:
    assert scales is not None and len(scales) == 1
    # Apply swizzling after a2a if the MoE kernel needs it.
    a1q_scale = restore_dispatched_scale_layout(
        scales[0], quant_config.quant_dtype, quant_config.is_scale_swizzled
    )
    assert a1q_scale is not None
    return a1q_scale


class MoEPrepareAndFinalizeNaiveDPEPModular(mk.FusedMoEPrepareAndFinalizeModular):
    """Naive Prepare/Finalize for Dp/Ep case for Modular Kernels.

    Uses Torch AR/RS or AR for dispatch/combine operations, applied
    to the topk weights and ids.
    """

    def __init__(
        self,
        is_sequence_parallel: bool = False,
        num_dispatchers: int = 1,
    ) -> None:
        super().__init__()
        self.is_sequence_parallel = is_sequence_parallel
        self._num_dispatchers = num_dispatchers
        # Set by FusedMoEWithLoRA.set_mapping() when LoRA is active. When
        # present, prepare() dispatches the per-token LoRA mapping alongside
        # hidden_states and writes the gathered result back to the context so
        # experts can use the per-rank-local mapping.
        self._lora_context = None
        self._agrs_pipeline_combine_shared = False
        self._agrs_pipeline_defer_last_combine = False
        self._agrs_events: tuple[list[Any], list[Any], list[Any], list[Any]] | None = (
            None
        )

    def post_init_setup(self, fused_experts: mk.FusedMoEExperts) -> None:
        if (
            envs.VLLM_AGRS_ASYNC_PIPELINE
            and current_platform.is_cuda()
            and torch.cuda.is_available()
            and not self.is_sequence_parallel
            and self._num_dispatchers > 1
            and self._agrs_events is None
        ):
            self._agrs_events = (
                [torch.cuda.Event(), torch.cuda.Event()],
                [torch.cuda.Event(), torch.cuda.Event()],
                [torch.cuda.Event(), torch.cuda.Event()],
                [torch.cuda.Event(), torch.cuda.Event()],
            )

    def _get_agrs_pipeline_events(
        self, *, event_factory: Callable[[], Any] | None = None
    ) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
        if event_factory is not None:
            return (
                [event_factory(), event_factory()],
                [event_factory(), event_factory()],
                [event_factory(), event_factory()],
                [event_factory(), event_factory()],
            )
        if self._agrs_events is None:
            self._agrs_events = (
                [torch.cuda.Event(), torch.cuda.Event()],
                [torch.cuda.Event(), torch.cuda.Event()],
                [torch.cuda.Event(), torch.cuda.Event()],
                [torch.cuda.Event(), torch.cuda.Event()],
            )
        return self._agrs_events

    def supports_agrs_pipeline(self) -> bool:
        return (
            envs.VLLM_AGRS_ASYNC_PIPELINE
            and current_platform.is_cuda()
            and self._num_dispatchers > 1
            and not self.is_sequence_parallel
            and self._lora_context is None
            and not dbo_enabled()
        )

    def run_agrs_pipeline(
        self,
        *,
        output: torch.Tensor,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        local_num_experts: int,
        expert_map: torch.Tensor | None,
        fused_experts: mk.FusedMoEExpertsModular,
        shared_experts: SharedExperts | None = None,
        shared_experts_input: SharedExpertsInput | None = None,
        combine_shared_output: bool | None = None,
        defer_last_combine: bool | None = None,
        a1_scale: torch.Tensor | None = None,
        in_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        from vllm.model_executor.layers.fused_moe.prepare_finalize.agrs_async_pipeline import (  # noqa: E501
            run_agrs_async_pipeline,
        )

        return run_agrs_async_pipeline(
            self,
            output=output,
            a1=a1,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=activation,
            global_num_experts=global_num_experts,
            local_num_experts=local_num_experts,
            expert_map=expert_map,
            fused_experts=fused_experts,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
            combine_shared_output=combine_shared_output,
            defer_last_combine=defer_last_combine,
            a1_scale=a1_scale,
            in_dtype=in_dtype,
        )

    def _will_prequant_humming_mxfp8(
        self, a1: torch.Tensor, quant_config: FusedMoEQuantConfig
    ) -> bool:
        return self._lora_context is None and _can_prequant_humming_mxfp8(
            a1, quant_config
        )

    def _prepare_local_inputs(
        self,
        a1: torch.Tensor,
        quant_config: FusedMoEQuantConfig,
        *,
        defer_input_quant: bool = False,
        a1_scale: torch.Tensor | None = None,
        total_tokens: int | None = None,
    ) -> _PreparedLocalInputs:
        raw_scale_passthrough = False
        restore_scale_dtype: torch.dtype | None = None
        nvfp4_ag_hidden = 0
        if _should_use_nvfp4_moe_ag(
            a1,
            quant_config,
            a1_scale=a1_scale,
            defer_input_quant=defer_input_quant,
            lora_active=self._lora_context is not None,
            total_tokens=total_tokens,
        ):
            if a1_scale is not None:
                a1q = pack_mxfp8_to_nvfp4_ag(a1, a1_scale)
            else:
                a1q = pack_bf16_to_nvfp4_ag(a1)
            scales = None
            a1q_scale_orig = None
            nvfp4_ag_hidden = int(a1.shape[-1])
        elif a1_scale is not None:
            a1q = a1
            if a1_scale.ndim == 0:
                scales = None
                a1q_scale_orig = a1_scale
            else:
                assert a1_scale.shape[0] == a1.shape[0], (
                    f"Pre-quantized a1_scale leading dim {a1_scale.shape[0]} "
                    f"!= a1 leading dim {a1.shape[0]}"
                )
                dispatch_scale = a1_scale
                if (
                    _takes_humming_mxfp8_input(quant_config)
                    and dispatch_scale.ndim == 2
                    and dispatch_scale.element_size() == 1
                    and dispatch_scale.shape[1] % 4 == 0
                ):
                    dispatch_scale = (
                        dispatch_scale.contiguous()
                        .view(torch.uint8)
                        .view(torch.int32)
                    )
                elif dispatch_scale.dtype == getattr(torch, "float8_e8m0fnu", None):
                    restore_scale_dtype = dispatch_scale.dtype
                    dispatch_scale = dispatch_scale.contiguous().view(torch.uint8)
                scales = [dispatch_scale]
                a1q_scale_orig = None
                raw_scale_passthrough = True
        elif (
            defer_input_quant
            and self._lora_context is None
            and _can_prequant_humming_mxfp8(a1, quant_config)
        ):
            a1q, a1q_scale_packed = _quantize_humming_mxfp8_packed(a1)
            scales = [a1q_scale_packed]
            a1q_scale_orig = None
            raw_scale_passthrough = True
        else:
            a1q, scales, a1q_scale_orig = _quantize_and_setup_dispatch(
                a1, quant_config, defer_input_quant
            )
        return _PreparedLocalInputs(
            a1q=a1q,
            scales=scales,
            a1q_scale_orig=a1q_scale_orig,
            raw_scale_passthrough=raw_scale_passthrough,
            restore_scale_dtype=restore_scale_dtype,
            nvfp4_ag_hidden=nvfp4_ag_hidden,
        )

    @staticmethod
    def _unwrap_gathered_inputs(
        gathered: list[torch.Tensor],
        prep: _PreparedLocalInputs,
        quant_config: FusedMoEQuantConfig,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        a1q = gathered[0]
        topk_weights = gathered[1]
        topk_ids = gathered[2]
        if prep.nvfp4_ag_hidden > 0:
            a1q, a1q_scale = unpack_nvfp4_ag_to_humming_mxfp8(
                a1q, prep.nvfp4_ag_hidden
            )
        elif prep.scales is None:
            a1q_scale = prep.a1q_scale_orig
        else:
            gathered_scales = gathered[3:]
            if prep.raw_scale_passthrough:
                assert len(gathered_scales) == 1
                a1q_scale = gathered_scales[0]
                if prep.restore_scale_dtype is not None:
                    a1q_scale = a1q_scale.view(prep.restore_scale_dtype)
            else:
                a1q_scale = _unwrap_scale_and_prepare_for_moe(
                    gathered_scales, quant_config
                )
        return a1q, a1q_scale, topk_weights, topk_ids

    def set_lora_context(self, ctx) -> None:
        self._lora_context = ctx

    @property
    def activation_format(self) -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    def max_num_tokens_per_rank(self) -> int | None:
        return None

    def topk_indices_dtype(self) -> torch.dtype | None:
        return None

    def num_dispatchers(self) -> int:
        return self._num_dispatchers

    def output_is_reduced(self) -> bool:
        return False

    def _allocate_combine_input(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor | None:
        return get_ep_group().allocate_combine_input(
            shape,
            dtype,
            device,
            is_sequence_parallel=self.is_sequence_parallel,
        )

    def allocate_fused_expert_output(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> torch.Tensor | None:
        if not isinstance(weight_and_reduce_impl, TopKWeightAndReduceNoOP):
            return None
        output = self._allocate_combine_input(shape, dtype, device)
        if output is None and dbo_enabled():
            # The combine reads the experts' output after this microbatch
            # yields, while the other microbatch's experts reuse the shared
            # workspace (one set under all-reduce-overlap): own the buffer.
            output = torch.empty(shape, dtype=dtype, device=device)
        return output

    def supports_prequantized_input(self) -> bool:
        return True

    def supports_dbo(self) -> bool:
        # prepare()/finalize() hand the collective to the comm stream
        # themselves (see _comm_region), so the synchronous path is DBO-safe.
        # supports_async() stays False: it also selects MK-internal
        # shared-expert overlap. Only validated on ROCm so far.
        return current_platform.is_rocm()

    @contextmanager
    def _comm_region(self) -> Generator[None]:
        """Scope the dispatch/combine collective runs in.

        Without DBO the collective runs on the calling stream. Under DBO it
        runs on the comm stream while the peer ubatch computes. Like the TP
        all-reduce hand-off it is launched before yielding: its outputs come
        from the comm stream's pool, and a block there may still be read by
        compute kernels the peer enqueued. The comm stream waits on a compute
        event recorded at launch, after every such read. Graph capture keeps
        every collective on the capture stream, so overlap is limited to eager
        steps (prefill).
        """
        if not dbo_enabled() or torch.cuda.is_current_stream_capturing():
            yield
            return
        dbo_switch_to_comm_sync()
        try:
            yield
        finally:
            dbo_yield_and_switch_from_comm_to_compute()

    def prepare(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool = False,
        a1_scale: torch.Tensor | None = None,
    ) -> mk.PrepareResultType:
        """Quantize and Dispatch Topk Weights and Topk Ids."""
        flush_pending_chunk_combine()
        if a1_scale is not None:
            assert not apply_router_weight_on_input, (
                "Cannot apply router weight on pre-quantized input"
            )
        elif apply_router_weight_on_input:
            topk = topk_ids.size(1)
            assert topk == 1, (
                "apply_router_weight_on_input is only implemented for topk=1"
            )
            a1 = a1 * topk_weights.to(a1.dtype)

        total_tokens = (
            _get_collective_ag_total_tokens(
                int(a1.shape[0]), is_sequence_parallel=self.is_sequence_parallel
            )
            if envs.VLLM_AG_PCIE_DMA_CODEC.strip().lower() == "fp4_ring"
            else None
        )
        prep = self._prepare_local_inputs(
            a1,
            quant_config,
            defer_input_quant=defer_input_quant,
            a1_scale=a1_scale,
            total_tokens=total_tokens,
        )
        a1q = prep.a1q
        scales = prep.scales
        a1q_scale_orig = prep.a1q_scale_orig
        raw_scale_passthrough = prep.raw_scale_passthrough
        restore_scale_dtype = prep.restore_scale_dtype

        # When LoRA is active, dispatch the per-token LoRA id along with
        # hidden_states so every rank receives the correct mapping for the
        # tokens it ends up processing. The punica_wrapper stores indices as
        # int64 but the moe_lora_align_block_size kernel expects int32, so
        # pull the pre-cast view from token_mapping_meta.
        lora_ctx = self._lora_context
        local_token_lora_mapping = None
        if lora_ctx is not None:
            local_token_lora_mapping = (
                lora_ctx.punica_wrapper.token_mapping_meta.token_lora_mapping[
                    : a1.shape[0]
                ]
            )

        extra_tensors: list[torch.Tensor] | None = None
        if scales is not None:
            extra_tensors = list(scales)
        if local_token_lora_mapping is not None:
            if extra_tensors is None:
                extra_tensors = []
            extra_tensors.append(local_token_lora_mapping)

        with self._comm_region():
            res = get_ep_group().dispatch(
                a1q,
                topk_weights,
                topk_ids,
                is_sequence_parallel=self.is_sequence_parallel,
                extra_tensors=extra_tensors,
            )

        if extra_tensors is None:
            assert len(res) == 3
            a1q, topk_weights, topk_ids = res
            if prep.nvfp4_ag_hidden > 0:
                a1q, a1q_scale = unpack_nvfp4_ag_to_humming_mxfp8(
                    a1q, prep.nvfp4_ag_hidden
                )
            else:
                a1q_scale = a1q_scale_orig
        else:
            assert len(res) == 4
            a1q, topk_weights, topk_ids, gathered_extras = res
            gathered_extras = list(gathered_extras)
            if local_token_lora_mapping is not None:
                dispatched_lora_mapping = gathered_extras.pop()
                assert lora_ctx is not None
                lora_ctx.local_token_lora_mapping = dispatched_lora_mapping
            if prep.nvfp4_ag_hidden > 0:
                a1q, a1q_scale = unpack_nvfp4_ag_to_humming_mxfp8(
                    a1q, prep.nvfp4_ag_hidden
                )
            elif scales is not None:
                if raw_scale_passthrough:
                    assert len(gathered_extras) == 1
                    a1q_scale = gathered_extras[0]
                    if restore_scale_dtype is not None:
                        a1q_scale = a1q_scale.view(restore_scale_dtype)
                else:
                    a1q_scale = _unwrap_scale_and_prepare_for_moe(
                        gathered_extras, quant_config
                    )
            else:
                a1q_scale = a1q_scale_orig

        return a1q, a1q_scale, None, topk_ids, topk_weights

    def finalize(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> None:
        flush_pending_chunk_combine()
        if isinstance(weight_and_reduce_impl, TopKWeightAndReduceDelegate):
            weight_and_reduce_impl = TopKWeightAndReduceContiguous()

        if isinstance(weight_and_reduce_impl, TopKWeightAndReduceNoOP):
            # allocate_fused_expert_output already selected the combine input.
            # Reuse it directly; the symmetric allocator may return a new view
            # object for the same high-water backing allocation.
            combine_input = fused_expert_output
        else:
            combine_input = self._allocate_combine_input(
                (topk_ids.shape[0], fused_expert_output.shape[-1]),
                fused_expert_output.dtype,
                fused_expert_output.device,
            )
        out = weight_and_reduce_impl.apply(
            output=combine_input,
            fused_expert_output=fused_expert_output,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            apply_router_weight_on_input=apply_router_weight_on_input,
        )

        with self._comm_region():
            get_ep_group().combine_into_output(
                out,
                output,
                is_sequence_parallel=self.is_sequence_parallel,
            )


class MoEPrepareAndFinalizeNaiveDPEPMonolithic(mk.FusedMoEPrepareAndFinalizeMonolithic):
    """Naive Prepare/Finalize for Dp/Ep case for Modular Kernels.

    Uses Torch AR/RS or AR for dispatch/combine operations, applied
    to the router logits (the MoE kernel runs the router internally).
    """

    def __init__(
        self,
        is_sequence_parallel: bool = False,
        num_dispatchers: int = 1,
    ) -> None:
        super().__init__()
        self.is_sequence_parallel = is_sequence_parallel
        self._num_dispatchers = num_dispatchers

    @property
    def activation_format(self) -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    def max_num_tokens_per_rank(self) -> int | None:
        return None

    def topk_indices_dtype(self) -> torch.dtype | None:
        return None

    def num_dispatchers(self) -> int:
        return self._num_dispatchers

    def output_is_reduced(self) -> bool:
        return False

    def prepare(
        self,
        a1: torch.Tensor,
        router_logits: torch.Tensor,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool = False,
        a1_scale: torch.Tensor | None = None,
    ) -> mk.PrepareMonolithicResultType:
        """Quantize and Dispatch Router Logits."""
        assert a1_scale is None, "naive DP/EP dispatch quantizes its own input"
        a1q, scales, a1q_scale_orig = _quantize_and_setup_dispatch(
            a1, quant_config, defer_input_quant
        )

        res = get_ep_group().dispatch_router_logits(
            a1q,
            router_logits,
            is_sequence_parallel=self.is_sequence_parallel,
            extra_tensors=scales,
        )

        if scales is None:
            assert len(res) == 2
            a1q, router_logits = res
            a1q_scale = a1q_scale_orig
        else:
            assert len(res) == 3
            a1q, router_logits, scales = res
            a1q_scale = _unwrap_scale_and_prepare_for_moe(scales, quant_config)

        return a1q, a1q_scale, router_logits

    def supports_precomputed_routing(self) -> bool:
        return True

    def prepare_routed(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """Quantize and dispatch topk weights and ids instead of logits."""
        a1q, scales, a1q_scale_orig = _quantize_and_setup_dispatch(
            a1, quant_config, defer_input_quant
        )
        res = get_ep_group().dispatch(
            a1q,
            topk_weights,
            topk_ids,
            is_sequence_parallel=self.is_sequence_parallel,
            extra_tensors=scales,
        )
        if scales is None:
            assert len(res) == 3
            a1q, topk_weights, topk_ids = res
            return a1q, a1q_scale_orig, topk_weights, topk_ids
        assert len(res) == 4
        a1q, topk_weights, topk_ids, gathered_scales = res
        a1q_scale = _unwrap_scale_and_prepare_for_moe(gathered_scales, quant_config)
        return a1q, a1q_scale, topk_weights, topk_ids

    def finalize(
        self,
        fused_expert_output: torch.Tensor,
    ) -> torch.Tensor:
        out = get_ep_group().combine(
            fused_expert_output, is_sequence_parallel=self.is_sequence_parallel
        )
        return out


def make_moe_prepare_and_finalize_naive_dp_ep(
    use_monolithic: bool,
    is_sequence_parallel: bool = False,
    num_dispatchers: int = 1,
) -> MoEPrepareAndFinalizeNaiveDPEPModular | MoEPrepareAndFinalizeNaiveDPEPMonolithic:
    return (
        MoEPrepareAndFinalizeNaiveDPEPMonolithic(
            is_sequence_parallel=is_sequence_parallel,
            num_dispatchers=num_dispatchers,
        )
        if use_monolithic
        else MoEPrepareAndFinalizeNaiveDPEPModular(
            is_sequence_parallel=is_sequence_parallel,
            num_dispatchers=num_dispatchers,
        )
    )
