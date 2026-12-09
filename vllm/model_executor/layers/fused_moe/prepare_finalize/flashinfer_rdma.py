# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
from collections.abc import Callable
from typing import Any

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
)
from vllm.model_executor.layers.fused_moe.utils import (
    masked_amax_scale,
    moe_kernel_quantize_input,
    normalize_batched_scales_shape,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import current_stream
from vllm.v1.worker.ubatching import (
    _is_current_stream_capturing,
    dbo_current_ubatch_id,
    dbo_enabled,
    dbo_green_ctx_streams,
    dbo_maybe_run_recv_hook,
    dbo_switch_to_comm,
    dbo_switch_to_comm_sync,
    dbo_switch_to_compute,
    dbo_yield_and_switch_from_comm_to_compute,
)

# RdmaMoeAlltoAll FP8 quantization uses 128-element blocks along hidden_dim.
RDMA_FP8_QUANT_BLOCK_SHAPE = [128, 128]
_PLANNED_REDUCTION = "bf16_local_partial_planned"


def _record_current_stream(*tensors: Any) -> None:
    """Inform the caching allocator that the current CUDA stream uses tensors."""
    stream = current_stream()
    if not isinstance(stream, torch.cuda.Stream):
        return
    for tensor in tensors:
        if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
            tensor.record_stream(stream)


def _takes_fp8_block_input(quant_config: FusedMoEQuantConfig | None) -> bool:
    """Whether the experts quantize activations the way the FP8 wire does."""
    return (
        quant_config is not None
        and quant_config.quant_dtype == current_platform.fp8_dtype()
        and quant_config.block_shape == RDMA_FP8_QUANT_BLOCK_SHAPE
    )


class FlashInferRdmaPrepareAndFinalize(mk.FusedMoEPrepareAndFinalizeModular):
    """Prepare/Finalize using FlashInfer SM120 pure-RDMA MoE AlltoAll.

    Uses NCCL GIN/GDAKI (`flashinfer.comm.RdmaMoeAlltoAll`) in expert-major
    `BatchedExperts` format, supporting BF16, FP8, and NVFP4 wire codecs with
    optional BF16 decode on receive (allowing direct pairing with BF16-input
    batched experts such as `BatchedHummingGroupedExperts`).
    """

    SUPPORTED_HIDDEN_SIZES = (4096, 5120, 6144, 7168)

    @staticmethod
    def maybe_roundup_layer_hidden_size(hidden_size: int) -> int:
        for supported in FlashInferRdmaPrepareAndFinalize.SUPPORTED_HIDDEN_SIZES:
            if supported >= hidden_size:
                return supported
        raise ValueError(
            f"Hidden size {hidden_size} exceeds FlashInfer RDMA MoE AlltoAll "
            f"maximum supported hidden size "
            f"{FlashInferRdmaPrepareAndFinalize.SUPPORTED_HIDDEN_SIZES[-1]}."
        )

    @staticmethod
    def resolve_dispatch_dtype(
        requested: str, quant_config: FusedMoEQuantConfig | None
    ) -> str:
        """Dispatch wire codec; "auto" keeps the experts' input precision."""
        if requested != "auto":
            return requested
        return "fp8" if _takes_fp8_block_input(quant_config) else "bf16"

    @staticmethod
    def align_capacity(max_tokens_per_rank: int, world_size: int) -> int:
        """Round capacity up so `world_size * capacity` is divisible by 4."""
        align = 4 // math.gcd(world_size, 4)
        return round_up(max(max_tokens_per_rank, 1), align)

    def __init__(
        self,
        buffers: Any | tuple[Any, Any],
        max_tokens_per_rank: int,
        num_dispatchers: int,
        nvfp4_global_scale: float = 256.0,
        global_to_physical: torch.Tensor | None = None,
    ):
        super().__init__()

        if isinstance(buffers, tuple):
            assert len(buffers) == 2
            self.buffers = buffers
        else:
            self.buffers = (buffers, buffers)

        self.max_tokens_per_rank = max_tokens_per_rank
        self.num_dispatchers_ = num_dispatchers
        self.nvfp4_global_scale = float(nvfp4_global_scale)
        self.handles: list[Any | None] = [None, None]
        self._combine_global_scale: torch.Tensor | None = None

        topk_dtype = self.topk_indices_dtype()

        def _maybe_cast(tensor: torch.Tensor | None) -> torch.Tensor | None:
            if tensor is None or topk_dtype is None:
                return tensor
            return tensor.to(dtype=topk_dtype)

        self.global_to_physical = _maybe_cast(global_to_physical)

    def _buffer(self, a2a_idx: int) -> Any:
        return self.buffers[a2a_idx]

    def num_dispatchers(self) -> int:
        return self.num_dispatchers_

    def output_is_reduced(self) -> bool:
        return True

    @property
    def activation_format(self) -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.BatchedExperts

    def max_num_tokens_per_rank(self) -> int | None:
        return self.max_tokens_per_rank

    def topk_indices_dtype(self) -> torch.dtype | None:
        return torch.int32

    def supports_async(self) -> bool:
        return True

    @staticmethod
    def _use_dbo_comm_stream() -> bool:
        """Use hardware-isolated DBO comm_stream when Green Contexts are active."""
        return (
            dbo_enabled()
            and not _is_current_stream_capturing()
            and dbo_green_ctx_streams() is not None
        )

    def _map_global_to_physical_ids(self, topk_ids: torch.Tensor) -> torch.Tensor:
        if self.global_to_physical is None:
            return topk_ids
        # Preserve negative (-1) sentinel slots without indexing the last entry.
        safe_ids = topk_ids.clamp(min=0)
        mapped = self.global_to_physical[safe_ids]
        return torch.where(topk_ids >= 0, mapped, topk_ids)

    @staticmethod
    def _use_wire_fp8_output(
        dispatch_dtype: str,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool,
    ) -> bool:
        return (
            not defer_input_quant
            and dispatch_dtype == "fp8"
            and _takes_fp8_block_input(quant_config)
        )

    def _get_combine_global_scale(
        self, fused_expert_output: torch.Tensor
    ) -> torch.Tensor:
        expected_shape = (
            fused_expert_output.shape[0],
            fused_expert_output.shape[1],
            1,
        )
        if (
            self._combine_global_scale is None
            or self._combine_global_scale.shape != expected_shape
            or self._combine_global_scale.device != fused_expert_output.device
        ):
            self._combine_global_scale = torch.full(
                expected_shape,
                self.nvfp4_global_scale,
                dtype=torch.float32,
                device=fused_expert_output.device,
            )
        return self._combine_global_scale

    def _postprocess_recv(
        self,
        recv_x: torch.Tensor,
        recv_scales: torch.Tensor,
        expert_num_tokens: torch.Tensor,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool,
        wire_fp8: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if wire_fp8:
            fp8_dtype = current_platform.fp8_dtype()
            return recv_x.view(fp8_dtype), recv_scales

        if defer_input_quant or quant_config.quant_dtype is None:
            return recv_x, None

        q_dtype = quant_config.quant_dtype
        if q_dtype == "nvfp4":
            # Experts expecting NVFP4 with unquantized BF16 input quantize
            # internally when given unquantized activations.
            return recv_x, None

        num_experts, max_tokens, hidden_dim = recv_x.size()
        x_flat = recv_x.view(-1, hidden_dim)
        a1_scale = quant_config.a1_scale
        if quant_config.act_scale_is_tensor_wide(a1_scale):
            a1_scale = masked_amax_scale(
                x_flat,
                q_dtype,
                expert_num_tokens=expert_num_tokens,
                rows_per_expert=max_tokens,
            )
        x_q, x_scales = moe_kernel_quantize_input(
            x_flat,
            a1_scale,
            q_dtype,
            quant_config.per_act_token_quant,
            quant_config.block_shape,
        )
        x_q = x_q.view(num_experts, max_tokens, hidden_dim)
        if x_scales is not None:
            x_scales = normalize_batched_scales_shape(x_scales, num_experts)
        return x_q, x_scales

    def _prepare(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool = False,
    ) -> tuple[Callable | None, mk.ReceiverType]:
        if a1.dtype != torch.bfloat16:
            raise ValueError(
                "FlashInfer RDMA MoE AlltoAll requires bfloat16 activations, "
                f"got {a1.dtype}."
            )
        hidden_size = a1.size(1)
        if hidden_size not in self.SUPPORTED_HIDDEN_SIZES:
            raise ValueError(
                f"Hidden size {hidden_size} is not supported by FlashInfer "
                f"RDMA MoE AlltoAll (supported: {self.SUPPORTED_HIDDEN_SIZES})."
            )
        if a1.size(0) > self.max_tokens_per_rank:
            raise ValueError(
                f"Token count {a1.size(0)} exceeds FlashInfer RDMA AlltoAll "
                f"capacity {self.max_tokens_per_rank}."
            )

        a2a_idx = dbo_current_ubatch_id()
        buf = self._buffer(a2a_idx)

        if apply_router_weight_on_input:
            if topk_ids.size(1) != 1:
                raise NotImplementedError(
                    "apply_router_weight_on_input is only supported for topk=1"
                )
            a1 = a1 * topk_weights.to(a1.dtype)

        x_in = a1.contiguous()
        dispatch_topk_ids = (
            self._map_global_to_physical_ids(topk_ids).to(torch.int32).contiguous()
        )
        wire_fp8 = self._use_wire_fp8_output(
            buf.dispatch_dtype, quant_config, defer_input_quant
        )
        output_dtype = "wire" if wire_fp8 else "bf16"

        planned = buf.combine_reduction == _PLANNED_REDUCTION
        dispatch_weights = None
        if planned:
            w = (
                torch.ones_like(topk_weights)
                if apply_router_weight_on_input
                else topk_weights
            )
            dispatch_weights = w.to(torch.float32).contiguous()

        use_comm_stream = self._use_dbo_comm_stream()
        if use_comm_stream:
            dbo_switch_to_comm_sync()
            _record_current_stream(x_in, dispatch_topk_ids, dispatch_weights)
            result = buf.dispatch(
                x_in,
                dispatch_topk_ids,
                input_dtype="bf16",
                output_dtype=output_dtype,
                nvfp4_global_scale=self.nvfp4_global_scale,
                topk_weights=dispatch_weights,
                return_recv_hook=False,
            )
            self.handles[a2a_idx] = result.handle

            def _comm_stream_receiver() -> mk.PrepareResultType:
                dbo_yield_and_switch_from_comm_to_compute()
                _record_current_stream(result.data, result.scales, result.counts)
                expert_x, expert_x_scale = self._postprocess_recv(
                    result.data,
                    result.scales,
                    result.counts,
                    quant_config,
                    defer_input_quant,
                    wire_fp8,
                )
                expert_tokens_meta = mk.ExpertTokensMetadata(
                    expert_num_tokens=result.counts,
                    expert_num_tokens_cpu=None,
                )
                return expert_x, expert_x_scale, expert_tokens_meta, None, None

            return None, _comm_stream_receiver

        result = buf.dispatch(
            x_in,
            dispatch_topk_ids,
            input_dtype="bf16",
            output_dtype=output_dtype,
            nvfp4_global_scale=self.nvfp4_global_scale,
            topk_weights=dispatch_weights,
            return_recv_hook=True,
        )
        self.handles[a2a_idx] = result.handle

        def _receiver() -> mk.PrepareResultType:
            expert_x, expert_x_scale = self._postprocess_recv(
                result.data,
                result.scales,
                result.counts,
                quant_config,
                defer_input_quant,
                wire_fp8,
            )
            expert_tokens_meta = mk.ExpertTokensMetadata(
                expert_num_tokens=result.counts,
                expert_num_tokens_cpu=None,
            )
            return expert_x, expert_x_scale, expert_tokens_meta, None, None

        return result.recv_hook, _receiver

    def prepare_async(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool = False,
    ) -> tuple[Callable, mk.ReceiverType] | mk.ReceiverType:
        recv_hook, receiver = self._prepare(
            a1,
            topk_weights,
            topk_ids,
            num_experts,
            expert_map,
            apply_router_weight_on_input,
            quant_config,
            defer_input_quant=defer_input_quant,
        )
        if recv_hook is None:
            return receiver
        return recv_hook, receiver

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
    ) -> mk.PrepareResultType:
        recv_hook, receiver = self._prepare(
            a1,
            topk_weights,
            topk_ids,
            num_experts,
            expert_map,
            apply_router_weight_on_input,
            quant_config,
            defer_input_quant=defer_input_quant,
        )
        if recv_hook is not None:
            recv_hook()
        return receiver()

    def _finalize(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
        do_async: bool,
    ) -> tuple[Callable | None, Callable]:
        assert isinstance(weight_and_reduce_impl, TopKWeightAndReduceDelegate), (
            "Weight application and reduction happen in the RDMA combine kernel."
        )

        a2a_idx = dbo_current_ubatch_id()
        buf = self._buffer(a2a_idx)
        handle = self.handles[a2a_idx]
        assert handle is not None
        use_comm_stream = self._use_dbo_comm_stream()
        do_recv_hook = False if use_comm_stream else (dbo_enabled() or do_async)

        if not use_comm_stream:
            dbo_maybe_run_recv_hook()
        expert_out = fused_expert_output.contiguous()

        planned = buf.combine_reduction == _PLANNED_REDUCTION
        combine_topk_ids: torch.Tensor | None = None
        combine_topk_weights: torch.Tensor | None = None
        global_scale: torch.Tensor | None = None
        if not planned:
            combine_topk_ids = (
                self._map_global_to_physical_ids(topk_ids).to(torch.int32).contiguous()
            )
            combine_topk_weights = (
                torch.ones_like(topk_weights)
                if apply_router_weight_on_input
                else topk_weights
            )
            combine_topk_weights = combine_topk_weights.to(torch.float32).contiguous()
            global_scale = (
                self._get_combine_global_scale(expert_out)
                if buf.communication_dtype == "nvfp4"
                else None
            )

        if use_comm_stream:
            dbo_switch_to_comm_sync()
            _record_current_stream(
                expert_out,
                combine_topk_ids,
                combine_topk_weights,
                global_scale,
                output,
            )

        if planned:
            result = buf.combine(
                expert_out,
                handle,
                out=output,
                return_recv_hook=do_recv_hook,
            )
        else:
            result = buf.combine(
                expert_out,
                handle,
                topk_idx=combine_topk_ids,
                topk_weights=combine_topk_weights,
                global_scale=global_scale,
                out=output,
                return_recv_hook=do_recv_hook,
            )

        if use_comm_stream:
            # Switch back to compute_stream immediately so modular_kernel runs
            # shared_experts on compute SMs in parallel with RDMA combine.
            dbo_switch_to_compute()

            def _comm_stream_finalize_receiver() -> None:
                dbo_switch_to_comm()
                dbo_yield_and_switch_from_comm_to_compute()
                _record_current_stream(output)

            return None, _comm_stream_finalize_receiver

        return result.recv_hook, lambda: None

    def finalize_async(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> tuple[Callable, Callable] | Callable:
        recv_hook, receiver = self._finalize(
            output,
            fused_expert_output,
            topk_weights,
            topk_ids,
            apply_router_weight_on_input,
            weight_and_reduce_impl,
            do_async=True,
        )
        if recv_hook is None:
            return receiver
        return recv_hook, receiver

    def finalize(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> None:
        _, receiver = self._finalize(
            output,
            fused_expert_output,
            topk_weights,
            topk_ids,
            apply_router_weight_on_input,
            weight_and_reduce_impl,
            do_async=False,
        )
        receiver()
