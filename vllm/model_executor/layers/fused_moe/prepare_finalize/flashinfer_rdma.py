# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import inspect
import math
import weakref
from collections.abc import Callable
from typing import Any

import torch

import vllm.envs as envs
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.logger import init_logger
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
_NVFP4_LOCAL_PARTIAL_REDUCTION = "nvfp4_local_partial"

logger = init_logger(__name__)

# Fallback cache shared across layers holding the same RdmaMoeAlltoAll buffer
# when a caller does not pass FlashInferRdmaAll2AllManager.get_dispatch_out_cache().
# Weak keys automatically evict entries when the RDMA buffer is closed/GC'd.
_FALLBACK_DISPATCH_OUT_CACHE: weakref.WeakKeyDictionary[
    Any, dict[tuple[Any, ...], tuple[torch.Tensor, ...]]
] = weakref.WeakKeyDictionary()


def _record_current_stream(*tensors: Any) -> None:
    """Inform the caching allocator that the current CUDA stream uses tensors."""
    cuda_tensors = [t for t in tensors if isinstance(t, torch.Tensor) and t.is_cuda]
    if not cuda_tensors:
        return
    stream = current_stream()
    if not isinstance(stream, torch.cuda.Stream):
        return
    for tensor in cuda_tensors:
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
    def resolve_output_dtype(
        dispatch_dtype: str, quant_config: FusedMoEQuantConfig | None
    ) -> str:
        """Default dispatch output format for eager buffer pre-allocation."""
        if dispatch_dtype in ("raw", "mxfp8"):
            return "wire"
        return (
            "wire"
            if dispatch_dtype == "fp8" and _takes_fp8_block_input(quant_config)
            else "bf16"
        )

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
        *,
        dispatch_out_cache: (
            dict[tuple[Any, ...], tuple[torch.Tensor, ...]] | None
        ) = None,
        pipeline_dispatch_out_cache: (
            dict[tuple[Any, ...], tuple[torch.Tensor, ...]] | None
        ) = None,
        prealloc_output_dtype: str | None = None,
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
        self._shared_dispatch_out_cache: (
            dict[tuple[Any, ...], tuple[torch.Tensor, ...]] | None
        ) = (
            dispatch_out_cache
            if dispatch_out_cache is not None
            else pipeline_dispatch_out_cache
        )
        self._local_dispatch_out_cache: dict[
            tuple[Any, ...], tuple[torch.Tensor, ...]
        ] = {}
        self._dispatch_out_supported_cache: dict[type, bool] = {}

        topk_dtype = self.topk_indices_dtype()

        def _maybe_cast(tensor: torch.Tensor | None) -> torch.Tensor | None:
            if tensor is None or topk_dtype is None:
                return tensor
            return tensor.to(dtype=topk_dtype)

        self.global_to_physical = _maybe_cast(global_to_physical)
        self._maybe_preallocate_combine_global_scale()
        self._maybe_preallocate_dispatch_out(prealloc_output_dtype)

    @staticmethod
    def _needs_combine_global_scale(buf: Any) -> bool:
        """Whether ``buf.combine(...)`` requires an external NVFP4 global scale.

        ``nvfp4_local_partial`` computes dynamic per-row scales in registers,
        skipping external ``global_scale`` allocation and fill launches.
        """
        return (
            getattr(buf, "communication_dtype", None) == "nvfp4"
            and getattr(buf, "combine_reduction", None)
            != _NVFP4_LOCAL_PARTIAL_REDUCTION
        )

    def _resolve_buf_capacity(self, buf: Any) -> int:
        """Return ``buf``'s fixed (possibly chunk-capped) per-rank capacity."""
        buf_cap = getattr(buf, "num_max_dispatch_tokens_per_rank", None)
        if isinstance(buf_cap, int) and not isinstance(buf_cap, bool) and buf_cap > 0:
            return buf_cap
        return self.max_tokens_per_rank

    def _maybe_preallocate_combine_global_scale(self) -> None:
        """Eagerly allocate the NVFP4 combine ``global_scale`` outside CUDA
        Graph capture when required by the buffer's combine reduction mode."""
        buf0 = self.buffers[0]
        if not self._needs_combine_global_scale(buf0):
            return
        num_experts = getattr(buf0, "num_experts", None)
        num_ranks = getattr(buf0, "num_ranks", None)
        device = getattr(buf0, "device", None)
        if (
            not isinstance(num_experts, int)
            or isinstance(num_experts, bool)
            or not isinstance(num_ranks, int)
            or isinstance(num_ranks, bool)
            or num_experts <= 0
            or num_ranks <= 0
            or num_experts % num_ranks != 0
            or not isinstance(device, torch.device)
        ):
            return
        if device.type == "cuda" and _is_current_stream_capturing():
            return
        local_experts = num_experts // num_ranks
        cap = num_ranks * self._resolve_buf_capacity(buf0)
        self._combine_global_scale = torch.full(
            (local_experts, cap, 1),
            self.nvfp4_global_scale,
            dtype=torch.float32,
            device=device,
        )

    def _maybe_preallocate_dispatch_out(
        self, prealloc_output_dtype: str | None
    ) -> None:
        """Eagerly allocate persistent dispatch `out=` tuples for both DBO
        buffers during model loading (before `determine_available_memory()`)
        when `VLLM_DBO_GREEN_CTX=1`.

        Without eager pre-allocation, KV cache profiling can miss the second
        microbatch's ~1.4-2.8 GiB persistent dispatch buffer and leave
        insufficient free VRAM during `kernel_warmup` or the first DBO step.
        """
        if not envs.VLLM_DBO_GREEN_CTX:
            return
        if self.buffers[0] is self.buffers[1]:
            return
        total_bytes = 0
        allocated_buffers = 0
        for buf in self.buffers:
            buf_num_experts = getattr(buf, "num_experts", None)
            buf_hidden = getattr(buf, "hidden", None)
            buf_device = getattr(buf, "device", None)
            if (
                not isinstance(buf_num_experts, int)
                or isinstance(buf_num_experts, bool)
                or not isinstance(buf_hidden, int)
                or isinstance(buf_hidden, bool)
                or not isinstance(buf_device, torch.device)
            ):
                continue
            if buf_device.type == "cuda" and _is_current_stream_capturing():
                continue
            precision = getattr(buf, "dispatch_dtype", None)
            if precision == "raw":
                output_dtype = "wire"
            elif prealloc_output_dtype is not None:
                output_dtype = prealloc_output_dtype
            else:
                output_dtype = "wire" if precision == "fp8" else "bf16"
            outputs = self._get_dispatch_out(
                buf,
                num_experts=buf_num_experts,
                hidden_size=buf_hidden,
                output_dtype=output_dtype,
                device=buf_device,
            )
            if outputs is not None:
                allocated_buffers += 1
                total_bytes += sum(t.numel() * t.element_size() for t in outputs)
        if allocated_buffers > 0:
            logger.info_once(
                "Pre-allocated %d persistent FlashInfer RDMA DBO dispatch "
                "output buffer(s) (%.2f GiB total) before KV cache profiling.",
                allocated_buffers,
                total_bytes / (1024**3),
            )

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

    def _supports_dispatch_out(self, buf: Any) -> bool:
        buf_type = type(buf)
        cached = self._dispatch_out_supported_cache.get(buf_type)
        if cached is not None:
            return cached
        dispatch_fn = getattr(buf, "dispatch", None)
        if dispatch_fn is None:
            supported = False
        else:
            try:
                params = inspect.signature(dispatch_fn).parameters
                supported = "out" in params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
            except (TypeError, ValueError):
                supported = False
        self._dispatch_out_supported_cache[buf_type] = supported
        return supported

    def _resolve_dispatch_out_cache(
        self, buf: Any
    ) -> dict[tuple[Any, ...], tuple[torch.Tensor, ...]]:
        if self._shared_dispatch_out_cache is not None:
            return self._shared_dispatch_out_cache
        try:
            buf_cache = _FALLBACK_DISPATCH_OUT_CACHE.get(buf)
            if buf_cache is None:
                buf_cache = {}
                _FALLBACK_DISPATCH_OUT_CACHE[buf] = buf_cache
            return buf_cache
        except TypeError:
            # Non-weakrefable test doubles fall back to an instance-local cache.
            return self._local_dispatch_out_cache

    def _get_dispatch_out(
        self,
        buf: Any,
        *,
        num_experts: int,
        hidden_size: int,
        output_dtype: str,
        device: torch.device,
        raw_x: torch.Tensor | None = None,
        raw_scales: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...] | None:
        """Return persistent 5-tensor dispatch output buffers for `buf`.

        Allocated on `compute_stream` before switching to the Green Context
        `comm_stream` and shared across all MoE layers using the same RDMA
        buffer handle (`buf0` for ubatch 0, `buf1` for ubatch 1). Sized strictly
        from `buf`'s fixed (chunk-capped) per-rank capacity to avoid large
        allocations on `comm_stream`'s separate `CUDACachingAllocator` pool,
        preventing `expandable_segments` OOM and `cudaDeviceSynchronize()` /
        `empty_cache()` stalls under high `gpu_memory_utilization`.
        """
        if not self._supports_dispatch_out(buf):
            return None
        precision = getattr(buf, "dispatch_dtype", None)
        if not isinstance(precision, str):
            return None
        layout = getattr(buf, "dispatch_layout", None)
        is_raw = layout is not None and precision == "raw"

        buf_num_experts = getattr(buf, "num_experts", num_experts)
        num_ranks = getattr(buf, "num_ranks", self.num_dispatchers_)
        capacity = self._resolve_buf_capacity(buf)
        hidden = getattr(buf, "hidden", hidden_size)
        if (
            not isinstance(buf_num_experts, int)
            or isinstance(buf_num_experts, bool)
            or not isinstance(num_ranks, int)
            or isinstance(num_ranks, bool)
            or not isinstance(capacity, int)
            or isinstance(capacity, bool)
            or not isinstance(hidden, int)
            or isinstance(hidden, bool)
            or buf_num_experts <= 0
            or num_ranks <= 0
            or capacity <= 0
            or hidden <= 0
            or buf_num_experts % num_ranks != 0
        ):
            return None

        local_experts = buf_num_experts // num_ranks
        cap = num_ranks * capacity
        prefix = (local_experts, cap)
        data_shape: tuple[int, ...]
        scale_shape: tuple[int, ...]
        wire_dtype: torch.dtype
        wire_scale_dtype: torch.dtype

        if is_raw:
            data_bytes = getattr(layout, "data_bytes", None)
            scale_bytes = getattr(layout, "scale_bytes", 0)
            if (
                not isinstance(data_bytes, int)
                or isinstance(data_bytes, bool)
                or data_bytes <= 0
                or not isinstance(scale_bytes, int)
                or isinstance(scale_bytes, bool)
                or scale_bytes < 0
            ):
                return None
            dequantize = False
            if raw_x is not None:
                data_shape = tuple(raw_x.shape[1:])
                wire_dtype = raw_x.dtype
                if scale_bytes > 0:
                    if raw_scales is None:
                        return None
                    scale_shape = tuple(raw_scales.shape[1:])
                    wire_scale_dtype = raw_scales.dtype
                else:
                    scale_shape = (0,)
                    wire_scale_dtype = torch.uint8
            elif (
                data_bytes == hidden
                and scale_bytes == hidden // 32
                and hidden % 128 == 0
            ):
                # Canonical Humming MXFP8 opaque layout: float8_e4m3fn [*, H] +
                # packed int32 UE8M0 scales [*, H // 128].
                data_shape = (hidden,)
                wire_dtype = torch.float8_e4m3fn
                scale_shape = (hidden // 128,)
                wire_scale_dtype = torch.int32
            else:
                data_shape = (data_bytes,)
                wire_dtype = torch.uint8
                scale_shape = (scale_bytes,) if scale_bytes > 0 else (0,)
                wire_scale_dtype = torch.uint8
        elif layout is None and precision in ("bf16", "fp8", "nvfp4"):
            dequantize = output_dtype == "bf16" and precision != "bf16"
            width = hidden // 2 if precision == "nvfp4" else hidden
            scale_width = {
                "bf16": 0,
                "fp8": hidden // 128,
                "nvfp4": hidden // 16,
            }[precision]
            data_shape = (width,)
            scale_shape = (scale_width,)
            wire_dtype = torch.bfloat16 if precision == "bf16" else torch.uint8
            wire_scale_dtype = torch.float32 if precision == "fp8" else torch.uint8
        else:
            return None

        shapes = (
            (*prefix, hidden) if dequantize else (*prefix, *data_shape),
            (*prefix, 0) if dequantize else (*prefix, *scale_shape),
            (local_experts,),
            prefix,
            (local_experts, num_ranks),
        )
        dtypes = (
            torch.bfloat16 if dequantize else wire_dtype,
            torch.uint8 if dequantize else wire_scale_dtype,
            torch.int32,
            torch.int32,
            torch.int64,
        )
        buf_device = getattr(buf, "device", None)
        target_device = buf_device if isinstance(buf_device, torch.device) else device
        cache = self._resolve_dispatch_out_cache(buf)
        key = (id(buf), shapes, dtypes, target_device)
        cached = cache.get(key)
        if cached is not None:
            return cached

        outputs = tuple(
            torch.empty(shape, dtype=dt, device=target_device)
            for shape, dt in zip(shapes, dtypes, strict=True)
        )
        if not (target_device.type == "cuda" and _is_current_stream_capturing()):
            cache[key] = outputs
        return outputs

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
            self._combine_global_scale is not None
            and self._combine_global_scale.shape == expected_shape
            and self._combine_global_scale.device == fused_expert_output.device
        ):
            return self._combine_global_scale
        scale = torch.full(
            expected_shape,
            self.nvfp4_global_scale,
            dtype=torch.float32,
            device=fused_expert_output.device,
        )
        if not (
            fused_expert_output.device.type == "cuda" and _is_current_stream_capturing()
        ):
            self._combine_global_scale = scale
        return scale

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
            # Pre-allocate / reuse the 5-tensor dispatch output tuple on
            # compute_stream BEFORE switching to comm_stream so comm_stream's
            # separate CUDACachingAllocator pool performs zero output allocations.
            dispatch_out = self._get_dispatch_out(
                buf,
                num_experts=num_experts,
                hidden_size=hidden_size,
                output_dtype=output_dtype,
                device=a1.device,
            )
            dbo_switch_to_comm_sync()
            _record_current_stream(
                x_in,
                dispatch_topk_ids,
                dispatch_weights,
                *(dispatch_out if dispatch_out is not None else ()),
            )
            dispatch_kwargs: dict[str, Any] = dict(
                input_dtype="bf16",
                output_dtype=output_dtype,
                nvfp4_global_scale=self.nvfp4_global_scale,
                topk_weights=dispatch_weights,
                return_recv_hook=False,
            )
            if dispatch_out is not None:
                dispatch_kwargs["out"] = dispatch_out
            result = buf.dispatch(
                x_in,
                dispatch_topk_ids,
                **dispatch_kwargs,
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
                if self._needs_combine_global_scale(buf)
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
