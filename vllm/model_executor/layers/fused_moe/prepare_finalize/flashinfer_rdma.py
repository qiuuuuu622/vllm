# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import inspect
import math
from collections.abc import Callable
from typing import Any

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExperts,
    SharedExpertsInput,
    SharedExpertsOrder,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
)
from vllm.model_executor.layers.fused_moe.utils import (
    _resize_cache,
    masked_amax_scale,
    moe_kernel_quantize_input,
    normalize_batched_scales_shape,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import current_stream
from vllm.v1.worker.ubatching import (
    dbo_current_ubatch_id,
    dbo_enabled,
    dbo_maybe_run_recv_hook,
)
from vllm.v1.worker.workspace import current_workspace_manager

# RdmaMoeAlltoAll FP8 quantization uses 128-element blocks along hidden_dim.
RDMA_FP8_QUANT_BLOCK_SHAPE = [128, 128]
_PLANNED_REDUCTION = "bf16_local_partial_planned"
_NVFP4_LOCAL_PARTIAL_REDUCTION = "nvfp4_local_partial"


@triton.jit
def _split_wave_topk_ids_kernel(
    topk_ptr,
    g2p_ptr,
    wave0_ptr,
    wave1_ptr,
    numel,
    num_local_experts: tl.constexpr,
    half_local: tl.constexpr,
    HAS_G2P: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    raw_id = tl.load(topk_ptr + offs, mask=mask, other=-1).to(tl.int32)
    valid = raw_id >= 0
    if HAS_G2P:
        safe_id = tl.where(valid, raw_id, 0)
        phys_id = tl.load(g2p_ptr + safe_id, mask=mask & valid, other=-1).to(tl.int32)
        phys_id = tl.where(valid, phys_id, -1)
    else:
        phys_id = raw_id
    phys_valid = phys_id >= 0
    rank_id = phys_id // num_local_experts
    local_e = phys_id - rank_id * num_local_experts
    base = rank_id * half_local
    in_wave0 = phys_valid & (local_e < half_local)
    in_wave1 = phys_valid & (local_e >= half_local)
    w0 = tl.where(in_wave0, base + local_e, -1)
    w1 = tl.where(in_wave1, base + (local_e - half_local), -1)
    tl.store(wave0_ptr + offs, w0, mask=mask)
    tl.store(wave1_ptr + offs, w1, mask=mask)


def split_wave_topk_ids(
    topk_ids: torch.Tensor,
    num_local_experts: int,
    global_to_physical: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split global `topk_ids` into two disjoint wave-global int32 id tensors.

    Each EP rank's local experts `[0, E_local)` are partitioned into Wave 0
    `[0, E_local // 2)` and Wave 1 `[E_local // 2, E_local)`. Wave-global ids
    are remapped densely into `[0, E // 2)` per wave; entries belonging to the
    other wave or negative sentinel slots become `-1`.
    """
    if num_local_experts < 2 or num_local_experts % 2 != 0:
        raise ValueError(
            "2-wave expert partitioning requires even num_local_experts >= 2, "
            f"got {num_local_experts}."
        )
    half_local = num_local_experts // 2
    topk_i32 = topk_ids.to(torch.int32).contiguous()
    wave0 = torch.empty_like(topk_i32)
    wave1 = torch.empty_like(topk_i32)
    numel = topk_i32.numel()
    if numel == 0:
        return wave0, wave1

    if topk_i32.is_cuda:
        g2p = (
            global_to_physical.to(
                dtype=torch.int32, device=topk_i32.device
            ).contiguous()
            if global_to_physical is not None
            else topk_i32
        )
        block_size = 256
        grid = (triton.cdiv(numel, block_size),)
        _split_wave_topk_ids_kernel[grid](
            topk_i32,
            g2p,
            wave0,
            wave1,
            numel,
            num_local_experts=num_local_experts,
            half_local=half_local,
            HAS_G2P=global_to_physical is not None,
            BLOCK_SIZE=block_size,
        )
        return wave0, wave1

    if global_to_physical is not None:
        g2p_cpu = global_to_physical.to(dtype=torch.int32, device=topk_i32.device)
        safe_ids = topk_i32.clamp(min=0)
        phys_ids = torch.where(topk_i32 >= 0, g2p_cpu[safe_ids], topk_i32)
    else:
        phys_ids = topk_i32

    valid = phys_ids >= 0
    rank_id = torch.div(phys_ids, num_local_experts, rounding_mode="floor")
    local_e = phys_ids - rank_id * num_local_experts
    base = rank_id * half_local
    neg_one = torch.full_like(phys_ids, -1)
    wave0.copy_(torch.where(valid & (local_e < half_local), base + local_e, neg_one))
    wave1.copy_(
        torch.where(
            valid & (local_e >= half_local), base + (local_e - half_local), neg_one
        )
    )
    return wave0, wave1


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

    @staticmethod
    def supports_combine_accumulate() -> bool:
        """Whether installed FlashInfer `RdmaMoeAlltoAll.combine` accepts
        `accumulate=True` (required for the 2-wave expert pipeline)."""
        try:
            from flashinfer.comm import RdmaMoeAlltoAll
        except Exception:
            return False
        combine_fn = getattr(RdmaMoeAlltoAll, "combine", None)
        if combine_fn is None:
            return False
        try:
            params = inspect.signature(combine_fn).parameters
        except (TypeError, ValueError):
            return False
        return "accumulate" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )

    def __init__(
        self,
        buffers: Any | tuple[Any, Any],
        max_tokens_per_rank: int,
        num_dispatchers: int,
        nvfp4_global_scale: float = 256.0,
        global_to_physical: torch.Tensor | None = None,
        *,
        expert_pipeline: bool = False,
        pipeline_comm_stream: torch.cuda.Stream | None = None,
        pipeline_dispatch_out_cache: (
            dict[tuple[Any, ...], tuple[torch.Tensor, ...]] | None
        ) = None,
    ):
        super().__init__()

        if isinstance(buffers, tuple):
            assert len(buffers) == 2
            self.buffers = buffers
        else:
            if expert_pipeline:
                raise ValueError(
                    "expert_pipeline=True requires a 2-tuple of distinct "
                    "wave RdmaMoeAlltoAll buffers."
                )
            self.buffers = (buffers, buffers)

        self.max_tokens_per_rank = max_tokens_per_rank
        self.num_dispatchers_ = num_dispatchers
        self.nvfp4_global_scale = float(nvfp4_global_scale)
        self.handles: list[Any | None] = [None, None]
        self._combine_global_scale: torch.Tensor | None = None
        self._expert_pipeline = expert_pipeline
        self._pipeline_comm_stream = pipeline_comm_stream
        self._pipeline_dispatch_out_cache: dict[
            tuple[Any, ...], tuple[torch.Tensor, ...]
        ] = (
            pipeline_dispatch_out_cache
            if pipeline_dispatch_out_cache is not None
            else {}
        )
        self._dispatch_out_supported_cache: dict[type, bool] = {}
        self._ev_prep_done: torch.cuda.Event | None = None
        self._ev_d0_done: torch.cuda.Event | None = None
        self._ev_d1_done: torch.cuda.Event | None = None
        self._ev_moe0_done: torch.cuda.Event | None = None
        self._ev_moe1_done: torch.cuda.Event | None = None
        self._ev_c1_done: torch.cuda.Event | None = None
        if expert_pipeline and torch.cuda.is_available() and current_platform.is_cuda():
            if self._pipeline_comm_stream is None:
                self._pipeline_comm_stream = torch.cuda.Stream()
            self._ev_prep_done = torch.cuda.Event(enable_timing=False)
            self._ev_d0_done = torch.cuda.Event(enable_timing=False)
            self._ev_d1_done = torch.cuda.Event(enable_timing=False)
            self._ev_moe0_done = torch.cuda.Event(enable_timing=False)
            self._ev_moe1_done = torch.cuda.Event(enable_timing=False)
            self._ev_c1_done = torch.cuda.Event(enable_timing=False)
        self._maybe_preallocate_combine_global_scale()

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

    def supports_expert_pipeline(self) -> bool:
        return self._expert_pipeline

    def _maybe_preallocate_combine_global_scale(self) -> None:
        """Eagerly allocate the NVFP4 combine global_scale tensor outside CUDA
        Graph capture so it is never created inside a throwaway/capture pool."""
        buf0 = self.buffers[0]
        if getattr(buf0, "communication_dtype", None) != "nvfp4":
            return
        num_experts = getattr(buf0, "num_experts", None)
        num_ranks = getattr(buf0, "num_ranks", None)
        device = getattr(buf0, "device", None)
        if (
            not isinstance(num_experts, int)
            or not isinstance(num_ranks, int)
            or num_ranks <= 0
            or num_experts % num_ranks != 0
            or not isinstance(device, torch.device)
        ):
            return
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return
        local_experts = num_experts // num_ranks
        cap = self.num_dispatchers_ * self.max_tokens_per_rank
        self._combine_global_scale = torch.full(
            (local_experts, cap, 1),
            self.nvfp4_global_scale,
            dtype=torch.float32,
            device=device,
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

    def _get_wave_dispatch_out(
        self,
        buf: Any,
        *,
        local_experts: int,
        hidden_size: int,
        output_dtype: str,
        device: torch.device,
        raw_x: torch.Tensor | None = None,
        raw_scales: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...] | None:
        """Return persistent 5-tensor dispatch output buffers for a wave handle.

        Allocated on `compute_stream` and cached outside CUDA Graph capture
        (shared across all MoE layers via `FlashInferRdmaAll2AllManager`),
        avoiding per-layer `comm_stream` allocations and cross-stream
        `record_stream()` inside CUDA Graph pools.
        """
        if not self._supports_dispatch_out(buf):
            return None
        precision = getattr(buf, "dispatch_dtype", None)
        if not isinstance(precision, str):
            return None
        layout = getattr(buf, "dispatch_layout", None)
        raw = layout is not None and precision == "raw"
        hidden = int(getattr(buf, "hidden", hidden_size))
        cap = self.num_dispatchers_ * self.max_tokens_per_rank
        prefix = (local_experts, cap)

        if raw:
            if raw_x is None:
                return None
            dequantize = False
            data_shape = tuple(raw_x.shape[1:])
            dtype = raw_x.dtype
            if getattr(layout, "scale_bytes", 0):
                if raw_scales is None:
                    return None
                scale_shape = tuple(raw_scales.shape[1:])
                scale_dtype = raw_scales.dtype
            else:
                scale_shape = (0,)
                scale_dtype = torch.uint8
        elif precision in ("bf16", "fp8", "nvfp4"):
            dequantize = output_dtype == "bf16" and precision != "bf16"
            width = hidden // 2 if precision == "nvfp4" else hidden
            scale_width = {
                "bf16": 0,
                "fp8": hidden // 128,
                "nvfp4": hidden // 16,
            }[precision]
            dtype = torch.bfloat16 if precision == "bf16" else torch.uint8
            scale_dtype = torch.float32 if precision == "fp8" else torch.uint8
            data_shape = (width,)
            scale_shape = (scale_width,)
        else:
            return None

        shapes = (
            (*prefix, hidden) if dequantize else (*prefix, *data_shape),
            (*prefix, 0) if dequantize else (*prefix, *scale_shape),
            (local_experts,),
            prefix,
            (local_experts, self.num_dispatchers_),
        )
        dtypes = (
            torch.bfloat16 if dequantize else dtype,
            torch.uint8 if dequantize else scale_dtype,
            torch.int32,
            torch.int32,
            torch.int64,
        )
        key = (id(buf), shapes, dtypes, device)
        cached = self._pipeline_dispatch_out_cache.get(key)
        if cached is not None:
            return cached

        outputs = tuple(
            torch.empty(shape, dtype=dt, device=device)
            for shape, dt in zip(shapes, dtypes, strict=True)
        )
        if not (device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
            self._pipeline_dispatch_out_cache[key] = outputs
        return outputs

    def _allocate_pipeline_buffers(
        self,
        fused_experts: mk.FusedMoEExpertsModular,
        *,
        in_dtype: torch.dtype,
        device: torch.device,
        num_tokens: int,
        top_k: int,
        activation: MoEActivation,
        half_local_experts: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ws13_shape, ws2_shape, expert_out_shape = (
            fused_experts.workspace_shapes_for_expert_slice(
                num_tokens, top_k, activation, half_local_experts
            )
        )
        ws_dtype = fused_experts.workspace_dtype(in_dtype)
        # Wave 0 expert output stays live on comm_stream during Wave 1 MoE,
        # so expert_out_0 must be disjoint from workspace13, workspace2, and
        # expert_out_1. Wave 1 expert output is only written after Wave 1 GEMM1
        # finishes reading workspace13 and read by C1 after MoE_1 finishes, so
        # expert_out_1 can safely alias common_ws13.
        common_size = max(1, math.prod(ws13_shape), math.prod(expert_out_shape))
        if current_platform.is_cpu() or device.type == "cpu":
            common_ws13 = torch.empty((common_size,), dtype=ws_dtype, device=device)
            workspace2 = torch.empty(ws2_shape, dtype=ws_dtype, device=device)
            expert_out_0 = torch.empty(expert_out_shape, dtype=ws_dtype, device=device)
        else:
            common_ws13, workspace2, expert_out_0 = (
                current_workspace_manager().get_simultaneous(
                    ((common_size,), ws_dtype),
                    (ws2_shape, ws_dtype),
                    (expert_out_shape, ws_dtype),
                )
            )
        workspace13 = _resize_cache(common_ws13, ws13_shape)
        expert_out_1 = _resize_cache(common_ws13, expert_out_shape)
        return workspace13, workspace2, expert_out_0, expert_out_1

    def run_expert_pipeline(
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
    ) -> torch.Tensor:
        """Execute single-batch 2-wave expert-partitioned RDMA MoE pipeline.

        Schedule (strictly 1.0x weight reads, FULL CUDA Graph safe):
          S_comm:    [D0 (full)] -> [D1 (overlap)] -> [C0.send+recv] -> [C1 (acc=True)]
          S_compute: [shared]    -> [MoE_0 (0:H)]  -> [MoE_1 (H:2H)] -> wait(C1)
        """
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
        assert isinstance(
            fused_experts.finalize_weight_and_reduce_impl(),
            TopKWeightAndReduceDelegate,
        ), "Weight application and reduction happen in the RDMA combine kernel."

        half_local = local_num_experts // 2
        wave_global_experts = global_num_experts // 2
        buf0, buf1 = self.buffers[0], self.buffers[1]
        quant_config = fused_experts.quant_config
        defer_input_quant = fused_experts.expects_unquantized_inputs

        x_in = a1.contiguous()
        wave0_ids, wave1_ids = split_wave_topk_ids(
            topk_ids, local_num_experts, self.global_to_physical
        )
        weights_f32 = topk_weights.to(torch.float32).contiguous()

        wire_fp8_0 = self._use_wire_fp8_output(
            buf0.dispatch_dtype, quant_config, defer_input_quant
        )
        wire_fp8_1 = self._use_wire_fp8_output(
            buf1.dispatch_dtype, quant_config, defer_input_quant
        )
        output_dtype_0 = "wire" if wire_fp8_0 else "bf16"
        output_dtype_1 = "wire" if wire_fp8_1 else "bf16"
        planned_0 = buf0.combine_reduction == _PLANNED_REDUCTION
        planned_1 = buf1.combine_reduction == _PLANNED_REDUCTION

        use_cuda_streams = a1.is_cuda and self._pipeline_comm_stream is not None
        compute_stream = current_stream() if use_cuda_streams else None
        comm_stream = self._pipeline_comm_stream if use_cuda_streams else None

        # Pre-resolve wave dispatch outputs and NVFP4 combine scales on
        # compute_stream BEFORE forking comm_stream. All cross-stream tensors
        # are either persistent outside CUDA Graph capture or allocated on
        # compute_stream before _ev_prep_done and kept alive until after
        # compute_stream.wait_event(_ev_c1_done), so no record_stream() calls
        # or comm_stream output allocations occur inside CUDA Graph capture.
        wave_out_0 = self._get_wave_dispatch_out(
            buf0,
            local_experts=half_local,
            hidden_size=hidden_size,
            output_dtype=output_dtype_0,
            device=a1.device,
        )
        wave_out_1 = self._get_wave_dispatch_out(
            buf1,
            local_experts=half_local,
            hidden_size=hidden_size,
            output_dtype=output_dtype_1,
            device=a1.device,
        )
        combine_scale_shape = (
            half_local,
            self.num_dispatchers_ * self.max_tokens_per_rank,
            1,
        )
        global_scale_0 = (
            self._get_combine_global_scale_for_shape(combine_scale_shape, a1.device)
            if not planned_0 and buf0.communication_dtype == "nvfp4"
            else None
        )
        global_scale_1 = (
            self._get_combine_global_scale_for_shape(combine_scale_shape, a1.device)
            if not planned_1 and buf1.communication_dtype == "nvfp4"
            else None
        )

        if use_cuda_streams:
            assert compute_stream is not None
            assert comm_stream is not None
            assert self._ev_prep_done is not None
            assert self._ev_d0_done is not None
            assert self._ev_d1_done is not None
            assert self._ev_moe0_done is not None
            assert self._ev_moe1_done is not None
            assert self._ev_c1_done is not None
            self._ev_prep_done.record(compute_stream)

        def _dispatch_wave(
            buf: Any,
            wave_ids: torch.Tensor,
            output_dtype: str,
            planned: bool,
            wave_out: tuple[torch.Tensor, ...] | None,
        ) -> Any:
            dispatch_kwargs: dict[str, Any] = dict(
                input_dtype="bf16",
                output_dtype=output_dtype,
                nvfp4_global_scale=self.nvfp4_global_scale,
                topk_weights=weights_f32 if planned else None,
                return_recv_hook=False,
            )
            if wave_out is not None:
                dispatch_kwargs["out"] = wave_out
            return buf.dispatch(x_in, wave_ids, **dispatch_kwargs)

        def _combine_wave(
            buf: Any,
            expert_out: torch.Tensor,
            handle: Any,
            wave_ids: torch.Tensor,
            planned: bool,
            global_scale: torch.Tensor | None,
            *,
            accumulate: bool,
            return_recv_hook: bool,
        ) -> Any:
            expert_out_c = expert_out.contiguous()
            if planned:
                return buf.combine(
                    expert_out_c,
                    handle,
                    out=output,
                    return_recv_hook=return_recv_hook,
                    accumulate=accumulate,
                )
            return buf.combine(
                expert_out_c,
                handle,
                topk_idx=wave_ids,
                topk_weights=weights_f32,
                global_scale=global_scale,
                out=output,
                return_recv_hook=return_recv_hook,
                accumulate=accumulate,
            )

        # 1. Enqueue D0 (full SMs) and D1 (overlap SMs) back-to-back on comm_stream.
        if use_cuda_streams:
            assert comm_stream is not None
            assert self._ev_prep_done is not None
            assert self._ev_d0_done is not None
            assert self._ev_d1_done is not None
            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(self._ev_prep_done)
                d0 = _dispatch_wave(
                    buf0, wave0_ids, output_dtype_0, planned_0, wave_out_0
                )
                self._ev_d0_done.record(comm_stream)
                d1 = _dispatch_wave(
                    buf1, wave1_ids, output_dtype_1, planned_1, wave_out_1
                )
                self._ev_d1_done.record(comm_stream)
        else:
            d0 = _dispatch_wave(buf0, wave0_ids, output_dtype_0, planned_0, wave_out_0)
            d1 = _dispatch_wave(buf1, wave1_ids, output_dtype_1, planned_1, wave_out_1)

        # 2. Overlap shared_experts on compute_stream inside D0 before claiming
        #    shared workspaces.
        if shared_experts is not None:
            assert shared_experts_input is not None
            shared_experts(
                shared_experts_input,
                SharedExpertsOrder.MK_INTERNAL_OVERLAPPED,
            )

        workspace13, workspace2, expert_out_0, expert_out_1 = (
            self._allocate_pipeline_buffers(
                fused_experts,
                in_dtype=a1.dtype,
                device=a1.device,
                num_tokens=a1.size(0),
                top_k=topk_ids.size(1),
                activation=activation,
                half_local_experts=half_local,
            )
        )

        # 3. Wave 0 MoE compute on compute_stream (overlaps with D1 on comm_stream).
        if use_cuda_streams:
            assert compute_stream is not None
            assert self._ev_d0_done is not None
            compute_stream.wait_event(self._ev_d0_done)

        a1q_0, a1q_scale_0 = self._postprocess_recv(
            d0.data,
            d0.scales,
            d0.counts,
            quant_config,
            defer_input_quant,
            wire_fp8_0,
        )
        fused_experts.apply_expert_slice(
            output=expert_out_0,
            hidden_states=a1q_0,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=wave0_ids,
            activation=activation,
            global_num_experts=wave_global_experts,
            expert_map=expert_map,
            a1q_scale=a1q_scale_0,
            a2_scale=fused_experts.a2_scale,
            workspace13=workspace13,
            workspace2=workspace2,
            expert_tokens_meta=mk.ExpertTokensMetadata(
                expert_num_tokens=d0.counts,
                expert_num_tokens_cpu=None,
            ),
            apply_router_weight_on_input=False,
            expert_start=0,
            expert_end=half_local,
        )

        # 4. Launch Wave 0 combine on comm_stream (non-cooperative send + recv
        #    overlaps with Wave 1 MoE compute).
        if use_cuda_streams:
            assert compute_stream is not None
            assert comm_stream is not None
            assert self._ev_moe0_done is not None
            self._ev_moe0_done.record(compute_stream)
            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(self._ev_moe0_done)
                c0 = _combine_wave(
                    buf0,
                    expert_out_0,
                    d0.handle,
                    wave0_ids,
                    planned_0,
                    global_scale_0,
                    accumulate=False,
                    return_recv_hook=True,
                )
                if c0.recv_hook is not None:
                    c0.recv_hook()
        else:
            c0 = _combine_wave(
                buf0,
                expert_out_0,
                d0.handle,
                wave0_ids,
                planned_0,
                global_scale_0,
                accumulate=False,
                return_recv_hook=True,
            )
            if c0.recv_hook is not None:
                c0.recv_hook()

        # 5. Wave 1 MoE compute on compute_stream (overlaps with C0 on comm_stream).
        if use_cuda_streams:
            assert compute_stream is not None
            assert self._ev_d1_done is not None
            compute_stream.wait_event(self._ev_d1_done)

        a1q_1, a1q_scale_1 = self._postprocess_recv(
            d1.data,
            d1.scales,
            d1.counts,
            quant_config,
            defer_input_quant,
            wire_fp8_1,
        )
        fused_experts.apply_expert_slice(
            output=expert_out_1,
            hidden_states=a1q_1,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=wave1_ids,
            activation=activation,
            global_num_experts=wave_global_experts,
            expert_map=expert_map,
            a1q_scale=a1q_scale_1,
            a2_scale=fused_experts.a2_scale,
            workspace13=workspace13,
            workspace2=workspace2,
            expert_tokens_meta=mk.ExpertTokensMetadata(
                expert_num_tokens=d1.counts,
                expert_num_tokens_cpu=None,
            ),
            apply_router_weight_on_input=False,
            expert_start=half_local,
            expert_end=local_num_experts,
        )

        # 6. Wave 1 combine on comm_stream (full SMs, FP32 in-place accumulate
        #    onto Wave 0's output), then rejoin compute_stream.
        if use_cuda_streams:
            assert compute_stream is not None
            assert comm_stream is not None
            assert self._ev_moe1_done is not None
            assert self._ev_c1_done is not None
            self._ev_moe1_done.record(compute_stream)
            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(self._ev_moe1_done)
                _combine_wave(
                    buf1,
                    expert_out_1,
                    d1.handle,
                    wave1_ids,
                    planned_1,
                    global_scale_1,
                    accumulate=True,
                    return_recv_hook=False,
                )
                self._ev_c1_done.record(comm_stream)
            compute_stream.wait_event(self._ev_c1_done)
        else:
            _combine_wave(
                buf1,
                expert_out_1,
                d1.handle,
                wave1_ids,
                planned_1,
                global_scale_1,
                accumulate=True,
                return_recv_hook=False,
            )

        return output

    def prefers_multi_stream_shared_experts(self) -> bool:
        # FlashInfer GIN dispatch/combine phase=1 calls gin_finish_peer()
        # before returning, so MK_INTERNAL_OVERLAPPED runs shared_experts
        # serially after combine send RTT. Outside DBO, running shared_experts
        # on the aux stream overlaps it with router + quant + dispatch on the
        # idle SMs with 1.0x weight reads and full CUDA graph safety.
        return not dbo_enabled()

    def supports_sync_single_launch(self) -> bool:
        return True

    def supports_token_chunking(self) -> bool:
        return True

    def post_init_setup(self, fused_experts: mk.FusedMoEExperts) -> None:
        from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
            BatchedHummingGroupedExperts,
        )

        if not isinstance(fused_experts, BatchedHummingGroupedExperts):
            return
        buf = self._buffer(0)
        dispatch_dtype = getattr(buf, "dispatch_dtype", None)
        wire_mxfp8 = (
            getattr(buf, "dispatch_layout", None) is not None
            and dispatch_dtype == "raw"
        )
        wire_fp8 = (
            not wire_mxfp8
            and isinstance(dispatch_dtype, str)
            and self._use_wire_fp8_output(
                dispatch_dtype,
                fused_experts.quant_config,
                fused_experts.expects_unquantized_inputs,
            )
        )
        if wire_mxfp8 or wire_fp8:
            fused_experts.skip_w13_input_quant_workspace = True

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

    def _get_combine_global_scale_for_shape(
        self, expected_shape: tuple[int, int, int], device: torch.device
    ) -> torch.Tensor:
        if (
            self._combine_global_scale is not None
            and self._combine_global_scale.shape == expected_shape
            and self._combine_global_scale.device == device
        ):
            return self._combine_global_scale
        scale = torch.full(
            expected_shape,
            self.nvfp4_global_scale,
            dtype=torch.float32,
            device=device,
        )
        # Never retain a tensor allocated from a CUDA Graph capture / throwaway
        # pool on `self`; its backing storage may be freed after capture ends.
        if not (device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
            self._combine_global_scale = scale
        return scale

    def _get_combine_global_scale(
        self, fused_expert_output: torch.Tensor
    ) -> torch.Tensor:
        expected_shape = (
            fused_expert_output.shape[0],
            fused_expert_output.shape[1],
            1,
        )
        return self._get_combine_global_scale_for_shape(
            expected_shape, fused_expert_output.device
        )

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
        defer_input_quant: bool,
        do_async: bool,
    ) -> tuple[Callable | None, mk.ReceiverType]:
        if self._expert_pipeline:
            raise RuntimeError(
                "FlashInferRdmaPrepareAndFinalize(expert_pipeline=True) owns "
                "E/2 wave buffers and must execute via run_expert_pipeline(), "
                "not monolithic prepare()/finalize()."
            )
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
        do_recv_hook = dbo_enabled() or do_async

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

        result = buf.dispatch(
            x_in,
            dispatch_topk_ids,
            input_dtype="bf16",
            output_dtype=output_dtype,
            nvfp4_global_scale=self.nvfp4_global_scale,
            topk_weights=dispatch_weights,
            return_recv_hook=do_recv_hook,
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
    ) -> tuple[Callable, mk.ReceiverType]:
        recv_hook, receiver = self._prepare(
            a1,
            topk_weights,
            topk_ids,
            num_experts,
            expert_map,
            apply_router_weight_on_input,
            quant_config,
            defer_input_quant=defer_input_quant,
            do_async=True,
        )
        assert recv_hook is not None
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
        hook, receiver = self._prepare(
            a1,
            topk_weights,
            topk_ids,
            num_experts,
            expert_map,
            apply_router_weight_on_input,
            quant_config,
            defer_input_quant=defer_input_quant,
            do_async=False,
        )
        if hook is not None:
            hook()
        return receiver()

    @staticmethod
    def _needs_combine_global_scale(buf: Any) -> bool:
        return (
            buf.communication_dtype == "nvfp4"
            and getattr(buf, "combine_reduction", "fp32")
            != _NVFP4_LOCAL_PARTIAL_REDUCTION
        )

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
        if self._expert_pipeline:
            raise RuntimeError(
                "FlashInferRdmaPrepareAndFinalize(expert_pipeline=True) owns "
                "E/2 wave buffers and must execute via run_expert_pipeline(), "
                "not monolithic prepare()/finalize()."
            )
        assert isinstance(weight_and_reduce_impl, TopKWeightAndReduceDelegate), (
            "Weight application and reduction happen in the RDMA combine kernel."
        )

        a2a_idx = dbo_current_ubatch_id()
        buf = self._buffer(a2a_idx)
        handle = self.handles[a2a_idx]
        assert handle is not None
        do_recv_hook = dbo_enabled() or do_async

        dbo_maybe_run_recv_hook()
        expert_out = fused_expert_output.contiguous()

        if buf.combine_reduction == _PLANNED_REDUCTION:
            result = buf.combine(
                expert_out,
                handle,
                out=output,
                return_recv_hook=do_recv_hook,
            )
        else:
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
            result = buf.combine(
                expert_out,
                handle,
                topk_idx=combine_topk_ids,
                topk_weights=combine_topk_weights,
                global_scale=global_scale,
                out=output,
                return_recv_hook=do_recv_hook,
            )

        return result.recv_hook, lambda: None

    def finalize_async(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> tuple[Callable, Callable]:
        recv_hook, receiver = self._finalize(
            output,
            fused_expert_output,
            topk_weights,
            topk_ids,
            apply_router_weight_on_input,
            weight_and_reduce_impl,
            do_async=True,
        )
        assert recv_hook is not None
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
        self._finalize(
            output,
            fused_expert_output,
            topk_weights,
            topk_ids,
            apply_router_weight_on_input,
            weight_and_reduce_impl,
            do_async=False,
        )
