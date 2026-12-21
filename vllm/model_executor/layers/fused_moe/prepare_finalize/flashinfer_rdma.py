# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import inspect
import math
import os
import threading
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

import vllm.envs as envs
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.forward_context import (
    get_forward_context,
    in_cudagraph_capture_or_warmup,
    in_piecewise_cudagraph,
    is_forward_context_available,
)
from vllm.logger import init_logger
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
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
    quantize_mxfp8_rows,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    _e2m1_inline,
    break_fp4_bytes,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import current_stream
from vllm.v1.worker.ubatching import (
    _is_current_stream_capturing,
    dbo_current_ubatch_id,
    dbo_enabled,
    dbo_green_ctx_streams,
    dbo_has_comm_stream,
    dbo_maybe_run_recv_hook,
    dbo_switch_to_comm,
    dbo_switch_to_comm_sync,
    dbo_switch_to_compute,
    dbo_yield_and_switch_from_comm_to_compute,
)
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)

# RdmaMoeAlltoAll FP8 quantization uses 128-element blocks along hidden_dim.
RDMA_FP8_QUANT_BLOCK_SIZE = 128
RDMA_FP8_QUANT_BLOCK_SHAPE = [RDMA_FP8_QUANT_BLOCK_SIZE, RDMA_FP8_QUANT_BLOCK_SIZE]
RDMA_MXFP8_GROUP_SIZE = 32
_NVFP4_GROUP_SIZE = 16
_DEQUANT_ROW_PROGRAMS = 16
_PLANNED_REDUCTION = "bf16_local_partial_planned"
_NVFP4_LOCAL_PARTIAL_REDUCTION = "nvfp4_local_partial"
_NVFP4_LOCAL_PARTIAL_PLANNED_REDUCTION = "nvfp4_local_partial_planned"
_PLANNED_REDUCTIONS = (
    _PLANNED_REDUCTION,
    _NVFP4_LOCAL_PARTIAL_PLANNED_REDUCTION,
)
_NVFP4_LOCAL_PARTIAL_REDUCTIONS = (
    _NVFP4_LOCAL_PARTIAL_REDUCTION,
    _NVFP4_LOCAL_PARTIAL_PLANNED_REDUCTION,
)
# Shared-expert prequantized MXFP8 threshold (matches SM12X_DECODE_GEMV.max_rows=24).
_SHARED_EXPERT_PREQUANT_MIN_ROWS = 24
_ADAPTIVE_CHUNK_ALIGNMENT = 128
# Maximum CTA grid size of FlashInfer PCIe IPC AG/RS (`ipc::kMaxBlocks = 64`).
# Overlapping cooperative RDMA comm with an intra-node TP collective requires
# `worst_case_rdma_ctas + _PCIE_IPC_MAX_BLOCKS <= device_num_sms` to guarantee
# simultaneous SM co-residency across all ranks (zero AB-BA deadlock).
_PCIE_IPC_MAX_BLOCKS = 64
_DEFAULT_1WAVE_SP_COMBINE_SMS = 64
_DEFAULT_1WAVE_SP_DISPATCH_SMS = 30


def resolve_1wave_shared_overlap_mode(raw: str | None = None) -> str:
    """Normalize ``VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE``.

    Returns one of ``"off"``, ``"combine"``, ``"split"``, ``"hook_split"``, or
    ``"hook_combine"``. Raises ``ValueError`` on unrecognized non-empty values
    so typos never silently degrade to no-op.
    """
    val = (
        envs.VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE
        if raw is None
        else str(raw)
    )
    norm = val.strip().lower()
    if norm in ("", "0", "off", "false", "no"):
        return "off"
    if norm in ("combine", "combine_only", "1"):
        return "combine"
    if norm in ("split", "split_sp", "2"):
        return "split"
    if norm in ("hook_split", "hook", "zero_sm_split"):
        return "hook_split"
    if norm in ("hook_combine", "hook_combine_only", "zero_sm_combine"):
        return "hook_combine"
    raise ValueError(
        "VLLM_FLASHINFER_RDMA_1WAVE_SHARED_OVERLAP_MODE must be one of "
        "'off', 'combine', 'split', 'hook_split', or 'hook_combine' (got "
        f"{val!r})."
    )


def _tensors_storage_disjoint(out_t: torch.Tensor, se_in: Any) -> bool:
    """Whether ``out_t`` and all tensor buffers inside ``se_in`` have disjoint
    underlying storages (prevents WAR/WAW races when running whole
    ``shared_experts`` concurrently with ``combine(..., out=out_t)``)."""

    def _storage_ptr(t: Any) -> int | None:
        if not isinstance(t, torch.Tensor):
            return None
        untyped = getattr(t, "untyped_storage", None)
        if callable(untyped):
            return int(untyped().data_ptr())
        return int(t.data_ptr())

    out_ptr = _storage_ptr(out_t)
    if out_ptr is None or out_ptr == 0:
        return True
    tensors = (
        (se_in.data, se_in.scale, se_in.scale2)
        if isinstance(se_in, QuantizedActivation)
        else (se_in,)
    )
    return all((ptr := _storage_ptr(t)) is None or ptr != out_ptr for t in tensors)


def plan_adaptive_rdma_chunks(
    max_tokens: int,
    chunk_cap: int,
    *,
    adaptive: bool,
    target_chunks: int = 3,
    min_split_tokens: int = 1536,
    min_chunk_tokens: int = 512,
    alignment: int = _ADAPTIVE_CHUNK_ALIGNMENT,
) -> tuple[int, int]:
    """Return DP-consistent ``(num_chunks, eff_chunk_cap)`` for RDMA chunk pipeline.

    When ``adaptive`` is False or ``max_tokens < min_split_tokens``, returns the
    legacy ``(cdiv(max_tokens, chunk_cap), chunk_cap)`` split. When enabled,
    balances the batch across at least ``target_chunks`` (respecting
    ``min_chunk_tokens`` and ``chunk_cap``) with 128-row-aligned
    ``eff_chunk_cap`` so 1-2 chunk and skewed-tail prefill batches overlap
    dispatch/combine cleanly while keeping ``ready_rows`` 128-aligned for
    SM12x fused MXFP8 mHC segments.
    """
    if chunk_cap <= 0:
        raise ValueError(f"chunk_cap must be positive, got {chunk_cap}")
    if max_tokens <= 0:
        return (1, chunk_cap)
    min_chunks = (max_tokens + chunk_cap - 1) // chunk_cap
    if not adaptive or max_tokens < max(1, min_split_tokens):
        return (max(1, min_chunks), chunk_cap)

    safe_align = max(1, alignment)
    safe_min_chunk = max(safe_align, min_chunk_tokens)
    safe_target = max(2, target_chunks)
    max_chunks_by_floor = max(min_chunks, max_tokens // safe_min_chunk)
    want_chunks = min(max(min_chunks, safe_target), max_chunks_by_floor)
    if want_chunks <= 1:
        return (1, chunk_cap)

    raw_size = (max_tokens + want_chunks - 1) // want_chunks
    aligned_size = ((raw_size + safe_align - 1) // safe_align) * safe_align
    eff_cap = min(aligned_size, chunk_cap)
    eff_chunks = (max_tokens + eff_cap - 1) // eff_cap
    return (max(1, eff_chunks), eff_cap)


def plan_rdma_chunk_sizes(
    max_tokens: int,
    chunk_cap: int,
    *,
    adaptive: bool = False,
    target_chunks: int = 3,
    min_split_tokens: int = 1536,
    min_chunk_tokens: int = 512,
    first_chunk_ratio: float = 0.0,
    first_chunk_max_tokens: int = 0,
    alignment: int = _ADAPTIVE_CHUNK_ALIGNMENT,
) -> tuple[int, ...]:
    """Return DP-consistent per-chunk token capacities for the RDMA pipeline.

    Pure function of ``max_tokens`` (DP-wide max) and ``chunk_cap`` (the RDMA
    buffer capacity ``max_tokens_per_rank``), guaranteeing DP lockstep across
    all ranks. When both ``first_chunk_ratio`` and ``first_chunk_max_tokens``
    are zero (default), reproduces the exact uniform split of
    ``plan_adaptive_rdma_chunks``. When either is enabled on a multi-chunk
    plan, shrinks chunk 0 (128-row aligned) to reduce unoverlapped ``D(0)``
    exposure while guaranteeing:
    - every chunk ``<= chunk_cap`` (never overflows RDMA / compact buffers),
    - every non-final chunk boundary (including ``ready_rows``) is aligned to
      ``alignment`` (128) whenever ``chunk_cap`` is aligned,
    - chunk 0 never drops below ``min_chunk_tokens`` or the capacity floor
      ``max_tokens - (num_chunks - 1) * chunk_cap``.
    """
    if math.isnan(first_chunk_ratio) or not (0.0 <= first_chunk_ratio < 1.0):
        raise ValueError(
            "first_chunk_ratio must be in [0.0, 1.0), got "
            f"{first_chunk_ratio!r}"
        )
    if first_chunk_max_tokens < 0:
        raise ValueError(
            "first_chunk_max_tokens must be >= 0, got "
            f"{first_chunk_max_tokens}"
        )

    num_chunks, eff_cap = plan_adaptive_rdma_chunks(
        max_tokens,
        chunk_cap,
        adaptive=adaptive,
        target_chunks=target_chunks,
        min_split_tokens=min_split_tokens,
        min_chunk_tokens=min_chunk_tokens,
        alignment=alignment,
    )
    if max_tokens <= 0:
        return (chunk_cap,)
    if num_chunks <= 1 or (first_chunk_ratio == 0.0 and first_chunk_max_tokens == 0):
        return tuple(
            min((c + 1) * eff_cap, max_tokens) - min(c * eff_cap, max_tokens)
            for c in range(num_chunks)
        )

    safe_align = max(1, alignment)
    safe_min_chunk = max(safe_align, min_chunk_tokens)
    rem_chunks = num_chunks - 1

    # Capacity-safe lower bound so the remaining (num_chunks - 1) chunks
    # never exceed the allocated RDMA buffer capacity `chunk_cap`.
    min_c0_for_cap = max(0, max_tokens - rem_chunks * chunk_cap)
    if min_c0_for_cap == 0:
        aligned_cap_floor = safe_align
    else:
        aligned_cap_floor = min(
            chunk_cap,
            ((min_c0_for_cap + safe_align - 1) // safe_align) * safe_align,
        )
    min_c0 = min(eff_cap, max(aligned_cap_floor, min(safe_min_chunk, eff_cap)))

    desired_c0 = eff_cap
    if first_chunk_ratio > 0.0:
        ratio_aligned = (int(eff_cap * first_chunk_ratio) // safe_align) * safe_align
        desired_c0 = min(desired_c0, ratio_aligned)
    if first_chunk_max_tokens > 0:
        cap_aligned = (first_chunk_max_tokens // safe_align) * safe_align
        desired_c0 = min(desired_c0, cap_aligned)
    c0 = max(min_c0, min(eff_cap, desired_c0))

    rem_tokens = max_tokens - c0
    if rem_tokens <= 0:
        return (max_tokens,)
    raw_rest = (rem_tokens + rem_chunks - 1) // rem_chunks
    rest_cap = min(
        chunk_cap,
        ((raw_rest + safe_align - 1) // safe_align) * safe_align,
    )
    sizes = [c0]
    while rem_tokens > 0:
        take = min(rest_cap, rem_tokens)
        sizes.append(take)
        rem_tokens -= take
    return tuple(sizes)


def _compute_chunk_global_tokens(
    rank_sizes: Sequence[int],
    num_chunks: int,
    chunk_cap: int,
    chunk_sizes: tuple[int, ...] | None = None,
) -> list[int]:
    """Compute exact global token counts across all EP/DP ranks for each chunk.

    Each rank `r` with `rank_sizes[r]` local tokens dispatches slice
    `[cap_off, cap_off + sz)` clamped to `rank_sizes[r]`, so chunk `c` carries
    `sum_r max(0, min(rank_sizes[r], cap_off + sz) - cap_off)` global tokens.
    """
    cap_sizes = chunk_sizes if chunk_sizes is not None else (chunk_cap,) * num_chunks
    totals: list[int] = []
    cap_off = 0
    for sz in cap_sizes:
        cap_end = cap_off + sz
        totals.append(
            sum(max(0, min(int(tok), cap_end) - cap_off) for tok in rank_sizes)
        )
        cap_off = cap_end
    return totals


def _resolve_chunk_pipeline_ranges(
    num_local_tokens: int,
    num_chunks: int,
    chunk_cap: int,
    max_tokens_per_rank: int,
    chunk_sizes: tuple[int, ...] | None = None,
) -> list[tuple[int, int]]:
    """Validate chunk capacities against RDMA buffer limits and slice local rows."""
    if chunk_cap <= 0 or chunk_cap > max_tokens_per_rank:
        raise ValueError(
            f"Invalid chunk_cap={chunk_cap} for FlashInfer RDMA capacity "
            f"{max_tokens_per_rank}."
        )
    if chunk_sizes is None:
        if num_local_tokens > num_chunks * chunk_cap:
            raise ValueError(
                f"Token count {num_local_tokens} exceeds "
                f"num_chunks * chunk_cap ({num_chunks} * {chunk_cap})."
            )
        return [
            (
                min(c * chunk_cap, num_local_tokens),
                min((c + 1) * chunk_cap, num_local_tokens),
            )
            for c in range(num_chunks)
        ]

    if len(chunk_sizes) != num_chunks:
        raise ValueError(
            f"chunk_sizes length ({len(chunk_sizes)}) must match "
            f"num_chunks ({num_chunks})."
        )
    for idx, sz in enumerate(chunk_sizes):
        if sz <= 0 or sz > max_tokens_per_rank:
            raise ValueError(
                f"Invalid chunk_sizes[{idx}]={sz} for FlashInfer RDMA capacity "
                f"{max_tokens_per_rank}."
            )
    total_cap = sum(chunk_sizes)
    if num_local_tokens > total_cap:
        raise ValueError(
            f"Token count {num_local_tokens} exceeds "
            f"sum(chunk_sizes) ({total_cap})."
        )
    ranges: list[tuple[int, int]] = []
    offset = 0
    for sz in chunk_sizes:
        start = min(offset, num_local_tokens)
        end = min(offset + sz, num_local_tokens)
        ranges.append((start, end))
        offset += sz
    return ranges


@dataclass(slots=True)
class PendingChunkCombine:
    """In-flight final-chunk RDMA combine whose completion is deferred to the
    next consumer (e.g. chunked SM12x prefill mHC / Kimi-K3 AttnRes) so rows
    ``[0:ready_rows]`` can start executing while ``C(last)`` finishes
    ``[ready_rows:]``.

    When ``delta2`` is set (``VLLM_KIMI_K3_ATTN_RES_FUSE_MOE_ADD=1``), the
    deferred tensor holds only the routed transform output and ``delta2``
    holds the matching ``shared_output`` to be fused into the next AttnRes
    kernel (or materialized via ``done_event.wait()`` on any non-fused path).
    """

    tensor_data_ptr: int
    ready_rows: int
    done_event: Any
    keepalive: tuple[Any, ...]
    delta2: torch.Tensor | None = None


def _wait_join_events(events: tuple[Any, ...]) -> None:
    """Wait for each stream event in ``events`` on the current stream."""
    if not events:
        return
    cs: Any = None
    for ev in events:
        if ev is None:
            continue
        if isinstance(ev, torch.cuda.Event):
            if torch.cuda.is_available():
                if cs is None:
                    cs = current_stream()
                cs.wait_event(ev)
        else:
            wait_fn = getattr(ev, "wait", None)
            if callable(wait_fn):
                wait_fn()
            else:
                if cs is None:
                    cs = current_stream()
                wait_ev_fn = getattr(cs, "wait_event", None)
                if callable(wait_ev_fn):
                    wait_ev_fn(ev)


class _EventsOnlyJoin:
    """Idempotent join handle that waits only on stream events (no add)."""

    __slots__ = ("events", "_done")

    def __init__(self, events: tuple[Any, ...]) -> None:
        self.events = events
        self._done = False

    def wait(self) -> None:
        if self._done:
            return
        self._done = True
        _wait_join_events(self.events)


class _WaveCombineDeferredJoin:
    """Deferred event wait + FP32-accumulated BF16 wave/shared-expert add.

    Supports both the fallback standalone Triton add (`wait()`) and fused
    consumption (`wait_events_and_take_extras()`) by downstream SM120 CuTe DSL
    mHC kernels (`VLLM_DSV41_FUSE_WAVE_COMBINE_MHC=1`), avoiding the
    intermediate `[M, hidden]` BF16 write-then-re-read round-trip.
    """

    __slots__ = ("events", "out", "extras", "_done")

    def __init__(
        self,
        events: tuple[Any, ...],
        out: torch.Tensor,
        extras: tuple[torch.Tensor, ...],
    ) -> None:
        self.events = events
        self.out = out
        self.extras = extras
        self._done = False

    def wait(self) -> None:
        if self._done:
            return
        self._done = True
        _wait_join_events(self.events)
        _add_wave_combine_outputs(self.out, self.extras)

    def wait_events_and_take_extras(
        self,
        tensor: torch.Tensor,
        *,
        max_extras: int = 2,
    ) -> tuple[torch.Tensor, ...] | None:
        if self._done or not self.extras or len(self.extras) > max_extras:
            return None
        if (
            tensor.numel() == 0
            or self.out.data_ptr() != tensor.data_ptr()
            or self.out.shape != tensor.shape
            or self.out.dtype != torch.bfloat16
            or not self.out.is_contiguous()
            or not all(
                t.shape == tensor.shape
                and t.dtype == torch.bfloat16
                and t.device == tensor.device
                and t.is_contiguous()
                for t in self.extras
            )
        ):
            return None
        self._done = True
        _wait_join_events(self.events)
        return self.extras


class _SplitWaveCombineDeferredJoin:
    """Deferred split-overlap (`ready_rows > 0`) event wait + whole-tensor
    extra add for SM120 prefill mHC fusion (`VLLM_DSV41_FUSE_AGRS_SHARED_MHC`).

    Invariants at registration time:
    - `out[:ready_rows]` and all `extras` (`[M, hidden]` full tensors) are
      already ready on `current_stream()`.
    - `out[ready_rows:]` becomes ready once `tail_events` complete.

    Non-mHC fallback (`wait()`) waits `tail_events` and adds `extras` across
    the entire `out` buffer. Fused prefill mHC (`take_split_extras()`) claims
    `extras` immediately for head rows `[0:ready_rows]` and receives an
    event-only join for `tail_events` before fusing tail rows `[ready_rows:]`.
    """

    __slots__ = ("tail_events", "out", "extras", "_done")

    def __init__(
        self,
        tail_events: tuple[Any, ...],
        out: torch.Tensor,
        extras: tuple[torch.Tensor, ...],
    ) -> None:
        self.tail_events = tail_events
        self.out = out
        self.extras = extras
        self._done = False

    def wait(self) -> None:
        if self._done:
            return
        self._done = True
        _wait_join_events(self.tail_events)
        _add_wave_combine_outputs(self.out, self.extras)

    def take_split_extras(
        self,
        tensor: torch.Tensor,
        *,
        max_extras: int = 2,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[Any, ...]] | None:
        if self._done or not self.extras or len(self.extras) > max_extras:
            return None
        if (
            tensor.numel() == 0
            or self.out.data_ptr() != tensor.data_ptr()
            or self.out.shape != tensor.shape
            or self.out.dtype != torch.bfloat16
            or not self.out.is_contiguous()
            or not all(
                t.shape == tensor.shape
                and t.dtype == torch.bfloat16
                and t.device == tensor.device
                and t.is_contiguous()
                for t in self.extras
            )
        ):
            return None
        self._done = True
        return self.extras, self.tail_events


_PENDING_CHUNK_COMBINE = threading.local()
_PENDING_ENGRAM_MOE_SMS_RESERVE = threading.local()
_PENDING_POST_MOE1_OVERLAP = threading.local()


def register_pending_engram_moe_sms_reserve(ctas: int) -> None:
    """Reserve `ctas` compute SMs from the next expert-pipeline MoE launch
    while an async Engram host prefetch shares the compute Green Context."""
    _PENDING_ENGRAM_MOE_SMS_RESERVE.ctas = max(0, int(ctas))


def pop_pending_engram_moe_sms_reserve() -> int:
    """Pop and return any pending compute-SM reservation for Engram prefetch."""
    ctas = int(getattr(_PENDING_ENGRAM_MOE_SMS_RESERVE, "ctas", 0))
    if ctas:
        _PENDING_ENGRAM_MOE_SMS_RESERVE.ctas = 0
    return ctas


def register_pending_post_moe1_overlap(cb: Callable[[], None]) -> None:
    """Register a compute-stream callback to run concurrently with solo `C1`
    in the next `run_expert_pipeline` call (e.g., next-layer `Engram.wkv`)."""
    _PENDING_POST_MOE1_OVERLAP.pending = cb


def pop_pending_post_moe1_overlap() -> Callable[[], None] | None:
    """Pop and return any pending post-MoE1 `C1`-overlap callback."""
    cb: Callable[[], None] | None = getattr(
        _PENDING_POST_MOE1_OVERLAP, "pending", None
    )
    if cb is not None:
        _PENDING_POST_MOE1_OVERLAP.pending = None
    return cb
_PENDING_MHC_COEFFICIENTS = threading.local()


def register_pending_mhc_coefficients(cb: Callable[[Any], None]) -> None:
    """Register a deferred Attn->FFN mHC coefficients launcher on this thread."""
    prev: Callable[[Any], None] | None = getattr(
        _PENDING_MHC_COEFFICIENTS, "pending", None
    )
    if prev is not None:
        _PENDING_MHC_COEFFICIENTS.pending = None
        prev(None)
    _PENDING_MHC_COEFFICIENTS.pending = cb


def pop_pending_mhc_coefficients() -> Callable[[Any], None] | None:
    """Pop and return any deferred Attn->FFN mHC coefficients launcher."""
    cb: Callable[[Any], None] | None = getattr(
        _PENDING_MHC_COEFFICIENTS, "pending", None
    )
    if cb is not None:
        _PENDING_MHC_COEFFICIENTS.pending = None
    return cb


def has_pending_chunk_combine() -> bool:
    """Whether a deferred final-chunk RDMA combine is pending on this thread."""
    return getattr(_PENDING_CHUNK_COMBINE, "pending", None) is not None


def wait_pending_chunk_combine(pending: PendingChunkCombine) -> None:
    """Order the current stream after ``pending.done_event``."""
    event = pending.done_event
    if event is None:
        return
    if isinstance(event, torch.cuda.Event):
        if torch.cuda.is_available():
            current_stream().wait_event(event)
        return
    wait_fn = getattr(event, "wait", None)
    if callable(wait_fn):
        wait_fn()


def flush_pending_chunk_combine() -> None:
    """Wait for and clear any deferred final-chunk RDMA combine on this thread."""
    pending: PendingChunkCombine | None = getattr(
        _PENDING_CHUNK_COMBINE, "pending", None
    )
    if pending is None:
        return
    _PENDING_CHUNK_COMBINE.pending = None
    wait_pending_chunk_combine(pending)


def abort_pending_chunk_combine() -> None:
    """Exception-path cleanup: clear any pending combine on this thread and
    order the stream after its underlying RDMA event without launching
    deferred tail compute that could fail or mask the original exception."""
    pending: PendingChunkCombine | None = getattr(
        _PENDING_CHUNK_COMBINE, "pending", None
    )
    if pending is None:
        return
    _PENDING_CHUNK_COMBINE.pending = None
    event = pending.done_event
    abort_fn = getattr(event, "abort_wait", None)
    if callable(abort_fn):
        abort_fn()
    else:
        wait_pending_chunk_combine(pending)


def register_pending_chunk_combine(pending: PendingChunkCombine) -> None:
    """Register a deferred final-chunk RDMA combine on this thread."""
    flush_pending_chunk_combine()
    _PENDING_CHUNK_COMBINE.pending = pending


def pop_pending_chunk_combine(tensor: torch.Tensor) -> PendingChunkCombine | None:
    """Claim the pending final-chunk combine if it targets ``tensor``.

    If a different tensor is pending, flush it immediately so no stream work
    can remain unobserved across unrelated ops. Pointer inspection runs before
    clearing TLS so an exception during ``data_ptr()`` never orphans pending
    RDMA ownership.
    """
    pending: PendingChunkCombine | None = getattr(
        _PENDING_CHUNK_COMBINE, "pending", None
    )
    if pending is None:
        return None
    try:
        matches = tensor.data_ptr() == pending.tensor_data_ptr
    except BaseException:
        abort_pending_chunk_combine()
        raise
    _PENDING_CHUNK_COMBINE.pending = None
    if matches:
        return pending
    wait_pending_chunk_combine(pending)
    return None


def claim_pending_wave_combine(
    tensor: torch.Tensor,
    *,
    max_extras: int = 2,
) -> tuple[tuple[torch.Tensor, ...], tuple[Any, ...]] | None:
    """Claim a pending whole-tensor wave/shared-expert combine for fused
    consumption by a downstream mHC kernel (`VLLM_DSV41_FUSE_WAVE_COMBINE_MHC`).

    If eligible, waits on all pending combine/shared-expert stream events on
    `current_stream()`, clears the pending slot, and returns
    `(extras, keepalive)`. Otherwise leaves the pending slot untouched and
    returns `None` so the caller can fall back to `flush_pending_chunk_combine()`
    or `pop_pending_chunk_combine()`.
    """
    if not envs.VLLM_DSV41_FUSE_WAVE_COMBINE_MHC:
        return None
    pending: PendingChunkCombine | None = getattr(
        _PENDING_CHUNK_COMBINE, "pending", None
    )
    if (
        pending is None
        or pending.ready_rows != 0
        or pending.tensor_data_ptr != tensor.data_ptr()
        or not isinstance(pending.done_event, _WaveCombineDeferredJoin)
    ):
        return None
    extras = pending.done_event.wait_events_and_take_extras(
        tensor, max_extras=max_extras
    )
    if extras is None:
        return None
    _PENDING_CHUNK_COMBINE.pending = None
    return extras, pending.keepalive


def claim_pending_split_wave_combine(
    tensor: torch.Tensor,
    *,
    max_extras: int = 2,
) -> tuple[tuple[torch.Tensor, ...], PendingChunkCombine, tuple[Any, ...]] | None:
    """Claim a pending split-overlap (`ready_rows > 0`) whole-tensor extra add
    for fused prefill mHC consumption (`VLLM_DSV41_FUSE_AGRS_SHARED_MHC`).

    Returns `(extras, tail_pending, keepalive)` where `tail_pending` carries an
    event-only join for rows `[ready_rows:]` and no standalone add, or `None`
    leaving the pending slot untouched if ineligible.
    """
    if not envs.VLLM_DSV41_FUSE_WAVE_COMBINE_MHC:
        return None
    pending: PendingChunkCombine | None = getattr(
        _PENDING_CHUNK_COMBINE, "pending", None
    )
    if (
        pending is None
        or pending.ready_rows <= 0
        or pending.tensor_data_ptr != tensor.data_ptr()
        or not isinstance(pending.done_event, _SplitWaveCombineDeferredJoin)
    ):
        return None
    taken = pending.done_event.take_split_extras(tensor, max_extras=max_extras)
    if taken is None:
        return None
    extras, tail_events = taken
    _PENDING_CHUNK_COMBINE.pending = None
    tail_pending = PendingChunkCombine(
        tensor_data_ptr=pending.tensor_data_ptr,
        ready_rows=pending.ready_rows,
        done_event=_EventsOnlyJoin(tail_events),
        keepalive=pending.keepalive,
    )
    return extras, tail_pending, pending.keepalive


def _maybe_defer_or_add_wave_combine(
    combine_out: torch.Tensor,
    extras: tuple[torch.Tensor, ...],
    *,
    defer_wave_add: bool,
    keepalive: tuple[Any, ...],
) -> None:
    """Either defer a whole-tensor BF16 wave/shared-expert add to the next mHC
    kernel (when `defer_wave_add` is enabled and `1 <= len(extras) <= 2`), or
    execute `_add_wave_combine_outputs` immediately."""
    if not extras:
        return
    if (
        defer_wave_add
        and len(extras) <= 2
        and combine_out.numel() > 0
        and combine_out.dtype == torch.bfloat16
        and combine_out.is_contiguous()
        and all(
            t.shape == combine_out.shape
            and t.dtype == torch.bfloat16
            and t.device == combine_out.device
            and t.is_contiguous()
            for t in extras
        )
    ):
        register_pending_chunk_combine(
            PendingChunkCombine(
                tensor_data_ptr=combine_out.data_ptr(),
                ready_rows=0,
                done_event=_WaveCombineDeferredJoin((), combine_out, extras),
                keepalive=keepalive,
            )
        )
        return
    _add_wave_combine_outputs(combine_out, extras)

# Fallback cache shared across layers holding the same RdmaMoeAlltoAll buffer
# when a caller does not pass FlashInferRdmaAll2AllManager.get_dispatch_out_cache().
# Weak keys automatically evict entries when the RDMA buffer is closed/GC'd.
_FALLBACK_DISPATCH_OUT_CACHE: weakref.WeakKeyDictionary[
    Any, dict[tuple[Any, ...], tuple[torch.Tensor, ...]]
] = weakref.WeakKeyDictionary()


def _has_rdma_dispatch_layout() -> bool:
    try:
        from flashinfer.comm import RdmaDispatchLayout
    except Exception:
        return False
    return RdmaDispatchLayout is not None


def supports_rdma_mxfp8_dispatch(
    *,
    capacity: int,
    hidden: int,
    num_experts: int,
    comm_mode: str,
    combine_reduction: str,
) -> bool:
    """Whether FlashInfer RDMA opaque dispatch can carry MXFP8 + UE8M0 rows."""
    if combine_reduction == _PLANNED_REDUCTION:
        return False
    if hidden <= 0 or hidden % (RDMA_MXFP8_GROUP_SIZE * 4) != 0:
        return False
    if comm_mode == "legacy" and not (capacity > 32 and num_experts >= 2):
        return False
    return _has_rdma_dispatch_layout()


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


@triton.jit
def _split_n_wave_topk_ids_kernel(
    topk_ptr,
    g2p_ptr,
    out_ptr,
    numel,
    num_local_experts: tl.constexpr,
    wave_local: tl.constexpr,
    NUM_WAVES: tl.constexpr,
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
    wave_id = local_e // wave_local
    slot_in_wave = local_e - wave_id * wave_local
    mapped = rank_id * wave_local + slot_in_wave
    for w in tl.static_range(NUM_WAVES):
        val = tl.where(phys_valid & (wave_id == w), mapped, -1)
        tl.store(out_ptr + w * numel + offs, val, mask=mask)


def split_n_wave_topk_ids(
    topk_ids: torch.Tensor,
    num_local_experts: int,
    num_waves: int = 2,
    global_to_physical: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Split global `topk_ids` into `num_waves` disjoint wave-global int32 id
    tensors in a single Triton pass.

    Each EP rank's local experts `[0, E_local)` are partitioned into `num_waves`
    contiguous slices `[w * W, (w + 1) * W)` where `W = E_local // num_waves`.
    Wave-global ids are remapped densely into `[0, E // num_waves)` per wave;
    entries belonging to another wave or negative sentinel slots become `-1`.
    """
    if num_waves < 2:
        raise ValueError(
            f"N-wave expert partitioning requires num_waves >= 2, got {num_waves}."
        )
    if num_local_experts < num_waves or num_local_experts % num_waves != 0:
        raise ValueError(
            f"{num_waves}-wave expert partitioning requires num_local_experts "
            f"divisible by {num_waves}, got {num_local_experts}."
        )
    wave_local = num_local_experts // num_waves
    topk_i32 = topk_ids.to(torch.int32).contiguous()
    waves_buf = torch.empty(
        (num_waves, *topk_i32.shape), dtype=torch.int32, device=topk_i32.device
    )
    numel = topk_i32.numel()
    if numel == 0:
        return tuple(waves_buf[w] for w in range(num_waves))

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
        _split_n_wave_topk_ids_kernel[grid](
            topk_i32,
            g2p,
            waves_buf,
            numel,
            num_local_experts=num_local_experts,
            wave_local=wave_local,
            NUM_WAVES=num_waves,
            HAS_G2P=global_to_physical is not None,
            BLOCK_SIZE=block_size,
        )
        return tuple(waves_buf[w] for w in range(num_waves))

    if global_to_physical is not None:
        g2p_cpu = global_to_physical.to(dtype=torch.int32, device=topk_i32.device)
        safe_ids = topk_i32.clamp(min=0)
        phys_ids = torch.where(topk_i32 >= 0, g2p_cpu[safe_ids], topk_i32)
    else:
        phys_ids = topk_i32

    valid = phys_ids >= 0
    rank_id = torch.div(phys_ids, num_local_experts, rounding_mode="floor")
    local_e = phys_ids - rank_id * num_local_experts
    wave_id = torch.div(local_e, wave_local, rounding_mode="floor")
    slot_in_wave = local_e - wave_id * wave_local
    mapped = rank_id * wave_local + slot_in_wave
    neg_one = torch.full_like(phys_ids, -1)
    for w in range(num_waves):
        waves_buf[w].copy_(torch.where(valid & (wave_id == w), mapped, neg_one))
    return tuple(waves_buf[w] for w in range(num_waves))


def split_wave_topk_ids(
    topk_ids: torch.Tensor,
    num_local_experts: int,
    global_to_physical: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split global `topk_ids` into two disjoint wave-global int32 id tensors."""
    w0, w1 = split_n_wave_topk_ids(
        topk_ids, num_local_experts, num_waves=2, global_to_physical=global_to_physical
    )
    return w0, w1


@triton.jit
def _split_2wave_uneven_topk_ids_kernel(
    topk_ptr,
    g2p_ptr,
    out_ptr,
    numel,
    num_local_experts: tl.constexpr,
    c0: tl.constexpr,
    c1: tl.constexpr,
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
    in_w0 = phys_valid & (local_e < c0)
    in_w1 = phys_valid & (local_e >= c0)
    w0 = tl.where(in_w0, rank_id * c0 + local_e, -1)
    w1 = tl.where(in_w1, rank_id * c1 + (local_e - c0), -1)
    tl.store(out_ptr + offs, w0, mask=mask)
    tl.store(out_ptr + numel + offs, w1, mask=mask)


@triton.jit
def _split_3wave_uneven_topk_ids_kernel(
    topk_ptr,
    g2p_ptr,
    out_ptr,
    numel,
    num_local_experts: tl.constexpr,
    c0: tl.constexpr,
    c1: tl.constexpr,
    c2: tl.constexpr,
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
    b1: tl.constexpr = c0 + c1
    in_w0 = phys_valid & (local_e < c0)
    in_w1 = phys_valid & (local_e >= c0) & (local_e < b1)
    in_w2 = phys_valid & (local_e >= b1)
    w0 = tl.where(in_w0, rank_id * c0 + local_e, -1)
    w1 = tl.where(in_w1, rank_id * c1 + (local_e - c0), -1)
    w2 = tl.where(in_w2, rank_id * c2 + (local_e - b1), -1)
    tl.store(out_ptr + offs, w0, mask=mask)
    tl.store(out_ptr + numel + offs, w1, mask=mask)
    tl.store(out_ptr + 2 * numel + offs, w2, mask=mask)


def split_wave_counts_topk_ids(
    topk_ids: torch.Tensor,
    num_local_experts: int,
    wave_local_counts: tuple[int, ...],
    global_to_physical: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Split global `topk_ids` across arbitrary per-wave local expert counts
    `wave_local_counts` (e.g. `(6, 6, 6)` uniform or `(4, 3)` uneven Draft).

    Uniform counts delegate directly to `split_n_wave_topk_ids`.
    """
    num_waves = len(wave_local_counts)
    if num_waves < 2 or any(c <= 0 for c in wave_local_counts):
        raise ValueError(
            "wave_local_counts must have >=2 positive entries, "
            f"got {wave_local_counts}."
        )
    if sum(wave_local_counts) != num_local_experts:
        raise ValueError(
            f"sum(wave_local_counts)={sum(wave_local_counts)} != "
            f"num_local_experts={num_local_experts}."
        )
    if len(set(wave_local_counts)) == 1:
        return split_n_wave_topk_ids(
            topk_ids,
            num_local_experts,
            num_waves=num_waves,
            global_to_physical=global_to_physical,
        )

    topk_i32 = topk_ids.to(torch.int32).contiguous()
    waves_buf = torch.empty(
        (num_waves, *topk_i32.shape), dtype=torch.int32, device=topk_i32.device
    )
    numel = topk_i32.numel()
    if numel == 0:
        return tuple(waves_buf[w] for w in range(num_waves))

    if topk_i32.is_cuda and num_waves in (2, 3):
        g2p = (
            global_to_physical.to(
                dtype=torch.int32, device=topk_i32.device
            ).contiguous()
            if global_to_physical is not None
            else topk_i32
        )
        block_size = 256
        grid = (triton.cdiv(numel, block_size),)
        if num_waves == 2:
            _split_2wave_uneven_topk_ids_kernel[grid](
                topk_i32,
                g2p,
                waves_buf,
                numel,
                num_local_experts=num_local_experts,
                c0=wave_local_counts[0],
                c1=wave_local_counts[1],
                HAS_G2P=global_to_physical is not None,
                BLOCK_SIZE=block_size,
            )
        else:
            _split_3wave_uneven_topk_ids_kernel[grid](
                topk_i32,
                g2p,
                waves_buf,
                numel,
                num_local_experts=num_local_experts,
                c0=wave_local_counts[0],
                c1=wave_local_counts[1],
                c2=wave_local_counts[2],
                HAS_G2P=global_to_physical is not None,
                BLOCK_SIZE=block_size,
            )
        return tuple(waves_buf[w] for w in range(num_waves))

    if global_to_physical is not None:
        g2p_t = global_to_physical.to(dtype=torch.int32, device=topk_i32.device)
        safe_ids = topk_i32.clamp(min=0)
        phys_ids = torch.where(topk_i32 >= 0, g2p_t[safe_ids], topk_i32)
    else:
        phys_ids = topk_i32
    valid = phys_ids >= 0
    rank_id = torch.div(phys_ids, num_local_experts, rounding_mode="floor")
    local_e = phys_ids - rank_id * num_local_experts
    neg_one = torch.full_like(phys_ids, -1)
    start = 0
    for w, count in enumerate(wave_local_counts):
        end = start + count
        in_w = valid & (local_e >= start) & (local_e < end)
        mapped = rank_id * count + (local_e - start)
        waves_buf[w].copy_(torch.where(in_w, mapped, neg_one))
        start = end
    return tuple(waves_buf[w] for w in range(num_waves))


@triton.jit
def _add_wave_combine_outputs_kernel(
    out_ptr,
    s1_ptr,
    s2_ptr,
    s3_ptr,
    numel,
    HAS_S2: tl.constexpr,
    HAS_S3: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    acc = tl.load(out_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    acc += tl.load(s1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_S2:
        acc += tl.load(s2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_S3:
        acc += tl.load(s3_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, acc.to(tl.bfloat16), mask=mask)


def _add_wave_combine_outputs(
    out: torch.Tensor, extras: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    """In-place FP32-accumulated BF16 reduction `out += sum(extras)` in 1
    vectorized Triton pass (handles 1, 2, or 3 extras in a single kernel
    launch; loops in triples for >3)."""
    if not extras:
        return out
    numel = out.numel()
    if numel == 0:
        return out
    if (
        out.is_cuda
        and out.dtype == torch.bfloat16
        and out.is_contiguous()
        and all(
            t.is_cuda and t.dtype == torch.bfloat16 and t.is_contiguous()
            for t in extras
        )
    ):
        block_size = 512 if numel <= 262144 else 1024
        grid = (triton.cdiv(numel, block_size),)
        idx = 0
        while idx < len(extras):
            s1 = extras[idx]
            has_s2 = idx + 1 < len(extras)
            has_s3 = idx + 2 < len(extras)
            s2 = extras[idx + 1] if has_s2 else s1
            s3 = extras[idx + 2] if has_s3 else s1
            _add_wave_combine_outputs_kernel[grid](
                out,
                s1,
                s2,
                s3,
                numel,
                HAS_S2=has_s2,
                HAS_S3=has_s3,
                BLOCK_SIZE=block_size,
            )
            idx += 3
        return out
    acc = out.to(torch.float32)
    for t in extras:
        acc = acc + t.to(torch.float32)
    out.copy_(acc.to(out.dtype))
    return out


_SHARED_ON_MOE_STREAM_MAX_TOKENS = 64


def _unchain_combine_mode() -> str:
    raw = envs.VLLM_FLASHINFER_RDMA_UNCHAIN_COMBINE
    if raw in ("", "0", "false", "no", "off"):
        return "off"
    if raw in ("1", "true", "on", "auto"):
        return "auto"
    if raw in ("c_last", "last", "tail"):
        return "c_last"
    if raw in ("all", "full", "2"):
        return "all"
    return "off"


def _dispatch_before_shared_mode() -> str:
    raw = envs.VLLM_FLASHINFER_RDMA_DISPATCH_BEFORE_SHARED
    if raw in ("", "0", "false", "no", "off"):
        return "off"
    if raw in ("1", "true", "on", "auto"):
        return "auto"
    if raw in ("always", "all", "force", "2"):
        return "always"
    return "off"


def apply_rdma_combine_micro_and_lsa_env(
    env: dict[str, str] | os._Environ[str] | None = None,
    *,
    combine_micro_opt: str | None = None,
    lsa_p2p: str | None = None,
    lsa_fast_copy: bool | None = None,
    lsa_max_local_peers: int | None = None,
    rdma_gin: int | None = None,
) -> dict[str, str]:
    """Bridge opt-in vLLM RDMA combine micro, LSA P2P, and GIN selectors to
    FlashInfer env vars before ``RdmaMoeAlltoAll`` construction.

    Explicit ``FLASHINFER_*`` env vars already set in ``env`` always take
    precedence. When all vLLM selectors are at their default OFF values, this
    helper performs no mutations and returns an empty dict.
    """
    target: Any = os.environ if env is None else env
    micro_val = (
        (
            str(envs.VLLM_FLASHINFER_RDMA_COMBINE_MICRO)
            if combine_micro_opt is None
            else str(combine_micro_opt)
        )
        .strip()
        .lower()
    )
    lsa_val = (
        (str(envs.VLLM_FLASHINFER_RDMA_LSA_P2P) if lsa_p2p is None else str(lsa_p2p))
        .strip()
        .lower()
    )
    fast_copy_val = (
        bool(envs.VLLM_FLASHINFER_RDMA_LSA_FAST_COPY)
        if lsa_fast_copy is None
        else bool(lsa_fast_copy)
    )
    max_local_peers_val = (
        int(envs.VLLM_FLASHINFER_RDMA_LSA_MAX_LOCAL_PEERS)
        if lsa_max_local_peers is None
        else int(lsa_max_local_peers)
    )
    gin_val = int(envs.VLLM_FLASHINFER_RDMA_GIN) if rdma_gin is None else int(rdma_gin)

    desired: dict[str, str] = {}
    if micro_val in ("off", "false", "no"):
        desired["FLASHINFER_RDMA_COMBINE_MICRO"] = "off"
        desired["FLASHINFER_RDMA_COMBINE_MICRO_W01"] = "off"
    elif micro_val in ("1", "true", "on", "yes", "auto"):
        desired["FLASHINFER_RDMA_COMBINE_MICRO"] = "auto"
    elif micro_val in ("all", "w01"):
        desired["FLASHINFER_RDMA_COMBINE_MICRO"] = "all"
        desired["FLASHINFER_RDMA_COMBINE_MICRO_W01"] = "1"
    elif micro_val in ("chunk4", "4", "force_chunk4"):
        desired["FLASHINFER_RDMA_COMBINE_MICRO"] = "chunk4"
        desired["FLASHINFER_RDMA_COMBINE_MICRO_W01"] = "chunk4"
    elif micro_val in ("w01_chunk8", "chunk8", "8"):
        desired["FLASHINFER_RDMA_COMBINE_MICRO"] = "auto"
        desired["FLASHINFER_RDMA_COMBINE_MICRO_W01"] = "w01_chunk8"
    elif micro_val == "force_chunk8":
        desired["FLASHINFER_RDMA_COMBINE_MICRO_W01"] = "force_chunk8"
    elif micro_val in ("chunk32", "32", "force_chunk32"):
        desired["FLASHINFER_RDMA_COMBINE_MICRO"] = "chunk32"
        desired["FLASHINFER_RDMA_COMBINE_MICRO_W01"] = "chunk32"

    if lsa_val in ("1", "true", "on", "yes", "intra", "intra_node"):
        desired["FLASHINFER_RDMA_LSA_P2P"] = "intra"
    elif lsa_val in ("same_numa", "numa", "local_numa"):
        desired["FLASHINFER_RDMA_LSA_P2P"] = "same_numa"
    elif lsa_val in ("same_switch", "switch", "pix"):
        desired["FLASHINFER_RDMA_LSA_P2P"] = "same_switch"
    elif lsa_val in ("all", "hybrid"):
        desired["FLASHINFER_RDMA_LSA_P2P"] = "all"

    if fast_copy_val:
        desired["FLASHINFER_RDMA_LSA_FAST_COPY"] = "1"
    if max_local_peers_val > 0:
        desired["FLASHINFER_RDMA_LSA_MAX_LOCAL_PEERS"] = str(max_local_peers_val)
    if gin_val > 0:
        desired["FLASHINFER_RDMA_GIN"] = str(gin_val)

    applied: dict[str, str] = {}
    for key, value in desired.items():
        if not target.get(key):
            target[key] = value
            applied[key] = value
    return applied


def _record_shared_experts_input_stream(
    record_fn: Any, se_input: Any, stream: Any
) -> None:
    if isinstance(se_input, QuantizedActivation):
        record_fn(se_input.data, stream)
        record_fn(se_input.scale, stream)
        record_fn(se_input.scale2, stream)
    else:
        record_fn(se_input, stream)


def _takes_fp8_block_input(quant_config: FusedMoEQuantConfig | None) -> bool:
    """Whether the experts quantize activations the way the FP8 wire does."""
    if quant_config is None or quant_config.quant_dtype != current_platform.fp8_dtype():
        return False
    block_shape = quant_config.block_shape
    return (
        block_shape is not None
        and len(block_shape) == 2
        and block_shape[0] in (1, RDMA_FP8_QUANT_BLOCK_SIZE)
        and block_shape[1] == RDMA_FP8_QUANT_BLOCK_SIZE
    )


def _takes_humming_mxfp8_input(quant_config: FusedMoEQuantConfig | None) -> bool:
    """Whether Humming experts consume dynamic group-32 UE8M0 MXFP8 inputs."""
    if quant_config is None:
        return False
    w1_cfg = getattr(quant_config, "w1_humming_config", None)
    if w1_cfg is None:
        return False
    if getattr(quant_config, "w1_hadamard_block_size", 1) > 1:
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
        and getattr(w1_cfg, "input_scale_group_size", 0) == RDMA_MXFP8_GROUP_SIZE
    )


@triton.jit
def _dequantize_fp8_wire_batched_kernel(
    x_ptr,
    scale_ptr,
    out_ptr,
    counts_ptr,
    stride_xe,
    stride_xm,
    stride_se,
    stride_sm,
    stride_oe,
    stride_om,
    hidden,
    num_groups,
    GROUPS_PER_BLOCK: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
):
    expert = tl.program_id(0)
    first_row = tl.program_id(1)
    k_block = tl.program_id(2)
    rows = tl.load(counts_ptr + expert)
    if first_row >= rows:
        return

    g_offs = k_block * GROUPS_PER_BLOCK + tl.arange(0, GROUPS_PER_BLOCK)
    g_mask = g_offs < num_groups
    c_offs = tl.arange(0, GROUP_SIZE)
    cols = g_offs[:, None] * GROUP_SIZE + c_offs[None, :]
    col_mask = cols < hidden

    x_base = x_ptr + expert.to(tl.int64) * stride_xe
    s_base = scale_ptr + expert.to(tl.int64) * stride_se
    o_base = out_ptr + expert.to(tl.int64) * stride_oe

    for row in tl.range(first_row, rows, ROW_PROGRAMS):
        row_i64 = row.to(tl.int64)
        x = tl.load(x_base + row_i64 * stride_xm + cols, mask=col_mask, other=0.0).to(
            tl.float32
        )
        s = tl.load(s_base + row_i64 * stride_sm + g_offs, mask=g_mask, other=0.0)
        tl.store(
            o_base + row_i64 * stride_om + cols,
            (x * s[:, None]).to(tl.bfloat16),
            mask=col_mask,
        )


def _dequantize_fp8_wire_batched(
    x_fp8: torch.Tensor,
    scales: torch.Tensor,
    expert_num_tokens: torch.Tensor,
) -> torch.Tensor:
    """Decode only each expert's valid rows `[:expert_num_tokens[e]]` from
    FlashInfer RDMA block-128 FP8 wire tensors into BF16.

    FlashInfer's built-in `output_dtype="bf16"` dequantizes and zeroes every
    row across `local_experts * world_size * capacity`; batched grouped experts
    only read `[:counts[e]]`, so skipping invalid rows avoids writing ~2 GiB of
    padding per layer.
    """
    num_experts, max_tokens, hidden = x_fp8.shape
    num_groups = scales.shape[2]
    out = torch.empty(
        (num_experts, max_tokens, hidden), dtype=torch.bfloat16, device=x_fp8.device
    )
    if num_experts == 0 or max_tokens == 0:
        return out
    if not x_fp8.is_cuda:
        for e in range(num_experts):
            n = int(expert_num_tokens[e].item())
            if n > 0:
                x_e = (
                    x_fp8[e, :n]
                    .to(torch.float32)
                    .view(n, num_groups, RDMA_FP8_QUANT_BLOCK_SIZE)
                )
                out[e, :n] = (
                    (x_e * scales[e, :n, :, None]).view(n, hidden).to(torch.bfloat16)
                )
        return out

    groups_per_block = 8  # 8 * 128 = 1024 channels per CTA
    grid = (
        num_experts,
        _DEQUANT_ROW_PROGRAMS,
        triton.cdiv(num_groups, groups_per_block),
    )
    _dequantize_fp8_wire_batched_kernel[grid](
        x_fp8,
        scales,
        out,
        expert_num_tokens,
        x_fp8.stride(0),
        x_fp8.stride(1),
        scales.stride(0),
        scales.stride(1),
        out.stride(0),
        out.stride(1),
        hidden,
        num_groups,
        GROUPS_PER_BLOCK=groups_per_block,
        GROUP_SIZE=RDMA_FP8_QUANT_BLOCK_SIZE,
        ROW_PROGRAMS=_DEQUANT_ROW_PROGRAMS,
        num_warps=4,
    )
    return out


@triton.jit
def _dequantize_nvfp4_wire_batched_kernel(
    x_ptr,
    scale_ptr,
    out_ptr,
    counts_ptr,
    inv_global_scale,
    stride_xe,
    stride_xm,
    stride_se,
    stride_sm,
    stride_oe,
    stride_om,
    hidden,
    num_groups,
    GROUPS_PER_BLOCK: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
):
    expert = tl.program_id(0)
    first_row = tl.program_id(1)
    k_block = tl.program_id(2)
    rows = tl.load(counts_ptr + expert)
    if first_row >= rows:
        return

    g_offs = k_block * GROUPS_PER_BLOCK + tl.arange(0, GROUPS_PER_BLOCK)
    g_mask = g_offs < num_groups
    b_offs = tl.arange(0, 8)
    byte_cols = g_offs[:, None] * 8 + b_offs[None, :]
    byte_mask = g_mask[:, None]
    out_cols = g_offs[:, None] * 16 + tl.arange(0, 16)[None, :]
    out_mask = out_cols < hidden

    x_base = x_ptr + expert.to(tl.int64) * stride_xe
    s_base = scale_ptr + expert.to(tl.int64) * stride_se
    o_base = out_ptr + expert.to(tl.int64) * stride_oe

    for row in tl.range(first_row, rows, ROW_PROGRAMS):
        row_i64 = row.to(tl.int64)
        packed_u8 = tl.load(
            x_base + row_i64 * stride_xm + byte_cols, mask=byte_mask, other=0
        )
        lo_f = _e2m1_inline(packed_u8 & 0x0F)
        hi_f = _e2m1_inline((packed_u8 >> 4) & 0x0F)
        vals = tl.interleave(lo_f, hi_f)
        s = (
            tl.load(s_base + row_i64 * stride_sm + g_offs, mask=g_mask, other=0.0).to(
                tl.float32
            )
            * inv_global_scale
        )
        tl.store(
            o_base + row_i64 * stride_om + out_cols,
            (vals * s[:, None]).to(tl.bfloat16),
            mask=out_mask,
        )


def _dequantize_nvfp4_wire_batched(
    packed: torch.Tensor,
    scales: torch.Tensor,
    expert_num_tokens: torch.Tensor,
    global_scale: float,
) -> torch.Tensor:
    """Decode only each expert's valid rows `[:expert_num_tokens[e]]` from
    FlashInfer RDMA NVFP4 wire tensors into BF16."""
    num_experts, max_tokens, packed_width = packed.shape
    hidden = packed_width * 2
    num_groups = scales.shape[2]
    inv_global_scale = 1.0 / float(global_scale)
    if math.isinf(inv_global_scale):
        inv_global_scale = 1.0
    out = torch.empty(
        (num_experts, max_tokens, hidden), dtype=torch.bfloat16, device=packed.device
    )
    if num_experts == 0 or max_tokens == 0:
        return out
    scales_fp8 = scales.view(torch.float8_e4m3fn)
    if not packed.is_cuda:
        for e in range(num_experts):
            n = int(expert_num_tokens[e].item())
            if n > 0:
                vals = break_fp4_bytes(packed[e, :n], torch.float32).view(
                    n, num_groups, _NVFP4_GROUP_SIZE
                )
                s = scales_fp8[e, :n].to(torch.float32) * inv_global_scale
                out[e, :n] = (vals * s[:, :, None]).view(n, hidden).to(torch.bfloat16)
        return out

    groups_per_block = 32  # 32 * 16 = 512 channels per CTA
    grid = (
        num_experts,
        _DEQUANT_ROW_PROGRAMS,
        triton.cdiv(num_groups, groups_per_block),
    )
    _dequantize_nvfp4_wire_batched_kernel[grid](
        packed,
        scales_fp8,
        out,
        expert_num_tokens,
        inv_global_scale,
        packed.stride(0),
        packed.stride(1),
        scales_fp8.stride(0),
        scales_fp8.stride(1),
        out.stride(0),
        out.stride(1),
        hidden,
        num_groups,
        GROUPS_PER_BLOCK=groups_per_block,
        ROW_PROGRAMS=_DEQUANT_ROW_PROGRAMS,
        num_warps=4,
    )
    return out


def _quantize_mxfp8_packed_into(
    x: torch.Tensor,
    out: torch.Tensor,
    scales: torch.Tensor,
) -> None:
    """Quantize `[T, H]` BF16 tokens into pre-allocated Humming MXFP8 buffers:
    `out` (`float8_e4m3fn` `[T, H]`) and `scales` (`int32` `[T, H // 128]`)."""
    assert x.shape[1] % (RDMA_MXFP8_GROUP_SIZE * 4) == 0
    quantize_mxfp8_rows(x, out, scales.view(torch.uint8))


def _quantize_mxfp8_packed(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize contiguous `[T, H]` BF16 tokens into Humming's MXFP8 layout:
    `float8_e4m3fn` `[T, H]` + packed `int32` `[T, H // 128]` (4 UE8M0 bytes
    per int32, low byte first)."""
    num_rows, hidden = x.shape
    assert hidden % (RDMA_MXFP8_GROUP_SIZE * 4) == 0
    packed_groups = hidden // (RDMA_MXFP8_GROUP_SIZE * 4)
    # VLLM_MXFP8_CUBLAS_M16_ZEROPAD: pad large-M unaligned MXFP8 codes for
    # shared_gu single-launch cuBLASLt while keeping exact logical
    # `[num_rows, hidden]` shape for RDMA dispatch.
    out: torch.Tensor | None = None
    if (
        num_rows >= 4096
        and (num_rows % 16) != 0
        and x.is_cuda
        and not torch.compiler.is_compiling()
        and not torch.cuda.is_current_stream_capturing()
    ):
        from vllm.model_executor.kernels.linear.mxfp8.b12x import (
            _attach_m16_padded_2d,
            _m16_zeropad_enabled,
        )

        if _m16_zeropad_enabled():
            m_pad = (num_rows + 15) & ~15
            out_buf = torch.empty(
                (m_pad, hidden), dtype=torch.float8_e4m3fn, device=x.device
            )
            out_buf[num_rows:].zero_()
            out = out_buf[:num_rows]
            _attach_m16_padded_2d(out, out_buf)
    if out is None:
        out = torch.empty(
            (num_rows, hidden), dtype=torch.float8_e4m3fn, device=x.device
        )
    scales = torch.empty((num_rows, packed_groups), dtype=torch.int32, device=x.device)
    _quantize_mxfp8_packed_into(x, out, scales)
    return out, scales


def _pack_mxfp8_scales_int32(
    scales: torch.Tensor, num_rows: int, hidden: int
) -> torch.Tensor:
    """View compact UE8M0 scales (`uint8`/`float8_e8m0fnu` `[T, H // 32]`) or
    packed `int32 [T, H // 128]` as contiguous `int32 [T, H // 128]` (zero-copy
    when already contiguous, bit-identical to `_quantize_mxfp8_packed`)."""
    assert hidden % (RDMA_MXFP8_GROUP_SIZE * 4) == 0
    packed_groups = hidden // (RDMA_MXFP8_GROUP_SIZE * 4)
    if scales.dtype == torch.int32:
        if tuple(scales.shape) != (num_rows, packed_groups):
            raise ValueError(
                f"Expected packed int32 MXFP8 scales shape "
                f"{(num_rows, packed_groups)}, got {tuple(scales.shape)}."
            )
        return scales.contiguous()
    e8m0_dtype = getattr(torch, "float8_e8m0fnu", None)
    if scales.dtype == torch.uint8 or (
        e8m0_dtype is not None and scales.dtype == e8m0_dtype
    ):
        expected_u8 = (num_rows, hidden // RDMA_MXFP8_GROUP_SIZE)
        if tuple(scales.shape) != expected_u8:
            raise ValueError(
                f"Expected compact UE8M0 MXFP8 scales shape "
                f"{expected_u8}, got {tuple(scales.shape)}."
            )
        return scales.view(torch.uint8).contiguous().view(torch.int32)
    raise ValueError(f"Unsupported pre-quantized MXFP8 scale dtype: {scales.dtype}.")


class FlashInferRdmaPrepareAndFinalize(mk.FusedMoEPrepareAndFinalizeModular):
    """Prepare/Finalize using FlashInfer SM120 pure-RDMA MoE AlltoAll.

    Uses NCCL GIN/GDAKI (`flashinfer.comm.RdmaMoeAlltoAll`) in expert-major
    `BatchedExperts` format, supporting BF16, FP8, and NVFP4 wire codecs with
    optional BF16 decode on receive (allowing direct pairing with BF16-input
    batched experts such as `BatchedHummingGroupedExperts`).
    """

    SUPPORTED_HIDDEN_SIZES = (3584, 4096, 5120, 6144, 7168)
    MAX_RDMA_TOP_K = 8

    @classmethod
    def runtime_max_rdma_top_k(cls) -> int:
        if not envs.is_set("VLLM_FLASHINFER_RDMA_MAX_TOP_K"):
            return cls.MAX_RDMA_TOP_K
        val = envs.VLLM_FLASHINFER_RDMA_MAX_TOP_K
        if val in (8, 16):
            return val
        raise ValueError(
            f"VLLM_FLASHINFER_RDMA_MAX_TOP_K must be 8 or 16, got {val!r}."
        )

    @staticmethod
    def runtime_supported_hidden_sizes() -> tuple[int, ...]:
        """Hidden sizes supported by both vLLM and the installed FlashInfer build.

        Older FlashInfer builds only instantiate RDMA GIN kernels for
        ``(4096, 5120, 6144, 7168)``; intersecting with ``rdma_moe_alltoall._HIDDEN``
        automatically rounds 3584 up to 4096 until FlashInfer adds 3584, then
        switches to native zero-padding 3584 with no vLLM code changes.
        """
        base = FlashInferRdmaPrepareAndFinalize.SUPPORTED_HIDDEN_SIZES
        try:
            from flashinfer.comm import rdma_moe_alltoall as _fi_rdma

            fi_hidden = getattr(_fi_rdma, "_HIDDEN", None)
            if isinstance(fi_hidden, (tuple, list)):
                supported = tuple(sorted(h for h in base if h in fi_hidden))
                if supported:
                    return supported
        except Exception:
            pass
        return base

    @staticmethod
    def maybe_roundup_layer_hidden_size(hidden_size: int) -> int:
        supported_sizes = (
            FlashInferRdmaPrepareAndFinalize.runtime_supported_hidden_sizes()
        )
        for supported in supported_sizes:
            if supported >= hidden_size:
                return supported
        raise ValueError(
            f"Hidden size {hidden_size} exceeds FlashInfer RDMA MoE AlltoAll "
            f"maximum supported hidden size {supported_sizes[-1]}."
        )

    @staticmethod
    def resolve_dispatch_dtype(
        requested: str,
        quant_config: FusedMoEQuantConfig | None,
        *,
        allow_mxfp8_opaque: bool = True,
    ) -> str:
        """Dispatch wire codec; "auto" keeps the experts' input precision."""
        apply_rdma_combine_micro_and_lsa_env()
        takes_mxfp8 = allow_mxfp8_opaque and _takes_humming_mxfp8_input(quant_config)
        if requested == "auto":
            if _takes_fp8_block_input(quant_config):
                return "fp8"
            if takes_mxfp8:
                return "mxfp8"
            return "bf16"
        if requested == "fp8" and takes_mxfp8:
            # MXFP8 experts take group-32 UE8M0 inputs directly; dispatching
            # opaque MXFP8 keeps the same ~50% wire savings while avoiding
            # lossy block-128 FP8 -> BF16 -> MXFP8 requantization.
            return "mxfp8"
        if requested == "mxfp8" and not takes_mxfp8:
            return "fp8"
        return requested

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

    @staticmethod
    def supports_compact_dispatch() -> bool:
        """Whether installed FlashInfer `RdmaMoeAlltoAll.dispatch` accepts
        `compact=True` (2D compact outputs + `expert_offsets`)."""
        try:
            from flashinfer.comm import RdmaMoeAlltoAll
        except Exception:
            return False
        dispatch_fn = getattr(RdmaMoeAlltoAll, "dispatch", None)
        if dispatch_fn is None:
            return False
        try:
            params = inspect.signature(dispatch_fn).parameters
        except (TypeError, ValueError):
            return False
        return "compact" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )

    @staticmethod
    def compact_output_rows(
        *,
        num_experts: int,
        world_size: int,
        capacity: int,
        top_k: int,
    ) -> int:
        """Exact worst-case 2D row count for compact EP dispatch outputs.

        Every rank sends at most ``capacity`` tokens with at most ``top_k``
        distinct expert picks each, so across all ``world_size`` ranks a single
        destination rank receives at most
        ``min(local_experts * world_size * capacity, world_size * capacity * top_k)``
        rows — even under 100% single-expert or single-rank hotspot skew.
        """
        if (
            world_size <= 0
            or num_experts <= 0
            or num_experts % world_size != 0
            or capacity <= 0
            or not 1 <= top_k <= 16
        ):
            raise ValueError(
                "Invalid compact_output_rows arguments: "
                f"num_experts={num_experts}, world_size={world_size}, "
                f"capacity={capacity}, top_k={top_k}."
            )
        local_experts = num_experts // world_size
        cap = world_size * capacity
        return min(local_experts * cap, cap * top_k)

    def __init__(
        self,
        buffers: Any | tuple[Any, ...],
        max_tokens_per_rank: int,
        num_dispatchers: int,
        nvfp4_global_scale: float = 256.0,
        global_to_physical: torch.Tensor | None = None,
        *,
        expert_pipeline: bool = False,
        chunk_pipeline: bool = False,
        pipeline_comm_stream: torch.cuda.Stream | None = None,
        pipeline_comm_stream_wave1: torch.cuda.Stream | None = None,
        pipeline_combine_stream: torch.cuda.Stream | None = None,
        pipeline_moe_stream: torch.cuda.Stream | None = None,
        pipeline_moe_green_sms: int | None = None,
        pipeline_comm_green_sms: int | None = None,
        pipeline_comb_green_sms: int | None = None,
        pipeline_comm_last_buffer: Any = None,
        pipeline_last_combine_stream: torch.cuda.Stream | None = None,
        low_m_single_wave_buffer: Any = None,
        low_m_single_wave_max_tokens: int = 0,
        dispatch_out_cache: (
            dict[tuple[Any, ...], tuple[torch.Tensor, ...]] | None
        ) = None,
        pipeline_dispatch_out_cache: (
            dict[tuple[Any, ...], tuple[torch.Tensor, ...]] | None
        ) = None,
        chunk_pipeline_comm_sms: tuple[int, int] | None = None,
        chunk_pipeline_buffers: tuple[Any, ...] | None = None,
        chunk_pipeline_comm_stream: torch.cuda.Stream | None = None,
        chunk_pipeline_combine_stream: torch.cuda.Stream | None = None,
        chunk_pipeline_moe_stream: torch.cuda.Stream | None = None,
        chunk_pipeline_moe_green_sms: int | None = None,
        chunk_pipeline_last_combine_stream: torch.cuda.Stream | None = None,
        chunk_pipeline_comm_disjoint: bool = False,
        prealloc_output_dtype: str | None = None,
        pipeline_wave_local_counts: tuple[int, ...] | None = None,
        pipeline_comm_disjoint: bool = False,
        pipeline_disp_can_run_combine: bool = True,
        compact_dispatch: bool = False,
        experts_per_token: int | None = None,
        one_wave_split_shared: bool = False,
        one_wave_dispatch_stream: torch.cuda.Stream | None = None,
        one_wave_combine_stream: torch.cuda.Stream | None = None,
        one_wave_combine_green_sms: int | None = None,
        one_wave_shared_overlap_mode: str = "split",
        one_wave_allow_sp_sharded_shared: bool = False,
        expert_pipeline_allow_sp_sharded_shared: bool = False,
    ):
        super().__init__()
        apply_rdma_combine_micro_and_lsa_env()

        if expert_pipeline and chunk_pipeline:
            raise ValueError(
                "expert_pipeline=True and chunk_pipeline=True are mutually exclusive."
            )
        if one_wave_split_shared and (expert_pipeline or chunk_pipeline):
            raise ValueError(
                "one_wave_split_shared=True is incompatible with "
                "expert_pipeline=True or chunk_pipeline=True."
            )
        hybrid_chunk_pipeline = chunk_pipeline_buffers is not None
        if hybrid_chunk_pipeline:
            if not expert_pipeline:
                raise ValueError(
                    "chunk_pipeline_buffers requires expert_pipeline=True "
                    "(hybrid decode expert-pipeline + prefill chunk-pipeline)."
                )
            if not isinstance(chunk_pipeline_buffers, tuple) or len(
                chunk_pipeline_buffers
            ) not in (2, 3):
                raise ValueError(
                    "chunk_pipeline_buffers must be a tuple of 2 or 3 buffers, "
                    f"got {type(chunk_pipeline_buffers).__name__}"
                    + (
                        f" of length {len(chunk_pipeline_buffers)}"
                        if isinstance(chunk_pipeline_buffers, tuple)
                        else ""
                    )
                    + "."
                )
            if len({id(b) for b in chunk_pipeline_buffers}) != len(
                chunk_pipeline_buffers
            ):
                raise ValueError(
                    "chunk_pipeline_buffers requires distinct RdmaMoeAlltoAll buffers."
                )
        if isinstance(buffers, tuple):
            if expert_pipeline:
                if len(buffers) < 2:
                    raise ValueError(
                        "expert_pipeline=True requires at least 2 buffers, "
                        f"got {len(buffers)}."
                    )
            else:
                allowed_lens = (2, 3) if chunk_pipeline else (2,)
                if len(buffers) not in allowed_lens:
                    expected = "2 or 3" if chunk_pipeline else "2"
                    raise ValueError(
                        f"buffers tuple must have length {expected}, "
                        f"got {len(buffers)}."
                    )
            if (expert_pipeline or chunk_pipeline) and len(
                {id(b) for b in buffers}
            ) != len(buffers):
                mode = "expert_pipeline" if expert_pipeline else "chunk_pipeline"
                raise ValueError(
                    f"{mode}=True requires a tuple of distinct RdmaMoeAlltoAll buffers."
                )
            self.buffers = buffers
        else:
            if expert_pipeline or chunk_pipeline:
                mode = "expert_pipeline" if expert_pipeline else "chunk_pipeline"
                raise ValueError(
                    f"{mode}=True requires a tuple of distinct RdmaMoeAlltoAll buffers."
                )
            self.buffers = (buffers, buffers)

        self.max_tokens_per_rank = max_tokens_per_rank
        self.num_dispatchers_ = num_dispatchers
        self.nvfp4_global_scale = float(nvfp4_global_scale)
        self.handles: list[Any | None] = [None, None]
        self._combine_global_scale: torch.Tensor | None = None
        self._expert_pipeline = expert_pipeline
        self._hybrid_chunk_pipeline = hybrid_chunk_pipeline
        self._chunk_pipeline = chunk_pipeline or hybrid_chunk_pipeline
        self._one_wave_split_shared = bool(one_wave_split_shared)
        if one_wave_shared_overlap_mode not in (
            "split",
            "combine_only",
            "hook_split",
            "hook_combine",
        ):
            raise ValueError(
                "one_wave_shared_overlap_mode must be 'split', "
                "'combine_only', 'hook_split', or 'hook_combine', got "
                f"{one_wave_shared_overlap_mode!r}."
            )
        self._one_wave_shared_overlap_mode = one_wave_shared_overlap_mode
        self._one_wave_allow_sp_sharded_shared = bool(
            one_wave_allow_sp_sharded_shared
        )
        self._expert_pipeline_allow_sp_sharded_shared = bool(
            expert_pipeline_allow_sp_sharded_shared
        )
        self._one_wave_dispatch_stream = (
            None
            if one_wave_shared_overlap_mode
            in ("combine_only", "hook_split", "hook_combine")
            else one_wave_dispatch_stream
        )
        self._one_wave_combine_stream = (
            None
            if one_wave_shared_overlap_mode in ("hook_split", "hook_combine")
            else (
                one_wave_combine_stream
                if one_wave_combine_stream is not None
                else one_wave_dispatch_stream
            )
        )
        self._one_wave_combine_green_sms = (
            None
            if one_wave_shared_overlap_mode in ("hook_split", "hook_combine")
            else one_wave_combine_green_sms
        )
        self._chunk_buffers: tuple[Any, ...] = (
            chunk_pipeline_buffers if hybrid_chunk_pipeline else self.buffers
        )
        self._pipeline_comm_stream = pipeline_comm_stream
        self._pipeline_comm_stream_wave1 = pipeline_comm_stream_wave1
        self._pipeline_combine_stream = pipeline_combine_stream
        self._pipeline_moe_stream = pipeline_moe_stream
        self._pipeline_moe_green_sms = pipeline_moe_green_sms
        self._pipeline_comm_green_sms = pipeline_comm_green_sms
        self._pipeline_comb_green_sms = (
            pipeline_comb_green_sms
            if pipeline_comb_green_sms is not None
            else (pipeline_comm_green_sms if not pipeline_comm_disjoint else None)
        )
        self._pipeline_comm_last_buffer = pipeline_comm_last_buffer
        self._pipeline_last_combine_stream = pipeline_last_combine_stream
        self._chunk_comm_stream = (
            chunk_pipeline_comm_stream
            if hybrid_chunk_pipeline
            else pipeline_comm_stream
        )
        self._chunk_combine_stream = (
            chunk_pipeline_combine_stream
            if hybrid_chunk_pipeline
            else pipeline_combine_stream
        )
        self._chunk_moe_stream = (
            chunk_pipeline_moe_stream
            if hybrid_chunk_pipeline
            else pipeline_moe_stream
        )
        self._chunk_moe_green_sms = (
            chunk_pipeline_moe_green_sms
            if hybrid_chunk_pipeline
            else pipeline_moe_green_sms
        )
        self._chunk_last_combine_stream = (
            chunk_pipeline_last_combine_stream
            if hybrid_chunk_pipeline
            else pipeline_last_combine_stream
        )
        self._chunk_comm_disjoint = (
            bool(chunk_pipeline_comm_disjoint)
            if hybrid_chunk_pipeline
            else bool(pipeline_comm_disjoint)
        )
        self._low_m_single_wave_buffer = low_m_single_wave_buffer
        self._low_m_single_wave_max_tokens = (
            min(
                max(0, int(low_m_single_wave_max_tokens)),
                self._resolve_buf_capacity(low_m_single_wave_buffer),
            )
            if low_m_single_wave_buffer is not None
            else 0
        )
        self._chunk_pipeline_comm_sms = chunk_pipeline_comm_sms
        self._pipeline_wave_local_counts = (
            tuple(int(c) for c in pipeline_wave_local_counts)
            if pipeline_wave_local_counts is not None
            else None
        )
        self._pipeline_comm_disjoint = bool(pipeline_comm_disjoint)
        self._pipeline_disp_can_run_combine = bool(pipeline_disp_can_run_combine)
        self._expert_pipeline_accumulate_shared_output = False
        self._expert_pipeline_pre_engram_layer = False
        self._chunk_pipeline_accumulate_shared_output = False
        self._chunk_pipeline_defer_last_combine = False
        self._chunk_pipeline_defer_separate_shared = False
        self._expert_pipeline_defer_last_combine = False
        self._expert_pipeline_defer_wave_add = False
        self._device_sm_count: dict[int, int] = {}
        shared_dispatch_out_cache = (
            dispatch_out_cache
            if dispatch_out_cache is not None
            else pipeline_dispatch_out_cache
        )
        self._pipeline_dispatch_out_cache: dict[
            tuple[Any, ...], tuple[torch.Tensor, ...]
        ] = shared_dispatch_out_cache if shared_dispatch_out_cache is not None else {}
        self._shared_dispatch_out_cache = shared_dispatch_out_cache
        self._local_dispatch_out_cache: dict[
            tuple[Any, ...], tuple[torch.Tensor, ...]
        ] = {}
        self._dispatch_out_supported_cache: dict[type, bool] = {}
        self._compact_dispatch_supported_cache: dict[type, bool] = {}
        self._combine_accumulate_supported_cache: dict[type, bool] = {}
        self._expert_slice_num_sms_supported_cache: dict[type, bool] = {}
        self._expert_slice_stride_supported_cache: dict[type, bool] = {}
        self._prealloc_output_dtype = prealloc_output_dtype
        self._experts_per_token = (
            int(experts_per_token)
            if isinstance(experts_per_token, int)
            and not isinstance(experts_per_token, bool)
            and experts_per_token > 0
            else None
        )
        self._compact_dispatch = False
        self._compact_prealloc_entries: list[
            tuple[dict[tuple[Any, ...], tuple[torch.Tensor, ...]], tuple[Any, ...]]
        ] = []
        if compact_dispatch:
            if not chunk_pipeline:
                logger.warning_once(
                    "compact_dispatch=True requires chunk_pipeline=True; "
                    "falling back to padded dispatch layout."
                )
            elif self._experts_per_token is None or self._experts_per_token < 1:
                logger.warning_once(
                    "compact_dispatch=True requires experts_per_token >= 1 "
                    "(got %s); falling back to padded dispatch layout.",
                    self._experts_per_token,
                )
            elif not all(self._buf_supports_compact_dispatch(b) for b in self.buffers):
                logger.warning_once(
                    "compact_dispatch=True requires RDMA buffers supporting "
                    "dispatch(..., compact=True); falling back to padded layout."
                )
            else:
                self._compact_dispatch = True
        self._ev_prep_done: torch.cuda.Event | None = None
        self._ev_moe_entry: torch.cuda.Event | None = None
        self._ev_shared_w13_done: torch.cuda.Event | None = None
        self._ev_shared_w2_done: torch.cuda.Event | None = None
        self._ev_w13_first: torch.cuda.Event | None = None
        self._ev_w13_last: torch.cuda.Event | None = None
        self._ev_rest_quant_done: torch.cuda.Event | None = None
        self._ev_d0_done: torch.cuda.Event | None = None
        self._ev_d1_done: torch.cuda.Event | None = None
        self._ev_moe0_done: torch.cuda.Event | None = None
        self._ev_moe1_done: torch.cuda.Event | None = None
        self._ev_c0_done: torch.cuda.Event | None = None
        self._ev_c1_done: torch.cuda.Event | None = None
        self._ev_wave_d: list[torch.cuda.Event] = []
        self._ev_wave_moe: list[torch.cuda.Event] = []
        self._ev_wave_c: list[torch.cuda.Event] = []
        self._ev_chunk_d: list[torch.cuda.Event] = []
        self._ev_chunk_moe: list[torch.cuda.Event] = []
        self._ev_chunk_c: list[torch.cuda.Event] = []
        if (
            (expert_pipeline or self._chunk_pipeline)
            and torch.cuda.is_available()
            and current_platform.is_cuda()
        ):
            if self._pipeline_comm_stream is None:
                self._pipeline_comm_stream = torch.cuda.Stream(priority=-1)
            if (
                chunk_pipeline
                and len(self.buffers) >= 3
                and self._pipeline_combine_stream is None
            ):
                self._pipeline_combine_stream = torch.cuda.Stream(priority=-1)
            self._ev_prep_done = torch.cuda.Event(enable_timing=False)
            self._ev_moe_entry = torch.cuda.Event(enable_timing=False)
            if expert_pipeline:
                if self._pipeline_comm_stream_wave1 is None:
                    self._pipeline_comm_stream_wave1 = torch.cuda.Stream(priority=-1)
                if self._pipeline_combine_stream is None:
                    self._pipeline_combine_stream = self._pipeline_comm_stream_wave1
                if (
                    self._low_m_single_wave_buffer is not None
                    and self._pipeline_last_combine_stream is None
                ):
                    self._pipeline_last_combine_stream = torch.cuda.Stream(priority=-1)
                self._ev_shared_w2_done = torch.cuda.Event(enable_timing=False)
                self._ensure_wave_events(len(self.buffers))
            if self._chunk_pipeline:
                if self._chunk_comm_stream is None:
                    self._chunk_comm_stream = self._pipeline_comm_stream
                if (
                    len(self._chunk_buffers) >= 3
                    and self._chunk_combine_stream is None
                ):
                    if not self._hybrid_chunk_pipeline or (
                        self._pipeline_combine_stream is not None
                        and self._pipeline_combine_stream is not self._chunk_comm_stream
                    ):
                        self._chunk_combine_stream = self._pipeline_combine_stream
                    else:
                        self._chunk_combine_stream = torch.cuda.Stream(priority=-1)
                self._ev_rest_quant_done = torch.cuda.Event(enable_timing=False)
                self._ev_moe_entry = torch.cuda.Event(enable_timing=False)
                if self._ev_shared_w13_done is None:
                    self._ev_shared_w13_done = torch.cuda.Event(enable_timing=False)
                if self._ev_shared_w2_done is None:
                    self._ev_shared_w2_done = torch.cuda.Event(enable_timing=False)
                self._ensure_chunk_events(4)
        if (
            self._one_wave_split_shared
            and self._one_wave_shared_overlap_mode
            not in ("hook_split", "hook_combine")
            and torch.cuda.is_available()
            and current_platform.is_cuda()
        ):
            if self._one_wave_shared_overlap_mode == "combine_only":
                if self._one_wave_combine_stream is None:
                    self._one_wave_combine_stream = torch.cuda.Stream(priority=-1)
            else:
                if self._one_wave_dispatch_stream is None:
                    self._one_wave_dispatch_stream = torch.cuda.Stream(priority=-1)
                if self._one_wave_combine_stream is None:
                    self._one_wave_combine_stream = self._one_wave_dispatch_stream
                if self._ev_prep_done is None:
                    self._ev_prep_done = torch.cuda.Event(enable_timing=False)
            self._ensure_wave_events(1)
        self._maybe_preallocate_combine_global_scale()

        topk_dtype = self.topk_indices_dtype()

        def _maybe_cast(tensor: torch.Tensor | None) -> torch.Tensor | None:
            if tensor is None or topk_dtype is None:
                return tensor
            return tensor.to(dtype=topk_dtype)

        self.global_to_physical = _maybe_cast(global_to_physical)
        self._maybe_preallocate_dispatch_out(prealloc_output_dtype)
        self._maybe_preallocate_low_m_single_wave_dispatch_out(prealloc_output_dtype)
        self._maybe_preallocate_combine_stage_outs()

    @staticmethod
    def _record_stream(tensor: Any, stream: Any) -> None:
        if (
            isinstance(tensor, torch.Tensor)
            and tensor.is_cuda
            and isinstance(stream, torch.cuda.Stream)
            and not _is_current_stream_capturing()
        ):
            tensor.record_stream(stream)

    @staticmethod
    def _record_stream_cg_safe(tensor: Any, stream: Any) -> None:
        """Record cross-stream tensor lifetime outside CUDA Graph warmup and
        capture (`in_cudagraph_capture_or_warmup()`)."""
        if (
            isinstance(tensor, torch.Tensor)
            and tensor.is_cuda
            and isinstance(stream, torch.cuda.Stream)
            and not in_cudagraph_capture_or_warmup()
        ):
            tensor.record_stream(stream)

    def _should_use_dbo_comm_stream(self, do_async: bool, tensor: torch.Tensor) -> bool:
        """Whether DBO RDMA dispatch/combine should execute on `comm_stream`.

        - With `VLLM_DBO_GREEN_CTX=1`: uses the hardware-partitioned GreenCtx
          comm stream on eager steps (capture stays on full-SM single-stream).
        - With `VLLM_DBO_GREEN_CTX=0` and `VLLM_FLASHINFER_RDMA_DBO_COMM_STREAM=1`:
          uses `UBatchRunner`'s high-priority (`priority=-1`) `comm_stream` for
          both eager steps AND `FULL` CUDA Graph capture/replay, overlapping
          u0 comm with u1 compute without static GreenCtx compute SM caps.
        """
        if not (do_async and dbo_enabled()):
            return False
        capturing = _is_current_stream_capturing()
        if dbo_green_ctx_streams() is not None:
            return not capturing
        return (
            tensor.is_cuda
            and not envs.VLLM_DBO_GREEN_CTX
            and envs.VLLM_FLASHINFER_RDMA_DBO_COMM_STREAM
            and self.buffers[0] is not self.buffers[1]
            and dbo_has_comm_stream()
        )

    @staticmethod
    def _is_planned_reduction(buf: Any) -> bool:
        """Whether ``buf`` uses dispatch-recorded planned combine reduction."""
        return getattr(buf, "combine_reduction", None) in _PLANNED_REDUCTIONS

    @staticmethod
    def _needs_combine_global_scale(buf: Any) -> bool:
        """Whether ``buf.combine(...)`` requires an external NVFP4 global scale.

        ``nvfp4_local_partial`` and ``nvfp4_local_partial_planned`` compute
        dynamic per-row scales in registers, skipping external ``global_scale``
        allocation and fill launches.
        """
        return (
            getattr(buf, "communication_dtype", None) == "nvfp4"
            and getattr(buf, "combine_reduction", None)
            not in _NVFP4_LOCAL_PARTIAL_REDUCTIONS
        )

    def _resolve_buf_capacity(self, buf: Any) -> int:
        """Return ``buf``'s fixed (possibly chunk-capped) per-rank capacity."""
        buf_cap = getattr(buf, "num_max_dispatch_tokens_per_rank", None)
        if isinstance(buf_cap, int) and not isinstance(buf_cap, bool) and buf_cap > 0:
            return buf_cap
        return self.max_tokens_per_rank

    def _maybe_preallocate_combine_global_scale(self) -> None:
        """Eagerly allocate the NVFP4 combine ``global_scale`` outside CUDA
        Graph capture when required by any buffer's combine reduction mode."""
        need_bufs = [b for b in self.buffers if self._needs_combine_global_scale(b)]
        if not need_bufs:
            return
        device: torch.device | None = None
        max_local_experts = 0
        max_cap = 0
        max_compact_rows = 0
        for buf in need_bufs:
            num_experts = getattr(buf, "num_experts", None)
            num_ranks = getattr(buf, "num_ranks", None)
            buf_dev = getattr(buf, "device", None)
            if (
                not isinstance(num_experts, int)
                or isinstance(num_experts, bool)
                or not isinstance(num_ranks, int)
                or isinstance(num_ranks, bool)
                or num_experts <= 0
                or num_ranks <= 0
                or num_experts % num_ranks != 0
                or not isinstance(buf_dev, torch.device)
            ):
                continue
            if device is None:
                device = buf_dev
            if self._compact_dispatch:
                compact_rows = self._compact_rows_for_buf(buf)
                if compact_rows is not None:
                    max_compact_rows = max(max_compact_rows, compact_rows)
            else:
                max_local_experts = max(max_local_experts, num_experts // num_ranks)
                max_cap = max(max_cap, num_ranks * self._resolve_buf_capacity(buf))
        if device is None:
            return
        if device.type == "cuda" and _is_current_stream_capturing():
            return
        if self._compact_dispatch:
            if max_compact_rows <= 0:
                return
            scale_shape: tuple[int, ...] = (max_compact_rows, 1)
        else:
            if max_local_experts <= 0 or max_cap <= 0:
                return
            scale_shape = (max_local_experts, max_cap, 1)
        self._combine_global_scale = torch.full(
            scale_shape,
            self.nvfp4_global_scale,
            dtype=torch.float32,
            device=device,
        )

    def _uses_full_duplex_2slot_recv_payload(self) -> bool:
        """Whether 3-slot full-duplex compact chunk pipeline reuses 2 shared
        `(recv_x, recv_scales)` payload buffers across `c % 2` while keeping
        3 per-slot metadata tuples `(counts, src_info, ranges, expert_offsets)`
        across `c % 3`.

        In 3-slot full-duplex (`D(c+2) || MoE(c+1) || C(c)`), `C(c)` reads only
        `down_out[c % 2]` and `meta[c % 3]`, never `recv_x`/`recv_scales`.
        """
        return (
            self._chunk_pipeline
            and not self._hybrid_chunk_pipeline
            and not self._expert_pipeline
            and self._compact_dispatch
            and len(self.buffers) >= 3
            and len({id(b) for b in self.buffers}) >= 3
            and (
                self._pipeline_combine_stream is not None
                or self._pipeline_comm_stream is None
            )
        )

    def _maybe_preallocate_dispatch_out(
        self, prealloc_output_dtype: str | None
    ) -> None:
        """Eagerly allocate persistent dispatch `out=` tuples for double-buffer
        modes (DBO with `VLLM_DBO_GREEN_CTX=0|1`, cross-chunk pipeline, or
        hybrid expert+chunk pipeline) during model loading (before
        `determine_available_memory()`)."""
        if self._expert_pipeline and not self._hybrid_chunk_pipeline:
            return
        if self._one_wave_split_shared:
            if self._one_wave_shared_overlap_mode in (
                "combine_only",
                "hook_split",
                "hook_combine",
            ):
                return
            prealloc_bufs = (self.buffers[0],)
        else:
            prealloc_bufs = (
                self._chunk_buffers if self._hybrid_chunk_pipeline else self.buffers
            )
            if len(prealloc_bufs) < 2 or prealloc_bufs[0] is prealloc_bufs[1]:
                return
        share_recv_payload = self._uses_full_duplex_2slot_recv_payload()
        total_bytes = 0
        seen_tensor_ids: set[int] = set()
        allocated_buffers = 0
        for slot_idx, buf in enumerate(prealloc_bufs):
            buf_num_experts = getattr(buf, "num_experts", None)
            buf_num_ranks = getattr(buf, "num_ranks", self.num_dispatchers_)
            buf_hidden = getattr(buf, "hidden", None)
            buf_device = getattr(buf, "device", None)
            if (
                not isinstance(buf_num_experts, int)
                or isinstance(buf_num_experts, bool)
                or not isinstance(buf_num_ranks, int)
                or isinstance(buf_num_ranks, bool)
                or buf_num_ranks <= 0
                or buf_num_experts % buf_num_ranks != 0
                or not isinstance(buf_hidden, int)
                or isinstance(buf_hidden, bool)
                or not isinstance(buf_device, torch.device)
            ):
                continue
            if buf_device.type == "cuda" and in_cudagraph_capture_or_warmup():
                continue
            if self._one_wave_split_shared:
                output_dtype = "wire"
            else:
                precision = getattr(buf, "dispatch_dtype", None)
                if precision == "raw":
                    output_dtype = "wire"
                elif prealloc_output_dtype is not None:
                    output_dtype = prealloc_output_dtype
                else:
                    output_dtype = "wire"
            outputs = self._get_wave_dispatch_out(
                buf,
                local_experts=buf_num_experts // buf_num_ranks,
                hidden_size=buf_hidden,
                output_dtype=output_dtype,
                device=buf_device,
                compact=(
                    False
                    if (self._hybrid_chunk_pipeline or self._one_wave_split_shared)
                    else None
                ),
                recv_payload_slot=(slot_idx % 2) if share_recv_payload else None,
            )
            if outputs is not None:
                allocated_buffers += 1
                for t in outputs:
                    tid = id(t)
                    if tid not in seen_tensor_ids:
                        seen_tensor_ids.add(tid)
                        total_bytes += t.numel() * t.element_size()
        if allocated_buffers > 0:
            mode_label = (
                "1-wave-split-shared"
                if self._one_wave_split_shared
                else (
                    "hybrid-chunk-pipeline"
                    if self._hybrid_chunk_pipeline
                    else (
                        "compact chunk-pipeline"
                        if self._compact_dispatch
                        else ("chunk-pipeline" if self._chunk_pipeline else "DBO")
                    )
                )
            )
            logger.info_once(
                "Pre-allocated %d persistent FlashInfer RDMA %s dispatch "
                "output buffer(s) (%.2f GiB total) before KV cache profiling.",
                allocated_buffers,
                mode_label,
                total_bytes / (1024**3),
            )

    def _buffer(self, a2a_idx: int) -> Any:
        return self.buffers[a2a_idx]

    def _wire_modes(
        self, buf: Any, quant_config: FusedMoEQuantConfig, defer_input_quant: bool
    ) -> tuple[bool, bool]:
        """Whether `buf` dispatches raw MXFP8 rows, else whether the experts
        take its FP8 wire rows as they arrive."""
        dispatch_dtype = getattr(buf, "dispatch_dtype", None)
        mxfp8 = (
            getattr(buf, "dispatch_layout", None) is not None
            and dispatch_dtype == "raw"
        )
        return mxfp8, not mxfp8 and self._use_wire_fp8_output(
            dispatch_dtype, quant_config, defer_input_quant
        )

    def _dispatch(
        self,
        buf: Any,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        out: Any,
        scales: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
        recv_hook: bool = False,
        compact: bool | None = None,
    ) -> Any:
        """Send the rows `x` to their experts' ranks: raw MXFP8 codes with
        their `scales`, or BF16 rows FlashInfer packs into the buffer's wire
        format (with the `weights` a planned combine applies)."""
        if scales is not None:
            kwargs = dict(x_scales=scales, input_dtype="raw", output_dtype="wire")
            if weights is not None:
                kwargs["topk_weights"] = weights
        else:
            kwargs = dict(
                input_dtype="bf16",
                output_dtype="wire",
                nvfp4_global_scale=self.nvfp4_global_scale,
                topk_weights=weights,
            )
        kwargs["return_recv_hook"] = recv_hook
        if out is not None:
            kwargs["out"] = out
        use_compact = self._compact_dispatch if compact is None else bool(compact)
        if use_compact:
            kwargs["compact"] = True
        return buf.dispatch(x, topk_ids, **kwargs)

    @staticmethod
    def _slice_compact_handle_for_combine(handle: Any, rows: int) -> Any:
        """Return a zero-copy compact DispatchHandle view truncated to `rows`
        when Humming compact workspaces are capped below dispatch's worst-case
        `compact_rows`."""
        offsets = getattr(handle, "expert_offsets", None)
        compact_rows = getattr(handle, "compact_rows", None)
        if (
            offsets is None
            or not isinstance(compact_rows, int)
            or isinstance(compact_rows, bool)
            or rows >= compact_rows
            or not isinstance(handle, tuple)
            or len(handle) != 5
        ):
            return handle
        src_info = handle[0]
        if not isinstance(src_info, torch.Tensor) or src_info.dim() != 1:
            return handle
        if src_info.size(0) < rows:
            raise ValueError(
                f"Compact combine requested {rows} rows, exceeding dispatch "
                f"src_info rows ({src_info.size(0)})."
            )
        sliced_values = (src_info[:rows], *handle[1:])
        handle_cls = type(handle)
        if hasattr(handle, "_owner") and hasattr(handle, "precision"):
            return handle_cls(
                sliced_values,
                owner=handle._owner,
                precision=handle.precision,
                combine_plan=getattr(handle, "_combine_plan", None),
                expert_offsets=offsets,
                compact_rows=int(rows),
            )
        sliced = tuple.__new__(handle_cls, sliced_values)
        for k, v in getattr(handle, "__dict__", {}).items():
            setattr(sliced, k, v)
        sliced.compact_rows = int(rows)
        return sliced

    @staticmethod
    def _combine(
        buf: Any,
        expert_out: torch.Tensor,
        handle: Any,
        out: torch.Tensor,
        routing: tuple[torch.Tensor | None, ...],
        recv_hook: bool = False,
        accumulate: bool = False,
    ) -> Any:
        """Reduce the expert rows into token order in `out` (added to it when
        `accumulate`). A planned combine reuses the weights it dispatched;
        the others take the `routing` (ids, weights, global scale)."""
        expert_out_contig = expert_out.contiguous()
        if expert_out_contig.dim() == 2:
            x_rows = int(expert_out_contig.size(0))
            handle = FlashInferRdmaPrepareAndFinalize._slice_compact_handle_for_combine(
                handle, x_rows
            )
            if (
                len(routing) == 3
                and isinstance(routing[2], torch.Tensor)
                and routing[2].dim() == 2
                and routing[2].size(0) > x_rows
            ):
                routing = (routing[0], routing[1], routing[2][:x_rows])
        kwargs: dict[str, Any] = (
            {}
            if getattr(buf, "combine_reduction", None) in _PLANNED_REDUCTIONS
            else dict(zip(("topk_idx", "topk_weights", "global_scale"), routing))
        )
        kwargs.update(out=out, return_recv_hook=recv_hook)
        if accumulate:
            kwargs["accumulate"] = True
        return buf.combine(expert_out_contig, handle, **kwargs)

    def num_dispatchers(self) -> int:
        return self.num_dispatchers_

    def output_is_reduced(self) -> bool:
        return True

    @property
    def activation_format(self) -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.BatchedExperts

    def max_num_tokens_per_rank(self) -> int | None:
        return self.max_tokens_per_rank

    def max_top_k(self) -> int | None:
        return self.runtime_max_rdma_top_k()

    def topk_indices_dtype(self) -> torch.dtype | None:
        return torch.int32

    def supports_async(self) -> bool:
        return True

    def prefers_multi_stream_shared_experts(self) -> bool:
        # FlashInfer GIN dispatch/combine phase=1 calls gin_finish_peer()
        # before returning, so MK_INTERNAL_OVERLAPPED runs shared_experts
        # serially after combine send RTT. Outside DBO, 2-wave pipeline,
        # cross-chunk pipeline, and 1-wave split-shared-combine, running
        # shared_experts on the aux stream overlaps it with router + quant +
        # dispatch on idle SMs with 1.0x weight reads and CUDA graph safety.
        # Under 1-wave split-shared-combine, 2-wave pipeline, and cross-chunk
        # pipeline, the backend runs MK_INTERNAL_OVERLAPPED directly to split
        # w13 into dispatch and w2 into combine.
        return (
            not dbo_enabled()
            and not self._expert_pipeline
            and not self._chunk_pipeline
            and not self._one_wave_split_shared
        )

    def supports_single_wave_split_shared(self) -> bool:
        return (
            self._one_wave_split_shared
            and not self._expert_pipeline
            and not self._chunk_pipeline
        )

    def _expert_pipeline_sp_shared_safe(
        self, device: torch.device | None = None
    ) -> bool:
        """Whether wave-0 dispatch SM budget leaves >= 64 SMs free for
        concurrent TP PCIe IPC collectives in SP-sharded shared_experts."""
        if (
            not self._expert_pipeline
            or not self._expert_pipeline_allow_sp_sharded_shared
            or len(self.buffers) < 2
            or self._pipeline_comm_stream is None
        ):
            return False
        dev = device
        if dev is None:
            buf_dev = getattr(self.buffers[0], "device", None)
            if isinstance(buf_dev, torch.device):
                dev = buf_dev
            elif torch.cuda.is_available():
                dev = torch.device("cuda", torch.accelerator.current_device_index())
            else:
                dev = torch.device("cpu")
        safe = self._comm_op_safe_for_sp_collective_overlap(
            self.buffers[0],
            op="dispatch",
            device=dev,
            green_ctx_sms=self._pipeline_comm_green_sms,
        )
        if not safe:
            logger.warning_once(
                "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_SP_SHARED_OVERLAP=1 "
                "disabled for this layer because wave-0 dispatch SM budget "
                "does not guarantee >= %d free SMs for concurrent TP PCIe IPC "
                "collectives.",
                _PCIE_IPC_MAX_BLOCKS,
            )
        return safe

    def supports_sp_sharded_shared_overlap(self) -> bool:
        if dbo_enabled() or self._chunk_pipeline:
            return False
        if self._one_wave_split_shared and self._one_wave_allow_sp_sharded_shared:
            return True
        if self._expert_pipeline and self._expert_pipeline_allow_sp_sharded_shared:
            return self._expert_pipeline_sp_shared_safe()
        return False

    def _resolve_device_num_sms(self, device: torch.device) -> int | None:
        if device.type != "cuda":
            return None
        dev_idx = (
            device.index
            if device.index is not None
            else torch.accelerator.current_device_index()
        )
        device_sms = self._device_sm_count.get(dev_idx)
        if device_sms is None:
            if not torch.cuda.is_available():
                return None
            device_sms = int(
                torch.cuda.get_device_properties(dev_idx).multi_processor_count
            )
            self._device_sm_count[dev_idx] = device_sms
        return device_sms

    def _comm_op_safe_for_sp_collective_overlap(
        self,
        buf: Any,
        *,
        op: str,
        device: torch.device,
        green_ctx_sms: int | None = None,
    ) -> bool:
        """Verify cooperative RDMA ``op`` ('combine' or 'dispatch') leaves at
        least ``_PCIE_IPC_MAX_BLOCKS`` (64) SMs free for concurrent intra-node
        TP PCIe IPC collectives (`sp_all_gather` / `sp_reduce_scatter`),
        guaranteeing simultaneous SM co-residency and zero AB-BA deadlock."""
        buf_cfg = getattr(buf, "config", None)
        attr = "combine_num_sms" if op == "combine" else "dispatch_num_sms"
        sms_budget = getattr(buf_cfg, attr, None)
        if (
            not isinstance(sms_budget, int)
            or isinstance(sms_budget, bool)
            or sms_budget <= 0
        ):
            return False
        device_sms = self._resolve_device_num_sms(device)
        if device_sms is None:
            # Non-CUDA / mock-CUDA test harness without a physical GPU: apply
            # the SM120 188-SM budget (`<= 124` SMs) conservatively.
            device_sms = 188
        if op == "combine":
            multi_cta_per_sm = (
                getattr(buf, "combine_reduction", None)
                in _NVFP4_LOCAL_PARTIAL_REDUCTIONS
            )
            # `_NVFP4_LOCAL_PARTIAL_REDUCTIONS` combine kernels launch up to
            # 4 CTAs/SM (`__launch_bounds__(256, 4)`), which hardware spreads
            # round-robin across SMs unless confined by a GreenCtx.
            raw_worst_case_sms = (
                min(256, sms_budget * 4) if multi_cta_per_sm else sms_budget
            )
            if green_ctx_sms is not None and green_ctx_sms > 0:
                worst_case_sms = min(raw_worst_case_sms, green_ctx_sms)
            else:
                worst_case_sms = min(device_sms, raw_worst_case_sms)
        else:
            # `dispatch_channels_rank_packet` launches up to 4 CTAs/SM
            # (`__launch_bounds__(256, 4)`), which hardware spreads
            # round-robin across SMs unless confined by a GreenCtx.
            raw_worst_case_sms = min(256, sms_budget * 4)
            if green_ctx_sms is not None and green_ctx_sms > 0:
                worst_case_sms = min(raw_worst_case_sms, green_ctx_sms)
            else:
                worst_case_sms = min(device_sms, raw_worst_case_sms)
        return (worst_case_sms + _PCIE_IPC_MAX_BLOCKS) <= device_sms

    def supports_sync_single_launch(self) -> bool:
        return True

    def supports_token_chunking(self) -> bool:
        return True

    def _disable_compact_dispatch_fallback(self, reason: str) -> None:
        logger.warning_once(
            "VLLM_FLASHINFER_RDMA_COMPACT_PREFILL_DISPATCH=1 %s; falling back "
            "to padded dispatch layout.",
            reason,
        )
        self._compact_dispatch = False
        for cache, key in self._compact_prealloc_entries:
            cache.pop(key, None)
        self._compact_prealloc_entries.clear()
        self._combine_global_scale = None
        self._maybe_preallocate_combine_global_scale()
        self._maybe_preallocate_dispatch_out(self._prealloc_output_dtype)

    def post_init_setup(self, fused_experts: mk.FusedMoEExperts) -> None:
        from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
            BatchedHummingGroupedExperts,
        )

        buf0 = self._buffer(0)
        wire_modes = self._wire_modes(
            buf0,
            fused_experts.quant_config,
            fused_experts.expects_unquantized_inputs,
        )
        if self._compact_dispatch:
            enable_fn = getattr(
                fused_experts, "enable_compact_grouped_contiguous", None
            )
            bf16_deferred_ok = (
                getattr(buf0, "dispatch_dtype", None) == "bf16"
                and fused_experts.expects_unquantized_inputs
            )
            compact_rows = self._compact_rows_for_buf(buf0)
            if not callable(enable_fn):
                self._disable_compact_dispatch_fallback(
                    f"is unsupported by experts class {type(fused_experts).__name__}"
                )
            elif not (any(wire_modes) or bf16_deferred_ok):
                self._disable_compact_dispatch_fallback(
                    "requires wire-format or deferred-quant BF16 dispatch"
                )
            elif compact_rows is None:
                self._disable_compact_dispatch_fallback(
                    "could not resolve compact row capacity from RDMA buffer"
                )
            else:
                enable_fn(compact_rows)

        if not isinstance(fused_experts, BatchedHummingGroupedExperts):
            return
        if any(wire_modes):
            fused_experts.skip_w13_input_quant_workspace = True

    def _maybe_preallocate_low_m_single_wave_dispatch_out(
        self, prealloc_output_dtype: str | None
    ) -> None:
        """Eagerly allocate the persistent dispatch `out=` tuple for the low-M
        1-wave monolithic RDMA handle outside CUDA Graph capture."""
        buf = self._low_m_single_wave_buffer
        if buf is None or prealloc_output_dtype is None:
            return
        buf_num_experts = getattr(buf, "num_experts", None)
        buf_num_ranks = getattr(buf, "num_ranks", self.num_dispatchers_)
        buf_hidden = getattr(buf, "hidden", None)
        buf_device = getattr(buf, "device", None)
        if (
            not isinstance(buf_num_experts, int)
            or isinstance(buf_num_experts, bool)
            or not isinstance(buf_num_ranks, int)
            or isinstance(buf_num_ranks, bool)
            or buf_num_ranks <= 0
            or buf_num_experts <= 0
            or buf_num_experts % buf_num_ranks != 0
            or not isinstance(buf_hidden, int)
            or isinstance(buf_hidden, bool)
            or not isinstance(buf_device, torch.device)
        ):
            return
        if buf_device.type == "cuda" and _is_current_stream_capturing():
            return
        self._get_wave_dispatch_out(
            buf,
            local_experts=buf_num_experts // buf_num_ranks,
            hidden_size=buf_hidden,
            output_dtype=prealloc_output_dtype,
            device=buf_device,
            compact=False,
        )

    def supports_expert_pipeline(self) -> bool:
        return self._expert_pipeline

    def supports_prequantized_input(self) -> bool:
        """Accept pre-quantized MXFP8 rows (`float8_e4m3fn [T, H]` + compact
        UE8M0 scales) directly in `run_expert_pipeline`, in `run_chunk_pipeline`
        (under D18 / hybrid / Kimi-K3 down-proj overlap), and in monolithic
        `_prepare` (under `VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ`)
        when every buffer uses raw MXFP8 RDMA dispatch."""
        # VLLM_PREFILL_QUANT_FUSION
        allow_chunk = getattr(self, "_chunk_pipeline", False) and (
            (envs.VLLM_PREFILL_QUANT_FUSION and envs.VLLM_DSV41_PREFILL_MHC_MXFP8)
            or envs.VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ
        )
        allow_monolithic = (
            not getattr(self, "_expert_pipeline", False)
            and not getattr(self, "_chunk_pipeline", False)
            and envs.VLLM_KIMI_K3_OVERLAP_TOPK_QUANT_WITH_DOWN_PROJ
        )
        extra_bufs: list[Any] = []
        if self._low_m_single_wave_buffer is not None:
            extra_bufs.append(self._low_m_single_wave_buffer)
        if getattr(self, "_hybrid_chunk_pipeline", False):
            extra_bufs.extend(self._chunk_buffers)
        all_bufs = (*self.buffers, *extra_bufs) if extra_bufs else self.buffers
        return (
            (
                getattr(self, "_expert_pipeline", False)
                or allow_chunk
                or allow_monolithic
            )
            and bool(self.buffers)
            and all(
                getattr(b, "dispatch_layout", None) is not None
                and getattr(b, "dispatch_dtype", None) == "raw"
                for b in all_bufs
            )
        )

    def supports_chunk_pipeline(self) -> bool:
        return self._chunk_pipeline

    def supports_chunk_pipeline_capture(self) -> bool:
        if (
            not self._hybrid_chunk_pipeline
            or self._chunk_comm_stream is None
            or envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_ADAPTIVE_CHUNKS
            or envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FIRST_CHUNK_RATIO
            or envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FIRST_CHUNK_MAX_TOKENS
        ):
            return False
        if len(self._chunk_buffers) == 2:
            return True
        # Overlapping D(i+1), MoE(i) and C(i-1) requires independent forward
        # progress for both communication kernels throughout graph replay.
        return (
            len(self._chunk_buffers) == 3
            and self._chunk_comm_disjoint
            and self._chunk_combine_stream is not None
            and self._chunk_moe_stream is not None
            and self._chunk_comm_stream != self._chunk_combine_stream
            and self._chunk_moe_stream != self._chunk_comm_stream
            and self._chunk_moe_stream != self._chunk_combine_stream
        )

    def _buffer_supports_combine_accumulate(self, buf: Any) -> bool:
        if getattr(buf, "combine_reduction", None) == _PLANNED_REDUCTION:
            return False
        buf_type = type(buf)
        cached = self._combine_accumulate_supported_cache.get(buf_type)
        if cached is not None:
            return cached
        combine_fn = getattr(buf, "combine", None)
        if combine_fn is None:
            supported = False
        else:
            try:
                params = inspect.signature(combine_fn).parameters
                supported = "accumulate" in params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
            except (TypeError, ValueError):
                supported = False
        self._combine_accumulate_supported_cache[buf_type] = supported
        return supported

    def supports_expert_pipeline_combine_accumulate(self) -> bool:
        """Whether every expert-pipeline RDMA buffer supports ``combine(...,
        accumulate=True)`` so shared_experts output can be accumulated in place."""
        extra_bufs = [
            b
            for b in (self._pipeline_comm_last_buffer, self._low_m_single_wave_buffer)
            if b is not None
        ]
        all_bufs = (*self.buffers, *extra_bufs) if extra_bufs else self.buffers
        return self._expert_pipeline and all(
            self._buffer_supports_combine_accumulate(b) for b in all_bufs
        )

    def supports_chunk_pipeline_combine_accumulate(self) -> bool:
        """Whether every chunk-pipeline RDMA buffer supports ``combine(...,
        accumulate=True)`` so shared_experts output can be accumulated in place."""
        return self._chunk_pipeline and all(
            self._buffer_supports_combine_accumulate(b) for b in self._chunk_buffers
        )

    def _supports_expert_slice_num_sms(self, fused_experts: Any) -> bool:
        experts_type = type(fused_experts)
        cached = self._expert_slice_num_sms_supported_cache.get(experts_type)
        if cached is not None:
            return cached
        fn = getattr(fused_experts, "apply_expert_slice", None)
        if fn is None:
            supported = False
        else:
            try:
                params = inspect.signature(fn).parameters
                supported = "num_sms" in params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
            except (TypeError, ValueError):
                supported = False
        self._expert_slice_num_sms_supported_cache[experts_type] = supported
        return supported

    def _resolve_expert_pipeline_moe_sms(
        self,
        active_comm_sms: int,
        device: torch.device,
    ) -> int | None:
        """Compute SM cap for MoE0/MoE1 in 2-wave expert pipeline so overlapped
        D1/C0 CTAs are never locked out by persistent Humming CTAs."""
        override = envs.VLLM_FLASHINFER_RDMA_PIPELINE_MOE_SMS
        if override is not None:
            return None if override <= 0 else int(override)
        if active_comm_sms <= 0 or device.type != "cuda":
            return None
        dev_idx = (
            device.index
            if device.index is not None
            else torch.accelerator.current_device_index()
        )
        device_sms = self._device_sm_count.get(dev_idx)
        if device_sms is None:
            device_sms = int(
                torch.cuda.get_device_properties(dev_idx).multi_processor_count
            )
            self._device_sm_count[dev_idx] = device_sms
        target = device_sms - active_comm_sms
        if target >= device_sms:
            return None
        return max(max(1, device_sms // 2), target)

    def _resolve_chunk_moe_sms(
        self,
        chunk_idx: int,
        num_chunks: int,
        full_duplex: bool,
        device: torch.device,
    ) -> int | None:
        """Compute the persistent-CTA SM budget for ``MoE(chunk_idx)``.

        Leaving headroom equal to the concurrently active RDMA comm CTAs
        prevents Humming's 100%-register-file CTAs from locking out
        ``comm_stream`` and avoids 2-wave tail quantization when comm launches
        first.
        """
        override = envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MOE_SMS
        if override is not None:
            return None if override <= 0 else int(override)
        if self._chunk_pipeline_comm_sms is None or device.type != "cuda":
            return None
        disp_sms, comb_sms = self._chunk_pipeline_comm_sms
        if full_duplex:
            if chunk_idx == 0:
                active_comm_sms = disp_sms
            elif chunk_idx == num_chunks - 1:
                active_comm_sms = comb_sms
            else:
                active_comm_sms = disp_sms + comb_sms
        else:
            if chunk_idx == 0:
                active_comm_sms = disp_sms
            elif chunk_idx == num_chunks - 1:
                active_comm_sms = comb_sms
            else:
                active_comm_sms = max(disp_sms, comb_sms)
        if active_comm_sms <= 0:
            return None
        dev_idx = (
            device.index
            if device.index is not None
            else torch.accelerator.current_device_index()
        )
        device_sms = self._device_sm_count.get(dev_idx)
        if device_sms is None:
            device_sms = int(
                torch.cuda.get_device_properties(dev_idx).multi_processor_count
            )
            self._device_sm_count[dev_idx] = device_sms
        target = device_sms - active_comm_sms
        if target >= device_sms:
            return None
        return max(max(1, device_sms // 2), target)

    def _resolve_chunk_w13_w2_sms(
        self,
        chunk_idx: int,
        num_chunks: int,
        full_duplex: bool,
        device: torch.device,
    ) -> tuple[int | None, int | None]:
        override = envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_MOE_SMS
        if (
            override is not None
            or full_duplex
            or self._chunk_pipeline_comm_sms is None
            or device.type != "cuda"
        ):
            sms = self._resolve_chunk_moe_sms(
                chunk_idx, num_chunks, full_duplex, device
            )
            return sms, sms
        disp_sms, comb_sms = self._chunk_pipeline_comm_sms
        dev_idx = (
            device.index
            if device.index is not None
            else torch.accelerator.current_device_index()
        )
        device_sms = self._device_sm_count.get(dev_idx)
        if device_sms is None:
            device_sms = int(
                torch.cuda.get_device_properties(dev_idx).multi_processor_count
            )
            self._device_sm_count[dev_idx] = device_sms

        def _cap(active: int) -> int | None:
            if active <= 0:
                return None
            target = device_sms - active
            return (
                None if target >= device_sms else max(max(1, device_sms // 2), target)
            )

        if chunk_idx == 0:
            return _cap(disp_sms), _cap(disp_sms)
        w13_sms = _cap(comb_sms)
        w2_sms = None if chunk_idx == num_chunks - 1 else _cap(disp_sms)
        return w13_sms, w2_sms

    def _ensure_chunk_events(self, num_chunks: int) -> None:
        while len(self._ev_chunk_d) < num_chunks:
            self._ev_chunk_d.append(torch.cuda.Event(enable_timing=False))
            self._ev_chunk_moe.append(torch.cuda.Event(enable_timing=False))
            self._ev_chunk_c.append(torch.cuda.Event(enable_timing=False))

    def _use_pipeline_cuda_streams(self, tensor: torch.Tensor) -> bool:
        return (
            tensor.is_cuda
            and self._pipeline_comm_stream is not None
            and not torch.cuda.is_current_stream_capturing()
        )

    def _use_chunk_pipeline_cuda_streams(self, tensor: torch.Tensor) -> bool:
        return (
            tensor.is_cuda
            and self._chunk_comm_stream is not None
            and (
                not torch.cuda.is_current_stream_capturing()
                or self.supports_chunk_pipeline_capture()
            )
        )

    def _buf_supports_compact_dispatch(self, buf: Any) -> bool:
        buf_type = type(buf)
        cached = self._compact_dispatch_supported_cache.get(buf_type)
        if cached is not None:
            return cached
        dispatch_fn = getattr(buf, "dispatch", None)
        if dispatch_fn is None:
            supported = False
        else:
            try:
                params = inspect.signature(dispatch_fn).parameters
                supported = "compact" in params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
            except (TypeError, ValueError):
                supported = False
        self._compact_dispatch_supported_cache[buf_type] = supported
        return supported

    def _compact_rows_for_buf(
        self, buf: Any, *, top_k: int | None = None
    ) -> int | None:
        num_experts = getattr(buf, "num_experts", None)
        num_ranks = getattr(buf, "num_ranks", self.num_dispatchers_)
        max_k = self.runtime_max_rdma_top_k()
        raw_top_k = max(self._experts_per_token or 0, top_k or 0)
        eff_top_k = min(raw_top_k, max_k) if raw_top_k > 0 else 0
        if (
            not isinstance(num_experts, int)
            or isinstance(num_experts, bool)
            or not isinstance(num_ranks, int)
            or isinstance(num_ranks, bool)
            or num_experts <= 0
            or num_ranks <= 0
            or num_experts % num_ranks != 0
            or not (1 <= eff_top_k <= max_k)
        ):
            return None
        return self.compact_output_rows(
            num_experts=num_experts,
            world_size=num_ranks,
            capacity=self._resolve_buf_capacity(buf),
            top_k=eff_top_k,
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
        buf_num_experts = getattr(buf, "num_experts", num_experts)
        num_ranks = getattr(buf, "num_ranks", self.num_dispatchers_)
        if (
            not isinstance(buf_num_experts, int)
            or isinstance(buf_num_experts, bool)
            or not isinstance(num_ranks, int)
            or isinstance(num_ranks, bool)
            or buf_num_experts <= 0
            or num_ranks <= 0
            or buf_num_experts % num_ranks != 0
        ):
            return None
        return self._get_wave_dispatch_out(
            buf,
            local_experts=buf_num_experts // num_ranks,
            hidden_size=hidden_size,
            output_dtype=output_dtype,
            device=device,
            raw_x=raw_x,
            raw_scales=raw_scales,
        )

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
        compact: bool | None = None,
        top_k: int | None = None,
        recv_payload_slot: int | None = None,
    ) -> tuple[torch.Tensor, ...] | None:
        """Return persistent 5-tensor (padded) or 6-tensor (compact) dispatch
        output buffers for `buf`.

        Allocated on `compute_stream` and shared across all MoE layers using
        the same RDMA buffer handle, sized strictly from `buf`'s fixed
        (chunk-capped) per-rank capacity.
        """
        if not self._supports_dispatch_out(buf):
            return None
        precision = getattr(buf, "dispatch_dtype", None)
        if not isinstance(precision, str):
            return None
        layout = getattr(buf, "dispatch_layout", None)
        is_raw = layout is not None and precision == "raw"
        num_ranks = getattr(buf, "num_ranks", self.num_dispatchers_)
        capacity = self._resolve_buf_capacity(buf)
        hidden = int(getattr(buf, "hidden", hidden_size))
        cap = num_ranks * capacity
        use_compact = self._compact_dispatch if compact is None else bool(compact)
        if use_compact:
            max_k = self.runtime_max_rdma_top_k()
            raw_top_k = max(self._experts_per_token or 0, top_k or 0)
            eff_top_k = min(raw_top_k, max_k) if raw_top_k > 0 else 0
            if not (1 <= eff_top_k <= max_k):
                return None
            compact_rows = self.compact_output_rows(
                num_experts=local_experts * num_ranks,
                world_size=num_ranks,
                capacity=capacity,
                top_k=eff_top_k,
            )
            prefix: tuple[int, ...] = (compact_rows,)
        else:
            prefix = (local_experts, cap)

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
                dtype = raw_x.dtype
                if scale_bytes > 0:
                    if raw_scales is None:
                        return None
                    scale_shape = tuple(raw_scales.shape[1:])
                    scale_dtype = raw_scales.dtype
                else:
                    scale_shape = (0,)
                    scale_dtype = torch.uint8
            elif (
                data_bytes == hidden
                and scale_bytes == hidden // 32
                and hidden % 128 == 0
            ):
                data_shape = (hidden,)
                dtype = torch.float8_e4m3fn
                scale_shape = (hidden // 128,)
                scale_dtype = torch.int32
            else:
                data_shape = (data_bytes,)
                dtype = torch.uint8
                scale_shape = (scale_bytes,) if scale_bytes > 0 else (0,)
                scale_dtype = torch.uint8
        elif layout is None and precision in ("bf16", "fp8", "nvfp4"):
            dequantize = output_dtype == "bf16" and precision != "bf16"
            if use_compact and dequantize:
                return None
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
        shapes_list: list[tuple[int, ...]] = [
            (*prefix, hidden) if dequantize else (*prefix, *data_shape),
            (*prefix, 0) if dequantize else (*prefix, *scale_shape),
            (local_experts,),
            prefix,
            (local_experts, self.num_dispatchers_),
        ]
        dtypes_list: list[torch.dtype] = [
            torch.bfloat16 if dequantize else dtype,
            torch.uint8 if dequantize else scale_dtype,
            torch.int32,
            torch.int32,
            torch.int64,
        ]
        if use_compact:
            shapes_list.append((local_experts + 1,))
            dtypes_list.append(torch.int32)
        shapes = tuple(shapes_list)
        dtypes = tuple(dtypes_list)
        buf_device = getattr(buf, "device", None)
        target_device = buf_device if isinstance(buf_device, torch.device) else device
        cache = self._resolve_dispatch_out_cache(buf)
        capturing = target_device.type == "cuda" and _is_current_stream_capturing()
        if recv_payload_slot is not None and use_compact:
            payload_key = (
                "__fd_recv_payload__",
                int(recv_payload_slot),
                shapes[:2],
                dtypes[:2],
                target_device,
            )
            meta_key = (
                "__fd_recv_meta__",
                id(buf),
                shapes[2:],
                dtypes[2:],
                target_device,
            )
            payload_pair = cache.get(payload_key)
            if payload_pair is None:
                payload_pair = tuple(
                    torch.empty(shape, dtype=dt, device=target_device)
                    for shape, dt in zip(shapes[:2], dtypes[:2], strict=True)
                )
                if not capturing:
                    cache[payload_key] = payload_pair
                    self._compact_prealloc_entries.append((cache, payload_key))
            meta_tuple = cache.get(meta_key)
            if meta_tuple is None:
                meta_tuple = tuple(
                    torch.empty(shape, dtype=dt, device=target_device)
                    for shape, dt in zip(shapes[2:], dtypes[2:], strict=True)
                )
                if not capturing:
                    cache[meta_key] = meta_tuple
                    self._compact_prealloc_entries.append((cache, meta_key))
            return (*payload_pair, *meta_tuple)

        key = (id(buf), shapes, dtypes, target_device)
        cached = cache.get(key)
        if cached is not None:
            return cached

        # Hybrid chunks and expert waves are mutually exclusive. Keep the two
        # in-flight waves on distinct slots and reuse only matching padded layouts.
        outputs = None
        if (
            self._hybrid_chunk_pipeline
            and not use_compact
            and len(self.buffers) == 2
            and len(self._chunk_buffers) in (2, 3)
        ):
            for i, wave in enumerate(self.buffers):
                if buf is not wave:
                    continue
                chunk = self._chunk_buffers[i]
                total = getattr(chunk, "num_experts", None)
                if not isinstance(total, int) or total % num_ranks:
                    break
                full_experts = total // num_ranks
                full_shapes = tuple((full_experts, *s[1:]) for s in shapes)
                full_key = (id(chunk), full_shapes, dtypes, target_device)
                full = self._resolve_dispatch_out_cache(chunk).get(full_key)
                if full is not None and local_experts <= full_experts:
                    outputs = tuple(t[:local_experts] for t in full)
                break
        if outputs is None:
            outputs = tuple(
                torch.empty(shape, dtype=dt, device=target_device)
                for shape, dt in zip(shapes, dtypes, strict=True)
            )
        if not capturing:
            cache[key] = outputs
            if use_compact:
                self._compact_prealloc_entries.append((cache, key))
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

    def _ensure_wave_events(self, num_waves: int) -> None:
        while len(self._ev_wave_d) < num_waves:
            self._ev_wave_d.append(torch.cuda.Event(enable_timing=False))
            self._ev_wave_moe.append(torch.cuda.Event(enable_timing=False))
            self._ev_wave_c.append(torch.cuda.Event(enable_timing=False))
        if num_waves >= 2:
            self._ev_d0_done = self._ev_wave_d[0]
            self._ev_d1_done = self._ev_wave_d[1]
            self._ev_moe0_done = self._ev_wave_moe[0]
            self._ev_moe1_done = self._ev_wave_moe[1]
            self._ev_c0_done = self._ev_wave_c[0]
            self._ev_c1_done = self._ev_wave_c[1]

    def _allocate_n_wave_pipeline_buffers(
        self,
        fused_experts: mk.FusedMoEExpertsModular,
        *,
        in_dtype: torch.dtype,
        device: torch.device,
        num_tokens: int,
        top_k: int,
        activation: MoEActivation,
        wave_local_experts: int,
        num_waves: int,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
        """Allocate zero-aliasing workspace & per-wave expert_out buffers.

        - N == 2: 3 simultaneous slots (`common_ws13`, `workspace2`,
          `expert_out_0`); `expert_out_1` safely aliases `common_ws13`.
        - N >= 3: 4 simultaneous slots (`common_ws13`, `workspace2`,
          `expert_out_0`, `expert_out_1`); intermediate waves `w < N-1`
          ping-pong `expert_out_0 / expert_out_1` (disjoint from `ws13`/`ws2`),
          and the final wave `w == N-1` aliases `common_ws13` so `MoE(N-1)`
          never stalls waiting on `C(N-3)`.
        """
        if num_waves == 2:
            ws13, ws2, eo0, eo1 = self._allocate_pipeline_buffers(
                fused_experts,
                in_dtype=in_dtype,
                device=device,
                num_tokens=num_tokens,
                top_k=top_k,
                activation=activation,
                half_local_experts=wave_local_experts,
            )
            return ws13, ws2, (eo0, eo1)
        ws13_shape, ws2_shape, expert_out_shape = (
            fused_experts.workspace_shapes_for_expert_slice(
                num_tokens, top_k, activation, wave_local_experts
            )
        )
        ws_dtype = fused_experts.workspace_dtype(in_dtype)
        common_size = max(1, math.prod(ws13_shape), math.prod(expert_out_shape))
        if current_platform.is_cpu() or device.type == "cpu":
            common_ws13 = torch.empty((common_size,), dtype=ws_dtype, device=device)
            workspace2 = torch.empty(ws2_shape, dtype=ws_dtype, device=device)
            expert_out_0 = torch.empty(expert_out_shape, dtype=ws_dtype, device=device)
            expert_out_1 = torch.empty(expert_out_shape, dtype=ws_dtype, device=device)
        else:
            common_ws13, workspace2, expert_out_0, expert_out_1 = (
                current_workspace_manager().get_simultaneous(
                    ((common_size,), ws_dtype),
                    (ws2_shape, ws_dtype),
                    (expert_out_shape, ws_dtype),
                    (expert_out_shape, ws_dtype),
                )
            )
        workspace13 = _resize_cache(common_ws13, ws13_shape)
        expert_out_last = _resize_cache(common_ws13, expert_out_shape)
        return workspace13, workspace2, (expert_out_0, expert_out_1, expert_out_last)

    def _resolve_wave_local_counts(
        self, local_num_experts: int, global_num_experts: int
    ) -> tuple[int, ...]:
        num_waves = len(self.buffers)
        if num_waves < 2:
            raise ValueError(f"Expert pipeline requires >= 2 waves, got {num_waves}.")
        if self._pipeline_wave_local_counts is not None:
            counts = self._pipeline_wave_local_counts
            if (
                len(counts) == num_waves
                and sum(counts) == local_num_experts
                and sum(c * self.num_dispatchers_ for c in counts) == global_num_experts
            ):
                return counts
        inferred: list[int] = []
        for b in self.buffers:
            bne = getattr(b, "num_experts", None)
            if (
                isinstance(bne, int)
                and not isinstance(bne, bool)
                and bne > 0
                and bne % self.num_dispatchers_ == 0
            ):
                inferred.append(bne // self.num_dispatchers_)
        if (
            len(inferred) == num_waves
            and sum(inferred) == local_num_experts
            and sum(c * self.num_dispatchers_ for c in inferred) == global_num_experts
        ):
            return tuple(inferred)
        if local_num_experts % num_waves != 0 or global_num_experts % num_waves != 0:
            raise ValueError(
                f"Expert pipeline with {num_waves} waves requires local_num_experts "
                f"({local_num_experts}) and global_num_experts ({global_num_experts}) "
                f"divisible by {num_waves} or explicit per-wave counts."
            )
        return (local_num_experts // num_waves,) * num_waves

    def _get_combine_stage_outs(
        self,
        *,
        num_stages: int,
        num_tokens: int,
        hidden_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, ...]:
        """Return `num_stages` persistent contiguous `[num_tokens, hidden_size]`
        BF16 staging views from the shared per-device cache (zero allocations
        during CUDA Graph capture/replay)."""
        if num_stages <= 0:
            return ()
        cache = self._pipeline_dispatch_out_cache
        key = (
            "__combine_stage__",
            str(device),
            dtype,
            hidden_size,
            self.max_tokens_per_rank,
        )
        entry = cache.get(key)
        buf = entry[0] if entry is not None and len(entry) == 1 else None
        if (
            buf is None
            or buf.shape[0] < num_stages
            or buf.shape[1] < max(num_tokens, self.max_tokens_per_rank)
            or buf.shape[2] != hidden_size
            or buf.dtype != dtype
            or buf.device != device
        ):
            alloc_stages = max(num_stages, max(1, len(self.buffers) - 1))
            alloc_tokens = max(num_tokens, self.max_tokens_per_rank)
            buf = torch.empty(
                (alloc_stages, alloc_tokens, hidden_size),
                dtype=dtype,
                device=device,
            )
            cache[key] = (buf,)
        return tuple(buf[i, :num_tokens] for i in range(num_stages))

    def _maybe_preallocate_combine_stage_outs(self) -> None:
        if not self._expert_pipeline or _unchain_combine_mode() == "off":
            return
        buf0 = self.buffers[0]
        hidden = getattr(buf0, "hidden", None)
        device = getattr(buf0, "device", None)
        if (
            not isinstance(hidden, int)
            or isinstance(hidden, bool)
            or hidden <= 0
            or not isinstance(device, torch.device)
        ):
            return
        if device.type == "cuda" and _is_current_stream_capturing():
            return
        num_stages = max(1, len(self.buffers) - 1)
        self._get_combine_stage_outs(
            num_stages=num_stages,
            num_tokens=self.max_tokens_per_rank,
            hidden_size=hidden,
            dtype=torch.bfloat16,
            device=device,
        )

    def _consume_precomputed_wave_ids(
        self, topk_ids: torch.Tensor, num_waves: int
    ) -> tuple[torch.Tensor, ...] | None:
        # VLLM_DSV4_FUSED_TOPK_EPLB_SPLIT: reuse pre-split wave ids from fused router
        pre = getattr(self, "_precomputed_wave_ids", None)
        if pre is None:
            return None
        full_topk, waves_buf = pre
        if waves_buf.shape[0] != num_waves or waves_buf.shape[2] != topk_ids.shape[1]:
            return None
        if topk_ids is full_topk:
            return tuple(waves_buf[w] for w in range(num_waves))
        if (
            topk_ids.device == full_topk.device
            and topk_ids.dtype == full_topk.dtype
            and topk_ids.stride() == full_topk.stride()
        ):
            row_bytes = full_topk.stride(0) * full_topk.element_size()
            delta = topk_ids.data_ptr() - full_topk.data_ptr()
            if row_bytes > 0 and delta >= 0 and delta % row_bytes == 0:
                start = delta // row_bytes
                end = start + topk_ids.shape[0]
                if end <= full_topk.shape[0]:
                    return tuple(waves_buf[w, start:end] for w in range(num_waves))
        return None

    def _supports_expert_slice_stride(self, fused_experts: Any) -> bool:
        experts_type = type(fused_experts)
        cached = self._expert_slice_stride_supported_cache.get(experts_type)
        if cached is not None:
            return cached
        fn = getattr(fused_experts, "workspace_shapes_for_expert_slice", None)
        if fn is None:
            supported = False
        else:
            try:
                params = inspect.signature(fn).parameters
                supported = "max_tokens_per_expert" in params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
            except (TypeError, ValueError):
                supported = False
        self._expert_slice_stride_supported_cache[experts_type] = supported
        return supported

    def _should_use_low_m_single_wave(
        self, num_tokens: int, *, defer_ready_rows: int = 0
    ) -> bool:
        """Rank-uniform decision for the low-M 1-wave monolithic RDMA bypass.

        All DP/EP ranks must agree so no rank enters monolithic dispatch while a
        peer enters N-wave dispatch:
          - During CUDA Graph capture, every DP rank captures the same bucket
            size, so static `num_tokens <= max_tok` agrees across all ranks.
          - On eager steps with `DPMetadata`, every rank reads the synchronized
            `dp_metadata.num_tokens_across_dp_cpu.max()`.
        """
        max_tok = self._low_m_single_wave_max_tokens
        if (
            self._low_m_single_wave_buffer is None
            or max_tok <= 0
            or defer_ready_rows > 0
            or num_tokens > max_tok
        ):
            return False
        if _is_current_stream_capturing():
            return True
        if is_forward_context_available():
            dp_meta = get_forward_context().dp_metadata
            if dp_meta is not None:
                dp_tokens = getattr(dp_meta, "num_tokens_across_dp_cpu", None)
                if dp_tokens is not None:
                    return int(dp_tokens.max()) <= max_tok
        return True

    def _allocate_single_wave_buffers(
        self,
        fused_experts: mk.FusedMoEExpertsModular,
        *,
        in_dtype: torch.dtype,
        device: torch.device,
        num_tokens: int,
        top_k: int,
        activation: MoEActivation,
        local_num_experts: int,
        max_tokens_per_expert: int,
        hidden_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Allocate 2-slot workspaces for the low-M 1-wave monolithic path.

        Since only one wave runs, `expert_out` safely aliases `common_ws13`."""
        if self._supports_expert_slice_stride(fused_experts):
            ws13_shape, ws2_shape, expert_out_shape = (
                fused_experts.workspace_shapes_for_expert_slice(
                    num_tokens,
                    top_k,
                    activation,
                    local_num_experts,
                    max_tokens_per_expert=max_tokens_per_expert,
                )
            )
        else:
            ws13_shape, ws2_shape, expert_out_shape = (
                fused_experts.workspace_shapes_for_expert_slice(
                    num_tokens, top_k, activation, local_num_experts
                )
            )
            if (
                len(expert_out_shape) == 3
                and expert_out_shape[1] != max_tokens_per_expert
            ):
                expert_out_shape = (
                    local_num_experts,
                    max_tokens_per_expert,
                    hidden_size,
                )
        ws_dtype = fused_experts.workspace_dtype(in_dtype)
        common_size = max(1, math.prod(ws13_shape), math.prod(expert_out_shape))
        if current_platform.is_cpu() or device.type == "cpu":
            common_ws13 = torch.empty((common_size,), dtype=ws_dtype, device=device)
            workspace2 = torch.empty(ws2_shape, dtype=ws_dtype, device=device)
        else:
            common_ws13, workspace2 = current_workspace_manager().get_simultaneous(
                ((common_size,), ws_dtype),
                (ws2_shape, ws_dtype),
            )
        workspace13 = _resize_cache(common_ws13, ws13_shape)
        expert_out = _resize_cache(common_ws13, expert_out_shape)
        return workspace13, workspace2, expert_out

    def _run_low_m_single_wave(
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
        shared_experts: SharedExperts | None,
        shared_experts_input: SharedExpertsInput | None,
        accumulate_shared_output: bool | None,
        allow_split_shared_experts: bool,
        merge_shared_into_output: bool,
        defer_output: torch.Tensor | None,
        a1_scale: torch.Tensor | None,
        act_dtype: torch.dtype,
        prequantized_mxfp8: bool,
    ) -> torch.Tensor:
        """Execute 1-wave monolithic full-E RDMA dispatch -> MoE -> combine at
        low M (`num_tokens <= low_m_single_wave_max_tokens`), avoiding 2-wave
        `split_wave_counts_topk_ids` and halving RDMA RTTs on full primary SMs."""
        buf = self._low_m_single_wave_buffer
        assert buf is not None
        hidden_size = a1.size(1)
        quant_config = fused_experts.quant_config
        defer_input_quant = fused_experts.expects_unquantized_inputs

        x_in = a1.contiguous()
        dispatch_topk_ids = (
            self._map_global_to_physical_ids(topk_ids).to(torch.int32).contiguous()
        )
        weights_f32 = topk_weights.to(torch.float32).contiguous()

        dispatch_dtype = buf.dispatch_dtype
        wire_mxfp8, wire_fp8 = self._wire_modes(buf, quant_config, defer_input_quant)
        x_mxfp8: torch.Tensor | None = None
        x_mxfp8_scales: torch.Tensor | None = None
        if prequantized_mxfp8:
            if not wire_mxfp8:
                raise ValueError(
                    "Pre-quantized MXFP8 input requires raw MXFP8 RDMA dispatch "
                    "on the low-M single-wave buffer."
                )
            assert a1_scale is not None
            x_mxfp8 = x_in
            x_mxfp8_scales = _pack_mxfp8_scales_int32(a1_scale, a1.size(0), hidden_size)
        elif wire_mxfp8:
            x_mxfp8, x_mxfp8_scales = _quantize_mxfp8_packed(x_in)
        planned = self._is_planned_reduction(buf)

        # Consume per-layer thread-local overlap hooks so nothing leaks.
        _pop_engram_sms = globals().get("pop_pending_engram_moe_sms_reserve")
        if callable(_pop_engram_sms):
            _pop_engram_sms()
        _pop_mhc = globals().get("pop_pending_mhc_coefficients")
        pending_mhc = _pop_mhc() if callable(_pop_mhc) else None
        _has_post_moe1_ovl = (
            getattr(_PENDING_POST_MOE1_OVERLAP, "pending", None) is not None
        )

        # Primary-context high-priority stream for 64-SM monolithic D/C
        # (never a small GreenCtx comm stream that would fail cooperative launch).
        comm_stream = self._pipeline_last_combine_stream if a1.is_cuda else None
        use_cuda_streams = a1.is_cuda and comm_stream is not None
        compute_stream = current_stream() if use_cuda_streams else None
        moe_stream = (
            self._pipeline_moe_stream
            if use_cuda_streams and self._pipeline_moe_stream is not None
            else compute_stream
        )
        use_moe_green_stream = (
            use_cuda_streams
            and moe_stream is not None
            and moe_stream is not compute_stream
        )

        se_input: SharedExpertsInput | None = None
        if shared_experts is not None:
            assert shared_experts_input is not None
            se_input = shared_experts_input
            if (
                x_mxfp8 is not None
                and x_mxfp8_scales is not None
                and se_input is a1
                and a1.size(0) > _SHARED_EXPERT_PREQUANT_MIN_ROWS
                and getattr(
                    getattr(
                        getattr(shared_experts, "_layer", None),
                        "gate_up_proj",
                        None,
                    ),
                    "prequantized_input",
                    False,
                )
            ):
                se_input = QuantizedActivation(
                    x_mxfp8,
                    x_mxfp8_scales.view(torch.uint8),
                    act_dtype,
                    a1.shape,
                    kMxfp8Dynamic,
                )
        se_num_tokens = (
            int(se_input.orig_shape[0])
            if isinstance(se_input, QuantizedActivation)
            else (int(se_input.shape[0]) if se_input is not None else -1)
        )
        se_is_sp_sharded = bool(
            shared_experts is not None
            and getattr(
                getattr(shared_experts, "_layer", None),
                "shard_sequence_parallel",
                False,
            )
        )
        can_split_shared_experts = (
            envs.VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS
            and allow_split_shared_experts
            and not torch.compiler.is_compiling()
            and shared_experts is not None
            and se_input is not None
            and se_num_tokens == a1.size(0)
            and hasattr(shared_experts, "supports_split_forward")
            and (not se_is_sp_sharded or self._expert_pipeline_allow_sp_sharded_shared)
            and shared_experts.supports_split_forward(
                se_input, allow_sp_sharded=se_is_sp_sharded
            )
        )
        low_m_disp_sp_safe = (
            True
            if not se_is_sp_sharded
            else self._comm_op_safe_for_sp_collective_overlap(
                buf, op="dispatch", device=a1.device, green_ctx_sms=None
            )
        )
        low_m_comb_sp_safe = (
            True
            if not se_is_sp_sharded
            else self._comm_op_safe_for_sp_collective_overlap(
                buf, op="combine", device=a1.device, green_ctx_sms=None
            )
        )
        split_shared_overlap = (
            can_split_shared_experts
            and use_cuda_streams
            and not _has_post_moe1_ovl
            and low_m_disp_sp_safe
            and low_m_comb_sp_safe
        )

        d0_first_mode = _dispatch_before_shared_mode()
        run_shared_on_moe_stream = (
            use_cuda_streams
            and use_moe_green_stream
            and shared_experts is not None
            and not se_is_sp_sharded
            and (
                d0_first_mode == "always"
                or (
                    d0_first_mode == "auto"
                    and a1.size(0) <= _SHARED_ON_MOE_STREAM_MAX_TOKENS
                )
            )
        )

        low_m_cap = self._resolve_buf_capacity(buf)
        max_tokens_per_expert = self.num_dispatchers_ * low_m_cap
        dispatch_out = self._get_wave_dispatch_out(
            buf,
            local_experts=local_num_experts,
            hidden_size=hidden_size,
            output_dtype="wire",
            device=a1.device,
            raw_x=x_mxfp8 if wire_mxfp8 else None,
            raw_scales=x_mxfp8_scales if wire_mxfp8 else None,
            compact=False,
        )
        global_scale = (
            self._get_combine_global_scale_for_shape(
                (local_num_experts, max_tokens_per_expert, 1), a1.device
            )
            if not planned and self._needs_combine_global_scale(buf)
            else None
        )

        if use_cuda_streams:
            assert compute_stream is not None
            assert comm_stream is not None
            if self._ev_prep_done is None:
                self._ev_prep_done = torch.cuda.Event(enable_timing=False)
            if self._ev_moe_entry is None:
                self._ev_moe_entry = torch.cuda.Event(enable_timing=False)
            self._ensure_wave_events(1)
            self._ev_prep_done.record(compute_stream)
            for _t in (
                x_in,
                x_mxfp8,
                x_mxfp8_scales,
                a1_scale,
                weights_f32,
                dispatch_topk_ids,
            ):
                self._record_stream(_t, comm_stream)

        def _dispatch_full() -> Any:
            w_weights = weights_f32 if planned else None
            if wire_mxfp8:
                assert x_mxfp8 is not None and x_mxfp8_scales is not None
                return self._dispatch(
                    buf,
                    x_mxfp8,
                    dispatch_topk_ids,
                    dispatch_out,
                    x_mxfp8_scales,
                    w_weights,
                )
            return self._dispatch(
                buf, x_in, dispatch_topk_ids, dispatch_out, None, w_weights
            )

        # If SP-sharded shared_experts cannot safely overlap with monolithic
        # dispatch (e.g. 64-SM primary dispatch leaves < 64 SMs free), run it
        # sequentially on compute_stream BEFORE launching dispatch.
        shared_ran_before_dispatch = False
        if (
            shared_experts is not None
            and se_is_sp_sharded
            and use_cuda_streams
            and not low_m_disp_sp_safe
        ):
            assert se_input is not None
            assert compute_stream is not None
            assert self._ev_prep_done is not None
            shared_experts(
                se_input,
                SharedExpertsOrder.MK_INTERNAL_OVERLAPPED,
            )
            # Re-record _ev_prep_done after SP-sharded shared_experts finishes
            # so comm_stream cannot launch dispatch concurrently with its TP
            # PCIe IPC collectives.
            self._ev_prep_done.record(compute_stream)
            shared_ran_before_dispatch = True

        # 1. Enqueue 1 monolithic dispatch on primary comm_stream (or inline).
        if use_cuda_streams:
            assert comm_stream is not None
            assert self._ev_prep_done is not None
            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(self._ev_prep_done)
                d_res = _dispatch_full()
                self._ev_wave_d[0].record(comm_stream)
        else:
            d_res = _dispatch_full()

        # 2. Overlap shared_experts inside dispatch window.
        shared_mid: SharedExpertsInput | None = None
        if shared_experts is not None and not shared_ran_before_dispatch:
            assert se_input is not None
            if split_shared_overlap:
                if run_shared_on_moe_stream:
                    assert moe_stream is not None
                    assert self._ev_prep_done is not None
                    assert self._ev_moe_entry is not None
                    _record_shared_experts_input_stream(
                        self._record_stream, se_input, moe_stream
                    )
                    with torch.cuda.stream(moe_stream):
                        moe_stream.wait_event(self._ev_prep_done)
                        shared_mid = shared_experts.forward_gate_up_act(
                            se_input,
                            SharedExpertsOrder.MK_INTERNAL_OVERLAPPED,
                        )
                        self._ev_moe_entry.record(moe_stream)
                    if compute_stream is not None and shared_mid is not None:
                        _record_shared_experts_input_stream(
                            self._record_stream, shared_mid, compute_stream
                        )
                else:
                    shared_mid = shared_experts.forward_gate_up_act(
                        se_input,
                        SharedExpertsOrder.MK_INTERNAL_OVERLAPPED,
                        allow_sp_sharded=se_is_sp_sharded,
                    )
            elif run_shared_on_moe_stream:
                assert moe_stream is not None
                assert self._ev_prep_done is not None
                assert self._ev_moe_entry is not None
                _record_shared_experts_input_stream(
                    self._record_stream, se_input, moe_stream
                )
                with torch.cuda.stream(moe_stream):
                    moe_stream.wait_event(self._ev_prep_done)
                    shared_experts(
                        se_input,
                        SharedExpertsOrder.MK_INTERNAL_OVERLAPPED,
                    )
                    self._ev_moe_entry.record(moe_stream)
            else:
                shared_experts(
                    se_input,
                    SharedExpertsOrder.MK_INTERNAL_OVERLAPPED,
                )

        want_accumulate_shared = (
            (
                getattr(self, "_expert_pipeline_accumulate_shared_output", False)
                and envs.VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ACCUMULATE_SHARED
            )
            if accumulate_shared_output is None
            else accumulate_shared_output
        )
        combine_out = output
        c0_accumulate = False
        if (
            not split_shared_overlap
            and want_accumulate_shared
            and shared_experts is not None
            and self._buffer_supports_combine_accumulate(buf)
        ):
            ready_shared = shared_experts.pop_ready_output()
            if ready_shared is not None:
                if (
                    ready_shared.shape == output.shape
                    and ready_shared.dtype == output.dtype
                    and ready_shared.device == output.device
                    and ready_shared.is_contiguous()
                    and ready_shared.data_ptr() != a1.data_ptr()
                ):
                    combine_out = ready_shared
                    c0_accumulate = True
                    if run_shared_on_moe_stream and compute_stream is not None:
                        self._record_stream(ready_shared, compute_stream)
                else:
                    shared_experts.restore_output(ready_shared)
        if (
            run_shared_on_moe_stream
            and shared_experts is not None
            and not c0_accumulate
            and compute_stream is not None
        ):
            se_out_list = getattr(shared_experts, "_output", None)
            se_idx = getattr(shared_experts, "_output_idx", 0)
            if (
                isinstance(se_out_list, list)
                and 0 <= se_idx < len(se_out_list)
                and se_out_list[se_idx] is not None
            ):
                self._record_stream(se_out_list[se_idx], compute_stream)

        if pending_mhc is not None:
            if use_cuda_streams:
                assert compute_stream is not None
                assert self._ev_moe_entry is not None
                if not run_shared_on_moe_stream:
                    self._ev_moe_entry.record(compute_stream)
                pending_mhc(self._ev_moe_entry)
            else:
                pending_mhc(None)

        stride_m = (
            int(d_res.data.shape[1])
            if d_res.data.dim() == 3
            else max_tokens_per_expert
        )
        workspace13, workspace2, expert_out = self._allocate_single_wave_buffers(
            fused_experts,
            in_dtype=act_dtype,
            device=a1.device,
            num_tokens=a1.size(0),
            top_k=topk_ids.size(1),
            activation=activation,
            local_num_experts=local_num_experts,
            max_tokens_per_expert=stride_m,
            hidden_size=hidden_size,
        )

        # 3. Single full-E Humming GEMM on compute_stream (full primary SMs).
        if use_cuda_streams:
            assert compute_stream is not None
            if run_shared_on_moe_stream:
                assert self._ev_moe_entry is not None
                compute_stream.wait_event(self._ev_moe_entry)
            compute_stream.wait_event(self._ev_wave_d[0])
        a1q, a1q_scale = self._postprocess_recv(
            d_res.data,
            d_res.scales,
            d_res.counts,
            quant_config,
            defer_input_quant,
            dispatch_dtype,
            wire_fp8,
            wire_mxfp8,
        )
        fused_experts.apply_expert_slice(
            output=expert_out,
            hidden_states=a1q,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=dispatch_topk_ids,
            activation=activation,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            a1q_scale=a1q_scale,
            a2_scale=fused_experts.a2_scale,
            workspace13=workspace13,
            workspace2=workspace2,
            expert_tokens_meta=mk.ExpertTokensMetadata(
                expert_num_tokens=d_res.counts,
                expert_num_tokens_cpu=None,
            ),
            apply_router_weight_on_input=False,
            expert_start=0,
            expert_end=local_num_experts,
        )

        # 4. Single monolithic combine on primary comm_stream (or inline).
        routing = (dispatch_topk_ids, weights_f32, global_scale)
        if use_cuda_streams:
            assert compute_stream is not None
            assert comm_stream is not None
            self._ev_wave_moe[0].record(compute_stream)
            self._record_stream(expert_out, comm_stream)
            self._record_stream(combine_out, comm_stream)
            self._record_stream(dispatch_topk_ids, comm_stream)
            self._record_stream(weights_f32, comm_stream)
            plan_obj = getattr(d_res.handle, "_combine_plan", None)
            if plan_obj is not None:
                for _pt in getattr(plan_obj, "tensors", ()):
                    self._record_stream(_pt, comm_stream)
            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(self._ev_wave_moe[0])
                self._combine(
                    buf,
                    expert_out,
                    d_res.handle,
                    combine_out,
                    routing,
                    recv_hook=False,
                    accumulate=c0_accumulate,
                )
                self._ev_wave_c[0].record(comm_stream)

            _pop_c_last_ovl = globals().get("pop_pending_post_moe1_overlap")
            pending_c_last_overlap = (
                _pop_c_last_ovl() if callable(_pop_c_last_ovl) else None
            )
            if pending_c_last_overlap is not None:
                pending_c_last_overlap()

            split_shared_out: torch.Tensor | None = None
            merge_split_shared = False
            if split_shared_overlap:
                assert shared_experts is not None
                assert shared_mid is not None
                split_shared_out = shared_experts.forward_down_proj(
                    shared_mid,
                    store_output=False,
                    allow_sp_sharded=se_is_sp_sharded,
                )
                shared_mid = None
                if (
                    (want_accumulate_shared or merge_shared_into_output)
                    and split_shared_out.shape == combine_out.shape
                    and split_shared_out.dtype == combine_out.dtype
                    and split_shared_out.device == combine_out.device
                    and split_shared_out.is_contiguous()
                ):
                    merge_split_shared = True
                else:
                    shared_experts.restore_output(split_shared_out)
                    split_shared_out = None
            elif (
                merge_shared_into_output
                and shared_experts is not None
                and not c0_accumulate
            ):
                ready_shared = shared_experts.pop_ready_output()
                if ready_shared is not None:
                    if (
                        ready_shared.shape == combine_out.shape
                        and ready_shared.dtype == combine_out.dtype
                        and ready_shared.device == combine_out.device
                        and ready_shared.is_contiguous()
                    ):
                        split_shared_out = ready_shared
                        merge_split_shared = True
                    else:
                        shared_experts.restore_output(ready_shared)

            want_decode_defer = (
                bool(getattr(self, "_expert_pipeline_defer_last_combine", False))
                and envs.VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE > 0
                and comm_stream is not compute_stream
                and (c0_accumulate or merge_split_shared or shared_experts is None)
            )
            pending_tensor = defer_output if defer_output is not None else combine_out
            if (
                want_decode_defer
                and merge_split_shared
                and split_shared_out is not None
            ):
                _keepalive: tuple[Any, ...] = (
                    combine_out,
                    pending_tensor,
                    dispatch_topk_ids,
                    weights_f32,
                    d_res,
                    workspace13,
                    workspace2,
                    expert_out,
                    split_shared_out,
                )
                register_pending_chunk_combine(
                    PendingChunkCombine(
                        tensor_data_ptr=pending_tensor.data_ptr(),
                        ready_rows=0,
                        done_event=_WaveCombineDeferredJoin(
                            (self._ev_wave_c[0],), combine_out, (split_shared_out,)
                        ),
                        keepalive=_keepalive,
                    )
                )
            elif want_decode_defer:
                register_pending_chunk_combine(
                    PendingChunkCombine(
                        tensor_data_ptr=pending_tensor.data_ptr(),
                        ready_rows=0,
                        done_event=self._ev_wave_c[0],
                        keepalive=(
                            combine_out,
                            pending_tensor,
                            dispatch_topk_ids,
                            weights_f32,
                            d_res,
                            workspace13,
                            workspace2,
                            expert_out,
                        ),
                    )
                )
            else:
                compute_stream.wait_event(self._ev_wave_c[0])
                if merge_split_shared and split_shared_out is not None:
                    can_defer_wave_add = (
                        envs.VLLM_DSV41_FUSE_WAVE_COMBINE_MHC
                        and bool(
                            getattr(self, "_expert_pipeline_defer_wave_add", False)
                        )
                        and defer_output is None
                        and not in_piecewise_cudagraph()
                        and not torch.compiler.is_compiling()
                    )
                    _maybe_defer_or_add_wave_combine(
                        combine_out,
                        (split_shared_out,),
                        defer_wave_add=can_defer_wave_add,
                        keepalive=(combine_out, split_shared_out),
                    )
        else:
            _pop_c_last_ovl = globals().get("pop_pending_post_moe1_overlap")
            pending_c_last_overlap = (
                _pop_c_last_ovl() if callable(_pop_c_last_ovl) else None
            )
            if pending_c_last_overlap is not None:
                pending_c_last_overlap()
            self._combine(
                buf,
                expert_out,
                d_res.handle,
                combine_out,
                routing,
                recv_hook=False,
                accumulate=c0_accumulate,
            )
            if (
                merge_shared_into_output
                and shared_experts is not None
                and not c0_accumulate
            ):
                ready_shared = shared_experts.pop_ready_output()
                if ready_shared is not None:
                    if (
                        ready_shared.shape == combine_out.shape
                        and ready_shared.dtype == combine_out.dtype
                        and ready_shared.device == combine_out.device
                        and ready_shared.is_contiguous()
                    ):
                        can_defer_wave_add = (
                            envs.VLLM_DSV41_FUSE_WAVE_COMBINE_MHC
                            and bool(
                                getattr(self, "_expert_pipeline_defer_wave_add", False)
                            )
                            and defer_output is None
                            and not in_piecewise_cudagraph()
                            and not torch.compiler.is_compiling()
                        )
                        _maybe_defer_or_add_wave_combine(
                            combine_out,
                            (ready_shared,),
                            defer_wave_add=can_defer_wave_add,
                            keepalive=(combine_out, ready_shared),
                        )
                    else:
                        shared_experts.restore_output(ready_shared)
        del d_res
        return combine_out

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
        l2_prefetcher: Any | None = None,
        accumulate_shared_output: bool | None = None,
        allow_split_shared_experts: bool = True,
        merge_shared_into_output: bool = False,
        defer_output: torch.Tensor | None = None,
        defer_ready_rows: int = 0,
        a1_scale: torch.Tensor | None = None,
        in_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Execute single-batch N-wave (N >= 2) expert-partitioned RDMA MoE
        pipeline (strictly 1.0x weight reads, 100% FULL CUDA Graph safe).

        Supports D15-WaveUnchain:
          - `VLLM_FLASHINFER_RDMA_UNCHAIN_COMBINE`: runs C(last) on hardware-disjoint
            compute GreenCtx `moe_stream` (and optionally C1 on `disp_stream`
            after D2) into persistent per-wave BF16 staging buffers, followed
            by 1-kernel FP32-accumulated BF16 reduction.
          - `VLLM_FLASHINFER_RDMA_DISPATCH_BEFORE_SHARED`: isolates low-M
            `shared_experts` (e.g. Track 1B `Fp8Gemv`) onto `moe_stream` (`ctx=3`)
            so D0 starts immediately on `disp_stream` (`ctx=2`).
          - `VLLM_FLASHINFER_RDMA_DRAFT_EXPERT_PIPELINE`: supports uneven wave
            local counts such as `(4, 3)` for EP24 Draft 3L (`E_local=7`).
        """
        prequantized_mxfp8 = a1_scale is not None
        if prequantized_mxfp8:
            if a1.dtype != torch.float8_e4m3fn:
                raise ValueError(
                    "FlashInfer RDMA MoE AlltoAll pre-quantized input requires "
                    f"float8_e4m3fn activations, got {a1.dtype}."
                )
            act_dtype = in_dtype if in_dtype is not None else output.dtype
        else:
            if a1.dtype != torch.bfloat16:
                raise ValueError(
                    "FlashInfer RDMA MoE AlltoAll requires bfloat16 activations, "
                    f"got {a1.dtype}."
                )
            act_dtype = a1.dtype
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
        flush_pending_chunk_combine()

        if self._should_use_low_m_single_wave(
            a1.size(0), defer_ready_rows=defer_ready_rows
        ):
            return self._run_low_m_single_wave(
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
                accumulate_shared_output=accumulate_shared_output,
                allow_split_shared_experts=allow_split_shared_experts,
                merge_shared_into_output=merge_shared_into_output,
                defer_output=defer_output,
                a1_scale=a1_scale,
                act_dtype=act_dtype,
                prequantized_mxfp8=prequantized_mxfp8,
            )

        num_waves = len(self.buffers)
        wave_local_counts = self._resolve_wave_local_counts(
            local_num_experts, global_num_experts
        )
        wave_global_counts = tuple(c * self.num_dispatchers_ for c in wave_local_counts)
        wave_starts_list: list[int] = []
        _acc = 0
        for _c in wave_local_counts:
            wave_starts_list.append(_acc)
            _acc += _c
        wave_starts = tuple(wave_starts_list)
        max_wave_local = max(wave_local_counts)

        quant_config = fused_experts.quant_config
        defer_input_quant = fused_experts.expects_unquantized_inputs

        x_in = a1.contiguous()
        wave_ids = (
            self._consume_precomputed_wave_ids(topk_ids, num_waves)
            if len(set(wave_local_counts)) == 1
            else None
        )
        if wave_ids is None:
            wave_ids = split_wave_counts_topk_ids(
                topk_ids, local_num_experts, wave_local_counts, self.global_to_physical
            )
        weights_f32 = topk_weights.to(torch.float32).contiguous()

        use_cuda_streams = a1.is_cuda and self._pipeline_comm_stream is not None
        compute_stream = current_stream() if use_cuda_streams else None
        disp_stream = self._pipeline_comm_stream if use_cuda_streams else None
        comb_stream = (
            (self._pipeline_combine_stream or disp_stream) if use_cuda_streams else None
        )
        moe_stream = (
            self._pipeline_moe_stream
            if use_cuda_streams and self._pipeline_moe_stream is not None
            else compute_stream
        )
        use_moe_green_stream = (
            use_cuda_streams
            and moe_stream is not None
            and moe_stream is not compute_stream
        )

        # Resolve unchain / Pre-Engram C(last) plan on compute_stream before
        # forking any side streams. Skip unchained C(last)-on-moe_stream on
        # Engram layers that have a pending compute-stream post-MoE1 callback
        # (engram.wkv), preventing cross-stream SM contention / deadlock.
        _has_post_moe1_ovl = (
            getattr(_PENDING_POST_MOE1_OVERLAP, "pending", None) is not None
        )
        is_pre_engram_layer = (
            bool(getattr(self, "_expert_pipeline_pre_engram_layer", False))
            or _has_post_moe1_ovl
        )
        pre_engram_comm_buf = self._pipeline_comm_last_buffer
        pre_engram_comm_buf_sms = getattr(
            getattr(pre_engram_comm_buf, "config", None), "combine_num_sms", None
        )
        use_pre_engram_comm_c_last = (
            envs.VLLM_FLASHINFER_RDMA_PRE_ENGRAM_C_LAST_COMM_CTX
            and is_pre_engram_layer
            and use_cuda_streams
            and num_waves >= 2
            and comb_stream is not None
            and comb_stream is not compute_stream
            and comb_stream is not moe_stream
            and pre_engram_comm_buf is not None
            and self._pipeline_comb_green_sms is not None
            and (
                not isinstance(pre_engram_comm_buf_sms, int)
                or pre_engram_comm_buf_sms <= self._pipeline_comb_green_sms
            )
        )
        active_buffers = (
            (*self.buffers[:-1], pre_engram_comm_buf)
            if use_pre_engram_comm_c_last
            else self.buffers
        )

        dispatch_dtypes = tuple(b.dispatch_dtype for b in active_buffers)
        wire_mxfp8, wire_fp8 = zip(
            *(
                self._wire_modes(b, quant_config, defer_input_quant)
                for b in active_buffers
            ),
            strict=True,
        )
        x_mxfp8: torch.Tensor | None = None
        x_mxfp8_scales: torch.Tensor | None = None
        if prequantized_mxfp8:
            if not all(wire_mxfp8):
                raise ValueError(
                    "Pre-quantized MXFP8 input requires raw MXFP8 RDMA dispatch "
                    "on all expert-pipeline waves."
                )
            assert a1_scale is not None
            x_mxfp8 = x_in
            x_mxfp8_scales = _pack_mxfp8_scales_int32(a1_scale, a1.size(0), hidden_size)
        elif any(wire_mxfp8):
            x_mxfp8, x_mxfp8_scales = _quantize_mxfp8_packed(x_in)
        planned = tuple(self._is_planned_reduction(b) for b in active_buffers)

        buf_last_comb_sms = getattr(
            getattr(active_buffers[-1], "config", None), "combine_num_sms", None
        )
        c_last_stream_mode = envs.VLLM_FLASHINFER_RDMA_C_LAST_STREAM
        # Under hardware-disjoint comm GreenCtx (e.g. 16+16 or 8+24), allow
        # VLLM_FLASHINFER_RDMA_C_LAST_STREAM=comm to run C(last) on `comb_stream`
        # whenever buf[N-1]'s combine_num_sms fits `pipeline_comb_green_sms`.
        # In chained mode (UNCHAIN_COMBINE=0), same-stream FIFO strictly orders
        # C(0)->C(1)->C(last) with zero concurrent combines (ECN-safe) while
        # isolating C(last) from compute SMs for L2 prefetch / Engram overlap.
        use_disjoint_comm_c_last = (
            not use_pre_engram_comm_c_last
            and c_last_stream_mode == "comm"
            and use_cuda_streams
            and num_waves >= 2
            and self._pipeline_comm_disjoint
            and comb_stream is not None
            and comb_stream is not compute_stream
            and comb_stream is not moe_stream
            and self._pipeline_comb_green_sms is not None
            and isinstance(buf_last_comb_sms, int)
            and buf_last_comb_sms <= self._pipeline_comb_green_sms
        )
        use_comb_stream_for_c_last = (
            use_pre_engram_comm_c_last or use_disjoint_comm_c_last
        )

        c_last_stream = (
            comb_stream
            if use_comb_stream_for_c_last
            else (
                self._pipeline_last_combine_stream
                if use_cuda_streams and self._pipeline_last_combine_stream is not None
                else comb_stream
            )
        )
        need_c_prev_sync = (
            use_cuda_streams
            and c_last_stream is not None
            and c_last_stream is not comb_stream
        )
        split_c_last = (
            need_c_prev_sync and envs.VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_SPLIT_C1
        )
        c_mid_return_recv_hook = split_c_last or not use_moe_green_stream

        unchain_mode = _unchain_combine_mode()
        unchain_active = (
            use_cuda_streams
            and num_waves >= 2
            and unchain_mode != "off"
            and output.dtype == torch.bfloat16
            and not _has_post_moe1_ovl
        )
        unchain_c_mid = (
            unchain_active
            and num_waves >= 3
            and disp_stream is not None
            and comb_stream is not None
            and disp_stream is not comb_stream
            and self._pipeline_disp_can_run_combine
            and (
                unchain_mode == "all"
                or (unchain_mode == "auto" and self._pipeline_comm_disjoint)
            )
        )
        se_input: SharedExpertsInput | None = None
        if shared_experts is not None:
            assert shared_experts_input is not None
            se_input = shared_experts_input
            if (
                x_mxfp8 is not None
                and x_mxfp8_scales is not None
                and se_input is a1
                and a1.size(0) > _SHARED_EXPERT_PREQUANT_MIN_ROWS
                and getattr(
                    getattr(
                        getattr(shared_experts, "_layer", None),
                        "gate_up_proj",
                        None,
                    ),
                    "prequantized_input",
                    False,
                )
            ):
                se_input = QuantizedActivation(
                    x_mxfp8,
                    x_mxfp8_scales.view(torch.uint8),
                    act_dtype,
                    a1.shape,
                    kMxfp8Dynamic,
                )
        se_num_tokens = (
            int(se_input.orig_shape[0])
            if isinstance(se_input, QuantizedActivation)
            else (int(se_input.shape[0]) if se_input is not None else -1)
        )
        se_is_sp_sharded = bool(
            shared_experts is not None
            and getattr(
                getattr(shared_experts, "_layer", None),
                "shard_sequence_parallel",
                False,
            )
        )
        can_split_shared_experts = (
            envs.VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS
            and allow_split_shared_experts
            and not torch.compiler.is_compiling()
            and shared_experts is not None
            and se_input is not None
            and se_num_tokens == a1.size(0)
            and hasattr(shared_experts, "supports_split_forward")
            and (not se_is_sp_sharded or self._expert_pipeline_allow_sp_sharded_shared)
            and shared_experts.supports_split_forward(
                se_input, allow_sp_sharded=se_is_sp_sharded
            )
        )

        comm_c_last_eligible = (
            not use_comb_stream_for_c_last
            and c_last_stream_mode == "comm"
            and use_cuda_streams
            and num_waves >= 2
            and not self._pipeline_comm_disjoint
            and disp_stream is not None
            and self._pipeline_comm_green_sms is not None
            and isinstance(buf_last_comb_sms, int)
            and buf_last_comb_sms <= self._pipeline_comm_green_sms
        )
        # Relax split shared_experts overlap so C(last) can run on
        # primary-context `c_last_stream` with `VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS`
        # SMs while keeping DISJOINT_COMM_GREEN_CTX=1 intact for earlier waves
        # and overlapping shared_experts.w2 on compute/moe stream.
        c_last_split_sms = envs.VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS
        c_last_split_eligible = (
            not use_comb_stream_for_c_last
            and can_split_shared_experts
            and c_last_split_sms > 0
            and not comm_c_last_eligible
            and c_last_stream_mode in ("auto", "primary", "comm")
            and use_cuda_streams
            and num_waves >= 2
            and not _has_post_moe1_ovl
            and self._pipeline_last_combine_stream is not None
            and c_last_stream is not None
            and c_last_stream is not compute_stream
            and c_last_stream is not moe_stream
            and c_last_stream is not disp_stream
            and c_last_stream is not comb_stream
            and isinstance(buf_last_comb_sms, int)
            and 0 < buf_last_comb_sms <= c_last_split_sms
            and (
                self._pipeline_moe_green_sms is None
                or buf_last_comb_sms <= self._pipeline_moe_green_sms
            )
        )
        non_greenctx_comm_c_last_eligible = (
            not use_comb_stream_for_c_last
            and not comm_c_last_eligible
            and not c_last_split_eligible
            and can_split_shared_experts
            and c_last_stream_mode == "comm"
            and use_cuda_streams
            and num_waves >= 2
            and not self._pipeline_comm_disjoint
            and self._pipeline_comm_green_sms is None
            and self._pipeline_moe_green_sms is None
            and comb_stream is not None
            and comb_stream is not compute_stream
        )
        split_shared_overlap = (
            can_split_shared_experts
            and not _has_post_moe1_ovl
            and (
                comm_c_last_eligible
                or use_disjoint_comm_c_last
                or c_last_split_eligible
                or non_greenctx_comm_c_last_eligible
            )
        )
        use_comm_stream_for_c_last = comm_c_last_eligible and unchain_active
        # Honor VLLM_FLASHINFER_RDMA_C_LAST_STREAM=comm in chained mode
        # (UNCHAIN_COMBINE=0) even without SPLIT_SHARED_EXPERTS=1: waits on all
        # prior wave combines so C(last) stays strictly serialized on RoCEv2
        # (zero ECN incast) while freeing 156 compute SMs for L2 prefetch / Engram.
        use_comm_stream_for_c_last_chained = (
            comm_c_last_eligible and not unchain_active
        )
        if split_shared_overlap and se_is_sp_sharded:
            c_last_sp_green_sms = (
                self._pipeline_comb_green_sms
                if use_comb_stream_for_c_last
                else (
                    self._pipeline_comm_green_sms
                    if (
                        use_comm_stream_for_c_last
                        or use_comm_stream_for_c_last_chained
                    )
                    else None
                )
            )
            split_shared_overlap = self._comm_op_safe_for_sp_collective_overlap(
                active_buffers[-1],
                op="combine",
                device=a1.device,
                green_ctx_sms=c_last_sp_green_sms,
            )
        c_last_split_needs_prev_sync = (
            c_last_split_eligible and self._pipeline_moe_green_sms is None
        )
        use_moe_stream_for_c_last = (
            not use_comb_stream_for_c_last
            and c_last_stream_mode in ("auto", "moe")
            and not use_comm_stream_for_c_last
            and not c_last_split_eligible
            and unchain_active
            and use_moe_green_stream
            and self._pipeline_moe_green_sms is not None
            and (
                not isinstance(buf_last_comb_sms, int)
                or buf_last_comb_sms <= self._pipeline_moe_green_sms
            )
        )
        if use_comb_stream_for_c_last or non_greenctx_comm_c_last_eligible:
            effective_c_last_stream = comb_stream
        elif use_comm_stream_for_c_last:
            effective_c_last_stream = disp_stream
        elif use_moe_stream_for_c_last:
            effective_c_last_stream = moe_stream
        else:
            effective_c_last_stream = c_last_stream
        num_stage_outs = (
            (num_waves - 1) if unchain_c_mid else (1 if unchain_active else 0)
        )
        stage_outs = self._get_combine_stage_outs(
            num_stages=num_stage_outs,
            num_tokens=a1.size(0),
            hidden_size=hidden_size,
            dtype=output.dtype,
            device=output.device,
        )

        d0_first_mode = _dispatch_before_shared_mode()
        run_shared_on_moe_stream = (
            use_cuda_streams
            and use_moe_green_stream
            and shared_experts is not None
            and not se_is_sp_sharded
            and (
                d0_first_mode == "always"
                or (
                    d0_first_mode == "auto"
                    and a1.size(0) <= _SHARED_ON_MOE_STREAM_MAX_TOKENS
                )
            )
        )

        # Pre-resolve wave dispatch outputs and NVFP4 combine scales on
        # compute_stream BEFORE forking side streams (zero allocation on comm
        # streams during CUDA Graph capture).
        wave_outs = tuple(
            self._get_wave_dispatch_out(
                b,
                local_experts=wave_local_counts[w],
                hidden_size=hidden_size,
                output_dtype="wire",
                device=a1.device,
                raw_x=x_mxfp8 if wire_mxfp8[w] else None,
                raw_scales=x_mxfp8_scales if wire_mxfp8[w] else None,
            )
            for w, b in enumerate(active_buffers)
        )
        global_scales = tuple(
            self._get_combine_global_scale_for_shape(
                (
                    wave_local_counts[w],
                    self.num_dispatchers_ * self.max_tokens_per_rank,
                    1,
                ),
                a1.device,
            )
            if not planned[w] and self._needs_combine_global_scale(b)
            else None
            for w, b in enumerate(active_buffers)
        )

        if use_cuda_streams:
            assert compute_stream is not None
            assert disp_stream is not None
            assert comb_stream is not None
            assert moe_stream is not None
            assert effective_c_last_stream is not None
            if self._ev_prep_done is None:
                self._ev_prep_done = torch.cuda.Event(enable_timing=False)
            if self._ev_moe_entry is None:
                self._ev_moe_entry = torch.cuda.Event(enable_timing=False)
            self._ensure_wave_events(num_waves)
            self._ev_prep_done.record(compute_stream)
            for _t in (
                x_in,
                x_mxfp8,
                x_mxfp8_scales,
                a1_scale,
                weights_f32,
                *wave_ids,
            ):
                self._record_stream(_t, disp_stream)

        def _dispatch_wave(w: int) -> Any:
            buf = active_buffers[w]
            w_weights = weights_f32 if planned[w] else None
            if wire_mxfp8[w]:
                assert x_mxfp8 is not None and x_mxfp8_scales is not None
                return self._dispatch(
                    buf,
                    x_mxfp8,
                    wave_ids[w],
                    wave_outs[w],
                    x_mxfp8_scales,
                    w_weights,
                )
            return self._dispatch(buf, x_in, wave_ids[w], wave_outs[w], None, w_weights)

        def _combine_wave(
            w: int,
            expert_out: torch.Tensor,
            handle: Any,
            dest: torch.Tensor,
            *,
            accumulate: bool,
            return_recv_hook: bool,
        ) -> Any:
            routing = (wave_ids[w], weights_f32, global_scales[w])
            return self._combine(
                active_buffers[w],
                expert_out,
                handle,
                dest,
                routing,
                return_recv_hook,
                accumulate,
            )

        # 1. Enqueue D(0..N-1) sequentially on disp_stream.
        d_results: list[Any] = []
        if use_cuda_streams:
            assert disp_stream is not None
            assert self._ev_prep_done is not None
            with torch.cuda.stream(disp_stream):
                disp_stream.wait_event(self._ev_prep_done)
                for w in range(num_waves):
                    d_w = _dispatch_wave(w)
                    d_results.append(d_w)
                    self._ev_wave_d[w].record(disp_stream)
        else:
            for w in range(num_waves):
                d_results.append(_dispatch_wave(w))

        # 2. Overlap shared_experts inside D(0) before claiming shared workspaces.
        #    When `split_shared_overlap` is active (D27-B), run only Phase 1
        #    (`w13`: gate_up_proj + silu_and_mul / fused MXFP8 quant) here inside
        #    the D(0) window and defer Phase 2 (`w2`: down_proj) to overlap with
        #    tail-wave `C(last)` on `disp_stream`.
        #    When `run_shared_on_moe_stream` is active (D15 Track 1B Fp8Gemv
        #    isolation), run shared_experts on hardware-disjoint `moe_stream`
        #    (156 compute SMs) so it cannot lock out D0 on `disp_stream` (32 comm SMs).
        shared_mid: SharedExpertsInput | None = None
        if shared_experts is not None:
            assert se_input is not None
            if split_shared_overlap:
                if run_shared_on_moe_stream:
                    assert moe_stream is not None
                    assert self._ev_prep_done is not None
                    assert self._ev_moe_entry is not None
                    _record_shared_experts_input_stream(
                        self._record_stream, se_input, moe_stream
                    )
                    with torch.cuda.stream(moe_stream):
                        moe_stream.wait_event(self._ev_prep_done)
                        shared_mid = shared_experts.forward_gate_up_act(
                            se_input,
                            SharedExpertsOrder.MK_INTERNAL_OVERLAPPED,
                        )
                        self._ev_moe_entry.record(moe_stream)
                else:
                    shared_mid = shared_experts.forward_gate_up_act(
                        se_input,
                        SharedExpertsOrder.MK_INTERNAL_OVERLAPPED,
                        allow_sp_sharded=se_is_sp_sharded,
                    )
            elif run_shared_on_moe_stream:
                assert moe_stream is not None
                assert self._ev_prep_done is not None
                assert self._ev_moe_entry is not None
                _record_shared_experts_input_stream(
                    self._record_stream, se_input, moe_stream
                )
                with torch.cuda.stream(moe_stream):
                    moe_stream.wait_event(self._ev_prep_done)
                    shared_experts(
                        se_input,
                        SharedExpertsOrder.MK_INTERNAL_OVERLAPPED,
                    )
                    self._ev_moe_entry.record(moe_stream)
            else:
                shared_experts(
                    se_input,
                    SharedExpertsOrder.MK_INTERNAL_OVERLAPPED,
                )

        # D10 accumulate-shared hook (no-op when disabled, unsupported, or when
        # D27-B splits shared_experts so w2 merges after C(last)).
        want_accumulate_shared = (
            (
                getattr(self, "_expert_pipeline_accumulate_shared_output", False)
                and envs.VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ACCUMULATE_SHARED
            )
            if accumulate_shared_output is None
            else accumulate_shared_output
        )
        combine_out = output
        c0_accumulate = False
        if (
            not split_shared_overlap
            and want_accumulate_shared
            and shared_experts is not None
            and (
                getattr(self, "supports_expert_pipeline_combine_accumulate", None)
                is not None
                and self.supports_expert_pipeline_combine_accumulate()
            )
        ):
            ready_shared = shared_experts.pop_ready_output()
            if ready_shared is not None:
                if (
                    ready_shared.shape == output.shape
                    and ready_shared.dtype == output.dtype
                    and ready_shared.device == output.device
                    and ready_shared.is_contiguous()
                    and ready_shared.data_ptr() != a1.data_ptr()
                ):
                    combine_out = ready_shared
                    c0_accumulate = True
                    if run_shared_on_moe_stream and compute_stream is not None:
                        self._record_stream(ready_shared, compute_stream)
                else:
                    shared_experts.restore_output(ready_shared)
        if (
            run_shared_on_moe_stream
            and shared_experts is not None
            and not c0_accumulate
            and compute_stream is not None
        ):
            se_out_list = getattr(shared_experts, "_output", None)
            se_idx = getattr(shared_experts, "_output_idx", 0)
            if (
                isinstance(se_out_list, list)
                and 0 <= se_idx < len(se_out_list)
                and se_out_list[se_idx] is not None
            ):
                self._record_stream(se_out_list[se_idx], compute_stream)

        prefetching_w0 = False
        if l2_prefetcher is not None:
            w0_local = wave_local_counts[0]
            w1_scale = quant_config.w1_scale if quant_config is not None else None
            w1_scale_0 = (
                w1_scale[:w0_local]
                if isinstance(w1_scale, torch.Tensor)
                and w1_scale.ndim > 0
                and w1_scale.shape[0] == local_num_experts
                else w1_scale
            )
            prefetching_w0 = bool(l2_prefetcher.fork((w1[:w0_local], w1_scale_0)))

        workspace13, workspace2, expert_out_slots = (
            self._allocate_n_wave_pipeline_buffers(
                fused_experts,
                in_dtype=act_dtype,
                device=a1.device,
                num_tokens=a1.size(0),
                top_k=topk_ids.size(1),
                activation=activation,
                wave_local_experts=max_wave_local,
                num_waves=num_waves,
            )
        )

        # 3. Resolve compute SM budget (respecting D12 Engram SM reservation).
        _pop_engram_sms = globals().get("pop_pending_engram_moe_sms_reserve")
        engram_sms_reserve = int(_pop_engram_sms()) if callable(_pop_engram_sms) else 0
        slice_supports_num_sms = (
            use_cuda_streams and self._supports_expert_slice_num_sms(fused_experts)
        )
        overlap_sms = envs.VLLM_FLASHINFER_RDMA_PIPELINE_OVERLAP_SMS
        moe_kwargs: dict[str, Any] = {}
        if slice_supports_num_sms:
            if use_moe_green_stream and self._pipeline_moe_green_sms is not None:
                override = envs.VLLM_FLASHINFER_RDMA_PIPELINE_MOE_SMS
                moe_sms = (
                    min(override, self._pipeline_moe_green_sms)
                    if override is not None and override > 0
                    else self._pipeline_moe_green_sms
                )
                if engram_sms_reserve > 0:
                    moe_sms = max(
                        max(1, self._pipeline_moe_green_sms // 2),
                        moe_sms - engram_sms_reserve,
                    )
                moe_kwargs["num_sms"] = moe_sms
            else:
                actual_overlap_comm_sms = overlap_sms
                if overlap_sms > 0:
                    for w_idx, b in enumerate(active_buffers):
                        b_cfg = getattr(b, "config", None)
                        if w_idx > 0:
                            b_disp = getattr(b_cfg, "dispatch_num_sms", None)
                            if (
                                isinstance(b_disp, int)
                                and b_disp > actual_overlap_comm_sms
                            ):
                                actual_overlap_comm_sms = b_disp
                        if w_idx < num_waves - 1:
                            b_comb = getattr(b_cfg, "combine_num_sms", None)
                            if (
                                isinstance(b_comb, int)
                                and b_comb > actual_overlap_comm_sms
                            ):
                                actual_overlap_comm_sms = b_comb
                eff_overlap_sms = actual_overlap_comm_sms + engram_sms_reserve
                resolved_moe_sms = self._resolve_expert_pipeline_moe_sms(
                    eff_overlap_sms, a1.device
                )
                if resolved_moe_sms is not None:
                    moe_kwargs["num_sms"] = resolved_moe_sms

        # D10 deferred Attn->FFN mHC hook (runs in post-shared_experts D0 window).
        _pop_mhc = globals().get("pop_pending_mhc_coefficients")
        pending_mhc = _pop_mhc() if callable(_pop_mhc) else None
        if use_cuda_streams:
            assert compute_stream is not None
            assert moe_stream is not None
            assert self._ev_moe_entry is not None
            if not run_shared_on_moe_stream and (
                use_moe_green_stream or pending_mhc is not None
            ):
                self._ev_moe_entry.record(compute_stream)
            if pending_mhc is not None:
                pending_mhc(self._ev_moe_entry)
            if use_moe_green_stream:
                for _t in (
                    workspace13,
                    workspace2,
                    *expert_out_slots,
                    *wave_ids,
                    topk_weights,
                ):
                    self._record_stream(_t, moe_stream)
        elif pending_mhc is not None:
            pending_mhc(None)

        def _expert_out_for_wave(w: int) -> torch.Tensor:
            if num_waves == 2:
                slot_t = expert_out_slots[w]
            elif w == num_waves - 1:
                slot_t = expert_out_slots[2]
            else:
                slot_t = expert_out_slots[w % 2]
            wave_local_w = wave_local_counts[w]
            if wave_local_w != max_wave_local:
                return _resize_cache(slot_t, (wave_local_w, *slot_t.shape[1:]))
            return slot_t

        # 4. Execute waves w = 0 .. num_waves - 1.
        for w in range(num_waves):
            d_w = d_results[w]
            expert_out_w = _expert_out_for_wave(w)
            is_last = w == num_waves - 1
            wave_start_w = wave_starts[w]
            wave_end_w = wave_start_w + wave_local_counts[w]
            wave_global_w = wave_global_counts[w]
            if use_cuda_streams:
                assert moe_stream is not None
                with torch.cuda.stream(moe_stream):
                    if w == 0 and use_moe_green_stream and not run_shared_on_moe_stream:
                        assert self._ev_moe_entry is not None
                        moe_stream.wait_event(self._ev_moe_entry)
                    moe_stream.wait_event(self._ev_wave_d[w])
                    if num_waves >= 4 and 2 <= w < num_waves - 1:
                        moe_stream.wait_event(self._ev_wave_c[w - 2])
                    a1q_w, a1q_scale_w = self._postprocess_recv(
                        d_w.data,
                        d_w.scales,
                        d_w.counts,
                        quant_config,
                        defer_input_quant,
                        dispatch_dtypes[w],
                        wire_fp8[w],
                        wire_mxfp8[w],
                    )
                    fused_experts.apply_expert_slice(
                        output=expert_out_w,
                        hidden_states=a1q_w,
                        w1=w1,
                        w2=w2,
                        topk_weights=topk_weights,
                        topk_ids=wave_ids[w],
                        activation=activation,
                        global_num_experts=wave_global_w,
                        expert_map=expert_map,
                        a1q_scale=a1q_scale_w,
                        a2_scale=fused_experts.a2_scale,
                        workspace13=workspace13,
                        workspace2=workspace2,
                        expert_tokens_meta=mk.ExpertTokensMetadata(
                            expert_num_tokens=d_w.counts,
                            expert_num_tokens_cpu=None,
                        ),
                        apply_router_weight_on_input=False,
                        expert_start=wave_start_w,
                        expert_end=wave_end_w,
                        **moe_kwargs,
                    )
                    self._ev_wave_moe[w].record(moe_stream)
            else:
                a1q_w, a1q_scale_w = self._postprocess_recv(
                    d_w.data,
                    d_w.scales,
                    d_w.counts,
                    quant_config,
                    defer_input_quant,
                    dispatch_dtypes[w],
                    wire_fp8[w],
                    wire_mxfp8[w],
                )
                fused_experts.apply_expert_slice(
                    output=expert_out_w,
                    hidden_states=a1q_w,
                    w1=w1,
                    w2=w2,
                    topk_weights=topk_weights,
                    topk_ids=wave_ids[w],
                    activation=activation,
                    global_num_experts=wave_global_w,
                    expert_map=expert_map,
                    a1q_scale=a1q_scale_w,
                    a2_scale=fused_experts.a2_scale,
                    workspace13=workspace13,
                    workspace2=workspace2,
                    expert_tokens_meta=mk.ExpertTokensMetadata(
                        expert_num_tokens=d_w.counts,
                        expert_num_tokens_cpu=None,
                    ),
                    apply_router_weight_on_input=False,
                    expert_start=wave_start_w,
                    expert_end=wave_end_w,
                    **moe_kwargs,
                )

            if use_cuda_streams and unchain_active:
                if w == 0:
                    target_c_stream = comb_stream
                    dest_w = combine_out
                    acc_w = c0_accumulate
                elif is_last:
                    target_c_stream = effective_c_last_stream
                    dest_w = stage_outs[-1]
                    acc_w = False
                elif unchain_c_mid:
                    target_c_stream = disp_stream if (w % 2 == 1) else comb_stream
                    dest_w = stage_outs[w - 1]
                    acc_w = False
                else:
                    target_c_stream = comb_stream
                    dest_w = combine_out
                    acc_w = True
                assert target_c_stream is not None
                self._record_stream(expert_out_w, target_c_stream)
                self._record_stream(dest_w, target_c_stream)
                self._record_stream(wave_ids[w], target_c_stream)
                self._record_stream(weights_f32, target_c_stream)
                if global_scales[w] is not None:
                    self._record_stream(global_scales[w], target_c_stream)
                plan_obj = getattr(d_w.handle, "_combine_plan", None)
                if plan_obj is not None:
                    for _pt in getattr(plan_obj, "tensors", ()):
                        self._record_stream(_pt, target_c_stream)
                with torch.cuda.stream(target_c_stream):
                    if target_c_stream is not moe_stream:
                        target_c_stream.wait_event(self._ev_wave_moe[w])
                    # When C(last) borrows the shared comm GreenCtx (e.g. full
                    # 32 comm SMs) or runs on primary c_last_stream without a
                    # compute GreenCtx bounding prior wave SM budgets, wait for
                    # ALL prior wave combines (0..w-1) so cooperative launch
                    # cannot oversubscribe or race with an earlier wave.
                    if (
                        is_last
                        and (
                            use_comm_stream_for_c_last
                            or non_greenctx_comm_c_last_eligible
                            or c_last_split_needs_prev_sync
                            or (
                                use_pre_engram_comm_c_last
                                and not self._pipeline_comm_disjoint
                            )
                        )
                        and w > 0
                    ):
                        for prev_w in range(w):
                            target_c_stream.wait_event(self._ev_wave_c[prev_w])
                    c_w = _combine_wave(
                        w,
                        expert_out_w,
                        d_w.handle,
                        dest_w,
                        accumulate=acc_w,
                        return_recv_hook=(not is_last and not use_moe_green_stream),
                    )
                    if c_w.recv_hook is not None:
                        c_w.recv_hook()
                    self._ev_wave_c[w].record(target_c_stream)
            elif use_cuda_streams:
                target_c_stream = (
                    disp_stream
                    if (is_last and use_comm_stream_for_c_last_chained)
                    else (
                        comb_stream
                        if (is_last and non_greenctx_comm_c_last_eligible)
                        else (c_last_stream if is_last else comb_stream)
                    )
                )
                acc_w = c0_accumulate if w == 0 else True
                assert target_c_stream is not None
                self._record_stream(expert_out_w, target_c_stream)
                self._record_stream(combine_out, target_c_stream)
                self._record_stream(wave_ids[w], target_c_stream)
                self._record_stream(weights_f32, target_c_stream)
                if global_scales[w] is not None:
                    self._record_stream(global_scales[w], target_c_stream)
                plan_obj = getattr(d_w.handle, "_combine_plan", None)
                if plan_obj is not None:
                    for _pt in getattr(plan_obj, "tensors", ()):
                        self._record_stream(_pt, target_c_stream)
                with torch.cuda.stream(target_c_stream):
                    target_c_stream.wait_event(self._ev_wave_moe[w])
                    if not is_last:
                        c_w = _combine_wave(
                            w,
                            expert_out_w,
                            d_w.handle,
                            combine_out,
                            accumulate=acc_w,
                            return_recv_hook=c_mid_return_recv_hook,
                        )
                        if c_w.recv_hook is not None:
                            c_w.recv_hook()
                    elif use_comm_stream_for_c_last_chained:
                        for prev_w in range(w):
                            target_c_stream.wait_event(self._ev_wave_c[prev_w])
                        _combine_wave(
                            w,
                            expert_out_w,
                            d_w.handle,
                            combine_out,
                            accumulate=True,
                            return_recv_hook=False,
                        )
                    elif non_greenctx_comm_c_last_eligible:
                        _combine_wave(
                            w,
                            expert_out_w,
                            d_w.handle,
                            combine_out,
                            accumulate=True,
                            return_recv_hook=False,
                        )
                    elif split_c_last:
                        c_last = _combine_wave(
                            w,
                            expert_out_w,
                            d_w.handle,
                            combine_out,
                            accumulate=True,
                            return_recv_hook=True,
                        )
                        target_c_stream.wait_event(self._ev_wave_c[w - 1])
                        if c_last.recv_hook is not None:
                            c_last.recv_hook()
                    else:
                        if need_c_prev_sync:
                            target_c_stream.wait_event(self._ev_wave_c[w - 1])
                        _combine_wave(
                            w,
                            expert_out_w,
                            d_w.handle,
                            combine_out,
                            accumulate=True,
                            return_recv_hook=False,
                        )
                    self._ev_wave_c[w].record(target_c_stream)
            else:
                acc_w = c0_accumulate if w == 0 else True
                if is_last:
                    _pop_c_last_ovl = globals().get("pop_pending_post_moe1_overlap")
                    if callable(_pop_c_last_ovl):
                        _pop_c_last_ovl()
                    if prefetching_w0 and l2_prefetcher is not None:
                        l2_prefetcher.join()
                c_w = _combine_wave(
                    w,
                    expert_out_w,
                    d_w.handle,
                    combine_out,
                    accumulate=acc_w,
                    return_recv_hook=(not is_last),
                )
                if c_w.recv_hook is not None:
                    c_w.recv_hook()

        # 5. Join all forked side streams back onto compute_stream (and run D12
        #    post-MoE(N-1) C(last) overlap callback, e.g. Engram wkv, or D27-B
        #    Phase 2 shared_experts w2 down_proj overlapped with C(last) on comm
        #    stream). When D15 unchained combine is active, wait on ALL wave
        #    combine events and run the 1-kernel vectorized BF16 FP32-accumulated
        #    sum (fusing shared_out when split_shared_overlap is active).
        if use_cuda_streams:
            assert compute_stream is not None
            if prefetching_w0 and l2_prefetcher is not None:
                l2_prefetcher.join()
            _pop_c_last_ovl = globals().get("pop_pending_post_moe1_overlap")
            pending_c_last_overlap = (
                _pop_c_last_ovl() if callable(_pop_c_last_ovl) else None
            )
            if pending_c_last_overlap is not None:
                compute_stream.wait_event(self._ev_wave_moe[num_waves - 1])
                if (
                    not unchain_active
                    and need_c_prev_sync
                    and not use_comm_stream_for_c_last_chained
                ):
                    compute_stream.wait_event(self._ev_wave_c[num_waves - 2])
                pending_c_last_overlap()

            split_shared_out: torch.Tensor | None = None
            split_shared_mid_keepalive: Any = None
            merge_split_shared = False
            split_shared_wait_ev: torch.cuda.Event | None = None
            run_split_shared_w2_on_moe_stream = (
                not se_is_sp_sharded
                and (
                    run_shared_on_moe_stream
                    or (
                        envs.VLLM_FLASHINFER_RDMA_SPLIT_SHARED_W2_ON_MOE_STREAM
                        and use_moe_green_stream
                        and (
                            use_comm_stream_for_c_last_chained
                            or use_comm_stream_for_c_last
                            or use_disjoint_comm_c_last
                        )
                    )
                )
            )
            if split_shared_overlap:
                assert shared_experts is not None
                assert shared_mid is not None
                if run_split_shared_w2_on_moe_stream:
                    assert moe_stream is not None
                    if self._ev_shared_w2_done is None:
                        self._ev_shared_w2_done = torch.cuda.Event(enable_timing=False)
                    _record_shared_experts_input_stream(
                        self._record_stream, shared_mid, moe_stream
                    )
                    with torch.cuda.stream(moe_stream):
                        split_shared_out = shared_experts.forward_down_proj(
                            shared_mid, store_output=False
                        )
                        self._ev_shared_w2_done.record(moe_stream)
                    self._record_stream(split_shared_out, compute_stream)
                    split_shared_wait_ev = self._ev_shared_w2_done
                    split_shared_mid_keepalive = shared_mid
                else:
                    # Wait for the final MoE wave before launching w2 on
                    # compute_stream so w2 runs concurrently with C(last) on
                    # disp_stream rather than contending with MoE(0..N-1).
                    compute_stream.wait_event(self._ev_wave_moe[num_waves - 1])
                    split_shared_out = shared_experts.forward_down_proj(
                        shared_mid,
                        store_output=False,
                        allow_sp_sharded=se_is_sp_sharded,
                    )
                shared_mid = None
                if (
                    (want_accumulate_shared or merge_shared_into_output)
                    and split_shared_out.shape == combine_out.shape
                    and split_shared_out.dtype == combine_out.dtype
                    and split_shared_out.device == combine_out.device
                    and split_shared_out.is_contiguous()
                ):
                    merge_split_shared = True
                else:
                    shared_experts.restore_output(split_shared_out)
                    split_shared_out = None
            elif (
                merge_shared_into_output
                and shared_experts is not None
                and not c0_accumulate
            ):
                ready_shared = shared_experts.pop_ready_output()
                if ready_shared is not None:
                    if (
                        ready_shared.shape == combine_out.shape
                        and ready_shared.dtype == combine_out.dtype
                        and ready_shared.device == combine_out.device
                        and ready_shared.is_contiguous()
                    ):
                        split_shared_out = ready_shared
                        merge_split_shared = True
                    else:
                        shared_experts.restore_output(ready_shared)

            c_last_off_compute = (
                (unchain_active and effective_c_last_stream is not compute_stream)
                or (
                    use_comm_stream_for_c_last_chained
                    and disp_stream is not None
                    and disp_stream is not compute_stream
                )
                or (
                    non_greenctx_comm_c_last_eligible
                    and comb_stream is not None
                    and comb_stream is not compute_stream
                )
                or (
                    not unchain_active
                    and not use_comm_stream_for_c_last_chained
                    and not non_greenctx_comm_c_last_eligible
                    and c_last_stream is not None
                    and c_last_stream is not compute_stream
                )
            )
            defer_env_on = envs.VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE > 0 or (
                defer_ready_rows > 0 and envs.VLLM_DSV41_OVERLAP_QKV_COMBINE > 0
            )
            want_decode_defer = (
                bool(getattr(self, "_expert_pipeline_defer_last_combine", False))
                and defer_env_on
                and c_last_off_compute
                and (c0_accumulate or merge_split_shared or shared_experts is None)
            )
            pending_tensor = defer_output if defer_output is not None else combine_out
            pending_ready_rows = (
                defer_ready_rows
                if (defer_output is not None and defer_ready_rows > 0)
                else 0
            )
            if want_decode_defer and (unchain_active or merge_split_shared):
                if not split_shared_overlap or run_split_shared_w2_on_moe_stream:
                    compute_stream.wait_event(self._ev_wave_moe[num_waves - 1])
                _join_events_list: list[Any] = (
                    [self._ev_wave_c[w] for w in range(num_waves)]
                    if unchain_active
                    else [self._ev_wave_c[num_waves - 1]]
                )
                if split_shared_wait_ev is not None:
                    _join_events_list.append(split_shared_wait_ev)
                _join_events = tuple(_join_events_list)
                _reduce_extras = (
                    (*stage_outs, split_shared_out)
                    if (merge_split_shared and split_shared_out is not None)
                    else stage_outs
                )
                _keepalive: tuple[Any, ...] = (
                    combine_out,
                    pending_tensor,
                    stage_outs,
                    wave_ids,
                    weights_f32,
                    d_results,
                    workspace13,
                    workspace2,
                    expert_out_slots,
                )
                if split_shared_out is not None:
                    _keepalive = (*_keepalive, split_shared_out)
                if split_shared_mid_keepalive is not None:
                    _keepalive = (*_keepalive, split_shared_mid_keepalive)

                register_pending_chunk_combine(
                    PendingChunkCombine(
                        tensor_data_ptr=pending_tensor.data_ptr(),
                        ready_rows=pending_ready_rows,
                        done_event=_WaveCombineDeferredJoin(
                            _join_events, combine_out, _reduce_extras
                        ),
                        keepalive=_keepalive,
                    )
                )
            elif want_decode_defer:
                # C(last) already strictly waits on C(N-2) before recording
                # _ev_wave_c[N-1] (awaited by flush_pending_chunk_combine before
                # any combine_out consumer). Avoiding a redundant wait on C(N-2)
                # here lets next-layer read-only L2Prefetch launch immediately
                # after MoE(N-1) finishes, filling any C(N-2) tail gap instead
                # of stalling compute_stream and colliding with C(last) launch.
                compute_stream.wait_event(self._ev_wave_moe[num_waves - 1])
                register_pending_chunk_combine(
                    PendingChunkCombine(
                        tensor_data_ptr=pending_tensor.data_ptr(),
                        ready_rows=pending_ready_rows,
                        done_event=self._ev_wave_c[num_waves - 1],
                        keepalive=(
                            combine_out,
                            pending_tensor,
                            wave_ids,
                            weights_f32,
                            d_results,
                            workspace13,
                            workspace2,
                            expert_out_slots,
                        ),
                    )
                )
            elif unchain_active:
                for w in range(num_waves):
                    compute_stream.wait_event(self._ev_wave_c[w])
                if split_shared_wait_ev is not None:
                    compute_stream.wait_event(split_shared_wait_ev)
                reduce_extras = (
                    (*stage_outs, split_shared_out)
                    if (merge_split_shared and split_shared_out is not None)
                    else stage_outs
                )
                can_defer_wave_add = (
                    envs.VLLM_DSV41_FUSE_WAVE_COMBINE_MHC
                    and bool(getattr(self, "_expert_pipeline_defer_wave_add", False))
                    and defer_output is None
                    and not in_piecewise_cudagraph()
                    and not torch.compiler.is_compiling()
                )
                _nondefer_ka: tuple[Any, ...] = (combine_out, reduce_extras)
                if split_shared_mid_keepalive is not None:
                    _nondefer_ka = (*_nondefer_ka, split_shared_mid_keepalive)
                _maybe_defer_or_add_wave_combine(
                    combine_out,
                    reduce_extras,
                    defer_wave_add=can_defer_wave_add,
                    keepalive=_nondefer_ka,
                )
            else:
                compute_stream.wait_event(self._ev_wave_c[num_waves - 1])
                if split_shared_wait_ev is not None:
                    compute_stream.wait_event(split_shared_wait_ev)
                if merge_split_shared and split_shared_out is not None:
                    can_defer_wave_add = (
                        envs.VLLM_DSV41_FUSE_WAVE_COMBINE_MHC
                        and bool(
                            getattr(self, "_expert_pipeline_defer_wave_add", False)
                        )
                        and defer_output is None
                        and not in_piecewise_cudagraph()
                        and not torch.compiler.is_compiling()
                    )
                    _nondefer_ka = (combine_out, split_shared_out)
                    if split_shared_mid_keepalive is not None:
                        _nondefer_ka = (*_nondefer_ka, split_shared_mid_keepalive)
                    _maybe_defer_or_add_wave_combine(
                        combine_out,
                        (split_shared_out,),
                        defer_wave_add=can_defer_wave_add,
                        keepalive=_nondefer_ka,
                    )
            del split_shared_mid_keepalive
        del d_results

        return combine_out

    def _allocate_chunk_pipeline_buffers(
        self,
        fused_experts: mk.FusedMoEExpertsModular,
        *,
        in_dtype: torch.dtype,
        a1q: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata,
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor],
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor],
    ]:
        _, M_full, N, K, top_k = fused_experts.moe_problem_size(a1q, w1, w2, topk_ids)
        ws13_shape, ws2_shape, expert_out_shape = fused_experts.workspace_shapes(
            M_full,
            N,
            K,
            top_k,
            global_num_experts,
            local_num_experts,
            expert_tokens_meta,
            activation,
        )
        ws_dtype = fused_experts.workspace_dtype(in_dtype)
        # Double-buffered slot workspaces: slot s = c % 2 holds both ws13(c)
        # and expert_out(c) in common[s]. Within a single chunk c, ws13(c) is
        # dead before GEMM2(c) writes expert_out(c) (same intra-chunk aliasing
        # contract as FusedMoEKernelModularImpl._allocate_buffers). Across
        # adjacent chunks, C(c) reads common[c%2] on comm_stream while MoE(c+1)
        # writes common[(c+1)%2] and workspace2 on compute_stream, sharing zero
        # bytes. Reuse of common[c%2] by MoE(c+2) waits on ev_c[c].
        common_size = max(1, math.prod(ws13_shape), math.prod(expert_out_shape))
        if current_platform.is_cpu() or a1q.device.type == "cpu":
            common_0 = torch.empty((common_size,), dtype=ws_dtype, device=a1q.device)
            common_1 = torch.empty((common_size,), dtype=ws_dtype, device=a1q.device)
            workspace2 = torch.empty(ws2_shape, dtype=ws_dtype, device=a1q.device)
        else:
            common_0, common_1, workspace2 = (
                current_workspace_manager().get_simultaneous(
                    ((common_size,), ws_dtype),
                    ((common_size,), ws_dtype),
                    (ws2_shape, ws_dtype),
                )
            )
        ws13 = (
            _resize_cache(common_0, ws13_shape),
            _resize_cache(common_1, ws13_shape),
        )
        expert_outs = (
            _resize_cache(common_0, expert_out_shape),
            _resize_cache(common_1, expert_out_shape),
        )
        return ws13, workspace2, expert_outs

    def run_chunk_pipeline(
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
        chunk_cap: int,
        num_chunks: int,
        chunk_sizes: tuple[int, ...] | None = None,
        shared_experts: SharedExperts | None = None,
        shared_experts_input: SharedExpertsInput | None = None,
        l2_prefetcher: Any | None = None,
        accumulate_shared_output: bool | None = None,
        defer_last_combine: bool | None = None,
        a1_scale: torch.Tensor | None = None,
        in_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Execute cross-chunk multi-buffer RDMA MoE pipeline (num_chunks >= 2).

        Supports:
        - 2-slot single-comm-stream overlap (``D(c+1)`` / ``C(c-1)`` on
          ``comm_stream`` overlapped with ``MoE(c)`` on ``compute_stream``).
        - 3-slot full-duplex dual-stream overlap (``D(c+1)`` on ``disp_stream``
          || ``C(c-1)`` on ``comb_stream`` || ``MoE(c)`` on ``compute_stream``)
          while keeping only 2 ``ws13``/``expert_out`` slots + 1 ``workspace2``.
        - Chunk-0-first MXFP8 quantization so ``D(0)`` launches after chunk 0
          and chunks ``1..N-1`` quantize during ``D(0)``, reusing the MXFP8
          activation for ``shared_experts`` when supported.
        - Persistent-CTA SM budgeting for ``MoE(c)`` so Humming CTAs leave
          concurrent RDMA comm SMs uncontended.
        - Fused ``combine(..., accumulate=True)`` into ``shared_experts`` output
          and optional deferred ``C(last)`` completion for the next mHC boundary.
        """
        flush_pending_chunk_combine()
        if not self._chunk_pipeline:
            raise RuntimeError("run_chunk_pipeline() requires chunk_pipeline=True.")
        if dbo_enabled():
            raise RuntimeError(
                "Cross-chunk RDMA pipeline cannot run while DBO is enabled."
            )
        prequantized_mxfp8 = a1_scale is not None
        if prequantized_mxfp8:
            if a1.dtype != torch.float8_e4m3fn:
                raise ValueError(
                    "FlashInfer RDMA MoE AlltoAll pre-quantized input requires "
                    f"float8_e4m3fn activations, got {a1.dtype}."
                )
            act_dtype = in_dtype if in_dtype is not None else output.dtype
        else:
            if a1.dtype != torch.bfloat16:
                raise ValueError(
                    "FlashInfer RDMA MoE AlltoAll requires bfloat16 activations, "
                    f"got {a1.dtype}."
                )
            act_dtype = a1.dtype
        hidden_size = a1.size(1)
        if hidden_size not in self.SUPPORTED_HIDDEN_SIZES:
            raise ValueError(
                f"Hidden size {hidden_size} is not supported by FlashInfer "
                f"RDMA MoE AlltoAll (supported: {self.SUPPORTED_HIDDEN_SIZES})."
            )
        run_top_k = int(topk_ids.size(1))
        max_k = self.runtime_max_rdma_top_k()
        k_ranges = (
            [(k, min(k + max_k, run_top_k)) for k in range(0, run_top_k, max_k)]
            if run_top_k > 0
            else [(0, 0)]
        )
        num_k_slices = len(k_ranges)
        min_chunks = (
            1
            if (
                envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SINGLE_CHUNK
                or num_k_slices > 1
            )
            else 2
        )
        if num_chunks < min_chunks:
            raise ValueError(
                f"run_chunk_pipeline requires num_chunks >= {min_chunks}, "
                f"got {num_chunks}."
            )
        num_local_tokens = a1.size(0)
        chunk_ranges = _resolve_chunk_pipeline_ranges(
            num_local_tokens,
            num_chunks,
            chunk_cap,
            self.max_tokens_per_rank,
            chunk_sizes=chunk_sizes,
        )
        step_plan: list[tuple[int, int]] = [
            (chunk_idx, k_idx)
            for chunk_idx in range(num_chunks)
            for k_idx in range(num_k_slices)
        ]
        num_steps = len(step_plan)
        max_local_chunk = max((end - start for start, end in chunk_ranges), default=0)
        if not isinstance(
            fused_experts.finalize_weight_and_reduce_impl(),
            TopKWeightAndReduceDelegate,
        ):
            raise ValueError(
                "Weight application and reduction must happen in the RDMA "
                "combine kernel (TopKWeightAndReduceDelegate)."
            )

        want_accumulate_shared = (
            self._chunk_pipeline_accumulate_shared_output
            if accumulate_shared_output is None
            else accumulate_shared_output
        )
        want_defer_last = (
            self._chunk_pipeline_defer_last_combine
            if defer_last_combine is None
            else defer_last_combine
        )

        quant_config = fused_experts.quant_config
        defer_input_quant = fused_experts.expects_unquantized_inputs

        x_in = a1.contiguous()
        dispatch_topk_ids = (
            self._map_global_to_physical_ids(topk_ids).to(torch.int32).contiguous()
        )
        weights_f32 = topk_weights.to(torch.float32).contiguous()
        if num_k_slices == 1:
            dispatch_topk_ids_slices = (dispatch_topk_ids,)
            weights_f32_slices = (weights_f32,)
            topk_ids_slices = (topk_ids,)
            topk_weights_slices = (topk_weights,)
        else:
            dispatch_topk_ids_slices = tuple(
                dispatch_topk_ids[:, ks:ke].contiguous() for ks, ke in k_ranges
            )
            weights_f32_slices = tuple(
                weights_f32[:, ks:ke].contiguous() for ks, ke in k_ranges
            )
            topk_ids_slices = tuple(
                topk_ids[:, ks:ke].contiguous() for ks, ke in k_ranges
            )
            topk_weights_slices = tuple(
                topk_weights[:, ks:ke].contiguous() for ks, ke in k_ranges
            )
        topk_ids_alloc = topk_ids_slices[0][:max_local_chunk]

        chunk_buffers = self._chunk_buffers
        num_buf_slots = len(chunk_buffers)
        dispatch_dtypes = tuple(b.dispatch_dtype for b in chunk_buffers)
        wire_mxfp8, wire_fp8 = zip(
            *(
                self._wire_modes(b, quant_config, defer_input_quant)
                for b in chunk_buffers
            ),
            strict=True,
        )
        planned = tuple(self._is_planned_reduction(b) for b in chunk_buffers)

        if envs.VLLM_EPLB_GEMM_DIAG_INTERVAL > 0:
            from vllm.distributed.eplb.diag import record_step_actual_chunks

            record_step_actual_chunks([end - start for start, end in chunk_ranges])

        # Quantize chunk 0 first so D(0) can launch immediately; chunks 1..N-1
        # quantize on compute_stream while D(0) is in flight over RDMA.
        x_mxfp8: torch.Tensor | None = None
        x_mxfp8_scales: torch.Tensor | None = None
        start0, end0 = chunk_ranges[0]
        rest_quant_pending = False
        if prequantized_mxfp8:
            if not all(wire_mxfp8):
                raise ValueError(
                    "Pre-quantized MXFP8 input requires raw MXFP8 RDMA dispatch "
                    "on all chunk-pipeline buffers."
                )
            assert a1_scale is not None
            x_mxfp8 = x_in
            x_mxfp8_scales = _pack_mxfp8_scales_int32(
                a1_scale, num_local_tokens, hidden_size
            )
            rest_quant_pending = False
        elif any(wire_mxfp8):
            assert hidden_size % (RDMA_MXFP8_GROUP_SIZE * 4) == 0
            packed_groups = hidden_size // (RDMA_MXFP8_GROUP_SIZE * 4)
            if (
                num_local_tokens >= 4096
                and (num_local_tokens % 16) != 0
                and a1.is_cuda
                and not torch.compiler.is_compiling()
                and not torch.cuda.is_current_stream_capturing()
            ):
                from vllm.model_executor.kernels.linear.mxfp8.b12x import (
                    _attach_m16_padded_2d,
                    _m16_zeropad_enabled,
                )

                if _m16_zeropad_enabled():
                    m_pad = (num_local_tokens + 15) & ~15
                    x_mxfp8_buf = torch.empty(
                        (m_pad, hidden_size),
                        dtype=torch.float8_e4m3fn,
                        device=a1.device,
                    )
                    x_mxfp8_buf[num_local_tokens:].zero_()
                    x_mxfp8 = x_mxfp8_buf[:num_local_tokens]
                    _attach_m16_padded_2d(x_mxfp8, x_mxfp8_buf)
            if x_mxfp8 is None:
                x_mxfp8 = torch.empty(
                    (num_local_tokens, hidden_size),
                    dtype=torch.float8_e4m3fn,
                    device=a1.device,
                )
            x_mxfp8_scales = torch.empty(
                (num_local_tokens, packed_groups),
                dtype=torch.int32,
                device=a1.device,
            )
            if end0 > start0:
                _quantize_mxfp8_packed_into(
                    x_in[start0:end0],
                    x_mxfp8[start0:end0],
                    x_mxfp8_scales[start0:end0],
                )
            rest_quant_pending = end0 < num_local_tokens

        use_cuda_streams = (
            self._use_chunk_pipeline_cuda_streams(a1)
            if self._hybrid_chunk_pipeline
            else self._use_pipeline_cuda_streams(a1)
        )
        chunk_comm_stream = (
            self._chunk_comm_stream
            if self._hybrid_chunk_pipeline
            else self._pipeline_comm_stream
        )
        chunk_combine_stream = (
            self._chunk_combine_stream
            if self._hybrid_chunk_pipeline
            else self._pipeline_combine_stream
        )
        chunk_moe_stream = (
            self._chunk_moe_stream
            if self._hybrid_chunk_pipeline
            else self._pipeline_moe_stream
        )
        chunk_moe_green_sms = (
            self._chunk_moe_green_sms
            if self._hybrid_chunk_pipeline
            else self._pipeline_moe_green_sms
        )
        chunk_last_combine_stream = (
            self._chunk_last_combine_stream
            if self._hybrid_chunk_pipeline
            else self._pipeline_last_combine_stream
        )
        chunk_comm_disjoint = (
            self._chunk_comm_disjoint
            if self._hybrid_chunk_pipeline
            else self._pipeline_comm_disjoint
        )
        full_duplex = num_buf_slots >= 3 and (
            not use_cuda_streams or chunk_combine_stream is not None
        )

        # Pre-resolve persistent dispatch output tuples and NVFP4 combine
        # global scales on compute_stream before forking comm streams.
        slice_top_k = min(run_top_k, max_k)
        want_2slot_recv_payload = (
            full_duplex
            and not self._hybrid_chunk_pipeline
            and self._compact_dispatch
            and len({id(b) for b in chunk_buffers}) >= 3
        )
        dispatch_outs_by_pair: dict[
            tuple[int, int], tuple[torch.Tensor, ...] | None
        ] = {}
        if want_2slot_recv_payload:
            for s, b in enumerate(chunk_buffers):
                for r in (0, 1):
                    dispatch_outs_by_pair[(s, r)] = self._get_wave_dispatch_out(
                        b,
                        local_experts=local_num_experts,
                        hidden_size=hidden_size,
                        output_dtype="wire",
                        device=a1.device,
                        raw_x=x_mxfp8 if wire_mxfp8[s] else None,
                        raw_scales=x_mxfp8_scales if wire_mxfp8[s] else None,
                        top_k=slice_top_k,
                        compact=True,
                        recv_payload_slot=r,
                    )
            use_2slot_recv_payload = all(
                v is not None for v in dispatch_outs_by_pair.values()
            )
            dispatch_outs = tuple(
                dispatch_outs_by_pair[(s, s % 2)] for s in range(num_buf_slots)
            )
        else:
            use_2slot_recv_payload = False
            dispatch_outs = tuple(
                self._get_wave_dispatch_out(
                    b,
                    local_experts=local_num_experts,
                    hidden_size=hidden_size,
                    output_dtype="wire",
                    device=a1.device,
                    raw_x=x_mxfp8 if wire_mxfp8[s] else None,
                    raw_scales=x_mxfp8_scales if wire_mxfp8[s] else None,
                    top_k=slice_top_k,
                    compact=False if self._hybrid_chunk_pipeline else None,
                )
                for s, b in enumerate(chunk_buffers)
            )
        global_scales = tuple(
            self._get_combine_global_scale_for_shape(
                (
                    self.compact_output_rows(
                        num_experts=local_num_experts * self.num_dispatchers_,
                        world_size=self.num_dispatchers_,
                        capacity=self._resolve_buf_capacity(b),
                        top_k=min(
                            max(self._experts_per_token or 0, slice_top_k),
                            max_k,
                        ),
                    ),
                    1,
                )
                if self._compact_dispatch
                else (
                    local_num_experts,
                    self.num_dispatchers_ * self._resolve_buf_capacity(b),
                    1,
                ),
                a1.device,
            )
            if not planned[s] and self._needs_combine_global_scale(b)
            else None
            for s, b in enumerate(chunk_buffers)
        )
        compute_stream = current_stream() if use_cuda_streams else None
        disp_stream = chunk_comm_stream if use_cuda_streams else None
        comb_stream = (
            chunk_combine_stream if use_cuda_streams and full_duplex else disp_stream
        )
        # For single-chunk batches (num_chunks == 1), D(0) finishes before
        # MoE(0) starts and no D(1)/C(-1) overlaps MoE(0), so keep MoE(0) on
        # compute_stream with full GPU SMs while D(0) overlaps shared_experts
        # on disp_stream and C(0) runs fused combine on comb_stream.
        # Under 3-way hardware disjoint GreenCtx (full_duplex + comm_disjoint),
        # MoE stays on the isolated compute GreenCtx stream concurrently with
        # disjoint disp_stream and comb_stream.
        moe_stream = (
            chunk_moe_stream
            if use_cuda_streams
            and num_steps >= 2
            and chunk_moe_stream is not None
            and (not full_duplex or chunk_comm_disjoint)
            else compute_stream
        )
        use_moe_green_stream = (
            use_cuda_streams
            and moe_stream is not None
            and moe_stream is not compute_stream
        )
        moe_green_sms = chunk_moe_green_sms
        last_comb_stream = (
            chunk_last_combine_stream
            if use_cuda_streams
            and chunk_last_combine_stream is not None
            and not full_duplex
            else comb_stream
        )
        if use_cuda_streams:
            if self._ev_prep_done is None:
                self._ev_prep_done = torch.cuda.Event(enable_timing=False)
            if self._ev_rest_quant_done is None:
                self._ev_rest_quant_done = torch.cuda.Event(enable_timing=False)
            self._ensure_chunk_events(num_steps)
            for _t in (
                x_in,
                dispatch_topk_ids,
                weights_f32,
                x_mxfp8,
                x_mxfp8_scales,
                *dispatch_topk_ids_slices,
                *weights_f32_slices,
            ):
                self._record_stream(_t, disp_stream)
            if comb_stream is not None and comb_stream is not disp_stream:
                for _t in (
                    dispatch_topk_ids,
                    weights_f32,
                    *dispatch_topk_ids_slices,
                    *weights_f32_slices,
                ):
                    self._record_stream(_t, comb_stream)

        can_buf_accum = tuple(
            self._buffer_supports_combine_accumulate(b) for b in chunk_buffers
        )
        combine_fallback_tmps: list[torch.Tensor] = []

        def _dispatch_chunk(step_idx: int, slot: int) -> Any:
            chunk_idx, k_idx = step_plan[step_idx]
            start, end = chunk_ranges[chunk_idx]
            buf = chunk_buffers[slot]
            ids_c = dispatch_topk_ids_slices[k_idx][start:end]
            disp_out = (
                dispatch_outs_by_pair[(slot, step_idx % 2)]
                if use_2slot_recv_payload
                else dispatch_outs[slot]
            )
            weights = weights_f32_slices[k_idx][start:end] if planned[slot] else None
            if wire_mxfp8[slot]:
                assert x_mxfp8 is not None and x_mxfp8_scales is not None
                scales = x_mxfp8_scales[start:end]
                return self._dispatch(
                    buf, x_mxfp8[start:end], ids_c, disp_out, scales, weights
                )
            return self._dispatch(buf, x_in[start:end], ids_c, disp_out, None, weights)

        def _combine_chunk(
            step_idx: int,
            slot: int,
            expert_out: torch.Tensor,
            handle: Any,
            dest: torch.Tensor,
            accumulate: bool,
        ) -> Any:
            chunk_idx, k_idx = step_plan[step_idx]
            start, end = chunk_ranges[chunk_idx]
            step_accumulate = accumulate or (k_idx > 0)
            routing = (
                dispatch_topk_ids_slices[k_idx][start:end],
                weights_f32_slices[k_idx][start:end],
                global_scales[slot],
            )
            dest_slice = dest[start:end]
            if step_accumulate and not can_buf_accum[slot]:
                tmp = torch.empty_like(dest_slice)
                combine_fallback_tmps.append(tmp)
                res = self._combine(
                    chunk_buffers[slot],
                    expert_out,
                    handle,
                    tmp,
                    routing,
                    accumulate=False,
                )
                dest_slice.add_(tmp)
                return res
            return self._combine(
                chunk_buffers[slot],
                expert_out,
                handle,
                dest_slice,
                routing,
                accumulate=step_accumulate,
            )

        # 1. Enqueue D(0) on disp_stream immediately after chunk-0 quantization.
        d_slots: list[Any | None] = [None] * num_buf_slots
        d_refs: list[Any] = []
        rest_quant_waited = False
        if use_cuda_streams:
            assert compute_stream is not None
            assert disp_stream is not None
            assert self._ev_prep_done is not None
            self._ev_prep_done.record(compute_stream)
            with torch.cuda.stream(disp_stream):
                disp_stream.wait_event(self._ev_prep_done)
                d0 = _dispatch_chunk(0, 0)
                d_slots[0] = d0
                d_refs.append(d0)
                self._ev_chunk_d[0].record(disp_stream)
        else:
            d0 = _dispatch_chunk(0, 0)
            d_slots[0] = d0
            d_refs.append(d0)

        # Quantize remaining chunks 1..N-1 on compute_stream while D(0) runs.
        if rest_quant_pending:
            assert x_mxfp8 is not None and x_mxfp8_scales is not None
            _quantize_mxfp8_packed_into(
                x_in[end0:],
                x_mxfp8[end0:],
                x_mxfp8_scales[end0:],
            )
            if use_cuda_streams:
                assert compute_stream is not None
                assert self._ev_rest_quant_done is not None
                self._ev_rest_quant_done.record(compute_stream)

        # In 3-slot full-duplex mode, also queue D(1) onto disp_stream right
        # after D(0) so disp_stream stays busy while shared_experts + MoE(0) run.
        if full_duplex and num_steps >= 2:
            if use_cuda_streams:
                assert disp_stream is not None
                with torch.cuda.stream(disp_stream):
                    if (
                        rest_quant_pending
                        and step_plan[1][0] > 0
                        and not rest_quant_waited
                    ):
                        assert self._ev_rest_quant_done is not None
                        disp_stream.wait_event(self._ev_rest_quant_done)
                        rest_quant_waited = True
                    d1 = _dispatch_chunk(1, 1)
                    d_slots[1] = d1
                    d_refs.append(d1)
                    self._ev_chunk_d[1].record(disp_stream)
            else:
                d1 = _dispatch_chunk(1, 1)
                d_slots[1] = d1
                d_refs.append(d1)

        def _tensor_storage_ptr(t: Any) -> int | None:
            if not isinstance(t, torch.Tensor):
                return None
            untyped = getattr(t, "untyped_storage", None)
            if callable(untyped):
                return int(untyped().data_ptr())
            return int(t.data_ptr())

        def _storage_disjoint(out_t: torch.Tensor, se_in: Any) -> bool:
            out_ptr = _tensor_storage_ptr(out_t)
            if out_ptr is None or out_ptr == 0:
                return True
            tensors = (
                (se_in.data, se_in.scale, se_in.scale2)
                if isinstance(se_in, QuantizedActivation)
                else (se_in,)
            )
            return all(
                (ptr := _tensor_storage_ptr(t)) is None or ptr != out_ptr
                for t in tensors
            )

        se_input: SharedExpertsInput | None = None
        if shared_experts is not None:
            assert shared_experts_input is not None
            se_input = shared_experts_input
            if (
                x_mxfp8 is not None
                and x_mxfp8_scales is not None
                and not isinstance(se_input, QuantizedActivation)
                and se_input is a1
                and num_local_tokens > _SHARED_EXPERT_PREQUANT_MIN_ROWS
                and getattr(
                    getattr(
                        getattr(shared_experts, "_layer", None),
                        "gate_up_proj",
                        None,
                    ),
                    "prequantized_input",
                    False,
                )
            ):
                se_input = QuantizedActivation(
                    x_mxfp8,
                    x_mxfp8_scales.view(torch.uint8),
                    act_dtype,
                    a1.shape,
                    kMxfp8Dynamic,
                )

        defer_shared_to_tail_combine = bool(
            envs.VLLM_MOE_SHARED_EXPERT_OVERLAP_TAIL_COMBINE
            and use_cuda_streams
            and shared_experts is not None
            and se_input is not None
            and shared_experts.uses_mk_internal_overlap(shared_experts_input)
            and _storage_disjoint(output, se_input)
        )
        shared_green_stream = (
            chunk_moe_stream
            if use_cuda_streams
            and chunk_moe_stream is not None
            and chunk_moe_stream is not compute_stream
            and (not full_duplex or chunk_comm_disjoint)
            else None
        )
        split_shared_overlap = bool(
            getattr(envs, "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SPLIT_SHARED", False)
            and use_cuda_streams
            and not defer_shared_to_tail_combine
            and shared_experts is not None
            and se_input is not None
            and hasattr(shared_experts, "supports_split_forward")
            and shared_experts.supports_split_forward(se_input)
            and _storage_disjoint(output, se_input)
        )
        run_split_shared_on_green_stream = bool(
            split_shared_overlap
            and shared_green_stream is not None
            and _dispatch_before_shared_mode() == "always"
        )
        run_shared_on_moe_stream = (
            use_moe_green_stream
            and shared_experts is not None
            and not defer_shared_to_tail_combine
            and not split_shared_overlap
            and _dispatch_before_shared_mode() == "always"
        )
        moe_entry_recorded = False
        shared_waited_moe_entry = False
        wait_shared_w13_on_compute = False
        deferred_se_input: SharedExpertsInput | None = None
        split_shared_mid: SharedExpertsInput | None = None
        if shared_experts is not None:
            assert se_input is not None
            if defer_shared_to_tail_combine:
                deferred_se_input = se_input
            elif split_shared_overlap:
                if run_split_shared_on_green_stream:
                    assert compute_stream is not None
                    assert shared_green_stream is not None
                    if self._ev_moe_entry is None:
                        self._ev_moe_entry = torch.cuda.Event(enable_timing=False)
                    self._ev_moe_entry.record(compute_stream)
                    moe_entry_recorded = True
                    if isinstance(se_input, QuantizedActivation):
                        self._record_stream(se_input.data, shared_green_stream)
                        self._record_stream(se_input.scale, shared_green_stream)
                        self._record_stream(se_input.scale2, shared_green_stream)
                    else:
                        self._record_stream(se_input, shared_green_stream)
                    with torch.cuda.stream(shared_green_stream):
                        shared_green_stream.wait_event(self._ev_moe_entry)
                        split_shared_mid = shared_experts.forward_gate_up_act(
                            se_input,
                            SharedExpertsOrder.MK_INTERNAL_OVERLAPPED,
                        )
                        if split_shared_mid is not None and not use_moe_green_stream:
                            if getattr(self, "_ev_shared_w13_done", None) is None:
                                self._ev_shared_w13_done = torch.cuda.Event(
                                    enable_timing=False
                                )
                            assert self._ev_shared_w13_done is not None
                            self._ev_shared_w13_done.record(shared_green_stream)
                            wait_shared_w13_on_compute = True
                    if use_moe_green_stream:
                        shared_waited_moe_entry = True
                else:
                    split_shared_mid = shared_experts.forward_gate_up_act(
                        se_input,
                        SharedExpertsOrder.MK_INTERNAL_OVERLAPPED,
                    )
                if split_shared_mid is None:
                    split_shared_overlap = False
                    run_split_shared_on_green_stream = False
                    wait_shared_w13_on_compute = False
            elif run_shared_on_moe_stream:
                assert compute_stream is not None and moe_stream is not None
                if self._ev_moe_entry is None:
                    self._ev_moe_entry = torch.cuda.Event(enable_timing=False)
                self._ev_moe_entry.record(compute_stream)
                moe_entry_recorded = True
                shared_waited_moe_entry = True
                if isinstance(se_input, QuantizedActivation):
                    self._record_stream(se_input.data, moe_stream)
                    self._record_stream(se_input.scale, moe_stream)
                    self._record_stream(se_input.scale2, moe_stream)
                else:
                    self._record_stream(se_input, moe_stream)
                with torch.cuda.stream(moe_stream):
                    moe_stream.wait_event(self._ev_moe_entry)
                    shared_experts(
                        se_input,
                        SharedExpertsOrder.MK_INTERNAL_OVERLAPPED,
                    )
                se_out = shared_experts.pop_ready_output()
                if se_out is not None:
                    self._record_stream(se_out, compute_stream)
                    shared_experts.restore_output(se_out)
            else:
                shared_experts(
                    se_input,
                    SharedExpertsOrder.MK_INTERNAL_OVERLAPPED,
                )

        _pop_mhc = globals().get("pop_pending_mhc_coefficients")
        pending_mhc = _pop_mhc() if callable(_pop_mhc) else None
        if pending_mhc is not None:
            if use_cuda_streams:
                assert compute_stream is not None
                if not moe_entry_recorded:
                    if self._ev_moe_entry is None:
                        self._ev_moe_entry = torch.cuda.Event(enable_timing=False)
                    self._ev_moe_entry.record(compute_stream)
                    moe_entry_recorded = True
                pending_mhc(self._ev_moe_entry)
            else:
                pending_mhc(None)

        _pop_engram_sms = globals().get("pop_pending_engram_moe_sms_reserve")
        engram_sms_reserve = int(_pop_engram_sms()) if callable(_pop_engram_sms) else 0
        eff_moe_green_sms = (
            max(max(1, moe_green_sms // 2), moe_green_sms - engram_sms_reserve)
            if moe_green_sms is not None and engram_sms_reserve > 0
            else moe_green_sms
        )

        combine_out = output
        combine_accumulate = False
        if (
            want_accumulate_shared
            and shared_experts is not None
            and self.supports_chunk_pipeline_combine_accumulate()
        ):
            ready_shared = shared_experts.pop_ready_output()
            if ready_shared is not None:
                if (
                    ready_shared.shape == output.shape
                    and ready_shared.dtype == output.dtype
                    and ready_shared.device == output.device
                    and ready_shared.is_contiguous()
                ):
                    combine_out = ready_shared
                    combine_accumulate = True
                else:
                    shared_experts.restore_output(ready_shared)

        ws13_slots: tuple[torch.Tensor, torch.Tensor] | None = None
        workspace2: torch.Tensor | None = None
        expert_out_slots: tuple[torch.Tensor, torch.Tensor] | None = None
        apply_with_num_sms_fn = getattr(fused_experts, "apply_with_num_sms", None)
        has_apply_with_num_sms = callable(apply_with_num_sms_fn)
        apply_w13_fn = getattr(fused_experts, "apply_w13_and_prepare_w2", None)
        apply_w2_fn = getattr(fused_experts, "apply_w2", None)
        has_split_w13_w2 = callable(apply_w13_fn) and callable(apply_w2_fn)
        prefetch_ahead = num_buf_slots - 1 if full_duplex else 1
        split_w2_min_tokens = (
            envs.VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SPLIT_W2_MIN_TOKENS
        )
        split_w2_base = (
            use_moe_green_stream
            and eff_moe_green_sms is not None
            and has_split_w13_w2
            and num_steps >= 2
            and not full_duplex
        )

        def _should_split_w2_for_step(step_idx: int) -> bool:
            if not split_w2_base:
                return False
            if split_w2_min_tokens < 0:
                return True
            if split_w2_min_tokens == 0:
                return False
            chunk_idx = step_plan[step_idx][0]
            step_tokens = (
                chunk_sizes[chunk_idx] if chunk_sizes is not None else chunk_cap
            )
            return step_tokens >= split_w2_min_tokens

        split_w2_first = _should_split_w2_for_step(0)
        split_w2_last = _should_split_w2_for_step(num_steps - 1)

        chunk_global_tokens: list[int] | None = None
        _is_fwd_ctx = globals().get("is_forward_context_available")
        _get_fwd_ctx = globals().get("get_forward_context")
        _compute_chunks_fn = globals().get("_compute_chunk_global_tokens")
        if (
            callable(_is_fwd_ctx)
            and callable(_get_fwd_ctx)
            and callable(_compute_chunks_fn)
            and _is_fwd_ctx()
        ):
            dp_meta = _get_fwd_ctx().dp_metadata
            if dp_meta is not None:
                rank_sizes = (
                    dp_meta.local_sizes
                    if dp_meta.local_sizes is not None
                    else dp_meta.num_tokens_across_dp_cpu.tolist()
                )
                chunk_global_tokens = _compute_chunks_fn(
                    rank_sizes, num_chunks, chunk_cap, chunk_sizes
                )
        chunk_tokens_override = getattr(
            fused_experts, "_chunk_global_tokens_override", None
        )
        compact_cap_active_fn = getattr(
            fused_experts, "compact_row_cap_is_active", None
        )
        resolve_compact_rows_fn = getattr(
            fused_experts, "resolve_compact_exec_rows", None
        )
        alloc_compact_fallback_fn = getattr(
            fused_experts, "allocate_compact_fallback_buffers", None
        )
        compact_rows_override_fn = getattr(
            fused_experts, "_compact_exec_rows_override", None
        )
        has_compact_row_cap = bool(
            self._compact_dispatch
            and callable(compact_cap_active_fn)
            and callable(resolve_compact_rows_fn)
            and callable(alloc_compact_fallback_fn)
            and compact_cap_active_fn()
        )

        def _maybe_alloc_compact_fallback(
            expert_offsets_cur: torch.Tensor | None,
            topk_ids_cur: torch.Tensor,
            a1q_cur: torch.Tensor,
            ws13_cur: torch.Tensor,
            ws2_cur: torch.Tensor,
            expert_out_cur: torch.Tensor,
            record_stream_cur: torch.cuda.Stream | None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Any]:
            if not has_compact_row_cap or expert_offsets_cur is None:
                return ws13_cur, ws2_cur, expert_out_cur, None
            assert callable(resolve_compact_rows_fn)
            assert callable(alloc_compact_fallback_fn)
            active_rows = resolve_compact_rows_fn(
                expert_offsets=expert_offsets_cur,
                topk_ids=topk_ids_cur,
                full_input_rows=a1q_cur.size(0),
            )
            if active_rows > expert_out_cur.size(0):
                ws13_cur, ws2_cur, expert_out_cur = alloc_compact_fallback_fn(
                    compact_rows=active_rows,
                    in_dtype=act_dtype,
                    device=a1q_cur.device,
                    M=topk_ids_cur.size(0),
                    topk=topk_ids_cur.size(1),
                    activation=activation,
                )
                combine_fallback_tmps.append(expert_out_cur)
                if record_stream_cur is not None:
                    self._record_stream(ws13_cur, record_stream_cur)
                    self._record_stream(ws2_cur, record_stream_cur)
                    self._record_stream(expert_out_cur, record_stream_cur)
            cm = (
                compact_rows_override_fn(active_rows)
                if callable(compact_rows_override_fn)
                else None
            )
            return ws13_cur, ws2_cur, expert_out_cur, cm

        def _launch_prefetch_dispatch(d_next_idx: int) -> None:
            nonlocal rest_quant_waited
            d_next_slot = d_next_idx % num_buf_slots
            if use_cuda_streams:
                assert disp_stream is not None
                with torch.cuda.stream(disp_stream):
                    if (
                        rest_quant_pending
                        and step_plan[d_next_idx][0] > 0
                        and not rest_quant_waited
                    ):
                        assert self._ev_rest_quant_done is not None
                        disp_stream.wait_event(self._ev_rest_quant_done)
                        rest_quant_waited = True
                    if d_next_idx >= num_buf_slots:
                        # Wait for C(d_next_idx - num_buf_slots) before
                        # reusing buf[d_next_slot] and meta[d_next_slot].
                        disp_stream.wait_event(
                            self._ev_chunk_c[d_next_idx - num_buf_slots]
                        )
                    if use_2slot_recv_payload and d_next_idx >= 2:
                        # Wait for MoE(d_next_idx - 2) before overwriting
                        # shared recv_x/recv_scales[d_next_idx % 2].
                        disp_stream.wait_event(self._ev_chunk_moe[d_next_idx - 2])
                    d_next = _dispatch_chunk(d_next_idx, d_next_slot)
                    d_slots[d_next_slot] = d_next
                    d_refs.append(d_next)
                    self._ev_chunk_d[d_next_idx].record(disp_stream)
            else:
                d_next = _dispatch_chunk(d_next_idx, d_next_slot)
                d_slots[d_next_slot] = d_next
                d_refs.append(d_next)

        # 2. Multi-buffered pipeline loop across steps 0 .. num_steps - 1.
        for c in range(num_steps):
            buf_slot = c % num_buf_slots
            ws_slot = c % 2
            d_next_idx = c + prefetch_ahead
            if not use_2slot_recv_payload and d_next_idx < num_steps:
                _launch_prefetch_dispatch(d_next_idx)

            d_c = d_slots[buf_slot]
            assert d_c is not None
            chunk_c, k_c = step_plan[c]
            start_c, end_c = chunk_ranges[chunk_c]
            topk_ids_c = topk_ids_slices[k_c][start_c:end_c]
            topk_weights_c = topk_weights_slices[k_c][start_c:end_c]
            expert_offsets_c = (
                getattr(d_c.handle, "expert_offsets", None)
                if self._compact_dispatch
                else None
            )
            expert_tokens_meta_c = mk.ExpertTokensMetadata(
                expert_num_tokens=d_c.counts,
                expert_num_tokens_cpu=None,
                expert_offsets=expert_offsets_c,
            )

            def _run_chunk_moe(
                *,
                c: int = c,
                buf_slot: int = buf_slot,
                ws_slot: int = ws_slot,
                d_c: Any = d_c,
                chunk_c: Any = chunk_c,
                topk_ids_c: torch.Tensor = topk_ids_c,
                topk_weights_c: torch.Tensor = topk_weights_c,
                expert_offsets_c: Any = expert_offsets_c,
                expert_tokens_meta_c: mk.ExpertTokensMetadata = expert_tokens_meta_c,
            ) -> torch.Tensor:
                nonlocal ws13_slots, workspace2, expert_out_slots
                if use_cuda_streams:
                    assert moe_stream is not None
                    if (
                        use_moe_green_stream
                        and c == 0
                        and not shared_waited_moe_entry
                    ):
                        assert self._ev_moe_entry is not None
                        moe_stream.wait_event(self._ev_moe_entry)
                    if c == 0 and wait_shared_w13_on_compute:
                        assert self._ev_shared_w13_done is not None
                        moe_stream.wait_event(self._ev_shared_w13_done)
                    if c == 1 and split_w2_first:
                        moe_stream.wait_event(self._ev_chunk_moe[0])
                    if c >= 2:
                        moe_stream.wait_event(self._ev_chunk_c[c - 2])
                    moe_stream.wait_event(self._ev_chunk_d[c])
                if use_cuda_streams and dispatch_outs[buf_slot] is None:
                    self._record_stream(d_c.data, moe_stream)
                    self._record_stream(d_c.scales, moe_stream)
                    self._record_stream(d_c.counts, moe_stream)
                    self._record_stream(expert_offsets_c, moe_stream)
                a1q_c, a1q_scale_c = self._postprocess_recv(
                    d_c.data,
                    d_c.scales,
                    d_c.counts,
                    quant_config,
                    defer_input_quant,
                    dispatch_dtypes[buf_slot],
                    wire_fp8[buf_slot],
                    wire_mxfp8[buf_slot],
                )
                if ws13_slots is None:
                    ws13_slots, workspace2, expert_out_slots = (
                        self._allocate_chunk_pipeline_buffers(
                            fused_experts,
                            in_dtype=act_dtype,
                            a1q=a1q_c,
                            w1=w1,
                            w2=w2,
                            topk_ids=topk_ids_alloc,
                            activation=activation,
                            global_num_experts=global_num_experts,
                            local_num_experts=local_num_experts,
                            expert_tokens_meta=expert_tokens_meta_c,
                        )
                    )
                assert (
                    ws13_slots is not None
                    and workspace2 is not None
                    and expert_out_slots is not None
                )
                ws13_c = ws13_slots[ws_slot]
                ws2_c = workspace2
                expert_out_c_local = expert_out_slots[ws_slot]
                if use_moe_green_stream and eff_moe_green_sms is not None:
                    chunk_w13_sms: int | None = eff_moe_green_sms
                    chunk_w2_sms: int | None = eff_moe_green_sms
                elif num_steps == 1:
                    chunk_w13_sms, chunk_w2_sms = None, None
                else:
                    chunk_w13_sms, chunk_w2_sms = (
                        self._resolve_chunk_w13_w2_sms(
                            c, num_steps, full_duplex, a1.device
                        )
                        if has_apply_with_num_sms
                        else (None, None)
                    )
                    if engram_sms_reserve > 0:
                        if chunk_w13_sms is not None:
                            chunk_w13_sms = max(
                                max(1, chunk_w13_sms // 2),
                                chunk_w13_sms - engram_sms_reserve,
                            )
                        if chunk_w2_sms is not None:
                            chunk_w2_sms = max(
                                max(1, chunk_w2_sms // 2),
                                chunk_w2_sms - engram_sms_reserve,
                            )
                override_cm = (
                    chunk_tokens_override(chunk_global_tokens[chunk_c])
                    if (
                        callable(chunk_tokens_override)
                        and chunk_global_tokens is not None
                    )
                    else None
                )
                if override_cm is not None:
                    override_cm.__enter__()
                compact_rows_cm = None
                try:
                    ws13_c, ws2_c, expert_out_c_local, compact_rows_cm = (
                        _maybe_alloc_compact_fallback(
                            expert_offsets_c,
                            topk_ids_c,
                            a1q_c,
                            ws13_c,
                            ws2_c,
                            expert_out_c_local,
                            moe_stream if use_cuda_streams else None,
                        )
                    )
                    if compact_rows_cm is not None:
                        compact_rows_cm.__enter__()
                    if (
                        chunk_w13_sms is not None or chunk_w2_sms is not None
                    ) and callable(apply_with_num_sms_fn):
                        sms_kwargs: dict[str, int | None] = {"num_sms": chunk_w13_sms}
                        if chunk_w2_sms != chunk_w13_sms:
                            sms_kwargs["w2_num_sms"] = chunk_w2_sms
                        unfinalized = apply_with_num_sms_fn(
                            output=expert_out_c_local,
                            hidden_states=a1q_c,
                            w1=w1,
                            w2=w2,
                            topk_weights=topk_weights_c,
                            topk_ids=topk_ids_c,
                            activation=activation,
                            global_num_experts=global_num_experts,
                            expert_map=expert_map,
                            a1q_scale=a1q_scale_c,
                            a2_scale=fused_experts.a2_scale,
                            workspace13=ws13_c,
                            workspace2=ws2_c,
                            expert_tokens_meta=expert_tokens_meta_c,
                            apply_router_weight_on_input=False,
                            **sms_kwargs,
                        )
                    else:
                        unfinalized = fused_experts.apply(
                            output=expert_out_c_local,
                            hidden_states=a1q_c,
                            w1=w1,
                            w2=w2,
                            topk_weights=topk_weights_c,
                            topk_ids=topk_ids_c,
                            activation=activation,
                            global_num_experts=global_num_experts,
                            expert_map=expert_map,
                            a1q_scale=a1q_scale_c,
                            a2_scale=fused_experts.a2_scale,
                            workspace13=ws13_c,
                            workspace2=ws2_c,
                            expert_tokens_meta=expert_tokens_meta_c,
                            apply_router_weight_on_input=False,
                        )
                finally:
                    if compact_rows_cm is not None:
                        compact_rows_cm.__exit__(None, None, None)
                    if override_cm is not None:
                        override_cm.__exit__(None, None, None)
                if isinstance(unfinalized, mk.UnfinalizedMoEOutput):
                    raise RuntimeError(
                        "Cross-chunk RDMA pipeline cannot return UnfinalizedMoEOutput."
                    )
                if use_moe_green_stream:
                    self._record_stream(topk_ids_c, moe_stream)
                    self._record_stream(topk_weights_c, moe_stream)
                    self._ev_chunk_moe[c].record(moe_stream)
                return expert_out_c_local

            if use_moe_green_stream:
                assert compute_stream is not None and moe_stream is not None
                if c == 0:
                    if ws13_slots is None and wire_mxfp8[buf_slot]:
                        ws13_slots, workspace2, expert_out_slots = (
                            self._allocate_chunk_pipeline_buffers(
                                fused_experts,
                                in_dtype=act_dtype,
                                a1q=d_c.data,
                                w1=w1,
                                w2=w2,
                                topk_ids=topk_ids_alloc,
                                activation=activation,
                                global_num_experts=global_num_experts,
                                local_num_experts=local_num_experts,
                                expert_tokens_meta=expert_tokens_meta_c,
                            )
                        )
                        for _t in (*ws13_slots, workspace2, *expert_out_slots):
                            self._record_stream(_t, moe_stream)
                    if not moe_entry_recorded:
                        if self._ev_moe_entry is None:
                            self._ev_moe_entry = torch.cuda.Event(enable_timing=False)
                        self._ev_moe_entry.record(compute_stream)
                        moe_entry_recorded = True
                if (c == 0 and split_w2_first) or (
                    c == num_steps - 1 and split_w2_last
                ):
                    assert callable(apply_w13_fn) and callable(apply_w2_fn)
                    if c == 0:
                        if self._ev_w13_first is None:
                            self._ev_w13_first = torch.cuda.Event(enable_timing=False)
                        ev_w13 = self._ev_w13_first
                    else:
                        if self._ev_w13_last is None:
                            self._ev_w13_last = torch.cuda.Event(enable_timing=False)
                        ev_w13 = self._ev_w13_last
                    with torch.cuda.stream(moe_stream):
                        if c == 0 and not shared_waited_moe_entry:
                            assert self._ev_moe_entry is not None
                            moe_stream.wait_event(self._ev_moe_entry)
                        if c == 1 and split_w2_first:
                            moe_stream.wait_event(self._ev_chunk_moe[0])
                        if c >= 2:
                            moe_stream.wait_event(self._ev_chunk_c[c - 2])
                        moe_stream.wait_event(self._ev_chunk_d[c])
                        if dispatch_outs[buf_slot] is None:
                            self._record_stream(d_c.data, moe_stream)
                            self._record_stream(d_c.scales, moe_stream)
                            self._record_stream(d_c.counts, moe_stream)
                            self._record_stream(expert_offsets_c, moe_stream)
                        a1q_c, a1q_scale_c = self._postprocess_recv(
                            d_c.data,
                            d_c.scales,
                            d_c.counts,
                            quant_config,
                            defer_input_quant,
                            dispatch_dtypes[buf_slot],
                            wire_fp8[buf_slot],
                            wire_mxfp8[buf_slot],
                        )
                        if ws13_slots is None:
                            ws13_slots, workspace2, expert_out_slots = (
                                self._allocate_chunk_pipeline_buffers(
                                    fused_experts,
                                    in_dtype=act_dtype,
                                    a1q=a1q_c,
                                    w1=w1,
                                    w2=w2,
                                    topk_ids=topk_ids_alloc,
                                    activation=activation,
                                    global_num_experts=global_num_experts,
                                    local_num_experts=local_num_experts,
                                    expert_tokens_meta=expert_tokens_meta_c,
                                )
                            )
                        assert (
                            ws13_slots is not None
                            and workspace2 is not None
                            and expert_out_slots is not None
                        )
                        ws13_split = ws13_slots[ws_slot]
                        ws2_split = workspace2
                        expert_out_c = expert_out_slots[ws_slot]
                        split_override_cm = (
                            chunk_tokens_override(chunk_global_tokens[chunk_c])
                            if (
                                callable(chunk_tokens_override)
                                and chunk_global_tokens is not None
                            )
                            else None
                        )
                        if split_override_cm is not None:
                            split_override_cm.__enter__()
                        split_compact_cm = None
                        try:
                            ws13_split, ws2_split, expert_out_c, split_compact_cm = (
                                _maybe_alloc_compact_fallback(
                                    expert_offsets_c,
                                    topk_ids_c,
                                    a1q_c,
                                    ws13_split,
                                    ws2_split,
                                    expert_out_c,
                                    moe_stream,
                                )
                            )
                            if split_compact_cm is not None:
                                split_compact_cm.__enter__()
                            w2_in, w2_s, w2_s2, valid_m_split, hdim_split = (
                                apply_w13_fn(
                                    hidden_states=a1q_c,
                                    w1=w1,
                                    topk_ids=topk_ids_c,
                                    activation=activation,
                                    a1q_scale=a1q_scale_c,
                                    workspace13=ws13_split,
                                    workspace2=ws2_split,
                                    expert_tokens_meta=expert_tokens_meta_c,
                                    apply_router_weight_on_input=False,
                                    num_sms=eff_moe_green_sms,
                                )
                            )
                        finally:
                            if split_compact_cm is not None:
                                split_compact_cm.__exit__(None, None, None)
                            if split_override_cm is not None:
                                split_override_cm.__exit__(None, None, None)
                        self._record_stream(topk_ids_c, moe_stream)
                        self._record_stream(topk_weights_c, moe_stream)
                        ev_w13.record(moe_stream)
                    compute_stream.wait_event(ev_w13)
                    if c == 0 and num_steps >= 2:
                        # D(1) overlaps w13(0) on comm_stream; wait for D(1) so
                        # w2(0) owns all 188 SMs with zero comm contention.
                        compute_stream.wait_event(self._ev_chunk_d[1])
                    if c > 0:
                        compute_stream.wait_event(self._ev_chunk_c[c - 1])
                    self._record_stream(w2_in, compute_stream)
                    if w2_s is not None:
                        self._record_stream(w2_s, compute_stream)
                    if w2_s2 is not None:
                        self._record_stream(w2_s2, compute_stream)
                    self._record_stream(ws13_split, compute_stream)
                    self._record_stream(ws2_split, compute_stream)
                    self._record_stream(expert_out_c, compute_stream)
                    if dispatch_outs[buf_slot] is None:
                        self._record_stream(d_c.counts, compute_stream)
                        self._record_stream(expert_offsets_c, compute_stream)
                    apply_w2_fn(
                        output=expert_out_c,
                        w2_inputs=w2_in,
                        w2=w2,
                        w2_input_scale=w2_s,
                        w2_input_scale_2=w2_s2,
                        valid_shape_m=valid_m_split,
                        hidden_dim=hdim_split,
                        expert_tokens_meta=expert_tokens_meta_c,
                        num_sms=None,
                    )
                    self._ev_chunk_moe[c].record(compute_stream)
                else:
                    with torch.cuda.stream(moe_stream):
                        expert_out_c = _run_chunk_moe()
            else:
                expert_out_c = _run_chunk_moe()

            if use_cuda_streams:
                assert compute_stream is not None
                assert comb_stream is not None
                if not use_moe_green_stream:
                    self._ev_chunk_moe[c].record(compute_stream)
                is_last_chunk = c == num_steps - 1
                c_stream = last_comb_stream if is_last_chunk else comb_stream
                assert c_stream is not None
                with torch.cuda.stream(c_stream):
                    if is_last_chunk and c_stream is not comb_stream and c > 0:
                        c_stream.wait_event(self._ev_chunk_c[c - 1])
                    c_stream.wait_event(self._ev_chunk_moe[c])
                    _combine_chunk(
                        c,
                        buf_slot,
                        expert_out_c,
                        d_c.handle,
                        combine_out,
                        combine_accumulate,
                    )
                    self._ev_chunk_c[c].record(c_stream)
                if use_moe_green_stream or (
                    expert_out_slots is not None
                    and expert_out_c is not expert_out_slots[ws_slot]
                ):
                    self._record_stream(expert_out_c, c_stream)
                plan_obj = getattr(d_c.handle, "_combine_plan", None)
                if plan_obj is not None:
                    for _pt in getattr(plan_obj, "tensors", ()):
                        self._record_stream(_pt, c_stream)
                if dispatch_outs[buf_slot] is None and expert_offsets_c is not None:
                    self._record_stream(expert_offsets_c, c_stream)
            else:
                if c == num_steps - 1:
                    _pop_c_last_ovl = globals().get("pop_pending_post_moe1_overlap")
                    pending_c_last_overlap = (
                        _pop_c_last_ovl() if callable(_pop_c_last_ovl) else None
                    )
                    if pending_c_last_overlap is not None:
                        pending_c_last_overlap()
                _combine_chunk(
                    c,
                    buf_slot,
                    expert_out_c,
                    d_c.handle,
                    combine_out,
                    combine_accumulate,
                )

            if use_2slot_recv_payload and d_next_idx < num_steps:
                # Launch D(c + 2) after MoE(c) records ev_chunk_moe[c] so
                # disp_stream waits on MoE(c) before reusing recv_x[c % 2],
                # preserving full 3-way D(c + 2) || MoE(c + 1) || C(c) overlap.
                _launch_prefetch_dispatch(d_next_idx)

        # 3. Rejoin compute_stream after the final combine, or defer C(last)
        #    so the next boundary's leading chunks overlap with C(last).
        if use_cuda_streams:
            assert compute_stream is not None
            last_idx = num_steps - 1
            tail_shared_ev: torch.cuda.Event | None = None
            split_shared_mid_keepalive: Any = None
            if defer_shared_to_tail_combine and use_moe_green_stream:
                assert (
                    shared_experts is not None
                    and deferred_se_input is not None
                    and moe_stream is not None
                )
                if isinstance(deferred_se_input, QuantizedActivation):
                    self._record_stream(deferred_se_input.data, moe_stream)
                    self._record_stream(deferred_se_input.scale, moe_stream)
                    self._record_stream(deferred_se_input.scale2, moe_stream)
                else:
                    self._record_stream(deferred_se_input, moe_stream)
                if self._ev_shared_w2_done is None:
                    self._ev_shared_w2_done = torch.cuda.Event(enable_timing=False)
                with torch.cuda.stream(moe_stream):
                    if split_w2_last:
                        moe_stream.wait_event(self._ev_chunk_moe[last_idx])
                    shared_experts(
                        deferred_se_input,
                        SharedExpertsOrder.MK_INTERNAL_OVERLAPPED,
                    )
                    self._ev_shared_w2_done.record(moe_stream)
                se_out = shared_experts.pop_ready_output()
                if se_out is not None:
                    self._record_stream(se_out, compute_stream)
                    shared_experts.restore_output(se_out)
                tail_shared_ev = self._ev_shared_w2_done
            elif split_shared_overlap and run_split_shared_on_green_stream:
                assert (
                    shared_experts is not None
                    and split_shared_mid is not None
                    and shared_green_stream is not None
                )
                if self._ev_shared_w2_done is None:
                    self._ev_shared_w2_done = torch.cuda.Event(enable_timing=False)
                with torch.cuda.stream(shared_green_stream):
                    if split_w2_last or not use_moe_green_stream:
                        shared_green_stream.wait_event(self._ev_chunk_moe[last_idx])
                    se_out = shared_experts.forward_down_proj(
                        split_shared_mid,
                        store_output=True,
                    )
                    self._ev_shared_w2_done.record(shared_green_stream)
                self._record_stream(se_out, compute_stream)
                tail_shared_ev = self._ev_shared_w2_done
                split_shared_mid_keepalive = split_shared_mid
                split_shared_mid = None
            if use_moe_green_stream:
                compute_stream.wait_event(self._ev_chunk_moe[last_idx])
            _pop_c_last_ovl = globals().get("pop_pending_post_moe1_overlap")
            pending_c_last_overlap = (
                _pop_c_last_ovl() if callable(_pop_c_last_ovl) else None
            )
            if pending_c_last_overlap is not None:
                pending_c_last_overlap()
            if defer_shared_to_tail_combine:
                if tail_shared_ev is not None:
                    compute_stream.wait_event(tail_shared_ev)
                else:
                    assert (
                        shared_experts is not None and deferred_se_input is not None
                    )
                    shared_experts(
                        deferred_se_input,
                        SharedExpertsOrder.MK_INTERNAL_OVERLAPPED,
                    )
            elif split_shared_overlap:
                if tail_shared_ev is not None:
                    compute_stream.wait_event(tail_shared_ev)
                    del split_shared_mid_keepalive
                else:
                    assert shared_experts is not None and split_shared_mid is not None
                    shared_experts.forward_down_proj(
                        split_shared_mid,
                        store_output=True,
                    )
                    split_shared_mid = None
            last_chunk_idx, _ = step_plan[last_idx]
            last_start, _ = chunk_ranges[last_chunk_idx]
            allow_separate_shared_defer = bool(
                getattr(self, "_chunk_pipeline_defer_separate_shared", False)
            )
            can_defer_last = (
                want_defer_last
                and not defer_shared_to_tail_combine
                and (
                    combine_accumulate
                    or shared_experts is None
                    or allow_separate_shared_defer
                )
                and envs.VLLM_FLASHINFER_RDMA_DEFER_LAST_COMBINE
                and last_start > 0
            )
            if can_defer_last:
                compute_stream.wait_event(self._ev_chunk_c[last_idx - 1])
                self._record_stream(combine_out, last_comb_stream)
                for _t in (
                    dispatch_topk_ids,
                    weights_f32,
                    *dispatch_topk_ids_slices,
                    *weights_f32_slices,
                ):
                    self._record_stream(_t, last_comb_stream)
                if expert_out_slots is not None:
                    self._record_stream(
                        expert_out_slots[last_idx % 2], last_comb_stream
                    )
                register_pending_chunk_combine(
                    PendingChunkCombine(
                        tensor_data_ptr=combine_out.data_ptr(),
                        ready_rows=last_start,
                        done_event=self._ev_chunk_c[last_idx],
                        keepalive=(
                            combine_out,
                            dispatch_topk_ids,
                            weights_f32,
                            dispatch_topk_ids_slices,
                            weights_f32_slices,
                            combine_fallback_tmps,
                            d_refs,
                            ws13_slots,
                            expert_out_slots,
                            workspace2,
                        ),
                    )
                )
            else:
                prefetching_after = False
                if (
                    l2_prefetcher is not None
                    and shared_experts is not None
                    and (
                        not in_cudagraph_capture_or_warmup()
                        or getattr(shared_experts, "_prefetch_after_table", None)
                        is not None
                    )
                ):
                    table = shared_experts.prefetch_after_table()
                    if table is not None:
                        prefetching_after = bool(l2_prefetcher.fork((), table))
                try:
                    compute_stream.wait_event(self._ev_chunk_c[last_idx])
                finally:
                    if prefetching_after and l2_prefetcher is not None:
                        l2_prefetcher.join()

        return combine_out

    def _map_global_to_physical_ids(self, topk_ids: torch.Tensor) -> torch.Tensor:
        if self.global_to_physical is None:
            return topk_ids
        # Preserve negative (-1) sentinel slots without indexing the last entry.
        safe_ids = topk_ids.clamp(min=0)
        mapped = self.global_to_physical[safe_ids]
        return torch.where(topk_ids >= 0, mapped, topk_ids)

    @staticmethod
    def _use_wire_fp8_output(
        dispatch_dtype: str | None,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool,
    ) -> bool:
        return (
            not defer_input_quant
            and dispatch_dtype == "fp8"
            and _takes_fp8_block_input(quant_config)
        )

    def _get_combine_global_scale_for_shape(
        self, expected_shape: tuple[int, ...], device: torch.device
    ) -> torch.Tensor:
        cached = self._combine_global_scale
        if (
            cached is not None
            and cached.device == device
            and cached.ndim == len(expected_shape)
            and cached.shape[1:] == expected_shape[1:]
            and cached.shape[0] >= expected_shape[0]
        ):
            if cached.shape[0] == expected_shape[0]:
                return cached
            return cached[: expected_shape[0]]
        scale = torch.full(
            expected_shape,
            self.nvfp4_global_scale,
            dtype=torch.float32,
            device=device,
        )
        # Never retain a tensor allocated from a CUDA Graph capture / throwaway
        # pool on `self`; its backing storage may be freed after capture ends.
        if not (device.type == "cuda" and _is_current_stream_capturing()):
            self._combine_global_scale = scale
        return scale

    def _get_combine_global_scale(
        self, fused_expert_output: torch.Tensor
    ) -> torch.Tensor:
        if fused_expert_output.ndim == 2:
            expected_shape: tuple[int, ...] = (fused_expert_output.shape[0], 1)
        else:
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
        dispatch_dtype: str,
        wire_fp8: bool,
        wire_mxfp8: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if wire_mxfp8:
            return recv_x, recv_scales

        if wire_fp8:
            fp8_dtype = current_platform.fp8_dtype()
            return recv_x.view(fp8_dtype), recv_scales

        if dispatch_dtype == "fp8":
            fp8_dtype = current_platform.fp8_dtype()
            recv_x = _dequantize_fp8_wire_batched(
                recv_x.view(fp8_dtype), recv_scales, expert_num_tokens
            )
        elif dispatch_dtype == "nvfp4":
            recv_x = _dequantize_nvfp4_wire_batched(
                recv_x, recv_scales, expert_num_tokens, self.nvfp4_global_scale
            )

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

    def run_single_wave_split_shared(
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
        run_fused_experts: Callable[
            [torch.Tensor, torch.Tensor | None, mk.ExpertTokensMetadata | None],
            torch.Tensor | mk.UnfinalizedMoEOutput,
        ],
        shared_experts: SharedExperts | None = None,
        shared_experts_input: SharedExpertsInput | None = None,
        l2_prefetcher: Any | None = None,
        a1_scale: torch.Tensor | None = None,
        in_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Execute 1-Wave monolithic RDMA MoE with split shared-experts overlap:
        1. ``dispatch`` on high-priority ``dispatch_stream`` overlapped with
           ``shared_experts.forward_gate_up_act()`` (w13 + act) on primary
           ``compute_stream``.
        2. Full-SM routed experts (``run_fused_experts``) on primary
           ``compute_stream`` (no static compute GreenCtx SM cut).
        3. ``combine`` on high-priority ``combine_stream`` (primary or opt-in
           combine-only comm GreenCtx) overlapped with
           ``shared_experts.forward_down_proj()`` (w2) on primary
           ``compute_stream``.

        Falls back safely to overlapping whole ``shared_experts`` with
        ``dispatch`` + inline ``combine`` whenever ``shared_experts`` cannot
        split, and to inline execution when ``shared_experts`` already ran
        outside MK overlap or on non-CUDA tensors. Strictly 0-ULP bit-identical
        and FULL CUDA Graph compatible.
        """
        if self._expert_pipeline or self._chunk_pipeline:
            raise RuntimeError(
                "run_single_wave_split_shared() is only valid for 1-wave "
                "monolithic FlashInferRdmaPrepareAndFinalize."
            )
        assert isinstance(
            fused_experts.finalize_weight_and_reduce_impl(),
            TopKWeightAndReduceDelegate,
        ), "Weight application and reduction happen in the RDMA combine kernel."

        prequantized_mxfp8 = a1_scale is not None
        if prequantized_mxfp8:
            if a1.dtype != torch.float8_e4m3fn:
                raise ValueError(
                    "FlashInfer RDMA MoE AlltoAll pre-quantized input requires "
                    f"float8_e4m3fn activations, got {a1.dtype}."
                )
        elif a1.dtype != torch.bfloat16:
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

        act_dtype = in_dtype if in_dtype is not None else a1.dtype
        buf = self._buffer(0)
        quant_config = fused_experts.quant_config
        defer_input_quant = fused_experts.expects_unquantized_inputs

        x_in = a1.contiguous()
        dispatch_topk_ids = (
            self._map_global_to_physical_ids(topk_ids).to(torch.int32).contiguous()
        )
        dispatch_dtype = buf.dispatch_dtype
        wire_mxfp8, wire_fp8 = self._wire_modes(buf, quant_config, defer_input_quant)

        x_mxfp8: torch.Tensor | None = None
        x_mxfp8_scales: torch.Tensor | None = None
        if prequantized_mxfp8:
            if not wire_mxfp8:
                raise ValueError(
                    "Pre-quantized MXFP8 input requires raw MXFP8 RDMA dispatch."
                )
            assert a1_scale is not None
            x_mxfp8 = x_in
            x_mxfp8_scales = _pack_mxfp8_scales_int32(a1_scale, a1.size(0), hidden_size)
        elif wire_mxfp8:
            x_mxfp8, x_mxfp8_scales = _quantize_mxfp8_packed(x_in)

        planned = self._is_planned_reduction(buf)
        dispatch_weights = (
            topk_weights.to(torch.float32).contiguous() if planned else None
        )

        is_hook_split_mode = self._one_wave_shared_overlap_mode == "hook_split"
        is_hook_combine_mode = self._one_wave_shared_overlap_mode == "hook_combine"
        is_hook_mode = is_hook_split_mode or is_hook_combine_mode
        is_combine_only_mode = self._one_wave_shared_overlap_mode == "combine_only"
        dispatch_stream = (
            None
            if (is_combine_only_mode or is_hook_mode)
            else (self._one_wave_dispatch_stream if a1.is_cuda else None)
        )
        combine_stream = (
            None
            if is_hook_mode
            else (
                (
                    self._one_wave_combine_stream
                    if self._one_wave_combine_stream is not None
                    else dispatch_stream
                )
                if a1.is_cuda
                else None
            )
        )
        use_cuda_streams = (
            not is_hook_mode
            and a1.is_cuda
            and (dispatch_stream is not None or combine_stream is not None)
        )
        compute_stream = current_stream() if use_cuda_streams else None
        if (
            use_cuda_streams
            and (dispatch_stream is None or dispatch_stream is compute_stream)
            and (combine_stream is None or combine_stream is compute_stream)
        ):
            use_cuda_streams = False

        shared_layer = (
            getattr(shared_experts, "_layer", None)
            if shared_experts is not None
            else None
        )
        is_sp_sharded_shared = bool(
            getattr(shared_layer, "shard_sequence_parallel", False)
        )

        se_input: SharedExpertsInput | None = None
        if shared_experts is not None:
            assert shared_experts_input is not None
            se_input = shared_experts_input
            if (
                not is_sp_sharded_shared
                and x_mxfp8 is not None
                and x_mxfp8_scales is not None
                and se_input is a1
                and a1.size(0) > _SHARED_EXPERT_PREQUANT_MIN_ROWS
                and getattr(
                    getattr(shared_layer, "gate_up_proj", None),
                    "prequantized_input",
                    False,
                )
            ):
                se_input = QuantizedActivation(
                    x_mxfp8,
                    x_mxfp8_scales.view(torch.uint8),
                    act_dtype,
                    a1.shape,
                    kMxfp8Dynamic,
                )

        se_num_tokens = (
            int(se_input.orig_shape[0])
            if isinstance(se_input, QuantizedActivation)
            else (int(se_input.shape[0]) if se_input is not None else -1)
        )
        uses_mk_overlap = (
            shared_experts is not None
            and se_input is not None
            and shared_experts.uses_mk_internal_overlap(se_input)
        )
        allow_sp_split = (
            is_sp_sharded_shared and self._one_wave_allow_sp_sharded_shared
        )

        if is_hook_mode:
            return self._run_single_wave_hook_overlap(
                output=output,
                buf=buf,
                a1=a1,
                w1=w1,
                x_in=x_in,
                x_mxfp8=x_mxfp8,
                x_mxfp8_scales=x_mxfp8_scales,
                dispatch_topk_ids=dispatch_topk_ids,
                dispatch_weights=dispatch_weights,
                topk_weights=topk_weights,
                quant_config=quant_config,
                defer_input_quant=defer_input_quant,
                dispatch_dtype=dispatch_dtype,
                wire_fp8=wire_fp8,
                wire_mxfp8=wire_mxfp8,
                planned=planned,
                run_fused_experts=run_fused_experts,
                shared_experts=shared_experts,
                se_input=se_input,
                se_num_tokens=se_num_tokens,
                uses_mk_overlap=uses_mk_overlap,
                allow_sp_split=allow_sp_split,
                l2_prefetcher=l2_prefetcher,
                is_hook_split_mode=is_hook_split_mode,
            )
        combine_sp_safe = (
            self._comm_op_safe_for_sp_collective_overlap(
                buf,
                op="combine",
                device=a1.device,
                green_ctx_sms=self._one_wave_combine_green_sms,
            )
            if is_sp_sharded_shared
            else True
        )
        dispatch_sp_safe = (
            self._comm_op_safe_for_sp_collective_overlap(
                buf,
                op="dispatch",
                device=a1.device,
            )
            if (is_sp_sharded_shared and not is_combine_only_mode)
            else True
        )
        if is_sp_sharded_shared and uses_mk_overlap and use_cuda_streams:
            if not combine_sp_safe:
                logger.warning_once(
                    "1-wave SP-sharded shared_experts overlap disabled for "
                    "combine (combine_num_sms=%s does not reserve >=%d SMs "
                    "for concurrent PCIe IPC collectives); falling back to "
                    "inline execution to guarantee zero deadlock.",
                    getattr(getattr(buf, "config", None), "combine_num_sms", None),
                    _PCIE_IPC_MAX_BLOCKS,
                )
            elif not is_combine_only_mode and not dispatch_sp_safe:
                logger.warning_once(
                    "1-wave SP-sharded split overlap cannot safely overlap "
                    "dispatch (dispatch_num_sms=%s does not reserve >=%d SMs "
                    "for concurrent PCIe IPC sp_all_gather); degrading to "
                    "combine-only whole shared_experts overlap.",
                    getattr(getattr(buf, "config", None), "dispatch_num_sms", None),
                    _PCIE_IPC_MAX_BLOCKS,
                )

        can_split_shared = False
        if (
            not is_combine_only_mode
            and not torch.compiler.is_compiling()
            and shared_experts is not None
            and se_input is not None
            and se_num_tokens == a1.size(0)
            and hasattr(shared_experts, "supports_split_forward")
        ):
            if allow_sp_split:
                try:
                    can_split_shared = bool(
                        shared_experts.supports_split_forward(
                            se_input, allow_sp_sharded=True
                        )
                    )
                except TypeError:
                    can_split_shared = False
            else:
                can_split_shared = bool(
                    shared_experts.supports_split_forward(se_input)
                )

        split_shared_overlap = (
            not is_combine_only_mode
            and can_split_shared
            and use_cuda_streams
            and dispatch_stream is not None
            and dispatch_stream is not compute_stream
            and combine_stream is not None
            and combine_stream is not compute_stream
            and dispatch_sp_safe
            and combine_sp_safe
        )
        combine_only_overlap = (
            not split_shared_overlap
            and (is_combine_only_mode or allow_sp_split)
            and use_cuda_streams
            and combine_stream is not None
            and combine_stream is not compute_stream
            and uses_mk_overlap
            and combine_sp_safe
            and _tensors_storage_disjoint(output, se_input)
        )
        overlap_dispatch = (
            not is_combine_only_mode
            and not combine_only_overlap
            and use_cuda_streams
            and dispatch_stream is not None
            and dispatch_stream is not compute_stream
            and (split_shared_overlap or (uses_mk_overlap and not is_sp_sharded_shared))
        )

        # Pre-resolve persistent dispatch output on compute_stream before
        # forking dispatch_stream (zero allocation on comm streams during CG).
        dispatch_out = (
            self._get_dispatch_out(
                buf,
                num_experts=global_num_experts,
                hidden_size=hidden_size,
                output_dtype="wire",
                device=a1.device,
                raw_x=x_mxfp8 if wire_mxfp8 else None,
                raw_scales=x_mxfp8_scales if wire_mxfp8 else None,
            )
            if overlap_dispatch
            else None
        )

        if overlap_dispatch or split_shared_overlap or combine_only_overlap:
            if not in_cudagraph_capture_or_warmup():
                if overlap_dispatch and self._ev_prep_done is None:
                    self._ev_prep_done = torch.cuda.Event(enable_timing=False)
                self._ensure_wave_events(1)
            if overlap_dispatch:
                assert self._ev_prep_done is not None
                assert len(self._ev_wave_d) >= 1
            if split_shared_overlap or combine_only_overlap:
                assert len(self._ev_wave_moe) >= 1
                assert len(self._ev_wave_c) >= 1

        def _dispatch_full() -> Any:
            if wire_mxfp8:
                assert x_mxfp8 is not None and x_mxfp8_scales is not None
                return self._dispatch(
                    buf,
                    x_mxfp8,
                    dispatch_topk_ids,
                    dispatch_out,
                    x_mxfp8_scales,
                    dispatch_weights,
                    recv_hook=False,
                    compact=False,
                )
            return self._dispatch(
                buf,
                x_in,
                dispatch_topk_ids,
                dispatch_out,
                None,
                dispatch_weights,
                recv_hook=False,
                compact=False,
            )

        dispatch_in_flight = False
        combine_in_flight = False
        prefetching_w1 = False
        prefetching_after = False
        shared_mid: SharedExpertsInput | None = None
        d_res: Any = None
        try:
            # 1. Dispatch (uncontended full-SM on compute_stream in combine-only
            #    mode, or overlapped on dispatch_stream with shared_experts
            #    Phase 1 / fallback whole shared_experts in split mode).
            if overlap_dispatch:
                assert compute_stream is not None
                assert dispatch_stream is not None
                assert self._ev_prep_done is not None
                self._ev_prep_done.record(compute_stream)
                for _t in (
                    x_in,
                    x_mxfp8,
                    x_mxfp8_scales,
                    a1_scale,
                    dispatch_topk_ids,
                    dispatch_weights,
                ):
                    self._record_stream_cg_safe(_t, dispatch_stream)
                with torch.cuda.stream(dispatch_stream):
                    dispatch_stream.wait_event(self._ev_prep_done)
                    d_res = _dispatch_full()
                    self._ev_wave_d[0].record(dispatch_stream)
                    dispatch_in_flight = True

                if split_shared_overlap:
                    assert shared_experts is not None and se_input is not None
                    if allow_sp_split:
                        shared_mid = shared_experts.forward_gate_up_act(
                            se_input,
                            SharedExpertsOrder.MK_INTERNAL_OVERLAPPED,
                            allow_sp_sharded=True,
                        )
                    else:
                        shared_mid = shared_experts.forward_gate_up_act(
                            se_input, SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
                        )
                    if shared_mid is None:
                        split_shared_overlap = False
                elif uses_mk_overlap:
                    assert shared_experts is not None and se_input is not None
                    shared_experts(se_input, SharedExpertsOrder.MK_INTERNAL_OVERLAPPED)

                if l2_prefetcher is not None:
                    w1_scale = (
                        quant_config.w1_scale if quant_config is not None else None
                    )
                    prefetching_w1 = bool(l2_prefetcher.fork((w1, w1_scale)))

                compute_stream.wait_event(self._ev_wave_d[0])
                dispatch_in_flight = False
                for _t in (d_res.data, d_res.scales, d_res.counts):
                    self._record_stream_cg_safe(_t, compute_stream)
            else:
                if l2_prefetcher is not None:
                    w1_scale = (
                        quant_config.w1_scale if quant_config is not None else None
                    )
                    prefetching_w1 = bool(l2_prefetcher.fork((w1, w1_scale)))
                d_res = _dispatch_full()
                if uses_mk_overlap and not combine_only_overlap:
                    assert shared_experts is not None and se_input is not None
                    shared_experts(se_input, SharedExpertsOrder.MK_INTERNAL_OVERLAPPED)

            # 2. Full-SM routed experts on primary compute_stream.
            a1q, a1q_scale = self._postprocess_recv(
                d_res.data,
                d_res.scales,
                d_res.counts,
                quant_config,
                defer_input_quant,
                dispatch_dtype,
                wire_fp8,
                wire_mxfp8,
            )
            expert_tokens_meta = mk.ExpertTokensMetadata(
                expert_num_tokens=d_res.counts,
                expert_num_tokens_cpu=None,
            )
            fused_out = run_fused_experts(a1q, a1q_scale, expert_tokens_meta)
            if prefetching_w1 and l2_prefetcher is not None:
                l2_prefetcher.join()
                prefetching_w1 = False
            if isinstance(fused_out, mk.UnfinalizedMoEOutput):
                raise RuntimeError(
                    f"{type(self).__name__} cannot pass through a deferred MoE output."
                )

            expert_out = fused_out.contiguous()

            # Prepare combine routing tensors on compute_stream (zero alloc on
            # combine_stream).
            combine_topk_weights: torch.Tensor | None = None
            global_scale: torch.Tensor | None = None
            routing: tuple[torch.Tensor | None, ...] = ()
            if not planned:
                combine_topk_weights = topk_weights.to(torch.float32).contiguous()
                global_scale = (
                    self._get_combine_global_scale(expert_out)
                    if self._needs_combine_global_scale(buf)
                    else None
                )
                routing = (dispatch_topk_ids, combine_topk_weights, global_scale)

            # 3. Combine on high-priority combine_stream overlapped with either
            #    whole `shared_experts` (combine_only_overlap) or Phase 2
            #    (`forward_down_proj`, split_shared_overlap) on compute_stream.
            if split_shared_overlap or combine_only_overlap:
                assert compute_stream is not None
                assert combine_stream is not None
                assert shared_experts is not None
                self._ev_wave_moe[0].record(compute_stream)
                for _t in (
                    expert_out,
                    output,
                    dispatch_topk_ids,
                    combine_topk_weights,
                    global_scale,
                ):
                    self._record_stream_cg_safe(_t, combine_stream)
                plan_obj = getattr(d_res.handle, "_combine_plan", None)
                if plan_obj is not None:
                    for _pt in getattr(plan_obj, "tensors", ()):
                        self._record_stream_cg_safe(_pt, combine_stream)
                with torch.cuda.stream(combine_stream):
                    combine_stream.wait_event(self._ev_wave_moe[0])
                    self._combine(
                        buf,
                        expert_out,
                        d_res.handle,
                        output,
                        routing,
                        recv_hook=False,
                        accumulate=False,
                    )
                    self._ev_wave_c[0].record(combine_stream)
                    combine_in_flight = True

                if l2_prefetcher is not None and (
                    not in_cudagraph_capture_or_warmup()
                    or getattr(shared_experts, "_prefetch_after_table", None)
                    is not None
                ):
                    table = shared_experts.prefetch_after_table()
                    if table is not None:
                        prefetching_after = bool(l2_prefetcher.fork((), table))

                if split_shared_overlap:
                    assert shared_mid is not None
                    if allow_sp_split:
                        shared_experts.forward_down_proj(
                            shared_mid, store_output=True, allow_sp_sharded=True
                        )
                    else:
                        shared_experts.forward_down_proj(
                            shared_mid, store_output=True
                        )
                    shared_mid = None
                else:
                    assert se_input is not None
                    shared_experts(se_input, SharedExpertsOrder.MK_INTERNAL_OVERLAPPED)

                # Pin cross-stream combine inputs/output until compute_stream
                # joins combine_stream's completion event (CG-safe).
                keepalive = (
                    expert_out,
                    output,
                    dispatch_topk_ids,
                    combine_topk_weights,
                    global_scale,
                    d_res,
                )
                compute_stream.wait_event(self._ev_wave_c[0])
                combine_in_flight = False
                del keepalive
                self._record_stream_cg_safe(output, compute_stream)
                if prefetching_after and l2_prefetcher is not None:
                    l2_prefetcher.join()
                    prefetching_after = False
            else:
                self._combine(
                    buf,
                    expert_out,
                    d_res.handle,
                    output,
                    routing,
                    recv_hook=False,
                    accumulate=False,
                )
        finally:
            if (
                dispatch_in_flight
                and compute_stream is not None
                and len(self._ev_wave_d) >= 1
            ):
                compute_stream.wait_event(self._ev_wave_d[0])
            if (
                combine_in_flight
                and compute_stream is not None
                and len(self._ev_wave_c) >= 1
            ):
                compute_stream.wait_event(self._ev_wave_c[0])
            if prefetching_w1 and l2_prefetcher is not None:
                l2_prefetcher.join()
            if prefetching_after and l2_prefetcher is not None:
                l2_prefetcher.join()
        del d_res
        return output

    def _run_single_wave_hook_overlap(
        self,
        *,
        output: torch.Tensor,
        buf: Any,
        a1: torch.Tensor,
        w1: torch.Tensor,
        x_in: torch.Tensor,
        x_mxfp8: torch.Tensor | None,
        x_mxfp8_scales: torch.Tensor | None,
        dispatch_topk_ids: torch.Tensor,
        dispatch_weights: torch.Tensor | None,
        topk_weights: torch.Tensor,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool,
        dispatch_dtype: str,
        wire_fp8: bool,
        wire_mxfp8: bool,
        planned: bool,
        run_fused_experts: Callable[
            [torch.Tensor, torch.Tensor | None, mk.ExpertTokensMetadata],
            torch.Tensor | mk.UnfinalizedMoEOutput,
        ],
        shared_experts: SharedExperts | None,
        se_input: SharedExpertsInput | None,
        se_num_tokens: int,
        uses_mk_overlap: bool,
        allow_sp_split: bool,
        l2_prefetcher: Any | None,
        is_hook_split_mode: bool,
    ) -> torch.Tensor:
        """Zero-SM single-stream temporal overlap on primary ``compute_stream``.

        Paired with FlashInfer ``FLASHINFER_RDMA_HOOK_DEFER_FLUSH=1``:
        - ``hook_split``: ``dispatch(SEND)`` (~10-14us, exits all SMs) ->
          ``shared_experts.forward_gate_up_act`` (full 188 SMs, incl. SP-AG
          MXFP8) -> ``dispatch_recv_hook()`` (flushes + unpacks) -> Humming
          routed experts (full 188 SMs) -> ``combine(SEND)`` (~12-16us, exits
          all SMs) -> ``shared_experts.forward_down_proj`` (full 188 SMs) ->
          ``combine_recv_hook()`` (flushes + reduces).
        - ``hook_combine``: full-SM ``dispatch`` -> Humming routed experts ->
          ``combine(SEND)`` -> whole ``shared_experts`` (full 188 SMs) ->
          ``combine_recv_hook()``.

        Because SEND_PHASE exits all SMs before ``shared_experts`` starts, no
        RDMA kernel runs concurrently with intra-node TP PCIe IPC collectives
        (zero SM co-residency deadlock, zero SM capping, zero stream fork/join,
        100% single-stream FULL CUDA Graph safe, 0-ULP bit-identical).
        """
        can_split_shared = False
        if (
            is_hook_split_mode
            and not torch.compiler.is_compiling()
            and uses_mk_overlap
            and shared_experts is not None
            and se_input is not None
            and se_num_tokens == a1.size(0)
            and hasattr(shared_experts, "supports_split_forward")
        ):
            if allow_sp_split:
                try:
                    can_split_shared = bool(
                        shared_experts.supports_split_forward(
                            se_input, allow_sp_sharded=True
                        )
                    )
                except TypeError:
                    can_split_shared = False
            else:
                can_split_shared = bool(
                    shared_experts.supports_split_forward(se_input)
                )

        use_hook_split = is_hook_split_mode and can_split_shared
        use_hook_combine = (
            not use_hook_split
            and not torch.compiler.is_compiling()
            and uses_mk_overlap
            and shared_experts is not None
            and se_input is not None
            and _tensors_storage_disjoint(output, se_input)
        )

        def _dispatch_call(*, recv_hook: bool) -> Any:
            if wire_mxfp8:
                assert x_mxfp8 is not None and x_mxfp8_scales is not None
                return self._dispatch(
                    buf,
                    x_mxfp8,
                    dispatch_topk_ids,
                    None,
                    x_mxfp8_scales,
                    dispatch_weights,
                    recv_hook=recv_hook,
                    compact=False,
                )
            return self._dispatch(
                buf,
                x_in,
                dispatch_topk_ids,
                None,
                None,
                dispatch_weights,
                recv_hook=recv_hook,
                compact=False,
            )

        pending_recv_hook: Callable[[], None] | None = None
        prefetching_w1 = False
        prefetching_after = False
        shared_mid: SharedExpertsInput | None = None
        d_res: Any = None
        try:
            # 1. Dispatch on primary compute_stream (full primary SMs).
            if use_hook_split:
                assert shared_experts is not None and se_input is not None
                d_res = _dispatch_call(recv_hook=True)
                pending_recv_hook = getattr(d_res, "recv_hook", None)

                if l2_prefetcher is not None:
                    w1_scale = (
                        quant_config.w1_scale if quant_config is not None else None
                    )
                    prefetching_w1 = bool(l2_prefetcher.fork((w1, w1_scale)))

                if allow_sp_split:
                    shared_mid = shared_experts.forward_gate_up_act(
                        se_input,
                        SharedExpertsOrder.MK_INTERNAL_OVERLAPPED,
                        allow_sp_sharded=True,
                    )
                else:
                    shared_mid = shared_experts.forward_gate_up_act(
                        se_input, SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
                    )

                if pending_recv_hook is not None:
                    hook = pending_recv_hook
                    pending_recv_hook = None
                    hook()
            else:
                if l2_prefetcher is not None:
                    w1_scale = (
                        quant_config.w1_scale if quant_config is not None else None
                    )
                    prefetching_w1 = bool(l2_prefetcher.fork((w1, w1_scale)))
                d_res = _dispatch_call(recv_hook=False)
                if uses_mk_overlap and not use_hook_combine:
                    assert shared_experts is not None and se_input is not None
                    shared_experts(se_input, SharedExpertsOrder.MK_INTERNAL_OVERLAPPED)

            # 2. Full-SM routed experts on primary compute_stream.
            a1q, a1q_scale = self._postprocess_recv(
                d_res.data,
                d_res.scales,
                d_res.counts,
                quant_config,
                defer_input_quant,
                dispatch_dtype,
                wire_fp8,
                wire_mxfp8,
            )
            expert_tokens_meta = mk.ExpertTokensMetadata(
                expert_num_tokens=d_res.counts,
                expert_num_tokens_cpu=None,
            )
            fused_out = run_fused_experts(a1q, a1q_scale, expert_tokens_meta)
            if prefetching_w1 and l2_prefetcher is not None:
                l2_prefetcher.join()
                prefetching_w1 = False
            if isinstance(fused_out, mk.UnfinalizedMoEOutput):
                raise RuntimeError(
                    f"{type(self).__name__} cannot pass through a deferred MoE output."
                )

            expert_out = fused_out.contiguous()

            combine_topk_weights: torch.Tensor | None = None
            global_scale: torch.Tensor | None = None
            routing: tuple[torch.Tensor | None, ...] = ()
            if not planned:
                combine_topk_weights = topk_weights.to(torch.float32).contiguous()
                global_scale = (
                    self._get_combine_global_scale(expert_out)
                    if self._needs_combine_global_scale(buf)
                    else None
                )
                routing = (dispatch_topk_ids, combine_topk_weights, global_scale)

            # 3. Combine on primary compute_stream with Zero-SM hook overlap.
            overlap_combine_split = (
                shared_mid is not None
                and shared_experts is not None
                and _tensors_storage_disjoint(output, shared_mid)
            )
            if overlap_combine_split or use_hook_combine:
                assert shared_experts is not None
                c_res = self._combine(
                    buf,
                    expert_out,
                    d_res.handle,
                    output,
                    routing,
                    recv_hook=True,
                    accumulate=False,
                )
                pending_recv_hook = getattr(c_res, "recv_hook", None)

                if l2_prefetcher is not None and (
                    not in_cudagraph_capture_or_warmup()
                    or getattr(shared_experts, "_prefetch_after_table", None)
                    is not None
                ):
                    table = shared_experts.prefetch_after_table()
                    if table is not None:
                        prefetching_after = bool(l2_prefetcher.fork((), table))

                if overlap_combine_split:
                    assert shared_mid is not None
                    if allow_sp_split:
                        shared_experts.forward_down_proj(
                            shared_mid, store_output=True, allow_sp_sharded=True
                        )
                    else:
                        shared_experts.forward_down_proj(
                            shared_mid, store_output=True
                        )
                    shared_mid = None
                else:
                    assert se_input is not None
                    shared_experts(se_input, SharedExpertsOrder.MK_INTERNAL_OVERLAPPED)

                if pending_recv_hook is not None:
                    hook = pending_recv_hook
                    pending_recv_hook = None
                    hook()

                if prefetching_after and l2_prefetcher is not None:
                    l2_prefetcher.join()
                    prefetching_after = False
            else:
                if shared_mid is not None and shared_experts is not None:
                    if allow_sp_split:
                        shared_experts.forward_down_proj(
                            shared_mid, store_output=True, allow_sp_sharded=True
                        )
                    else:
                        shared_experts.forward_down_proj(
                            shared_mid, store_output=True
                        )
                    shared_mid = None
                self._combine(
                    buf,
                    expert_out,
                    d_res.handle,
                    output,
                    routing,
                    recv_hook=False,
                    accumulate=False,
                )
        finally:
            if pending_recv_hook is not None:
                hook = pending_recv_hook
                pending_recv_hook = None
                hook()
            if prefetching_w1 and l2_prefetcher is not None:
                l2_prefetcher.join()
            if prefetching_after and l2_prefetcher is not None:
                l2_prefetcher.join()
        del d_res
        return output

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
        a1_scale: torch.Tensor | None = None,
    ) -> tuple[Callable | None, mk.ReceiverType]:
        if getattr(self, "_expert_pipeline", False):
            raise RuntimeError(
                "FlashInferRdmaPrepareAndFinalize(expert_pipeline=True) owns "
                "E/N wave buffers and must execute via run_expert_pipeline(), "
                "not monolithic prepare()/finalize()."
            )
        prequantized_mxfp8 = a1_scale is not None
        if prequantized_mxfp8:
            if a1.dtype != torch.float8_e4m3fn:
                raise ValueError(
                    "FlashInfer RDMA MoE AlltoAll pre-quantized input requires "
                    f"float8_e4m3fn activations, got {a1.dtype}."
                )
            if apply_router_weight_on_input:
                raise ValueError(
                    "apply_router_weight_on_input is not supported with "
                    "pre-quantized MXFP8 input."
                )
        elif a1.dtype != torch.bfloat16:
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
        use_comm_stream = self._should_use_dbo_comm_stream(do_async, a1)
        use_persistent_dispatch_out = use_comm_stream or (
            self.buffers[0] is not self.buffers[1]
            and not getattr(self, "_expert_pipeline", False)
        )
        do_recv_hook = (dbo_enabled() or do_async) and not use_comm_stream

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
        dispatch_dtype = buf.dispatch_dtype
        wire_mxfp8, wire_fp8 = self._wire_modes(buf, quant_config, defer_input_quant)

        x_q_ref: torch.Tensor | None = None
        x_scales_ref: torch.Tensor | None = None
        dispatch_weights_ref: torch.Tensor | None = None
        wire: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]
        if wire_mxfp8:
            if prequantized_mxfp8:
                assert a1_scale is not None
                x_q = x_in
                x_scales = _pack_mxfp8_scales_int32(a1_scale, a1.size(0), hidden_size)
            else:
                x_q, x_scales = _quantize_mxfp8_packed(x_in)
            x_q_ref, x_scales_ref = x_q, x_scales
            dispatch_out = (
                self._get_wave_dispatch_out(
                    buf,
                    local_experts=num_experts
                    // getattr(buf, "num_ranks", self.num_dispatchers_),
                    hidden_size=hidden_size,
                    output_dtype="wire",
                    device=a1.device,
                    raw_x=x_q,
                    raw_scales=x_scales,
                    top_k=int(topk_ids.size(1)),
                )
                if use_persistent_dispatch_out
                else None
            )
            dispatch_weights = None
            if self._is_planned_reduction(buf):
                w = (
                    torch.ones_like(topk_weights)
                    if apply_router_weight_on_input
                    else topk_weights
                )
                dispatch_weights = w.to(torch.float32).contiguous()
            dispatch_weights_ref = dispatch_weights
            if use_comm_stream:
                dbo_switch_to_comm_sync()
                comm_s = current_stream()
                self._record_stream(x_q, comm_s)
                self._record_stream(x_scales, comm_s)
                self._record_stream(dispatch_topk_ids, comm_s)
                self._record_stream(dispatch_weights, comm_s)
            wire = (x_q, x_scales, dispatch_weights)
        else:
            if prequantized_mxfp8:
                raise ValueError(
                    "Pre-quantized MXFP8 input requires raw MXFP8 RDMA dispatch."
                )
            planned = self._is_planned_reduction(buf)
            dispatch_weights = None
            if planned:
                w = (
                    torch.ones_like(topk_weights)
                    if apply_router_weight_on_input
                    else topk_weights
                )
                dispatch_weights = w.to(torch.float32).contiguous()
            dispatch_weights_ref = dispatch_weights

            dispatch_out = (
                self._get_wave_dispatch_out(
                    buf,
                    local_experts=num_experts
                    // getattr(buf, "num_ranks", self.num_dispatchers_),
                    hidden_size=hidden_size,
                    output_dtype="wire",
                    device=a1.device,
                    top_k=int(topk_ids.size(1)),
                )
                if use_persistent_dispatch_out
                else None
            )
            if use_comm_stream:
                dbo_switch_to_comm_sync()
                comm_s = current_stream()
                self._record_stream(x_in, comm_s)
                self._record_stream(dispatch_topk_ids, comm_s)
                self._record_stream(dispatch_weights, comm_s)
            # Always keep output_dtype="wire": for bf16 this is already BF16,
            # and for fp8/nvfp4 we decode only valid rows in _postprocess_recv
            # instead of letting FlashInfer zero all capacity padding rows.
            wire = (x_in, None, dispatch_weights)
        x_wire, wire_scales, wire_weights = wire
        result = self._dispatch(
            buf,
            x_wire,
            dispatch_topk_ids,
            dispatch_out,
            wire_scales,
            wire_weights,
            do_recv_hook,
        )
        self.handles[a2a_idx] = result.handle

        def _receiver() -> mk.PrepareResultType:
            expert_offsets = (
                getattr(result.handle, "expert_offsets", None)
                if self._compact_dispatch
                else None
            )
            if use_comm_stream:
                # Pin cross-stream dispatch inputs until compute_stream waits on
                # comm_stream's completion event so CUDA Graph capture cannot
                # recycle their blocks while dispatch is still reading them.
                keep_alive = (
                    x_in,
                    x_q_ref,
                    x_scales_ref,
                    dispatch_topk_ids,
                    dispatch_weights_ref,
                )
                dbo_yield_and_switch_from_comm_to_compute()
                del keep_alive
                comp_s = current_stream()
                self._record_stream(result.data, comp_s)
                self._record_stream(result.scales, comp_s)
                self._record_stream(result.counts, comp_s)
                self._record_stream(expert_offsets, comp_s)
            expert_x, expert_x_scale = self._postprocess_recv(
                result.data,
                result.scales,
                result.counts,
                quant_config,
                defer_input_quant,
                dispatch_dtype,
                wire_fp8,
                wire_mxfp8,
            )
            expert_tokens_meta = mk.ExpertTokensMetadata(
                expert_num_tokens=result.counts,
                expert_num_tokens_cpu=None,
                expert_offsets=expert_offsets,
            )
            return expert_x, expert_x_scale, expert_tokens_meta, None, None

        return (None if use_comm_stream else result.recv_hook), _receiver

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
        a1_scale: torch.Tensor | None = None,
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
            do_async=True,
            a1_scale=a1_scale,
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
        a1_scale: torch.Tensor | None = None,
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
            a1_scale=a1_scale,
        )
        if hook is not None:
            hook()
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
        if getattr(self, "_expert_pipeline", False):
            raise RuntimeError(
                "FlashInferRdmaPrepareAndFinalize(expert_pipeline=True) owns "
                "E/N wave buffers and must execute via run_expert_pipeline(), "
                "not monolithic prepare()/finalize()."
            )
        assert isinstance(weight_and_reduce_impl, TopKWeightAndReduceDelegate), (
            "Weight application and reduction happen in the RDMA combine kernel."
        )

        a2a_idx = dbo_current_ubatch_id()
        buf = self._buffer(a2a_idx)
        handle = self.handles[a2a_idx]
        assert handle is not None
        use_comm_stream = self._should_use_dbo_comm_stream(do_async, output)
        do_recv_hook = (dbo_enabled() or do_async) and not use_comm_stream

        if not use_comm_stream:
            dbo_maybe_run_recv_hook()
        expert_out = fused_expert_output.contiguous()
        combine_topk_ids_ref: torch.Tensor | None = None
        combine_topk_weights_ref: torch.Tensor | None = None
        global_scale_ref: torch.Tensor | None = None

        routing: tuple[torch.Tensor | None, ...] = ()
        if self._is_planned_reduction(buf):
            if use_comm_stream:
                dbo_switch_to_comm_sync()
                comm_s = current_stream()
                self._record_stream(expert_out, comm_s)
                self._record_stream(output, comm_s)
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
            combine_topk_ids_ref = combine_topk_ids
            combine_topk_weights_ref = combine_topk_weights
            global_scale_ref = global_scale
            if use_comm_stream:
                dbo_switch_to_comm_sync()
                comm_s = current_stream()
                self._record_stream(expert_out, comm_s)
                self._record_stream(combine_topk_ids, comm_s)
                self._record_stream(combine_topk_weights, comm_s)
                self._record_stream(global_scale, comm_s)
                self._record_stream(output, comm_s)
            routing = (combine_topk_ids, combine_topk_weights, global_scale)
        result = self._combine(buf, expert_out, handle, output, routing, do_recv_hook)

        if use_comm_stream:
            # Return to compute_stream immediately so shared_experts runs in
            # parallel with combine on comm_stream.
            dbo_switch_to_compute()

            def _comm_receiver() -> None:
                # Pin cross-stream combine inputs/output until compute_stream
                # waits on comm_stream's completion event so CUDA Graph capture
                # cannot recycle their blocks while combine is still running.
                keep_alive = (
                    expert_out,
                    combine_topk_ids_ref,
                    combine_topk_weights_ref,
                    global_scale_ref,
                    output,
                )
                dbo_switch_to_comm()
                dbo_yield_and_switch_from_comm_to_compute()
                del keep_alive
                self._record_stream(output, current_stream())

            return None, _comm_receiver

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
        self._finalize(
            output,
            fused_expert_output,
            topk_weights,
            topk_ids,
            apply_router_weight_on_input,
            weight_and_reduce_impl,
            do_async=False,
        )
