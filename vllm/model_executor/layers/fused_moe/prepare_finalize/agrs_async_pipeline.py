# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Async comm-stream overlap and 2-chunk token pipeline for AG/RS MoE.

Overlaps zero-SM PCIe Copy-Engine ``all_gatherv`` / ``reduce_scatterv`` on a
dedicated high-priority comm stream (reusing ``PcieDmaRing.stream`` when
present) with ``shared_experts``, routed MoE GEMMs, and next-layer mHC/QKV or
TMA L2 prefetch / Engram ``wkv`` without increasing collective wire bytes:

- Single-chunk mode (``sum(sizes) < min_split_tokens``, e.g. Decode):
  keeps strictly 1.0x MoE weight reads while overlapping
  ``shared_experts`` Phase 1 (``w13 + act``) with ``AG``, Phase 2 (``w2``)
  with ``RS``, and optionally deferring ``RS`` completion via
  ``PendingChunkCombine`` for next-layer ``L2Prefetch`` / ``Engram.wkv``.
- 2-chunk token pipeline (``sum(sizes) >= min_split_tokens``, e.g. Prefill /
  mixed batches): partitions each DP rank's tokens deterministically into
  ``(c0, c1)`` (128-row aligned for ``s_r >= 256``) so:
  - ``AG(c0)`` overlaps with ``c1`` pre-quant + ``shared_experts`` Phase 1,
  - ``AG(c1)`` overlaps with ``MoE(c0)``,
  - ``RS(c0)`` overlaps with ``MoE(c1)``,
  - ``RS(c1)`` overlaps with ``shared_experts`` Phase 2 + deferred next-layer
    ``mHC(0:m0) + QKV(0:m0) + wq_b(0:m0)`` (``VLLM_DSV41_OVERLAP_QKV_COMBINE``).
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.distributed import get_ep_group
from vllm.forward_context import in_piecewise_cudagraph
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
    PendingChunkCombine,
    _maybe_defer_or_add_wave_combine,
    _SplitWaveCombineDeferredJoin,
    _WaveCombineDeferredJoin,
    flush_pending_chunk_combine,
    register_pending_chunk_combine,
)
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExperts,
    SharedExpertsInput,
    SharedExpertsOrder,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceContiguous,
    TopKWeightAndReduceDelegate,
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.platforms import current_platform
from vllm.utils.torch_utils import current_stream
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
        MoEPrepareAndFinalizeNaiveDPEPModular,
    )

logger = init_logger(__name__)

_COMM_STREAM_PRIORITY = -1
_FALLBACK_COMM_STREAMS: dict[int, torch.cuda.Stream] = {}
_MHC_SPLIT_ROW_ALIGN = 128
_MHC_SPLIT_MIN_ROWS = 256
_DMA_BYTE_ALIGN = 16
_COMPRESSED_RS_ELEM_ALIGN = 128


def _is_capturing(device: torch.device) -> bool:
    return device.type == "cuda" and bool(torch.cuda.is_current_stream_capturing())


def _record_stream(tensor: Any, stream: Any) -> None:
    if (
        isinstance(tensor, torch.Tensor)
        and tensor.is_cuda
        and isinstance(stream, torch.cuda.Stream)
        and not torch.cuda.is_current_stream_capturing()
    ):
        tensor.record_stream(stream)


def _stream_context(stream: Any):
    if stream is None:
        return contextlib.nullcontext()
    if isinstance(stream, torch.cuda.Stream):
        return torch.cuda.stream(stream)
    ctx_fn = getattr(stream, "context", None)
    if callable(ctx_fn):
        return ctx_fn()
    return contextlib.nullcontext()


def _compute_min_row_align(a1: torch.Tensor) -> int:
    """Collective-deterministic row alignment satisfying 16-byte AG alignment
    and 128-element compressed RS alignment for ``a1``'s trailing dim."""
    hidden = math.prod(a1.shape[1:]) if a1.ndim >= 2 else 1
    if hidden <= 0:
        return 1
    rs_align = _COMPRESSED_RS_ELEM_ALIGN // math.gcd(hidden, _COMPRESSED_RS_ELEM_ALIGN)
    ag_row_bytes = hidden * a1.element_size()
    ag_align = _DMA_BYTE_ALIGN // math.gcd(ag_row_bytes, _DMA_BYTE_ALIGN)
    return math.lcm(rs_align, ag_align)


def plan_agrs_token_chunks(
    sizes: Sequence[int],
    *,
    min_split_tokens: int,
    align_rows: int = _MHC_SPLIT_ROW_ALIGN,
    min_align_split_rows: int = _MHC_SPLIT_MIN_ROWS,
    min_row_align: int = 1,
) -> tuple[list[int], ...]:
    """Collective-deterministic 1- or 2-chunk partition of DP ``sizes``.

    Preserves exact per-rank totals (zero extra comm bytes), keeps uniform
    ``sizes`` uniform across chunks, and aligns ``s_r >= min_align_split_rows``
    chunk-0 boundaries to ``lcm(align_rows, min_row_align)`` so SM120 fused
    MXFP8 mHC / ``q_kv_rmsnorm_quant`` split overlap can execute cleanly.
    """
    full = [int(s) for s in sizes]
    total = sum(full)
    if min_split_tokens <= 0 or total < min_split_tokens:
        return (full,)

    base_align = max(1, int(min_row_align))
    large_align = math.lcm(max(1, int(align_rows)), base_align)
    large_floor = max(int(min_align_split_rows), 2 * large_align)

    c0: list[int] = []
    c1: list[int] = []
    for s in full:
        if s <= 0:
            s0 = 0
        elif s >= large_floor:
            half = s // 2
            s0 = (half // large_align) * large_align
            s0 = max(large_align, min(s - large_align, s0))
        elif base_align > 1:
            if s < 2 * base_align:
                s0 = s
            else:
                half = s // 2
                s0 = max(base_align, (half // base_align) * base_align)
                s0 = min(s - base_align, s0)
        else:
            s0 = (s + 1) // 2
        c0.append(s0)
        c1.append(s - s0)

    if sum(c0) <= 0 or sum(c1) <= 0:
        return (full,)
    return (c0, c1)


def resolve_agrs_comm_stream(comm_group: Any, device: torch.device) -> Any:
    """Resolve the shared high-priority comm stream for ``comm_group``.

    Reuses ``PcieDmaRing.stream`` (priority=-1) when present and active so
    collectives stay serialized on a single DMA ring stream with zero extra
    CUDA streams. Falls back to one cached priority=-1 stream per device.
    """
    if device.type != "cuda":
        return None
    comm = getattr(comm_group, "device_communicator", None)
    ring = getattr(comm, "pcie_dma_ring", None)
    if (
        ring is not None
        and not getattr(ring, "disabled", True)
        and isinstance(getattr(ring, "stream", None), torch.cuda.Stream)
    ):
        return ring.stream
    dev_idx = (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index()
    )
    stream = _FALLBACK_COMM_STREAMS.get(dev_idx)
    if stream is None:
        stream = torch.cuda.Stream(device=device, priority=_COMM_STREAM_PRIORITY)
        _FALLBACK_COMM_STREAMS[dev_idx] = stream
    return stream


def _estimate_packed_row_bytes(tensors: Sequence[torch.Tensor]) -> int:
    total = 0
    for t in tensors:
        if t.dim() < 1:
            continue
        rb = math.prod(t.shape[1:]) * t.element_size()
        total += (rb + _DMA_BYTE_ALIGN - 1) & -_DMA_BYTE_ALIGN
    return total


def _inspect_pcie_dma_policy(
    comm_group: Any,
    sizes: Sequence[int],
    packed_row_bytes: int,
    rs_row_bytes: int,
) -> tuple[bool, bool, bool, str | None, int, bool]:
    """Collective-deterministic inspection of PCIe DMA routing & wait mode.

    Returns ``(ag_uses_dma, rs_uses_dma, dma_uses_sm_wait, memops_mode,
    dma_min_bytes, has_ipc)``.
    """
    comm = getattr(comm_group, "device_communicator", None)
    pcie = getattr(comm, "pcie", None)
    has_ipc = bool(pcie is not None and getattr(pcie, "has_ipc", False))
    ring = getattr(pcie, "dma_ring", None) if pcie is not None else None
    if ring is None:
        ring = getattr(comm, "pcie_dma_ring", None)
    ring_active = ring is not None and not getattr(ring, "disabled", True)
    dma_min = int(ring.sharded_min_bytes) if ring_active else 0
    total_tokens = sum(int(s) for s in sizes)
    ag_uses_dma = dma_min > 0 and total_tokens * packed_row_bytes >= dma_min
    rs_uses_dma = (
        dma_min > 0 and rs_row_bytes > 0 and total_tokens * rs_row_bytes >= dma_min
    )
    memops_mode: str | None = None
    if ring_active:
        rt = getattr(ring, "runtime", None)
        if rt is not None and hasattr(rt, "_stream_memops_mode"):
            raw_mode = getattr(rt, "_stream_memops_mode", "")
            memops_mode = str(raw_mode) if raw_mode is not None else ""
    dma_uses_sm_wait = (
        (ag_uses_dma or rs_uses_dma)
        and memops_mode is not None
        and memops_mode != "full"
    )
    return ag_uses_dma, rs_uses_dma, dma_uses_sm_wait, memops_mode, dma_min, has_ipc


def should_use_agrs_comm_stream(
    comm_group: Any,
    sizes: Sequence[int],
    packed_row_bytes: int,
    *,
    capturing: bool,
    comm_stream: Any,
    rs_row_bytes: int = 0,
    will_split: bool = False,
    _policy: tuple[bool, bool, bool, str | None, int, bool] | None = None,
) -> bool:
    """Collective-deterministic gate for running AG/RS on ``comm_stream``.

    1. Guards 1-chunk DMA batches when ``PcieDmaRing`` uses SM spin-wait
       (``B12X_PCIE_DMA_STREAM_MEMOPS != 1/full``), preventing concurrent SM
       compute from starving ``BinaryWaitClear`` across all 8 ranks.
    2. Preserves single-stream FlashInfer PCIe IPC workspaces on small eager
       batches (< ``pcie_dma_ring.sharded_min_bytes``) where running on an
       auxiliary stream would fail ``_stream_compatible`` and fall back to NCCL.
    """
    if comm_stream is None:
        return False
    (
        ag_uses_dma,
        _,
        dma_uses_sm_wait,
        memops_mode,
        dma_min,
        has_ipc,
    ) = (
        _policy
        if _policy is not None
        else _inspect_pcie_dma_policy(comm_group, sizes, packed_row_bytes, rs_row_bytes)
    )
    if dma_uses_sm_wait:
        logger.warning_once(
            "VLLM_AGRS_ASYNC_PIPELINE=1 detected PcieDmaRing SM spin-wait "
            "(_stream_memops_mode=%r != 'full'); set "
            "B12X_PCIE_DMA_STREAM_MEMOPS=1 for zero-SM hardware waits. "
            "Keeping 1-chunk DMA batches on the primary stream to avoid "
            "BinaryWaitClear SM contention.",
            memops_mode,
        )
        if not will_split:
            return False
    if capturing:
        return True
    if not has_ipc:
        return True
    if dma_min <= 0:
        return False
    return ag_uses_dma


def _can_fuse_agrs_shared_mhc(
    output: torch.Tensor, shared_out: torch.Tensor | None
) -> bool:
    """Whether AG/RS `output + shared_out` can be deferred into downstream
    SM120 CuTe DSL mHC post-mix kernels (`VLLM_DSV41_FUSE_AGRS_SHARED_MHC=1`)."""
    return (
        shared_out is not None
        and envs.VLLM_DSV41_FUSE_WAVE_COMBINE_MHC
        and envs.VLLM_DSV41_FUSE_AGRS_SHARED_MHC
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
        and not in_piecewise_cudagraph()
        and not torch.compiler.is_compiling()
        and output.numel() > 0
        and output.dtype == torch.bfloat16
        and output.is_contiguous()
        and shared_out.shape == output.shape
        and shared_out.dtype == torch.bfloat16
        and shared_out.device == output.device
        and shared_out.is_contiguous()
    )


class _DeferredSharedAddJoin:
    """Idempotent join handle for ``PendingChunkCombine``.

    Waits for ``rs_event`` on the caller's ``current_stream()`` and adds
    ``shared_slice`` into ``output_slice`` in place so ``output`` preserves its
    buffer identity for downstream mHC/QKV/L2Prefetch consumers.
    """

    __slots__ = ("rs_event", "output_slice", "shared_slice", "_done")

    def __init__(
        self,
        rs_event: Any,
        output_slice: torch.Tensor,
        shared_slice: torch.Tensor | None,
    ) -> None:
        self.rs_event = rs_event
        self.output_slice = output_slice
        self.shared_slice = shared_slice
        self._done = False

    def wait(self) -> None:
        if self._done:
            return
        self._done = True
        if self.rs_event is not None:
            if isinstance(self.rs_event, torch.cuda.Event):
                if torch.cuda.is_available():
                    current_stream().wait_event(self.rs_event)
            else:
                wait_fn = getattr(self.rs_event, "wait", None)
                if callable(wait_fn):
                    wait_fn()
        if self.shared_slice is not None and self.output_slice.numel() > 0:
            self.output_slice.add_(self.shared_slice)


def _run_moe_experts_chunk(
    *,
    fused_experts: mk.FusedMoEExpertsModular,
    out_dtype: torch.dtype,
    a1q: torch.Tensor,
    a1q_scale: torch.Tensor | None,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: MoEActivation,
    global_num_experts: int,
    local_num_experts: int,
    expert_map: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute ``fused_experts`` on one gathered chunk into a dedicated owned
    ``fused_out`` buffer (disjoint from ``current_workspace_manager()`` so
    async ``RS`` can never be overwritten by a sibling chunk or next layer)."""
    _, m_c, n, k, top_k = fused_experts.moe_problem_size(a1q, w1, w2, topk_ids)
    ws_dtype = fused_experts.workspace_dtype(out_dtype)
    ws13_shape, ws2_shape, fused_out_shape = fused_experts.workspace_shapes(
        m_c,
        n,
        k,
        top_k,
        global_num_experts,
        local_num_experts,
        None,
        activation,
    )
    device = a1q.device
    if current_platform.is_cpu() or device.type == "cpu":
        workspace13 = torch.empty(ws13_shape, dtype=ws_dtype, device=device)
        workspace2 = torch.empty(ws2_shape, dtype=ws_dtype, device=device)
    else:
        ws13_size = max(1, math.prod(ws13_shape))
        common_ws, workspace2 = current_workspace_manager().get_simultaneous(
            ((ws13_size,), ws_dtype),
            (ws2_shape, ws_dtype),
        )
        workspace13 = _resize_cache(common_ws, ws13_shape)

    fused_out = torch.empty(fused_out_shape, dtype=ws_dtype, device=device)
    fused_experts.apply(
        output=fused_out,
        hidden_states=a1q,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=activation,
        global_num_experts=global_num_experts,
        expert_map=expert_map,
        a1q_scale=a1q_scale,
        a2_scale=fused_experts.a2_scale,
        workspace13=workspace13,
        workspace2=workspace2,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )
    war = fused_experts.finalize_weight_and_reduce_impl()
    if isinstance(war, TopKWeightAndReduceDelegate):
        war = TopKWeightAndReduceContiguous()
    combine_input = fused_out if isinstance(war, TopKWeightAndReduceNoOP) else None
    rs_in = war.apply(
        output=combine_input,
        fused_expert_output=fused_out,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        apply_router_weight_on_input=False,
    )
    return fused_out, rs_in


def run_agrs_async_pipeline(
    pf: MoEPrepareAndFinalizeNaiveDPEPModular,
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
    comm_stream_override: Any = None,
    compute_stream_override: Any = None,
    event_factory: Callable[[], Any] | None = None,
) -> torch.Tensor:
    """Execute AG/RS MoE with comm-stream overlap and optional 2-chunk pipeline."""
    flush_pending_chunk_combine()

    out_dtype = a1.dtype if in_dtype is None else in_dtype
    num_local_tokens = int(a1.shape[0])
    quant_config = fused_experts.quant_config
    defer_input_quant = fused_experts.expects_unquantized_inputs

    ep_comm = get_ep_group().device_communicator
    assert ep_comm is not None and ep_comm.all2all_manager is not None
    a2a_mgr: Any = ep_comm.all2all_manager
    comm_group, sizes = a2a_mgr.get_comm_group_and_sizes(
        num_local_tokens, is_sequence_parallel=pf.is_sequence_parallel
    )
    rank = int(comm_group.rank_in_group)

    capturing = _is_capturing(a1.device)
    comm_stream = (
        comm_stream_override
        if comm_stream_override is not None
        else resolve_agrs_comm_stream(comm_group, a1.device)
    )
    compute_stream = (
        compute_stream_override
        if compute_stream_override is not None
        else (current_stream() if a1.is_cuda else None)
    )

    sample_tensors = [a1, topk_weights, topk_ids]
    if a1_scale is not None and a1_scale.ndim > 0:
        sample_tensors.append(a1_scale)
    packed_row_bytes = _estimate_packed_row_bytes(sample_tensors)
    total_batch_tokens = sum(int(s) for s in sizes)
    if (
        envs.VLLM_AG_PCIE_DMA_CODEC.strip().lower() == "fp4_ring"
        and not envs.VLLM_BATCH_INVARIANT
        and a1.ndim == 2
        and a1.shape[-1] % 128 == 0
        and total_batch_tokens >= 512
    ):
        h_cols = int(a1.shape[-1])
        fp4_rb = ((h_cols * 5 // 8) + _DMA_BYTE_ALIGN - 1) & -_DMA_BYTE_ALIGN
        tk_rb = _estimate_packed_row_bytes([topk_weights, topk_ids])
        packed_row_bytes = fp4_rb + tk_rb
    elif (
        a1_scale is None
        and defer_input_quant
        and pf._will_prequant_humming_mxfp8(a1, quant_config)
    ):
        # Post-quant MXFP8 carries 1B codes + 1/32B scales instead of 2B BF16.
        h_cols = int(a1.shape[-1])
        bf16_rb = (h_cols * a1.element_size() + _DMA_BYTE_ALIGN - 1) & -_DMA_BYTE_ALIGN
        mxfp8_rb = ((h_cols + _DMA_BYTE_ALIGN - 1) & -_DMA_BYTE_ALIGN) + (
            (h_cols // 32 + _DMA_BYTE_ALIGN - 1) & -_DMA_BYTE_ALIGN
        )
        packed_row_bytes = max(mxfp8_rb, packed_row_bytes - bf16_rb + mxfp8_rb)
    rs_row_bytes = (
        math.prod(output.shape[1:]) * out_dtype.itemsize
        if output.ndim >= 2
        else int(a1.shape[-1]) * out_dtype.itemsize
    )
    dma_policy = _inspect_pcie_dma_policy(
        comm_group, sizes, packed_row_bytes, rs_row_bytes
    )
    rs_uses_dma = dma_policy[1]

    # Keep single-chunk during unlocked CUDA startup memory profiling so
    # MoEPermuteScratch and WorkspaceManager record the full-batch high-water.
    profiling_unlocked = (
        a1.is_cuda
        and is_workspace_manager_initialized()
        and not current_workspace_manager().is_locked()
    )
    configured_min_split = (
        0 if profiling_unlocked else envs.VLLM_AGRS_ASYNC_PIPELINE_MIN_SPLIT_TOKENS
    )
    will_split = configured_min_split > 0 and sum(sizes) >= configured_min_split
    use_comm_stream = should_use_agrs_comm_stream(
        comm_group,
        sizes,
        packed_row_bytes,
        rs_row_bytes=rs_row_bytes,
        capturing=capturing,
        comm_stream=comm_stream,
        will_split=will_split,
        _policy=dma_policy,
    )

    want_combine_shared = (
        pf._agrs_pipeline_combine_shared
        if combine_shared_output is None
        else bool(combine_shared_output)
    )
    want_defer_last = (
        pf._agrs_pipeline_defer_last_combine
        if defer_last_combine is None
        else bool(defer_last_combine)
    )

    se_input: SharedExpertsInput | None = (
        shared_experts_input if shared_experts_input is not None else a1
    )
    run_mk_shared = (
        shared_experts is not None
        and se_input is not None
        and shared_experts.uses_mk_internal_overlap(se_input)
    )
    split_shared_mode = envs.VLLM_AGRS_ASYNC_PIPELINE_SPLIT_SHARED
    want_split_shared = (split_shared_mode in (True, "always")) or (
        split_shared_mode == "auto" and not rs_uses_dma
    )
    can_split_shared = (
        run_mk_shared
        and use_comm_stream
        and want_split_shared
        and num_local_tokens > 0
        and shared_experts is not None
        and se_input is not None
        and shared_experts.supports_split_forward(se_input)
    )

    min_split = configured_min_split if use_comm_stream else 0
    chunk_sizes_list = plan_agrs_token_chunks(
        sizes,
        min_split_tokens=min_split,
        min_row_align=_compute_min_row_align(a1),
    )
    num_chunks = len(chunk_sizes_list)

    local_ranges: list[tuple[int, int]] = []
    off = 0
    for cs in chunk_sizes_list:
        n_r = cs[rank]
        local_ranges.append((off, off + n_r))
        off += n_r
    assert off == num_local_tokens

    def _slice_scale(start: int, end: int) -> torch.Tensor | None:
        if a1_scale is None:
            return None
        if a1_scale.ndim == 0:
            return a1_scale
        return a1_scale[start:end]

    def _finish_shared(
        shared_mid: SharedExpertsInput | None,
    ) -> tuple[torch.Tensor | None, bool]:
        if not run_mk_shared or shared_experts is None:
            return None, False
        if shared_mid is not None:
            s_out = shared_experts.forward_down_proj(shared_mid, store_output=False)
        else:
            s_out = shared_experts.pop_ready_output()
        if s_out is None:
            return None, False
        can_merge = (
            want_combine_shared
            and s_out.shape == output.shape
            and s_out.dtype == output.dtype
            and s_out.device == output.device
            and s_out.is_contiguous()
        )
        if not can_merge:
            shared_experts.restore_output(s_out)
            return None, False
        return s_out, True

    # Synchronous fallback when comm_stream is unavailable or bypassed for
    # small eager single-stream PCIe IPC batches.
    if not use_comm_stream:
        assert num_chunks == 1
        prep = pf._prepare_local_inputs(
            a1,
            quant_config,
            defer_input_quant=defer_input_quant,
            a1_scale=a1_scale,
            total_tokens=total_batch_tokens,
        )
        tensors = [prep.a1q, topk_weights, topk_ids]
        if prep.scales is not None:
            tensors.extend(prep.scales)
        ag_res = comm_group.all_gatherv(tensors, dim=0, sizes=sizes)
        a1q_g, a1q_scale_g, tw_g, tid_g = pf._unwrap_gathered_inputs(
            ag_res, prep, quant_config
        )
        if run_mk_shared and shared_experts is not None and se_input is not None:
            shared_experts(se_input, SharedExpertsOrder.MK_INTERNAL_OVERLAPPED)
        _, rs_in = _run_moe_experts_chunk(
            fused_experts=fused_experts,
            out_dtype=out_dtype,
            a1q=a1q_g,
            a1q_scale=a1q_scale_g,
            w1=w1,
            w2=w2,
            topk_weights=tw_g,
            topk_ids=tid_g,
            activation=activation,
            global_num_experts=global_num_experts,
            local_num_experts=local_num_experts,
            expert_map=expert_map,
        )
        comm_group.reduce_scatterv_into_output(rs_in, output, dim=0, sizes=sizes)
        shared_out, _ = _finish_shared(None)
        if shared_out is not None and num_local_tokens > 0:
            if _can_fuse_agrs_shared_mhc(output, shared_out):
                _maybe_defer_or_add_wave_combine(
                    output,
                    (shared_out,),
                    defer_wave_add=True,
                    keepalive=(output, shared_out),
                )
            else:
                output.add_(shared_out)
        return output

    assert comm_stream is not None
    ev_in, ev_ag, ev_moe, ev_rs = pf._get_agrs_pipeline_events(
        event_factory=event_factory
    )
    last_comm_ev: Any = None
    in_keepalive: list[Any] = []
    fused_outs: list[torch.Tensor] = []
    rs_ins: list[torch.Tensor] = []
    preps: list[Any] = []
    ag_results: list[list[torch.Tensor]] = []
    shared_mid: SharedExpertsInput | None = None

    def _enqueue_ag(c: int) -> None:
        nonlocal last_comm_ev
        start, end = local_ranges[c]
        prep_c = pf._prepare_local_inputs(
            a1[start:end],
            quant_config,
            defer_input_quant=defer_input_quant,
            a1_scale=_slice_scale(start, end),
            total_tokens=sum(int(s) for s in chunk_sizes_list[c]),
        )
        preps.append(prep_c)
        tw_c = topk_weights[start:end]
        tid_c = topk_ids[start:end]
        tensors_c = [prep_c.a1q, tw_c, tid_c]
        if prep_c.scales is not None:
            tensors_c.extend(prep_c.scales)
        in_keepalive.extend(tensors_c)
        if compute_stream is not None:
            ev_in[c].record(compute_stream)
        for t in tensors_c:
            _record_stream(t, comm_stream)
        with _stream_context(comm_stream):
            if compute_stream is not None:
                comm_stream.wait_event(ev_in[c])
            res_c = comm_group.all_gatherv(tensors_c, dim=0, sizes=chunk_sizes_list[c])
            ev_ag[c].record(comm_stream)
            last_comm_ev = ev_ag[c]
        for t in res_c:
            _record_stream(t, compute_stream)
        ag_results.append(res_c)

    def _enqueue_rs(c: int, rs_in_c: torch.Tensor) -> None:
        nonlocal last_comm_ev
        start, end = local_ranges[c]
        out_slice = output[start:end]
        if compute_stream is not None:
            ev_moe[c].record(compute_stream)
        _record_stream(rs_in_c, comm_stream)
        _record_stream(output, comm_stream)
        with _stream_context(comm_stream):
            if compute_stream is not None:
                comm_stream.wait_event(ev_moe[c])
            comm_group.reduce_scatterv_into_output(
                rs_in_c, out_slice, dim=0, sizes=chunk_sizes_list[c]
            )
            ev_rs[c].record(comm_stream)
            last_comm_ev = ev_rs[c]

    try:
        # 1. Prepare & launch AG(0) on comm_stream immediately.
        _enqueue_ag(0)

        # 2. For 2-chunk mode, prepare & enqueue AG(1) onto FIFO comm_stream
        #    immediately so AG(1) starts back-to-back with 0 host gap the
        #    instant AG(0) completes (while MoE(0) runs on compute_stream).
        if num_chunks == 2:
            _enqueue_ag(1)

        # 3. Overlap shared_experts Phase 1 (or full) on compute_stream with AG(0).
        if run_mk_shared and shared_experts is not None and se_input is not None:
            if can_split_shared:
                shared_mid = shared_experts.forward_gate_up_act(
                    se_input, SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
                )
            else:
                shared_experts(se_input, SharedExpertsOrder.MK_INTERNAL_OVERLAPPED)

        # 4. Run MoE(c) on compute_stream and enqueue RS(c) on comm_stream.
        for c in range(num_chunks):
            if compute_stream is not None:
                compute_stream.wait_event(ev_ag[c])
            a1q_g, a1q_scale_g, tw_g, tid_g = pf._unwrap_gathered_inputs(
                ag_results[c], preps[c], quant_config
            )
            fused_out_c, rs_in_c = _run_moe_experts_chunk(
                fused_experts=fused_experts,
                out_dtype=out_dtype,
                a1q=a1q_g,
                a1q_scale=a1q_scale_g,
                w1=w1,
                w2=w2,
                topk_weights=tw_g,
                topk_ids=tid_g,
                activation=activation,
                global_num_experts=global_num_experts,
                local_num_experts=local_num_experts,
                expert_map=expert_map,
            )
            fused_outs.append(fused_out_c)
            rs_ins.append(rs_in_c)
            _enqueue_rs(c, rs_in_c)

        # 5. Overlap shared_experts Phase 2 (w2) on compute_stream with RS(last).
        shared_out, can_merge_shared = _finish_shared(shared_mid)
        shared_mid = None

        # 6. Decide deferred completion / mHC shared-add fusion before
        #    touching chunk-0 rows so fused SM120 mHC can eliminate standalone
        #    `output.add_(shared_out)` on both head and tail.
        last_idx = num_chunks - 1
        last_start, last_end = local_ranges[last_idx]
        tail_rows = last_end - last_start
        shared_safe_for_defer = can_merge_shared or shared_experts is None
        stream_safe_for_defer = (
            not in_piecewise_cudagraph() and BreakableCUDAGraphCapture.current() is None
        )
        can_defer_prefill_split = (
            want_defer_last
            and shared_safe_for_defer
            and stream_safe_for_defer
            and num_chunks == 2
            and envs.VLLM_DSV41_OVERLAP_QKV_COMBINE > 0
            and 0 < last_start < num_local_tokens
            and (last_start % _MHC_SPLIT_ROW_ALIGN) == 0
        )
        # On PcieDmaRing (e.g. C=80/96 decode with i8_ring RS), deferring RS(0)
        # behind Layer L+1 L2Prefetch bucket-1 contends with i8_ring's SM
        # quant/dequant kernels; keep decode whole-defer for low-C non-DMA
        # (PCIe IPC) decode where L2Prefetch bucket-0 + IPC RS overlap cleanly.
        can_defer_decode_whole = (
            want_defer_last
            and shared_safe_for_defer
            and stream_safe_for_defer
            and not rs_uses_dma
            and envs.VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE > 0
        )
        fuse_shared_mhc = _can_fuse_agrs_shared_mhc(output, shared_out)
        if num_chunks == 2:
            if compute_stream is not None:
                compute_stream.wait_event(ev_rs[0])
            if shared_out is not None and last_start > 0 and not fuse_shared_mhc:
                output[:last_start].add_(shared_out[:last_start])

        # 7. Defer RS(last) + tail shared add via PendingChunkCombine when safe,
        #    otherwise join on compute_stream before returning.
        if can_defer_prefill_split or can_defer_decode_whole:
            ready_rows = last_start if can_defer_prefill_split else 0
            if fuse_shared_mhc and shared_out is not None:
                done_handle: Any = (
                    _SplitWaveCombineDeferredJoin(
                        (ev_rs[last_idx],), output, (shared_out,)
                    )
                    if can_defer_prefill_split
                    else _WaveCombineDeferredJoin(
                        (ev_rs[last_idx],), output, (shared_out,)
                    )
                )
            else:
                out_tail = output[last_start:last_end]
                shared_tail = (
                    shared_out[last_start:last_end]
                    if (shared_out is not None and tail_rows > 0)
                    else None
                )
                done_handle = (
                    _DeferredSharedAddJoin(ev_rs[last_idx], out_tail, shared_tail)
                    if shared_tail is not None
                    else ev_rs[last_idx]
                )
            register_pending_chunk_combine(
                PendingChunkCombine(
                    tensor_data_ptr=output.data_ptr(),
                    ready_rows=ready_rows,
                    done_event=done_handle,
                    keepalive=(
                        output,
                        fused_outs[last_idx],
                        rs_ins[last_idx],
                        shared_out,
                    ),
                )
            )
            last_comm_ev = None
            return output

        if compute_stream is not None:
            compute_stream.wait_event(ev_rs[last_idx])
        last_comm_ev = None
        if fuse_shared_mhc and shared_out is not None:
            _maybe_defer_or_add_wave_combine(
                output,
                (shared_out,),
                defer_wave_add=True,
                keepalive=(output, shared_out),
            )
        elif shared_out is not None and tail_rows > 0:
            output[last_start:last_end].add_(shared_out[last_start:last_end])
        return output
    except Exception:
        if last_comm_ev is not None and compute_stream is not None:
            compute_stream.wait_event(last_comm_ev)
        raise
