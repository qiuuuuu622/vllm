# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm sparse MLA DCP decode: the DCP top-k score all-gather + merge overlaps
the query absorption + gather on a side stream."""

from typing import TYPE_CHECKING, Any, cast

import torch

import vllm.envs as envs
from vllm.platforms import current_platform
from vllm.v1.kv_cache_interface import is_quantized_kv_cache
from vllm.v1.worker.ubatching import dbo_enabled

if TYPE_CHECKING:
    from vllm.model_executor.layers.attention.mla_attention import (
        MLAAttention,
        MLACommonMetadata,
    )


def prepare_query_and_scores(
    layer: "MLAAttention",
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    attn_metadata: "MLACommonMetadata",
    num_mqa_tokens: int,
    shardq: Any,
) -> tuple[torch.Tensor, dict[str, Any]] | None:
    """Overlap the DCP top-k score all-gather + merge of a ROCm sparse decode
    step with its query absorption + gather. Returns the gathered query and
    the `forward_mqa` arguments carrying the merged top-k, or None to
    prepare the query on the stock path."""
    if not _can_overlap(layer, q, attn_metadata, num_mqa_tokens, shardq):
        return None
    mqa_q, precomputed_dcp_topk = _prepare_overlapped(
        layer, q[:num_mqa_tokens], kv_cache, attn_metadata, num_mqa_tokens
    )
    return mqa_q, {"precomputed_dcp_topk": precomputed_dcp_topk}


def _can_overlap(
    layer: "MLAAttention",
    q: torch.Tensor,
    attn_metadata: "MLACommonMetadata",
    num_mqa_tokens: int,
    shardq: Any,
) -> bool:
    """Eager ROCm piecewise capture breaks can hang on cross-stream HIP event
    sync (see rocm.py:set_device), so the overlap runs under stream capture
    only."""
    if (
        not current_platform.is_rocm()
        or envs.VLLM_BATCH_INVARIANT
        or dbo_enabled("all-reduce-overlap")
        or not q.is_cuda
        or layer.impl.dcp_world_size <= 1
        or layer.use_pcp
        or shardq is not None
        or layer.dcp_manager is None
        or layer.dcp_manager.query_gather is None
        or hasattr(layer.kv_b_proj, "apply_mla_absorbed_kv_b_lora")
        or layer.is_aiter_triton_fp4_bmm_enabled
        or layer.is_aiter_triton_fp8_bmm_enabled
        or layer.is_amx_bmm_enabled
        or layer.q_pad_num_heads is not None
        or (
            is_quantized_kv_cache(layer.kv_cache_dtype)
            and layer.impl.supports_quant_query_input
        )
        or layer._fused_decode_query_heads(attn_metadata) is not None
    ):
        return False
    can_overlap = getattr(layer.impl, "can_overlap_dcp_scores", None)
    if can_overlap is None or not can_overlap(attn_metadata, num_mqa_tokens):
        return False
    return torch.cuda.is_current_stream_capturing()


def _prepare_overlapped(
    layer: "MLAAttention",
    q_local: torch.Tensor,
    kv_cache: torch.Tensor,
    attn_metadata: "MLACommonMetadata",
    num_mqa_tokens: int,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Double-pipeline DCP score all_gather + merge against query
    absorption + gather while keeping both DCP collectives serialized on
    `main_stream` (IPC-safe for AITER custom all-gather / a2a / ag_rs)."""
    dcp_manager = layer.dcp_manager
    assert dcp_manager is not None
    assert dcp_manager.query_gather is not None
    impl = cast(Any, layer.impl)
    device = q_local.device
    main_stream = torch.cuda.current_stream(device)
    (
        side_stream,
        ev_fork,
        ev_q_ready,
        ev_scores_ready,
        ev_topk_merged,
    ) = impl.get_dcp_scores_overlap_state(device, main_stream)

    # Pre-allocate cross-stream output buffers on main_stream before fork
    # so they live in main_stream's memory pool across CUDA-graph layers.
    mqa_q_buf = q_local.new_empty(
        (
            num_mqa_tokens,
            layer.num_heads,
            layer.kv_lora_rank + layer.qk_rope_head_dim,
        )
    )
    out_slots, out_indptr = impl.alloc_dcp_topk_buffers(num_mqa_tokens, device)

    def absorb_query() -> torch.Tensor:
        mqa_q_local = layer._prepare_mqa_query(
            q_local,
            qrep_decode=False,
            gather_query=True,
            gather_dcp_query=False,
            out_buf=mqa_q_buf,
        )
        assert isinstance(mqa_q_local, torch.Tensor)
        return mqa_q_local

    def merge_scores(gathered_scores: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return impl.merge_gathered_dcp_scores(
            gathered_scores,
            kv_cache,
            attn_metadata,
            num_mqa_tokens,
            out_slots=out_slots,
            out_indptr=out_indptr,
        )

    fast_gather = getattr(impl, "uses_fast_dcp_scores_gather", None)
    if fast_gather is not None and fast_gather(num_mqa_tokens, attn_metadata):
        # 1-phase overlap: Lamport score gather (~4 us) is shorter than a
        # cross-stream HIP event round-trip (~14 us), so keep score gather
        # and Q absorption on main_stream and fork once to overlap score
        # merge on side_stream against Q absorption + query_gather
        # (2 HIP events instead of 4).
        gathered_scores = impl.gather_dcp_scores(num_mqa_tokens, attn_metadata)
        ev_fork.record(main_stream)
        side_stream.wait_event(ev_fork)

        mqa_q = dcp_manager.query_gather(absorb_query())

        with torch.cuda.stream(side_stream):
            precomputed_dcp_topk = merge_scores(gathered_scores)
            ev_topk_merged.record(side_stream)

        main_stream.wait_event(ev_topk_merged)
        del gathered_scores
        return mqa_q, precomputed_dcp_topk

    ev_fork.record(main_stream)
    side_stream.wait_event(ev_fork)

    # Phase 1: main_stream gathers DCP scores while side_stream absorbs Q.
    gathered_scores = impl.gather_dcp_scores(num_mqa_tokens, attn_metadata)
    ev_scores_ready.record(main_stream)

    with torch.cuda.stream(side_stream):
        mqa_q_local = absorb_query()
        ev_q_ready.record(side_stream)

    # Phase 2: enqueue query_gather on main_stream before side_stream's
    # merge kernels so the collective claims CUs first in the DAG and
    # overlaps host launch of the merge kernels in eager mode.
    main_stream.wait_event(ev_q_ready)
    mqa_q = dcp_manager.query_gather(mqa_q_local)

    with torch.cuda.stream(side_stream):
        side_stream.wait_event(ev_scores_ready)
        precomputed_dcp_topk = merge_scores(gathered_scores)
        ev_topk_merged.record(side_stream)

    # Join before forward_mqa consumes precomputed_dcp_topk and before
    # gathered_scores is eligible for recycling on main_stream.
    main_stream.wait_event(ev_topk_merged)
    del gathered_scores
    return mqa_q, precomputed_dcp_topk
