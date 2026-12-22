# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import torch
import torch.distributed as dist

from vllm import envs
from vllm.config import ParallelConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.config.fault_tolerance import ft_tp_barrier_required
from vllm.distributed.parallel_state import get_dp_group, get_tp_group
from vllm.v1.worker.dp_utils import should_skip_dp_coordination
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
)
from vllm.v1.worker.ubatch_utils import check_ubatch_thresholds, get_num_ubatches


@dataclass(frozen=True, slots=True)
class DPSyncState:
    """What a `dispatch_cg_and_sync_dp` call agreed across DP ranks.

    Every field is identical on every rank, so callers can branch on them
    without disagreeing about whether to run a collective. Never add a per-rank
    value here.
    """

    # Per-rank token counts, for the forward context. All entries hold the
    # agreed padded count, unless `eager`, where nothing was padded.
    num_tokens_across_dp: torch.Tensor
    # Agreed uniform decode length. None means the ranks disagreed, which is an
    # answer, not "unknown".
    uniform_token_count: int | None
    # Agreed query-length bound. None disables varlen decode graphs.
    max_query_len: int | None
    # Whether the ranks agreed to run eager. A dispatch reusing this must run
    # eager too; no shape was agreed, so picking a graph per rank would diverge.
    eager: bool
    # Largest real request count scheduled on any rank before graph padding.
    num_reqs: int
    # Whether every rank's scheduler found that none of its requests can use this
    # step's drafts, so all ranks skip drafting together.
    skip_drafts: bool = False
    # Agreed speculative-token draft depth across active DP ranks, or None when
    # speculative decoding is disabled or no active rank voted a depth.
    num_spec_tokens: int | None = None
    # Optional model-specific integer rows piggybacked onto the single DP
    # cpu_all_reduce_ collective (shape `[extra_rows, dp_size]`, full width).
    extra_dp_sync: torch.Tensor | None = None
    # Agreed prefill layer slice [start, end), or None for full-model step.
    layer_slice: tuple[int, int] | None = None


def sync_cudagraph_and_dp_padding(
    cudagraph_manager: CudaGraphManager | None,
    desired_batch_desc: BatchExecutionDescriptor,
    num_tokens: int,
    num_reqs: int,
    uniform_token_count: int | None,
    dp_size: int,
    dp_rank: int,
    max_query_len: int | None = None,
    num_active_loras: int = 0,
    parallel_config: ParallelConfig | None = None,
    allow_ubatching: bool = False,
    uniform_decode: bool = False,
    allow_skip_drafts: bool = False,
    num_spec_tokens: int | None = None,
    sync_num_spec_tokens_max: bool = False,
    extra_dp_sync_values: Sequence[int] | None = None,
    layer_slice: tuple[int, int] | None = None,
) -> tuple[BatchExecutionDescriptor, DPSyncState | None]:
    """Coordinates the batch descriptor and DP padding across all ranks.

    Returns (synced_batch_desc, sync). `sync` is None when no rank has work.
    """
    assert dp_size > 1, "DP size must be greater than 1"
    extra_rows = len(extra_dp_sync_values) if extra_dp_sync_values else 0
    tensor = torch.zeros(10 + extra_rows, dp_size, dtype=torch.int32, device="cpu")
    tensor[0][dp_rank] = num_tokens
    tensor[1][dp_rank] = desired_batch_desc.cg_mode.value
    tensor[2][dp_rank] = uniform_token_count or 0  # (0 means None)
    tensor[3][dp_rank] = max_query_len or -1  # (-1 means None)
    tensor[4][dp_rank] = int(allow_ubatching)
    tensor[5][dp_rank] = num_reqs
    tensor[6][dp_rank] = int(allow_skip_drafts)
    # Idle / dummy ranks abstain (-1) so active ranks determine the shared K.
    tensor[7][dp_rank] = (
        num_spec_tokens
        if num_tokens > 0 and num_spec_tokens is not None and not allow_skip_drafts
        else -1
    )
    if layer_slice is not None:
        tensor[8][dp_rank] = int(layer_slice[0])
        tensor[9][dp_rank] = int(layer_slice[1])
    if extra_rows:
        assert extra_dp_sync_values is not None
        for idx, val in enumerate(extra_dp_sync_values):
            tensor[10 + idx][dp_rank] = int(val)
    if should_skip_dp_coordination():
        tensor[:] = tensor[:, dp_rank, None].clone()
    else:
        get_dp_group().cpu_all_reduce_(tensor)

    # Full width, dead slots included: returned in DPSyncState, whose
    # consumers index it by original dp_rank.
    num_tokens_across_dp_full = tensor[0]
    extra_dp_sync_full = tensor[10:] if extra_rows else None

    if parallel_config is not None and parallel_config.enable_fault_tolerance:
        # Per-step barrier over the TP cpu group: a faulted sibling stops
        # arriving, so survivors fail here on the host instead of leaving
        # an orphaned TP collective running on device.
        if ft_tp_barrier_required(parallel_config):
            dist.barrier(group=get_tp_group().cpu_group)

        if dead_dp_ranks := get_dp_group().dead_dp_ranks:
            # Drop the failed ranks' columns so the min / all(==1) agreements
            # below only see ranks that are still running.
            tensor = tensor[:, [r for r in range(dp_size) if r not in dead_dp_ranks]]

    # With dead DP ranks (FT), the dead ranks' columns were dropped above:
    # dim 1 (per-rank) of these rows covers live ranks only.
    num_tokens_across_dp = tensor[0]
    cg_mode_across_dp = tensor[1]
    uniform_token_counts_across_dp = tensor[2]
    max_query_lens_across_dp = tensor[3]
    allow_ubatching_across_dp = tensor[4]
    num_reqs_across_dp = tensor[5]
    allow_skip_drafts_across_dp = tensor[6]
    num_spec_tokens_across_dp = tensor[7]
    layer_slice_start_across_dp = tensor[8]
    layer_slice_end_across_dp = tensor[9]
    synced_layer_slice_end = int(layer_slice_end_across_dp.max())
    synced_layer_slice: tuple[int, int] | None = (
        (int(layer_slice_start_across_dp.max()), synced_layer_slice_end)
        if synced_layer_slice_end > 0
        else None
    )
    if synced_layer_slice is not None:
        # Force all DP ranks (including dummy ranks) into eager mode on the
        # exact same layer slice, disabling ubatching.
        cg_mode_across_dp[:] = CUDAGraphMode.NONE.value
        allow_ubatching_across_dp[:] = 0
    skip_drafts = bool(torch.all(allow_skip_drafts_across_dp == 1))

    synced_num_spec_tokens: int | None = None
    if skip_drafts:
        synced_num_spec_tokens = 0
    else:
        active_spec_votes = num_spec_tokens_across_dp[num_spec_tokens_across_dp >= 0]
        if active_spec_votes.numel() > 0:
            synced_num_spec_tokens = int(
                active_spec_votes.max()
                if sync_num_spec_tokens_max
                else active_spec_votes.min()
            )

    # If ranks disagree on the uniform token count, or its 0 (means None) set to None
    synced_uniform_token_count: int | None = int(uniform_token_counts_across_dp[0])
    if synced_uniform_token_count == 0 or not torch.all(
        uniform_token_counts_across_dp == synced_uniform_token_count
    ):
        synced_uniform_token_count = None

    # Varlen decode graphs need the same query-length bound on every rank.
    synced_max_query_len: int | None = None
    if bool(torch.all(max_query_lens_across_dp != -1)):
        synced_max_query_len = int(max_query_lens_across_dp.max())

    if torch.all(num_tokens_across_dp == 0).item():
        synced_desc = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE, num_tokens=0, num_reqs=0
        )
        return synced_desc, None

    diag_enabled = envs.VLLM_EPLB_GEMM_DIAG_INTERVAL > 0
    raw_dp_max = int(num_tokens_across_dp.max()) if diag_enabled else 0
    raw_dp_sum = int(num_tokens_across_dp.sum()) if diag_enabled else 0
    raw_dp_ranks = int(num_tokens_across_dp.numel()) if diag_enabled else 1

    def _record_cg_diag(desc: BatchExecutionDescriptor) -> None:
        if diag_enabled:
            from vllm.distributed.eplb.diag import record_step_cg_padding

            record_step_cg_padding(
                raw_num_tokens=num_tokens,
                cg_padded_tokens=desc.num_tokens,
                dp_max_tokens=raw_dp_max,
                dp_raw_sum=raw_dp_sum,
                dp_size=raw_dp_ranks,
            )

    synced_num_reqs = int(num_reqs_across_dp.max())
    if torch.all(allow_ubatching_across_dp == 1):
        # This rank voted too, so its caller passed a config.
        assert parallel_config is not None
        # A uniform decode only if every rank runs the same uniform query
        # length, so every rank reaches the same answer here.
        uniform_decode_across_dp = uniform_decode and torch.all(
            uniform_token_counts_across_dp == (uniform_token_count or 0)
        )
        if check_ubatch_thresholds(
            parallel_config,
            # Thresholds only grow with the token count, so holding the smallest
            # rank to them holds every rank to them.
            int(num_tokens_across_dp.min()),
            uniform_decode=uniform_decode_across_dp,
        ):
            # Expert all-to-all requires every rank to split and pad equally.
            # Empty microbatches run as dummy batches.
            ubatch_num_tokens = int(num_tokens_across_dp.max())
            num_ubatches = get_num_ubatches(parallel_config)
            ubatch_desc = None
            if cudagraph_manager is not None:
                # Match a FULL microbatched CUDA graph, falling back to an eager
                # descriptor if no graph matches.
                ubatch_desc = cudagraph_manager.dispatch(
                    synced_num_reqs,
                    ubatch_num_tokens,
                    synced_uniform_token_count,
                    num_active_loras=num_active_loras,
                    num_ubatches=num_ubatches,
                )
                if (
                    ubatch_desc.cg_mode == CUDAGraphMode.NONE
                    or 2 * int(num_tokens_across_dp.min()) < ubatch_desc.num_tokens
                ):
                    # If no graph matches or one rank has an empty second
                    # microbatch, run eager with this rank's own requests.
                    ubatch_desc = None
            if ubatch_desc is None:
                ubatch_desc = BatchExecutionDescriptor(
                    cg_mode=CUDAGraphMode.NONE,
                    num_tokens=ubatch_num_tokens,
                    num_reqs=num_reqs,
                    num_active_loras=desired_batch_desc.num_active_loras,
                    num_ubatches=num_ubatches,
                )
            # Refresh the token count to include CUDA graph padding.
            ubatch_num_tokens = ubatch_desc.num_tokens
            _record_cg_diag(ubatch_desc)
            is_piecewise = ubatch_desc.cg_mode == CUDAGraphMode.PIECEWISE
            return ubatch_desc, DPSyncState(
                num_tokens_across_dp=torch.full_like(
                    num_tokens_across_dp_full, ubatch_num_tokens
                ),
                uniform_token_count=(
                    None if is_piecewise else synced_uniform_token_count
                ),
                max_query_len=None if is_piecewise else synced_max_query_len,
                eager=ubatch_desc.cg_mode == CUDAGraphMode.NONE,
                num_reqs=synced_num_reqs,
                skip_drafts=skip_drafts,
                num_spec_tokens=synced_num_spec_tokens,
                extra_dp_sync=extra_dp_sync_full,
                layer_slice=synced_layer_slice,
            )

    synced_cg_mode = CUDAGraphMode(int(cg_mode_across_dp.min()))
    if synced_cg_mode != CUDAGraphMode.NONE:
        assert cudagraph_manager is not None, (
            "cudagraph_manager should only be None during profile run, "
            "where synced_cg_mode must be NONE across all DP ranks"
        )
        # Never upgrade a PIECEWISE vote (e.g. a rank running a micro-chunk
        # prefill or mixed batch) back to FULL via decode-only hints.
        dispatch_uniform = (
            None
            if synced_cg_mode == CUDAGraphMode.PIECEWISE
            else synced_uniform_token_count
        )
        dispatch_max_q = (
            None if synced_cg_mode == CUDAGraphMode.PIECEWISE else synced_max_query_len
        )
        # Every rank needs the same token padding for EP.
        # PIECEWISE descriptors still have no request padding.
        # num_active_loras is per-rank and doesn't need cross-rank agreement.
        synced_desc = cudagraph_manager.dispatch(
            synced_num_reqs,
            int(num_tokens_across_dp.max()),
            dispatch_uniform,
            num_active_loras=num_active_loras,
            max_query_len=dispatch_max_q,
        )
        if (
            synced_cg_mode == CUDAGraphMode.PIECEWISE
            and synced_desc.cg_mode == CUDAGraphMode.FULL
        ):
            synced_desc = BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_active_loras=desired_batch_desc.num_active_loras,
            )
        if synced_desc.cg_mode == CUDAGraphMode.PIECEWISE:
            skew_min = envs.VLLM_DP_PIECEWISE_SKEW_MIN_TOKENS
            max_pad_ratio = envs.VLLM_DP_PIECEWISE_MAX_PAD_RATIO
            live_dp_size = int(num_tokens_across_dp.numel())
            if live_dp_size > 1 and skew_min > 0 and max_pad_ratio > 0:
                max_tokens = int(num_tokens_across_dp.max())
                total_tokens = int(num_tokens_across_dp.sum())
                if (
                    max_tokens > skew_min
                    and synced_desc.num_tokens * live_dp_size
                    > total_tokens * max_pad_ratio
                ):
                    synced_desc = BatchExecutionDescriptor(
                        cg_mode=CUDAGraphMode.NONE,
                        num_tokens=num_tokens,
                        num_reqs=num_reqs,
                        num_active_loras=desired_batch_desc.num_active_loras,
                    )
        if synced_desc.cg_mode != CUDAGraphMode.NONE:
            num_tokens_across_dp_full[:] = synced_desc.num_tokens
            _record_cg_diag(synced_desc)
            # PIECEWISE graphs have no uniform/varlen decode contract; clear
            # decode-only hints so idle ranks (`InputBatch.make_dummy`) and
            # speculators reusing `dp_sync_state` stay on PIECEWISE as well.
            is_piecewise = synced_desc.cg_mode == CUDAGraphMode.PIECEWISE
            return synced_desc, DPSyncState(
                num_tokens_across_dp=num_tokens_across_dp_full,
                uniform_token_count=(
                    None if is_piecewise else synced_uniform_token_count
                ),
                max_query_len=None if is_piecewise else synced_max_query_len,
                eager=False,
                num_reqs=synced_num_reqs,
                skip_drafts=skip_drafts,
                num_spec_tokens=synced_num_spec_tokens,
                extra_dp_sync=extra_dp_sync_full,
                layer_slice=synced_layer_slice,
            )

    # An eager vote or a missing shared graph leaves each rank's batch unpadded.
    eager_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.NONE,
        num_tokens=num_tokens,
        num_reqs=num_reqs,
        num_active_loras=desired_batch_desc.num_active_loras,
    )
    _record_cg_diag(eager_desc)
    return (
        eager_desc,
        DPSyncState(
            num_tokens_across_dp=num_tokens_across_dp_full,
            uniform_token_count=synced_uniform_token_count,
            max_query_len=synced_max_query_len,
            eager=True,
            num_reqs=synced_num_reqs,
            skip_drafts=skip_drafts,
            num_spec_tokens=synced_num_spec_tokens,
            extra_dp_sync=extra_dp_sync_full,
            layer_slice=synced_layer_slice,
        ),
    )


def dispatch_cg_and_sync_dp(
    cudagraph_manager: CudaGraphManager | None,
    num_reqs: int,
    num_tokens: int,
    uniform_token_count: int | None,
    dp_size: int,
    dp_rank: int,
    max_query_len: int | None = None,
    need_eager: bool = False,
    num_active_loras: int = 0,
    parallel_config: ParallelConfig | None = None,
    allow_ubatching: bool = False,
    uniform_decode: bool = False,
    allow_skip_drafts: bool = False,
    num_spec_tokens: int | None = None,
    sync_num_spec_tokens_max: bool = False,
    dp_sync_state: DPSyncState | None = None,
    extra_dp_sync_values: Sequence[int] | None = None,
    layer_slice: tuple[int, int] | None = None,
) -> tuple[BatchExecutionDescriptor, DPSyncState | None]:
    """Pick a cudagraph descriptor for this batch, agreeing it across DP ranks.

    Runs a collective when dp_size > 1 so every rank dispatches to the same
    shape. Pass `dp_sync_state` from a dispatch already made over this same batch (a
    drafter's prefill runs the target's batch shape) to reuse that agreement
    instead, with no collective.

    Args:
        cudagraph_manager: Manager to dispatch against. May be None only when
            `need_eager` is True (profile run).
        num_reqs: Requests in this rank's batch.
        num_tokens: Tokens in this rank's batch, already padded by the caller.
        uniform_token_count: Per-request token count if this rank's batch is a
            uniform decode, else None. `dp_sync_state.uniform_token_count` takes its
            place when a sync is reused, since that one is agreed across ranks.
        dp_size: Data-parallel world size. 1 skips all cross-rank work.
        dp_rank: This rank's index in the DP group.
        max_query_len: Upper bound on per-request query length, for selecting
            varlen decode graphs. None, as for a batch that is not decode-graph
            eligible, keeps the batch out of graphs that constrain it. Reusing a
            sync replaces this with `dp_sync_state.max_query_len`, including
            when it is None.
        need_eager: Force `CUDAGraphMode.NONE` instead of dispatching.
        num_active_loras: Active LoRA count for this rank. Does not need
            cross-rank agreement; it never changes a bucket's token count.
        parallel_config: Only needed for FT coordination and to decide whether
            to microbatch, so callers that do neither can leave it out.
        allow_ubatching: Whether this rank's batch may be split into
            microbatches. Agreed across ranks before it takes effect.
        uniform_decode: Whether this rank's batch is a uniform decode, used
            to pick the microbatching split.
        allow_skip_drafts: Whether this rank allows skipping drafts, because
            none of its requests can use this step's drafts. Agreed across ranks
            (all must allow it) into `DPSyncState.skip_drafts`.
        num_spec_tokens: This rank's scheduled speculative draft depth for this
            step, or None when speculative decoding is disabled or this rank is
            idle/abstaining. Agreed across active ranks into
            `DPSyncState.num_spec_tokens`.
        sync_num_spec_tokens_max: Whether to agree on the maximum (for async
            scheduling, so already-scheduled placeholders on every rank receive
            valid drafts) rather than the minimum (for sync scheduling, to stay
            within captured graph bounds) across active DP ranks.
        dp_sync_state: Agreement from a prior dispatch over this same batch, to reuse.
            Must come from a batch with this same padded `num_tokens` and the
            same `uniform_token_count`; `num_reqs` may differ, as neither
            depends on it. Passing a sync from a different batch is a caller
            error and trips an assert.
        extra_dp_sync_values: Optional model-specific integer vector piggybacked
            onto the single DP `cpu_all_reduce_` collective and returned in
            `DPSyncState.extra_dp_sync`.

    Returns:
        (batch_desc, sync), where `sync` is this batch's agreement for a later
        dispatch to reuse. It is None when `dp_size` is 1 or no rank has work.

    """
    reuse_eager = dp_sync_state is not None and dp_sync_state.eager

    if need_eager or reuse_eager:
        batch_desc = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            num_active_loras=num_active_loras,
        )
    else:
        assert cudagraph_manager is not None, (
            "cudagraph_manager should only be None during profile run, "
            "where need_eager must be True"
        )
        batch_desc = cudagraph_manager.dispatch(
            num_reqs,
            num_tokens,
            dp_sync_state.uniform_token_count if dp_sync_state else uniform_token_count,
            num_active_loras=num_active_loras,
            max_query_len=(
                dp_sync_state.max_query_len if dp_sync_state else max_query_len
            ),
        )

    if dp_size == 1:
        # all-reduce-overlap: the split is a local decision; a split step runs eager.
        if (
            allow_ubatching
            and parallel_config is not None
            and parallel_config.dbo_schedule == "all-reduce-overlap"
            and batch_desc.cg_mode == CUDAGraphMode.NONE
            and not uniform_decode
            and check_ubatch_thresholds(
                parallel_config, num_tokens, uniform_decode=uniform_decode
            )
        ):
            batch_desc = replace(
                batch_desc, num_ubatches=get_num_ubatches(parallel_config)
            )
        if envs.VLLM_EPLB_GEMM_DIAG_INTERVAL > 0 and num_tokens > 0:
            from vllm.distributed.eplb.diag import record_step_cg_padding

            record_step_cg_padding(
                raw_num_tokens=num_tokens,
                cg_padded_tokens=batch_desc.num_tokens,
                dp_max_tokens=num_tokens,
                dp_raw_sum=num_tokens,
                dp_size=1,
            )
        return batch_desc, None

    if dp_sync_state is not None:
        assert dp_sync_state.num_tokens_across_dp[dp_rank] == num_tokens, (
            "reusing a DP sync taken over a different batch"
        )
        assert (
            dp_sync_state.uniform_token_count is None
            or uniform_token_count == dp_sync_state.uniform_token_count
        ), "reusing a DP sync taken over a different batch"
        if not dp_sync_state.eager and batch_desc.num_tokens != num_tokens:
            # Capture sizes can differ between managers, so this one may
            # pad further. Every rank pads alike, so report what will run.
            dp_sync_state = replace(
                dp_sync_state,
                num_tokens_across_dp=torch.full_like(
                    dp_sync_state.num_tokens_across_dp, batch_desc.num_tokens
                ),
            )
        return batch_desc, dp_sync_state

    return sync_cudagraph_and_dp_padding(
        cudagraph_manager,
        batch_desc,
        num_tokens,
        num_reqs,
        uniform_token_count,
        dp_size,
        dp_rank,
        max_query_len=max_query_len,
        parallel_config=parallel_config,
        num_active_loras=num_active_loras,
        allow_ubatching=allow_ubatching,
        uniform_decode=uniform_decode,
        allow_skip_drafts=allow_skip_drafts,
        num_spec_tokens=num_spec_tokens,
        sync_num_spec_tokens_max=sync_num_spec_tokens_max,
        extra_dp_sync_values=extra_dp_sync_values,
        layer_slice=layer_slice,
    )
