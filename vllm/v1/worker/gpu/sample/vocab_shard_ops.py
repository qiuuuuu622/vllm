# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Vocab-sharded Gumbel-max, greedy argmax, and min-p sampling ops."""

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import _gumbel_sample_kernel
from vllm.v1.worker.gpu.sample.vocab_shard import (
    VocabShardInfo,
    all_gather_rank_major,
)


@triton.jit
def _gumbel_combine_pack_kernel(
    local_argmax_ptr,
    local_argmax_stride,
    local_max_ptr,
    local_max_stride,
    out_packed_ptr,
    num_blocks,
    PADDED_NUM_BLOCKS: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    block = tl.arange(0, PADDED_NUM_BLOCKS)
    mask = block < num_blocks
    values = tl.load(
        local_max_ptr + row * local_max_stride + block, mask=mask, other=float("-inf")
    )
    nan_block = tl.min(tl.where(values != values, block, PADDED_NUM_BLOCKS), axis=0)
    if nan_block < PADDED_NUM_BLOCKS:
        winner = nan_block
    else:
        maximum = tl.max(values, axis=0)
        winner = tl.min(
            tl.where(mask & (values == maximum), block, PADDED_NUM_BLOCKS), axis=0
        )
    win_val = tl.load(local_max_ptr + row * local_max_stride + winner)
    win_id = tl.load(local_argmax_ptr + row * local_argmax_stride + winner)
    out_dtype = tl.int64 if USE_FP64 else tl.int32
    tl.store(out_packed_ptr + row * 2, win_val.to(out_dtype, bitcast=True))
    tl.store(out_packed_ptr + row * 2 + 1, win_id.to(out_dtype))


@triton.jit
def _reduce_tp_pairs_kernel(
    gathered_ptr,
    gathered_rank_stride,
    gathered_row_stride,
    out_ids_ptr,
    tp_size,
    PADDED_TP: tl.constexpr,
    USE_FP64: tl.constexpr,
    NAN_WINS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    ranks = tl.arange(0, PADDED_TP)
    mask = ranks < tp_size
    base = gathered_ptr + ranks * gathered_rank_stride + row * gathered_row_stride
    raw_vals = tl.load(base, mask=mask, other=0)
    raw_ids = tl.load(base + 1, mask=mask, other=0)
    vals = raw_vals.to(tl.float64 if USE_FP64 else tl.float32, bitcast=True)
    vals = tl.where(mask, vals, float("-inf"))
    if NAN_WINS:
        nan_rank = tl.min(tl.where(vals != vals, ranks, PADDED_TP), axis=0)
        if nan_rank < PADDED_TP:
            winner = nan_rank
        else:
            maximum = tl.max(vals, axis=0)
            winner = tl.min(
                tl.where(mask & (vals == maximum), ranks, PADDED_TP), axis=0
            )
    else:
        vals = tl.where(vals != vals, float("-inf"), vals)
        maximum = tl.max(vals, axis=0)
        winner = tl.min(tl.where(mask & (vals == maximum), ranks, PADDED_TP), axis=0)
    win_id = tl.sum(tl.where(ranks == winner, raw_ids, 0), axis=0)
    tl.store(out_ids_ptr + row, win_id.to(tl.int64))


def reduce_tp_packed_argmax(
    packed_pairs: torch.Tensor,
    tp_size: int,
    *,
    use_fp64: bool,
    nan_wins: bool,
) -> torch.Tensor:
    """All-gather pre-packed `[M, 2]` `(val_bits, global_id)` and pick global winner."""
    num_rows = packed_pairs.shape[0]
    out = torch.empty(num_rows, dtype=torch.int64, device=packed_pairs.device)
    if num_rows == 0:
        return out
    gathered = all_gather_rank_major(packed_pairs)
    _reduce_tp_pairs_kernel[(num_rows,)](
        gathered,
        gathered.stride(0),
        gathered.stride(1),
        out,
        tp_size,
        PADDED_TP=triton.next_power_of_2(tp_size),
        USE_FP64=use_fp64,
        NAN_WINS=nan_wins,
        num_warps=1,
    )
    return out


def sharded_gumbel_sample(
    local_logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    pos: torch.Tensor,
    *,
    shard_info: VocabShardInfo,
    apply_temperature: bool,
    is_drafting: bool,
    logits_cache: torch.Tensor | None = None,
    logits_cache_col: torch.Tensor | None = None,
    use_fp64: bool = False,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact vocab-sharded Gumbel-max sampling matching full-vocab `gumbel_sample`.

    `bias` (`[num_tokens, shard_width]`, the logits' dtype) is added to the
    logits, rounded to their dtype, before they are cached and sampled.
    """
    expanded_idx_mapping = expanded_idx_mapping.contiguous()
    pos = pos.contiguous()
    if logits_cache_col is not None:
        logits_cache_col = logits_cache_col.contiguous()
    num_tokens, shard_width = local_logits.shape
    if num_tokens == 0:
        return torch.empty(0, dtype=torch.int64, device=local_logits.device)
    if logits_cache is not None:
        assert local_logits.dtype == logits_cache.dtype
        assert logits_cache.size(-1) >= shard_width
    if bias is not None:
        assert bias.dtype == local_logits.dtype and bias.stride(-1) == 1
        assert bias.shape == local_logits.shape
    block_size = 1024
    num_blocks = triton.cdiv(shard_width, block_size)
    val_dtype = torch.float64 if use_fp64 else torch.float32
    pack_dtype = torch.int64 if use_fp64 else torch.int32
    local_argmax = local_logits.new_empty(num_tokens, num_blocks, dtype=torch.int64)
    local_max = local_logits.new_empty(num_tokens, num_blocks, dtype=val_dtype)
    per_token_col = logits_cache_col is not None and logits_cache_col.dim() > 0
    _gumbel_sample_kernel[(num_tokens, num_blocks)](
        local_argmax,
        local_argmax.stride(0),
        local_max,
        local_max.stride(0),
        logits_cache,
        logits_cache.stride(0) if logits_cache is not None else 0,
        logits_cache.stride(1) if logits_cache is not None else 0,
        logits_cache_col,
        None,
        0,
        None,
        local_logits,
        local_logits.stride(0),
        bias,
        bias.stride(0) if bias is not None else 0,
        expanded_idx_mapping,
        seed,
        pos,
        temperature,
        shard_width,
        shard_info.vocab_start,
        BLOCK_SIZE=block_size,
        IS_DRAFTING=is_drafting,
        APPLY_TEMPERATURE=apply_temperature,
        USE_FP64=use_fp64,
        PER_TOKEN_COL=per_token_col,
        HAS_BIAS=bias is not None,
    )
    packed = local_logits.new_empty((num_tokens, 2), dtype=pack_dtype)
    _gumbel_combine_pack_kernel[(num_tokens,)](
        local_argmax,
        local_argmax.stride(0),
        local_max,
        local_max.stride(0),
        packed,
        num_blocks,
        PADDED_NUM_BLOCKS=triton.next_power_of_2(num_blocks),
        USE_FP64=use_fp64,
        num_warps=1,
    )
    return reduce_tp_packed_argmax(
        packed, shard_info.tp_size, use_fp64=use_fp64, nan_wins=True
    )


@triton.jit
def _local_argmax_pack_kernel(
    x_ptr,
    x_stride,
    out_packed_ptr,
    valid_width,
    vocab_start,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    best_val = -float("inf")
    best_idx = 0
    for start in range(0, valid_width, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < valid_width
        v = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=-float("inf")).to(
            tl.float32
        )
        v = tl.where(v != v, -float("inf"), v)
        blk_val, blk_rel = tl.max(v, axis=0, return_indices=True)
        better = blk_val > best_val
        best_val = tl.where(better, blk_val, best_val)
        best_idx = tl.where(better, start + blk_rel, best_idx)
    best_val_i32 = best_val.to(tl.int32, bitcast=True)  # type: ignore[attr-defined]
    tl.store(out_packed_ptr + row * 2, best_val_i32)
    tl.store(out_packed_ptr + row * 2 + 1, (vocab_start + best_idx).to(tl.int32))


def sharded_greedy_argmax(
    local_logits: torch.Tensor, shard_info: VocabShardInfo
) -> torch.Tensor:
    """Exact vocab-sharded greedy argmax (NaNs mapped to -inf, lowest index wins)."""
    num_rows = local_logits.shape[0]
    if num_rows == 0:
        return torch.empty(0, dtype=torch.int64, device=local_logits.device)
    if not local_logits.is_cuda or local_logits.stride(-1) != 1:
        local_logits = local_logits.contiguous()
    packed = torch.empty((num_rows, 2), dtype=torch.int32, device=local_logits.device)
    _local_argmax_pack_kernel[(num_rows,)](
        local_logits,
        local_logits.stride(0),
        packed,
        shard_info.valid_width,
        shard_info.vocab_start,
        BLOCK=4096,
        num_warps=8,
    )
    return reduce_tp_packed_argmax(
        packed, shard_info.tp_size, use_fp64=False, nan_wins=False
    )


@triton.jit
def _sharded_min_p_mask_kernel(
    logits_ptr,
    logits_stride,
    global_max_ptr,
    expanded_idx_mapping_ptr,
    min_p_ptr,
    valid_width,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + row)
    min_p = tl.load(min_p_ptr + req_state_idx).to(tl.float32)
    if min_p == 0.0:
        return
    threshold = tl.load(global_max_ptr + row) + tl.log(min_p)
    block_idx = tl.program_id(1)
    cols = block_idx * BLOCK + tl.arange(0, BLOCK)
    mask = cols < valid_width
    x = tl.load(logits_ptr + row * logits_stride + cols, mask=mask, other=-float("inf"))
    tl.store(
        logits_ptr + row * logits_stride + cols,
        tl.where(x < threshold, -float("inf"), x),
        mask=mask,
    )


def apply_sharded_min_p(
    local_logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    min_p: torch.Tensor,
    shard_info: VocabShardInfo,
) -> None:
    """Exact vocab-sharded min-p masking in place on `[M, shard_width]`."""
    num_rows = local_logits.shape[0]
    if num_rows == 0:
        return
    if shard_info.valid_width > 0:
        local_max = local_logits[:, : shard_info.valid_width].max(dim=-1).values.float()
    else:
        local_max = torch.full(
            (num_rows,), float("-inf"), dtype=torch.float32, device=local_logits.device
        )
    global_max = all_gather_rank_major(local_max).max(dim=0).values
    if shard_info.valid_width > 0:
        block = 4096
        _sharded_min_p_mask_kernel[
            (num_rows, triton.cdiv(shard_info.valid_width, block))
        ](
            local_logits,
            local_logits.stride(0),
            global_max,
            expanded_idx_mapping,
            min_p,
            shard_info.valid_width,
            BLOCK=block,
            num_warps=8,
        )
