# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Distributed vocab-sharded top-k and fused top-k/top-p dispatcher."""

import torch

from vllm.model_executor.layers.logits_processor import _topk as _local_topk
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.vocab_shard import VocabShardInfo, all_gather_rank_major
from vllm.v1.worker.gpu.sample.vocab_shard_radix import (
    apply_large_topk_radix,
    f32_to_ordered_u32,
    ordered_u32_to_f32,
)
from vllm.v1.worker.gpu.sample.vocab_shard_topp import apply_sharded_top_p

_SMALL_TOPK_MAX = 256


@triton.jit
def _solve_topk_topp_candidates_kernel(
    gathered_ptr,
    rank_stride,
    row_stride,
    cand_stride,
    k_ptr,
    p_ptr,
    out_cutoff_val_ptr,
    out_cutoff_gid_ptr,
    tp_size,
    c,
    org_vocab_size,
    PADDED_N: tl.constexpr,
    HAS_P: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    k_req = tl.load(k_ptr + row)
    p_req = tl.load(p_ptr + row) if HAS_P else 1.0
    if k_req >= org_vocab_size and ((not HAS_P) or p_req >= 1.0):
        tl.store(out_cutoff_val_ptr + row, -float("inf"))
        tl.store(out_cutoff_gid_ptr + row, 0x7FFFFFFF)
        return

    n_cand = tp_size * c
    pos = tl.arange(0, PADDED_N)
    valid = pos < n_cand
    r = pos // c
    j = pos % c
    base = gathered_ptr + r * rank_stride + row * row_stride + j * cand_stride
    raw_val = tl.load(base, mask=valid, other=0)
    gid = tl.load(base + 1, mask=valid, other=0)
    val = raw_val.to(tl.float32, bitcast=True)
    val = tl.where(valid & (val == val), val, -float("inf"))

    ordered = f32_to_ordered_u32(val)
    inv_gid = 0xFFFFFFFF - gid.to(tl.uint32)
    u64 = tl.where(
        valid,
        (ordered.to(tl.uint64) << 32) | inv_gid.to(tl.uint64),
        tl.full([], 0, tl.uint64),
    )
    key = (u64 ^ tl.full([], 0x8000000000000000, tl.uint64)).to(tl.int64, bitcast=True)
    sorted_key = tl.sort(key, descending=True)

    sorted_u64 = sorted_key.to(tl.uint64, bitcast=True) ^ tl.full(
        [], 0x8000000000000000, tl.uint64
    )
    sorted_val = ordered_u32_to_f32((sorted_u64 >> 32).to(tl.uint32))
    sorted_gid = (0xFFFFFFFF - (sorted_u64 & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)

    is_finite = (pos < n_cand) & (sorted_val > -float("inf"))
    num_finite = tl.sum(is_finite.to(tl.int32))
    if num_finite == 0:
        tl.store(out_cutoff_val_ptr + row, -float("inf"))
        tl.store(out_cutoff_gid_ptr + row, 0x7FFFFFFF)
        return

    k_eff = tl.minimum(tl.maximum(k_req, 1), num_finite)
    keep_cnt = k_eff
    if HAS_P and p_req < 1.0 and k_eff > 1:
        in_topk = pos < k_eff
        row_max = tl.max(tl.where(in_topk, sorted_val, -float("inf")))
        exps = tl.where(in_topk, tl.exp(sorted_val - row_max), 0.0)
        probs = exps / tl.sum(exps)
        cum = tl.cumsum(probs)
        prev_cum = cum - probs
        keep_p = in_topk & ((pos == 0) | (prev_cum < p_req))
        keep_cnt = tl.maximum(tl.sum(keep_p.to(tl.int32)), 1)

    last_idx = keep_cnt - 1
    cutoff_val = tl.sum(tl.where(pos == last_idx, sorted_val, 0.0))
    cutoff_gid = tl.sum(tl.where(pos == last_idx, sorted_gid, 0))
    tl.store(out_cutoff_val_ptr + row, cutoff_val)
    tl.store(out_cutoff_gid_ptr + row, cutoff_gid)


@triton.jit
def _apply_cutoff_mask_kernel(
    logits_ptr,
    logits_stride,
    cutoff_val_ptr,
    cutoff_gid_ptr,
    valid_width,
    vocab_start,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cutoff_val = tl.load(cutoff_val_ptr + row)
    if cutoff_val == -float("inf"):
        return
    cutoff_gid = tl.load(cutoff_gid_ptr + row)
    block_idx = tl.program_id(1)
    cols = block_idx * BLOCK + tl.arange(0, BLOCK)
    mask = cols < valid_width
    x = tl.load(logits_ptr + row * logits_stride + cols, mask=mask, other=-float("inf"))
    gid = vocab_start + cols
    keep = (x > cutoff_val) | ((x == cutoff_val) & (gid <= cutoff_gid))
    tl.store(
        logits_ptr + row * logits_stride + cols,
        tl.where(keep, x, -float("inf")),
        mask=mask,
    )


def _apply_small_topk(
    local_logits: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor | None,
    shard_info: VocabShardInfo,
    max_active_k: int,
) -> None:
    num_rows = local_logits.shape[0]
    c = min(max_active_k, shard_info.shard_width)
    vals, local_ids = _local_topk(local_logits, c)
    vals_f32 = vals.to(torch.float32).contiguous()
    global_ids = local_ids.to(torch.int32) + shard_info.vocab_start
    packed = torch.stack([vals_f32.view(torch.int32), global_ids], dim=-1)
    gathered = all_gather_rank_major(packed)

    cutoff_val = torch.empty(num_rows, dtype=torch.float32, device=local_logits.device)
    cutoff_gid = torch.empty(num_rows, dtype=torch.int32, device=local_logits.device)
    padded_n = triton.next_power_of_2(shard_info.tp_size * c)
    _solve_topk_topp_candidates_kernel[(num_rows,)](
        gathered,
        gathered.stride(0),
        gathered.stride(1),
        gathered.stride(2),
        top_k.to(torch.int32).contiguous(),
        top_p.to(torch.float32).contiguous() if top_p is not None else cutoff_val,
        cutoff_val,
        cutoff_gid,
        shard_info.tp_size,
        c,
        shard_info.org_vocab_size,
        PADDED_N=padded_n,
        HAS_P=top_p is not None,
        num_warps=4 if padded_n <= 256 else 8,
    )
    if shard_info.valid_width > 0:
        block = 4096
        _apply_cutoff_mask_kernel[
            (num_rows, triton.cdiv(shard_info.valid_width, block))
        ](
            local_logits,
            local_logits.stride(0),
            cutoff_val,
            cutoff_gid,
            shard_info.valid_width,
            shard_info.vocab_start,
            BLOCK=block,
            num_warps=8,
        )


def apply_sharded_top_k_top_p(
    local_logits: torch.Tensor,
    top_k: torch.Tensor | None,
    top_p: torch.Tensor | None,
    shard_info: VocabShardInfo,
    *,
    max_active_k: int,
    has_topp_only_rows: bool,
) -> None:
    """Apply exact vocab-sharded top-k and/or top-p masking in place."""
    if local_logits.shape[0] == 0 or (top_k is None and top_p is None):
        return
    fuse_top_p = (
        top_k is not None
        and top_p is not None
        and not has_topp_only_rows
        and 0 < max_active_k <= _SMALL_TOPK_MAX
    )
    if top_k is not None and max_active_k > 0:
        if max_active_k <= _SMALL_TOPK_MAX:
            _apply_small_topk(
                local_logits,
                top_k,
                top_p if fuse_top_p else None,
                shard_info,
                max_active_k,
            )
        else:
            apply_large_topk_radix(local_logits, top_k, shard_info)
    if top_p is not None and not fuse_top_p:
        apply_sharded_top_p(local_logits, top_p, shard_info)
