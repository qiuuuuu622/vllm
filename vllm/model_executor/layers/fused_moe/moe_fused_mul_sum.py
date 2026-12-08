# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools

import torch
from torch._subclasses.fake_tensor import FakeTensor

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


@triton.jit
def _load_streaming_tile(ptr, offs_k, kmask, even_k: tl.constexpr):
    if even_k:
        return tl.load(ptr + offs_k, eviction_policy="evict_first")
    return tl.load(
        ptr + offs_k,
        mask=kmask,
        other=0.0,
        eviction_policy="evict_first",
    )


@triton.jit(do_not_specialize=["num_tokens"])
def moe_fused_mul_sum_kernel(
    inputs_ptr,
    topk_weights_ptr,
    outputs_ptr,
    top_ids_ptr,
    expert_map_ptr,
    num_valid_tokens_ptr,
    residual_ptr,
    num_tokens,
    stride_m,
    has_topk_ids: tl.constexpr,
    has_expert_map: tl.constexpr,
    has_num_valid: tl.constexpr,
    has_residual: tl.constexpr,
    top_k: tl.constexpr,
    hidden_size: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Each CTA owns one `(token, hidden_tile)` slice. Flattening the 2D grid
    # with `pid_k` fastest co-schedules tiles of the same token (reusing
    # topk_ids/weights in L1/L2 and keeping DRAM row streams contiguous) while
    # scaling across all SMs for small M and large M alike.
    n_tiles: tl.constexpr = (hidden_size + BLOCK_K - 1) // BLOCK_K
    even_k: tl.constexpr = (hidden_size % BLOCK_K) == 0
    pid = tl.program_id(0)
    pid_m = pid // n_tiles
    pid_k = pid % n_tiles
    pid_m_i64 = pid_m.to(tl.int64)

    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    kmask = offs_k < hidden_size
    out_row = outputs_ptr + pid_m_i64 * hidden_size

    # Output rows past the inputs pad the output to a reduce-scatter's row
    # multiple.
    if pid_m >= num_tokens:
        zeros = tl.zeros((BLOCK_K,), dtype=outputs_ptr.dtype.element_ty)
        if even_k:
            tl.store(out_row + offs_k, zeros)
        else:
            tl.store(out_row + offs_k, zeros, mask=kmask)
        return

    # Bound to the real recv rows [0, num_recv). Under cudagraph decode the grid
    # is the static padded token count, and padding rows past num_recv carry
    # stale ids and stale NaN in `inputs`; returning before any load leaves their
    # output rows untouched instead of summing that garbage.
    if has_num_valid and pid_m >= tl.load(num_valid_tokens_ptr).to(tl.int32):
        return

    w_row = topk_weights_ptr + pid_m_i64 * top_k
    takes = ()
    weights = ()
    if has_topk_ids:
        any_valid = 0
        num_take = 0
        id_row = top_ids_ptr + pid_m_i64 * top_k
        for n in tl.static_range(top_k):
            id_val = tl.load(id_row + n)
            valid = id_val >= 0
            any_valid += valid.to(tl.int32)
            take = valid
            if has_expert_map:
                local_id = tl.load(expert_map_ptr + tl.where(valid, id_val, 0))
                take = valid & (local_id >= 0)
            num_take += take.to(tl.int32)
            takes += (take,)  # type: ignore[assignment]
            weights += (tl.load(w_row + n).to(tl.float32),)  # type: ignore[assignment]
        # All-padding rows early-return untouched (decode contract past
        # num_recv); with a residual they take the residual row.
        if not has_residual and any_valid == 0:
            return
        all_take = num_take == top_k
    else:
        for n in tl.static_range(top_k):
            takes += (True,)  # type: ignore[assignment]
            weights += (tl.load(w_row + n).to(tl.float32),)  # type: ignore[assignment]
        all_take = True  # type: ignore[assignment]

    a_row = inputs_ptr + pid_m_i64 * stride_m
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)

    # Streaming `evict_first` reads keep read-once `inputs`/`residual` from
    # evicting the smaller `outputs` buffer from L2 before downstream consumers.
    if all_take:
        for n in tl.static_range(top_k):
            a = _load_streaming_tile(a_row + n * hidden_size, offs_k, kmask, even_k)
            acc += a.to(tl.float32) * weights[n]
    else:
        for n in tl.static_range(top_k):
            if takes[n]:
                a = _load_streaming_tile(a_row + n * hidden_size, offs_k, kmask, even_k)
                acc += a.to(tl.float32) * weights[n]

    out = acc.to(outputs_ptr.dtype.element_ty)
    if has_residual:
        # The routed sum is rounded first, as a separate add would see it.
        res_row = residual_ptr + pid_m_i64 * hidden_size
        r = _load_streaming_tile(res_row, offs_k, kmask, even_k)
        out = (out.to(tl.float32) + r.to(tl.float32)).to(out.dtype)

    if even_k:
        tl.store(out_row + offs_k, out)
    else:
        tl.store(out_row + offs_k, out, mask=kmask)


@functools.cache
def _heuristic_config(
    hidden_size: int,
    element_size: int,
    device_index: int = 0,
) -> tuple[int, int, int]:
    is_fp32 = element_size > 2
    max_block_k = 256 if is_fp32 else 512
    num_warps = 4 if is_fp32 else 2
    if not is_fp32 and hidden_size >= 1024 and current_platform.is_cuda():
        capability = current_platform.get_device_capability(device_index)
        if capability is not None and capability >= (7, 5):
            max_warps = 8 if capability == (7, 5) else 16
            pow2_factor = hidden_size & -hidden_size
            # For non-power-of-two multiples of 512 (e.g. 5120=5*1024,
            # 7168=7*1024, 6144=3*2048), use the exact power-of-two divisor up
            # to 2048 so every tile is 100% full with unmasked 128-bit accesses.
            if 512 <= pow2_factor < 4096 and hidden_size > pow2_factor:
                block_k = min(pow2_factor, 2048)
                num_warps = max(4, min(max_warps, block_k // 256))
                return block_k, num_warps, 1
            max_block_k = 4096
            num_warps = max_warps
    block_k = max(128, min(triton.next_power_of_2(hidden_size), max_block_k))
    return block_k, num_warps, 1


def moe_fused_mul_sum(
    inputs: torch.Tensor,
    topk_weights: torch.Tensor,
    outputs: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
    num_valid_tokens: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused kernel for MoE (Mixture of Experts) to perform weighted summation
    of expert outputs.

    Args:
        inputs: The output from experts.
            Shape: (num_tokens, top_k, hidden_size).
        topk_weights: The weights assigned to each expert for each token.
            Shape: (num_tokens, top_k).
        outputs: Optional pre-allocated contiguous output tensor. Shape:
            (num_rows, hidden_size) with num_rows >= num_tokens; rows past
            num_tokens are written zero, e.g. to pad a reduce-scatter's input.
        topk_ids: Optional indices of the top-k experts. Shape:
            (num_tokens, top_k). A value of -1 marks a slot the expert GEMM
            skipped; those slots are excluded from the sum. When provided, rows
            with all top ids < 0 (worst-case padding) are skipped and their
            output rows left untouched (with `residual`, they take the residual
            row). Required when `expert_map` is provided.
        expert_map: Optional mapping for Expert Parallelism. A value < 0
            indicates an invalid token/expert pair that will be skipped. Only
            needed when `topk_ids` may contain non-local expert ids; if every
            non-(-1) id is already a local expert, leave it None to skip the
            redundant per-slot lookup.
        num_valid_tokens: Optional device scalar (1-element tensor) holding the
            number of real token rows (num_recv for a decode dispatch). When
            provided, rows past it are left untouched, so the static cudagraph
            grid never sums stale padding rows. Pass the token count, not
            token*top_k.
        residual: Optional contiguous tensor added to each token's sum after
            the sum is rounded to the output dtype, as a separate add of the
            two would. Shape: (num_tokens, hidden_size).

    Returns:
        The fused weighted sum of expert outputs, plus `residual` when given.
        Shape: (num_rows, hidden_size).

    """
    assert inputs.ndim == 3
    assert topk_weights.ndim == 2
    assert inputs.is_contiguous()
    assert topk_weights.is_contiguous()
    assert inputs.dtype in (torch.float32, torch.float16, torch.bfloat16)
    assert topk_weights.dtype in (torch.float32, torch.float16, torch.bfloat16)

    num_tokens, top_k, hidden_size = inputs.shape
    if outputs is None:
        outputs = torch.empty(
            (num_tokens, hidden_size), dtype=inputs.dtype, device=inputs.device
        )

    assert outputs.ndim == 2 and outputs.is_contiguous()
    assert outputs.shape[0] >= num_tokens and outputs.shape[1] == hidden_size
    assert topk_weights.shape == (num_tokens, top_k)
    assert expert_map is None or topk_ids is not None, (
        "topk_ids is required to interpret expert_map"
    )
    if topk_ids is not None:
        assert topk_ids.shape == (num_tokens, top_k)
        assert topk_ids.is_contiguous()
        assert topk_ids.dtype in (torch.int32, torch.int64)
    if residual is not None:
        assert residual.shape == (num_tokens, hidden_size)
        assert residual.is_contiguous() and residual.dtype == outputs.dtype

    if not isinstance(inputs, FakeTensor) and outputs.shape[0] > 0:
        block_k, num_warps, num_stages = _heuristic_config(
            hidden_size,
            inputs.element_size(),
            inputs.device.index or 0,
        )
        n_tiles = (hidden_size + block_k - 1) // block_k
        grid = (outputs.shape[0] * n_tiles,)
        moe_fused_mul_sum_kernel[grid](
            inputs,
            topk_weights,
            outputs,
            topk_ids,
            expert_map,
            num_valid_tokens,
            residual,
            num_tokens,
            top_k * hidden_size,
            topk_ids is not None,
            expert_map is not None,
            num_valid_tokens is not None,
            residual is not None,
            top_k,
            hidden_size,
            block_k,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    return outputs
