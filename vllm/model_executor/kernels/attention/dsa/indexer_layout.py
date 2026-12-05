# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse-indexer quantized cache and logits layouts."""

import torch

from vllm.model_executor.kernels.attention.dsa.indexer_quantization import (
    MXFP4_BLOCK_SIZE,
)
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.platform_utils import num_compute_units


@triton.jit
def _upcast_logits_kernel(src_ptr, dst_ptr, row_ends_ptr, stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    end = tl.load(row_ends_ptr + row)
    src_ptr += row.to(tl.int64) * stride
    dst_ptr += row.to(tl.int64) * stride
    for start in range(tl.program_id(1) * BLOCK, end, tl.num_programs(1) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < end
        vals = tl.load(src_ptr + offs, mask=mask)
        tl.store(dst_ptr + offs, vals.to(tl.float32), mask=mask)


def as_fp32_logits(logits: torch.Tensor, row_ends: torch.Tensor) -> torch.Tensor:
    """Upcast BF16 MQA logits for the FP32 top-k kernels.

    Only columns below `row_ends` (int32, one per row) are converted, the
    span the consumers read; DeepGEMM's aligned row stride is kept, with
    storage for whole rows (gvr_2 reads the logits as [rows, stride]).
    """
    if logits.dtype == torch.float32:
        return logits
    num_rows, width = logits.shape
    assert logits.stride(1) == 1
    out = torch.empty(
        (num_rows, max(logits.stride(0), width)),
        dtype=torch.float32,
        device=logits.device,
    )[:, :width]
    if num_rows == 0 or width == 0:
        return out
    assert row_ends.numel() == num_rows and row_ends.dtype == torch.int32
    # About two 8-warp CTAs per SM.
    block = 1024
    ctas = 2 * num_compute_units(logits.device.index)
    splits = min(triton.cdiv(width, block), max(1, ctas // num_rows))
    _upcast_logits_kernel[(num_rows, splits)](
        logits, out, row_ends.contiguous(), logits.stride(0), BLOCK=block, num_warps=8
    )
    return out


@triton.jit
def _sanitize_ragged_logits_kernel(
    src_ptr,
    dst_ptr,
    row_starts_ptr,
    row_ends_ptr,
    src_stride,
    dst_stride,
    width,
    HAS_ROW_STARTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    row64 = row.to(tl.int64)
    start = tl.load(row_starts_ptr + row).to(tl.int32) if HAS_ROW_STARTS else 0
    start = tl.maximum(start, 0)
    end = tl.minimum(tl.load(row_ends_ptr + row).to(tl.int32), width)
    src_row = src_ptr + row64 * src_stride
    dst_row = dst_ptr + row64 * dst_stride
    base = (start // 4) * 4 if HAS_ROW_STARTS else 0
    step = tl.num_programs(1) * BLOCK
    first = base + tl.program_id(1) * BLOCK
    # IEEE-754 FP32 bit patterns as signed int32:
    #   +inf = 0x7F800000, -inf = -0x00800000, -0.0 = -0x80000000.
    neg_inf = tl.full([BLOCK], -0x00800000, tl.int32)
    neg_zero = tl.full([BLOCK], -0x80000000, tl.int32)
    if start < end:
        for col0 in range(first, end, step):
            offs = col0 + tl.arange(0, BLOCK)
            mask = (offs >= start) & (offs < end) if HAS_ROW_STARTS else offs < end
            offs64 = offs.to(tl.int64)
            bits = tl.load(src_row + offs64, mask=mask, other=0)
            is_nan = (bits & 0x7FFFFFFF) > 0x7F800000
            bits = tl.where(is_nan, neg_inf, bits)
            bits = tl.where(bits == neg_zero, 0, bits)
            tl.store(dst_row + offs64, bits, mask=mask)


def sanitize_ragged_logits(
    logits: torch.Tensor,
    row_starts: torch.Tensor | None,
    row_ends: torch.Tensor,
) -> torch.Tensor:
    """Rank NaNs last (`-inf`) and canonicalize `-0.0` to `+0.0` within each
    row's `[start, end)` span, returning a contiguous tensor.

    Avoids scanning and copying the uninitialized tail columns past `row_ends`
    on wide padded decode buffers (e.g. `[rows, max_local_len]`).
    """
    num_rows, width = logits.shape
    if num_rows == 0 or width == 0:
        return logits.contiguous()
    if (
        HAS_TRITON
        and logits.is_cuda
        and logits.dtype == torch.float32
        and logits.stride(1) == 1
    ):
        out = torch.empty((num_rows, width), dtype=logits.dtype, device=logits.device)
        row_ends_c = row_ends.contiguous()
        has_starts = row_starts is not None
        row_starts_c = row_starts.contiguous() if row_starts is not None else row_ends_c
        block = 1024
        ctas = 2 * num_compute_units(logits.device.index)
        splits = min(triton.cdiv(width, block), max(1, ctas // num_rows))
        _sanitize_ragged_logits_kernel[(num_rows, splits)](
            logits.view(torch.int32),
            out.view(torch.int32),
            row_starts_c,
            row_ends_c,
            logits.stride(0),
            out.stride(0),
            width,
            HAS_ROW_STARTS=has_starts,
            BLOCK=block,
            num_warps=8,
        )
        return out
    return (
        torch.nan_to_num(logits, nan=-torch.inf, posinf=torch.inf, neginf=-torch.inf)
        .add_(0.0)
        .contiguous()
    )


def _gather_workspace_shapes(
    total_seq_lens: int,
    head_dim: int,
    fp8_dtype: torch.dtype,
    use_fp4_cache: bool,
) -> tuple[tuple[tuple[int, int], torch.dtype], tuple[tuple[int, int], torch.dtype]]:
    """Return ((values_shape, values_dtype), (scales_shape, scales_dtype)) for
    the K-gather workspace. FP8 path: (T, head_dim) fp8 + (T, 4) uint8 fp32
    scales. MXFP4 path: (T, head_dim // 2) uint8 packed mxfp4 +
    (T, head_dim // MXFP4_BLOCK_SIZE) uint8 ue8m0 scales."""
    if use_fp4_cache:
        return (
            ((total_seq_lens, head_dim // 2), torch.uint8),
            ((total_seq_lens, head_dim // MXFP4_BLOCK_SIZE), torch.uint8),
        )
    return (
        ((total_seq_lens, head_dim), fp8_dtype),
        ((total_seq_lens, 4), torch.uint8),
    )


def dcp_decode_logits_width(
    max_model_len: int, dcp_world_size: int, cp_kv_cache_interleave_size: int
) -> int:
    """Logits columns a decode row can use on one rank.

    Under DCP each rank scores only the KV it holds, so its decode context
    lengths are local (`get_dcp_local_seq_lens`): at most
    `cdiv(max_model_len, dcp_world_size * interleave) * interleave` tokens.
    """
    if dcp_world_size <= 1:
        return max_model_len
    interleave = cp_kv_cache_interleave_size
    return cdiv(max_model_len, dcp_world_size * interleave) * interleave


def kv_cache_as_quant_view(
    kv_cache: torch.Tensor,
    head_dim: int,
    use_fp4_cache: bool,
) -> torch.Tensor:
    """4D `[num_blocks, block_size, 1, head_width]` view expected by
    DeepGEMM, from the 3D indexer kv-cache allocation."""
    if use_fp4_cache:
        assert kv_cache.ndim == 3 and kv_cache.dtype == torch.uint8
        num_blocks, block_size, _ = kv_cache.shape
        page_bytes = int(kv_cache.stride(0))
        fp4_bytes = head_dim // 2 + head_dim // MXFP4_BLOCK_SIZE
        return torch.as_strided(
            kv_cache,
            size=(num_blocks, block_size, 1, fp4_bytes),
            stride=(page_bytes, fp4_bytes, fp4_bytes, 1),
        )
    return kv_cache.unsqueeze(-2)
