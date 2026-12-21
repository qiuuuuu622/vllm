# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This file contains code adapted from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li


import torch

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.forward_context import in_cudagraph_capture_or_warmup
from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
    _mxfp8_quantize_b12x_128,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

_ATTN_RES_7168_HIDDEN = 7168
_ATTN_RES_7168_K_TILES = _ATTN_RES_7168_HIDDEN // 128  # 56
_ATTN_RES_SM120_MIN_TOKENS = 256
_ATTN_RES_SM120_DECODE_MAX_TOKENS = 256
_ATTN_RES_SM120_DECODE_MAX_BLOCKS = 8
_ATTN_RES_SM120_DECODE_VALID_SPLITS = (1, 14, 28)
_ATTN_RES_SM120_DECODE_WS_GRAM_STRIDE = 160  # 9 Gram rows x 16 + 1 dot row x 16
_ATTN_RES_SM120_DECODE_WS_NONORM_STRIDE = 32  # 1 ss row x 16 + 1 dot row x 16


def select_sm120_decode_splits(
    num_tokens: int,
    num_blocks: int = 0,
    *,
    fused_mxfp8: bool = True,
) -> int | None:
    """Choose wave-quantization-aware column-split factor `S in {1, 14, 28}`
    dividing 56 MXFP8 K-tiles (`7168 / 128`) for SM120 (188 SMs) decode, or
    return `None` to fall back cleanly to stock (or stock + MXFP8 quant).

    100% deterministic from static `(num_tokens, num_blocks, fused_mxfp8)` so
    CUDA Graph warmup, capture, and replay execute the exact same schedule,
    while each Split-D CTA owns `56 // S` disjoint 128-col MXFP8 K-tiles (zero
    cross-CTA `F8_128x4` swizzled scale conflicts):

    Fused AttnRes + MXFP8 (`fused_mxfp8=True`):
      - `B <= 5` (`(5 + 1) * 28 = 168 <= 188`, 1 wave incl. pad CTA): `S=28`.
      - `nb == 0`: `6 <= B <= 64` -> `S=14`; `B > 64` -> `S=1`
        (`_attn_res_7168_kernel`).
      - `nb == 1`: `B >= 6` -> `S=1` (`_attn_res_7168_kernel`).
      - `nb >= 2`: `6 <= B <= 32` -> `S=14`; `B > 32` -> `None` (stock+q).

    Standalone AttnRes (`fused_mxfp8=False`, Split-D only where strictly >1.0x):
      - `nb == 0`: `B <= 5` -> `S=28`; `6 <= B <= 64` -> `S=14`; else `None`.
      - `nb == 1`: `None` (stock `BLOCK_L=1` is faster).
      - `nb >= 2`: `B <= 5` -> `S=28`; `6 <= B <= 13` (`13 * 14 = 182 <= 188`,
        1 wave) -> `S=14`; else `None` (stock `BLOCK_L=4`).
    """
    if num_tokens <= 0:
        return None
    if fused_mxfp8:
        if num_tokens <= 5:
            return 28
        if num_blocks == 0:
            return 14 if num_tokens <= 64 else 1
        if num_blocks == 1:
            return 1
        if num_tokens <= 32:
            return 14
        return None

    if num_blocks == 0:
        if num_tokens <= 5:
            return 28
        if num_tokens <= 64:
            return 14
        return None
    if num_blocks == 1:
        return None
    if num_tokens <= 5:
        return 28
    if num_tokens <= 13:
        return 14
    return None


# Consumed by kimi_k3_triton_warmup.py during kernel_warmup().
def get_attn_res_triton_warmup_profiles(
    max_blocks: int,
) -> tuple[tuple[int, bool, int, bool], ...]:
    """Return the small-batch profiles that bypass the native kernel."""
    profiles = [
        (num_blocks, False, -1, True) for num_blocks in range(2, max_blocks + 1)
    ]
    profiles.extend(
        (block_write_idx, True, block_write_idx, True)
        for block_write_idx in range(2, max_blocks)
    )
    profiles.append((max_blocks, True, -1, False))
    return tuple(profiles)


def _validate_attn_res_shapes(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    num_blocks: int,
    block_write_idx: int,
    delta2: torch.Tensor | None = None,
) -> None:
    """Validate AttnRes tensor layouts before any Triton/CUDA kernel launch.

    Prevents out-of-bounds memory accesses (e.g. Xid 31) if a caller passes a
    transposed ``(num_blocks, num_tokens, hidden_size)`` residual bank instead
    of ``(num_tokens, max_blocks, hidden_size)``.
    """
    assert prefix.ndim == 2 and prefix.stride(-1) == 1, (
        "attn_res expects 2D contiguous-last-dim prefix, "
        f"got shape={tuple(prefix.shape)} strides={tuple(prefix.stride())}"
    )
    num_tokens, hidden_size = prefix.shape
    assert delta is None or (delta.shape == prefix.shape and delta.stride(-1) == 1), (
        f"attn_res delta shape/stride mismatch: prefix={tuple(prefix.shape)}, "
        "delta="
        f"{None if delta is None else (tuple(delta.shape), tuple(delta.stride()))}"
    )
    if delta2 is not None:
        assert (
            delta is not None
            and delta2.shape == prefix.shape
            and delta2.dtype == prefix.dtype
            and delta2.device == prefix.device
            and delta2.stride(-1) == 1
        ), (
            "attn_res delta2 requires non-None delta and matching prefix layout: "
            f"prefix=({tuple(prefix.shape)}, {prefix.dtype}, {prefix.device}), "
            f"delta={'None' if delta is None else tuple(delta.shape)}, "
            f"delta2=({tuple(delta2.shape)}, {delta2.dtype}, {delta2.device}, "
            f"{tuple(delta2.stride())})"
        )
    assert blocks.ndim == 3 and blocks.stride(-1) == 1, (
        "attn_res expects 3D contiguous-last-dim blocks, "
        f"got shape={tuple(blocks.shape)} strides={tuple(blocks.stride())}"
    )
    assert blocks.shape[2] == hidden_size, (
        f"attn_res blocks hidden_size mismatch: expected {hidden_size}, "
        f"got blocks.shape={tuple(blocks.shape)}"
    )
    assert 0 <= num_blocks <= blocks.shape[1], (
        f"attn_res num_blocks={num_blocks} out of range for "
        f"blocks.shape={tuple(blocks.shape)}"
    )
    assert block_write_idx == -1 or 0 <= block_write_idx < blocks.shape[1], (
        f"attn_res block_write_idx={block_write_idx} out of range for "
        f"blocks.shape={tuple(blocks.shape)}"
    )
    if num_blocks > 0 or block_write_idx >= 0:
        assert blocks.shape[0] >= num_tokens, (
            f"attn_res expects blocks layout (num_tokens>={num_tokens}, "
            f"max_blocks, hidden_size={hidden_size}), got {tuple(blocks.shape)}"
        )


def _sm120_eager_eligible(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    num_blocks: int,
    block_write_idx: int,
    delta2: torch.Tensor | None = None,
) -> bool:
    """Positive SM120 prefill eligibility guard (never alters SM100/B300,
    small-batch decode, CUDA graph capture, torch.compile, or batch-invariant)."""
    num_tokens, hidden_size = prefix.shape
    return (
        num_tokens >= _ATTN_RES_SM120_MIN_TOKENS
        and hidden_size % 128 == 0
        and current_platform.is_cuda()
        and current_platform.is_device_capability(120)
        and prefix.dtype == torch.bfloat16
        and (delta is None or delta.dtype == torch.bfloat16)
        and (delta2 is None or (delta is not None and delta2.dtype == torch.bfloat16))
        and blocks.dtype == torch.bfloat16
        and blocks.ndim == 3
        and blocks.shape[2] == hidden_size
        and ((num_blocks == 0 and block_write_idx < 0) or blocks.shape[0] >= num_tokens)
        and 0 <= num_blocks <= blocks.shape[1]
        and not (0 <= block_write_idx < num_blocks)
        and (block_write_idx == -1 or 0 <= block_write_idx < blocks.shape[1])
        and not torch.compiler.is_compiling()
        and not in_cudagraph_capture_or_warmup()
        and not envs.VLLM_BATCH_INVARIANT
    )


def _sm120_decode_fuse_eligible(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    num_blocks: int,
    block_write_idx: int,
    delta2: torch.Tensor | None = None,
) -> bool:
    """Opt-in SM120 CUDA-Graph-safe decode eligibility guard (`H=7168`,
    `1 <= num_tokens <= 256`, `0 <= num_blocks <= 8`).

    Intentionally has NO `is_current_stream_capturing()` or
    `in_cudagraph_capture_or_warmup()` check so eager, CUDA Graph warmup,
    capture, and replay execute the exact same kernel path.
    """
    if delta2 is not None:
        return False
    num_tokens, hidden_size = prefix.shape
    return (
        envs.VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE
        and 0 < num_tokens <= _ATTN_RES_SM120_DECODE_MAX_TOKENS
        and hidden_size == _ATTN_RES_7168_HIDDEN
        and current_platform.is_cuda()
        and current_platform.is_device_capability(120)
        and prefix.dtype == torch.bfloat16
        and (delta is None or delta.dtype == torch.bfloat16)
        and blocks.dtype == torch.bfloat16
        and blocks.ndim == 3
        and blocks.shape[2] == hidden_size
        and ((num_blocks == 0 and block_write_idx < 0) or blocks.shape[0] >= num_tokens)
        and 0 <= num_blocks <= _ATTN_RES_SM120_DECODE_MAX_BLOCKS
        and num_blocks <= blocks.shape[1]
        and not (0 <= block_write_idx < num_blocks)
        and (block_write_idx == -1 or 0 <= block_write_idx < blocks.shape[1])
        and not torch.compiler.is_compiling()
        and not envs.VLLM_BATCH_INVARIANT
    )


def _sm120_sp_ag_mxfp8_eligible(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    num_blocks: int,
    block_write_idx: int,
) -> bool:
    """Opt-in SM120 CUDA-Graph-safe decode eligibility guard for fused packed
    MXFP8 SP all-gather (`H=7168`, `1 <= shard_rows <= 256`, `0 <= nb <= 8`).

    Intentionally has NO CUDA Graph capture/warmup check so eager, warmup,
    capture, and replay execute the exact same kernel schedule.
    """
    num_tokens, hidden_size = prefix.shape
    return (
        envs.VLLM_KIMI_K3_SM120_SP_AG_MXFP8
        and 0 < num_tokens <= _ATTN_RES_SM120_DECODE_MAX_TOKENS
        and hidden_size == _ATTN_RES_7168_HIDDEN
        and current_platform.is_cuda()
        and current_platform.is_device_capability(120)
        and prefix.dtype == torch.bfloat16
        and (delta is None or delta.dtype == torch.bfloat16)
        and blocks.dtype == torch.bfloat16
        and blocks.ndim == 3
        and blocks.shape[2] == hidden_size
        and ((num_blocks == 0 and block_write_idx < 0) or blocks.shape[0] >= num_tokens)
        and 0 <= num_blocks <= _ATTN_RES_SM120_DECODE_MAX_BLOCKS
        and num_blocks <= blocks.shape[1]
        and not (0 <= block_write_idx < num_blocks)
        and (block_write_idx == -1 or 0 <= block_write_idx < blocks.shape[1])
        and not torch.compiler.is_compiling()
        and not envs.VLLM_BATCH_INVARIANT
    )


@triton.jit
def _store_chunk_7168(
    m_chunk,
    out_rstd,
    output_norm_weight_ptr,
    output_ptr,
    codes_ptr,
    scales_ptr,
    linear_scales_ptr,
    row_idx,
    stride_output_m: tl.constexpr,
    m_tile,
    r4,
    r32,
    kt_local,
    k4,
    d,
    CHUNK_IDX: tl.constexpr,
    APPLY_OUTPUT_NORM: tl.constexpr,
    FUSE_MXFP8: tl.constexpr,
    FUSE_HUMMING_SCALES: tl.constexpr = False,
    PACKED_MXFP8: tl.constexpr = False,
    WRITE_BF16_OUT: tl.constexpr = True,
    STRIDE_PACKED_U8: tl.constexpr = 0,
):
    off = CHUNK_IDX * 1024 + d
    if APPLY_OUTPUT_NORM:
        w = tl.load(output_norm_weight_ptr + off).to(tl.float32)
        out_f32 = m_chunk * out_rstd * w
    else:
        out_f32 = m_chunk
    out_bf16 = out_f32.to(output_ptr.dtype.element_ty)
    if WRITE_BF16_OUT:
        tl.store(output_ptr + row_idx * stride_output_m + off, out_bf16)
    if FUSE_MXFP8:
        codes, sf = _mxfp8_quantize_b12x_128(
            tl.reshape(out_bf16.to(tl.float32), [8, 128]), 8
        )
        sf_u8 = sf.to(tl.uint8)
        if PACKED_MXFP8:
            packed_row_base = codes_ptr + row_idx * STRIDE_PACKED_U8
            tl.store(packed_row_base + off, tl.reshape(codes, [1024]))
            tl.store(
                packed_row_base
                + 7168
                + (CHUNK_IDX * 8 + kt_local[:, None]) * 4
                + k4[None, :],
                sf_u8,
            )
        else:
            tl.store(
                codes_ptr + row_idx * 7168 + off,
                tl.reshape(codes, [1024]),
                eviction_policy="evict_first",
            )
            scale_base = (m_tile * 56 + CHUNK_IDX * 8) * 512 + r32 * 16 + r4 * 4
            tl.store(
                scales_ptr + scale_base + kt_local[:, None] * 512 + k4[None, :],
                sf_u8,
            )
            if FUSE_HUMMING_SCALES:
                # Humming dense W4A8 consumes row-major [num_tokens, K // 128]
                # int32 packed UE8M0 scales, whose uint8 view is contiguous
                # [num_tokens, 224].
                tl.store(
                    linear_scales_ptr
                    + row_idx * 224
                    + (CHUNK_IDX * 8 + kt_local[:, None]) * 4
                    + k4[None, :],
                    sf_u8,
                )


@triton.jit(
    do_not_specialize=["num_tokens", "m_pad"],
    do_not_specialize_on_alignment=["num_tokens", "m_pad"],
)
def _attn_res_7168_kernel(
    prefix_ptr,
    delta_ptr,
    delta2_ptr,
    blocks_ptr,
    norm_weight_ptr,
    qk_weight_ptr,
    output_norm_weight_ptr,
    output_ptr,
    codes_ptr,
    scales_ptr,
    linear_scales_ptr,
    num_tokens,
    m_pad,
    stride_prefix_m: tl.constexpr,
    stride_delta_m: tl.constexpr,
    stride_delta2_m: tl.constexpr,
    stride_block_m: tl.constexpr,
    stride_block_r: tl.constexpr,
    stride_output_m: tl.constexpr,
    num_blocks: tl.constexpr,
    block_write_idx: tl.constexpr,
    eps: tl.constexpr,
    output_norm_eps: tl.constexpr,
    HAS_DELTA: tl.constexpr,
    HAS_DELTA2: tl.constexpr,
    WRITE_BLOCK: tl.constexpr,
    APPLY_OUTPUT_NORM: tl.constexpr,
    FUSE_MXFP8: tl.constexpr,
    FUSE_HUMMING_SCALES: tl.constexpr,
    launch_pdl: tl.constexpr,
    PACKED_MXFP8: tl.constexpr = False,
    WRITE_BF16_OUT: tl.constexpr = True,
    STRIDE_PACKED_U8: tl.constexpr = 0,
):
    """Opt-in SM120 H=7168 (7 x 1024, 256 threads) prefix-first AttnRes kernel.

    Scores the in-register updated prefix before streaming residual blocks once
    (`evict_first`), eliminating the `tl.debug_barrier()` prefix HBM reload and
    BLOCK_D=8192 padding. Optionally emits `F8_128x4` swizzled MXFP8 codes and
    UE8M0 scales (or row-packed `[codes | scales]` bytes when `PACKED_MXFP8=True`)
    via `_mxfp8_quantize_b12x_128`.
    """
    row_idx = tl.program_id(0).to(tl.int64)
    d = tl.max_contiguous(tl.arange(0, 1024), 1024)

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    if FUSE_MXFP8 and not PACKED_MXFP8:
        m_tile = row_idx // 128
        r4 = (row_idx % 128) // 32
        r32 = row_idx % 32
        kt_local = tl.arange(0, 8).to(tl.int64)
        k4 = tl.arange(0, 4).to(tl.int64)
        if row_idx >= num_tokens:
            zero_codes = tl.zeros((1024,), dtype=tl.uint8)
            scale_127 = tl.full((8, 4), 127, dtype=tl.uint8)
            is_pad_code = row_idx < m_pad
            for t in tl.static_range(7):
                if is_pad_code:
                    tl.store(
                        codes_ptr + row_idx * 7168 + t * 1024 + d,
                        zero_codes,
                        eviction_policy="evict_first",
                    )
                scale_base = (m_tile * 56 + t * 8) * 512 + r32 * 16 + r4 * 4
                tl.store(
                    scales_ptr + scale_base + kt_local[:, None] * 512 + k4[None, :],
                    scale_127,
                )
            if launch_pdl:
                tl.extra.cuda.gdc_launch_dependents()
            return
    else:
        m_tile = row_idx * 0
        r4 = row_idx * 0
        r32 = row_idx * 0
        kt_local = tl.arange(0, 8).to(tl.int64)
        k4 = tl.arange(0, 4).to(tl.int64)

    p_base = prefix_ptr + row_idx * stride_prefix_m
    p0 = tl.load(p_base + 0 * 1024 + d).to(tl.float32)
    p1 = tl.load(p_base + 1 * 1024 + d).to(tl.float32)
    p2 = tl.load(p_base + 2 * 1024 + d).to(tl.float32)
    p3 = tl.load(p_base + 3 * 1024 + d).to(tl.float32)
    p4 = tl.load(p_base + 4 * 1024 + d).to(tl.float32)
    p5 = tl.load(p_base + 5 * 1024 + d).to(tl.float32)
    p6 = tl.load(p_base + 6 * 1024 + d).to(tl.float32)

    if HAS_DELTA:
        d_base = delta_ptr + row_idx * stride_delta_m
        elem_ty = prefix_ptr.dtype.element_ty
        d0 = tl.load(d_base + 0 * 1024 + d, eviction_policy="evict_first").to(
            tl.float32
        )
        d1 = tl.load(d_base + 1 * 1024 + d, eviction_policy="evict_first").to(
            tl.float32
        )
        d2 = tl.load(d_base + 2 * 1024 + d, eviction_policy="evict_first").to(
            tl.float32
        )
        d3 = tl.load(d_base + 3 * 1024 + d, eviction_policy="evict_first").to(
            tl.float32
        )
        d4 = tl.load(d_base + 4 * 1024 + d, eviction_policy="evict_first").to(
            tl.float32
        )
        d5 = tl.load(d_base + 5 * 1024 + d, eviction_policy="evict_first").to(
            tl.float32
        )
        d6 = tl.load(d_base + 6 * 1024 + d, eviction_policy="evict_first").to(
            tl.float32
        )
        if HAS_DELTA2:
            d2_base = delta2_ptr + row_idx * stride_delta2_m
            d0 = (
                (
                    d0
                    + tl.load(d2_base + 0 * 1024 + d, eviction_policy="evict_first").to(
                        tl.float32
                    )
                )
                .to(elem_ty)
                .to(tl.float32)
            )
            d1 = (
                (
                    d1
                    + tl.load(d2_base + 1 * 1024 + d, eviction_policy="evict_first").to(
                        tl.float32
                    )
                )
                .to(elem_ty)
                .to(tl.float32)
            )
            d2 = (
                (
                    d2
                    + tl.load(d2_base + 2 * 1024 + d, eviction_policy="evict_first").to(
                        tl.float32
                    )
                )
                .to(elem_ty)
                .to(tl.float32)
            )
            d3 = (
                (
                    d3
                    + tl.load(d2_base + 3 * 1024 + d, eviction_policy="evict_first").to(
                        tl.float32
                    )
                )
                .to(elem_ty)
                .to(tl.float32)
            )
            d4 = (
                (
                    d4
                    + tl.load(d2_base + 4 * 1024 + d, eviction_policy="evict_first").to(
                        tl.float32
                    )
                )
                .to(elem_ty)
                .to(tl.float32)
            )
            d5 = (
                (
                    d5
                    + tl.load(d2_base + 5 * 1024 + d, eviction_policy="evict_first").to(
                        tl.float32
                    )
                )
                .to(elem_ty)
                .to(tl.float32)
            )
            d6 = (
                (
                    d6
                    + tl.load(d2_base + 6 * 1024 + d, eviction_policy="evict_first").to(
                        tl.float32
                    )
                )
                .to(elem_ty)
                .to(tl.float32)
            )
        p0 = (p0 + d0).to(elem_ty).to(tl.float32)
        p1 = (p1 + d1).to(elem_ty).to(tl.float32)
        p2 = (p2 + d2).to(elem_ty).to(tl.float32)
        p3 = (p3 + d3).to(elem_ty).to(tl.float32)
        p4 = (p4 + d4).to(elem_ty).to(tl.float32)
        p5 = (p5 + d5).to(elem_ty).to(tl.float32)
        p6 = (p6 + d6).to(elem_ty).to(tl.float32)
        tl.store(p_base + 0 * 1024 + d, p0)
        tl.store(p_base + 1 * 1024 + d, p1)
        tl.store(p_base + 2 * 1024 + d, p2)
        tl.store(p_base + 3 * 1024 + d, p3)
        tl.store(p_base + 4 * 1024 + d, p4)
        tl.store(p_base + 5 * 1024 + d, p5)
        tl.store(p_base + 6 * 1024 + d, p6)

    if WRITE_BLOCK:
        w_base = (
            blocks_ptr + row_idx * stride_block_m + block_write_idx * stride_block_r
        )
        tl.store(w_base + 0 * 1024 + d, p0)
        tl.store(w_base + 1 * 1024 + d, p1)
        tl.store(w_base + 2 * 1024 + d, p2)
        tl.store(w_base + 3 * 1024 + d, p3)
        tl.store(w_base + 4 * 1024 + d, p4)
        tl.store(w_base + 5 * 1024 + d, p5)
        tl.store(w_base + 6 * 1024 + d, p6)

    m0, m1, m2, m3, m4, m5, m6 = p0, p1, p2, p3, p4, p5, p6

    if num_blocks > 0:
        q0 = tl.load(norm_weight_ptr + 0 * 1024 + d).to(tl.float32) * tl.load(
            qk_weight_ptr + 0 * 1024 + d
        ).to(tl.float32)
        q1 = tl.load(norm_weight_ptr + 1 * 1024 + d).to(tl.float32) * tl.load(
            qk_weight_ptr + 1 * 1024 + d
        ).to(tl.float32)
        q2 = tl.load(norm_weight_ptr + 2 * 1024 + d).to(tl.float32) * tl.load(
            qk_weight_ptr + 2 * 1024 + d
        ).to(tl.float32)
        q3 = tl.load(norm_weight_ptr + 3 * 1024 + d).to(tl.float32) * tl.load(
            qk_weight_ptr + 3 * 1024 + d
        ).to(tl.float32)
        q4 = tl.load(norm_weight_ptr + 4 * 1024 + d).to(tl.float32) * tl.load(
            qk_weight_ptr + 4 * 1024 + d
        ).to(tl.float32)
        q5 = tl.load(norm_weight_ptr + 5 * 1024 + d).to(tl.float32) * tl.load(
            qk_weight_ptr + 5 * 1024 + d
        ).to(tl.float32)
        q6 = tl.load(norm_weight_ptr + 6 * 1024 + d).to(tl.float32) * tl.load(
            qk_weight_ptr + 6 * 1024 + d
        ).to(tl.float32)

        sq_p = m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3 + m4 * m4 + m5 * m5 + m6 * m6
        dot_p = m0 * q0 + m1 * q1 + m2 * q2 + m3 * q3 + m4 * q4 + m5 * q5 + m6 * q6
        max_logit = tl.sum(dot_p, axis=0) * tl.rsqrt(
            tl.sum(sq_p, axis=0) * (1.0 / 7168.0) + eps
        )
        denominator = tl.full((), 1.0, tl.float32)

        blk_row_base = blocks_ptr + row_idx * stride_block_m
        for s in range(num_blocks):
            b_base = blk_row_base + s * stride_block_r
            v0 = tl.load(b_base + 0 * 1024 + d, eviction_policy="evict_first").to(
                tl.float32
            )
            v1 = tl.load(b_base + 1 * 1024 + d, eviction_policy="evict_first").to(
                tl.float32
            )
            v2 = tl.load(b_base + 2 * 1024 + d, eviction_policy="evict_first").to(
                tl.float32
            )
            v3 = tl.load(b_base + 3 * 1024 + d, eviction_policy="evict_first").to(
                tl.float32
            )
            v4 = tl.load(b_base + 4 * 1024 + d, eviction_policy="evict_first").to(
                tl.float32
            )
            v5 = tl.load(b_base + 5 * 1024 + d, eviction_policy="evict_first").to(
                tl.float32
            )
            v6 = tl.load(b_base + 6 * 1024 + d, eviction_policy="evict_first").to(
                tl.float32
            )
            sq_s = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3 + v4 * v4 + v5 * v5 + v6 * v6
            dot_s = v0 * q0 + v1 * q1 + v2 * q2 + v3 * q3 + v4 * q4 + v5 * q5 + v6 * q6
            logit_s = tl.sum(dot_s, axis=0) * tl.rsqrt(
                tl.sum(sq_s, axis=0) * (1.0 / 7168.0) + eps
            )

            new_max = tl.maximum(max_logit, logit_s)
            old_scale = tl.exp(max_logit - new_max)
            s_scale = tl.exp(logit_s - new_max)
            denominator = denominator * old_scale + s_scale
            m0 = m0 * old_scale + s_scale * v0
            m1 = m1 * old_scale + s_scale * v1
            m2 = m2 * old_scale + s_scale * v2
            m3 = m3 * old_scale + s_scale * v3
            m4 = m4 * old_scale + s_scale * v4
            m5 = m5 * old_scale + s_scale * v5
            m6 = m6 * old_scale + s_scale * v6
            max_logit = new_max

        inv_denom = 1.0 / denominator
        m0 *= inv_denom
        m1 *= inv_denom
        m2 *= inv_denom
        m3 *= inv_denom
        m4 *= inv_denom
        m5 *= inv_denom
        m6 *= inv_denom

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()

    if APPLY_OUTPUT_NORM:
        out_sq = m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3 + m4 * m4 + m5 * m5 + m6 * m6
        out_rstd = tl.rsqrt(tl.sum(out_sq, axis=0) * (1.0 / 7168.0) + output_norm_eps)
    else:
        out_rstd = tl.full((), 1.0, tl.float32)

    _store_chunk_7168(
        m0,
        out_rstd,
        output_norm_weight_ptr,
        output_ptr,
        codes_ptr,
        scales_ptr,
        linear_scales_ptr,
        row_idx,
        stride_output_m,
        m_tile,
        r4,
        r32,
        kt_local,
        k4,
        d,
        0,
        APPLY_OUTPUT_NORM,
        FUSE_MXFP8,
        FUSE_HUMMING_SCALES,
        PACKED_MXFP8,
        WRITE_BF16_OUT,
        STRIDE_PACKED_U8,
    )  # noqa: E501
    _store_chunk_7168(
        m1,
        out_rstd,
        output_norm_weight_ptr,
        output_ptr,
        codes_ptr,
        scales_ptr,
        linear_scales_ptr,
        row_idx,
        stride_output_m,
        m_tile,
        r4,
        r32,
        kt_local,
        k4,
        d,
        1,
        APPLY_OUTPUT_NORM,
        FUSE_MXFP8,
        FUSE_HUMMING_SCALES,
        PACKED_MXFP8,
        WRITE_BF16_OUT,
        STRIDE_PACKED_U8,
    )  # noqa: E501
    _store_chunk_7168(
        m2,
        out_rstd,
        output_norm_weight_ptr,
        output_ptr,
        codes_ptr,
        scales_ptr,
        linear_scales_ptr,
        row_idx,
        stride_output_m,
        m_tile,
        r4,
        r32,
        kt_local,
        k4,
        d,
        2,
        APPLY_OUTPUT_NORM,
        FUSE_MXFP8,
        FUSE_HUMMING_SCALES,
        PACKED_MXFP8,
        WRITE_BF16_OUT,
        STRIDE_PACKED_U8,
    )  # noqa: E501
    _store_chunk_7168(
        m3,
        out_rstd,
        output_norm_weight_ptr,
        output_ptr,
        codes_ptr,
        scales_ptr,
        linear_scales_ptr,
        row_idx,
        stride_output_m,
        m_tile,
        r4,
        r32,
        kt_local,
        k4,
        d,
        3,
        APPLY_OUTPUT_NORM,
        FUSE_MXFP8,
        FUSE_HUMMING_SCALES,
        PACKED_MXFP8,
        WRITE_BF16_OUT,
        STRIDE_PACKED_U8,
    )  # noqa: E501
    _store_chunk_7168(
        m4,
        out_rstd,
        output_norm_weight_ptr,
        output_ptr,
        codes_ptr,
        scales_ptr,
        linear_scales_ptr,
        row_idx,
        stride_output_m,
        m_tile,
        r4,
        r32,
        kt_local,
        k4,
        d,
        4,
        APPLY_OUTPUT_NORM,
        FUSE_MXFP8,
        FUSE_HUMMING_SCALES,
        PACKED_MXFP8,
        WRITE_BF16_OUT,
        STRIDE_PACKED_U8,
    )  # noqa: E501
    _store_chunk_7168(
        m5,
        out_rstd,
        output_norm_weight_ptr,
        output_ptr,
        codes_ptr,
        scales_ptr,
        linear_scales_ptr,
        row_idx,
        stride_output_m,
        m_tile,
        r4,
        r32,
        kt_local,
        k4,
        d,
        5,
        APPLY_OUTPUT_NORM,
        FUSE_MXFP8,
        FUSE_HUMMING_SCALES,
        PACKED_MXFP8,
        WRITE_BF16_OUT,
        STRIDE_PACKED_U8,
    )  # noqa: E501
    _store_chunk_7168(
        m6,
        out_rstd,
        output_norm_weight_ptr,
        output_ptr,
        codes_ptr,
        scales_ptr,
        linear_scales_ptr,
        row_idx,
        stride_output_m,
        m_tile,
        r4,
        r32,
        kt_local,
        k4,
        d,
        6,
        APPLY_OUTPUT_NORM,
        FUSE_MXFP8,
        FUSE_HUMMING_SCALES,
        PACKED_MXFP8,
        WRITE_BF16_OUT,
        STRIDE_PACKED_U8,
    )  # noqa: E501


@triton.jit(do_not_specialize=["num_blocks", "block_write_idx"])
def _attn_res_7168_split_pass1_kernel(
    prefix_ptr,
    delta_ptr,
    blocks_ptr,
    norm_weight_ptr,
    qk_weight_ptr,
    ws_ptr,
    num_blocks,
    block_write_idx,
    stride_prefix_m: tl.constexpr,
    stride_delta_m: tl.constexpr,
    stride_block_m: tl.constexpr,
    stride_block_r: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    D_SPLIT: tl.constexpr,
    HAS_BLOCKS: tl.constexpr,
    HAS_DELTA: tl.constexpr,
    WRITE_BLOCK: tl.constexpr,
    APPLY_OUTPUT_NORM: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    """Pass 1 of SM120 Split-D AttnRes (H=7168, NUM_SPLITS in {14, 28}).

    Updates `prefix` (if HAS_DELTA) and writes `blocks[block_write_idx]` (if
    WRITE_BLOCK) across `D_SPLIT` columns, then accumulates partial dot
    products (`dot_vec`) and either the BF16-exact FP32 Gram matrix
    (`APPLY_OUTPUT_NORM=True`, via Tensor Core `tl.dot`) or diagonal sum-of-
    squares (`APPLY_OUTPUT_NORM=False`) into `ws` for Pass 2, reducing across
    columns only once after the K-loop.
    """
    row_idx = tl.program_id(0).to(tl.int64)
    split_idx = tl.program_id(1).to(tl.int64)
    split_col_base = split_idx * D_SPLIT
    K_STEP: tl.constexpr = 256
    d_step = tl.max_contiguous(tl.arange(0, K_STEP), K_STEP)

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    if HAS_BLOCKS:
        s_idx = tl.arange(0, 16)
        s_idx_i64 = s_idx.to(tl.int64)
        block_mask = s_idx < num_blocks
        is_prefix_row = s_idx == num_blocks
        num_sources = num_blocks + 1
        dot_vec = tl.zeros((16, K_STEP), dtype=tl.float32)
        if APPLY_OUTPUT_NORM:
            gram_acc = tl.zeros((16, 16), dtype=tl.float32)
        else:
            ss_vec = tl.zeros((16, K_STEP), dtype=tl.float32)
    else:
        ss0_vec = tl.zeros((K_STEP,), dtype=tl.float32)

    p_row_base = prefix_ptr + row_idx * stride_prefix_m
    if HAS_DELTA:
        d_row_base = delta_ptr + row_idx * stride_delta_m
    if WRITE_BLOCK:
        w_row_base = (
            blocks_ptr
            + row_idx * stride_block_m
            + tl.cast(block_write_idx, tl.int64) * stride_block_r
        )
    if HAS_BLOCKS:
        b_row_base = blocks_ptr + row_idx * stride_block_m

    for k_off in tl.static_range(0, D_SPLIT, K_STEP):
        col = split_col_base + k_off + d_step
        p_raw = tl.load(p_row_base + col)
        if HAS_DELTA:
            delta_val = tl.load(
                d_row_base + col,
                eviction_policy="evict_first",
            )
            p_bf16 = (p_raw.to(tl.float32) + delta_val.to(tl.float32)).to(
                prefix_ptr.dtype.element_ty
            )
            tl.store(p_row_base + col, p_bf16)
        else:
            p_bf16 = p_raw

        if WRITE_BLOCK:
            tl.store(w_row_base + col, p_bf16)

        if HAS_BLOCKS:
            q = tl.load(norm_weight_ptr + col).to(tl.float32) * tl.load(
                qk_weight_ptr + col
            ).to(tl.float32)
            b_ptrs = b_row_base + s_idx_i64[:, None] * stride_block_r + col[None, :]
            v_blocks = tl.load(b_ptrs, mask=block_mask[:, None], other=0.0).to(
                tl.bfloat16
            )
            v_all = tl.where(
                is_prefix_row[:, None], p_bf16.to(tl.bfloat16)[None, :], v_blocks
            )
            v_all_f32 = v_all.to(tl.float32)
            dot_vec += v_all_f32 * q[None, :]
            if APPLY_OUTPUT_NORM:
                gram_acc = tl.dot(
                    v_all, tl.trans(v_all), acc=gram_acc, out_dtype=tl.float32
                )
            else:
                ss_vec += v_all_f32 * v_all_f32
        elif APPLY_OUTPUT_NORM:
            p_f32 = p_bf16.to(tl.float32)
            ss0_vec += p_f32 * p_f32

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()

    if HAS_BLOCKS:
        dot_acc = tl.sum(dot_vec, axis=1)
        if APPLY_OUTPUT_NORM:
            ws_base = (row_idx * NUM_SPLITS + split_idx) * 160
            rc_mask = (s_idx[:, None] < num_sources) & (s_idx[None, :] < num_sources)
            tl.store(
                ws_ptr + ws_base + s_idx[:, None] * 16 + s_idx[None, :],
                gram_acc,
                mask=rc_mask,
            )
            tl.store(
                ws_ptr + ws_base + 9 * 16 + s_idx,
                dot_acc,
                mask=s_idx < num_sources,
            )
        else:
            ss_acc = tl.sum(ss_vec, axis=1)
            ws_base = (row_idx * NUM_SPLITS + split_idx) * 32
            tl.store(
                ws_ptr + ws_base + s_idx,
                ss_acc,
                mask=s_idx < num_sources,
            )
            tl.store(
                ws_ptr + ws_base + 16 + s_idx,
                dot_acc,
                mask=s_idx < num_sources,
            )
    elif APPLY_OUTPUT_NORM:
        ss0_acc = tl.sum(ss0_vec, axis=0)
        tl.store(ws_ptr + row_idx * NUM_SPLITS + split_idx, ss0_acc)


@triton.jit(do_not_specialize=["num_tokens", "m_pad", "num_blocks"])
def _attn_res_7168_split_pass2_kernel(
    prefix_ptr,
    blocks_ptr,
    output_norm_weight_ptr,
    ws_ptr,
    output_ptr,
    codes_ptr,
    scales_ptr,
    linear_scales_ptr,
    num_tokens,
    m_pad,
    num_blocks,
    stride_prefix_m: tl.constexpr,
    stride_block_m: tl.constexpr,
    stride_block_r: tl.constexpr,
    stride_output_m: tl.constexpr,
    eps: tl.constexpr,
    output_norm_eps: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    S_PAD: tl.constexpr,
    D_SPLIT: tl.constexpr,
    HAS_BLOCKS: tl.constexpr,
    APPLY_OUTPUT_NORM: tl.constexpr,
    FUSE_MXFP8: tl.constexpr,
    FUSE_HUMMING_SCALES: tl.constexpr,
    launch_pdl: tl.constexpr,
    PACKED_MXFP8: tl.constexpr = False,
    WRITE_BF16_OUT: tl.constexpr = True,
    STRIDE_PACKED_U8: tl.constexpr = 0,
):
    """Pass 2 of SM120 Split-D AttnRes (H=7168, NUM_SPLITS in {14, 28}).

    Reduces the tiny FP32 workspace across `NUM_SPLITS` to recover exact
    softmax weights and exact `output_rstd = rsqrt(w^T G w / 7168 + eps)`,
    mixes L2-hot residual blocks + prefix once, stores BF16 `output`, and
    optionally emits disjoint `F8_128x4` swizzled MXFP8 codes/scales (plus
    optional Humming row-major packed int32 scales) or row-packed
    `[codes | scales]` bytes (`PACKED_MXFP8=True`) for SP all-gather.

    When `FUSE_MXFP8=True`, `PACKED_MXFP8=False`, and `m_tiles * 128 > num_tokens`,
    a single extra padding CTA per split (`pid_m == num_tokens`) fills all
    trailing scale rows in `[num_tokens, m_tiles * 128)` with UE8M0 unity
    (`127`) and zeroes any `[num_tokens, m_pad)` padding codes.
    """
    pid_m = tl.program_id(0).to(tl.int64)
    split_idx = tl.program_id(1).to(tl.int64)
    split_col_base = split_idx * D_SPLIT
    K_STEP: tl.constexpr = 256
    K_TILES_PER_SPLIT: tl.constexpr = D_SPLIT // 128
    d_step = tl.max_contiguous(tl.arange(0, K_STEP), K_STEP)

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    if FUSE_MXFP8 and not PACKED_MXFP8:  # noqa: SIM102
        if pid_m >= num_tokens:
            m_tile_last = (tl.cast(m_pad, tl.int64) - 1) // 128
            base_row = m_tile_last * 128
            local_r = tl.arange(0, 128).to(tl.int64)
            pad_scale_mask = (base_row + local_r) >= num_tokens
            r4_p = local_r // 32
            r32_p = local_r % 32
            k4 = tl.arange(0, 4).to(tl.int64)
            scale_127 = tl.full((128, 4), 127, dtype=tl.uint8)
            for kt_i in tl.static_range(K_TILES_PER_SPLIT):
                kt_abs = split_idx * K_TILES_PER_SPLIT + kt_i
                offs = (
                    (m_tile_last * 56 + kt_abs) * 512
                    + r32_p[:, None] * 16
                    + r4_p[:, None] * 4
                    + k4[None, :]
                )
                tl.store(
                    scales_ptr + offs,
                    scale_127,
                    mask=pad_scale_mask[:, None],
                )
            if m_pad > num_tokens:
                zero_codes = tl.zeros((K_STEP,), dtype=tl.uint8)
                for pad_r in range(num_tokens, m_pad):
                    pad_r_i64 = tl.cast(pad_r, tl.int64)
                    for k_off in tl.static_range(0, D_SPLIT, K_STEP):
                        col = split_col_base + k_off + d_step
                        tl.store(
                            codes_ptr + pad_r_i64 * 7168 + col,
                            zero_codes,
                            eviction_policy="evict_first",
                        )
            if launch_pdl:
                tl.extra.cuda.gdc_launch_dependents()
            return

    row_idx = pid_m
    if HAS_BLOCKS:
        s_idx = tl.arange(0, 16)
        num_sources = num_blocks + 1
        src_mask = s_idx < num_sources
        if APPLY_OUTPUT_NORM:
            g_acc = tl.zeros((16, 16), dtype=tl.float32)
            dot_acc = tl.zeros((16,), dtype=tl.float32)
            rc_mask = src_mask[:, None] & src_mask[None, :]
            ws_row_base = row_idx * (NUM_SPLITS * 160)
            for sp in range(NUM_SPLITS):
                sp_base = ws_row_base + sp * 160
                g_acc += tl.load(
                    ws_ptr + sp_base + s_idx[:, None] * 16 + s_idx[None, :],
                    mask=rc_mask,
                    other=0.0,
                )
                dot_acc += tl.load(
                    ws_ptr + sp_base + 9 * 16 + s_idx,
                    mask=src_mask,
                    other=0.0,
                )
            ss_acc = tl.sum(
                tl.where(s_idx[:, None] == s_idx[None, :], g_acc, 0.0), axis=1
            )
        else:
            ss_acc = tl.zeros((16,), dtype=tl.float32)
            dot_acc = tl.zeros((16,), dtype=tl.float32)
            ws_row_base = row_idx * (NUM_SPLITS * 32)
            for sp in range(NUM_SPLITS):
                sp_base = ws_row_base + sp * 32
                ss_acc += tl.load(
                    ws_ptr + sp_base + s_idx,
                    mask=src_mask,
                    other=0.0,
                )
                dot_acc += tl.load(
                    ws_ptr + sp_base + 16 + s_idx,
                    mask=src_mask,
                    other=0.0,
                )

        rstd = tl.rsqrt(ss_acc * (1.0 / 7168.0) + eps)
        logits = tl.where(src_mask, dot_acc * rstd, -float("inf"))
        max_logit = tl.max(logits, axis=0)
        exp_l = tl.where(
            src_mask,
            tl.exp(tl.where(src_mask, logits - max_logit, 0.0)),
            0.0,
        )
        w = exp_l / tl.sum(exp_l, axis=0)

        if APPLY_OUTPUT_NORM:
            mixed_sq = tl.maximum(
                tl.sum(tl.sum(g_acc * (w[:, None] * w[None, :]), axis=1), axis=0),
                0.0,
            )
            out_rstd = tl.rsqrt(mixed_sq * (1.0 / 7168.0) + output_norm_eps)
        else:
            out_rstd = tl.full((), 1.0, tl.float32)

        w_lo, _ = tl.split(tl.trans(tl.reshape(w, [2, 8])))
        b8 = tl.arange(0, 8)
        b8_i64 = b8.to(tl.int64)
        b8_mask = b8 < num_blocks
        w_blocks = tl.where(b8_mask, w_lo, 0.0)
        w_prefix = tl.sum(tl.where(s_idx == num_blocks, w, 0.0), axis=0)
    else:
        if APPLY_OUTPUT_NORM:
            sp_offs = tl.arange(0, S_PAD)
            ss0_total = tl.sum(
                tl.load(
                    ws_ptr + row_idx * NUM_SPLITS + sp_offs,
                    mask=sp_offs < NUM_SPLITS,
                    other=0.0,
                ),
                axis=0,
            )
            out_rstd = tl.rsqrt(ss0_total * (1.0 / 7168.0) + output_norm_eps)
        else:
            out_rstd = tl.full((), 1.0, tl.float32)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()

    if FUSE_MXFP8:
        if not PACKED_MXFP8:
            m_tile = row_idx // 128
            r4 = (row_idx % 128) // 32
            r32 = row_idx % 32
        kt_local = tl.arange(0, 2).to(tl.int64)
        k4 = tl.arange(0, 4).to(tl.int64)

    p_row_base = prefix_ptr + row_idx * stride_prefix_m
    if WRITE_BF16_OUT:
        out_row_base = output_ptr + row_idx * stride_output_m
    if HAS_BLOCKS:
        b_row_base = blocks_ptr + row_idx * stride_block_m

    for k_off in tl.static_range(0, D_SPLIT, K_STEP):
        col = split_col_base + k_off + d_step
        p_val = tl.load(p_row_base + col).to(tl.float32)
        if HAS_BLOCKS:
            v_blocks = tl.load(
                b_row_base + b8_i64[:, None] * stride_block_r + col[None, :],
                mask=b8_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            mixed = tl.sum(w_blocks[:, None] * v_blocks, axis=0) + w_prefix * p_val
        else:
            mixed = p_val

        if APPLY_OUTPUT_NORM:
            w_out = tl.load(output_norm_weight_ptr + col).to(tl.float32)
            out_f32 = mixed * out_rstd * w_out
        else:
            out_f32 = mixed

        out_bf16 = out_f32.to(prefix_ptr.dtype.element_ty)
        if WRITE_BF16_OUT:
            tl.store(out_row_base + col, out_bf16)

        if FUSE_MXFP8:
            codes, sf = _mxfp8_quantize_b12x_128(
                tl.reshape(out_bf16.to(tl.float32), [2, 128]), 2
            )
            sf_u8 = sf.to(tl.uint8)
            kt_base = split_idx * K_TILES_PER_SPLIT + (k_off // 128)
            if PACKED_MXFP8:
                packed_row_base = codes_ptr + row_idx * STRIDE_PACKED_U8
                tl.store(packed_row_base + col, tl.reshape(codes, [K_STEP]))
                tl.store(
                    packed_row_base
                    + 7168
                    + (kt_base + kt_local[:, None]) * 4
                    + k4[None, :],
                    sf_u8,
                )
            else:
                tl.store(
                    codes_ptr + row_idx * 7168 + col,
                    tl.reshape(codes, [K_STEP]),
                    eviction_policy="evict_first",
                )
                scale_base = (m_tile * 56 + kt_base) * 512 + r32 * 16 + r4 * 4
                tl.store(
                    scales_ptr + scale_base + kt_local[:, None] * 512 + k4[None, :],
                    sf_u8,
                )
                if FUSE_HUMMING_SCALES:
                    tl.store(
                        linear_scales_ptr
                        + row_idx * 224
                        + (kt_base + kt_local[:, None]) * 4
                        + k4[None, :],
                        sf_u8,
                    )


def _launch_sm120_decode_attn_res(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    output: torch.Tensor,
    *,
    num_blocks: int,
    block_write_idx: int,
    eps: float,
    output_norm_eps: float,
    fuse_mxfp8: bool = False,
    emit_humming_scales: bool = False,
    codes_u8: torch.Tensor | None = None,
    scales_u8: torch.Tensor | None = None,
    linear_scales_u8: torch.Tensor | None = None,
    m_pad: int | None = None,
    num_splits: int | None = None,
    packed_mxfp8: bool = False,
    write_bf16_out: bool = True,
    packed_row_stride_u8: int = 0,
) -> None:
    """Launch SM120 CUDA-Graph-safe H=7168 decode AttnRes (`S in {1, 14, 28}`)."""
    num_tokens = prefix.shape[0]
    eff_m_pad = num_tokens if m_pad is None else m_pad
    m_tiles = (eff_m_pad + 127) // 128 if eff_m_pad > 0 else 0
    splits = (
        select_sm120_decode_splits(num_tokens, num_blocks, fused_mxfp8=fuse_mxfp8)
        if num_splits is None
        else num_splits
    )
    assert splits in _ATTN_RES_SM120_DECODE_VALID_SPLITS, (
        f"SM120 decode AttnRes num_splits={splits} must be in "
        f"{_ATTN_RES_SM120_DECODE_VALID_SPLITS}"
    )
    launch_pdl = current_platform.is_arch_support_pdl()
    apply_output_norm = output_norm_weight is not None
    packed_kwargs: dict[str, object] = (
        {
            "PACKED_MXFP8": True,
            "WRITE_BF16_OUT": write_bf16_out,
            "STRIDE_PACKED_U8": packed_row_stride_u8,
        }
        if packed_mxfp8
        else {}
    )
    output_stride = output.stride(0) if write_bf16_out else 0

    if splits == 1:
        grid_m = m_tiles * 128 if (fuse_mxfp8 and not packed_mxfp8) else num_tokens
        if grid_m == 0:
            return
        _attn_res_7168_kernel[(grid_m,)](
            prefix,
            delta,
            None,
            blocks,
            norm_weight,
            qk_weight,
            output_norm_weight,
            output,
            codes_u8,
            scales_u8,
            linear_scales_u8,
            num_tokens,
            eff_m_pad,
            prefix.stride(0),
            0 if delta is None else delta.stride(0),
            0,
            blocks.stride(0),
            blocks.stride(1),
            output_stride,
            num_blocks,
            block_write_idx,
            eps,
            output_norm_eps,
            HAS_DELTA=delta is not None,
            HAS_DELTA2=False,
            WRITE_BLOCK=block_write_idx >= 0,
            APPLY_OUTPUT_NORM=apply_output_norm,
            FUSE_MXFP8=fuse_mxfp8,
            FUSE_HUMMING_SCALES=emit_humming_scales,
            launch_pdl=launch_pdl,
            num_warps=8,
            num_stages=1,
            **packed_kwargs,
        )
        return

    d_split = _ATTN_RES_7168_HIDDEN // splits
    s_pad = triton.next_power_of_2(splits)
    stages = 1 if d_split == 256 else 2
    if num_blocks > 0:
        ws_stride = (
            _ATTN_RES_SM120_DECODE_WS_GRAM_STRIDE
            if apply_output_norm
            else _ATTN_RES_SM120_DECODE_WS_NONORM_STRIDE
        )
        ws_elems = num_tokens * splits * ws_stride
    elif apply_output_norm:
        ws_elems = num_tokens * splits
    else:
        ws_elems = 1
    ws = torch.empty((ws_elems,), dtype=torch.float32, device=prefix.device)

    _attn_res_7168_split_pass1_kernel[(num_tokens, splits)](
        prefix,
        delta,
        blocks,
        norm_weight,
        qk_weight,
        ws,
        num_blocks,
        block_write_idx,
        prefix.stride(0),
        0 if delta is None else delta.stride(0),
        blocks.stride(0),
        blocks.stride(1),
        NUM_SPLITS=splits,
        D_SPLIT=d_split,
        HAS_BLOCKS=num_blocks > 0,
        HAS_DELTA=delta is not None,
        WRITE_BLOCK=block_write_idx >= 0,
        APPLY_OUTPUT_NORM=apply_output_norm,
        launch_pdl=launch_pdl,
        num_warps=4,
        num_stages=stages,
    )
    has_pad_cta = fuse_mxfp8 and (not packed_mxfp8) and (m_tiles * 128 > num_tokens)
    grid_m = num_tokens + (1 if has_pad_cta else 0)
    _attn_res_7168_split_pass2_kernel[(grid_m, splits)](
        prefix,
        blocks,
        output_norm_weight,
        ws,
        output,
        codes_u8,
        scales_u8,
        linear_scales_u8,
        num_tokens,
        eff_m_pad,
        num_blocks,
        prefix.stride(0),
        blocks.stride(0),
        blocks.stride(1),
        output_stride,
        eps,
        output_norm_eps,
        NUM_SPLITS=splits,
        S_PAD=s_pad,
        D_SPLIT=d_split,
        HAS_BLOCKS=num_blocks > 0,
        APPLY_OUTPUT_NORM=apply_output_norm,
        FUSE_MXFP8=fuse_mxfp8,
        FUSE_HUMMING_SCALES=emit_humming_scales,
        launch_pdl=launch_pdl,
        num_warps=4,
        num_stages=stages,
        **packed_kwargs,
    )


@triton.jit(
    do_not_specialize=["num_tokens", "m_pad"],
    do_not_specialize_on_alignment=["num_tokens", "m_pad"],
)
def _attn_res_kernel(
    prefix_ptr,
    delta_ptr,
    delta2_ptr,
    blocks_ptr,
    norm_weight_ptr,
    qk_weight_ptr,
    output_norm_weight_ptr,
    output_ptr,
    codes_ptr,
    scales_ptr,
    linear_scales_ptr,
    num_tokens,
    m_pad,
    stride_prefix_m: tl.constexpr,
    stride_delta_m: tl.constexpr,
    stride_delta2_m: tl.constexpr,
    stride_block_m: tl.constexpr,
    stride_block_r: tl.constexpr,
    stride_output_m: tl.constexpr,
    num_blocks: tl.constexpr,
    hidden_size: tl.constexpr,
    block_write_idx: tl.constexpr,
    eps: tl.constexpr,
    output_norm_eps: tl.constexpr,
    HAS_DELTA: tl.constexpr,
    HAS_DELTA2: tl.constexpr,
    WRITE_BLOCK: tl.constexpr,
    APPLY_OUTPUT_NORM: tl.constexpr,
    FUSE_MXFP8: tl.constexpr,
    FUSE_HUMMING_SCALES: tl.constexpr,
    K_TILES: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_D: tl.constexpr,
    launch_pdl: tl.constexpr,
    PACKED_MXFP8: tl.constexpr = False,
    WRITE_BF16_OUT: tl.constexpr = True,
    STRIDE_PACKED_U8: tl.constexpr = 0,
):
    row_idx = tl.program_id(0).to(tl.int64)
    d_offsets = tl.max_contiguous(tl.arange(0, BLOCK_D), BLOCK_D)
    d_mask = d_offsets < hidden_size

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    if FUSE_MXFP8:
        BLOCK_K_TILES: tl.constexpr = BLOCK_D // 128
        kt = tl.arange(0, BLOCK_K_TILES).to(tl.int64)
        k4 = tl.arange(0, 4).to(tl.int64)
        kt_mask = kt[:, None] < K_TILES
        if not PACKED_MXFP8:
            m_tile = row_idx // 128
            r4 = (row_idx % 128) // 32
            r32 = row_idx % 32
            scale_offs = (
                (m_tile * K_TILES + kt[:, None]) * 512 + r32 * 16 + r4 * 4 + k4[None, :]
            )
            if row_idx >= num_tokens:
                if row_idx < m_pad:
                    tl.store(
                        codes_ptr + row_idx * hidden_size + d_offsets,
                        tl.zeros((BLOCK_D,), dtype=tl.uint8),
                        mask=d_mask,
                        eviction_policy="evict_first",
                    )
                tl.store(
                    scales_ptr + scale_offs,
                    tl.full((BLOCK_K_TILES, 4), 127, dtype=tl.uint8),
                    mask=kt_mask,
                )
                if launch_pdl:
                    tl.extra.cuda.gdc_launch_dependents()
                return

    updated_prefix = tl.load(
        prefix_ptr + row_idx * stride_prefix_m + d_offsets,
        mask=d_mask,
        other=0.0,
    ).to(tl.float32)
    if HAS_DELTA:
        delta = tl.load(
            delta_ptr + row_idx * stride_delta_m + d_offsets,
            mask=d_mask,
            other=0.0,
        ).to(tl.float32)
        if HAS_DELTA2:
            delta2 = tl.load(
                delta2_ptr + row_idx * stride_delta2_m + d_offsets,
                mask=d_mask,
                other=0.0,
            ).to(tl.float32)
            # Match torch.add(delta2, delta) BF16 rounding (0-ULP bit-exact).
            delta = (delta + delta2).to(prefix_ptr.dtype.element_ty).to(tl.float32)
        updated_prefix += delta
        # Match the BF16 prefix-add result before using it as a residual source.
        updated_prefix = updated_prefix.to(prefix_ptr.dtype.element_ty).to(tl.float32)
        tl.store(
            prefix_ptr + row_idx * stride_prefix_m + d_offsets,
            updated_prefix,
            mask=d_mask,
        )
    if WRITE_BLOCK:
        tl.store(
            blocks_ptr
            + row_idx * stride_block_m
            + block_write_idx * stride_block_r
            + d_offsets,
            updated_prefix,
            mask=d_mask,
        )
    # With only the prefix source, the AttnRes softmax is exactly one.
    if num_blocks == 0:
        mixed = updated_prefix
    else:
        # Reloading avoids keeping the full prefix vector live across the loop.
        if HAS_DELTA:
            tl.debug_barrier()
        input_qk_weight = tl.load(
            norm_weight_ptr + d_offsets, mask=d_mask, other=0.0
        ).to(tl.float32) * tl.load(
            qk_weight_ptr + d_offsets, mask=d_mask, other=0.0
        ).to(tl.float32)
        max_logit = tl.full((), -float("inf"), tl.float32)
        denominator = tl.zeros((), tl.float32)
        mixed = tl.zeros((BLOCK_D,), tl.float32)

        num_sources = num_blocks + 1
        for source_tile in range(tl.cdiv(num_sources, BLOCK_L)):
            source_offsets = source_tile * BLOCK_L + tl.arange(0, BLOCK_L)
            source_mask = source_offsets < num_sources
            is_prefix = source_offsets == num_blocks
            block_ptrs = (
                blocks_ptr
                + row_idx * stride_block_m
                + source_offsets[:, None] * stride_block_r
                + d_offsets[None, :]
            )
            prefix_ptrs = (
                prefix_ptr
                + row_idx * stride_prefix_m
                + source_offsets[:, None] * 0
                + d_offsets[None, :]
            )
            value_ptrs = tl.where(is_prefix[:, None], prefix_ptrs, block_ptrs)
            values = tl.load(
                value_ptrs,
                mask=source_mask[:, None] & d_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            reciprocal_std = tl.rsqrt(
                tl.sum(values * values, axis=1) * (1.0 / hidden_size) + eps
            )
            logits = tl.sum(values * input_qk_weight[None, :], axis=1) * reciprocal_std
            scores = tl.where(source_mask, logits, -float("inf"))

            new_max_logit = tl.maximum(max_logit, tl.max(scores, axis=0))
            old_scale = tl.exp(max_logit - new_max_logit)
            block_scales = tl.exp(scores - new_max_logit)
            denominator = denominator * old_scale + tl.sum(block_scales, axis=0)
            mixed = mixed * old_scale + tl.sum(block_scales[:, None] * values, axis=0)
            max_logit = new_max_logit

        mixed /= denominator
    output = mixed

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()

    if APPLY_OUTPUT_NORM:
        output_reciprocal_std = tl.rsqrt(
            tl.sum(tl.where(d_mask, mixed * mixed, 0.0), axis=0) * (1.0 / hidden_size)
            + output_norm_eps
        )
        output_norm_weight = tl.load(
            output_norm_weight_ptr + d_offsets, mask=d_mask, other=0.0
        ).to(tl.float32)
        output = mixed * output_reciprocal_std * output_norm_weight

    out_bf16 = output.to(prefix_ptr.dtype.element_ty)
    if WRITE_BF16_OUT:
        tl.store(
            output_ptr + row_idx * stride_output_m + d_offsets,
            out_bf16,
            mask=d_mask,
        )
    if FUSE_MXFP8:
        out_f32_q = tl.where(d_mask, out_bf16.to(tl.float32), 0.0)
        codes, sf = _mxfp8_quantize_b12x_128(
            tl.reshape(out_f32_q, [BLOCK_K_TILES, 128]), BLOCK_K_TILES
        )
        sf_u8 = sf.to(tl.uint8)
        if PACKED_MXFP8:
            packed_row_base = codes_ptr + row_idx * STRIDE_PACKED_U8
            tl.store(
                packed_row_base + d_offsets,
                tl.reshape(codes, [BLOCK_D]),
                mask=d_mask,
            )
            tl.store(
                packed_row_base + hidden_size + kt[:, None] * 4 + k4[None, :],
                sf_u8,
                mask=kt_mask,
            )
        else:
            tl.store(
                codes_ptr + row_idx * hidden_size + d_offsets,
                tl.reshape(codes, [BLOCK_D]),
                mask=d_mask,
                eviction_policy="evict_first",
            )
            tl.store(
                scales_ptr + scale_offs,
                sf_u8,
                mask=kt_mask,
            )
            if FUSE_HUMMING_SCALES:
                tl.store(
                    linear_scales_ptr
                    + row_idx * (K_TILES * 4)
                    + kt[:, None] * 4
                    + k4[None, :],
                    sf_u8,
                    mask=kt_mask,
                )


def uses_native_sm100_attn_res(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    *,
    num_blocks: int,
    block_write_idx: int,
) -> bool:
    """Whether ``attn_res`` dispatches to the native SM100/SM103 CUDA kernel."""
    num_tokens, hidden_size = prefix.shape
    return (
        hidden_size == 7168
        and prefix.stride(0) == hidden_size
        and (delta is None or delta.stride(0) == hidden_size)
        and blocks.ndim == 3
        and blocks.shape[2] == hidden_size
        and ((num_blocks == 0 and block_write_idx < 0) or blocks.shape[0] >= num_tokens)
        and 0 <= num_blocks <= 8
        and num_blocks <= blocks.shape[1]
        and -1 <= block_write_idx < blocks.shape[1]
        and current_platform.is_device_capability_family(100)
        and hasattr(torch.ops._C, "kimi_k3_attn_res")
    )


def attn_res(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    num_blocks: int,
    block_write_idx: int,
    eps: float,
    output_norm_eps: float,
    out: torch.Tensor | None = None,
    *,
    delta2: torch.Tensor | None = None,
) -> torch.Tensor:
    _validate_attn_res_shapes(
        prefix, delta, blocks, num_blocks, block_write_idx, delta2=delta2
    )
    num_tokens, hidden_size = prefix.shape
    assert norm_weight.stride(-1) == 1
    assert qk_weight.stride(-1) == 1
    assert output_norm_weight is None or output_norm_weight.stride(-1) == 1
    # The native kernel covers every Kimi-K3 AttnRes variant on dense SM100
    # inputs. The op is only compiled under CUDA >= 13, so a device check alone
    # is not enough to know it exists.
    if (
        out is None
        and delta2 is None
        and uses_native_sm100_attn_res(
            prefix,
            delta,
            blocks,
            num_blocks=num_blocks,
            block_write_idx=block_write_idx,
        )
    ):
        return ops.kimi_k3_attn_res(
            prefix,
            delta,
            blocks,
            norm_weight,
            qk_weight,
            output_norm_weight,
            num_blocks,
            block_write_idx,
            eps,
            output_norm_eps,
        )
    if out is None:
        if num_tokens == 0:
            return prefix.new_empty(prefix.shape)
        output = prefix.new_empty(prefix.shape)
    else:
        assert out.shape == prefix.shape
        assert out.dtype == prefix.dtype
        assert out.device == prefix.device
        assert out.stride(-1) == 1
        output = out
        if num_tokens == 0:
            return output
    decode_eligible = _sm120_decode_fuse_eligible(
        prefix, delta, blocks, num_blocks, block_write_idx, delta2=delta2
    )
    if decode_eligible:
        decode_splits = select_sm120_decode_splits(
            num_tokens, num_blocks, fused_mxfp8=False
        )
        if decode_splits is not None:
            _launch_sm120_decode_attn_res(
                prefix,
                delta,
                blocks,
                norm_weight,
                qk_weight,
                output_norm_weight,
                output,
                num_blocks=num_blocks,
                block_write_idx=block_write_idx,
                eps=eps,
                output_norm_eps=output_norm_eps,
                fuse_mxfp8=False,
                num_splits=decode_splits,
            )
            return output
    if (
        not decode_eligible
        and envs.VLLM_KIMI_K3_ATTN_RES_7168
        and hidden_size == _ATTN_RES_7168_HIDDEN
        and _sm120_eager_eligible(
            prefix, delta, blocks, num_blocks, block_write_idx, delta2=delta2
        )
    ):
        _attn_res_7168_kernel[(num_tokens,)](
            prefix,
            delta,
            delta2,
            blocks,
            norm_weight,
            qk_weight,
            output_norm_weight,
            output,
            None,
            None,
            None,
            num_tokens,
            num_tokens,
            prefix.stride(0),
            0 if delta is None else delta.stride(0),
            0 if delta2 is None else delta2.stride(0),
            blocks.stride(0),
            blocks.stride(1),
            output.stride(0),
            num_blocks,
            block_write_idx,
            eps,
            output_norm_eps,
            HAS_DELTA=delta is not None,
            HAS_DELTA2=delta2 is not None,
            WRITE_BLOCK=block_write_idx >= 0,
            APPLY_OUTPUT_NORM=output_norm_weight is not None,
            FUSE_MXFP8=False,
            FUSE_HUMMING_SCALES=False,
            launch_pdl=current_platform.is_arch_support_pdl(),
            num_warps=8,
            num_stages=1,
        )
        return output
    # Tuned on GB300: source tiling helps decode, while one-source tiles scale
    # better for prefill.
    # Keep get_attn_res_triton_warmup_profiles in sync with these fallbacks.
    if num_tokens >= 256 or num_blocks <= 1:
        block_l, num_warps = 1, 4
    else:
        block_l, num_warps = 4, 8
    _attn_res_kernel[(num_tokens,)](
        prefix,
        delta,
        delta2,
        blocks,
        norm_weight,
        qk_weight,
        output_norm_weight,
        output,
        None,
        None,
        None,
        num_tokens,
        num_tokens,
        prefix.stride(0),
        0 if delta is None else delta.stride(0),
        0 if delta2 is None else delta2.stride(0),
        blocks.stride(0),
        blocks.stride(1),
        output.stride(0),
        num_blocks,
        hidden_size,
        block_write_idx,
        eps,
        output_norm_eps,
        HAS_DELTA=delta is not None,
        HAS_DELTA2=delta2 is not None,
        WRITE_BLOCK=block_write_idx >= 0,
        APPLY_OUTPUT_NORM=output_norm_weight is not None,
        FUSE_MXFP8=False,
        FUSE_HUMMING_SCALES=False,
        K_TILES=0,
        BLOCK_L=block_l,
        BLOCK_D=triton.next_power_of_2(hidden_size),
        num_warps=num_warps,
        num_stages=2,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    return output


def attn_res_with_mxfp8(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    num_blocks: int,
    block_write_idx: int,
    eps: float,
    output_norm_eps: float,
    *,
    emit_humming_scales: bool = False,
    out: torch.Tensor | None = None,
    delta2: torch.Tensor | None = None,
):
    """Run AttnRes and emit both the BF16 output and its `F8_128x4` swizzled
    MXFP8 `QuantizedActivation` in one kernel pass on SM120.

    When `emit_humming_scales=True`, also emits a companion row-major packed
    `int32` UE8M0 scale tensor `[num_tokens, hidden_size // 128]` sharing the
    exact same FP8 E4M3 `codes` tensor so a Humming W4A8 linear (e.g.
    `shared_experts.gate_up_proj`) can consume the same fused quantization pass
    as a `b12x` MXFP8 consumer (e.g. `routed_expert_down_proj`), returning
    `(output, b12x_quant_act, humming_quant_act | None)`.

    Supports both:
      - Mode C (default when `VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE=1`): fuses MXFP8
        into stock `_attn_res_kernel`, preserving bit-identical reduction order.
      - Mode D (when `VLLM_KIMI_K3_ATTN_RES_7168=1` is also set, H=7168): fuses
        MXFP8 into `_attn_res_7168_kernel`.
    Falls back cleanly to `attn_res` + `quantize_mxfp8_activation_swizzled`.
    """
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
        MXFP8_VALUE_DTYPE,
        _resolve_m16_pad,
        quantize_mxfp8_activation_swizzled,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    _validate_attn_res_shapes(
        prefix, delta, blocks, num_blocks, block_write_idx, delta2=delta2
    )
    num_tokens, hidden_size = prefix.shape
    decode_eligible = _sm120_decode_fuse_eligible(
        prefix, delta, blocks, num_blocks, block_write_idx, delta2=delta2
    )
    decode_splits = (
        select_sm120_decode_splits(num_tokens, num_blocks, fused_mxfp8=True)
        if decode_eligible
        else None
    )
    use_sm120_decode = decode_splits is not None
    use_sm120_prefill = not decode_eligible and (
        envs.VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE
        and _sm120_eager_eligible(
            prefix, delta, blocks, num_blocks, block_write_idx, delta2=delta2
        )
    )
    if not (use_sm120_decode or use_sm120_prefill):
        if delta2 is not None:
            output = attn_res(
                prefix,
                delta,
                blocks,
                norm_weight,
                qk_weight,
                output_norm_weight,
                num_blocks,
                block_write_idx,
                eps,
                output_norm_eps,
                out=out,
                delta2=delta2,
            )
        else:
            output = attn_res(
                prefix,
                delta,
                blocks,
                norm_weight,
                qk_weight,
                output_norm_weight,
                num_blocks,
                block_write_idx,
                eps,
                output_norm_eps,
                out=out,
            )
        quant_act = quantize_mxfp8_activation_swizzled(output)
        if emit_humming_scales:
            return output, quant_act, None
        return output, quant_act

    assert norm_weight.stride(-1) == 1
    assert qk_weight.stride(-1) == 1
    assert output_norm_weight is None or output_norm_weight.stride(-1) == 1

    if out is None:
        output = prefix.new_empty(prefix.shape)
    else:
        assert out.shape == prefix.shape
        assert out.dtype == prefix.dtype
        assert out.device == prefix.device
        assert out.stride(-1) == 1
        output = out
    m_pad = _resolve_m16_pad(num_tokens)
    m_tiles = (m_pad + 127) // 128 if m_pad > 0 else 0
    k_tiles = hidden_size // 128
    codes_full = torch.empty(
        (m_pad, hidden_size),
        dtype=MXFP8_VALUE_DTYPE,
        device=prefix.device,
    )
    scales_u8 = torch.empty(
        (m_tiles * k_tiles * 512,),
        dtype=torch.uint8,
        device=prefix.device,
    )
    linear_scales_i32 = (
        torch.empty(
            (num_tokens, k_tiles),
            dtype=torch.int32,
            device=prefix.device,
        )
        if emit_humming_scales
        else None
    )
    linear_scales_u8 = (
        linear_scales_i32.view(torch.uint8) if linear_scales_i32 is not None else None
    )
    if m_tiles > 0:
        if use_sm120_decode:
            _launch_sm120_decode_attn_res(
                prefix,
                delta,
                blocks,
                norm_weight,
                qk_weight,
                output_norm_weight,
                output,
                num_blocks=num_blocks,
                block_write_idx=block_write_idx,
                eps=eps,
                output_norm_eps=output_norm_eps,
                fuse_mxfp8=True,
                emit_humming_scales=emit_humming_scales,
                codes_u8=codes_full.view(torch.uint8),
                scales_u8=scales_u8,
                linear_scales_u8=linear_scales_u8,
                m_pad=m_pad,
                num_splits=decode_splits,
            )
        elif envs.VLLM_KIMI_K3_ATTN_RES_7168 and hidden_size == _ATTN_RES_7168_HIDDEN:
            _attn_res_7168_kernel[(m_tiles * 128,)](
                prefix,
                delta,
                delta2,
                blocks,
                norm_weight,
                qk_weight,
                output_norm_weight,
                output,
                codes_full.view(torch.uint8),
                scales_u8,
                linear_scales_u8,
                num_tokens,
                m_pad,
                prefix.stride(0),
                0 if delta is None else delta.stride(0),
                0 if delta2 is None else delta2.stride(0),
                blocks.stride(0),
                blocks.stride(1),
                output.stride(0),
                num_blocks,
                block_write_idx,
                eps,
                output_norm_eps,
                HAS_DELTA=delta is not None,
                HAS_DELTA2=delta2 is not None,
                WRITE_BLOCK=block_write_idx >= 0,
                APPLY_OUTPUT_NORM=output_norm_weight is not None,
                FUSE_MXFP8=True,
                FUSE_HUMMING_SCALES=emit_humming_scales,
                launch_pdl=current_platform.is_arch_support_pdl(),
                num_warps=8,
                num_stages=1,
            )
        else:
            _attn_res_kernel[(m_tiles * 128,)](
                prefix,
                delta,
                delta2,
                blocks,
                norm_weight,
                qk_weight,
                output_norm_weight,
                output,
                codes_full.view(torch.uint8),
                scales_u8,
                linear_scales_u8,
                num_tokens,
                m_pad,
                prefix.stride(0),
                0 if delta is None else delta.stride(0),
                0 if delta2 is None else delta2.stride(0),
                blocks.stride(0),
                blocks.stride(1),
                output.stride(0),
                num_blocks,
                hidden_size,
                block_write_idx,
                eps,
                output_norm_eps,
                HAS_DELTA=delta is not None,
                HAS_DELTA2=delta2 is not None,
                WRITE_BLOCK=block_write_idx >= 0,
                APPLY_OUTPUT_NORM=output_norm_weight is not None,
                FUSE_MXFP8=True,
                FUSE_HUMMING_SCALES=emit_humming_scales,
                K_TILES=k_tiles,
                BLOCK_L=1,
                BLOCK_D=triton.next_power_of_2(hidden_size),
                num_warps=4,
                num_stages=2,
                launch_pdl=current_platform.is_arch_support_pdl(),
            )

    if m_pad > num_tokens:
        from vllm.model_executor.kernels.linear.mxfp8.b12x import (
            _attach_m16_padded_2d,
        )

        codes = codes_full[:num_tokens]
        _attach_m16_padded_2d(codes, codes_full, scales_clean=True)
    else:
        codes = codes_full
    quant_act = QuantizedActivation(
        data=codes,
        scale=scales_u8,
        orig_dtype=output.dtype,
        orig_shape=torch.Size((num_tokens, hidden_size)),
        quant_key=kMxfp8Dynamic,
    )
    if emit_humming_scales:
        assert linear_scales_i32 is not None
        humming_quant_act = QuantizedActivation(
            data=codes,
            scale=linear_scales_i32,
            orig_dtype=output.dtype,
            orig_shape=torch.Size((num_tokens, hidden_size)),
            quant_key=kMxfp8Dynamic,
        )
        return output, quant_act, humming_quant_act
    return output, quant_act


def attn_res_packed_mxfp8(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    num_blocks: int,
    block_write_idx: int,
    eps: float,
    output_norm_eps: float,
    *,
    extra_bf16_cols: int = 0,
    emit_bf16_out: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run AttnRes on an SP-sharded `[M_shard, H]` tensor and emit contiguous
    packed `int32` MXFP8 rows `[M_shard, packed_i32_cols]` (`codes [0:H)` +
    unswizzled UE8M0 `scales [H:H+H//32)` + optional `extra_bf16_cols` tail)
    in a single fused SM120 decode kernel pass.

    When `emit_bf16_out=False` (pure-MXFP8 consumers like KDA), skips storing
    the BF16 output tensor altogether. When `emit_bf16_out=True` (e.g. DSA
    local BF16 `wkv_index`), also returns the `[M_shard, H]` BF16 output.
    """
    from vllm.models.kimi_k3.nvidia.ops.sp_ag_mxfp8 import (
        pack_mxfp8_rows_i32,
        packed_mxfp8_row_bytes,
    )

    _validate_attn_res_shapes(prefix, delta, blocks, num_blocks, block_write_idx)
    num_tokens, hidden_size = prefix.shape
    row_bytes = packed_mxfp8_row_bytes(hidden_size, extra_bf16_cols)
    packed_i32 = torch.empty(
        (num_tokens, row_bytes // 4), dtype=torch.int32, device=prefix.device
    )
    bf16_out = prefix.new_empty(prefix.shape) if emit_bf16_out else None
    if num_tokens == 0:
        return packed_i32, bf16_out

    if _sm120_sp_ag_mxfp8_eligible(prefix, delta, blocks, num_blocks, block_write_idx):
        assert norm_weight.stride(-1) == 1
        assert qk_weight.stride(-1) == 1
        assert output_norm_weight is None or output_norm_weight.stride(-1) == 1

        decode_splits = select_sm120_decode_splits(
            num_tokens, num_blocks, fused_mxfp8=True
        )
        # Keep output_ptr valid BF16 for Triton element_ty typing even when
        # WRITE_BF16_OUT=False (no store touches output_ptr in that mode).
        output_arg = bf16_out if bf16_out is not None else prefix
        packed_u8 = packed_i32.view(torch.uint8)
        if decode_splits is not None:
            _launch_sm120_decode_attn_res(
                prefix,
                delta,
                blocks,
                norm_weight,
                qk_weight,
                output_norm_weight,
                output_arg,
                num_blocks=num_blocks,
                block_write_idx=block_write_idx,
                eps=eps,
                output_norm_eps=output_norm_eps,
                fuse_mxfp8=True,
                codes_u8=packed_u8,
                num_splits=decode_splits,
                packed_mxfp8=True,
                write_bf16_out=emit_bf16_out,
                packed_row_stride_u8=row_bytes,
            )
            return packed_i32, bf16_out

        if num_tokens >= 256 or num_blocks <= 1:
            block_l, num_warps = 1, 4
        else:
            block_l, num_warps = 4, 8
        _attn_res_kernel[(num_tokens,)](
            prefix,
            delta,
            None,
            blocks,
            norm_weight,
            qk_weight,
            output_norm_weight,
            output_arg,
            packed_u8,
            None,
            None,
            num_tokens,
            num_tokens,
            prefix.stride(0),
            0 if delta is None else delta.stride(0),
            0,
            blocks.stride(0),
            blocks.stride(1),
            bf16_out.stride(0) if bf16_out is not None else 0,
            num_blocks,
            hidden_size,
            block_write_idx,
            eps,
            output_norm_eps,
            HAS_DELTA=delta is not None,
            HAS_DELTA2=False,
            WRITE_BLOCK=block_write_idx >= 0,
            APPLY_OUTPUT_NORM=output_norm_weight is not None,
            FUSE_MXFP8=True,
            FUSE_HUMMING_SCALES=False,
            K_TILES=hidden_size // 128,
            BLOCK_L=block_l,
            BLOCK_D=triton.next_power_of_2(hidden_size),
            launch_pdl=current_platform.is_arch_support_pdl(),
            PACKED_MXFP8=True,
            WRITE_BF16_OUT=emit_bf16_out,
            STRIDE_PACKED_U8=row_bytes,
            num_warps=num_warps,
            num_stages=2,
        )
        return packed_i32, bf16_out

    out_bf16 = attn_res(
        prefix,
        delta,
        blocks,
        norm_weight,
        qk_weight,
        output_norm_weight,
        num_blocks,
        block_write_idx,
        eps,
        output_norm_eps,
        out=bf16_out,
    )
    pack_mxfp8_rows_i32(out_bf16, extra_bf16_cols=extra_bf16_cols, out=packed_i32)
    return packed_i32, (out_bf16 if emit_bf16_out else None)
