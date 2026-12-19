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
from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
    _mxfp8_quantize_b12x_128,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

_ATTN_RES_7168_HIDDEN = 7168
_ATTN_RES_7168_K_TILES = _ATTN_RES_7168_HIDDEN // 128  # 56
_ATTN_RES_SM120_MIN_TOKENS = 256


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
        and blocks.dtype == torch.bfloat16
        and blocks.ndim == 3
        and blocks.shape[2] == hidden_size
        and ((num_blocks == 0 and block_write_idx < 0) or blocks.shape[0] >= num_tokens)
        and 0 <= num_blocks <= blocks.shape[1]
        and not (0 <= block_write_idx < num_blocks)
        and (block_write_idx == -1 or 0 <= block_write_idx < blocks.shape[1])
        and not torch.compiler.is_compiling()
        and not torch.cuda.is_current_stream_capturing()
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
):
    off = CHUNK_IDX * 1024 + d
    if APPLY_OUTPUT_NORM:
        w = tl.load(output_norm_weight_ptr + off).to(tl.float32)
        out_f32 = m_chunk * out_rstd * w
    else:
        out_f32 = m_chunk
    out_bf16 = out_f32.to(output_ptr.dtype.element_ty)
    tl.store(output_ptr + row_idx * stride_output_m + off, out_bf16)
    if FUSE_MXFP8:
        codes, sf = _mxfp8_quantize_b12x_128(
            tl.reshape(out_bf16.to(tl.float32), [8, 128]), 8
        )
        tl.store(
            codes_ptr + row_idx * 7168 + off,
            tl.reshape(codes, [1024]),
            eviction_policy="evict_first",
        )
        sf_u8 = sf.to(tl.uint8)
        scale_base = (m_tile * 56 + CHUNK_IDX * 8) * 512 + r32 * 16 + r4 * 4
        tl.store(
            scales_ptr + scale_base + kt_local[:, None] * 512 + k4[None, :],
            sf_u8,
        )
        if FUSE_HUMMING_SCALES:
            # Humming dense W4A8 consumes row-major [num_tokens, K // 128] int32
            # packed UE8M0 scales, whose uint8 view is contiguous [num_tokens, 224].
            tl.store(
                linear_scales_ptr
                + row_idx * 224
                + (CHUNK_IDX * 8 + kt_local[:, None]) * 4
                + k4[None, :],
                sf_u8,
            )


@triton.jit(do_not_specialize=["num_tokens", "m_pad"])
def _attn_res_7168_kernel(
    prefix_ptr,
    delta_ptr,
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
    stride_block_m: tl.constexpr,
    stride_block_r: tl.constexpr,
    stride_output_m: tl.constexpr,
    num_blocks: tl.constexpr,
    block_write_idx: tl.constexpr,
    eps: tl.constexpr,
    output_norm_eps: tl.constexpr,
    HAS_DELTA: tl.constexpr,
    WRITE_BLOCK: tl.constexpr,
    APPLY_OUTPUT_NORM: tl.constexpr,
    FUSE_MXFP8: tl.constexpr,
    FUSE_HUMMING_SCALES: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    """Opt-in SM120 H=7168 (7 x 1024, 256 threads) prefix-first AttnRes kernel.

    Scores the in-register updated prefix before streaming residual blocks once
    (`evict_first`), eliminating the `tl.debug_barrier()` prefix HBM reload and
    BLOCK_D=8192 padding. Optionally emits `F8_128x4` swizzled MXFP8 codes and
    UE8M0 scales via `_mxfp8_quantize_b12x_128`.
    """
    row_idx = tl.program_id(0).to(tl.int64)
    d = tl.max_contiguous(tl.arange(0, 1024), 1024)

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    if FUSE_MXFP8:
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
        d0 = tl.load(d_base + 0 * 1024 + d, eviction_policy="evict_first")
        d1 = tl.load(d_base + 1 * 1024 + d, eviction_policy="evict_first")
        d2 = tl.load(d_base + 2 * 1024 + d, eviction_policy="evict_first")
        d3 = tl.load(d_base + 3 * 1024 + d, eviction_policy="evict_first")
        d4 = tl.load(d_base + 4 * 1024 + d, eviction_policy="evict_first")
        d5 = tl.load(d_base + 5 * 1024 + d, eviction_policy="evict_first")
        d6 = tl.load(d_base + 6 * 1024 + d, eviction_policy="evict_first")
        p0 = (p0 + d0.to(tl.float32)).to(elem_ty).to(tl.float32)
        p1 = (p1 + d1.to(tl.float32)).to(elem_ty).to(tl.float32)
        p2 = (p2 + d2.to(tl.float32)).to(elem_ty).to(tl.float32)
        p3 = (p3 + d3.to(tl.float32)).to(elem_ty).to(tl.float32)
        p4 = (p4 + d4.to(tl.float32)).to(elem_ty).to(tl.float32)
        p5 = (p5 + d5.to(tl.float32)).to(elem_ty).to(tl.float32)
        p6 = (p6 + d6.to(tl.float32)).to(elem_ty).to(tl.float32)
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
        out_rstd = tl.rsqrt(
            tl.sum(out_sq, axis=0) * (1.0 / 7168.0) + output_norm_eps
        )
    else:
        out_rstd = tl.full((), 1.0, tl.float32)

    _store_chunk_7168(m0, out_rstd, output_norm_weight_ptr, output_ptr, codes_ptr, scales_ptr, linear_scales_ptr, row_idx, stride_output_m, m_tile, r4, r32, kt_local, k4, d, 0, APPLY_OUTPUT_NORM, FUSE_MXFP8, FUSE_HUMMING_SCALES)  # noqa: E501
    _store_chunk_7168(m1, out_rstd, output_norm_weight_ptr, output_ptr, codes_ptr, scales_ptr, linear_scales_ptr, row_idx, stride_output_m, m_tile, r4, r32, kt_local, k4, d, 1, APPLY_OUTPUT_NORM, FUSE_MXFP8, FUSE_HUMMING_SCALES)  # noqa: E501
    _store_chunk_7168(m2, out_rstd, output_norm_weight_ptr, output_ptr, codes_ptr, scales_ptr, linear_scales_ptr, row_idx, stride_output_m, m_tile, r4, r32, kt_local, k4, d, 2, APPLY_OUTPUT_NORM, FUSE_MXFP8, FUSE_HUMMING_SCALES)  # noqa: E501
    _store_chunk_7168(m3, out_rstd, output_norm_weight_ptr, output_ptr, codes_ptr, scales_ptr, linear_scales_ptr, row_idx, stride_output_m, m_tile, r4, r32, kt_local, k4, d, 3, APPLY_OUTPUT_NORM, FUSE_MXFP8, FUSE_HUMMING_SCALES)  # noqa: E501
    _store_chunk_7168(m4, out_rstd, output_norm_weight_ptr, output_ptr, codes_ptr, scales_ptr, linear_scales_ptr, row_idx, stride_output_m, m_tile, r4, r32, kt_local, k4, d, 4, APPLY_OUTPUT_NORM, FUSE_MXFP8, FUSE_HUMMING_SCALES)  # noqa: E501
    _store_chunk_7168(m5, out_rstd, output_norm_weight_ptr, output_ptr, codes_ptr, scales_ptr, linear_scales_ptr, row_idx, stride_output_m, m_tile, r4, r32, kt_local, k4, d, 5, APPLY_OUTPUT_NORM, FUSE_MXFP8, FUSE_HUMMING_SCALES)  # noqa: E501
    _store_chunk_7168(m6, out_rstd, output_norm_weight_ptr, output_ptr, codes_ptr, scales_ptr, linear_scales_ptr, row_idx, stride_output_m, m_tile, r4, r32, kt_local, k4, d, 6, APPLY_OUTPUT_NORM, FUSE_MXFP8, FUSE_HUMMING_SCALES)  # noqa: E501


@triton.jit(do_not_specialize=["num_tokens", "m_pad"])
def _attn_res_kernel(
    prefix_ptr,
    delta_ptr,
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
    stride_block_m: tl.constexpr,
    stride_block_r: tl.constexpr,
    stride_output_m: tl.constexpr,
    num_blocks: tl.constexpr,
    hidden_size: tl.constexpr,
    block_write_idx: tl.constexpr,
    eps: tl.constexpr,
    output_norm_eps: tl.constexpr,
    HAS_DELTA: tl.constexpr,
    WRITE_BLOCK: tl.constexpr,
    APPLY_OUTPUT_NORM: tl.constexpr,
    FUSE_MXFP8: tl.constexpr,
    FUSE_HUMMING_SCALES: tl.constexpr,
    K_TILES: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_D: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    d_offsets = tl.max_contiguous(tl.arange(0, BLOCK_D), BLOCK_D)
    d_mask = d_offsets < hidden_size

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    if FUSE_MXFP8:
        BLOCK_K_TILES: tl.constexpr = BLOCK_D // 128
        m_tile = row_idx // 128
        r4 = (row_idx % 128) // 32
        r32 = row_idx % 32
        kt = tl.arange(0, BLOCK_K_TILES).to(tl.int64)
        k4 = tl.arange(0, 4).to(tl.int64)
        scale_offs = (
            (m_tile * K_TILES + kt[:, None]) * 512 + r32 * 16 + r4 * 4 + k4[None, :]
        )
        kt_mask = kt[:, None] < K_TILES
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

    out_bf16 = output.to(output_ptr.dtype.element_ty)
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
        tl.store(
            codes_ptr + row_idx * hidden_size + d_offsets,
            tl.reshape(codes, [BLOCK_D]),
            mask=d_mask,
            eviction_policy="evict_first",
        )
        sf_u8 = sf.to(tl.uint8)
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
) -> torch.Tensor:
    _validate_attn_res_shapes(prefix, delta, blocks, num_blocks, block_write_idx)
    num_tokens, hidden_size = prefix.shape
    assert norm_weight.stride(-1) == 1
    assert qk_weight.stride(-1) == 1
    assert output_norm_weight is None or output_norm_weight.stride(-1) == 1
    # The native kernel covers every Kimi-K3 AttnRes variant on dense SM100
    # inputs. The op is only compiled under CUDA >= 13, so a device check alone
    # is not enough to know it exists.
    if out is None and uses_native_sm100_attn_res(
        prefix,
        delta,
        blocks,
        num_blocks=num_blocks,
        block_write_idx=block_write_idx,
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
    if (
        envs.VLLM_KIMI_K3_ATTN_RES_7168
        and hidden_size == _ATTN_RES_7168_HIDDEN
        and _sm120_eager_eligible(prefix, delta, blocks, num_blocks, block_write_idx)
    ):
        _attn_res_7168_kernel[(num_tokens,)](
            prefix,
            delta,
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
            blocks.stride(0),
            blocks.stride(1),
            output.stride(0),
            num_blocks,
            block_write_idx,
            eps,
            output_norm_eps,
            HAS_DELTA=delta is not None,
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
        blocks.stride(0),
        blocks.stride(1),
        output.stride(0),
        num_blocks,
        hidden_size,
        block_write_idx,
        eps,
        output_norm_eps,
        HAS_DELTA=delta is not None,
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

    _validate_attn_res_shapes(prefix, delta, blocks, num_blocks, block_write_idx)
    num_tokens, hidden_size = prefix.shape
    if not (
        envs.VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE
        and _sm120_eager_eligible(prefix, delta, blocks, num_blocks, block_write_idx)
    ):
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
        )
        quant_act = quantize_mxfp8_activation_swizzled(output)
        if emit_humming_scales:
            return output, quant_act, None
        return output, quant_act

    assert norm_weight.stride(-1) == 1
    assert qk_weight.stride(-1) == 1
    assert output_norm_weight is None or output_norm_weight.stride(-1) == 1

    output = prefix.new_empty(prefix.shape)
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
        if envs.VLLM_KIMI_K3_ATTN_RES_7168 and hidden_size == _ATTN_RES_7168_HIDDEN:
            _attn_res_7168_kernel[(m_tiles * 128,)](
                prefix,
                delta,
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
                blocks.stride(0),
                blocks.stride(1),
                output.stride(0),
                num_blocks,
                block_write_idx,
                eps,
                output_norm_eps,
                HAS_DELTA=delta is not None,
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
                blocks.stride(0),
                blocks.stride(1),
                output.stride(0),
                num_blocks,
                hidden_size,
                block_write_idx,
                eps,
                output_norm_eps,
                HAS_DELTA=delta is not None,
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
