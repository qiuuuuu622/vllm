# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block-16 NVFP4 packed wire codec for compressed EP/DP MoE all-gather.

Packs `[M, H]` BF16 or pre-quantized Humming MXFP8 `(float8_e4m3fn, UE8M0)`
activations into a single 16-byte-aligned `[M, H * 5 // 8]` `uint8` wire
tensor (`0.625 B/elem`: `-39.4%` vs MXFP8 `1.03125 B/elem`, `-68.75%` vs
BF16 `2.0 B/elem`) and unpacks directly into Humming's MXFP8 `(float8_e4m3fn
[M, H], packed int32 [M, H // 128])` layout in one fused pass with zero
intermediate BF16 HBM materialization.

Wire row layout for `H % 128 == 0`:
- Bytes `[0 : H // 2]`: packed E2M1 nibbles (`evens | (odds << 4)`), 8 bytes
  per 16-element block.
- Bytes `[H // 2 : H * 5 // 8]`: `H // 16` BF16 scales (`amax / 6.0` rounded
  to BF16, matching FlashInfer B12X `fp4` DMA codec).
"""

from __future__ import annotations

import torch

from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
    mxfp8_quantize,
    mxfp8_quantize_reference,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    _e2m1_inline,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

_NVFP4_GROUP_SIZE = 16
_MXFP8_GROUP_SIZE = 32
_TILE_ELEMS = 128
_TILES_PER_CTA = 4
_E2M1_MAX = 6.0
_E2M1_TABLE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def nvfp4_ag_row_bytes(hidden: int) -> int:
    """Packed byte width of one `[H]` block-16 NVFP4 row (`H % 128 == 0`)."""
    if hidden <= 0 or hidden % _TILE_ELEMS != 0:
        raise ValueError(
            f"NVFP4 AG codec requires hidden > 0 divisible by {_TILE_ELEMS}, "
            f"got {hidden}"
        )
    return (hidden * 5) // 8


@triton.jit
def _quantize_e2m1_block16(vals_f32, N_TILES: tl.constexpr):
    """Quantize `[N_TILES, 128]` FP32 values into packed E2M1 `[N_TILES, 64]`
    uint8 and BF16 scales `[N_TILES, 8]` (block-16, round-to-nearest-even)."""
    g = tl.reshape(vals_f32, [N_TILES, 8, 16])
    amax = tl.max(tl.abs(g), axis=2)
    scale_bf16 = (amax * (1.0 / 6.0)).to(tl.bfloat16)
    scale_f32 = scale_bf16.to(tl.float32)
    inv_scale = tl.where(scale_f32 > 0.0, tl.math.div_rn(1.0, scale_f32), 0.0)
    q = g * inv_scale[:, :, None]
    aq = tl.abs(q)
    # Exact IEEE round-to-nearest-even thresholds for E2M1 magnitudes
    # {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} (even codes win midpoint ties).
    mag = (
        (aq > 0.25).to(tl.uint8)
        + (aq >= 0.75).to(tl.uint8)
        + (aq > 1.25).to(tl.uint8)
        + (aq >= 1.75).to(tl.uint8)
        + (aq > 2.50).to(tl.uint8)
        + (aq >= 3.50).to(tl.uint8)
        + (aq > 5.00).to(tl.uint8)
    )
    sign = ((q.to(tl.uint32, bitcast=True) >> 28) & 0x8).to(tl.uint8)
    nib = tl.where(mag == 0, 0, sign | mag)
    evens, odds = tl.split(tl.reshape(nib, [N_TILES, 64, 2]))
    packed_u8 = evens | (odds << 4)
    return packed_u8, scale_bf16


@triton.jit
def _pack_bf16_to_nvfp4_ag_kernel(
    x_ptr,
    out_u8_ptr,
    out_bf16_ptr,
    stride_x,
    NUM_K_TILES: tl.constexpr,
    TILES_PER_CTA: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    SCALE_BF16_OFF: tl.constexpr,
    LAUNCH_PDL: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    k_tile = tl.program_id(1) * TILES_PER_CTA + tl.arange(0, TILES_PER_CTA)
    in_tile = k_tile < NUM_K_TILES
    if LAUNCH_PDL:
        tl.extra.cuda.gdc_wait()

    x_cols = k_tile[:, None] * 128 + tl.arange(0, 128)[None, :]
    vals = tl.load(
        x_ptr + row * stride_x + x_cols,
        mask=in_tile[:, None],
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    packed_u8, scale_bf16 = _quantize_e2m1_block16(vals, TILES_PER_CTA)

    p_cols = k_tile[:, None] * 64 + tl.arange(0, 64)[None, :]
    tl.store(
        out_u8_ptr + row * ROW_BYTES + p_cols,
        packed_u8,
        mask=in_tile[:, None],
        eviction_policy="evict_first",
    )
    s_cols = SCALE_BF16_OFF + k_tile[:, None] * 8 + tl.arange(0, 8)[None, :]
    tl.store(
        out_bf16_ptr + row * (ROW_BYTES // 2) + s_cols,
        scale_bf16,
        mask=in_tile[:, None],
        eviction_policy="evict_first",
    )


@triton.jit
def _pack_mxfp8_to_nvfp4_ag_kernel(
    codes_u8_ptr,
    scales_u8_ptr,
    out_u8_ptr,
    out_bf16_ptr,
    stride_c,
    stride_s,
    NUM_K_TILES: tl.constexpr,
    TILES_PER_CTA: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    SCALE_BF16_OFF: tl.constexpr,
    LAUNCH_PDL: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    k_tile = tl.program_id(1) * TILES_PER_CTA + tl.arange(0, TILES_PER_CTA)
    in_tile = k_tile < NUM_K_TILES
    if LAUNCH_PDL:
        tl.extra.cuda.gdc_wait()

    c_cols = k_tile[:, None] * 128 + tl.arange(0, 128)[None, :]
    codes_u8 = tl.load(
        codes_u8_ptr + row * stride_c + c_cols,
        mask=in_tile[:, None],
        other=0,
        eviction_policy="evict_first",
    )
    codes_f32 = codes_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32)

    s_cols = k_tile[:, None] * 4 + tl.arange(0, 4)[None, :]
    exp_u8 = tl.load(
        scales_u8_ptr + row * stride_s + s_cols,
        mask=in_tile[:, None],
        other=127,
        eviction_policy="evict_first",
    )
    exp_u32 = exp_u8.to(tl.uint32)
    scale_bits = tl.where(exp_u32 == 0, 0x00400000, exp_u32 << 23)
    mx_scale = scale_bits.to(tl.float32, bitcast=True)
    vals = tl.reshape(
        tl.reshape(codes_f32, [TILES_PER_CTA, 4, 32]) * mx_scale[:, :, None],
        [TILES_PER_CTA, 128],
    )

    packed_u8, scale_bf16 = _quantize_e2m1_block16(vals, TILES_PER_CTA)
    p_cols = k_tile[:, None] * 64 + tl.arange(0, 64)[None, :]
    tl.store(
        out_u8_ptr + row * ROW_BYTES + p_cols,
        packed_u8,
        mask=in_tile[:, None],
        eviction_policy="evict_first",
    )
    out_s_cols = SCALE_BF16_OFF + k_tile[:, None] * 8 + tl.arange(0, 8)[None, :]
    tl.store(
        out_bf16_ptr + row * (ROW_BYTES // 2) + out_s_cols,
        scale_bf16,
        mask=in_tile[:, None],
        eviction_policy="evict_first",
    )


@triton.jit
def _unpack_nvfp4_ag_to_mxfp8_kernel(
    packed_u8_ptr,
    packed_bf16_ptr,
    a1q_u8_ptr,
    a1q_scale_u8_ptr,
    stride_u8,
    NUM_K_TILES: tl.constexpr,
    TILES_PER_CTA: tl.constexpr,
    HIDDEN: tl.constexpr,
    SCALE_BF16_OFF: tl.constexpr,
    LAUNCH_PDL: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    k_tile = tl.program_id(1) * TILES_PER_CTA + tl.arange(0, TILES_PER_CTA)
    in_tile = k_tile < NUM_K_TILES
    if LAUNCH_PDL:
        tl.extra.cuda.gdc_wait()

    p_cols = k_tile[:, None] * 64 + tl.arange(0, 64)[None, :]
    packed = tl.load(
        packed_u8_ptr + row * stride_u8 + p_cols,
        mask=in_tile[:, None],
        other=0,
        eviction_policy="evict_first",
    )
    lo = _e2m1_inline(packed & 0x0F)
    hi = _e2m1_inline((packed >> 4) & 0x0F)
    vals_u = tl.interleave(lo, hi)

    s_cols = SCALE_BF16_OFF + k_tile[:, None] * 8 + tl.arange(0, 8)[None, :]
    scales_f32 = tl.load(
        packed_bf16_ptr + row * (stride_u8 // 2) + s_cols,
        mask=in_tile[:, None],
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    vals_g16 = tl.reshape(vals_u, [TILES_PER_CTA, 8, 16]) * scales_f32[:, :, None]
    vals_g32 = tl.reshape(vals_g16, [TILES_PER_CTA, 4, 32])

    mx_codes, mx_exp = mxfp8_quantize(vals_g32)
    c_cols = k_tile[:, None] * 128 + tl.arange(0, 128)[None, :]
    tl.store(
        a1q_u8_ptr + row * HIDDEN + c_cols,
        tl.reshape(mx_codes, [TILES_PER_CTA, 128]),
        mask=in_tile[:, None],
        eviction_policy="evict_first",
    )
    e_cols = k_tile[:, None] * 4 + tl.arange(0, 4)[None, :]
    tl.store(
        a1q_scale_u8_ptr + row * (HIDDEN // 32) + e_cols,
        mx_exp,
        mask=in_tile[:, None],
        eviction_policy="evict_first",
    )


def _pack_f32_to_nvfp4_ag_cpu(vals_f32: torch.Tensor) -> torch.Tensor:
    """Exact CPU reference matching `_quantize_e2m1_block16`."""
    rows, hidden = vals_f32.shape
    row_bytes = nvfp4_ag_row_bytes(hidden)
    out = torch.empty((rows, row_bytes), dtype=torch.uint8, device=vals_f32.device)
    if rows == 0:
        return out
    g = vals_f32.reshape(rows, hidden // _NVFP4_GROUP_SIZE, _NVFP4_GROUP_SIZE)
    amax = g.abs().amax(dim=-1)
    scale_bf16 = (amax / _E2M1_MAX).to(torch.bfloat16)
    scale_f32 = scale_bf16.to(torch.float32)
    inv_scale = torch.where(
        scale_f32 > 0.0, 1.0 / scale_f32.clamp_min(1e-38), torch.zeros_like(scale_f32)
    )
    q = g * inv_scale.unsqueeze(-1)
    aq = q.abs()
    mag = (
        (aq > 0.25).to(torch.uint8)
        + (aq >= 0.75).to(torch.uint8)
        + (aq > 1.25).to(torch.uint8)
        + (aq >= 1.75).to(torch.uint8)
        + (aq > 2.50).to(torch.uint8)
        + (aq >= 3.50).to(torch.uint8)
        + (aq > 5.00).to(torch.uint8)
    )
    sign = ((q.view(torch.int32) >> 28) & 0x8).to(torch.uint8)
    nib = torch.where(mag == 0, torch.zeros_like(mag), sign | mag).reshape(
        rows, hidden // 2, 2
    )
    out[:, : hidden // 2] = nib[..., 0] | (nib[..., 1] << 4)
    out.view(torch.bfloat16)[:, hidden // 4 :] = scale_bf16
    return out


def _dequant_nvfp4_ag_to_f32_cpu(packed: torch.Tensor, hidden: int) -> torch.Tensor:
    """Exact CPU reference decoding packed NVFP4 wire rows to `[M, H]` FP32."""
    rows = packed.shape[0]
    if rows == 0:
        return torch.empty((0, hidden), dtype=torch.float32, device=packed.device)
    table = torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=packed.device)
    p = packed[:, : hidden // 2]
    lo_nib = p & 0x0F
    hi_nib = (p >> 4) & 0x0F
    lo = table[(lo_nib & 0x07).to(torch.long)] * torch.where(
        (lo_nib & 0x08) != 0, -1.0, 1.0
    )
    hi = table[(hi_nib & 0x07).to(torch.long)] * torch.where(
        (hi_nib & 0x08) != 0, -1.0, 1.0
    )
    vals = torch.stack((lo, hi), dim=-1).reshape(
        rows, hidden // _NVFP4_GROUP_SIZE, _NVFP4_GROUP_SIZE
    )
    scales_f32 = packed.view(torch.bfloat16)[:, hidden // 4 :].to(torch.float32)
    return (vals * scales_f32.unsqueeze(-1)).reshape(rows, hidden)


def _normalize_mxfp8_scales_u8(scales: torch.Tensor, hidden: int) -> torch.Tensor:
    """View `[M, H//32]` uint8/e8m0 or `[M, H//128]` int32 scales as `[M, H//32]` u8."""
    rows = scales.shape[0]
    num_groups = hidden // _MXFP8_GROUP_SIZE
    row_bytes = scales.shape[1] * scales.element_size() if scales.ndim == 2 else -1
    if row_bytes != num_groups:
        raise ValueError(
            f"Expected {num_groups} UE8M0 scale bytes per row for hidden={hidden}, "
            f"got shape {tuple(scales.shape)} ({scales.dtype})"
        )
    s = scales if scales.is_contiguous() else scales.contiguous()
    return s.view(torch.uint8).reshape(rows, num_groups)


def _pdl_kwargs() -> tuple[bool, dict[str, bool]]:
    use_pdl = current_platform.is_arch_support_pdl()
    if use_pdl:
        return True, {"launch_pdl": True}
    if current_platform.is_cuda():
        return False, {"launch_pdl": False}
    return False, {}


def pack_bf16_to_nvfp4_ag(x: torch.Tensor) -> torch.Tensor:
    """Pack `[M, H]` BF16 rows into `[M, H * 5 // 8]` block-16 NVFP4 uint8."""
    assert x.ndim == 2 and x.dtype == torch.bfloat16
    src = x if x.stride(1) == 1 else x.contiguous()
    rows, hidden = src.shape
    row_bytes = nvfp4_ag_row_bytes(hidden)
    out = torch.empty((rows, row_bytes), dtype=torch.uint8, device=src.device)
    if rows == 0:
        return out
    if not src.is_cuda:
        return _pack_f32_to_nvfp4_ag_cpu(src.to(torch.float32))
    num_k_tiles = hidden // _TILE_ELEMS
    use_pdl, pdl_kw = _pdl_kwargs()
    grid = (rows, triton.cdiv(num_k_tiles, _TILES_PER_CTA))
    _pack_bf16_to_nvfp4_ag_kernel[grid](
        src,
        out,
        out.view(torch.bfloat16),
        src.stride(0),
        NUM_K_TILES=num_k_tiles,
        TILES_PER_CTA=_TILES_PER_CTA,
        ROW_BYTES=row_bytes,
        SCALE_BF16_OFF=hidden // 4,
        LAUNCH_PDL=use_pdl,
        num_warps=4,
        **pdl_kw,
    )
    return out


def pack_mxfp8_to_nvfp4_ag(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Fused 1-pass MXFP8 `(float8_e4m3fn, UE8M0)` -> `[M, H * 5 // 8]` NVFP4."""
    assert codes.ndim == 2 and codes.dtype == torch.float8_e4m3fn
    c = codes if codes.stride(1) == 1 else codes.contiguous()
    rows, hidden = c.shape
    row_bytes = nvfp4_ag_row_bytes(hidden)
    s_u8 = _normalize_mxfp8_scales_u8(scales, hidden)
    out = torch.empty((rows, row_bytes), dtype=torch.uint8, device=c.device)
    if rows == 0:
        return out
    if not c.is_cuda:
        exp_i32 = s_u8.to(torch.int32)
        scale_bits = torch.where(
            exp_i32 == 0,
            torch.full_like(exp_i32, 0x00400000),
            exp_i32 << 23,
        )
        mx_scale = scale_bits.view(torch.float32)
        vals = (
            c.to(torch.float32).reshape(
                rows, hidden // _MXFP8_GROUP_SIZE, _MXFP8_GROUP_SIZE
            )
            * mx_scale.unsqueeze(-1)
        ).reshape(rows, hidden)
        return _pack_f32_to_nvfp4_ag_cpu(vals)
    num_k_tiles = hidden // _TILE_ELEMS
    use_pdl, pdl_kw = _pdl_kwargs()
    grid = (rows, triton.cdiv(num_k_tiles, _TILES_PER_CTA))
    _pack_mxfp8_to_nvfp4_ag_kernel[grid](
        c.view(torch.uint8),
        s_u8,
        out,
        out.view(torch.bfloat16),
        c.stride(0),
        s_u8.stride(0),
        NUM_K_TILES=num_k_tiles,
        TILES_PER_CTA=_TILES_PER_CTA,
        ROW_BYTES=row_bytes,
        SCALE_BF16_OFF=hidden // 4,
        LAUNCH_PDL=use_pdl,
        num_warps=4,
        **pdl_kw,
    )
    return out


def unpack_nvfp4_ag_to_humming_mxfp8(
    packed: torch.Tensor, hidden: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 1-pass `[M, H * 5 // 8]` NVFP4 -> Humming MXFP8
    `(a1q [M, H] float8_e4m3fn, a1q_scale [M, H // 128] int32)`."""
    row_bytes = nvfp4_ag_row_bytes(hidden)
    assert (
        packed.ndim == 2
        and packed.dtype == torch.uint8
        and packed.shape[1] == row_bytes
    )
    src = packed if packed.is_contiguous() else packed.contiguous()
    rows = src.shape[0]
    a1q = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=src.device)
    a1q_scale = torch.empty(
        (rows, hidden // _TILE_ELEMS), dtype=torch.int32, device=src.device
    )
    if rows == 0:
        return a1q, a1q_scale
    if not src.is_cuda:
        vals = _dequant_nvfp4_ag_to_f32_cpu(src, hidden)
        groups = vals.reshape(rows, hidden // _MXFP8_GROUP_SIZE, _MXFP8_GROUP_SIZE)
        codes, exp_u8 = mxfp8_quantize_reference(groups)
        a1q.copy_(codes.reshape(rows, hidden))
        a1q_scale.view(torch.uint8).copy_(exp_u8)
        return a1q, a1q_scale
    num_k_tiles = hidden // _TILE_ELEMS
    use_pdl, pdl_kw = _pdl_kwargs()
    grid = (rows, triton.cdiv(num_k_tiles, _TILES_PER_CTA))
    _unpack_nvfp4_ag_to_mxfp8_kernel[grid](
        src,
        src.view(torch.bfloat16),
        a1q.view(torch.uint8),
        a1q_scale.view(torch.uint8),
        src.stride(0),
        NUM_K_TILES=num_k_tiles,
        TILES_PER_CTA=_TILES_PER_CTA,
        HIDDEN=hidden,
        SCALE_BF16_OFF=hidden // 4,
        LAUNCH_PDL=use_pdl,
        num_warps=4,
        **pdl_kw,
    )
    return a1q, a1q_scale
