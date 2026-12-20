# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 CUDA-Graph-safe MXFP8-packed sequence-parallel all-gather helpers.

Under TP sequence parallelism, sharded AttnRes produces `[M_shard, H]` BF16
rows (14,336 B/row at H=7168). Quantizing locally before `sp_all_gather` packs
each row into contiguous `int32`:
  - `[0 : H)`                         FP8 E4M3 codes (7,168 B)
  - `[H : H + H // 32)`               row-major UE8M0 scales (224 B)
  - `[H + H // 32 : ... + 2 * extra)` optional BF16 tail (e.g. DSA `wkv_index`)

Total wire size is 7,392 B/row (`1848` int32, -48.4% vs BF16) for pure-MXFP8
consumers (KDA / MLP) and 7,392 + 2*wkv_dim B/row (e.g. 7,712 B for wkv_dim=160
or 7,776 B for wkv_dim=192, -46.2% / -45.8%) for DSA with exact BF16 `wkv_index`.
After `sp_all_gather(packed_i32)`, a single PDL Triton kernel unpacks the codes,
swizzles the `[M, H // 32]` UE8M0 scales into `F8_128x4` layout (with trailing
rows in `[M, ceil(M/128)*128)` filled with UE8M0 unity `127`), and optionally
extracts the BF16 tail.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
    _mxfp8_quantize_b12x_128,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    MXFP8_VALUE_DTYPE,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp8Dynamic,
)
from vllm.models.common.ops.sequence_parallel import sp_all_gather
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

_MXFP8_K_TILE = 128
_PACK_ALIGN_BYTES = 16
_UE8M0_UNITY_U8 = 127
_UE8M0_UNITY_I32 = 0x7F7F7F7F


def packed_mxfp8_row_bytes(hidden_size: int, extra_bf16_cols: int = 0) -> int:
    """Byte width of one packed MXFP8 (+ optional BF16 tail) row."""
    assert hidden_size > 0 and hidden_size % _MXFP8_K_TILE == 0, (
        f"packed MXFP8 requires hidden_size % 128 == 0, got {hidden_size}"
    )
    assert extra_bf16_cols >= 0 and extra_bf16_cols % 8 == 0, (
        f"packed MXFP8 extra_bf16_cols must be >=0 and % 8 == 0, got {extra_bf16_cols}"
    )
    row_bytes = hidden_size + (hidden_size // MXFP8_BLOCK_SIZE) + extra_bf16_cols * 2
    assert row_bytes % _PACK_ALIGN_BYTES == 0
    return row_bytes


def packed_mxfp8_i32_cols(hidden_size: int, extra_bf16_cols: int = 0) -> int:
    """Column count in `int32` elements for `sp_all_gather(packed_i32)`."""
    return packed_mxfp8_row_bytes(hidden_size, extra_bf16_cols) // 4


def _select_k_tiles_per_chunk(k_tiles: int) -> int:
    for candidate in (8, 4, 2, 1):
        if k_tiles % candidate == 0:
            return candidate
    return 1


@triton.jit(do_not_specialize=["stride_x"])
def _pack_mxfp8_rows_i32_kernel(
    x_ptr,
    packed_u8_ptr,
    stride_x,
    H: tl.constexpr,
    STRIDE_PACKED_U8: tl.constexpr,
    K_TILES_PER_CHUNK: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    """Quantize `[M, H]` BF16 -> packed `[M, STRIDE_PACKED_U8]` uint8
    (`codes [0:H)` + row-major UE8M0 `scales [H:H+H//32)`)."""
    row = tl.program_id(0).to(tl.int64)
    pid_kc = tl.program_id(1).to(tl.int64)
    CHUNK_COLS: tl.constexpr = K_TILES_PER_CHUNK * 128
    d = tl.max_contiguous(tl.arange(0, CHUNK_COLS), CHUNK_COLS)
    col_base = pid_kc * CHUNK_COLS

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    vals = tl.load(x_ptr + row * stride_x + col_base + d).to(tl.float32)
    codes, sf = _mxfp8_quantize_b12x_128(
        tl.reshape(vals, [K_TILES_PER_CHUNK, 128]), K_TILES_PER_CHUNK
    )
    row_u8_base = packed_u8_ptr + row * STRIDE_PACKED_U8
    tl.store(row_u8_base + col_base + d, tl.reshape(codes, [CHUNK_COLS]))

    kt_local = tl.arange(0, K_TILES_PER_CHUNK).to(tl.int64)
    k4 = tl.arange(0, 4).to(tl.int64)
    kt_base = pid_kc * K_TILES_PER_CHUNK
    tl.store(
        row_u8_base + H + (kt_base + kt_local[:, None]) * 4 + k4[None, :],
        sf.to(tl.uint8),
    )

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["num_tokens"])
def _unpack_sp_mxfp8_swizzled_kernel(
    packed_i32_ptr,
    codes_i32_ptr,
    scales_i32_ptr,
    extra_i32_ptr,
    num_tokens,
    STRIDE_PACKED_I32: tl.constexpr,
    H_I32: tl.constexpr,
    K_TILES: tl.constexpr,
    K_TILES_PER_CHUNK: tl.constexpr,
    CHUNK_I32: tl.constexpr,
    EXTRA_I32: tl.constexpr,
    BLOCK_EXTRA: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    """Unpack gathered `[>=M, STRIDE_PACKED_I32]` int32 rows into contiguous
    `codes [M, H]` FP8, `F8_128x4` swizzled UE8M0 `scales [m_tiles*K_TILES*512]`
    (filling `[M, m_tiles*128)` with UE8M0 unity `127`), and optional BF16 tail."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_kc = tl.program_id(1).to(tl.int64)

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    if pid_m >= num_tokens:
        m_tile_last = (tl.cast(num_tokens, tl.int64) - 1) // 128
        base_row = m_tile_last * 128
        local_r = tl.arange(0, 128).to(tl.int64)
        pad_mask = (base_row + local_r) >= num_tokens
        r4_p = local_r // 32
        r32_p = local_r % 32
        unity_i32 = tl.full((128,), 0x7F7F7F7F, dtype=tl.int32)
        kt_start = pid_kc * K_TILES_PER_CHUNK
        for kt_i in tl.static_range(K_TILES_PER_CHUNK):
            kt_abs = kt_start + kt_i
            offs = (m_tile_last * K_TILES + kt_abs) * 128 + r32_p * 4 + r4_p
            tl.store(scales_i32_ptr + offs, unity_i32, mask=pad_mask)
        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()
        return

    row_idx = pid_m
    packed_row_base = packed_i32_ptr + row_idx * STRIDE_PACKED_I32

    d_chunk = tl.max_contiguous(tl.arange(0, CHUNK_I32), CHUNK_I32)
    c_base = pid_kc * CHUNK_I32
    codes_chunk = tl.load(
        packed_row_base + c_base + d_chunk,
        eviction_policy="evict_first",
    )
    tl.store(codes_i32_ptr + row_idx * H_I32 + c_base + d_chunk, codes_chunk)

    kt_offs = pid_kc * K_TILES_PER_CHUNK + tl.arange(0, K_TILES_PER_CHUNK).to(tl.int64)
    sf_i32 = tl.load(
        packed_row_base + H_I32 + kt_offs,
        eviction_policy="evict_first",
    )
    m_tile = row_idx // 128
    r4 = (row_idx % 128) // 32
    r32 = row_idx % 32
    scale_i32_offs = (m_tile * K_TILES + kt_offs) * 128 + r32 * 4 + r4
    tl.store(scales_i32_ptr + scale_i32_offs, sf_i32)

    if EXTRA_I32 > 0:  # noqa: SIM102
        if pid_kc == 0:
            e_offs = tl.arange(0, BLOCK_EXTRA).to(tl.int64)
            e_mask = e_offs < EXTRA_I32
            e_vals = tl.load(
                packed_row_base + (H_I32 + K_TILES) + e_offs,
                mask=e_mask,
                other=0,
                eviction_policy="evict_first",
            )
            tl.store(
                extra_i32_ptr + row_idx * EXTRA_I32 + e_offs,
                e_vals,
                mask=e_mask,
            )

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()


def _pack_mxfp8_rows_cpu(
    x: torch.Tensor,
    packed_u8: torch.Tensor,
) -> None:
    """Exact CPU reference matching `_mxfp8_quantize_b12x_128`."""
    num_tokens, hidden_size = int(x.shape[0]), int(x.shape[1])
    vals_g = x.to(torch.float32).reshape(
        num_tokens, hidden_size // MXFP8_BLOCK_SIZE, MXFP8_BLOCK_SIZE
    )
    amax = vals_g.abs().amax(dim=-1)
    scaled = amax * (1.0 / 448.0)
    bits = scaled.view(torch.int32)
    mant = bits & 0x7FFFFF
    bits = torch.where(mant != 0, (bits + 0x800000) & 0x7F800000, bits)
    sf = ((bits >> 23) & 0xFF).to(torch.int32)
    sf = torch.where(amax == 0.0, torch.full_like(sf, _UE8M0_UNITY_U8), sf)
    inv_bits = torch.where(
        (sf == 0) | (sf >= 255), torch.zeros_like(sf), (254 - sf) << 23
    ).to(torch.int32)
    inv_scale = inv_bits.view(torch.float32)
    codes = (
        (vals_g * inv_scale[..., None])
        .to(MXFP8_VALUE_DTYPE)
        .view(torch.uint8)
        .reshape(num_tokens, hidden_size)
    )
    packed_u8[:, :hidden_size].copy_(codes)
    packed_u8[:, hidden_size : hidden_size + hidden_size // MXFP8_BLOCK_SIZE].copy_(
        sf.to(torch.uint8)
    )


def pack_mxfp8_rows_i32(
    x: torch.Tensor,
    *,
    extra_bf16_cols: int = 0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Quantize `[M, H]` BF16 -> contiguous `[M, packed_i32_cols]` int32."""
    assert x.ndim == 2 and x.stride(1) == 1 and x.dtype == torch.bfloat16
    num_tokens, hidden_size = int(x.shape[0]), int(x.shape[1])
    row_bytes = packed_mxfp8_row_bytes(hidden_size, extra_bf16_cols)
    packed_i32_cols = row_bytes // 4
    if out is None:
        packed_i32 = torch.empty(
            (num_tokens, packed_i32_cols), dtype=torch.int32, device=x.device
        )
    else:
        assert (
            out.shape == (num_tokens, packed_i32_cols)
            and out.dtype == torch.int32
            and out.is_contiguous()
            and out.device == x.device
        )
        packed_i32 = out
    if num_tokens == 0:
        return packed_i32
    packed_u8 = packed_i32.view(torch.uint8)
    if not x.is_cuda:
        _pack_mxfp8_rows_cpu(x, packed_u8)
        return packed_i32
    k_tiles = hidden_size // _MXFP8_K_TILE
    k_tiles_per_chunk = _select_k_tiles_per_chunk(k_tiles)
    num_k_chunks = k_tiles // k_tiles_per_chunk
    _pack_mxfp8_rows_i32_kernel[(num_tokens, num_k_chunks)](
        x,
        packed_u8,
        x.stride(0),
        H=hidden_size,
        STRIDE_PACKED_U8=row_bytes,
        K_TILES_PER_CHUNK=k_tiles_per_chunk,
        launch_pdl=current_platform.is_arch_support_pdl(),
        num_warps=4,
    )
    return packed_i32


def unpack_sp_mxfp8_swizzled(
    gathered_i32: torch.Tensor,
    num_tokens: int,
    hidden_size: int,
    orig_dtype: torch.dtype,
    *,
    extra_bf16_cols: int = 0,
) -> tuple[QuantizedActivation, torch.Tensor | None]:
    """Unpack gathered `[>=M, packed_i32_cols]` int32 rows into
    `(QuantizedActivation(kMxfp8Dynamic), extra_bf16 | None)` with 1D
    `F8_128x4` swizzled UE8M0 scales."""
    assert (
        gathered_i32.ndim == 2
        and gathered_i32.dtype == torch.int32
        and gathered_i32.is_contiguous()
    ), (
        "unpack_sp_mxfp8_swizzled expects contiguous 2D int32 tensor, "
        f"got shape={tuple(gathered_i32.shape)}, dtype={gathered_i32.dtype}"
    )
    packed_i32_cols = packed_mxfp8_i32_cols(hidden_size, extra_bf16_cols)
    assert gathered_i32.shape[1] == packed_i32_cols, (
        f"gathered_i32 width {gathered_i32.shape[1]} != expected {packed_i32_cols}"
    )
    assert 0 <= num_tokens <= gathered_i32.shape[0], (
        f"num_tokens={num_tokens} out of range for gathered rows "
        f"{gathered_i32.shape[0]}"
    )

    k_tiles = hidden_size // _MXFP8_K_TILE
    m_tiles = (num_tokens + 127) // 128 if num_tokens > 0 else 0
    codes = torch.empty(
        (num_tokens, hidden_size), dtype=MXFP8_VALUE_DTYPE, device=gathered_i32.device
    )
    scales_u8 = torch.empty(
        (m_tiles * k_tiles * 512,), dtype=torch.uint8, device=gathered_i32.device
    )
    extra_out = (
        torch.empty(
            (num_tokens, extra_bf16_cols), dtype=orig_dtype, device=gathered_i32.device
        )
        if extra_bf16_cols > 0
        else None
    )

    if num_tokens > 0:
        if not gathered_i32.is_cuda:
            scale_cols = hidden_size // MXFP8_BLOCK_SIZE
            gathered_u8 = gathered_i32[:num_tokens].view(torch.uint8)
            codes.view(torch.uint8).copy_(gathered_u8[:, :hidden_size])
            sf_padded = torch.full(
                (m_tiles * 128, scale_cols),
                _UE8M0_UNITY_U8,
                dtype=torch.uint8,
                device=gathered_i32.device,
            )
            sf_padded[:num_tokens].copy_(
                gathered_u8[:, hidden_size : hidden_size + scale_cols]
            )
            scales_swizzled = (
                sf_padded.view(m_tiles, 4, 32, k_tiles, 4)
                .permute(0, 3, 2, 1, 4)
                .contiguous()
                .view(-1)
            )
            scales_u8.copy_(scales_swizzled)
            if extra_out is not None:
                extra_out.view(torch.uint8).copy_(
                    gathered_u8[:, hidden_size + scale_cols :]
                )
        else:
            k_tiles_per_chunk = _select_k_tiles_per_chunk(k_tiles)
            num_k_chunks = k_tiles // k_tiles_per_chunk
            chunk_i32 = k_tiles_per_chunk * 32
            extra_i32 = (extra_bf16_cols * 2) // 4
            block_extra = triton.next_power_of_2(extra_i32) if extra_i32 > 0 else 1
            has_pad_cta = m_tiles * 128 > num_tokens
            grid_m = num_tokens + (1 if has_pad_cta else 0)
            _unpack_sp_mxfp8_swizzled_kernel[(grid_m, num_k_chunks)](
                gathered_i32,
                codes.view(torch.int32),
                scales_u8.view(torch.int32),
                extra_out.view(torch.int32) if extra_out is not None else None,
                num_tokens,
                STRIDE_PACKED_I32=packed_i32_cols,
                H_I32=hidden_size // 4,
                K_TILES=k_tiles,
                K_TILES_PER_CHUNK=k_tiles_per_chunk,
                CHUNK_I32=chunk_i32,
                EXTRA_I32=extra_i32,
                BLOCK_EXTRA=block_extra,
                launch_pdl=current_platform.is_arch_support_pdl(),
                num_warps=4,
            )

    quant_act = QuantizedActivation(
        data=codes,
        scale=scales_u8,
        orig_dtype=orig_dtype,
        orig_shape=torch.Size((num_tokens, hidden_size)),
        quant_key=kMxfp8Dynamic,
    )
    return quant_act, extra_out


def sp_all_gather_packed_mxfp8(
    packed_i32: torch.Tensor,
    num_tokens: int,
    hidden_size: int,
    orig_dtype: torch.dtype,
    *,
    extra_bf16_cols: int = 0,
    all_gather_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[QuantizedActivation, torch.Tensor | None]:
    """All-gather packed `[M_shard, packed_i32_cols]` int32 rows across TP and
    unpack + `F8_128x4` swizzle into `(QuantizedActivation, extra_bf16 | None)`."""
    gather = sp_all_gather if all_gather_fn is None else all_gather_fn
    gathered_i32 = gather(packed_i32)
    return unpack_sp_mxfp8_swizzled(
        gathered_i32,
        num_tokens,
        hidden_size,
        orig_dtype,
        extra_bf16_cols=extra_bf16_cols,
    )
