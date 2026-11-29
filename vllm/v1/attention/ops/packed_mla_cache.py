# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cache writers for the packed MLA rows FlashInfer's SM120 sparse MLA reads.

NVFP4 (`nvfp4_ds_mla`): a 512-wide latent is stored as 256 bytes of E2M1
pairs (low nibble = even element) and 32 E4M3 block-16 scales in element
order; a RoPE key follows as BF16 (GLM DSA: 416 B rows, GLM-5.3 NoPE: 288 B
rows). A value is `E2M1 * scale * global_scale`; writer and reader use a
global scale of 1, so the block scales cover |x| up to 2688.

MXFP6 (`mxfp6_ds_mla`, NoPE latents): 512 E2M3 codes, element i at bits
[6i, 6i + 6) of a little-endian stream (384 B), then 16 E8M0 block-32 scales
(400 B rows). Its storage error is close to the FP8 row's (2.8% vs 2.6% RMS
on Gaussian latents; NVFP4 9.5%).

Latents are stored in an orthonormal Hadamard basis (`latent_rotation`),
which the attention layer absorbs into its up-projections.
"""

import functools

import torch

from vllm.triton_utils import tl, triton

NVFP4_MLA_LATENT_BYTES = 288
MXFP6_MLA_LATENT_BYTES = 400


@functools.cache
def latent_rotation(dim: int, device: torch.device) -> torch.Tensor:
    """FP32 orthonormal Sylvester Hadamard `[dim, dim]` basis for packed latents.
    Spreading every channel over all blocks of 16 keeps an outlier channel from
    flattening its block's other values to the E2M1 grid's zero."""
    h = torch.ones(1, 1, dtype=torch.float32, device=device)
    while h.shape[0] < dim:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
    assert h.shape[0] == dim
    return h * dim**-0.5


def packed_mla_row_bytes(kv_cache_dtype: str, rope_dim: int) -> int:
    if kv_cache_dtype == "mxfp6_ds_mla":
        assert rope_dim == 0, "MXFP6 rows hold NoPE latents"
        return MXFP6_MLA_LATENT_BYTES
    assert kv_cache_dtype == "nvfp4_ds_mla"
    return NVFP4_MLA_LATENT_BYTES + 2 * rope_dim


@triton.jit
def _write_nvfp4_mla_rows(
    kv_ptr,
    kv_stride,
    pe_ptr,
    pe_stride,
    cache_ptr,
    block_stride,
    slot_ptr,
    block_size,
    KV_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
):
    tok = tl.program_id(0)
    slot = tl.load(slot_ptr + tok).to(tl.int64)
    if slot < 0:
        return
    row = (
        cache_ptr
        + (slot // block_size) * block_stride
        + (slot % block_size) * (KV_DIM // 2 + KV_DIM // 16 + 2 * ROPE_DIM)
    )
    x = tl.load(kv_ptr + tok * kv_stride + tl.arange(0, KV_DIM)).to(tl.float32)
    x = tl.reshape(x, (KV_DIM // 16, 16))
    amax = tl.max(tl.abs(x), axis=1, keep_dims=True)
    # sf = e4m3(max(amax / 6, 2^-9)), round to nearest; a block of zeros keeps
    # the smallest subnormal scale and encodes zeros.
    sf8 = tl.maximum(amax * (1.0 / 6.0), 0.001953125).to(tl.float8e4nv)
    q = tl.reshape(x * (1.0 / sf8.to(tl.float32)), (KV_DIM // 2, 2))
    even, odd = tl.split(q)
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 t; .reg .b32 w;"
        " cvt.rn.satfinite.e2m1x2.f32 t, $2, $1;"
        " mov.b32 w, {t, t, t, t}; and.b32 $0, w, 255; }",
        "=r,f,f",
        [even, odd],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)
    tl.store(row + tl.arange(0, KV_DIM // 2), packed)
    tl.store(
        row + KV_DIM // 2 + tl.arange(0, KV_DIM // 16),
        tl.reshape(sf8, (KV_DIM // 16,)).to(tl.uint8, bitcast=True),
    )
    if ROPE_DIM > 0:
        pe = tl.load(pe_ptr + tok * pe_stride + tl.arange(0, ROPE_DIM))
        rope = (row + KV_DIM // 2 + KV_DIM // 16).to(tl.pointer_type(tl.bfloat16))
        tl.store(rope + tl.arange(0, ROPE_DIM), pe.to(tl.bfloat16))


def write_nvfp4_mla_cache(
    kv_c: torch.Tensor,  # [num_tokens, 512]
    k_pe: torch.Tensor,  # [num_tokens, rope_dim]; rope_dim may be 0
    kv_cache: torch.Tensor,  # [num_blocks, block_size, row_bytes] uint8
    slot_mapping: torch.Tensor,  # [num_tokens]; negative slots are skipped
    rotation: torch.Tensor | None = None,  # FP32 [512, 512]: stores kv_c @ R
) -> None:
    # kv_c may carry padded rows past the scheduled tokens (CUDA graphs).
    num_tokens, kv_dim = slot_mapping.numel(), kv_c.shape[1]
    rope_dim = k_pe.shape[-1]
    row_bytes = packed_mla_row_bytes("nvfp4_ds_mla", rope_dim)
    assert kv_dim == 512 and kv_c.stride(1) == 1 and kv_c.shape[0] >= num_tokens
    assert rope_dim == 0 or k_pe.stride(-1) == 1
    assert kv_cache.dtype == torch.uint8
    assert kv_cache.shape[2] == row_bytes and kv_cache.stride(1) == row_bytes
    if num_tokens == 0:
        return
    if rotation is not None:
        kv_c = torch.matmul(kv_c[:num_tokens].float(), rotation)
    _write_nvfp4_mla_rows[(num_tokens,)](
        kv_c,
        kv_c.stride(0),
        k_pe,
        k_pe.stride(0) if rope_dim else 0,
        kv_cache,
        kv_cache.stride(0),
        slot_mapping,
        kv_cache.shape[1],
        KV_DIM=kv_dim,
        ROPE_DIM=rope_dim,
        num_warps=4,
    )


@triton.jit
def _write_mxfp6_mla_rows(
    kv_ptr,
    kv_stride,
    cache_ptr,
    block_stride,
    slot_ptr,
    block_size,
    KV_DIM: tl.constexpr,
):
    tok = tl.program_id(0)
    slot = tl.load(slot_ptr + tok).to(tl.int64)
    if slot < 0:
        return
    row = (
        cache_ptr
        + (slot // block_size) * block_stride
        + (slot % block_size) * (KV_DIM * 6 // 8 + KV_DIM // 32)
    )
    x = tl.load(kv_ptr + tok * kv_stride + tl.arange(0, KV_DIM)).to(tl.float32)
    x = tl.reshape(x, (KV_DIM // 32, 32))
    amax = tl.max(tl.abs(x), axis=1, keep_dims=True)
    # Smallest k with amax <= 7.5 * 2^k = 1.875 * 2^(k + 2), read off the FP32
    # bits of amax = 1.f * 2^E: k = E - 2, plus one when f > 1.875 (exact; a
    # zero block gets the smallest scale).
    bits = amax.to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) - 129 + ((bits & 0x7FFFFF) > 0x700000).to(tl.int32)
    exponent = tl.minimum(tl.maximum(exponent, -126), 126)
    inv_scale = ((127 - exponent) << 23).to(tl.float32, bitcast=True)
    a = tl.minimum(tl.abs(x) * inv_scale, 7.5)
    # Round to the E2M3 grid: steps of 1/8 below 2, 1/4 below 4, 1/2 above.
    step = tl.where(a < 2.0, 0.125, tl.where(a < 4.0, 0.25, 0.5))
    r = tl.minimum(tl.floor(a / step + 0.5) * step, 7.5)
    field = tl.where(r < 1.0, 0, tl.where(r < 2.0, 1, tl.where(r < 4.0, 2, 3)))
    unit = tl.where(field == 3, 0.25, tl.where(field == 2, 0.5, 1.0))
    mantissa = tl.where(field == 0, r * 8.0, (r * unit - 1.0) * 8.0)
    code = (field << 3) | (mantissa + 0.5).to(tl.int32)
    code = tl.where(x < 0.0, code | 32, code)
    # Element 4q + j occupies bits [6j, 6j + 6) of bytes 3q .. 3q + 2.
    even, odd = tl.split(tl.reshape(code, (KV_DIM // 4, 2, 2)))
    c0, c2 = tl.split(even)
    c1, c3 = tl.split(odd)
    bits = c0 | (c1 << 6) | (c2 << 12) | (c3 << 18)
    quad = tl.arange(0, KV_DIM // 4) * 3
    tl.store(row + quad, (bits & 255).to(tl.uint8))
    tl.store(row + quad + 1, ((bits >> 8) & 255).to(tl.uint8))
    tl.store(row + quad + 2, ((bits >> 16) & 255).to(tl.uint8))
    tl.store(
        row + KV_DIM * 6 // 8 + tl.arange(0, KV_DIM // 32),
        tl.reshape(exponent + 127, (KV_DIM // 32,)).to(tl.uint8),
    )


def write_mxfp6_mla_cache(
    kv_c: torch.Tensor,  # [num_tokens, 512]
    kv_cache: torch.Tensor,  # [num_blocks, block_size, 400] uint8
    slot_mapping: torch.Tensor,  # [num_tokens]; negative slots are skipped
    rotation: torch.Tensor | None = None,  # FP32 [512, 512]: stores kv_c @ R
) -> None:
    num_tokens, kv_dim = slot_mapping.numel(), kv_c.shape[1]
    assert kv_dim == 512 and kv_c.stride(1) == 1 and kv_c.shape[0] >= num_tokens
    assert kv_cache.dtype == torch.uint8
    assert kv_cache.shape[2] == MXFP6_MLA_LATENT_BYTES
    assert kv_cache.stride(1) == MXFP6_MLA_LATENT_BYTES
    if num_tokens == 0:
        return
    if rotation is not None:
        kv_c = torch.matmul(kv_c[:num_tokens].float(), rotation)
    _write_mxfp6_mla_rows[(num_tokens,)](
        kv_c,
        kv_c.stride(0),
        kv_cache,
        kv_cache.stride(0),
        slot_mapping,
        kv_cache.shape[1],
        KV_DIM=kv_dim,
        num_warps=4,
    )
