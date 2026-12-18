# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dynamic MXFP8 activation quantization by the rule of Humming's
`process_input` and b12x's activation quantizer.

Each group of 32 values takes the UE8M0 scale
`2^ceil(log2(max(max|x| / 448, 1e-30)))`, rounded up on the FP32 bits of the
correctly rounded quotient, and E4M3 codes `x / scale` rounded to nearest.
Every fork kernel that hands MXFP8 activations to Humming or b12x (the RDMA
dispatch, the token-parallel rows, the gated activations, the grouped o_proj)
quantizes through `mxfp8_quantize`. Upstream `mxfp8_utils` rounds the scale
through `log2` instead.
"""

import torch

import vllm.envs as envs
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    MXFP8_VALUE_DTYPE,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

_GROUPS_PER_TILE = 16
_SWIZZLED_QUANT_WARMED_KEYS: set[tuple[int, int]] = set()


def _cuda_device_index(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    return torch.accelerator.current_device_index() if device.type == "cuda" else 0


def is_quantize_mxfp8_rows_swizzled_warmed(device: torch.device, k: int) -> bool:
    """Whether `_quantize_mxfp8_rows_swizzled_kernel` has already compiled on
    `device` for width `k` outside CUDA Graph capture."""
    return (_cuda_device_index(device), int(k)) in _SWIZZLED_QUANT_WARMED_KEYS


@triton.jit
def mxfp8_scale(amax):
    """UE8M0 exponent bytes and FP32 multipliers `1 / scale` of groups with
    maximum magnitude `amax`."""
    raw = tl.maximum(tl.math.div_rn(amax, 448.0), 1e-30)
    bits = (raw.to(tl.uint32, bitcast=True) + 0x007FFFFF) & 0x7F800000
    multiplier = tl.math.div_rn(1.0, bits.to(tl.float32, bitcast=True))
    return (bits >> 23).to(tl.uint8), multiplier


@triton.jit
def mxfp8_encode(x, multiplier):
    """E4M3 codes (uint8) of `x` at its group's `multiplier`."""
    return (x * multiplier).to(tl.float8e4nv).to(tl.uint8, bitcast=True)


@triton.jit
def mxfp8_quantize(x):
    """E4M3 codes (uint8, `x`'s shape) and UE8M0 exponent bytes (`x`'s shape
    without the last axis) of FP32 `x`, one group per last-axis row."""
    exponent, multiplier = mxfp8_scale(tl.max(tl.abs(x), axis=-1))
    return mxfp8_encode(x, tl.expand_dims(multiplier, -1)), exponent


def mxfp8_quantize_reference(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`mxfp8_quantize` in PyTorch: FP32 `x [..., 32]` to E4M3 codes
    (`float8_e4m3fn`, `x`'s shape) and UE8M0 exponent bytes (uint8, `[...]`)."""
    raw = torch.clamp_min(x.abs().amax(dim=-1) / 448.0, 1e-30)
    bits = (raw.view(torch.int32) + 0x007FFFFF) & 0x7F800000
    codes = (x / bits.view(torch.float32)[..., None]).to(MXFP8_VALUE_DTYPE)
    return codes, (bits >> 23).to(torch.uint8)


@triton.jit
def _quantize_mxfp8_rows_kernel(
    x_ptr,
    codes_ptr,
    scales_ptr,
    stride_x,
    stride_codes,
    stride_scales,
    NUM_GROUPS: tl.constexpr,
    GROUPS_PER_TILE: tl.constexpr,
    LAUNCH_PDL: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1) * GROUPS_PER_TILE + tl.arange(0, GROUPS_PER_TILE)
    in_row = group < NUM_GROUPS
    cols = group[:, None] * 32 + tl.arange(0, 32)[None, :]
    if LAUNCH_PDL:
        tl.extra.cuda.gdc_wait()
    x = tl.load(x_ptr + row * stride_x + cols, mask=in_row[:, None], other=0.0)
    codes, exponent = mxfp8_quantize(x.to(tl.float32))
    tl.store(codes_ptr + row * stride_codes + cols, codes, mask=in_row[:, None])
    tl.store(scales_ptr + row * stride_scales + group, exponent, mask=in_row)


def quantize_mxfp8_rows(
    x: torch.Tensor,
    codes: torch.Tensor | None = None,
    scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `x [T, H]` (BF16) to E4M3 codes `[T, H]` and UE8M0 exponent
    bytes `[T, H / 32]` (uint8, row-major; four groups to an int32 low byte
    first as Humming's group scales), into `codes` and `scales` when given."""
    rows, hidden = x.shape
    assert x.stride(1) == 1 and hidden % MXFP8_BLOCK_SIZE == 0
    num_groups = hidden // MXFP8_BLOCK_SIZE
    if codes is None:
        codes = torch.empty((rows, hidden), dtype=MXFP8_VALUE_DTYPE, device=x.device)
    if scales is None:
        scales = torch.empty((rows, num_groups), dtype=torch.uint8, device=x.device)
    assert codes.shape == (rows, hidden) and scales.shape == (rows, num_groups)
    assert scales.dtype == torch.uint8
    if rows == 0:
        return codes, scales
    if not x.is_cuda:
        groups = x.to(torch.float32).view(rows, num_groups, MXFP8_BLOCK_SIZE)
        group_codes, exponent = mxfp8_quantize_reference(groups)
        codes.copy_(group_codes.view(rows, hidden))
        scales.copy_(exponent)
        return codes, scales
    grid = (rows, triton.cdiv(num_groups, _GROUPS_PER_TILE))
    use_pdl = current_platform.is_arch_support_pdl()
    pdl_kwargs = (
        {"launch_pdl": True}
        if use_pdl
        else ({"launch_pdl": False} if current_platform.is_cuda() else {})
    )
    _quantize_mxfp8_rows_kernel[grid](
        x,
        codes.view(torch.uint8),
        scales,
        x.stride(0),
        codes.stride(0),
        scales.stride(0),
        NUM_GROUPS=num_groups,
        GROUPS_PER_TILE=_GROUPS_PER_TILE,
        LAUNCH_PDL=use_pdl,
        num_warps=4,
        **pdl_kwargs,
    )
    return codes, scales


@triton.jit
def _mxfp8_quantize_b12x_128(vals_f32, N_ROWS: tl.constexpr):
    """Bit-exact `b12x` MXFP8 quantization for `[N_ROWS, 128]` FP32 values.

    Matches `b12x._lib.intrinsics.pow2_ceil_ue8m0(amax * (1/448))` +
    `ue8m0_to_output_scale` with `amax == 0 -> sf = 127` bit-for-bit.
    Returns `(codes [N_ROWS, 128] uint8, sf [N_ROWS, 4] uint32)`.
    """
    vals_g = tl.reshape(vals_f32, [N_ROWS, 4, 32])
    amax = tl.max(tl.abs(vals_g), axis=-1)
    scaled = amax * (1.0 / 448.0)
    bits = scaled.to(tl.uint32, bitcast=True)
    mant = bits & 0x7FFFFF
    bits = tl.where(mant != 0, (bits + 0x800000) & 0x7F800000, bits)
    sf = (bits >> 23) & 0xFF
    sf = tl.where(amax == 0.0, 127, sf)
    inv_bits = tl.where((sf == 0) | (sf >= 255), 0, (254 - sf) << 23)
    inv_scale = inv_bits.to(tl.float32, bitcast=True)
    codes_g = (
        (vals_g * inv_scale[:, :, None]).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    )
    return tl.reshape(codes_g, [N_ROWS, 128]), sf


@triton.jit(do_not_specialize=["num_tokens", "m_pad", "stride_x"])
def _quantize_mxfp8_rows_swizzled_kernel(
    x_ptr,
    codes_ptr,
    scales_ptr,
    num_tokens,
    m_pad,
    stride_x,
    K: tl.constexpr,
    K_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    STRIDE_ALIGN8: tl.constexpr = False,
):
    """D26-B: Contiguous `BLOCK_M=8` BF16 -> MXFP8 `F8_128x4` row quantizer for
    standalone Prefill cuBLASLt linears.

    Eliminates unused `scale_rows` allocation/writes and separate M16 `zero_()`
    launches with `evict_first` on streaming BF16 input (0-ULP bit-exact to
    `b12x` `quantize_mxfp8_rows_cute`). When `STRIDE_ALIGN8` is set, callers
    pass `stride_x // 8` so Triton proves 16-byte alignment (`LDG.E.128`) even
    with `stride_x` in `do_not_specialize`.
    """
    pid_m = tl.program_id(0)
    pid_kt = tl.program_id(1)

    subs_per_tile: tl.constexpr = 128 // BLOCK_M
    subs_per_r4: tl.constexpr = 32 // BLOCK_M
    m_tile = pid_m // subs_per_tile
    sub = pid_m % subs_per_tile
    r4 = sub // subs_per_r4
    r32 = (sub % subs_per_r4) * BLOCK_M + tl.arange(0, BLOCK_M)
    rows = m_tile * 128 + r4 * 32 + r32
    valid_row = rows < num_tokens
    pad_row = rows < m_pad

    cols = pid_kt * 128 + tl.arange(0, 128)
    rows_i64 = rows.to(tl.int64)
    row_offs = (
        (rows_i64[:, None] * stride_x) * 8
        if STRIDE_ALIGN8
        else rows_i64[:, None] * stride_x
    )
    vals = tl.load(
        x_ptr + (row_offs + cols[None, :]),
        mask=valid_row[:, None],
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    codes, sf = _mxfp8_quantize_b12x_128(vals, BLOCK_M)
    tl.store(
        codes_ptr + (rows_i64[:, None] * K + cols[None, :]),
        codes,
        mask=pad_row[:, None],
        eviction_policy="evict_first",
    )
    scale_u8 = tl.where(pad_row[:, None], sf.to(tl.uint8), 127)
    k4 = tl.arange(0, 4)
    scale_base = (m_tile.to(tl.int64) * K_TILES + pid_kt) * 512 + r4 * 4
    scale_offs = scale_base + r32.to(tl.int64)[:, None] * 16 + k4[None, :]
    tl.store(scales_ptr + scale_offs, scale_u8)


def quantize_mxfp8_rows_swizzled(
    x: torch.Tensor,
    *,
    m_pad: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[m, k]` BF16 -> `([m_pad, k] float8_e4m3fn, [m_tiles*k_tiles*512] uint8)`
    in one contiguous `BLOCK_M=8` pass with zero `scale_rows` and native M16 zero-pad."""
    assert x.ndim == 2 and x.is_cuda and x.dtype == torch.bfloat16 and x.stride(1) == 1
    m, k = int(x.shape[0]), int(x.shape[1])
    assert k > 0 and (k % 128) == 0
    m_out = m if m_pad is None else int(m_pad)
    assert m_out >= m
    m_tiles = (m_out + 127) // 128 if m_out > 0 else 0
    k_tiles = k // 128
    codes_full = torch.empty((m_out, k), dtype=MXFP8_VALUE_DTYPE, device=x.device)
    scales_u8 = torch.empty(
        (m_tiles * k_tiles * 512,), dtype=torch.uint8, device=x.device
    )
    if m_out > 0:
        block_m = 8
        stride_x = int(x.stride(0))
        stride_align8 = (
            stride_x >= 0 and (stride_x % 8) == 0 and (x.data_ptr() % 16) == 0
        )
        stride_x_arg = stride_x // 8 if stride_align8 else stride_x
        _quantize_mxfp8_rows_swizzled_kernel[(m_tiles * (128 // block_m), k_tiles)](
            x,
            codes_full.view(torch.uint8),
            scales_u8,
            m,
            m_out,
            stride_x_arg,
            K=k,
            K_TILES=k_tiles,
            BLOCK_M=block_m,
            STRIDE_ALIGN8=stride_align8,
            num_warps=4,
        )
        if stride_align8 and not torch.cuda.is_current_stream_capturing():
            _SWIZZLED_QUANT_WARMED_KEYS.add((_cuda_device_index(x.device), k))
    return codes_full, scales_u8


@triton.jit(do_not_specialize=["num_tokens", "m_pad", "stride_x"])
def _silu_and_mul_mxfp8_swizzled_kernel(
    # VLLM_PREFILL_QUANT_FUSION
    x_ptr,
    codes_ptr,
    scales_ptr,
    num_tokens,
    m_pad,
    stride_x,
    N: tl.constexpr,
    PADDED_N: tl.constexpr,
    K_TILES: tl.constexpr,
    CLAMPED: tl.constexpr,
    LIMIT: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    BLOCK_M: tl.constexpr,
    STRIDE_ALIGN8: tl.constexpr = False,
):
    """Fused `SiluAndMul[WithClamp]` + `b12x` bit-exact MXFP8 quantization +
    `F8_128x4` swizzled UE8M0 scales + native OPT16 M16 zero-pad.

    Eliminates materializing and re-reading the `[M, N]` BF16 intermediate
    between `shared_experts.gate_up_proj` and `shared_experts.down_proj`.
    When `STRIDE_ALIGN8` is set, callers pass `stride_x // 8` so Triton proves
    16-byte alignment (`LDG.E.128`) even with `stride_x` in `do_not_specialize`.
    """
    pid_m = tl.program_id(0)
    pid_kt = tl.program_id(1)

    subs_per_tile: tl.constexpr = 128 // BLOCK_M
    subs_per_r4: tl.constexpr = 32 // BLOCK_M
    m_tile = pid_m // subs_per_tile
    sub = pid_m % subs_per_tile
    r4 = sub // subs_per_r4
    r32 = (sub % subs_per_r4) * BLOCK_M + tl.arange(0, BLOCK_M)
    rows = m_tile * 128 + r4 * 32 + r32
    valid_row = rows < num_tokens
    pad_row = rows < m_pad

    cols = pid_kt * 128 + tl.arange(0, 128)
    valid_col = cols < N
    load_mask = valid_row[:, None] & valid_col[None, :]
    rows_i64 = rows.to(tl.int64)
    row_offs = (
        (rows_i64[:, None] * stride_x) * 8
        if STRIDE_ALIGN8
        else rows_i64[:, None] * stride_x
    )
    a = tl.load(
        x_ptr + (row_offs + cols[None, :]),
        mask=load_mask,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    b = tl.load(
        x_ptr + (row_offs + (N + cols)[None, :]),
        mask=load_mask,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    if CLAMPED:
        gate = tl.minimum(a, LIMIT)
        up = tl.maximum(tl.minimum(b, LIMIT), -LIMIT)
        # Match `_C.silu_and_mul_with_clamp` / `_silu_and_mul_clamp_kernel`
        # exact rounding: `div_rn(gate, 1 + exp(-gate * alpha))` rounded to
        # BF16 before multiplying by `(up + beta)`.
        sigmoid_denom = 1.0 + tl.extra.cuda.libdevice.exp(-gate * ALPHA)
        activated = tl.math.div_rn(gate, sigmoid_denom).to(tl.bfloat16).to(tl.float32)
        out_f32 = activated * (up + BETA)
    else:
        out_f32 = (a * tl.sigmoid(a)) * b
    # Preserve the BF16 rounding boundary of unfused `act_and_mul_kernel`.
    # Padded columns (`N <= cols < PADDED_N`) stay 0.0 -> FP8 0 and UE8M0 127.
    val = tl.where(load_mask, out_f32.to(tl.bfloat16).to(tl.float32), 0.0)
    vals_g = tl.reshape(val, [BLOCK_M, 4, 32])
    amax = tl.max(tl.abs(vals_g), axis=-1)
    scaled = amax * (1.0 / 448.0)
    bits = scaled.to(tl.uint32, bitcast=True)
    mant = bits & 0x7FFFFF
    bits = tl.where(mant != 0, (bits + 0x800000) & 0x7F800000, bits)
    sf = (bits >> 23) & 0xFF
    sf = tl.where(amax == 0.0, 127, sf)
    inv_bits = tl.where((sf == 0) | (sf >= 255), 0, (254 - sf) << 23)
    inv_scale = inv_bits.to(tl.float32, bitcast=True)
    codes_g = (
        (vals_g * inv_scale[:, :, None]).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    )
    codes = tl.reshape(codes_g, [BLOCK_M, 128])
    tl.store(
        codes_ptr + (rows_i64[:, None] * PADDED_N + cols[None, :]),
        codes,
        mask=pad_row[:, None],
        eviction_policy="evict_first",
    )
    scale_u8 = tl.where(pad_row[:, None], sf.to(tl.uint8), 0)
    k4 = tl.arange(0, 4)
    scale_base = (m_tile.to(tl.int64) * K_TILES + pid_kt) * 512 + r4 * 4
    scale_offs = scale_base + r32.to(tl.int64)[:, None] * 16 + k4[None, :]
    tl.store(scales_ptr + scale_offs, scale_u8)


def silu_and_mul_mxfp8_swizzled(
    x: torch.Tensor,
    *,
    clamped: bool = False,
    limit: float = 0.0,
    alpha: float = 1.0,
    beta: float = 0.0,
    padded_width: int = 0,
):
    """Fused `SiluAndMul[WithClamp]` + `b12x` MXFP8 quantization with 1D
    `F8_128x4` swizzled UE8M0 scales (compatible with both `b12x.mm` on Decode
    and cuBLASLt `_try_cublas_mxfp8_prequantized` + OPT16 M16 zero-pad on Prefill).

    When `padded_width > 0` (e.g. TP8 shared experts `288 -> 384`), outputs
    zero-padded FP8 codes of width `padded_width` (multiple of 128) and
    `K_TILES = padded_width // 128` swizzled UE8M0 scales (UE8M0=127 on padded
    32-element groups) so `down_proj` can run directly on `padded_k_weight`.
    """
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    assert x.ndim == 2 and x.is_cuda and x.stride(1) == 1
    assert x.dtype == torch.bfloat16
    num_tokens, width2 = int(x.shape[0]), int(x.shape[1])
    assert width2 % 64 == 0
    n = width2 // 2
    padded_n = int(padded_width) if padded_width > 0 else n
    assert n % 32 == 0 and padded_n >= n and padded_n % 128 == 0
    k_tiles = padded_n // 128
    m_tiles = (num_tokens + 127) // 128 if num_tokens > 0 else 0
    m_pad = num_tokens
    min_pad_tokens = 1024 if envs.VLLM_PREFILL_POST_GEMM_QUANT else 4096
    if (
        num_tokens >= min_pad_tokens
        and (num_tokens % 16) != 0
        and not torch.compiler.is_compiling()
        and not torch.cuda.is_current_stream_capturing()
    ):
        from vllm.model_executor.kernels.linear.mxfp8.b12x import (
            _m16_zeropad_enabled,
        )

        if _m16_zeropad_enabled():
            m_pad = (num_tokens + 15) & ~15
    codes_full = torch.empty(
        (m_pad, padded_n), dtype=MXFP8_VALUE_DTYPE, device=x.device
    )
    scales_u8 = torch.empty(
        (m_tiles * k_tiles * 512,), dtype=torch.uint8, device=x.device
    )
    if num_tokens > 0:
        block_m = 8
        stride_x = int(x.stride(0))
        stride_align8 = (
            stride_x >= 0 and (stride_x % 8) == 0 and (x.data_ptr() % 16) == 0
        )
        stride_x_arg = stride_x // 8 if stride_align8 else stride_x
        _silu_and_mul_mxfp8_swizzled_kernel[(m_tiles * (128 // block_m), k_tiles)](
            x,
            codes_full.view(torch.uint8),
            scales_u8,
            num_tokens,
            m_pad,
            stride_x_arg,
            N=n,
            PADDED_N=padded_n,
            K_TILES=k_tiles,
            CLAMPED=clamped,
            LIMIT=float(limit),
            ALPHA=float(alpha),
            BETA=float(beta),
            BLOCK_M=block_m,
            STRIDE_ALIGN8=stride_align8,
            num_warps=4,
        )
    if m_pad > num_tokens:
        from vllm.model_executor.kernels.linear.mxfp8.b12x import (
            _attach_m16_padded_2d,
        )

        codes = codes_full[:num_tokens]
        _attach_m16_padded_2d(codes, codes_full, scales_clean=True)
    else:
        codes = codes_full
    return QuantizedActivation(
        data=codes,
        scale=scales_u8,
        orig_dtype=x.dtype,
        orig_shape=torch.Size((num_tokens, padded_n)),
        quant_key=kMxfp8Dynamic,
    )
