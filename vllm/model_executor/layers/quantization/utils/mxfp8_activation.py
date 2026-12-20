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
from vllm.triton_utils import tl, tldevice, triton

_GROUPS_PER_TILE = 16
_SWIZZLED_QUANT_WARMED_KEYS: set[tuple[int, int]] = set()
_SITU_SWIZZLED_WARMED_KEYS: set[tuple[int, int, int, bool]] = set()
_GATE_SIGMOID_SWIZZLED_WARMED_KEYS: set[tuple[int, int]] = set()


def _cuda_device_index(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    return torch.accelerator.current_device_index() if device.type == "cuda" else 0


def is_quantize_mxfp8_rows_swizzled_warmed(device: torch.device, k: int) -> bool:
    """Whether `_quantize_mxfp8_rows_swizzled_kernel` has already compiled on
    `device` for width `k` outside CUDA Graph capture."""
    return (_cuda_device_index(device), int(k)) in _SWIZZLED_QUANT_WARMED_KEYS


def is_situ_and_mul_mxfp8_swizzled_warmed(
    device: torch.device,
    n: int,
    padded_n: int,
    has_linear_beta: bool,
) -> bool:
    """Whether `_situ_and_mul_mxfp8_swizzled_kernel` has already compiled on
    `device` for `(n, padded_n, has_linear_beta)` outside CUDA Graph capture."""
    return (
        _cuda_device_index(device),
        int(n),
        int(padded_n),
        bool(has_linear_beta),
    ) in _SITU_SWIZZLED_WARMED_KEYS


def is_gate_sigmoid_mul_mxfp8_swizzled_warmed(device: torch.device, k: int) -> bool:
    """Whether `_gate_sigmoid_mul_mxfp8_swizzled_kernel` has already compiled
    on `device` for width `k` outside CUDA Graph capture."""
    return (_cuda_device_index(device), int(k)) in _GATE_SIGMOID_SWIZZLED_WARMED_KEYS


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


def quantize_mxfp8_rows_swizzled_into(
    x: torch.Tensor,
    codes_out: torch.Tensor,
    scales_out: torch.Tensor,
    *,
    m_pad: int | None = None,
) -> None:
    """Quantize `[m, k]` BF16 -> pre-allocated `codes_out [m_pad, k]` and
    `scales_out [m_tiles * k_tiles * 512]` in one `BLOCK_M=8` pass."""
    assert x.ndim == 2 and x.is_cuda and x.dtype == torch.bfloat16 and x.stride(1) == 1
    m, k = int(x.shape[0]), int(x.shape[1])
    assert k > 0 and (k % 128) == 0
    m_out = m if m_pad is None else int(m_pad)
    assert m_out >= m
    if m_out == 0:
        return
    m_tiles = (m_out + 127) // 128
    k_tiles = k // 128
    assert codes_out.shape == (m_out, k) and codes_out.is_contiguous()
    assert scales_out.numel() == m_tiles * k_tiles * 512 and scales_out.is_contiguous()
    block_m = 8
    stride_x = int(x.stride(0))
    stride_align8 = (
        stride_x >= 0 and (stride_x % 8) == 0 and (x.data_ptr() % 16) == 0
    )
    stride_x_arg = stride_x // 8 if stride_align8 else stride_x
    _quantize_mxfp8_rows_swizzled_kernel[(m_tiles * (128 // block_m), k_tiles)](
        x,
        codes_out.view(torch.uint8),
        scales_out,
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


def quantize_mxfp8_rows_swizzled(
    x: torch.Tensor,
    *,
    m_pad: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[m, k]` BF16 -> `([m_pad, k] float8_e4m3fn,
    [m_tiles * k_tiles * 512] uint8)` in one `BLOCK_M=8` pass with zero
    `scale_rows` and native M16 zero-pad."""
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
        quantize_mxfp8_rows_swizzled_into(x, codes_full, scales_u8, m_pad=m_out)
    return codes_full, scales_u8


def quantize_mxfp8_rows_swizzled_activation(
    x: torch.Tensor,
    *,
    min_pad_tokens: int | None = None,
):
    """Quantize `[m, k]` BF16 -> `QuantizedActivation` (`kMxfp8Dynamic`) with
    1D `F8_128x4` swizzled UE8M0 scales and OPT16 M16 zero-pad."""
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    m, k = int(x.shape[0]), int(x.shape[1])
    m_pad = _resolve_m16_pad(m, min_pad_tokens=min_pad_tokens)
    codes_full, scales_u8 = quantize_mxfp8_rows_swizzled(x, m_pad=m_pad)
    if m_pad > m:
        from vllm.model_executor.kernels.linear.mxfp8.b12x import (
            _attach_m16_padded_2d,
        )

        codes = codes_full[:m]
        _attach_m16_padded_2d(codes, codes_full, scales_clean=True)
    else:
        codes = codes_full
    return QuantizedActivation(
        data=codes,
        scale=scales_u8,
        orig_dtype=x.dtype,
        orig_shape=torch.Size((m, k)),
        quant_key=kMxfp8Dynamic,
    )


def quantize_mxfp8_rows_swizzled_with_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    stripe_rows: int = 4096,
):
    """L2-striped BF16 `F.linear(x, weight)` + MXFP8 `F8_128x4` swizzled
    quantization of `x` in 128-row-aligned stripes.

    Each stripe (default 4096 rows = 58.7 MB at H=7168) fits inside SM120's
    128 MB L2 cache: running the narrow BF16 GEMM (`wkv_index`) first pulls
    the stripe into L2, and the immediately following `evict_first` MXFP8
    quantizer reads it back at L2 bandwidth with zero extra HBM BF16 reads
    and 0-ULP bit-exact output.
    """
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    assert x.ndim == 2 and x.is_cuda and x.dtype == torch.bfloat16 and x.stride(1) == 1
    assert weight.ndim == 2 and weight.shape[1] == x.shape[1]
    assert stripe_rows > 0 and (stripe_rows % 128) == 0
    m, k = int(x.shape[0]), int(x.shape[1])
    n_out = int(weight.shape[0])
    assert k > 0 and (k % 128) == 0
    m_pad = _resolve_m16_pad(m)
    m_tiles = (m_pad + 127) // 128 if m_pad > 0 else 0
    k_tiles = k // 128
    codes_full = torch.empty((m_pad, k), dtype=MXFP8_VALUE_DTYPE, device=x.device)
    scales_u8 = torch.empty(
        (m_tiles * k_tiles * 512,), dtype=torch.uint8, device=x.device
    )
    linear_out = torch.empty((m, n_out), dtype=x.dtype, device=x.device)
    if m > 0:
        w_t = weight.t()
        for m0 in range(0, m, stripe_rows):
            m1 = min(m, m0 + stripe_rows)
            sm = m1 - m0
            sm_pad = m_pad - m0 if m1 == m else sm
            t0 = m0 // 128
            t1 = (m0 + sm_pad + 127) // 128
            x_s = x[m0:m1]
            torch.mm(x_s, w_t, out=linear_out[m0:m1])
            quantize_mxfp8_rows_swizzled_into(
                x_s,
                codes_full[m0 : m0 + sm_pad],
                scales_u8[t0 * k_tiles * 512 : t1 * k_tiles * 512],
                m_pad=sm_pad,
            )
    if m_pad > m:
        from vllm.model_executor.kernels.linear.mxfp8.b12x import (
            _attach_m16_padded_2d,
        )

        codes = codes_full[:m]
        _attach_m16_padded_2d(codes, codes_full, scales_clean=True)
    else:
        codes = codes_full
    q_act = QuantizedActivation(
        data=codes,
        scale=scales_u8,
        orig_dtype=x.dtype,
        orig_shape=torch.Size((m, k)),
        quant_key=kMxfp8Dynamic,
    )
    return q_act, linear_out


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


def _resolve_m16_pad(
    num_tokens: int,
    *,
    min_pad_tokens: int | None = None,
) -> int:
    pad_floor = (
        int(min_pad_tokens)
        if min_pad_tokens is not None
        else (1024 if envs.VLLM_PREFILL_POST_GEMM_QUANT else 4096)
    )
    if (
        num_tokens >= pad_floor
        and (num_tokens % 16) != 0
        and not torch.compiler.is_compiling()
    ):
        from vllm.forward_context import in_cudagraph_capture_or_warmup
        from vllm.model_executor.kernels.linear.mxfp8.b12x import (
            _m16_zeropad_enabled,
        )

        if not in_cudagraph_capture_or_warmup() and _m16_zeropad_enabled():
            return (num_tokens + 15) & ~15
    return num_tokens


def quantize_mxfp8_activation_swizzled(x: torch.Tensor):
    """Quantize `[M, K]` BF16 once into a `QuantizedActivation(kMxfp8Dynamic)`
    with 1D `F8_128x4` swizzled UE8M0 scales and OPT16 M16 zero-pad, ready to
    share across multiple `b12x` / cuBLASLt MXFP8 linear consumers."""
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    num_tokens, k = int(x.shape[0]), int(x.shape[1])
    m_pad = _resolve_m16_pad(num_tokens)
    codes_full, scales_u8 = quantize_mxfp8_rows_swizzled(x, m_pad=m_pad)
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
        orig_shape=torch.Size((num_tokens, k)),
        quant_key=kMxfp8Dynamic,
    )


def mxfp8_quantize_b12x_swizzled_reference(
    x: torch.Tensor,
    *,
    padded_width: int = 0,
    m_pad: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU/PyTorch reference matching `_mxfp8_quantize_b12x_128` + `F8_128x4`
    1D swizzled UE8M0 scale layout (`[m_tiles * k_tiles * 512] uint8`)."""
    assert x.ndim == 2
    num_tokens, width = int(x.shape[0]), int(x.shape[1])
    padded_n = int(padded_width) if padded_width > 0 else width
    assert width % MXFP8_BLOCK_SIZE == 0 and padded_n >= width and padded_n % 128 == 0
    m_out = num_tokens if m_pad is None else int(m_pad)
    assert m_out >= num_tokens
    m_tiles = (m_out + 127) // 128 if m_out > 0 else 0
    k_tiles = padded_n // 128

    vals = torch.zeros((m_tiles * 128, padded_n), dtype=torch.float32, device=x.device)
    if num_tokens > 0:
        vals[:num_tokens, :width] = x.to(torch.float32)

    vals_g = vals.view(m_tiles * 128, padded_n // 32, 32)
    amax = vals_g.abs().amax(dim=-1)
    scaled = amax * (1.0 / 448.0)
    bits = scaled.view(torch.int32)
    mant = bits & 0x7FFFFF
    bits = torch.where(mant != 0, (bits + 0x800000) & 0x7F800000, bits)
    sf = ((bits >> 23) & 0xFF).to(torch.int32)
    sf = torch.where(amax == 0.0, torch.full_like(sf, 127), sf)
    inv_bits = torch.where(
        (sf == 0) | (sf >= 255), torch.zeros_like(sf), (254 - sf) << 23
    ).to(torch.int32)
    inv_scale = inv_bits.view(torch.float32)
    codes_all = (vals_g * inv_scale[..., None]).to(MXFP8_VALUE_DTYPE).view(-1, padded_n)
    codes = codes_all[:m_out].contiguous()

    sf_u8 = sf.to(torch.uint8)
    if m_tiles * 128 > m_out:
        sf_u8[m_out:] = 127
    # F8_128x4 swizzle: (m_tiles, 4 [r4], 32 [r32], k_tiles, 4 [k4])
    # -> (m_tiles, k_tiles, 32 [r32], 4 [r4], 4 [k4]) flattened to 1D.
    scales_swizzled = (
        sf_u8.view(m_tiles, 4, 32, k_tiles, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(-1)
    )
    return codes, scales_swizzled


def situ_and_mul_mxfp8_swizzled_reference(
    x: torch.Tensor,
    *,
    beta: float = 1.0,
    linear_beta: float | None = None,
    padded_width: int = 0,
    m_pad: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch reference for `situ_and_mul_mxfp8_swizzled`."""
    d = x.shape[-1] // 2
    a = x[..., :d].float()
    b = x[..., d:].float()
    gate = float(beta) * torch.tanh(a / float(beta)) * torch.sigmoid(a)
    up = (
        float(linear_beta) * torch.tanh(b / float(linear_beta))
        if linear_beta is not None
        else b
    )
    out = (gate * up).to(torch.bfloat16)
    return mxfp8_quantize_b12x_swizzled_reference(
        out, padded_width=padded_width, m_pad=m_pad
    )


def gate_sigmoid_mul_mxfp8_swizzled_reference(
    attn_out: torch.Tensor,
    gate: torch.Tensor,
    *,
    m_pad: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch reference for `gate_sigmoid_mul_mxfp8_swizzled`."""
    out = (attn_out.float() * torch.sigmoid(gate.float())).to(torch.bfloat16)
    return mxfp8_quantize_b12x_swizzled_reference(out, m_pad=m_pad)


def rms_norm_gated_mxfp8_swizzled_reference(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    *,
    activation: str = "sigmoid",
    m_pad: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch reference for `rms_norm_gated_mxfp8_swizzled`."""
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    y = xf * rstd * weight.float()
    gf = g.float()
    if activation in ("silu", "swish"):
        y = y * gf * torch.sigmoid(gf)
    elif activation == "sigmoid":
        y = y * torch.sigmoid(gf)
    else:
        raise ValueError(f"Unsupported activation: {activation!r}")
    out_2d = y.to(torch.bfloat16).reshape(x.shape[0], -1)
    return mxfp8_quantize_b12x_swizzled_reference(out_2d, m_pad=m_pad)


def rms_norm_mxfp8_swizzled_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    *,
    m_pad: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch reference for `rms_norm_mxfp8_swizzled`."""
    assert x.ndim == 2 and weight.ndim == 1 and weight.shape[0] == x.shape[1]
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    out_2d = (xf * rstd * weight.float()).to(torch.bfloat16)
    return mxfp8_quantize_b12x_swizzled_reference(out_2d, m_pad=m_pad)


@triton.jit(do_not_specialize=["num_tokens", "m_pad", "stride_x"])
def _situ_and_mul_mxfp8_swizzled_kernel(
    x_ptr,
    codes_ptr,
    scales_ptr,
    num_tokens,
    m_pad,
    stride_x,
    N: tl.constexpr,
    PADDED_N: tl.constexpr,
    K_TILES: tl.constexpr,
    BETA: tl.constexpr,
    HAS_LINEAR_BETA: tl.constexpr,
    LINEAR_BETA: tl.constexpr,
    BLOCK_M: tl.constexpr,
    STRIDE_ALIGN8: tl.constexpr = False,
):
    """Fused `SituAndMul` + `b12x` bit-exact MXFP8 quantization + `F8_128x4`
    swizzled UE8M0 scales + native OPT16 M16 zero-pad.

    Uses `tldevice.tanh` (`__nv_tanhf`) matching `humming/masked_activation.py`
    so large magnitudes saturate cleanly to `+/-1` without FP32 overflow.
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
    gate = BETA * tldevice.tanh(tl.math.div_rn(a, BETA)) * tl.sigmoid(a)
    if HAS_LINEAR_BETA:  # noqa: SIM108
        up = LINEAR_BETA * tldevice.tanh(tl.math.div_rn(b, LINEAR_BETA))
    else:
        up = b
    out_f32 = gate * up
    val = tl.where(load_mask, out_f32.to(tl.bfloat16).to(tl.float32), 0.0)
    codes, sf = _mxfp8_quantize_b12x_128(val, BLOCK_M)
    tl.store(
        codes_ptr + (rows_i64[:, None] * PADDED_N + cols[None, :]),
        codes,
        mask=pad_row[:, None],
        eviction_policy="evict_first",
    )
    scale_u8 = tl.where(pad_row[:, None], sf.to(tl.uint8), 127)
    k4 = tl.arange(0, 4)
    scale_base = (m_tile.to(tl.int64) * K_TILES + pid_kt) * 512 + r4 * 4
    scale_offs = scale_base + r32.to(tl.int64)[:, None] * 16 + k4[None, :]
    tl.store(scales_ptr + scale_offs, scale_u8)


def situ_and_mul_mxfp8_swizzled(
    x: torch.Tensor,
    *,
    beta: float = 1.0,
    linear_beta: float | None = None,
    padded_width: int = 0,
):
    """Fused `SituAndMul` + `b12x` MXFP8 quantization with 1D `F8_128x4`
    swizzled UE8M0 scales and OPT16 M16 zero-pad."""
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
    m_pad = _resolve_m16_pad(num_tokens)
    codes_full = torch.empty(
        (m_pad, padded_n), dtype=MXFP8_VALUE_DTYPE, device=x.device
    )
    scales_u8 = torch.empty(
        (m_tiles * k_tiles * 512,), dtype=torch.uint8, device=x.device
    )
    has_linear_beta = linear_beta is not None
    if num_tokens > 0:
        block_m = 8
        stride_x = int(x.stride(0))
        stride_align8 = (
            stride_x >= 0 and (stride_x % 8) == 0 and (x.data_ptr() % 16) == 0
        )
        stride_x_arg = stride_x // 8 if stride_align8 else stride_x
        _situ_and_mul_mxfp8_swizzled_kernel[(m_tiles * (128 // block_m), k_tiles)](
            x,
            codes_full.view(torch.uint8),
            scales_u8,
            num_tokens,
            m_pad,
            stride_x_arg,
            N=n,
            PADDED_N=padded_n,
            K_TILES=k_tiles,
            BETA=float(beta),
            HAS_LINEAR_BETA=has_linear_beta,
            LINEAR_BETA=float(linear_beta) if has_linear_beta else 1.0,
            BLOCK_M=block_m,
            STRIDE_ALIGN8=stride_align8,
            num_warps=4,
        )
        if stride_align8 and not torch.cuda.is_current_stream_capturing():
            _SITU_SWIZZLED_WARMED_KEYS.add(
                (_cuda_device_index(x.device), n, padded_n, has_linear_beta)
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


@triton.jit(do_not_specialize=["num_tokens", "m_pad", "stride_a", "stride_g"])
def _gate_sigmoid_mul_mxfp8_swizzled_kernel(
    attn_ptr,
    gate_ptr,
    codes_ptr,
    scales_ptr,
    num_tokens,
    m_pad,
    stride_a,
    stride_g,
    K: tl.constexpr,
    K_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    STRIDE_A_ALIGN8: tl.constexpr = False,
    STRIDE_G_ALIGN8: tl.constexpr = False,
):
    """Fused `attn_out * sigmoid(gate)` + `b12x` MXFP8 quantization + `F8_128x4`
    swizzled UE8M0 scales + native OPT16 M16 zero-pad for gated MLA `o_proj`."""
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
    a_row_offs = (
        (rows_i64[:, None] * stride_a) * 8
        if STRIDE_A_ALIGN8
        else rows_i64[:, None] * stride_a
    )
    g_row_offs = (
        (rows_i64[:, None] * stride_g) * 8
        if STRIDE_G_ALIGN8
        else rows_i64[:, None] * stride_g
    )
    a = tl.load(
        attn_ptr + (a_row_offs + cols[None, :]),
        mask=valid_row[:, None],
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    g = tl.load(
        gate_ptr + (g_row_offs + cols[None, :]),
        mask=valid_row[:, None],
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    out_f32 = a * tl.sigmoid(g)
    val = tl.where(valid_row[:, None], out_f32.to(tl.bfloat16).to(tl.float32), 0.0)
    codes, sf = _mxfp8_quantize_b12x_128(val, BLOCK_M)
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


def gate_sigmoid_mul_mxfp8_swizzled(
    attn_out: torch.Tensor,
    gate: torch.Tensor,
    *,
    min_pad_tokens: int | None = None,
):
    """Fused `attn_out * sigmoid(gate)` + `b12x` MXFP8 quantization with 1D
    `F8_128x4` swizzled UE8M0 scales and OPT16 M16 zero-pad."""
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    assert attn_out.ndim == 2 and gate.shape == attn_out.shape
    assert attn_out.is_cuda and gate.is_cuda
    assert attn_out.dtype == torch.bfloat16 and gate.dtype == torch.bfloat16
    assert attn_out.stride(1) == 1 and gate.stride(1) == 1
    num_tokens, k = int(attn_out.shape[0]), int(attn_out.shape[1])
    assert k > 0 and (k % 128) == 0
    k_tiles = k // 128
    m_tiles = (num_tokens + 127) // 128 if num_tokens > 0 else 0
    m_pad = _resolve_m16_pad(num_tokens, min_pad_tokens=min_pad_tokens)
    codes_full = torch.empty(
        (m_pad, k), dtype=MXFP8_VALUE_DTYPE, device=attn_out.device
    )
    scales_u8 = torch.empty(
        (m_tiles * k_tiles * 512,), dtype=torch.uint8, device=attn_out.device
    )
    if num_tokens > 0:
        block_m = 8
        stride_a = int(attn_out.stride(0))
        stride_g = int(gate.stride(0))
        stride_a_align8 = (
            stride_a >= 0 and (stride_a % 8) == 0 and (attn_out.data_ptr() % 16) == 0
        )
        stride_g_align8 = (
            stride_g >= 0 and (stride_g % 8) == 0 and (gate.data_ptr() % 16) == 0
        )
        _gate_sigmoid_mul_mxfp8_swizzled_kernel[(m_tiles * (128 // block_m), k_tiles)](
            attn_out,
            gate,
            codes_full.view(torch.uint8),
            scales_u8,
            num_tokens,
            m_pad,
            stride_a // 8 if stride_a_align8 else stride_a,
            stride_g // 8 if stride_g_align8 else stride_g,
            K=k,
            K_TILES=k_tiles,
            BLOCK_M=block_m,
            STRIDE_A_ALIGN8=stride_a_align8,
            STRIDE_G_ALIGN8=stride_g_align8,
            num_warps=4,
        )
        if (
            stride_a_align8
            and stride_g_align8
            and not torch.cuda.is_current_stream_capturing()
        ):
            _GATE_SIGMOID_SWIZZLED_WARMED_KEYS.add(
                (_cuda_device_index(attn_out.device), k)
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
        orig_dtype=attn_out.dtype,
        orig_shape=torch.Size((num_tokens, k)),
        quant_key=kMxfp8Dynamic,
    )


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "m_pad",
        "stride_x_n",
        "stride_x_h",
        "stride_g_n",
        "stride_g_h",
    ]
)
def _rms_norm_gated_mxfp8_swizzled_kernel(
    x_ptr,
    g_ptr,
    w_ptr,
    codes_ptr,
    scales_ptr,
    eps,
    num_tokens,
    m_pad,
    stride_x_n,
    stride_x_h,
    stride_g_n,
    stride_g_h,
    K: tl.constexpr,
    K_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ACTIVATION: tl.constexpr,
    STRIDE_X_ALIGN8: tl.constexpr = False,
    STRIDE_G_ALIGN8: tl.constexpr = False,
):
    """Fused per-head (`D=128`) `RMSNorm(x, w, eps) * act(g)` + `b12x` MXFP8
    quantization + `F8_128x4` swizzled UE8M0 scales + OPT16 M16 zero-pad.

    Each head (`D=128`) maps 1-to-1 to one MXFP8 `K_TILE=128` (4 groups of 32),
    reading row-strided `g` (`[T, H, 128]`) directly in place with zero copy
    and eliminating the BF16 round-trip between KDA `o_norm` and `o_proj`.
    """
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)

    subs_per_tile: tl.constexpr = 128 // BLOCK_M
    subs_per_r4: tl.constexpr = 32 // BLOCK_M
    m_tile = pid_m // subs_per_tile
    sub = pid_m % subs_per_tile
    r4 = sub // subs_per_r4
    r32 = (sub % subs_per_r4) * BLOCK_M + tl.arange(0, BLOCK_M)
    rows = m_tile * 128 + r4 * 32 + r32
    valid_row = rows < num_tokens
    pad_row = rows < m_pad

    d = tl.arange(0, 128)
    rows_i64 = rows.to(tl.int64)
    h_i64 = pid_h.to(tl.int64)
    x_offs = (
        (rows_i64[:, None] * stride_x_n + h_i64 * stride_x_h) * 8
        if STRIDE_X_ALIGN8
        else (rows_i64[:, None] * stride_x_n + h_i64 * stride_x_h)
    )
    g_offs = (
        (rows_i64[:, None] * stride_g_n + h_i64 * stride_g_h) * 8
        if STRIDE_G_ALIGN8
        else (rows_i64[:, None] * stride_g_n + h_i64 * stride_g_h)
    )
    b_x = tl.load(
        x_ptr + (x_offs + d[None, :]),
        mask=valid_row[:, None],
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    b_w = tl.load(w_ptr + d).to(tl.float32)
    b_var = tl.sum(b_x * b_x, axis=1) / 128.0
    b_rstd = 1.0 / tl.sqrt(b_var + eps)
    b_y = (b_x * b_rstd[:, None]) * b_w[None, :]

    b_g = tl.load(
        g_ptr + (g_offs + d[None, :]),
        mask=valid_row[:, None],
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    if ACTIVATION == "swish" or ACTIVATION == "silu":
        b_y = b_y * b_g * tl.sigmoid(b_g)
    elif ACTIVATION == "sigmoid":
        b_y = b_y * tl.sigmoid(b_g)

    val = tl.where(valid_row[:, None], b_y.to(tl.bfloat16).to(tl.float32), 0.0)
    codes, sf = _mxfp8_quantize_b12x_128(val, BLOCK_M)
    out_cols = h_i64 * 128 + d
    tl.store(
        codes_ptr + (rows_i64[:, None] * K + out_cols[None, :]),
        codes,
        mask=pad_row[:, None],
        eviction_policy="evict_first",
    )
    scale_u8 = tl.where(pad_row[:, None], sf.to(tl.uint8), 127)
    k4 = tl.arange(0, 4)
    scale_base = (m_tile.to(tl.int64) * K_TILES + h_i64) * 512 + r4 * 4
    scale_offs = scale_base + r32.to(tl.int64)[:, None] * 16 + k4[None, :]
    tl.store(scales_ptr + scale_offs, scale_u8)


def rms_norm_gated_mxfp8_swizzled(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    *,
    activation: str = "sigmoid",
    num_valid_tokens: int | None = None,
    min_pad_tokens: int | None = None,
):
    """Fused per-head (`D=128`) `FusedRMSNormGated` + `b12x` MXFP8 quantization
    with 1D `F8_128x4` swizzled UE8M0 scales and OPT16 M16 zero-pad.

    When `num_valid_tokens < x.shape[0]`, padded tail rows
    `[num_valid_tokens : m_pad)` are zeroed with neutral UE8M0 scale `127`
    without reading uninitialized `x` or `g` tail entries.
    """
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    assert x.ndim == 3 and g.shape == x.shape
    assert x.is_cuda and g.is_cuda and weight.is_cuda
    assert x.dtype == torch.bfloat16 and g.dtype == torch.bfloat16
    assert x.stride(2) == 1 and g.stride(2) == 1
    assert activation in ("sigmoid", "silu", "swish")
    num_tokens, num_heads, head_dim = map(int, x.shape)
    valid_tokens = (
        num_tokens
        if num_valid_tokens is None
        else min(num_tokens, max(0, int(num_valid_tokens)))
    )
    assert head_dim == 128 and weight.shape == (128,) and weight.is_contiguous()
    k = num_heads * head_dim
    k_tiles = num_heads
    m_tiles = (num_tokens + 127) // 128 if num_tokens > 0 else 0
    m_pad = _resolve_m16_pad(num_tokens, min_pad_tokens=min_pad_tokens)
    codes_full = torch.empty((m_pad, k), dtype=MXFP8_VALUE_DTYPE, device=x.device)
    scales_u8 = torch.empty(
        (m_tiles * k_tiles * 512,), dtype=torch.uint8, device=x.device
    )
    if num_tokens > 0:
        block_m = 8
        sx_n, sx_h = int(x.stride(0)), int(x.stride(1))
        sg_n, sg_h = int(g.stride(0)), int(g.stride(1))
        sx_align8 = (
            sx_n >= 0
            and sx_h >= 0
            and (sx_n % 8) == 0
            and (sx_h % 8) == 0
            and (x.data_ptr() % 16) == 0
        )
        sg_align8 = (
            sg_n >= 0
            and sg_h >= 0
            and (sg_n % 8) == 0
            and (sg_h % 8) == 0
            and (g.data_ptr() % 16) == 0
        )
        _rms_norm_gated_mxfp8_swizzled_kernel[(m_tiles * (128 // block_m), k_tiles)](
            x,
            g,
            weight,
            codes_full.view(torch.uint8),
            scales_u8,
            float(eps),
            valid_tokens,
            m_pad,
            sx_n // 8 if sx_align8 else sx_n,
            sx_h // 8 if sx_align8 else sx_h,
            sg_n // 8 if sg_align8 else sg_n,
            sg_h // 8 if sg_align8 else sg_h,
            K=k,
            K_TILES=k_tiles,
            BLOCK_M=block_m,
            ACTIVATION=activation,
            STRIDE_X_ALIGN8=sx_align8,
            STRIDE_G_ALIGN8=sg_align8,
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
        orig_shape=torch.Size((num_tokens, k)),
        quant_key=kMxfp8Dynamic,
    )


@triton.jit(do_not_specialize=["num_tokens", "m_pad", "stride_x"])
def _rms_norm_mxfp8_swizzled_kernel(
    x_ptr,
    w_ptr,
    codes_ptr,
    scales_ptr,
    eps,
    num_tokens,
    m_pad,
    stride_x,
    K: tl.constexpr,
    K_TILES: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STRIDE_X_ALIGN8: tl.constexpr = False,
):
    """Fused full-row `RMSNorm(x, w, eps)` + `b12x` MXFP8 quantization +
    `F8_128x4` swizzled UE8M0 scales + OPT16 M16 zero-pad.

    Eliminates the BF16 round-trip and separate swizzled quantize launch
    between `routed_expert_norm` (K=3584) and `routed_expert_up_proj`.
    """
    row_idx = tl.program_id(0).to(tl.int64)
    BLOCK_K_TILES: tl.constexpr = BLOCK_K // 128

    k_offs = tl.max_contiguous(tl.arange(0, BLOCK_K), BLOCK_K)
    k_mask = k_offs < K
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
                codes_ptr + row_idx * K + k_offs,
                tl.zeros((BLOCK_K,), dtype=tl.uint8),
                mask=k_mask,
                eviction_policy="evict_first",
            )
        tl.store(
            scales_ptr + scale_offs,
            tl.full((BLOCK_K_TILES, 4), 127, dtype=tl.uint8),
            mask=kt_mask,
        )
        return

    row_offs = (row_idx * stride_x) * 8 if STRIDE_X_ALIGN8 else (row_idx * stride_x)
    x_f32 = tl.load(
        x_ptr + row_offs + k_offs,
        mask=k_mask,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    w_f32 = tl.load(w_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x_f32 * x_f32, axis=0) * (1.0 / K)
    rstd = tl.rsqrt(mean_sq + eps)
    y_bf16 = (x_f32 * rstd * w_f32).to(tl.bfloat16)
    y_q = tl.where(k_mask, y_bf16.to(tl.float32), 0.0)
    codes, sf = _mxfp8_quantize_b12x_128(
        tl.reshape(y_q, [BLOCK_K_TILES, 128]), BLOCK_K_TILES
    )
    tl.store(
        codes_ptr + row_idx * K + k_offs,
        tl.reshape(codes, [BLOCK_K]),
        mask=k_mask,
        eviction_policy="evict_first",
    )
    tl.store(
        scales_ptr + scale_offs,
        sf.to(tl.uint8),
        mask=kt_mask,
    )


def rms_norm_mxfp8_swizzled(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
):
    """Fused full-row `RMSNorm(x, weight, eps)` + `b12x` MXFP8 quantization
    with 1D `F8_128x4` swizzled UE8M0 scales and OPT16 M16 zero-pad."""
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    assert x.ndim == 2 and x.is_cuda and weight.is_cuda
    assert x.dtype == torch.bfloat16 and x.stride(1) == 1
    num_tokens, k = int(x.shape[0]), int(x.shape[1])
    assert k > 0 and k % 128 == 0
    assert weight.ndim == 1 and int(weight.shape[0]) == k and weight.is_contiguous()
    block_k = triton.next_power_of_2(k)
    assert block_k <= 16384, f"rms_norm_mxfp8_swizzled expects K <= 16384, got {k}"

    k_tiles = k // 128
    m_pad = _resolve_m16_pad(num_tokens)
    m_tiles = (m_pad + 127) // 128 if m_pad > 0 else 0
    codes_full = torch.empty((m_pad, k), dtype=MXFP8_VALUE_DTYPE, device=x.device)
    scales_u8 = torch.empty(
        (m_tiles * k_tiles * 512,), dtype=torch.uint8, device=x.device
    )
    if m_tiles > 0:
        sx = int(x.stride(0))
        sx_align8 = sx >= 0 and (sx % 8) == 0 and (x.data_ptr() % 16) == 0
        num_warps = 8 if block_k >= 8192 else 4
        _rms_norm_mxfp8_swizzled_kernel[(m_tiles * 128,)](
            x,
            weight,
            codes_full.view(torch.uint8),
            scales_u8,
            float(eps),
            num_tokens,
            m_pad,
            sx // 8 if sx_align8 else sx,
            K=k,
            K_TILES=k_tiles,
            BLOCK_K=block_k,
            STRIDE_X_ALIGN8=sx_align8,
            num_warps=num_warps,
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
        orig_shape=torch.Size((num_tokens, k)),
        quant_key=kMxfp8Dynamic,
    )
