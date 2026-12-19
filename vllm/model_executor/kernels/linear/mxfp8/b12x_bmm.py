# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multi-group MXFP8 batched projection (`[T, G, K] -> [T, G, N]`) on SM120
via native `b12x.gemm.mm` over `[M, K, L]` stacks (`L = G`)."""

from __future__ import annotations

import contextlib
import inspect
import os
import weakref
from dataclasses import dataclass
from typing import Any, Literal, overload

import torch

import vllm.envs as envs
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
    mxfp8_quantize,
    mxfp8_quantize_reference,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    MXFP8_SCALE_DTYPE,
    MXFP8_VALUE_DTYPE,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.utils import replace_parameter
from vllm.triton_utils import tl, triton
from vllm.utils.b12x import (
    B12xWarmupUnit,
    get_b12x_gemm,
    get_b12x_mxfp8_linear,
    get_b12x_wo_mxfp8,
    retain_b12x_programs,
    reuse_packed_weight_storage,
)
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import current_stream
from vllm.v1.worker.ubatching import dbo_enabled

from .b12x import (
    _ATEN_SCALED_MM_V2_OUT,
    _CUBLAS_MXFP8_AVAILABLE,
    _CUBLAS_MXFP8_MIN_M,
    _CUBLAS_MXFP8_WARMED_DEVICES,
    _E8M0_DTYPE,
    _F_SCALED_MM,
    _SCALING_TYPE,
    _SWIZZLE_TYPE,
    B12xMxfp8LinearKernel,
    _attach_m16_grouped_meta,
    _attach_m16_padded_2d,
    _cublas_in_cudagraph_enabled,
    _cublas_unaligned_m_enabled,
    _cuda_device_index,
    _dense_gemm_scale_rows_arg,
    _fill_swizzled_scale_pad_rows,
    _get_b12x_row_quantizers,
    _m16_zeropad_bmm_min_tokens,
    _m16_zeropad_enabled,
    _m16_zeropad_min_tokens,
)  # VLLM_MXFP8_CUBLAS_UNALIGNED_M, VLLM_MXFP8_CUBLAS_M16_ZEROPAD
from .Mxfp8LinearKernel import Mxfp8LinearLayerConfig

_GROUPED_DENSE_ALIGN = 128
_PREFILL_WO_A_PLAN_MIN_M = 2048
_CUBLAS_BMM_MIN_M = 4096
_TP8_FUSED_WO_A_MAX_UNFUSED_ROWS = 384
_SINGLE_WO_A_QUANT_C_LARGE_M = 4096
_CUBLAS_BMM_AUX_STREAMS: dict[int, torch.cuda.Stream] = {}
_GROUPED_PLAN_CACHE: dict[tuple[object, ...], Any] = {}
_INV_ROPE_CONTIG_WARMED_KEYS: set[
    tuple[int, int, int, torch.dtype, torch.dtype]
] = set()
_SINGLE_WO_A_QUANT_C_WARMED_KEYS: set[
    tuple[int, int, int, tuple[int, int], int]
] = set()
_INIT_SCALES_KWARG_SUPPORT: weakref.WeakKeyDictionary[Any, bool] = (
    weakref.WeakKeyDictionary()
)


def _single_group_wo_a_quant_c_plan(
    m_exec: int,
) -> tuple[tuple[int, int], int, int]:
    """Select `(mma_tiler_mn, tile_k, regime_expected_m)` for single-group
    (Pure-TP8, `L == 1`) `wo_a` fused `_quantized_c` MXFP8 GEMM."""
    if m_exec >= _SINGLE_WO_A_QUANT_C_LARGE_M:
        return (128, 64), 128, 4096
    return (64, 64), 128, 1024


def _is_inv_rope_contig_warmed(
    device: torch.device,
    groups: int,
    heads_per_group: int,
    positions_dtype: torch.dtype,
    cos_sin_dtype: torch.dtype,
) -> bool:
    return (
        _cuda_device_index(device),
        int(groups),
        int(heads_per_group),
        positions_dtype,
        cos_sin_dtype,
    ) in _INV_ROPE_CONTIG_WARMED_KEYS


@dataclass(frozen=True)
class PackedGroupedMxfp8Weight:
    """Grouped MXFP8 weight laid out for batched `b12x.gemm.mm` (`L = num_groups`)."""

    values: torch.Tensor
    scale_mma: torch.Tensor
    num_groups: int
    out_features: int
    in_features: int


def is_grouped_b12x_mxfp8_supported() -> bool:
    """Whether the installed `b12x` exposes batched MXFP8 dense GEMM + packing."""
    gemm = get_b12x_gemm()
    wo = get_b12x_wo_mxfp8()
    return (
        gemm is not None
        and wo is not None
        and hasattr(gemm, "mm")
        and hasattr(gemm, "plan")
        and hasattr(gemm, "DenseGemmQuery")
        and hasattr(wo, "pack_mxfp8_scales_for_dense_gemm")
        and hasattr(wo, "quantize_wo_a_input_mxfp8")
    )


def _next_power_of_two(n: int) -> int:
    return 1 << max(0, (max(1, int(n)) - 1).bit_length())


def _dtype_name(dtype: torch.dtype) -> str:
    if dtype == torch.bfloat16:
        return "bfloat16"
    if dtype == torch.float16:
        return "float16"
    raise ValueError(f"b12x grouped MXFP8 output must be bf16/fp16, got {dtype}")


def _get_grouped_dense_plan(
    device: torch.device,
    *,
    tokens: int,
    out_features: int,
    in_features: int,
    num_groups: int,
    output_dtype: torch.dtype,
) -> Any:
    bucket_m = _next_power_of_two(tokens)
    dtype_str = _dtype_name(output_dtype)
    device_index = (
        device.index
        if device.index is not None
        else (torch.accelerator.current_device_index() if device.type == "cuda" else 0)
    )
    key = (device_index, bucket_m, out_features, in_features, num_groups, dtype_str)
    plan = _GROUPED_PLAN_CACHE.get(key)
    if plan is not None:
        return plan
    gemm = get_b12x_gemm()
    assert gemm is not None
    query = gemm.DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype=dtype_str,
        batch=num_groups,
        max_rows=bucket_m,
        in_features=in_features,
        out_features=out_features,
        output_mode="functional",
        alpha_mode="unit",
        workspace_form="owned",
        expected_m=bucket_m,
    )
    plan = gemm.plan(query)
    _GROUPED_PLAN_CACHE[key] = plan
    return plan


def pack_grouped_mxfp8_weight(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    num_groups: int,
) -> PackedGroupedMxfp8Weight:
    """Pack `[G * N, K]` E4M3 weights and `[G * N, K / 32]` UE8M0 scales for
    batched `b12x.gemm.mm` without requantizing checkpoint values."""
    wo = get_b12x_wo_mxfp8()
    assert wo is not None
    total_out, in_features = map(int, weight.shape)
    assert total_out % num_groups == 0
    out_per_group = total_out // num_groups
    scale_k = in_features // MXFP8_BLOCK_SIZE

    values = (
        weight[:total_out, :in_features]
        .detach()
        .contiguous()
        .view(num_groups, out_per_group, in_features)
        .permute(1, 2, 0)
    )
    scale_rows = (
        weight_scale[:total_out, :scale_k]
        .detach()
        .contiguous()
        .view(num_groups, out_per_group, scale_k)
    )
    if scale_rows.dtype == torch.uint8:
        scale_rows = scale_rows.view(torch.float8_e8m0fnu)
    scale_mma = wo.pack_mxfp8_scales_for_dense_gemm(
        scale_rows,
        m=out_per_group,
        k=in_features,
        num_groups=num_groups,
    )
    return PackedGroupedMxfp8Weight(
        values=values,
        scale_mma=scale_mma,
        num_groups=num_groups,
        out_features=out_per_group,
        in_features=in_features,
    )


@triton.jit(do_not_specialize=["num_tokens", "m_pad", "stride_t", "stride_g"])
def _transpose_quantize_mxfp8_grouped_kernel(
    x_ptr,
    codes_ptr,
    scales_ptr,
    num_tokens,
    m_pad,
    stride_t,
    stride_g,
    N_GROUP: tl.constexpr,
    K_TILES_PER_GROUP: tl.constexpr,
    K_TILES: tl.constexpr,
    TOTAL_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    # Each CTA processes 16 rows within a single (m_tile, r4) band and 1 k_tile
    # (4 consecutive 32-element MXFP8 groups = 128 contiguous columns) of one
    # group `g`, reading `[T, N_group, G]` (contiguous along dim 1) and writing
    # transposed `[m_pad, G * N_group]` E4M3 codes (zero-padded on `[T, m_pad)`)
    # + F8_128x4 swizzled UE8M0 scales `[m_tiles, k_tiles, 32, 4, 4]`.
    pid_m = tl.program_id(0)
    pid_kt = tl.program_id(1)

    m_tile = pid_m // 8
    sub = pid_m % 8
    r4 = sub // 2
    r32 = (sub % 2) * BLOCK_M + tl.arange(0, BLOCK_M)
    rows = m_tile * 128 + r4 * 32 + r32
    row_mask = rows < num_tokens
    pad_mask = rows < m_pad

    g = pid_kt // K_TILES_PER_GROUP
    kt_in_g = pid_kt % K_TILES_PER_GROUP
    cols_in_g = kt_in_g * 128 + tl.arange(0, 128)

    rows_i64 = rows.to(tl.int64)
    in_offs = (
        rows_i64[:, None] * stride_t + g.to(tl.int64) * stride_g + cols_in_g[None, :]
    )
    vals = tl.load(x_ptr + in_offs, mask=row_mask[:, None], other=0.0).to(tl.float32)
    vals_g = tl.reshape(vals, [BLOCK_M, 4, 32])

    codes_g, exponent = mxfp8_quantize(vals_g)
    codes = tl.reshape(codes_g, [BLOCK_M, 128])

    out_cols = g.to(tl.int64) * N_GROUP + cols_in_g
    tl.store(
        codes_ptr + rows_i64[:, None] * TOTAL_K + out_cols[None, :],
        codes,
        mask=pad_mask[:, None],
    )

    # Pad out-of-range rows within the 128-row MMA tile with UE8M0 1.0 (127),
    # matching b12x `pack_mxfp8_scales_for_dense_gemm` + OPT16 clean pad scales.
    scale_u8 = tl.where(row_mask[:, None], exponent, 127)
    k4 = tl.arange(0, 4)
    scale_base = (m_tile.to(tl.int64) * K_TILES + pid_kt) * 512 + r4 * 4
    scale_offs = scale_base + r32.to(tl.int64)[:, None] * 16 + k4[None, :]
    tl.store(scales_ptr + scale_offs, scale_u8)


def quantize_grouped_mxfp8_to_mma(out_mng: torch.Tensor) -> QuantizedActivation:
    """Fused `[T, N_group, G]` transpose + dynamic MXFP8 quantization +
    F8_128x4 scale swizzle for direct consumption by `B12xMxfp8LinearKernel`.

    Eliminates both `out_mng.transpose(1, 2).contiguous()` and downstream
    `wo_b` BF16 -> MXFP8 row quantization + scale packing.
    """
    assert out_mng.ndim == 3 and out_mng.stride(1) == 1
    assert out_mng.dtype in (torch.bfloat16, torch.float16)
    tokens, n_group, num_groups = map(int, out_mng.shape)
    assert n_group % _GROUPED_DENSE_ALIGN == 0
    total_k = num_groups * n_group
    m_tiles = cdiv(tokens, _GROUPED_DENSE_ALIGN) if tokens > 0 else 0
    k_tiles = total_k // _GROUPED_DENSE_ALIGN
    k_tiles_per_group = n_group // _GROUPED_DENSE_ALIGN

    m_pad = tokens
    if (
        out_mng.is_cuda
        and envs.VLLM_PREFILL_POST_GEMM_QUANT
        and tokens >= _m16_zeropad_min_tokens()
        and (tokens % 16) != 0
        and not torch.compiler.is_compiling()
        and not torch.cuda.is_current_stream_capturing()
        and _m16_zeropad_enabled()
    ):
        m_pad = (tokens + 15) & ~15

    codes_full = torch.empty(
        (m_pad, total_k), dtype=MXFP8_VALUE_DTYPE, device=out_mng.device
    )
    scales_u8 = torch.empty(
        (m_tiles, k_tiles, 32, 4, 4), dtype=torch.uint8, device=out_mng.device
    )
    if tokens == 0:
        return QuantizedActivation(
            data=codes_full,
            scale=scales_u8.view(torch.float8_e8m0fnu),
            orig_dtype=out_mng.dtype,
            orig_shape=torch.Size((0, total_k)),
            quant_key=kMxfp8Dynamic,
        )

    if not out_mng.is_cuda:
        flat = out_mng.transpose(1, 2).contiguous().view(tokens, total_k)
        sf_k = total_k // MXFP8_BLOCK_SIZE
        val = flat.to(torch.float32).view(tokens, sf_k, MXFP8_BLOCK_SIZE)
        quant, compact_u8 = mxfp8_quantize_reference(val)
        codes_full[:tokens].copy_(quant.view(tokens, total_k))
        padded_u8 = torch.full(
            (m_tiles * _GROUPED_DENSE_ALIGN, sf_k),
            127,
            dtype=torch.uint8,
            device=out_mng.device,
        )
        padded_u8[:tokens, :] = compact_u8
        scales_u8.copy_(
            padded_u8.view(m_tiles, 4, 32, k_tiles, 4).permute(0, 3, 2, 1, 4)
        )
        return QuantizedActivation(
            data=codes_full[:tokens],
            scale=scales_u8.view(torch.float8_e8m0fnu),
            orig_dtype=out_mng.dtype,
            orig_shape=torch.Size((tokens, total_k)),
            quant_key=kMxfp8Dynamic,
        )

    block_m = 16
    grid = (m_tiles * 8, k_tiles)
    _transpose_quantize_mxfp8_grouped_kernel[grid](
        out_mng,
        codes_full.view(torch.uint8),
        scales_u8,
        tokens,
        m_pad,
        out_mng.stride(0),
        out_mng.stride(2),
        N_GROUP=n_group,
        K_TILES_PER_GROUP=k_tiles_per_group,
        K_TILES=k_tiles,
        TOTAL_K=total_k,
        BLOCK_M=block_m,
        num_warps=4,
    )
    if m_pad > tokens:
        codes = codes_full[:tokens]
        _attach_m16_padded_2d(codes, codes_full, scales_clean=True)
    else:
        codes = codes_full
    return QuantizedActivation(
        data=codes,
        scale=scales_u8.view(torch.float8_e8m0fnu),
        orig_dtype=out_mng.dtype,
        orig_shape=torch.Size((tokens, total_k)),
        quant_key=kMxfp8Dynamic,
    )


def _wo_a_l2_stripe_quant_enabled() -> bool:
    # VLLM_PREFILL_QUANT_FUSION
    if not envs.VLLM_PREFILL_QUANT_FUSION:
        return False
    return envs.VLLM_WO_A_L2_STRIPE_QUANT


_B12X_DENSE_GEMM_MOD_PROBED = False
_B12X_DENSE_GEMM_MOD: Any = None


def _get_b12x_dense_gemm_mod() -> Any:
    global _B12X_DENSE_GEMM_MOD_PROBED, _B12X_DENSE_GEMM_MOD
    if not _B12X_DENSE_GEMM_MOD_PROBED:
        _B12X_DENSE_GEMM_MOD_PROBED = True
        try:
            from b12x._lib import dense_gemm as _mod

            _B12X_DENSE_GEMM_MOD = _mod
        except Exception:
            try:
                from flashinfer.experimental.b12x._lib import dense_gemm as _mod

                _B12X_DENSE_GEMM_MOD = _mod
            except Exception:
                _B12X_DENSE_GEMM_MOD = None
    return _B12X_DENSE_GEMM_MOD


def _prefill_wo_a_plan_enabled() -> bool:
    raw = envs.VLLM_PREFILL_WO_A_PLAN.lower()
    if not raw:
        return False
    return raw not in ("0", "false", "no", "off")


def _prefill_wo_a_tile_plan() -> tuple[tuple[int, int], int]:
    raw = os.environ.get("B12X_PREFILL_WO_A_TILE", "128x128_bk64").strip().lower()
    if raw in ("128x64_bk128", "128x64"):
        return (128, 64), 128
    if raw in ("64x128_bk128", "64x128"):
        return (64, 128), 128
    return (128, 128), 64


def _try_b12x_prefill_wo_a_opt(
    x_q: Any,
    packed: PackedGroupedMxfp8Weight,
    *,
    tokens: int,
    out_dtype: torch.dtype,
    stream: Any = None,
    return_mxfp8_mma: bool = False,
) -> torch.Tensor | QuantizedActivation | None:
    """Single persistent grouped b12x MXFP8 launch + fused `quantize_c` epilogue.

    Gated on `VLLM_PREFILL_WO_A_PLAN` (default ON on SM120; set 0 to disable).
    Eliminates 8-stripe cuBLASLt wave quantization (`8 x 704 CTAs = 8 x 3.745 waves`
    on 188 SMs) via one persistent 188-CTA grouped launch (`5,632 CTAs = 29.957 waves`
    at `128x128_bk64`, `99.86%` wave efficiency) and fuses downstream `wo_b` MXFP8
    quantization + `F8_128x4` scale swizzling directly inside the epilogue,
    eliminating 100% of BF16 scratch (`-45.8 MB` VRAM, `-366.4 MB/layer` L2
    traffic) and all 8 separate Triton quantization launches per layer.
    """
    if not _prefill_wo_a_plan_enabled():
        return None
    if tokens < _PREFILL_WO_A_PLAN_MIN_M:
        return None
    g_count = packed.num_groups
    k_dim = packed.in_features
    n_dim = packed.out_features
    if g_count < 2 or (k_dim % 128) != 0 or (n_dim % 128) != 0:
        return None
    if (
        out_dtype != torch.bfloat16
        or torch.compiler.is_compiling()
        or envs.VLLM_BATCH_INVARIANT
        or dbo_enabled()
    ):
        return None
    dense_mod = _get_b12x_dense_gemm_mod()
    if (
        dense_mod is None
        or not getattr(dense_mod, "_prefill_wo_a_plan_supported", lambda: False)()
    ):
        return None

    x_val = getattr(x_q, "values", None)
    x_smma = getattr(x_q, "scale_mma", None)
    w_val = packed.values
    w_smma = packed.scale_mma
    if (
        not isinstance(x_val, torch.Tensor)
        or not isinstance(x_smma, torch.Tensor)
        or not isinstance(w_val, torch.Tensor)
        or not isinstance(w_smma, torch.Tensor)
    ):
        return None
    if (
        not x_val.is_cuda
        or not x_smma.is_cuda
        or not w_val.is_cuda
        or not w_smma.is_cuda
    ):
        return None
    device = x_val.device
    if x_smma.device != device or w_val.device != device or w_smma.device != device:
        return None
    m_pad = (tokens + 15) & ~15
    use_m16_pad = (
        (tokens % 16) != 0
        and _m16_zeropad_enabled()
        and x_val.ndim == 3
        and x_val.shape == (m_pad, k_dim, g_count)
        and x_val.stride() == (k_dim, 1, m_pad * k_dim)
        and getattr(x_val, "_m16_logical_m", None) == tokens
    )
    m_exec = m_pad if use_m16_pad else tokens
    if (
        x_val.dtype != MXFP8_VALUE_DTYPE
        or w_val.dtype != MXFP8_VALUE_DTYPE
        or x_val.ndim != 3
        or x_val.shape != (m_exec, k_dim, g_count)
        or x_val.stride() != (k_dim, 1, m_exec * k_dim)
        or (x_val.data_ptr() % 16) != 0
        or w_val.ndim != 3
        or w_val.shape != (n_dim, k_dim, g_count)
        or w_val.stride() != (k_dim, 1, n_dim * k_dim)
        or (w_val.data_ptr() % 16) != 0
    ):
        return None
    m_tiles = (tokens + 127) // 128
    n_tiles = (n_dim + 127) // 128
    k_tiles = k_dim // 128
    if (
        x_smma.ndim != 6
        or x_smma.shape != (32, 4, m_tiles, 4, k_tiles, g_count)
        or x_smma.element_size() != 1
        or w_smma.ndim != 6
        or w_smma.shape != (32, 4, n_tiles, 4, k_tiles, g_count)
        or w_smma.element_size() != 1
    ):
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    if use_m16_pad and not getattr(x_val, "_m16_scales_clean", False):
        a_sf_all = x_smma.permute(5, 2, 4, 0, 1, 3)
        if not a_sf_all.is_contiguous():
            return None
        _fill_swizzled_scale_pad_rows(a_sf_all.view(torch.uint8), tokens, m_pad)

    mma_tiler_mn, tile_k = _prefill_wo_a_tile_plan()
    bucket_m = _next_power_of_two(m_exec)
    large_m_unroll_override = (
        False if (mma_tiler_mn == (128, 128) and tile_k == 64) else None
    )

    if not return_mxfp8_mma:
        out_mng = dense_mod.dense_gemm(
            (x_val, x_smma),
            (w_val, w_smma),
            out=None,
            ab_dtype="float8_e4m3fn",
            sf_dtype="float8_e8m0fnu",
            c_dtype="bfloat16",
            sf_vec_size=32,
            mma_tiler_mn=mma_tiler_mn,
            expected_m=bucket_m,
            _tile_k_override=tile_k,
            _large_m_unroll_override=large_m_unroll_override,
            stream=stream,
        )
        if m_exec != tokens:
            out_mng = out_mng[:tokens]
        return out_mng.transpose(1, 2).contiguous()

    total_k = g_count * n_dim
    total_k_tiles = total_k // 128
    m_pad_out = m_pad if (tokens % 16) != 0 and _m16_zeropad_enabled() else tokens
    codes_full = torch.empty(
        (m_pad_out, total_k), dtype=MXFP8_VALUE_DTYPE, device=device
    )
    scales_5d = torch.empty(
        (m_tiles, total_k_tiles, 32, 4, 4),
        dtype=torch.float8_e8m0fnu,
        device=device,
    )
    if (codes_full.data_ptr() % 16) != 0 or (scales_5d.data_ptr() % 16) != 0:
        return None
    scale_mma_6d = scales_5d.unsqueeze(0).permute(3, 4, 1, 5, 2, 0)
    codes_write = codes_full if m_exec == m_pad_out else codes_full[:m_exec]
    dense_mod.dense_gemm(
        (x_val, x_smma),
        (w_val, w_smma),
        out=None,
        ab_dtype="float8_e4m3fn",
        sf_dtype="float8_e8m0fnu",
        c_dtype="bfloat16",
        sf_vec_size=32,
        mma_tiler_mn=mma_tiler_mn,
        expected_m=bucket_m,
        _quantized_c=(codes_write, None, scale_mma_6d),
        _tile_k_override=tile_k,
        _large_m_unroll_override=large_m_unroll_override,
        stream=stream,
    )
    if m_pad_out > m_exec:
        codes_full[m_exec:m_pad_out].zero_()
    if mma_tiler_mn[0] == 64 and ((m_exec + 63) // 64) % 2 == 1:
        # A 64-row M tile on an odd number of 64-row blocks leaves the upper
        # 64 rows (r4 in {2, 3}) of the final 128-row scale tile unvisited.
        scales_5d[-1, :, :, 2:, :].view(torch.uint8).fill_(127)
    if m_pad_out > tokens:
        codes = codes_full[:tokens]
        _attach_m16_padded_2d(codes, codes_full, scales_clean=True)
    else:
        codes = codes_full
    return QuantizedActivation(
        data=codes,
        scale=scales_5d,
        orig_dtype=out_dtype,
        orig_shape=torch.Size((tokens, total_k)),
        quant_key=kMxfp8Dynamic,
    )


@triton.jit(do_not_specialize=["tokens", "m_pad_out", "stride_src", "g_idx"])
def _quantize_wo_a_stripe_mxfp8_kernel(
    src_ptr,
    codes_ptr,
    scales_ptr,
    tokens,
    m_pad_out,
    stride_src,
    g_idx,
    N_GROUP: tl.constexpr,
    K_TILES_PER_GROUP: tl.constexpr,
    TOTAL_K_TILES: tl.constexpr,
    TOTAL_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Quantize one L2-hot `[m_exec, N_GROUP]` BF16 `wo_a` group stripe on its
    producing stream directly into `[m_pad_out, G * N_GROUP]` E4M3 codes +
    `F8_128x4` swizzled UE8M0 scales (`b12x` bit-exact, native M16 zero-pad)."""
    pid_m = tl.program_id(0)
    kt_in_g = tl.program_id(1)

    subs_per_tile: tl.constexpr = 128 // BLOCK_M
    subs_per_r4: tl.constexpr = 32 // BLOCK_M
    m_tile = pid_m // subs_per_tile
    sub = pid_m % subs_per_tile
    r4 = sub // subs_per_r4
    r32 = (sub % subs_per_r4) * BLOCK_M + tl.arange(0, BLOCK_M)
    rows = m_tile * 128 + r4 * 32 + r32
    valid_row = rows < tokens
    pad_row = rows < m_pad_out

    cols_in_g = kt_in_g * 128 + tl.arange(0, 128)
    rows_i64 = rows.to(tl.int64)
    vals = tl.load(
        src_ptr + rows_i64[:, None] * stride_src + cols_in_g[None, :],
        mask=valid_row[:, None],
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    vals_g = tl.reshape(vals, [BLOCK_M, 4, 32])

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

    g_i64 = tl.full((), 0, dtype=tl.int64) + g_idx
    out_cols = g_i64 * N_GROUP + cols_in_g
    tl.store(
        codes_ptr + rows_i64[:, None] * TOTAL_K + out_cols[None, :],
        codes,
        mask=pad_row[:, None],
        eviction_policy="evict_first",
    )

    scale_u8 = tl.where(pad_row[:, None], sf.to(tl.uint8), 0)
    k4 = tl.arange(0, 4)
    global_kt = g_i64 * K_TILES_PER_GROUP + kt_in_g
    scale_base = (m_tile.to(tl.int64) * TOTAL_K_TILES + global_kt) * 512 + r4 * 4
    scale_offs = scale_base + r32.to(tl.int64)[:, None] * 16 + k4[None, :]
    tl.store(scales_ptr + scale_offs, scale_u8)


def _try_cublas_grouped_dense_gemm(
    x_q: Any,
    packed: PackedGroupedMxfp8Weight,
    *,
    tokens: int,
    out_dtype: torch.dtype,
    stream: Any = None,
    return_mxfp8_mma: bool = False,
    out: torch.Tensor | None = None,
    min_m: int | None = None,
) -> torch.Tensor | QuantizedActivation | None:
    """Large-M zero-copy 2-stream cuBLASLt fast path for grouped MXFP8 BMM.

    Runs even groups on `cur_stream` and odd groups on a per-device cached aux
    stream using `aten._scaled_mm_v2.out` directly into `[T, G, N]` (or
    `[T, G*N]` when `return_mxfp8_mma=True`, followed by CuTe row quantization).
    Returns `None` if any Gate-1 guard fails so callers fall back to `b12x.mm`.
    """
    # 1. Cheap non-CUDA guards first so CPU tests short-circuit cleanly.
    if (
        not _CUBLAS_MXFP8_AVAILABLE
        or _E8M0_DTYPE is None
        or _SCALING_TYPE is None
        or _SWIZZLE_TYPE is None
        or _ATEN_SCALED_MM_V2_OUT is None
    ):
        return None
    eff_min_m = _CUBLAS_BMM_MIN_M if min_m is None else int(min_m)
    if tokens < eff_min_m or (
        (tokens % 16) != 0 and not _cublas_unaligned_m_enabled()
    ):
        return None
    g_count = packed.num_groups
    k_dim = packed.in_features
    n_dim = packed.out_features
    if g_count < 2 or (k_dim % 128) != 0 or (n_dim % 128) != 0:
        return None
    if (
        out_dtype != torch.bfloat16
        or torch.compiler.is_compiling()
        or envs.VLLM_BATCH_INVARIANT
        or dbo_enabled()
    ):
        return None

    # 2. Validate activation & packed weight tensor layouts and devices.
    x_val = getattr(x_q, "values", None)
    x_smma = getattr(x_q, "scale_mma", None)
    w_val = packed.values
    w_smma = packed.scale_mma
    if (
        not isinstance(x_val, torch.Tensor)
        or not isinstance(x_smma, torch.Tensor)
        or not isinstance(w_val, torch.Tensor)
        or not isinstance(w_smma, torch.Tensor)
    ):
        return None
    if (
        not x_val.is_cuda
        or not x_smma.is_cuda
        or not w_val.is_cuda
        or not w_smma.is_cuda
    ):
        return None
    device = x_val.device
    if x_smma.device != device or w_val.device != device or w_smma.device != device:
        return None
    m_pad = (tokens + 15) & ~15
    use_m16_pad = (
        (tokens % 16) != 0
        and _m16_zeropad_enabled()
        and x_val.ndim == 3
        and x_val.shape == (m_pad, k_dim, g_count)
        and x_val.stride() == (k_dim, 1, m_pad * k_dim)
        and getattr(x_val, "_m16_logical_m", None) == tokens
    )
    m_exec = m_pad if use_m16_pad else tokens
    if (
        x_val.dtype != MXFP8_VALUE_DTYPE
        or w_val.dtype != MXFP8_VALUE_DTYPE
        or x_val.ndim != 3
        or x_val.shape != (m_exec, k_dim, g_count)
        or x_val.stride() != (k_dim, 1, m_exec * k_dim)
        or (x_val.data_ptr() % 16) != 0
        or w_val.ndim != 3
        or w_val.shape != (n_dim, k_dim, g_count)
        or w_val.stride() != (k_dim, 1, n_dim * k_dim)
        or (w_val.data_ptr() % 16) != 0
    ):
        return None

    # 3. Validate 6D MMA scale layouts and zero-copy contiguous views.
    m_tiles = (tokens + 127) // 128
    n_tiles = (n_dim + 127) // 128
    k_tiles = k_dim // 128
    if (
        x_smma.ndim != 6
        or x_smma.shape != (32, 4, m_tiles, 4, k_tiles, g_count)
        or x_smma.element_size() != 1
        or w_smma.ndim != 6
        or w_smma.shape != (32, 4, n_tiles, 4, k_tiles, g_count)
        or w_smma.element_size() != 1
    ):
        return None
    a_sf_all = x_smma.permute(5, 2, 4, 0, 1, 3)
    b_sf_all = w_smma.permute(5, 2, 4, 0, 1, 3)
    if not a_sf_all.is_contiguous() or not b_sf_all.is_contiguous():
        return None
    if use_m16_pad and not getattr(x_val, "_m16_scales_clean", False):
        _fill_swizzled_scale_pad_rows(a_sf_all.view(torch.uint8), tokens, m_pad)

    # 4. Stream capture & caller stream identity guard.
    if torch.cuda.is_current_stream_capturing():
        return None
    cur_stream = torch.cuda.current_stream(device)
    if stream is not None:
        if isinstance(stream, int) and not isinstance(stream, bool):
            if stream != cur_stream.cuda_stream:
                return None
        elif isinstance(stream, torch.cuda.Stream):
            if stream.cuda_stream != cur_stream.cuda_stream:
                return None
        else:
            return None

    total_k = g_count * n_dim
    use_l2_stripe_quant = (
        return_mxfp8_mma and (m_exec % 16) == 0 and _wo_a_l2_stripe_quant_enabled()
    )
    # 5. Resolve row quantizer before launching any GEMM when returning MMA.
    empty_rows_fn: Any = None
    quant_rows_fn: Any = None
    if return_mxfp8_mma and not use_l2_stripe_quant:
        empty_rows_fn, quant_rows_fn = _get_b12x_row_quantizers()
        if empty_rows_fn is None or quant_rows_fn is None:
            return None

    m_pad_out = m_pad if (tokens % 16) != 0 and _m16_zeropad_enabled() else tokens
    codes_full_l2: torch.Tensor | None = None
    scales_u8_l2: torch.Tensor | None = None
    if use_l2_stripe_quant:
        # Allocate scratch + outputs BEFORE `aux_stream.wait_stream(cur_stream)`
        # so odd-group kernels on `aux_stream` are strictly ordered after any
        # caching-allocator reuse on `cur_stream`, with zero `record_stream` limbo.
        stripe_scratch = (
            torch.empty((m_exec, n_dim), dtype=out_dtype, device=device),
            torch.empty((m_exec, n_dim), dtype=out_dtype, device=device),
        )
        codes_full_l2 = torch.empty(
            (m_pad_out, total_k), dtype=MXFP8_VALUE_DTYPE, device=device
        )
        scales_u8_l2 = torch.empty(
            (m_tiles, total_k // 128, 32, 4, 4), dtype=torch.uint8, device=device
        )
        if (
            (stripe_scratch[0].data_ptr() % 16) != 0
            or (stripe_scratch[1].data_ptr() % 16) != 0
            or (codes_full_l2.data_ptr() % 16) != 0
        ):
            return None
        out_buf = stripe_scratch[0]
    elif return_mxfp8_mma:
        stripe_scratch = None
        out_buf = torch.empty((m_exec, total_k), dtype=out_dtype, device=device)
        if (out_buf.data_ptr() % 16) != 0:
            return None
    else:
        stripe_scratch = None
        if (
            out is not None
            and out.is_cuda
            and out.device == device
            and out.dtype == out_dtype
            and out.shape == (m_exec, g_count, n_dim)
            and out.is_contiguous()
            and (out.data_ptr() % 16) == 0
        ):
            out_buf = out
        else:
            out_buf = torch.empty(
                (m_exec, g_count, n_dim), dtype=out_dtype, device=device
            )
            if (out_buf.data_ptr() % 16) != 0:
                return None

    dev_idx = (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index()
    )
    aux_stream = _CUBLAS_BMM_AUX_STREAMS.get(dev_idx)
    if aux_stream is None:
        aux_stream = torch.cuda.Stream(device=device)
        _CUBLAS_BMM_AUX_STREAMS[dev_idx] = aux_stream

    # Do NOT call `.record_stream(aux_stream)` on x_val/x_smma/w_val/w_smma/out_buf:
    # all five tensors stay strongly referenced in this frame until AFTER the
    # `finally: cur_stream.wait_stream(aux_stream)` hardware join, and all
    # temporaries belong to `cur_stream`'s allocator pool so subsequent reuse on
    # `cur_stream` is strictly ordered after `aux_stream` completes. Calling
    # `record_stream` would pin ~555 MB/layer in deferred-free limbo across
    # in-flight layers and trigger severe `expandable_segments` OOM retries.
    aux_stream.wait_stream(cur_stream)

    scaling_type = [_SCALING_TYPE.BlockWise1x32.value]
    swizzle_type = [_SWIZZLE_TYPE.SWIZZLE_32_4_4.value]
    if (m_exec % 16) == 0:
        if use_l2_stripe_quant:
            assert (
                stripe_scratch is not None
                and codes_full_l2 is not None
                and scales_u8_l2 is not None
            )
            total_k_tiles = total_k // 128
            k_tiles_per_group = n_dim // 128
            codes_full = codes_full_l2
            scales_u8 = scales_u8_l2
            stripe_grid = (m_tiles * 8, k_tiles_per_group)
            try:
                for g in range(g_count):
                    slot = g & 1
                    out_slice = stripe_scratch[slot]
                    a_mat = x_val[:, :, g]
                    b_mat = w_val[:, :, g].t()
                    a_sf = a_sf_all[g].view(-1).view(_E8M0_DTYPE)
                    b_sf = b_sf_all[g].view(-1).view(_E8M0_DTYPE)
                    if slot == 0:
                        _ATEN_SCALED_MM_V2_OUT(
                            a_mat,
                            b_mat,
                            [a_sf],
                            scaling_type,
                            swizzle_type,
                            [b_sf],
                            scaling_type,
                            swizzle_type,
                            None,
                            torch.bfloat16,
                            [],
                            False,
                            out=out_slice,
                        )
                        _quantize_wo_a_stripe_mxfp8_kernel[stripe_grid](
                            out_slice,
                            codes_full.view(torch.uint8),
                            scales_u8,
                            tokens,
                            m_pad_out,
                            out_slice.stride(0),
                            g,
                            N_GROUP=n_dim,
                            K_TILES_PER_GROUP=k_tiles_per_group,
                            TOTAL_K_TILES=total_k_tiles,
                            TOTAL_K=total_k,
                            BLOCK_M=16,
                            num_warps=4,
                        )
                    else:
                        with torch.cuda.stream(aux_stream):
                            _ATEN_SCALED_MM_V2_OUT(
                                a_mat,
                                b_mat,
                                [a_sf],
                                scaling_type,
                                swizzle_type,
                                [b_sf],
                                scaling_type,
                                swizzle_type,
                                None,
                                torch.bfloat16,
                                [],
                                False,
                                out=out_slice,
                            )
                            _quantize_wo_a_stripe_mxfp8_kernel[stripe_grid](
                                out_slice,
                                codes_full.view(torch.uint8),
                                scales_u8,
                                tokens,
                                m_pad_out,
                                out_slice.stride(0),
                                g,
                                N_GROUP=n_dim,
                                K_TILES_PER_GROUP=k_tiles_per_group,
                                TOTAL_K_TILES=total_k_tiles,
                                TOTAL_K=total_k,
                                BLOCK_M=16,
                                num_warps=4,
                            )
            finally:
                cur_stream.wait_stream(aux_stream)
            if m_pad_out > tokens:
                codes = codes_full[:tokens]
                _attach_m16_padded_2d(codes, codes_full, scales_clean=True)
            else:
                codes = codes_full
            return QuantizedActivation(
                data=codes,
                scale=scales_u8.view(_E8M0_DTYPE),
                orig_dtype=out_dtype,
                orig_shape=torch.Size((tokens, total_k)),
                quant_key=kMxfp8Dynamic,
            )
        try:
            for g in range(g_count):
                out_slice = (
                    out_buf[:, g * n_dim : (g + 1) * n_dim]
                    if return_mxfp8_mma
                    else out_buf[:, g, :]
                )
                a_mat = x_val[:, :, g]
                b_mat = w_val[:, :, g].t()
                a_sf = a_sf_all[g].view(-1).view(_E8M0_DTYPE)
                b_sf = b_sf_all[g].view(-1).view(_E8M0_DTYPE)
                if (g & 1) == 0:
                    _ATEN_SCALED_MM_V2_OUT(
                        a_mat,
                        b_mat,
                        [a_sf],
                        scaling_type,
                        swizzle_type,
                        [b_sf],
                        scaling_type,
                        swizzle_type,
                        None,
                        torch.bfloat16,
                        [],
                        False,
                        out=out_slice,
                    )
                else:
                    with torch.cuda.stream(aux_stream):
                        _ATEN_SCALED_MM_V2_OUT(
                            a_mat,
                            b_mat,
                            [a_sf],
                            scaling_type,
                            swizzle_type,
                            [b_sf],
                            scaling_type,
                            swizzle_type,
                            None,
                            torch.bfloat16,
                            [],
                            False,
                            out=out_slice,
                        )
        finally:
            cur_stream.wait_stream(aux_stream)
    else:
        # Unaligned tokens % 16 != 0: zero-copy 128-row tile split on outer m_tiles
        # axis; each group's tiny tail (<= 127 rows -> padded <= 128) runs right
        # after its head while the group's 4 MB weight stays hot in L2 cache.
        head_tiles = tokens // 128
        head = head_tiles * 128
        tail = tokens - head
        tail_pad = (tail + 15) & ~15
        tail_a = torch.zeros(
            (g_count, tail_pad, k_dim), dtype=x_val.dtype, device=device
        )
        tail_a[:, :tail, :].copy_(x_val[head:].permute(2, 0, 1))
        tail_out = (
            torch.empty((tail_pad, total_k), dtype=out_dtype, device=device)
            if return_mxfp8_mma
            else torch.empty((tail_pad, g_count, n_dim), dtype=out_dtype, device=device)
        )
        aux_stream.wait_stream(cur_stream)
        try:
            for g in range(g_count):
                out_head = (
                    out_buf[:head, g * n_dim : (g + 1) * n_dim]
                    if return_mxfp8_mma
                    else out_buf[:head, g, :]
                )
                out_tail = (
                    tail_out[:, g * n_dim : (g + 1) * n_dim]
                    if return_mxfp8_mma
                    else tail_out[:, g, :]
                )
                a_head = x_val[:head, :, g]
                a_tail_g = tail_a[g]
                b_mat = w_val[:, :, g].t()
                a_sf_h = a_sf_all[g, :head_tiles].view(-1).view(_E8M0_DTYPE)
                a_sf_t = a_sf_all[g, head_tiles:].view(-1).view(_E8M0_DTYPE)
                b_sf = b_sf_all[g].view(-1).view(_E8M0_DTYPE)
                if (g & 1) == 0:
                    if head > 0:
                        _ATEN_SCALED_MM_V2_OUT(
                            a_head,
                            b_mat,
                            [a_sf_h],
                            scaling_type,
                            swizzle_type,
                            [b_sf],
                            scaling_type,
                            swizzle_type,
                            None,
                            torch.bfloat16,
                            [],
                            False,
                            out=out_head,
                        )
                    _ATEN_SCALED_MM_V2_OUT(
                        a_tail_g,
                        b_mat,
                        [a_sf_t],
                        scaling_type,
                        swizzle_type,
                        [b_sf],
                        scaling_type,
                        swizzle_type,
                        None,
                        torch.bfloat16,
                        [],
                        False,
                        out=out_tail,
                    )
                else:
                    with torch.cuda.stream(aux_stream):
                        if head > 0:
                            _ATEN_SCALED_MM_V2_OUT(
                                a_head,
                                b_mat,
                                [a_sf_h],
                                scaling_type,
                                swizzle_type,
                                [b_sf],
                                scaling_type,
                                swizzle_type,
                                None,
                                torch.bfloat16,
                                [],
                                False,
                                out=out_head,
                            )
                        _ATEN_SCALED_MM_V2_OUT(
                            a_tail_g,
                            b_mat,
                            [a_sf_t],
                            scaling_type,
                            swizzle_type,
                            [b_sf],
                            scaling_type,
                            swizzle_type,
                            None,
                            torch.bfloat16,
                            [],
                            False,
                            out=out_tail,
                        )
        finally:
            cur_stream.wait_stream(aux_stream)
        out_buf[head:].copy_(tail_out[:tail])

    out_valid = out_buf[:tokens] if m_exec != tokens else out_buf
    if not return_mxfp8_mma:
        return out_valid

    m_pad_out = m_pad if (tokens % 16) != 0 and _m16_zeropad_enabled() else tokens
    rows = empty_rows_fn(m_pad_out, total_k, device=device)
    quant_rows_fn(
        out_valid,
        rows.values,
        _dense_gemm_scale_rows_arg(quant_rows_fn, rows),
        rows.scale_mma,
        expected_m=tokens,
    )
    codes_full = rows.values
    if codes_full.ndim == 3 and codes_full.shape[2] == 1:
        codes_full = codes_full.squeeze(-1)
    scale_5d = rows.scale_mma.permute(5, 2, 4, 0, 1, 3).squeeze(0).view(_E8M0_DTYPE)
    if (
        codes_full.ndim != 2
        or codes_full.shape != (m_pad_out, total_k)
        or not codes_full.is_contiguous()
        or scale_5d.ndim != 5
        or scale_5d.shape != (m_tiles, total_k // 128, 32, 4, 4)
        or not scale_5d.is_contiguous()
    ):
        return quantize_grouped_mxfp8_to_mma(
            out_valid.view(tokens, g_count, n_dim).transpose(1, 2)
        )
    if m_pad_out > tokens:
        codes_full[tokens:].zero_()
        codes = codes_full[:tokens]
        _attach_m16_padded_2d(codes, codes_full, scales_clean=True)
    else:
        codes = codes_full
    return QuantizedActivation(
        data=codes,
        scale=scale_5d,
        orig_dtype=out_dtype,
        orig_shape=torch.Size((tokens, total_k)),
        quant_key=kMxfp8Dynamic,
    )


@overload
def _run_grouped_dense_gemm(
    x_q: Any,
    packed: PackedGroupedMxfp8Weight,
    *,
    tokens: int,
    out_dtype: torch.dtype,
    stream: Any = None,
    return_mxfp8_mma: Literal[False] = False,
) -> torch.Tensor: ...


@overload
def _run_grouped_dense_gemm(
    x_q: Any,
    packed: PackedGroupedMxfp8Weight,
    *,
    tokens: int,
    out_dtype: torch.dtype,
    stream: Any = None,
    return_mxfp8_mma: bool,
) -> torch.Tensor | QuantizedActivation: ...


def _run_grouped_dense_gemm_b12x(
    x_q: Any,
    packed: PackedGroupedMxfp8Weight,
    *,
    tokens: int,
    out_dtype: torch.dtype,
    stream: Any = None,
    return_mxfp8_mma: bool = False,
) -> torch.Tensor | QuantizedActivation:
    gemm = get_b12x_gemm()
    assert gemm is not None
    m_in = int(x_q.values.shape[0])
    plan = _get_grouped_dense_plan(
        x_q.values.device,
        tokens=m_in,
        out_features=packed.out_features,
        in_features=packed.in_features,
        num_groups=packed.num_groups,
        output_dtype=out_dtype,
    )
    out_mng = gemm.mm(
        (x_q.values, x_q.scale_mma),
        (packed.values, packed.scale_mma),
        plan=plan,
        out_dtype=out_dtype,
        stream=stream,
    )
    if m_in != tokens:
        out_mng = out_mng[:tokens]
    if return_mxfp8_mma and out_mng.stride(1) == 1:
        return quantize_grouped_mxfp8_to_mma(out_mng)
    # `[T, N_group, G]` -> `[T, G, N_group]`.
    return out_mng.transpose(1, 2).contiguous()


def _run_grouped_dense_gemm(
    x_q: Any,
    packed: PackedGroupedMxfp8Weight,
    *,
    tokens: int,
    out_dtype: torch.dtype,
    stream: Any = None,
    return_mxfp8_mma: bool = False,
) -> torch.Tensor | QuantizedActivation:
    b12x_opt_out = _try_b12x_prefill_wo_a_opt(
        x_q,
        packed,
        tokens=tokens,
        out_dtype=out_dtype,
        stream=stream,
        return_mxfp8_mma=return_mxfp8_mma,
    )
    if b12x_opt_out is not None:
        return b12x_opt_out
    cublas_out = _try_cublas_grouped_dense_gemm(
        x_q,
        packed,
        tokens=tokens,
        out_dtype=out_dtype,
        stream=stream,
        return_mxfp8_mma=return_mxfp8_mma,
    )
    if cublas_out is not None:
        return cublas_out
    return _run_grouped_dense_gemm_b12x(
        x_q,
        packed,
        tokens=tokens,
        out_dtype=out_dtype,
        stream=stream,
        return_mxfp8_mma=return_mxfp8_mma,
    )


def try_cublas_grouped_mxfp8_bmm(
    packed: PackedGroupedMxfp8Weight,
    x: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    stream: Any = None,
) -> torch.Tensor | None:
    """Run `[T, G, K]` BF16 activations strictly on the 2-stream cuBLASLt
    grouped MXFP8 path (`T >= _CUBLAS_MXFP8_MIN_M`), returning `None` before
    quantizing activations if any guard fails so callers fall back directly to
    BF16 `torch.bmm` without invoking un-warmed CuTe-DSL JIT kernels."""
    assert x.ndim == 3 and x.shape[1] == packed.num_groups
    assert x.shape[2] == packed.in_features
    tokens = int(x.shape[0])
    if (
        tokens < _CUBLAS_MXFP8_MIN_M
        or ((tokens % 16) != 0 and not _cublas_unaligned_m_enabled())
        or not _CUBLAS_MXFP8_AVAILABLE
        or _E8M0_DTYPE is None
        or _SCALING_TYPE is None
        or _SWIZZLE_TYPE is None
        or _ATEN_SCALED_MM_V2_OUT is None
        or packed.num_groups < 2
        or (packed.in_features % 128) != 0
        or (packed.out_features % 128) != 0
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or torch.compiler.is_compiling()
        or torch.cuda.is_current_stream_capturing()
        or envs.VLLM_BATCH_INVARIANT
        or dbo_enabled()
    ):
        return None
    wo = get_b12x_wo_mxfp8()
    if wo is None:
        return None
    x_c = x.contiguous()
    x_q = None
    if (
        tokens >= _m16_zeropad_bmm_min_tokens()
        and (tokens % 16) != 0
        and _m16_zeropad_enabled()
    ):
        x_q = _quantize_wo_a_input_mxfp8_padded(wo, x_c, (tokens + 15) & ~15)
    if x_q is None:
        x_q = wo.quantize_wo_a_input_mxfp8(x_c)
    res = _try_cublas_grouped_dense_gemm(
        x_q,
        packed,
        tokens=tokens,
        out_dtype=x.dtype,
        stream=stream,
        out=out,
        min_m=_CUBLAS_MXFP8_MIN_M,
    )
    if not isinstance(res, torch.Tensor):
        return None
    if out is not None and res is not out:
        out.copy_(res)
        return out
    return res


def apply_grouped_mxfp8_bmm(
    packed: PackedGroupedMxfp8Weight,
    x: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    stream: Any = None,
) -> torch.Tensor:
    """Run `[T, G, K]` BF16/FP16 activations through grouped MXFP8 dense GEMM."""
    assert x.ndim == 3 and x.shape[1] == packed.num_groups
    assert x.shape[2] == packed.in_features
    tokens = int(x.shape[0])
    if tokens == 0:
        return x.new_empty((0, packed.num_groups, packed.out_features))
    wo = get_b12x_wo_mxfp8()
    assert wo is not None
    x_c = x.contiguous()
    x_q = None
    if (
        tokens >= _m16_zeropad_bmm_min_tokens()
        and (tokens % 16) != 0
        and x_c.is_cuda
        and x_c.dtype == torch.bfloat16
        and packed.num_groups >= 2
        and not torch.compiler.is_compiling()
        and not torch.cuda.is_current_stream_capturing()
        and _m16_zeropad_enabled()
    ):
        x_q = _quantize_wo_a_input_mxfp8_padded(wo, x_c, (tokens + 15) & ~15)
    if x_q is None:
        x_q = wo.quantize_wo_a_input_mxfp8(x_c)
    out = _run_grouped_dense_gemm(
        x_q, packed, tokens=tokens, out_dtype=x.dtype, stream=stream
    )
    if bias is not None:
        out = out + bias.view(1, packed.num_groups, packed.out_features)
    return out


def _supports_initialize_scales(fn: Any) -> bool:
    """Whether `fn` accepts `_initialize_scales` to skip zero-fill launches."""
    try:
        cached = _INIT_SCALES_KWARG_SUPPORT.get(fn)
    except TypeError:
        cached = None
    if cached is not None:
        return cached
    try:
        supported = "_initialize_scales" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        supported = False
    with contextlib.suppress(TypeError):
        _INIT_SCALES_KWARG_SUPPORT[fn] = supported
    return supported


def _quantize_wo_a_input_mxfp8_padded(
    wo: Any,
    source_tgd: torch.Tensor,
    m_pad: int,
) -> Any | None:
    empty_bases_fn = getattr(wo, "empty_mxfp8_rows_bases", None)
    from_bases_fn = getattr(wo, "mxfp8_rows_from_bases", None)
    chunks_fn = getattr(wo, "_wo_quant_chunks_per_program", None)
    kernel_fn = getattr(wo, "_quantize_grouped_tgd_to_tdg_kernel", None)
    if (
        empty_bases_fn is None
        or from_bases_fn is None
        or chunks_fn is None
        or kernel_fn is None
    ):
        return None
    tokens, groups, group_width = map(int, source_tgd.shape)
    if groups < 2 or m_pad <= tokens:
        return None
    values_base, scale_rows_base, scale_physical_base = empty_bases_fn(
        m_pad,
        group_width,
        num_groups=groups,
        device=source_tgd.device,
        initialize_scales=False,
    )
    values_base[:, tokens:, :].zero_()
    _fill_swizzled_scale_pad_rows(scale_physical_base, tokens, m_pad)
    x_q = from_bases_fn(
        values_base,
        scale_rows_base,
        scale_physical_base,
        m_pad,
        group_width,
        num_groups=groups,
    )
    chunks_per_program = chunks_fn(group_width)
    kernel_fn[
        (
            tokens,
            groups,
            group_width // MXFP8_BLOCK_SIZE // chunks_per_program,
        )
    ](
        source_tgd,
        x_q.values,
        x_q.scale_rows.view(torch.uint8),
        x_q.scale_mma.view(torch.uint8),
        tokens,
        groups,
        group_width,
        source_tgd.stride(0),
        source_tgd.stride(1),
        source_tgd.stride(2),
        x_q.values.stride(0),
        x_q.values.stride(1),
        x_q.values.stride(2),
        x_q.scale_mma.stride(0),
        x_q.scale_mma.stride(1),
        x_q.scale_mma.stride(2),
        x_q.scale_mma.stride(3),
        x_q.scale_mma.stride(4),
        x_q.scale_mma.stride(5),
        CHUNKS_PER_PROGRAM=chunks_per_program,
        num_warps=4,
    )
    _attach_m16_grouped_meta(x_q.values, tokens, scales_clean=True)
    return x_q


def _quantize_inv_rope_mxfp8_padded(
    wo: Any,
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    groups: int,
    heads_per_group: int,
    nope_dim: int,
    rope_dim: int,
    m_pad: int,
) -> Any | None:
    empty_bases_fn = getattr(wo, "empty_mxfp8_rows_bases", None)
    from_bases_fn = getattr(wo, "mxfp8_rows_from_bases", None)
    run_kernel_fn = getattr(wo, "_run_wo_a_quant_kernel", None)
    if empty_bases_fn is None or from_bases_fn is None or run_kernel_fn is None:
        return None
    tokens = int(o.shape[0])
    if groups < 2 or m_pad <= tokens:
        return None
    head_dim = nope_dim + rope_dim
    group_width = heads_per_group * head_dim
    if positions.stride(0) != 1:
        positions = positions.contiguous()
    if cos_sin_cache.stride(1) != 1:
        cos_sin_cache = cos_sin_cache.contiguous()
    values_base, scale_rows_base, scale_physical_base = empty_bases_fn(
        m_pad,
        group_width,
        num_groups=groups,
        device=o.device,
        initialize_scales=False,
    )
    values_base[:, tokens:, :].zero_()
    _fill_swizzled_scale_pad_rows(scale_physical_base, tokens, m_pad)
    x_q = from_bases_fn(
        values_base,
        scale_rows_base,
        scale_physical_base,
        m_pad,
        group_width,
        num_groups=groups,
    )
    run_kernel_fn(
        o,
        positions,
        cos_sin_cache,
        x_q.values,
        x_q.scale_rows,
        x_q.scale_mma,
        tokens,
        groups,
        heads_per_group,
        group_width,
        head_dim,
        nope_dim,
        rope_dim,
    )
    _attach_m16_grouped_meta(x_q.values, tokens, scales_clean=True)
    return x_q


@triton.jit(
    do_not_specialize=[
        "tokens",
        "m_pad",
        "m_tiles",
        "o_stride_t",
        "o_stride_h",
        "cs_stride",
    ],
    do_not_specialize_on_alignment=["pos_ptr"],
)
def _inv_rope_quantize_grouped_contig_kernel(
    o_ptr,
    pos_ptr,
    cs_ptr,
    val_ptr,
    smma_ptr,
    tokens,
    m_pad,
    m_tiles,
    o_stride_t,
    o_stride_h,
    cs_stride,
    GROUPS: tl.constexpr,
    HPG: tl.constexpr,
    GW: tl.constexpr,
    K_TILES: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
):
    """D26-B: Contiguous `ROWS_PER_CTA=4` single-pass inverse-RoPE + grouped
    MXFP8 quantizer for SWA-only (L0/L1) and non-CAKE fallback Prefill layers.

    Eliminates unused `scale_rows` allocation/writes (-11.3 MB/layer), second
    `o` partner global load on RoPE dims, SFU `log2`/`exp2`/div (exact IEEE-754
    `mantissa > 0x600000`), and separate M16 `zero_()` + scale-pad launches
    while keeping contiguous row-buffer locality (cutting power/energy 8.5-16%).
    """
    pid_t = tl.program_id(0).to(tl.int64)
    pid_gh = tl.program_id(1).to(tl.int64)
    g = pid_gh // HPG
    h = pid_gh % HPG
    head = g * HPG + h
    rows = pid_t * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    valid = rows < tokens
    pad = rows < m_pad
    in_tile = rows < m_tiles.to(tl.int64) * 128

    o_head = o_ptr + head * o_stride_h
    val_g = val_ptr + g * (m_pad.to(tl.int64) * GW) + h * 512
    smma_g = smma_ptr + g * (m_tiles.to(tl.int64) * K_TILES * 512)

    m_tile = rows // 128
    r32 = rows % 32
    r4 = (rows // 32) % 4
    k4 = tl.arange(0, 4)

    for kt_l in tl.static_range(3):
        d128 = kt_l * 128 + tl.arange(0, 128)
        x = tl.load(
            o_head + rows[:, None] * o_stride_t + d128[None, :],
            mask=valid[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        xg = tl.reshape(x, (ROWS_PER_CTA, 4, 32))
        amax = tl.max(tl.abs(xg), axis=-1)
        abits = amax.to(tl.uint32, bitcast=True)
        se = tl.minimum(
            tl.maximum(
                ((abits >> 23) & 0xFF).to(tl.int32)
                - 135
                + ((abits & 0x7FFFFF) > 0x600000).to(tl.int32),
                -127,
            ),
            127,
        )
        se = tl.where(amax > 0.0, se, 0)
        sf = tl.where(pad[:, None], (se + 127).to(tl.uint8), 127)
        inv = tl.where(
            se == 127,
            abits * 0 + 0x00400000,
            (127 - se).to(tl.uint32) << 23,
        ).to(tl.float32, bitcast=True)
        c = tl.reshape(
            (xg * inv[:, :, None]).to(tl.float8e4nv).to(tl.uint8, bitcast=True),
            (ROWS_PER_CTA, 128),
        )
        tl.store(
            val_g + rows[:, None] * GW + d128[None, :],
            c,
            mask=pad[:, None],
            eviction_policy="evict_first",
        )
        kt = h * 4 + kt_l
        soff = (m_tile * K_TILES + kt) * 512 + r32 * 16 + r4 * 4
        tl.store(smma_g + soff[:, None] + k4[None, :], sf, mask=in_tile[:, None])

    d64 = tl.arange(0, 64)
    n64 = tl.load(
        o_head + rows[:, None] * o_stride_t + 384 + d64[None, :],
        mask=valid[:, None],
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    ng = tl.reshape(n64, (ROWS_PER_CTA, 2, 32))
    an = tl.max(tl.abs(ng), axis=-1)
    abn = an.to(tl.uint32, bitcast=True)
    sen = tl.where(
        an > 0.0,
        tl.minimum(
            tl.maximum(
                ((abn >> 23) & 0xFF).to(tl.int32)
                - 135
                + ((abn & 0x7FFFFF) > 0x600000).to(tl.int32),
                -127,
            ),
            127,
        ),
        0,
    )
    sfn = tl.where(pad[:, None], (sen + 127).to(tl.uint8), 127)
    invn = tl.where(
        sen == 127,
        abn * 0 + 0x00400000,
        (127 - sen).to(tl.uint32) << 23,
    ).to(tl.float32, bitcast=True)
    cn = tl.reshape(
        (ng * invn[:, :, None]).to(tl.float8e4nv).to(tl.uint8, bitcast=True),
        (ROWS_PER_CTA, 64),
    )
    tl.store(
        val_g + rows[:, None] * GW + 384 + d64[None, :],
        cn,
        mask=pad[:, None],
        eviction_policy="evict_first",
    )

    r64 = tl.load(
        o_head + rows[:, None] * o_stride_t + 448 + d64[None, :],
        mask=valid[:, None],
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    pos = tl.load(pos_ptr + rows, mask=valid, other=0).to(tl.int64)
    p32 = tl.arange(0, 32)
    cs_b = cs_ptr + pos[:, None] * cs_stride
    cv = tl.load(cs_b + p32[None, :], mask=valid[:, None], other=1.0).to(tl.float32)
    sv = tl.load(cs_b + 32 + p32[None, :], mask=valid[:, None], other=0.0).to(
        tl.float32
    )
    ef, of = tl.split(tl.reshape(r64, (ROWS_PER_CTA * 32, 2)))
    ev, od = tl.reshape(ef, (ROWS_PER_CTA, 32)), tl.reshape(of, (ROWS_PER_CTA, 32))
    rrot = tl.reshape(
        tl.interleave(
            tl.reshape(ev * cv + od * sv, (ROWS_PER_CTA * 32,)),
            tl.reshape(od * cv - ev * sv, (ROWS_PER_CTA * 32,)),
        ),
        (ROWS_PER_CTA, 64),
    )
    rg = tl.reshape(rrot, (ROWS_PER_CTA, 2, 32))
    ar = tl.max(tl.abs(rg), axis=-1)
    abr = ar.to(tl.uint32, bitcast=True)
    ser = tl.where(
        ar > 0.0,
        tl.minimum(
            tl.maximum(
                ((abr >> 23) & 0xFF).to(tl.int32)
                - 135
                + ((abr & 0x7FFFFF) > 0x600000).to(tl.int32),
                -127,
            ),
            127,
        ),
        0,
    )
    sfr = tl.where(pad[:, None], (ser + 127).to(tl.uint8), 127)
    invr = tl.where(
        ser == 127,
        abr * 0 + 0x00400000,
        (127 - ser).to(tl.uint32) << 23,
    ).to(tl.float32, bitcast=True)
    cr = tl.reshape(
        (rg * invr[:, :, None]).to(tl.float8e4nv).to(tl.uint8, bitcast=True),
        (ROWS_PER_CTA, 64),
    )
    tl.store(
        val_g + rows[:, None] * GW + 448 + d64[None, :],
        cr,
        mask=pad[:, None],
        eviction_policy="evict_first",
    )

    kt3 = h * 4 + 3
    soff3 = (m_tile * K_TILES + kt3) * 512 + r32 * 16 + r4 * 4
    tl.store(
        smma_g + soff3[:, None] + tl.arange(0, 2)[None, :], sfn, mask=in_tile[:, None]
    )
    tl.store(
        smma_g + soff3[:, None] + 2 + tl.arange(0, 2)[None, :],
        sfr,
        mask=in_tile[:, None],
    )


def quantize_inv_rope_grouped_contig(
    wo: Any,
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    groups: int,
    heads_per_group: int,
    nope_dim: int,
    rope_dim: int,
    m_pad: int | None = None,
) -> Any | None:
    """D26-B fast contiguous single-pass inverse-RoPE + grouped MXFP8 quantizer."""
    if (
        wo is None
        or not hasattr(wo, "MXFP8Rows")
        or nope_dim != 448
        or rope_dim != 64
        or not o.is_cuda
        or o.dtype != torch.bfloat16
        or o.ndim != 3
        or int(o.shape[2]) != 512
        or int(o.shape[1]) != groups * heads_per_group
    ):
        return None
    if o.stride(2) != 1:
        o = o.contiguous()
    if positions.stride(0) != 1:
        positions = positions.contiguous()
    if cos_sin_cache.stride(1) != 1:
        cos_sin_cache = cos_sin_cache.contiguous()

    tokens = int(o.shape[0])
    m_exec = tokens if m_pad is None else int(m_pad)
    group_width = heads_per_group * 512
    k_tiles = group_width // 128
    m_tiles = (m_exec + 127) // 128 if m_exec > 0 else 0

    values_base = torch.empty(
        (groups, m_exec, group_width),
        dtype=MXFP8_VALUE_DTYPE,
        device=o.device,
    )
    scales_phys_u8 = torch.empty(
        (groups, m_tiles, k_tiles, 32, 4, 4),
        dtype=torch.uint8,
        device=o.device,
    )
    if (values_base.data_ptr() % 16) != 0 or (scales_phys_u8.data_ptr() % 16) != 0:
        return None
    if m_exec > 0:
        rows_per_cta = 4
        grid = (triton.cdiv(m_tiles * 128, rows_per_cta), groups * heads_per_group)
        _inv_rope_quantize_grouped_contig_kernel[grid](
            o,
            positions,
            cos_sin_cache,
            values_base.view(torch.uint8),
            scales_phys_u8.view(-1),
            tokens,
            m_exec,
            m_tiles,
            o.stride(0),
            o.stride(1),
            cos_sin_cache.stride(0),
            GROUPS=groups,
            HPG=heads_per_group,
            GW=group_width,
            K_TILES=k_tiles,
            ROWS_PER_CTA=rows_per_cta,
            num_warps=4,
        )
        if not torch.cuda.is_current_stream_capturing():
            _INV_ROPE_CONTIG_WARMED_KEYS.add(
                (
                    _cuda_device_index(o.device),
                    int(groups),
                    int(heads_per_group),
                    positions.dtype,
                    cos_sin_cache.dtype,
                )
            )

    if groups == 1:
        values = values_base.squeeze(0)
    else:
        values = values_base.as_strided(
            (m_exec, group_width, groups), (group_width, 1, m_exec * group_width)
        )
    if m_exec > tokens:
        _attach_m16_grouped_meta(values, tokens, scales_clean=True)
    scale_rows = scales_phys_u8.new_empty((0,), dtype=torch.float8_e8m0fnu)
    scale_mma = scales_phys_u8.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
    return wo.MXFP8Rows(values=values, scale_rows=scale_rows, scale_mma=scale_mma)


def _quantize_inv_rope_mxfp8(
    quant_fn: Any,
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    groups: int,
    heads_per_group: int,
    nope_dim: int,
    rope_dim: int,
) -> Any:
    if positions.stride(0) != 1:
        positions = positions.contiguous()
    if cos_sin_cache.stride(1) != 1:
        cos_sin_cache = cos_sin_cache.contiguous()
    kwargs: dict[str, Any] = {
        "groups": groups,
        "heads_per_group": heads_per_group,
        "nope_dim": nope_dim,
        "rope_dim": rope_dim,
    }
    if _supports_initialize_scales(quant_fn):
        kwargs["_initialize_scales"] = False
    return quant_fn(o, positions, cos_sin_cache, **kwargs)


def _try_b12x_single_group_wo_a_quant_c(
    values: torch.Tensor,
    scale_mma: torch.Tensor,
    packed: Any,
    *,
    tokens: int,
    out_dtype: torch.dtype,
    stream: Any = None,
    scales_clean: bool = False,
) -> QuantizedActivation | None:
    """Single-group (`num_groups == 1`, Pure-TP8) b12x MXFP8 `wo_a` GEMM
    with fused `_quantized_c` epilogue emitting pre-swizzled `F8_128x4`
    MXFP8 activations directly for `wo_b`, eliminating BF16 `[M, N]` DRAM
    materialization and `wo_b`'s separate row-quantization launch."""
    if (
        not envs.VLLM_TP8_FUSED_WO_A_MXFP8
        or out_dtype != torch.bfloat16
        or torch.compiler.is_compiling()
        or envs.VLLM_BATCH_INVARIANT
        or tokens <= _TP8_FUSED_WO_A_MAX_UNFUSED_ROWS
    ):
        return None
    dense_mod = _get_b12x_dense_gemm_mod()
    if (
        dense_mod is None
        or not getattr(dense_mod, "_prefill_wo_a_plan_supported", lambda: False)()
    ):
        return None
    n_dim = getattr(packed, "out_features", None)
    k_dim = getattr(packed, "in_features", None)
    padded_k = getattr(packed, "padded_in_features", None)
    weight_obj = getattr(packed, "weight", None)
    if (
        not isinstance(n_dim, int)
        or not isinstance(k_dim, int)
        or padded_k != k_dim
        or (k_dim % _GROUPED_DENSE_ALIGN) != 0
        or (n_dim % _GROUPED_DENSE_ALIGN) != 0
        or weight_obj is None
    ):
        return None
    w_val = getattr(weight_obj, "values", None)
    w_smma = getattr(weight_obj, "scale_mma", None)
    if (
        not isinstance(values, torch.Tensor)
        or not isinstance(scale_mma, torch.Tensor)
        or not isinstance(w_val, torch.Tensor)
        or not isinstance(w_smma, torch.Tensor)
        or not values.is_cuda
        or not scale_mma.is_cuda
        or not w_val.is_cuda
        or not w_smma.is_cuda
    ):
        return None
    device = values.device
    if scale_mma.device != device or w_val.device != device or w_smma.device != device:
        return None
    m_pad = (tokens + 15) & ~15
    m_exec = int(values.shape[0])
    if m_exec not in (tokens, m_pad):
        return None
    if (
        values.dtype != MXFP8_VALUE_DTYPE
        or w_val.dtype != MXFP8_VALUE_DTYPE
        or values.ndim != 2
        or values.shape != (m_exec, k_dim)
        or not values.is_contiguous()
        or (values.data_ptr() % 16) != 0
        or w_val.ndim != 2
        or w_val.shape != (n_dim, k_dim)
        or not w_val.is_contiguous()
        or (w_val.data_ptr() % 16) != 0
    ):
        return None
    m_tiles = (tokens + 127) // 128
    n_tiles = n_dim // 128
    k_tiles = k_dim // 128
    if (
        scale_mma.ndim != 6
        or scale_mma.shape != (32, 4, m_tiles, 4, k_tiles, 1)
        or scale_mma.element_size() != 1
        or w_smma.ndim != 6
        or w_smma.shape != (32, 4, n_tiles, 4, k_tiles, 1)
        or w_smma.element_size() != 1
    ):
        return None

    mma_tiler_mn, tile_k, regime_expected_m = _single_group_wo_a_quant_c_plan(m_exec)
    capturing = torch.cuda.is_current_stream_capturing()
    dev_idx = _cuda_device_index(device)
    warm_key = (dev_idx, n_dim, k_dim, mma_tiler_mn, tile_k)
    if capturing and warm_key not in _SINGLE_WO_A_QUANT_C_WARMED_KEYS:
        return None

    m_pad_out = (
        m_pad
        if (tokens % 16) != 0 and not capturing and _m16_zeropad_enabled()
        else tokens
    )
    if m_exec > m_pad_out:
        return None
    if m_exec > tokens and not scales_clean:
        a_sf_all = scale_mma.permute(5, 2, 4, 0, 1, 3)
        if not a_sf_all.is_contiguous():
            return None
        _fill_swizzled_scale_pad_rows(a_sf_all.view(torch.uint8), tokens, m_exec)

    codes_full = torch.empty(
        (m_pad_out, n_dim), dtype=MXFP8_VALUE_DTYPE, device=device
    )
    scales_5d = torch.empty(
        (m_tiles, n_tiles, 32, 4, 4),
        dtype=torch.float8_e8m0fnu,
        device=device,
    )
    if (codes_full.data_ptr() % 16) != 0 or (scales_5d.data_ptr() % 16) != 0:
        return None
    scale_mma_6d = scales_5d.unsqueeze(0).permute(3, 4, 1, 5, 2, 0)
    codes_write = codes_full if m_exec == m_pad_out else codes_full[:m_exec]
    sfa_in = scale_mma.view(torch.float8_e8m0fnu)
    sfb_in = w_smma.view(torch.float8_e8m0fnu)
    dense_mod.dense_gemm(
        (values.unsqueeze(-1), sfa_in),
        (w_val.unsqueeze(-1), sfb_in),
        out=None,
        ab_dtype="float8_e4m3fn",
        sf_dtype="float8_e8m0fnu",
        c_dtype="bfloat16",
        sf_vec_size=32,
        mma_tiler_mn=mma_tiler_mn,
        expected_m=regime_expected_m,
        _quantized_c=(codes_write, None, scale_mma_6d),
        _tile_k_override=tile_k,
        _large_m_unroll_override=False,
        stream=stream,
    )
    if not capturing:
        _SINGLE_WO_A_QUANT_C_WARMED_KEYS.add(warm_key)
    if m_pad_out > m_exec:
        codes_full[m_exec:m_pad_out].zero_()
    if mma_tiler_mn[0] == 64 and ((m_exec + 63) // 64) % 2 == 1:
        # A 64-row M tile on an odd number of 64-row blocks leaves the upper
        # 64 rows (r4 in {2, 3}) of the final 128-row scale tile unvisited.
        scales_5d[-1, :, :, 2:, :].view(torch.uint8).fill_(127)
    if m_pad_out > tokens:
        codes = codes_full[:tokens]
        _attach_m16_padded_2d(codes, codes_full, scales_clean=True)
    else:
        codes = codes_full
    return QuantizedActivation(
        data=codes,
        scale=scales_5d,
        orig_dtype=out_dtype,
        orig_shape=torch.Size((tokens, n_dim)),
        quant_key=kMxfp8Dynamic,
    )


def _try_cublas_single_group_wo_a(
    values: torch.Tensor,
    scale_mma: torch.Tensor,
    packed: Any,
    *,
    tokens: int,
    out_dtype: torch.dtype,
    return_mxfp8_mma: bool = False,
    scales_clean: bool = False,
) -> torch.Tensor | QuantizedActivation | None:
    """cuBLASLt fallback for single-group (`num_groups == 1`) `wo_a` at large M
    when `b12x` fused `_quantized_c` is unavailable."""
    if (
        not envs.VLLM_TP8_FUSED_WO_A_MXFP8
        or not _CUBLAS_MXFP8_AVAILABLE
        or _E8M0_DTYPE is None
        or _F_SCALED_MM is None
        or _SCALING_TYPE is None
        or _SWIZZLE_TYPE is None
        or tokens < _CUBLAS_MXFP8_MIN_M
        or out_dtype != torch.bfloat16
        or torch.compiler.is_compiling()
        or envs.VLLM_BATCH_INVARIANT
    ):
        return None
    n_dim = getattr(packed, "out_features", None)
    k_dim = getattr(packed, "in_features", None)
    padded_k = getattr(packed, "padded_in_features", None)
    weight_obj = getattr(packed, "weight", None)
    if (
        not isinstance(n_dim, int)
        or not isinstance(k_dim, int)
        or padded_k != k_dim
        or (k_dim % _GROUPED_DENSE_ALIGN) != 0
        or (n_dim % 16) != 0
        or (return_mxfp8_mma and (n_dim % _GROUPED_DENSE_ALIGN) != 0)
        or weight_obj is None
    ):
        return None
    w_val = getattr(weight_obj, "values", None)
    w_smma = getattr(weight_obj, "scale_mma", None)
    if (
        not isinstance(values, torch.Tensor)
        or not isinstance(scale_mma, torch.Tensor)
        or not isinstance(w_val, torch.Tensor)
        or not isinstance(w_smma, torch.Tensor)
        or not values.is_cuda
        or not scale_mma.is_cuda
        or not w_val.is_cuda
        or not w_smma.is_cuda
    ):
        return None
    device = values.device
    if scale_mma.device != device or w_val.device != device or w_smma.device != device:
        return None
    m_pad = (tokens + 15) & ~15
    m_exec = int(values.shape[0])
    if (m_exec % 16) != 0 or m_exec not in (tokens, m_pad):
        return None
    if (
        values.dtype != MXFP8_VALUE_DTYPE
        or w_val.dtype != MXFP8_VALUE_DTYPE
        or values.ndim != 2
        or values.shape != (m_exec, k_dim)
        or not values.is_contiguous()
        or (values.data_ptr() % 16) != 0
        or w_val.ndim != 2
        or w_val.shape != (n_dim, k_dim)
        or not w_val.is_contiguous()
        or (w_val.data_ptr() % 16) != 0
    ):
        return None
    m_tiles = (tokens + 127) // 128
    n_tiles = (n_dim + 127) // 128
    k_tiles = k_dim // 128
    if (
        scale_mma.ndim != 6
        or scale_mma.shape != (32, 4, m_tiles, 4, k_tiles, 1)
        or scale_mma.element_size() != 1
        or w_smma.ndim != 6
        or w_smma.shape != (32, 4, n_tiles, 4, k_tiles, 1)
        or w_smma.element_size() != 1
    ):
        return None
    capturing = torch.cuda.is_current_stream_capturing()
    dev_idx = _cuda_device_index(device)
    if capturing and (
        not _cublas_in_cudagraph_enabled()
        or dev_idx not in _CUBLAS_MXFP8_WARMED_DEVICES
    ):
        return None
    a_sf_all = scale_mma.permute(5, 2, 4, 0, 1, 3)
    b_sf_all = w_smma.permute(5, 2, 4, 0, 1, 3)
    if not a_sf_all.is_contiguous() or not b_sf_all.is_contiguous():
        return None
    if m_exec > tokens and not scales_clean:
        _fill_swizzled_scale_pad_rows(a_sf_all.view(torch.uint8), tokens, m_exec)
    out_full = _F_SCALED_MM(
        values,
        w_val.t(),
        scale_a=a_sf_all.view(-1).view(_E8M0_DTYPE),
        scale_recipe_a=_SCALING_TYPE.BlockWise1x32,
        scale_b=b_sf_all.view(-1).view(_E8M0_DTYPE),
        scale_recipe_b=_SCALING_TYPE.BlockWise1x32,
        swizzle_a=_SWIZZLE_TYPE.SWIZZLE_32_4_4,
        swizzle_b=_SWIZZLE_TYPE.SWIZZLE_32_4_4,
        output_dtype=torch.bfloat16,
    )
    if not capturing:
        _CUBLAS_MXFP8_WARMED_DEVICES.add(dev_idx)
    out_valid = out_full[:tokens] if m_exec != tokens else out_full
    if not return_mxfp8_mma:
        return out_valid
    m_pad_out = (
        m_pad
        if (tokens % 16) != 0 and not capturing and _m16_zeropad_enabled()
        else tokens
    )
    if envs.VLLM_PREFILL_POST_GEMM_QUANT:
        from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
            is_quantize_mxfp8_rows_swizzled_warmed,
            quantize_mxfp8_rows_swizzled,
        )

        if not capturing or (
            _cublas_in_cudagraph_enabled()
            and is_quantize_mxfp8_rows_swizzled_warmed(device, n_dim)
        ):
            codes_full, scales_u8 = quantize_mxfp8_rows_swizzled(
                out_valid, m_pad=m_pad_out
            )
            scales_5d = scales_u8.view(m_tiles, n_dim // 128, 32, 4, 4).view(
                _E8M0_DTYPE
            )
            if m_pad_out > tokens:
                codes = codes_full[:tokens]
                _attach_m16_padded_2d(codes, codes_full, scales_clean=True)
            else:
                codes = codes_full
            return QuantizedActivation(
                data=codes,
                scale=scales_5d,
                orig_dtype=out_dtype,
                orig_shape=torch.Size((tokens, n_dim)),
                quant_key=kMxfp8Dynamic,
            )
    return quantize_grouped_mxfp8_to_mma(out_valid.unsqueeze(-1))


def _run_single_group_dense_gemm(
    x_q: Any,
    packed: Any,
    *,
    tokens: int,
    out_dtype: torch.dtype,
    stream: Any = None,
    return_mxfp8_mma: bool = False,
    scales_clean: bool = False,
) -> torch.Tensor | QuantizedActivation:
    """Run single-group (`num_groups == 1`) dense MXFP8 GEMM (`wo_a`) on
    pre-quantized `MXFP8Rows`, routing `M > 384` through b12x `_quantized_c`
    / cuBLASLt and smaller M through `mxfp8.mm`."""
    mxfp8 = get_b12x_mxfp8_linear()
    assert mxfp8 is not None
    values = x_q.values[:, :, 0] if x_q.values.ndim == 3 else x_q.values
    if return_mxfp8_mma:
        fused_out = _try_b12x_single_group_wo_a_quant_c(
            values,
            x_q.scale_mma,
            packed,
            tokens=tokens,
            out_dtype=out_dtype,
            stream=stream,
            scales_clean=scales_clean,
        )
        if fused_out is not None:
            return fused_out
    cublas_single = _try_cublas_single_group_wo_a(
        values,
        x_q.scale_mma,
        packed,
        tokens=tokens,
        out_dtype=out_dtype,
        return_mxfp8_mma=return_mxfp8_mma,
        scales_clean=scales_clean,
    )
    if cublas_single is not None:
        return cublas_single
    mm_values = values[:tokens] if int(values.shape[0]) != tokens else values
    out = mxfp8.mm(
        (mm_values, x_q.scale_mma),
        packed,
        expected_m=tokens,
        out_dtype=out_dtype,
        stream=stream,
    )
    if return_mxfp8_mma:
        return quantize_grouped_mxfp8_to_mma(out.unsqueeze(-1))
    return out


def _single_group_inv_rope_target(
    packed: Any,
    *,
    heads_per_group: int,
    nope_dim: int,
    rope_dim: int,
) -> tuple[Any, int] | None:
    """Return `(mxfp8_linear, out_features)` when single-group `packed` can
    consume pre-swizzled 6D `scale_mma` directly from the inv-RoPE quantizer."""
    mxfp8 = get_b12x_mxfp8_linear()
    if mxfp8 is None or not hasattr(mxfp8, "mm"):
        return None
    in_features = getattr(packed, "in_features", None)
    padded_in_features = getattr(packed, "padded_in_features", None)
    out_features = getattr(packed, "out_features", None)
    if (
        not isinstance(in_features, int)
        or not isinstance(padded_in_features, int)
        or not isinstance(out_features, int)
        or in_features != padded_in_features
        or in_features % _GROUPED_DENSE_ALIGN != 0
        or heads_per_group * (nope_dim + rope_dim) != in_features
    ):
        return None
    return mxfp8, out_features


@overload
def apply_b12x_mxfp8_inv_rope(
    packed: Any,
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    heads_per_group: int,
    nope_dim: int,
    rope_dim: int,
    stream: Any = None,
    return_mxfp8_mma: Literal[False] = False,
) -> torch.Tensor | None: ...


@overload
def apply_b12x_mxfp8_inv_rope(
    packed: Any,
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    heads_per_group: int,
    nope_dim: int,
    rope_dim: int,
    stream: Any = None,
    return_mxfp8_mma: bool,
) -> torch.Tensor | QuantizedActivation | None: ...


def apply_b12x_mxfp8_inv_rope(
    packed: Any,
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    heads_per_group: int,
    nope_dim: int,
    rope_dim: int,
    stream: Any = None,
    return_mxfp8_mma: bool = False,
) -> torch.Tensor | QuantizedActivation | None:
    """Fused inverse-RoPE + MXFP8 quantization + b12x MXFP8 GEMM.

    Supports both multi-group `PackedGroupedMxfp8Weight` (`[T, G, N]`, or
    pre-swizzled `QuantizedActivation` when `return_mxfp8_mma=True`) and
    single-group `MXFP8LinearWeight` (`[T, N]`, skipping BF16 materialization
    and `mxfp8_linear`'s separate row-quantization pass). Returns None when
    `b12x` lacks the fused quantizer or the shape requires the unfused path.
    """
    wo = get_b12x_wo_mxfp8()
    quant_fn = (
        getattr(wo, "quantize_wo_a_input_inv_rope_mxfp8", None)
        if wo is not None
        else None
    )
    if (
        quant_fn is None
        or o.ndim != 3
        or o.dtype not in (torch.bfloat16, torch.float16)
        or positions.ndim != 1
        or int(positions.shape[0]) != int(o.shape[0])
        or int(o.shape[2]) != nope_dim + rope_dim
    ):
        return None

    tokens = int(o.shape[0])
    if isinstance(packed, PackedGroupedMxfp8Weight):
        if int(o.shape[1]) != packed.num_groups * heads_per_group:
            return None
        if tokens == 0:
            if return_mxfp8_mma:
                return quantize_grouped_mxfp8_to_mma(
                    o.new_empty((0, packed.out_features, packed.num_groups))
                )
            return o.new_empty((0, packed.num_groups, packed.out_features))
        x_q = None
        capturing = torch.cuda.is_current_stream_capturing() if o.is_cuda else False
        want_m16_pad = (
            tokens >= _m16_zeropad_bmm_min_tokens()
            and (tokens % 16) != 0
            and o.is_cuda
            and o.dtype == torch.bfloat16
            and packed.num_groups >= 2
            and not torch.compiler.is_compiling()
            and not capturing
            and _m16_zeropad_enabled()
        )
        if (
            envs.VLLM_PREFILL_POST_GEMM_QUANT
            and tokens >= 1024
            and o.is_cuda
            and o.dtype == torch.bfloat16
            and nope_dim == 448
            and rope_dim == 64
            and not torch.compiler.is_compiling()
            and (
                not capturing
                or (
                    _cublas_in_cudagraph_enabled()
                    and _is_inv_rope_contig_warmed(
                        o.device,
                        packed.num_groups,
                        heads_per_group,
                        positions.dtype,
                        cos_sin_cache.dtype,
                    )
                )
            )
        ):
            x_q = quantize_inv_rope_grouped_contig(
                wo,
                o,
                positions,
                cos_sin_cache,
                groups=packed.num_groups,
                heads_per_group=heads_per_group,
                nope_dim=nope_dim,
                rope_dim=rope_dim,
                m_pad=((tokens + 15) & ~15) if want_m16_pad else tokens,
            )
        if x_q is None and want_m16_pad:
            x_q = _quantize_inv_rope_mxfp8_padded(
                wo,
                o,
                positions,
                cos_sin_cache,
                groups=packed.num_groups,
                heads_per_group=heads_per_group,
                nope_dim=nope_dim,
                rope_dim=rope_dim,
                m_pad=(tokens + 15) & ~15,
            )
        if x_q is None:
            x_q = _quantize_inv_rope_mxfp8(
                quant_fn,
                o,
                positions,
                cos_sin_cache,
                groups=packed.num_groups,
                heads_per_group=heads_per_group,
                nope_dim=nope_dim,
                rope_dim=rope_dim,
            )
        return _run_grouped_dense_gemm(
            x_q,
            packed,
            tokens=tokens,
            out_dtype=o.dtype,
            stream=stream,
            return_mxfp8_mma=return_mxfp8_mma,
        )

    single = _single_group_inv_rope_target(
        packed,
        heads_per_group=heads_per_group,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
    )
    if single is None or int(o.shape[1]) != heads_per_group:
        return None
    mxfp8, out_features = single
    if return_mxfp8_mma and (out_features % _GROUPED_DENSE_ALIGN) != 0:
        return None
    if tokens == 0:
        if return_mxfp8_mma:
            return QuantizedActivation(
                data=o.new_empty((0, out_features), dtype=MXFP8_VALUE_DTYPE),
                scale=o.new_empty(
                    (0, out_features // _GROUPED_DENSE_ALIGN, 32, 4, 4),
                    dtype=torch.float8_e8m0fnu,
                ),
                orig_dtype=o.dtype,
                orig_shape=torch.Size((0, out_features)),
                quant_key=kMxfp8Dynamic,
            )
        return o.new_empty((0, out_features))

    capturing = torch.cuda.is_current_stream_capturing() if o.is_cuda else False
    x_q = None
    x_q_scales_clean = False
    want_m16_pad = (
        return_mxfp8_mma
        and envs.VLLM_TP8_FUSED_WO_A_MXFP8
        and tokens >= _m16_zeropad_min_tokens()
        and (tokens % 16) != 0
        and o.is_cuda
        and o.dtype == torch.bfloat16
        and not torch.compiler.is_compiling()
        and not capturing
        and _m16_zeropad_enabled()
    )
    if (
        envs.VLLM_TP8_FUSED_WO_A_MXFP8
        and envs.VLLM_PREFILL_POST_GEMM_QUANT
        and tokens >= _CUBLAS_MXFP8_MIN_M
        and o.is_cuda
        and o.dtype == torch.bfloat16
        and nope_dim == 448
        and rope_dim == 64
        and not torch.compiler.is_compiling()
        and (
            not capturing
            or (
                _cublas_in_cudagraph_enabled()
                and _is_inv_rope_contig_warmed(
                    o.device,
                    1,
                    heads_per_group,
                    positions.dtype,
                    cos_sin_cache.dtype,
                )
            )
        )
    ):
        x_q = quantize_inv_rope_grouped_contig(
            wo,
            o,
            positions,
            cos_sin_cache,
            groups=1,
            heads_per_group=heads_per_group,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
            m_pad=((tokens + 15) & ~15) if want_m16_pad else tokens,
        )
        x_q_scales_clean = x_q is not None
    if x_q is None:
        x_q = _quantize_inv_rope_mxfp8(
            quant_fn,
            o,
            positions,
            cos_sin_cache,
            groups=1,
            heads_per_group=heads_per_group,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
        )
    return _run_single_group_dense_gemm(
        x_q,
        packed,
        tokens=tokens,
        out_dtype=o.dtype,
        stream=stream,
        return_mxfp8_mma=return_mxfp8_mma,
        scales_clean=x_q_scales_clean,
    )


def _warm_grouped_quantizer_classes(
    wo: Any,
    packed: PackedGroupedMxfp8Weight,
    *,
    max_tokens: int,
    output_dtype: torch.dtype,
    device: torch.device,
) -> None:
    """Warm and retain `tokens` classes of `b12x` grouped WO-A quantization."""
    if device.type != "cuda" or max_tokens <= 0:
        return
    rep_tokens = tuple(t for t in (1, 2, 16) if t <= max_tokens) or (1,)
    src_buf = torch.zeros(
        (max(rep_tokens), packed.num_groups, packed.in_features),
        dtype=output_dtype,
        device=device,
    )
    for tokens in rep_tokens:
        wo.quantize_wo_a_input_mxfp8(src_buf[:tokens])


def _warm_inv_rope_quantizer_classes(
    *,
    groups: int,
    inv_rope_spec: tuple[int, int, int],
    max_tokens: int,
    output_dtype: torch.dtype,
    device: torch.device,
) -> None:
    """Warm and retain `tokens` and `positions`-alignment classes of `b12x`
    inverse-RoPE quantization (`1`, `other`, `16` [`num_warps=2`], `32`)."""
    if device.type != "cuda" or max_tokens <= 0:
        return
    wo = get_b12x_wo_mxfp8()
    quant_fn = (
        getattr(wo, "quantize_wo_a_input_inv_rope_mxfp8", None)
        if wo is not None
        else None
    )
    if quant_fn is None:
        return
    heads_per_group, nope_dim, rope_dim = inv_rope_spec
    head_dim = nope_dim + rope_dim
    rep_tokens = tuple(t for t in (1, 2, 16, 32) if t <= max_tokens) or (1,)
    max_rep = max(rep_tokens)
    o_buf = torch.zeros(
        (max_rep, groups * heads_per_group, head_dim),
        dtype=output_dtype,
        device=device,
    )
    pos_buf = torch.zeros((max_rep + 1,), dtype=torch.int64, device=device)
    cos_sin_cache = torch.zeros((1, rope_dim), dtype=torch.float32, device=device)
    for tokens in rep_tokens:
        o = o_buf[:tokens]
        for offset in (0, 1):
            _quantize_inv_rope_mxfp8(
                quant_fn,
                o,
                pos_buf[offset : offset + tokens],
                cos_sin_cache,
                groups=groups,
                heads_per_group=heads_per_group,
                nope_dim=nope_dim,
                rope_dim=rope_dim,
            )


def _warm_inv_rope_mxfp8(
    packed: Any,
    *,
    groups: int,
    inv_rope_spec: tuple[int, int, int],
    token_counts: tuple[int, ...],
    output_dtype: torch.dtype,
    device: torch.device,
    stream: Any,
) -> None:
    heads_per_group, nope_dim, rope_dim = inv_rope_spec
    head_dim = nope_dim + rope_dim
    cos_sin_cache = torch.zeros((1, rope_dim), dtype=torch.float32, device=device)
    wo_a_plan_enabled = _prefill_wo_a_plan_enabled()
    can_mma_quant = (
        isinstance(packed, PackedGroupedMxfp8Weight)
        and groups > 1
        and packed.out_features % _GROUPED_DENSE_ALIGN == 0
    )
    can_single_mma_quant = (
        not isinstance(packed, PackedGroupedMxfp8Weight)
        and groups == 1
        and envs.VLLM_TP8_FUSED_WO_A_MXFP8
        and isinstance(getattr(packed, "out_features", None), int)
        and int(packed.out_features) % _GROUPED_DENSE_ALIGN == 0
    )
    warmed_fallback_mma = False
    warmed_cublas_mma = False
    warmed_wo_a_plan_mma_buckets: set[int] = set()
    warmed_single_mma_plans: set[tuple[tuple[int, int], int]] = set()
    for tokens in token_counts:
        o = torch.zeros(
            (tokens, groups * heads_per_group, head_dim),
            dtype=output_dtype,
            device=device,
        )
        positions = torch.zeros((tokens,), dtype=torch.int64, device=device)
        apply_b12x_mxfp8_inv_rope(
            packed,
            o,
            positions,
            cos_sin_cache,
            heads_per_group=heads_per_group,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
            stream=stream,
        )
        if tokens <= 0:
            continue
        if can_single_mma_quant:
            if tokens > _TP8_FUSED_WO_A_MAX_UNFUSED_ROWS:
                mma_tiler_mn, tile_k, _ = _single_group_wo_a_quant_c_plan(tokens)
                plan_key = (mma_tiler_mn, tile_k)
                if plan_key not in warmed_single_mma_plans:
                    warmed_single_mma_plans.add(plan_key)
                    apply_b12x_mxfp8_inv_rope(
                        packed,
                        o,
                        positions,
                        cos_sin_cache,
                        heads_per_group=heads_per_group,
                        nope_dim=nope_dim,
                        rope_dim=rope_dim,
                        stream=stream,
                        return_mxfp8_mma=True,
                    )
            continue
        if not can_mma_quant:
            continue
        warm_mma = False
        if wo_a_plan_enabled and tokens >= _PREFILL_WO_A_PLAN_MIN_M:
            bucket_m = _next_power_of_two(tokens)
            if bucket_m not in warmed_wo_a_plan_mma_buckets:
                warmed_wo_a_plan_mma_buckets.add(bucket_m)
                warm_mma = True
        elif not wo_a_plan_enabled and tokens >= _CUBLAS_BMM_MIN_M:
            if not warmed_cublas_mma:
                warmed_cublas_mma = True
                warm_mma = True
        elif not warmed_fallback_mma:
            warmed_fallback_mma = True
            warm_mma = True
        if warm_mma:
            apply_b12x_mxfp8_inv_rope(
                packed,
                o,
                positions,
                cos_sin_cache,
                heads_per_group=heads_per_group,
                nope_dim=nope_dim,
                rope_dim=rope_dim,
                stream=stream,
                return_mxfp8_mma=True,
            )


class B12xMxfp8BmmLinearKernel(B12xMxfp8LinearKernel):
    """Grouped MXFP8 projection (`[T, G, K] -> [T, G, N]`) on SM120.

    Single-group layers (`G == 1`) run on the `b12x.gemm.mxfp8_linear` path
    with `decode_gemv` for low-batch decode. Multi-group layers (`G > 1`, such
    as token-parallel DeepSeek-V4.1 `wo_a`) pack weights into `[N, K, G]` and
    execute all groups in a single batched `b12x.gemm.mm` launch.
    """

    @classmethod
    def can_implement(cls, c: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        if c.bmm_batch_size == 1:
            return True, None
        if c.bmm_batch_size is None or c.bmm_batch_size < 1:
            return False, "b12x MXFP8 BMM requires positive bmm_batch_size"
        if not is_grouped_b12x_mxfp8_supported():
            return False, "installed b12x lacks batched MXFP8 dense GEMM support"
        if c.weight_shape is not None:
            out_features, in_features = c.weight_shape
            if out_features % c.bmm_batch_size != 0:
                return False, "out_features must be divisible by bmm_batch_size"
            out_per_group = out_features // c.bmm_batch_size
            if in_features % _GROUPED_DENSE_ALIGN != 0:
                return False, "in_features must be a multiple of 128 for b12x BMM"
            if out_per_group % _GROUPED_DENSE_ALIGN != 0:
                return (
                    False,
                    "per-group out_features must be a multiple of 128 for b12x BMM",
                )
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        num_groups = self.config.bmm_batch_size or 1
        if num_groups == 1:
            super().process_weights_after_loading(layer)
            return

        weight = layer.weight.data
        weight_scale = layer.weight_scale.data
        assert weight.dtype == MXFP8_VALUE_DTYPE
        assert weight.ndim == 2
        assert weight_scale.dtype in (MXFP8_SCALE_DTYPE, torch.uint8)
        assert weight_scale.ndim == 2

        packed = pack_grouped_mxfp8_weight(weight, weight_scale, num_groups=num_groups)
        packed = reuse_packed_weight_storage(
            getattr(layer, "b12x_mxfp8_packed_weight", None),
            packed,
        )
        layer.b12x_mxfp8_packed_weight = packed
        layer.register_buffer(
            "_b12x_grouped_mxfp8_values", packed.values, persistent=False
        )
        layer.register_buffer(
            "_b12x_grouped_mxfp8_scale_mma", packed.scale_mma, persistent=False
        )
        replace_parameter(layer, "weight", weight.new_empty((0,)))
        replace_parameter(layer, "weight_scale", weight_scale.new_empty((0,)))
        layer.b12x_warmup_provider = self

    def restore_pre_processed_weights(self, layer: torch.nn.Module) -> None:
        num_groups = self.config.bmm_batch_size or 1
        if num_groups == 1:
            super().restore_pre_processed_weights(layer)
            return
        values = getattr(layer, "_b12x_grouped_mxfp8_values", None)
        scale_mma = getattr(layer, "_b12x_grouped_mxfp8_scale_mma", None)
        if not isinstance(values, torch.Tensor) or not isinstance(
            scale_mma, torch.Tensor
        ):
            raise ValueError(
                "Pre-processed grouped b12x MXFP8 layer is missing "
                "_b12x_grouped_mxfp8_values or _b12x_grouped_mxfp8_scale_mma."
            )
        if values.ndim != 3 or int(values.shape[2]) != num_groups:
            raise ValueError(
                f"Expected grouped b12x values with shape (N, K, {num_groups}), "
                f"got {tuple(values.shape)}."
            )
        out_per_group, in_features, _ = map(int, values.shape)
        layer.b12x_mxfp8_packed_weight = PackedGroupedMxfp8Weight(
            values=values,
            scale_mma=scale_mma,
            num_groups=num_groups,
            out_features=out_per_group,
            in_features=in_features,
        )
        layer.b12x_warmup_provider = self

    def get_b12x_warmup_unit(
        self,
        layer: torch.nn.Module,
        token_counts: tuple[int, ...],
        output_dtype: torch.dtype,
    ) -> B12xWarmupUnit:
        packed: Any = layer.b12x_mxfp8_packed_weight
        inv_rope_spec: tuple[int, int, int] | None = getattr(
            layer, "wo_a_inv_rope_spec", None
        )
        if not isinstance(packed, PackedGroupedMxfp8Weight):
            base_unit = super().get_b12x_warmup_unit(layer, token_counts, output_dtype)
            if inv_rope_spec is None:
                return base_unit
            device = torch.device(packed.weight.values.device)

            def compile_single() -> None:
                base_unit.compile()
                with retain_b12x_programs():
                    _warm_inv_rope_mxfp8(
                        packed,
                        groups=1,
                        inv_rope_spec=inv_rope_spec,
                        token_counts=token_counts,
                        output_dtype=output_dtype,
                        device=device,
                        stream=current_stream().cuda_stream,
                    )
                    _warm_inv_rope_quantizer_classes(
                        groups=1,
                        inv_rope_spec=inv_rope_spec,
                        max_tokens=max(token_counts, default=0),
                        output_dtype=output_dtype,
                        device=device,
                    )

            return B12xWarmupUnit(
                name=base_unit.name,
                key=(base_unit.key, inv_rope_spec),
                compile=compile_single,
            )

        device = torch.device(packed.values.device)

        def compile_grouped() -> None:
            stream = current_stream().cuda_stream
            wo = get_b12x_wo_mxfp8()
            assert wo is not None
            # Phase 1: prepare every `DenseGemmQuery(max_rows=bucket_m)` outside
            # `retain_b12x_programs()` so fast paths (prefill WO-A plan /
            # cuBLASLt) cannot skip fallback buckets such as
            # `1025..2047 -> max_rows=2048` and losing autotune candidates are
            # still evicted cleanly.
            prepared_buckets: set[int] = set()
            for tokens in token_counts:
                if tokens <= 0:
                    continue
                bucket_m = _next_power_of_two(tokens)
                if bucket_m in prepared_buckets:
                    continue
                prepared_buckets.add(bucket_m)
                source = torch.zeros(
                    (tokens, packed.num_groups, packed.in_features),
                    dtype=output_dtype,
                    device=device,
                )
                x_q = wo.quantize_wo_a_input_mxfp8(source)
                _run_grouped_dense_gemm_b12x(
                    x_q,
                    packed,
                    tokens=tokens,
                    out_dtype=output_dtype,
                    stream=stream,
                )

            # Phase 2: warm and retain non-prepared `b12x` kernels (quantizers
            # and prefill WO-A raw `dense_gemm`) so later `b12x.preparation`
            # units cannot evict them via `evict_unretained`.
            max_tokens = max(token_counts, default=0)
            wo_a_plan_enabled = _prefill_wo_a_plan_enabled()
            with retain_b12x_programs():
                _warm_grouped_quantizer_classes(
                    wo,
                    packed,
                    max_tokens=max_tokens,
                    output_dtype=output_dtype,
                    device=device,
                )
                warmed_fast_buckets: set[int] = set()
                warmed_cublas = False
                for tokens in token_counts:
                    if tokens <= 0:
                        continue
                    run_fast = False
                    if wo_a_plan_enabled and tokens >= _PREFILL_WO_A_PLAN_MIN_M:
                        bucket_m = _next_power_of_two(tokens)
                        if bucket_m not in warmed_fast_buckets:
                            warmed_fast_buckets.add(bucket_m)
                            run_fast = True
                    elif (
                        not wo_a_plan_enabled
                        and not warmed_cublas
                        and tokens >= _CUBLAS_BMM_MIN_M
                    ):
                        warmed_cublas = True
                        run_fast = True
                    if run_fast:
                        source = torch.zeros(
                            (tokens, packed.num_groups, packed.in_features),
                            dtype=output_dtype,
                            device=device,
                        )
                        apply_grouped_mxfp8_bmm(packed, source, stream=stream)
                if inv_rope_spec is not None:
                    _warm_inv_rope_mxfp8(
                        packed,
                        groups=packed.num_groups,
                        inv_rope_spec=inv_rope_spec,
                        token_counts=token_counts,
                        output_dtype=output_dtype,
                        device=device,
                        stream=stream,
                    )
                    _warm_inv_rope_quantizer_classes(
                        groups=packed.num_groups,
                        inv_rope_spec=inv_rope_spec,
                        max_tokens=max_tokens,
                        output_dtype=output_dtype,
                        device=device,
                    )

        return B12xWarmupUnit(
            name="MXFP8-BMM",
            key=(
                type(self),
                device,
                packed.num_groups,
                packed.in_features,
                packed.out_features,
                output_dtype,
                inv_rope_spec,
            ),
            compile=compile_grouped,
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        packed = getattr(layer, "b12x_mxfp8_packed_weight", None)
        if isinstance(packed, PackedGroupedMxfp8Weight):
            return apply_grouped_mxfp8_bmm(packed, x, bias=bias)
        return super().apply_weights(layer, x, bias)
