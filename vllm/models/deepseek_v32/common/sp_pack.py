# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pre-all-gather packing and post-all-gather unpacking for DeepseekV32 SP.

Under sequence parallelism each TP rank projects only its local token shard
`[M_local, q_lora_rank + kv_lora_rank + qk_rope_head_dim]` (and optional
indexer `kw`) before gathering across TP ranks. Because `q_a_layernorm` +
per-token FP8 quantization and `kv_a_layernorm` + `k_pe` RoPE + packed MLA
cache quantization are row-independent, running them on the local shard before
the all-gather is bit-exact with running them after, cuts all-gather wire bytes
by 37-53%, eliminates 8x redundant compute, and avoids a separate `torch.cat`
and `write_nvfp4_mla_cache` launch.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from vllm.model_executor.layers.fusion.quant_activation import (
    FP8_E4M3_MAX,
    QuantizedActivation,
    fp8_min_scale,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
)
from vllm.models.deepseek_v32.common.kernels import _get_cos_sin, _rms_norm
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.triton_utils.hadamard import normalized_fwht

PACK_KV_NONE = 0
PACK_KV_NVFP4_SM120 = 1
PACK_KV_FP8_DS_MLA = 2

_NVFP4_SM120_ROW_BYTES = 416
_FP8_DS_MLA_ROW_BYTES = 656

_FP8_DTYPE = current_platform.fp8_dtype()
_USE_FNUZ = torch.float8_e4m3fnuz == _FP8_DTYPE
_FP8_MAX = 224.0 if _USE_FNUZ else FP8_E4M3_MAX
_FP8_MIN_SCALE = fp8_min_scale(_FP8_MAX)


@dataclass(frozen=True, slots=True)
class SpQkvPackSpec:
    """16-byte-aligned row layout for a packed SP QKV(+KW) all-gather."""

    q_dim: int
    kv_dim: int
    pe_dim: int
    kw_dim: int
    elem_bytes: int
    pack_q_fp8: bool
    pack_kv_mode: int
    q_off: int
    kv_off: int
    kv_bytes: int
    kw_off: int
    kw_bytes: int
    scale_off: int
    row_bytes: int


def compute_sp_qkv_pack_spec(
    *,
    q_dim: int,
    kv_dim: int,
    pe_dim: int,
    kw_dim: int,
    elem_bytes: int,
    pack_q_fp8: bool,
    pack_kv_mode: int,
) -> SpQkvPackSpec:
    """Compute 16-byte-aligned byte offsets for one packed SP row."""
    assert elem_bytes == 2
    assert q_dim % 16 == 0
    q_bytes = q_dim if pack_q_fp8 else q_dim * elem_bytes
    if pack_kv_mode == PACK_KV_NVFP4_SM120:
        assert kv_dim == 512 and pe_dim == 64
        kv_bytes = _NVFP4_SM120_ROW_BYTES
    elif pack_kv_mode == PACK_KV_FP8_DS_MLA:
        assert kv_dim == 512 and pe_dim == 64
        kv_bytes = _FP8_DS_MLA_ROW_BYTES
    else:
        assert pack_kv_mode == PACK_KV_NONE
        kv_bytes = (kv_dim + pe_dim) * elem_bytes
    kw_bytes = kw_dim * elem_bytes
    q_off = 0
    kv_off = q_bytes
    kw_off = kv_off + kv_bytes
    scale_off = -(-(kw_off + kw_bytes) // 16) * 16
    row_bytes = scale_off + (16 if pack_q_fp8 else 0)
    assert kv_off % 16 == 0 and kw_off % 16 == 0 and row_bytes % 16 == 0
    return SpQkvPackSpec(
        q_dim=q_dim,
        kv_dim=kv_dim,
        pe_dim=pe_dim,
        kw_dim=kw_dim,
        elem_bytes=elem_bytes,
        pack_q_fp8=pack_q_fp8,
        pack_kv_mode=pack_kv_mode,
        q_off=q_off,
        kv_off=kv_off,
        kv_bytes=kv_bytes,
        kw_off=kw_off,
        kw_bytes=kw_bytes,
        scale_off=scale_off,
        row_bytes=row_bytes,
    )


@triton.jit
def _pack_sp_qkv_kernel(
    qkv_ptr,
    qkv_stride,
    kw_ptr,
    kw_stride,
    out_u8_ptr,
    out_row_bytes,
    pos_ptr,
    q_rms_w_ptr,
    q_rms_eps,
    kv_rms_w_ptr,
    kv_rms_eps,
    rope_cos_sin_ptr,
    rope_cos_sin_stride,
    local_rows,
    tp_rank,
    full_num_tokens,
    Q_DIM: tl.constexpr,
    Q_BLOCK: tl.constexpr,
    KV_DIM: tl.constexpr,
    PE_DIM: tl.constexpr,
    KV_PE_BLOCK: tl.constexpr,
    KW_DIM: tl.constexpr,
    KW_BLOCK: tl.constexpr,
    KV_OFF: tl.constexpr,
    KW_OFF: tl.constexpr,
    SCALE_OFF: tl.constexpr,
    PACK_Q_FP8: tl.constexpr,
    PACK_KV_MODE: tl.constexpr,
    HAS_KW: tl.constexpr,
    FP8_MAX: tl.constexpr,
    FP8_MIN_SCALE: tl.constexpr,
    USE_FNUZ: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    fp8_dtype = tl.float8e4b8 if USE_FNUZ else tl.float8e4nv
    act_dtype = qkv_ptr.dtype.element_ty
    row_out = out_u8_ptr + row * out_row_bytes

    if pid == 0:
        q_off = tl.arange(0, Q_BLOCK)
        q_mask = q_off < Q_DIM
        q_c = tl.load(qkv_ptr + row * qkv_stride + q_off, mask=q_mask, other=0.0)
        if PACK_Q_FP8:
            q_w = tl.load(q_rms_w_ptr + q_off, mask=q_mask, other=0.0)
            q_norm = _rms_norm(q_c, q_w, q_rms_eps, Q_DIM)
            # Match fused_norm_rope's activation-dtype rounding boundary.
            q_rounded = q_norm.to(act_dtype).to(tl.float32)
            q_masked = tl.where(q_mask, q_rounded, 0.0)
            amax = tl.max(tl.abs(q_masked), axis=0)
            q_scale = tl.maximum(tl.div_rn(amax, FP8_MAX), FP8_MIN_SCALE)
            q_fp8 = tl.clamp(tl.div_rn(q_masked, q_scale), -FP8_MAX, FP8_MAX).to(
                fp8_dtype
            )
            tl.store(row_out.to(tl.pointer_type(fp8_dtype)) + q_off, q_fp8, mask=q_mask)
            tl.store((row_out + SCALE_OFF).to(tl.pointer_type(tl.float32)), q_scale)
        else:
            tl.store(row_out.to(tl.pointer_type(act_dtype)) + q_off, q_c, mask=q_mask)
        return

    # pid == 1: KV (+ optional KW)
    kv_dst_u8 = row_out + KV_OFF
    if PACK_KV_MODE == 0:
        kv_pe_off = tl.arange(0, KV_PE_BLOCK)
        kv_pe_mask = kv_pe_off < (KV_DIM + PE_DIM)
        kv_pe = tl.load(
            qkv_ptr + row * qkv_stride + Q_DIM + kv_pe_off,
            mask=kv_pe_mask,
            other=0.0,
        )
        tl.store(
            kv_dst_u8.to(tl.pointer_type(act_dtype)) + kv_pe_off,
            kv_pe,
            mask=kv_pe_mask,
        )
    else:
        kv_off = tl.arange(0, KV_DIM)
        kv_c = tl.load(qkv_ptr + row * qkv_stride + Q_DIM + kv_off)
        kv_w = tl.load(kv_rms_w_ptr + kv_off)
        kv_norm = _rms_norm(kv_c, kv_w, kv_rms_eps, KV_DIM)

        global_tok = tp_rank * local_rows + row
        pos = tl.load(pos_ptr + global_tok, mask=global_tok < full_num_tokens, other=0)
        pe_half: tl.constexpr = PE_DIM // 2
        cos, sin = _get_cos_sin(rope_cos_sin_ptr, rope_cos_sin_stride, pos, pe_half)
        dim_off = tl.arange(0, pe_half)
        kpe_base = qkv_ptr + row * qkv_stride + Q_DIM + KV_DIM
        x1 = tl.load(kpe_base + dim_off * 2).to(tl.float32)
        x2 = tl.load(kpe_base + dim_off * 2 + 1).to(tl.float32)
        r1 = x1 * cos - x2 * sin
        r2 = x2 * cos + x1 * sin

        if PACK_KV_MODE == 1:
            # SM120 Hadamard-rotated NVFP4 row (416 B), bit-exact with
            # fused_norm_rope -> kv_c_out (act_dtype) -> write_nvfp4_mla_cache.
            x = normalized_fwht(kv_norm.to(act_dtype).to(tl.float32), 1, 9)
            x = tl.reshape(x, (KV_DIM // 16, 16))
            amax = tl.max(tl.abs(x), axis=1, keep_dims=True)
            sf8 = tl.maximum(amax * (1.0 / 6.0), 0.001953125).to(tl.float8e4nv)
            q = tl.reshape(x * (1.0 / sf8.to(tl.float32)), (KV_DIM // 2, 2))
            even, odd = tl.split(q)
            packed_e2m1 = tl.inline_asm_elementwise(
                "{ .reg .b8 t; .reg .b32 w;"
                " cvt.rn.satfinite.e2m1x2.f32 t, $2, $1;"
                " mov.b32 w, {t, t, t, t}; and.b32 $0, w, 255; }",
                "=r,f,f",
                [even, odd],
                dtype=tl.int32,
                is_pure=True,
                pack=1,
            ).to(tl.uint8)
            tl.store(kv_dst_u8 + tl.arange(0, KV_DIM // 2), packed_e2m1)
            tl.store(
                kv_dst_u8 + KV_DIM // 2 + tl.arange(0, KV_DIM // 16),
                tl.reshape(sf8, (KV_DIM // 16,)).to(tl.uint8, bitcast=True),
            )
            rope_dst = (kv_dst_u8 + KV_DIM // 2 + KV_DIM // 16).to(
                tl.pointer_type(tl.bfloat16)
            )
            tl.store(rope_dst + dim_off * 2, r1.to(act_dtype).to(tl.bfloat16))
            tl.store(rope_dst + dim_off * 2 + 1, r2.to(act_dtype).to(tl.bfloat16))
        else:
            # Standard fp8_ds_mla row (656 B), bit-exact with fused_norm_rope.
            kv_2d = tl.reshape(kv_norm, (KV_DIM // 128, 128))
            tile_amax = tl.max(tl.abs(kv_2d), axis=1, keep_dims=True)
            tile_scale = tl.maximum(tile_amax * (1.0 / FP8_MAX), 1e-4)
            tile_scale = tl.math.exp2(tl.math.ceil(tl.math.log2(tile_scale)))
            kv_fp8 = tl.reshape((kv_2d / tile_scale).to(fp8_dtype), (KV_DIM,))
            tl.store(kv_dst_u8.to(tl.pointer_type(fp8_dtype)) + kv_off, kv_fp8)
            tl.store(
                (kv_dst_u8 + KV_DIM).to(tl.pointer_type(tl.float32))
                + tl.arange(0, KV_DIM // 128),
                tl.reshape(tile_scale, (KV_DIM // 128,)),
            )
            rope_dst = (kv_dst_u8 + KV_DIM + (KV_DIM // 128) * 4).to(
                tl.pointer_type(tl.bfloat16)
            )
            tl.store(rope_dst + dim_off * 2, r1.to(tl.bfloat16))
            tl.store(rope_dst + dim_off * 2 + 1, r2.to(tl.bfloat16))

    if HAS_KW:
        kw_off = tl.arange(0, KW_BLOCK)
        kw_mask = kw_off < KW_DIM
        kw_vals = tl.load(kw_ptr + row * kw_stride + kw_off, mask=kw_mask, other=0.0)
        tl.store(
            (row_out + KW_OFF).to(tl.pointer_type(act_dtype)) + kw_off,
            kw_vals,
            mask=kw_mask,
        )


@triton.jit
def _unpack_sp_qkv_and_cache_kernel(
    packed_u8_ptr,
    packed_row_bytes,
    q_fp8_u8_ptr,
    q_fp8_stride_bytes,
    q_scale_ptr,
    slot_mapping_ptr,
    mla_cache_u8_ptr,
    cache_block_stride_bytes,
    cache_entry_stride_bytes,
    CACHE_BLOCK_SIZE: tl.constexpr,
    Q_I32: tl.constexpr,
    Q_I32_BLOCK: tl.constexpr,
    KV_OFF: tl.constexpr,
    KV_I32: tl.constexpr,
    KV_I32_BLOCK: tl.constexpr,
    SCALE_OFF: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    row_u8 = packed_u8_ptr + tok * packed_row_bytes
    if pid == 0:
        offs = tl.arange(0, Q_I32_BLOCK)
        mask = offs < Q_I32
        words = tl.load(row_u8.to(tl.pointer_type(tl.int32)) + offs, mask=mask, other=0)
        dst = (q_fp8_u8_ptr + tok * q_fp8_stride_bytes).to(tl.pointer_type(tl.int32))
        tl.store(dst + offs, words, mask=mask)
        scale_val = tl.load((row_u8 + SCALE_OFF).to(tl.pointer_type(tl.float32)))
        tl.store(q_scale_ptr + tok, scale_val)
        return

    slot = tl.load(slot_mapping_ptr + tok).to(tl.int64)
    if slot < 0:
        return
    kv_offs = tl.arange(0, KV_I32_BLOCK)
    kv_mask = kv_offs < KV_I32
    kv_words = tl.load(
        (row_u8 + KV_OFF).to(tl.pointer_type(tl.int32)) + kv_offs,
        mask=kv_mask,
        other=0,
    )
    cache_dst = (
        mla_cache_u8_ptr
        + (slot // CACHE_BLOCK_SIZE) * cache_block_stride_bytes
        + (slot % CACHE_BLOCK_SIZE) * cache_entry_stride_bytes
    ).to(tl.pointer_type(tl.int32))
    tl.store(cache_dst + kv_offs, kv_words, mask=kv_mask)


def pack_sp_qkv_rows(
    qkv_lora: torch.Tensor,
    kw: torch.Tensor | None,
    positions: torch.Tensor,
    q_rms_norm_w: torch.Tensor,
    q_rms_eps: float,
    kv_rms_norm_w: torch.Tensor,
    kv_rms_eps: float,
    k_rope_cos_sin_cache: torch.Tensor,
    tp_rank: int,
    spec: SpQkvPackSpec,
) -> torch.Tensor:
    """Pack a TP rank's local QKV(+KW) shard into 16-byte-aligned uint8 rows."""
    local_rows = qkv_lora.shape[0]
    full_num_tokens = positions.shape[0]
    out = torch.empty(
        (local_rows, spec.row_bytes), dtype=torch.uint8, device=qkv_lora.device
    )
    if local_rows == 0:
        return out
    has_kw = kw is not None and spec.kw_dim > 0
    kw_arg = kw if has_kw else qkv_lora
    assert kw_arg is not None
    use_pdl = current_platform.is_arch_support_pdl()
    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
    _pack_sp_qkv_kernel[(local_rows, 2)](
        qkv_lora,
        qkv_lora.stride(0),
        kw_arg,
        kw_arg.stride(0),
        out,
        out.stride(0),
        positions,
        q_rms_norm_w,
        q_rms_eps,
        kv_rms_norm_w,
        kv_rms_eps,
        k_rope_cos_sin_cache,
        k_rope_cos_sin_cache.stride(0),
        local_rows,
        tp_rank,
        full_num_tokens,
        Q_DIM=spec.q_dim,
        Q_BLOCK=triton.next_power_of_2(spec.q_dim),
        KV_DIM=spec.kv_dim,
        PE_DIM=spec.pe_dim,
        KV_PE_BLOCK=triton.next_power_of_2(spec.kv_dim + spec.pe_dim),
        KW_DIM=spec.kw_dim,
        KW_BLOCK=max(16, triton.next_power_of_2(max(spec.kw_dim, 1))),
        KV_OFF=spec.kv_off,
        KW_OFF=spec.kw_off,
        SCALE_OFF=spec.scale_off,
        PACK_Q_FP8=spec.pack_q_fp8,
        PACK_KV_MODE=spec.pack_kv_mode,
        HAS_KW=has_kw,
        FP8_MAX=_FP8_MAX,
        FP8_MIN_SCALE=_FP8_MIN_SCALE,
        USE_FNUZ=_USE_FNUZ,
        USE_PDL=use_pdl,
        num_warps=4,
        **pdl_kwargs,
    )
    return out


def unpack_sp_qkv_and_cache(
    gathered: torch.Tensor,
    spec: SpQkvPackSpec,
    orig_dtype: torch.dtype,
    mla_kv_cache: torch.Tensor | None,
    slot_mapping: torch.Tensor | None,
) -> QuantizedActivation:
    """Unpack gathered FP8 `q_c` (+ scale) and scatter pre-packed KV rows."""
    assert spec.pack_q_fp8 and spec.pack_kv_mode != PACK_KV_NONE
    num_tokens = gathered.shape[0]
    device = gathered.device
    q_fp8 = torch.empty((num_tokens, spec.q_dim), dtype=_FP8_DTYPE, device=device)
    q_scale = torch.empty((num_tokens, 1), dtype=torch.float32, device=device)
    write_cache = (
        mla_kv_cache is not None
        and mla_kv_cache.numel() > 0
        and slot_mapping is not None
    )
    if num_tokens > 0:
        if write_cache:
            assert mla_kv_cache is not None and slot_mapping is not None
            u8_cache = mla_kv_cache.view(torch.uint8)
            cache_block_size = u8_cache.shape[1]
            cache_block_stride = u8_cache.stride(0)
            cache_entry_stride = u8_cache.stride(1)
            slot_arg = slot_mapping.flatten()
            grid_y = 2
        else:
            u8_cache = gathered
            cache_block_size = 1
            cache_block_stride = 0
            cache_entry_stride = 0
            slot_arg = q_scale
            grid_y = 1
        use_pdl = current_platform.is_arch_support_pdl()
        pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
        q_i32 = spec.q_dim // 4
        kv_i32 = spec.kv_bytes // 4
        _unpack_sp_qkv_and_cache_kernel[(num_tokens, grid_y)](
            gathered,
            gathered.stride(0),
            q_fp8.view(torch.uint8),
            q_fp8.stride(0),
            q_scale,
            slot_arg,
            u8_cache,
            cache_block_stride,
            cache_entry_stride,
            CACHE_BLOCK_SIZE=cache_block_size,
            Q_I32=q_i32,
            Q_I32_BLOCK=triton.next_power_of_2(q_i32),
            KV_OFF=spec.kv_off,
            KV_I32=kv_i32,
            KV_I32_BLOCK=triton.next_power_of_2(kv_i32),
            SCALE_OFF=spec.scale_off,
            USE_PDL=use_pdl,
            num_warps=4,
            **pdl_kwargs,
        )
    return QuantizedActivation(
        data=q_fp8,
        scale=q_scale,
        orig_dtype=orig_dtype,
        orig_shape=torch.Size((num_tokens, spec.q_dim)),
        quant_key=kFp8DynamicTokenSym,
    )
