# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable

import torch

from vllm.model_executor.layers.fusion.quant_activation import (
    FP8_E4M3_MAX,
    fp8_min_scale,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.deep_gemm import mqa_logits_use_mx_scales
from vllm.v1.attention.ops.common import pack_ue8m0_x4
from vllm.v1.kv_cache_interface import is_quantized_kv_cache

# Cache of tiny 1-element dummy tensors (per device, dtype) reused by the
# has_indexer=False path so the indexer args don't allocate every call.
_DUMMY_CACHE: dict[tuple, torch.Tensor] = {}

# Tile shape of the indexer-K cache's shuffled layout, used when the cache reports
# uses_shuffled_layout. The block tile is a token count; the head tile is a byte
# count, which the kernel converts to cache elements.
_INDEXER_CACHE_BLOCK_TILE = 16
_INDEXER_CACHE_HEAD_TILE_BYTES = 16

# FNUZ (e4m3fnuz) on gfx942, OCP (e4m3fn) elsewhere. 224.0 keeps the ue8m0
# power-of-two scale inside the FNUZ range after its ceil.
_FP8_DTYPE = current_platform.fp8_dtype()
_USE_FNUZ = torch.float8_e4m3fnuz == _FP8_DTYPE
_FP8_MAX = 224.0 if _USE_FNUZ else FP8_E4M3_MAX
_FP8_MIN_SCALE = fp8_min_scale(_FP8_MAX)


def _dummy(shape: tuple, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    key = (shape, dtype, device)
    t = _DUMMY_CACHE.get(key)
    if t is None:
        t = torch.empty(shape, dtype=dtype, device=device)
        _DUMMY_CACHE[key] = t
    return t


@triton.jit
def _rms_norm(x, w, eps, HIDDEN_SIZE: tl.constexpr):
    x = x.to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / HIDDEN_SIZE
    rrms = tl.rsqrt(mean_sq + eps)
    w = w.to(tl.float32)
    return (x * rrms) * w


@triton.jit
def _get_cos_sin(
    cos_sin_cache_ptr,
    cos_sin_cache_stride,
    pos,
    HALF_ROT_DIM: tl.constexpr,
):
    block = tl.arange(0, HALF_ROT_DIM)
    cos = tl.load(cos_sin_cache_ptr + pos * cos_sin_cache_stride + block)
    cos = cos.to(tl.float32)
    sin = tl.load(cos_sin_cache_ptr + pos * cos_sin_cache_stride + block + HALF_ROT_DIM)
    sin = sin.to(tl.float32)
    return cos, sin


@triton.jit
def _fp8_ue8m0_quantize(vals, FP8_MAX: tl.constexpr, USE_FNUZ: tl.constexpr):
    """Quantize float32 values to FP8 E4M3 with a ue8m0 (power-of-2) scale.

    Returns (fp8_vals, scale) so the caller can store them or reuse the scale.
    """
    vals = vals.to(tl.float32)
    amax = tl.max(tl.abs(vals))
    scale = tl.div_rn(tl.maximum(amax, 1e-4), FP8_MAX)
    scale = tl.math.exp2(tl.math.ceil(tl.math.log2(scale)))
    fp8_dtype = tl.float8e4b8 if USE_FNUZ else tl.float8e4nv
    fp8_vals = tl.div_rn(vals, scale).to(fp8_dtype)
    return fp8_vals, scale


@triton.jit
def _fp8_quant_and_cache_write(
    vals,
    mask,
    slot_idx,
    kv_cache_ptr,
    kv_cache_scale_ptr,
    cache_block_size,
    cache_block_stride,
    offsets,
    HEAD_DIM: tl.constexpr,
    SHUFFLE: tl.constexpr,
    BLOCK_TILE: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    MX_SCALE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    USE_FNUZ: tl.constexpr,
):
    k_fp8, scale = _fp8_ue8m0_quantize(vals, FP8_MAX, USE_FNUZ)

    block_idx = slot_idx // cache_block_size
    block_offset = slot_idx % cache_block_size
    block_start = block_idx * cache_block_stride

    # Shuffled layout: [blk/BLOCK_TILE, HEAD_DIM/HEAD_TILE, BLOCK_TILE, HEAD_TILE],
    # so one contiguous run holds BLOCK_TILE tokens x HEAD_TILE bytes and the
    # reader's coalesced loads land on the bytes we wrote.
    if SHUFFLE:
        value_off = (
            block_offset // BLOCK_TILE * BLOCK_TILE * HEAD_DIM
            + block_offset % BLOCK_TILE * HEAD_TILE
            + offsets // HEAD_TILE * BLOCK_TILE * HEAD_TILE
            + offsets % HEAD_TILE
        )
    else:
        value_off = block_offset * HEAD_DIM + offsets

    tl.store(kv_cache_ptr + block_start + value_off, k_fp8, mask=mask)
    scale_byte_off = block_start + cache_block_size * HEAD_DIM + block_offset * 4
    if MX_SCALE:
        scale = pack_ue8m0_x4(scale)
    tl.store(kv_cache_scale_ptr + scale_byte_off // 4, scale)


@triton.jit
def _fused_norm_rope_kernel(
    pos_ptr,
    # Q RMS norm
    q_c_ptr,
    q_c_stride,
    q_num_tokens,
    q_rms_norm_w_ptr,
    q_rms_eps,
    q_c_out_ptr,
    q_c_out_stride,
    Q_DIM: tl.constexpr,
    Q_BLOCK_SIZE: tl.constexpr,
    q_c_fp8_out_ptr,
    q_c_fp8_out_stride,
    q_c_scale_out_ptr,
    WRITE_Q_C_OUT: tl.constexpr,
    QUANTIZE_Q_C: tl.constexpr,
    FP8_MIN_SCALE: tl.constexpr,
    # KV RMS norm
    kv_ptr,
    kv_stride,
    kv_rms_norm_w_ptr,
    kv_rms_eps,
    kv_out_ptr,
    kv_out_stride,
    KV_DIM: tl.constexpr,
    # KV RoPE
    kpe_ptr,
    kpe_stride,
    kpe_rope_cos_sin_cache_ptr,
    kpe_rope_cos_sin_cache_stride,
    kpe_out_ptr,
    kpe_out_stride,
    KPE_HALF_ROT_DIM: tl.constexpr,
    # Index K layer norm
    index_k_ptr,
    index_k_stride,
    index_k_layer_norm_w_ptr,
    index_k_layer_norm_bias_ptr,
    index_k_layer_norm_eps,
    INDEX_K_DIM: tl.constexpr,
    INDEX_K_BLOCK_SIZE: tl.constexpr,
    # Index K RoPE
    index_k_rope_cos_sin_cache_ptr,
    index_k_rope_cos_sin_cache_stride,
    index_k_out_ptr,
    index_k_out_stride,
    INDEX_K_HALF_ROT_DIM: tl.constexpr,
    # Cache params
    slot_mapping_ptr,
    indexer_slot_mapping_ptr,
    # Index K FP8 cache
    indexer_cache_ptr,
    indexer_cache_scale_ptr,
    indexer_cache_block_size,
    indexer_cache_stride,
    INDEXER_CACHE_SHUFFLE: tl.constexpr,
    INDEXER_CACHE_BLOCK_TILE: tl.constexpr,
    INDEXER_CACHE_HEAD_TILE: tl.constexpr,
    INDEXER_CACHE_MX_SCALE: tl.constexpr,
    # MLA KV cache (concat kv_c_normed + k_pe_roped, uses slot_mapping_ptr)
    mla_cache_ptr,
    mla_cache_block_stride,
    mla_cache_entry_stride,
    MLA_CACHE_BLOCK_SIZE: tl.constexpr,
    MLA_CACHE_FP8: tl.constexpr,
    SKIP_MLA_SCALE: tl.constexpr,
    mla_cache_scale_ptr,
    # fp8_ds_mla cache views (block-scaled fp8 NoPE + unquantized bf16 RoPE).
    # mla_cache_ptr is the fp8 (1-byte) view, so the block/entry strides above
    # are byte offsets; these two share the same buffer as fp32 / bf16 views.
    mla_cache_ds_scale_ptr,
    mla_cache_ds_rope_ptr,
    MLA_CACHE_DS_MLA: tl.constexpr,
    MLA_CACHE_NVFP4: tl.constexpr,
    MLA_NUM_TILES: tl.constexpr,
    MLA_TILE_DIM: tl.constexpr,
    # Top k indices
    topk_indices_ptr,
    topk_indices_stride,
    TOPK: tl.constexpr,
    TOPK_BLOCK_SIZE: tl.constexpr,
    HAS_INDEXER: tl.constexpr,
    INDEX_ROPE_INTERLEAVE: tl.constexpr,
    USE_PDL: tl.constexpr,
    FP8_MAX: tl.constexpr,
    USE_FNUZ: tl.constexpr,
    PREPACKED_Q_C: tl.constexpr = False,
    PREPACKED_Q_I32_BLOCK: tl.constexpr = 1,
    PREPACKED_Q_SCALE_OFF: tl.constexpr = 0,
    PREPACKED_KV: tl.constexpr = False,
    PREPACKED_KV_I32: tl.constexpr = 1,
    PREPACKED_KV_I32_BLOCK: tl.constexpr = 1,
):
    tok_idx = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    fp8_dtype = tl.float8e4b8 if USE_FNUZ else tl.float8e4nv
    if pid == 3:
        if not HAS_INDEXER:
            # Shared layer: reuse the previous indexer layer's top-k; do not
            # clear the buffer.
            return
        # Fill top k indices buffer with -1
        for i in range(0, TOPK, TOPK_BLOCK_SIZE):
            offset = i + tl.arange(0, TOPK_BLOCK_SIZE)
            mask = offset < TOPK
            tl.store(
                topk_indices_ptr + tok_idx * topk_indices_stride + offset,
                -1,
                mask=mask,
            )
        return

    if pid == 2:
        # SP keeps Q local while the gathered K rows fill the complete cache.
        if tok_idx >= q_num_tokens:
            return
        if PREPACKED_Q_C:
            q_i32_off = tl.arange(0, PREPACKED_Q_I32_BLOCK)
            q_i32_mask = q_i32_off < (Q_DIM // 4)
            row_u8 = q_c_ptr + tok_idx * q_c_stride
            q_words = tl.load(
                row_u8.to(tl.pointer_type(tl.int32)) + q_i32_off,
                mask=q_i32_mask,
                other=0,
            )
            dst_i32 = (q_c_fp8_out_ptr + tok_idx * q_c_fp8_out_stride).to(
                tl.pointer_type(tl.int32)
            )
            tl.store(dst_i32 + q_i32_off, q_words, mask=q_i32_mask)
            q_scale = tl.load(
                (row_u8 + PREPACKED_Q_SCALE_OFF).to(tl.pointer_type(tl.float32))
            )
            tl.store(q_c_scale_out_ptr + tok_idx, q_scale)
        else:
            # Q RMS norm (+ optional per-token FP8 quant). Runs for every row:
            # under DCP a negative slot only means another rank owns this token's
            # KV slot, while the query is needed on every rank.
            q_block = tl.arange(0, Q_BLOCK_SIZE)
            q_mask = q_block < Q_DIM
            q_c = tl.load(
                q_c_ptr + tok_idx * q_c_stride + q_block, mask=q_mask, other=0.0
            )
            q_c_rms_w = tl.load(q_rms_norm_w_ptr + q_block, mask=q_mask, other=0.0)
            q_c = _rms_norm(q_c, q_c_rms_w, q_rms_eps, Q_DIM)
            if WRITE_Q_C_OUT:
                tl.store(
                    q_c_out_ptr + tok_idx * q_c_out_stride + q_block, q_c, mask=q_mask
                )
            if QUANTIZE_Q_C:
                # Round to activation dtype to match standalone RMSNorm + FP8 quant.
                q_c_rounded = q_c.to(q_c_ptr.dtype.element_ty).to(tl.float32)
                q_c_masked = tl.where(q_mask, q_c_rounded, 0.0)
                amax = tl.max(tl.abs(q_c_masked), axis=0)
                q_scale = tl.maximum(tl.div_rn(amax, FP8_MAX), FP8_MIN_SCALE)
                q_fp8 = tl.clamp(tl.div_rn(q_c_masked, q_scale), -FP8_MAX, FP8_MAX).to(
                    fp8_dtype
                )
                tl.store(
                    q_c_fp8_out_ptr + tok_idx * q_c_fp8_out_stride + q_block,
                    q_fp8,
                    mask=q_mask,
                )
                tl.store(q_c_scale_out_ptr + tok_idx, q_scale)
        return

    if slot_mapping_ptr is None:
        if kv_out_ptr is None and kpe_out_ptr is None and index_k_out_ptr is None:
            return
    elif tl.load(slot_mapping_ptr + tok_idx) < 0 and (
        pid != 1 or (kv_out_ptr is None and kpe_out_ptr is None)
    ):
        # Padding, or (under DCP) a token whose KV slot another rank owns.
        # Dense prefill still consumes the materialized normalized/rotated K
        # rows on every rank, so pid 1 must produce them even when this rank
        # must not write the owner-local cache slot.
        return

    if pid == 1:
        if PREPACKED_KV:
            if slot_mapping_ptr is not None:
                if mla_cache_entry_stride == 0:
                    return
                slot_idx = tl.load(slot_mapping_ptr + tok_idx).to(tl.int64)
                if slot_idx < 0:
                    return
                kv_i32_off = tl.arange(0, PREPACKED_KV_I32_BLOCK)
                kv_i32_mask = kv_i32_off < PREPACKED_KV_I32
                kv_words = tl.load(
                    (kv_ptr + tok_idx * kv_stride).to(tl.pointer_type(tl.int32))
                    + kv_i32_off,
                    mask=kv_i32_mask,
                    other=0,
                )
                dst_i32 = (
                    mla_cache_ptr
                    + (slot_idx // MLA_CACHE_BLOCK_SIZE) * mla_cache_block_stride
                    + (slot_idx % MLA_CACHE_BLOCK_SIZE) * mla_cache_entry_stride
                ).to(tl.pointer_type(tl.int32))
                tl.store(dst_i32 + kv_i32_off, kv_words, mask=kv_i32_mask)
        else:
            # KV RMS Norm + KV RoPE + MLA concat_and_cache.
            # Merged so the normed kv_c and RoPE'd k_pe can be written
            # to the MLA KV cache directly without a separate kernel.

            # KV RMS Norm (result stays in registers for MLA cache write)
            kv_block = tl.arange(0, KV_DIM)
            kv_c = tl.load(kv_ptr + tok_idx * kv_stride + kv_block)
            kv_c_rms_w = tl.load(kv_rms_norm_w_ptr + kv_block)
            kv_c = _rms_norm(kv_c, kv_c_rms_w, kv_rms_eps, KV_DIM)

            # KV RoPE (interleaved) on k_pe — in registers only.
            # k_pe is not needed after the cache write (MLA decode reads
            # from kv_cache), so we skip writing back to kpe_ptr.
            pos = tl.load(pos_ptr + tok_idx)
            cos, sin = _get_cos_sin(
                kpe_rope_cos_sin_cache_ptr,
                kpe_rope_cos_sin_cache_stride,
                pos,
                KPE_HALF_ROT_DIM,
            )
            dim_off = tl.arange(0, KPE_HALF_ROT_DIM)
            kpe_base = kpe_ptr + tok_idx * kpe_stride
            x1 = tl.load(kpe_base + dim_off * 2).to(tl.float32)
            x2 = tl.load(kpe_base + dim_off * 2 + 1).to(tl.float32)
            r1 = x1 * cos - x2 * sin
            r2 = x2 * cos + x1 * sin

            # PCP materializes K for the cross-rank gather, then inserts it into cache.
            if kv_out_ptr is not None:
                tl.store(kv_out_ptr + tok_idx * kv_out_stride + kv_block, kv_c)
            if kpe_out_ptr is not None:
                tl.store(
                    kpe_out_ptr + tok_idx * kpe_out_stride + dim_off * 2,
                    r1.to(kpe_out_ptr.dtype.element_ty),
                )
                tl.store(
                    kpe_out_ptr + tok_idx * kpe_out_stride + dim_off * 2 + 1,
                    r2.to(kpe_out_ptr.dtype.element_ty),
                )

            if slot_mapping_ptr is not None:
                # MLA concat_and_cache: write [kv_c_normed, k_pe_roped] to cache.
                if mla_cache_entry_stride == 0:
                    return

                slot_idx = tl.load(slot_mapping_ptr + tok_idx)
                if slot_idx < 0:
                    return
                mla_block_size = MLA_CACHE_BLOCK_SIZE
                mla_block_idx = slot_idx // mla_block_size
                mla_block_off = slot_idx % mla_block_size

                if MLA_CACHE_NVFP4:
                    # nvfp4_ds_mla layout (352 B/token, KV_DIM == 512):
                    #   [0, 256)    512 e2m1 NoPE, packed 2/byte (low nibble = even)
                    #   [256, 320)   64 e4m3 RoPE, unscaled
                    #   [320, 352)   32 e4m3 NoPE scales, byte-permuted
                    # Keep in lockstep with concat_and_cache_nvfp4_ds_mla (CUDA) and
                    # nvfp4_sf_byte() in FlashMLA: byte(s) = 8*(s&3) + (s>>2).
                    byte_base = (
                        mla_block_idx * mla_cache_block_stride
                        + mla_block_off * mla_cache_entry_stride
                    )
                    kv_2d = tl.reshape(
                        kv_c.to(tl.float32), (MLA_NUM_TILES, MLA_TILE_DIM)
                    )
                    amax = tl.max(tl.abs(kv_2d), axis=1, keep_dims=True)
                    # sf = e4m3(max(amax/6, 2^-9)), round-to-nearest like
                    # cvt_warp_fp16_to_fp4.
                    sf8 = tl.maximum(amax * (1.0 / 6.0), 0.001953125).to(tl.float8e4nv)
                    q = kv_2d * (1.0 / sf8.to(tl.float32))
                    qp = tl.reshape(q, (KV_DIM // 2, 2))
                    sel = tl.arange(0, 2)[None, :]
                    even = tl.sum(tl.where(sel == 0, qp, 0.0), axis=1)
                    odd = tl.sum(tl.where(sel == 1, qp, 0.0), axis=1)
                    # Same instruction the CUDA writer uses, so the two are bit-exact
                    # by construction: dest byte = {high: odd, low: even}.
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
                    tl.store(
                        mla_cache_ptr + byte_base + tl.arange(0, KV_DIM // 2),
                        packed.to(tl.float8e4nv, bitcast=True),
                    )
                    # RoPE: unscaled e4m3, interleaved like the fp8_ds_mla path
                    rope_base = mla_cache_ptr + byte_base + KV_DIM // 2
                    tl.store(rope_base + dim_off * 2, r1.to(tl.float8e4nv))
                    tl.store(rope_base + dim_off * 2 + 1, r2.to(tl.float8e4nv))
                    # scales, permuted: byte(s) = 8*(s&3) + (s>>2)
                    sf_tile = tl.arange(0, MLA_NUM_TILES)
                    sf_perm = 8 * (sf_tile % 4) + (sf_tile // 4)
                    tl.store(
                        mla_cache_ptr + byte_base + (KV_DIM // 2 + 64) + sf_perm,
                        tl.reshape(sf8, (MLA_NUM_TILES,)),
                    )
                    return

                if MLA_CACHE_DS_MLA:
                    # fp8_ds_mla layout (DeepSeek-V3.2, KV_DIM == 512): per-128-element
                    # tile of the NoPE is dynamically quantized to fp8 with its own
                    # power-of-two scale stored as float32; the RoPE tail is bf16.
                    #   bytes [0, KV_DIM)            : KV_DIM fp8 NoPE values
                    #   bytes [KV_DIM, KV_DIM + 16)  : MLA_NUM_TILES float32 scales
                    #   bytes [KV_DIM + 16, ...)     : 2 * KPE_HALF_ROT_DIM bf16 RoPE
                    # mla_cache_block_stride / mla_cache_entry_stride are byte strides
                    # (mla_cache_ptr is the 1-byte fp8 view of the uint8 cache).
                    byte_base = (
                        mla_block_idx * mla_cache_block_stride
                        + mla_block_off * mla_cache_entry_stride
                    )
                    kv_2d = tl.reshape(kv_c, (MLA_NUM_TILES, MLA_TILE_DIM))
                    tile_amax = tl.max(tl.abs(kv_2d), axis=1, keep_dims=True)
                    # scale = amax / FP8_MAX (fp8 e4m3 max), matching the reference
                    # concat_and_cache_ds_mla kernel; floored to FLT_MIN.
                    tile_scale = tl.maximum(tile_amax * (1.0 / FP8_MAX), 1e-4)
                    tile_scale = tl.math.exp2(tl.math.ceil(tl.math.log2(tile_scale)))
                    kv_c_fp8 = tl.reshape((kv_2d / tile_scale).to(fp8_dtype), (KV_DIM,))
                    tl.store(mla_cache_ptr + byte_base + kv_block, kv_c_fp8)
                    tile_off = tl.arange(0, MLA_NUM_TILES)
                    tl.store(
                        mla_cache_ds_scale_ptr
                        + byte_base // 4
                        + KV_DIM // 4
                        + tile_off,
                        tl.reshape(tile_scale, (MLA_NUM_TILES,)),
                    )
                    rope_dst = (
                        mla_cache_ds_rope_ptr + byte_base // 2 + (KV_DIM // 2 + 8)
                    )
                    tl.store(rope_dst + dim_off * 2, r1.to(tl.bfloat16))
                    tl.store(rope_dst + dim_off * 2 + 1, r2.to(tl.bfloat16))
                    return

                dst = (
                    mla_cache_ptr
                    + mla_block_idx * mla_cache_block_stride
                    + mla_block_off * mla_cache_entry_stride
                )
                # kv_c_normed (KV_DIM elements)
                if MLA_CACHE_FP8:
                    scale = 1.0
                    if not SKIP_MLA_SCALE:
                        scale = tl.load(mla_cache_scale_ptr)
                        kv_c_fp8 = (kv_c.to(tl.float32) / scale).to(fp8_dtype)
                    else:
                        kv_c_fp8 = kv_c.to(tl.float32).to(fp8_dtype)
                    tl.store(dst + kv_block, kv_c_fp8)
                else:
                    tl.store(dst + kv_block, kv_c)
                # k_pe_roped (from registers, interleaved layout)
                if MLA_CACHE_FP8:
                    tl.store(dst + KV_DIM + dim_off * 2, (r1 / scale).to(fp8_dtype))
                    tl.store(dst + KV_DIM + dim_off * 2 + 1, (r2 / scale).to(fp8_dtype))
                else:
                    tl.store(dst + KV_DIM + dim_off * 2, r1)
                    tl.store(dst + KV_DIM + dim_off * 2 + 1, r2)
    elif pid == 0:
        if not HAS_INDEXER:
            # Shared layer: no indexer K to process.
            return
        # Fused: Index K LayerNorm + RoPE + FP8 quant + cache write.
        # Eliminates the separate indexer_k_quant_and_cache kernel launch.

        index_k_block = tl.arange(0, INDEX_K_BLOCK_SIZE)
        index_k_mask = index_k_block < INDEX_K_DIM
        index_k = tl.load(
            index_k_ptr + tok_idx * index_k_stride + index_k_block,
            mask=index_k_mask,
            other=0.0,
        ).to(tl.float32)
        index_k_w = tl.load(
            index_k_layer_norm_w_ptr + index_k_block, mask=index_k_mask
        ).to(tl.float32)
        index_k_b = tl.load(
            index_k_layer_norm_bias_ptr + index_k_block, mask=index_k_mask
        ).to(tl.float32)

        # 1. LayerNorm. Keep (mean, rstd) so the RoPE rotation partner can be
        #    re-normalized in registers below, avoiding a global scratch buffer.
        mean = tl.sum(index_k, axis=0) / INDEX_K_DIM
        diff = tl.where(index_k_mask, index_k - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / INDEX_K_DIM
        rstd = tl.rsqrt(var + index_k_layer_norm_eps)
        normed = (index_k - mean) * rstd * index_k_w + index_k_b

        # 2. RoPE on the rotation region. Supports both interleaved (adjacent
        #    pairs, e.g. GLM-5.2) and NeoX (split-half, e.g. DeepSeek-V3.2). The
        #    rotation partner is gathered from the read-only inputs and
        #    re-normalized with the same (mean, rstd) — no scratch, no atomics.
        pos = tl.load(pos_ptr + tok_idx)
        in_rope = index_k_block < 2 * INDEX_K_HALF_ROT_DIM
        if INDEX_ROPE_INTERLEAVE:
            # pair i = block // 2; partner = block ^ 1; even -> -sin, odd -> +sin.
            cos_idx = index_k_block // 2
            partner_offs = tl.where(in_rope, index_k_block ^ 1, index_k_block)
            sign = tl.where(index_k_block % 2 == 0, -1.0, 1.0)
        else:
            # NeoX: pair across halves; partner = block ^ HALF.
            cos_idx = index_k_block % INDEX_K_HALF_ROT_DIM
            partner_offs = tl.where(
                in_rope, index_k_block ^ INDEX_K_HALF_ROT_DIM, index_k_block
            )
            sign = tl.where(index_k_block < INDEX_K_HALF_ROT_DIM, -1.0, 1.0)
        cos_full = tl.load(
            index_k_rope_cos_sin_cache_ptr
            + pos * index_k_rope_cos_sin_cache_stride
            + cos_idx,
            mask=in_rope,
            other=1.0,
        ).to(tl.float32)
        sin_full = tl.load(
            index_k_rope_cos_sin_cache_ptr
            + pos * index_k_rope_cos_sin_cache_stride
            + INDEX_K_HALF_ROT_DIM
            + cos_idx,
            mask=in_rope,
            other=0.0,
        ).to(tl.float32)
        # normed[partner_offs] == (raw_partner - mean) * rstd * w_partner +
        # b_partner: gather the raw partner and its norm affine (read-only
        # loads), then apply the same per-token mean/rstd.
        raw_partner = tl.load(
            index_k_ptr + tok_idx * index_k_stride + partner_offs,
            mask=index_k_mask,
            other=0.0,
        ).to(tl.float32)
        w_partner = tl.load(
            index_k_layer_norm_w_ptr + partner_offs, mask=index_k_mask
        ).to(tl.float32)
        b_partner = tl.load(
            index_k_layer_norm_bias_ptr + partner_offs, mask=index_k_mask
        ).to(tl.float32)
        normed_partner = (raw_partner - mean) * rstd * w_partner + b_partner
        roped = normed * cos_full + sign * normed_partner * sin_full
        result = tl.where(in_rope, roped, normed)

        if index_k_out_ptr is not None:
            tl.store(
                index_k_out_ptr + tok_idx * index_k_out_stride + index_k_block,
                result.to(index_k_out_ptr.dtype.element_ty),
                mask=index_k_mask,
            )

        # PCP inserts index K after gathering; other paths write it directly.
        if indexer_cache_ptr is not None and indexer_slot_mapping_ptr is not None:
            slot_idx = tl.load(indexer_slot_mapping_ptr + tok_idx)
            _fp8_quant_and_cache_write(
                result,
                index_k_mask,
                slot_idx,
                indexer_cache_ptr,
                indexer_cache_scale_ptr,
                indexer_cache_block_size,
                indexer_cache_stride,
                index_k_block,
                INDEX_K_DIM,
                INDEXER_CACHE_SHUFFLE,
                INDEXER_CACHE_BLOCK_TILE,
                INDEXER_CACHE_HEAD_TILE,
                INDEXER_CACHE_MX_SCALE,
                FP8_MAX,
                USE_FNUZ,
            )


def fused_norm_rope(
    positions: torch.Tensor,
    q_c: torch.Tensor | None,
    q_rms_norm_w: torch.Tensor,
    q_rms_eps: float,
    kv_c: torch.Tensor | None,
    kv_rms_norm_w: torch.Tensor,
    kv_rms_eps: float,
    k_pe: torch.Tensor | None,
    k_rope_cos_sin_cache: torch.Tensor,
    index_k: torch.Tensor | None,
    index_k_layer_norm_w: torch.Tensor | None,
    index_k_layer_norm_bias: torch.Tensor | None,
    index_k_layer_norm_eps: float,
    index_k_rope_cos_sin_cache: torch.Tensor | None,
    topk_indices_buffer: torch.Tensor,
    # Cache params for fused writes
    slot_mapping: torch.Tensor | None = None,
    indexer_slot_mapping: torch.Tensor | None = None,
    indexer_k_cache: torch.Tensor | None = None,
    indexer_cache_shuffled: bool = False,
    mla_kv_cache: torch.Tensor | None = None,
    mla_kv_cache_dtype: str = "auto",
    mla_k_scale: torch.Tensor | None = None,
    has_indexer: bool = True,
    index_rope_interleave: bool = False,
    q_c_out: torch.Tensor | None = None,
    q_c_fp8_out: torch.Tensor | None = None,
    q_c_scale_out: torch.Tensor | None = None,
    write_q_c_out: bool = True,
    kv_c_out: torch.Tensor | None = None,
    k_pe_out: torch.Tensor | None = None,
    index_k_out: torch.Tensor | None = None,
    skip_scale: bool = False,
    prepacked_q_u8: torch.Tensor | None = None,
    prepacked_q_scale_off: int = 0,
    prepacked_kv_u8: torch.Tensor | None = None,
) -> torch.Tensor | None:
    assert positions.ndim == 1
    assert topk_indices_buffer.ndim == 2

    num_tokens = positions.shape[0]
    device = positions.device
    prepacked_q = prepacked_q_u8 is not None
    prepacked_kv = prepacked_kv_u8 is not None
    if prepacked_q:
        assert prepacked_q_u8 is not None
        assert q_c_fp8_out is not None and q_c_scale_out is not None
        assert not write_q_c_out
        assert prepacked_q_u8.ndim == 2 and prepacked_q_u8.dtype == torch.uint8
        q_dim = q_c_fp8_out.shape[-1]
        assert q_dim % 4 == 0 and prepacked_q_scale_off % 4 == 0
        q_c_arg: torch.Tensor = prepacked_q_u8
    else:
        assert q_c is not None and q_c.ndim == 2
        q_dim = q_c.shape[-1]
        q_c_arg = q_c

    if prepacked_kv:
        assert prepacked_kv_u8 is not None
        assert prepacked_kv_u8.ndim == 2 and prepacked_kv_u8.dtype == torch.uint8
        assert prepacked_kv_u8.shape[1] % 4 == 0
        assert kv_c_out is None and k_pe_out is None
        kv_dim = 512
        kv_c_arg: torch.Tensor = prepacked_kv_u8
        k_pe_arg: torch.Tensor = _dummy((1, 1), kv_rms_norm_w.dtype, device)
        prepacked_kv_i32 = prepacked_kv_u8.shape[1] // 4
        prepacked_kv_i32_block = triton.next_power_of_2(prepacked_kv_i32)
    else:
        assert kv_c is not None and kv_c.ndim == 2
        assert k_pe is not None and k_pe.ndim == 2
        kv_dim = kv_c.shape[-1]
        kv_c_arg = kv_c
        k_pe_arg = k_pe
        prepacked_kv_i32 = 1
        prepacked_kv_i32_block = 1

    # Shared (no-indexer) layers: substitute cached 1-element dummies so the
    # kernel launches cleanly; pid 0/3 (indexer + topk fill) skipped by
    # HAS_INDEXER and never dereference them.
    if not has_indexer:
        indexer_k_cache = None
        index_k = _dummy((1, 1), q_rms_norm_w.dtype, device)
        index_k_layer_norm_w = _dummy((1,), torch.float32, device)
        index_k_layer_norm_bias = _dummy((1,), torch.float32, device)
        index_k_rope_cos_sin_cache = k_rope_cos_sin_cache
    assert index_k is not None
    assert index_k_rope_cos_sin_cache is not None
    index_k_dim = index_k.shape[-1]
    topk = topk_indices_buffer.shape[-1]
    if indexer_k_cache is not None or mla_kv_cache is not None:
        assert slot_mapping is not None
    else:
        slot_mapping = None

    # --- Indexer K cache setup ---
    if indexer_k_cache is not None:
        assert slot_mapping is not None
        if indexer_slot_mapping is None:
            indexer_slot_mapping = slot_mapping
        idx_cache_mx_scale = mqa_logits_use_mx_scales()
        idx_cache_scale_view = indexer_k_cache.view(torch.uint8).view(
            torch.int32 if idx_cache_mx_scale else torch.float32
        )
        idx_cache_block_size = indexer_k_cache.shape[1]
        idx_cache_stride = indexer_k_cache.shape[2]
        # The caller's cache reports whether its reader expects the shuffled
        # layout; see DeepseekV32IndexerCache.uses_shuffled_layout.
        idx_cache_shuffle = indexer_cache_shuffled
        if idx_cache_shuffle:
            assert idx_cache_block_size % _INDEXER_CACHE_BLOCK_TILE == 0, (
                f"indexer K cache block size {idx_cache_block_size} must be a "
                f"multiple of {_INDEXER_CACHE_BLOCK_TILE} for the shuffled layout"
            )
        idx_cache_stride = indexer_k_cache.stride(0)
        if indexer_k_cache.dtype == torch.uint8:
            indexer_k_cache = indexer_k_cache.view(_FP8_DTYPE)
        # The head tile is a byte count; the kernel indexes the cache in elements.
        idx_cache_head_tile = (
            _INDEXER_CACHE_HEAD_TILE_BYTES // indexer_k_cache.element_size()
        )
    else:
        idx_cache_scale_view = None
        idx_cache_mx_scale = False
        idx_cache_block_size = 1
        idx_cache_stride = 0
        idx_cache_shuffle = False
        idx_cache_head_tile = _INDEXER_CACHE_HEAD_TILE_BYTES

    # --- MLA KV cache setup ---
    mla_cache_nvfp4 = mla_kv_cache_dtype == "nvfp4_ds_mla"
    mla_cache_ds_mla = mla_kv_cache_dtype == "fp8_ds_mla" or mla_cache_nvfp4
    mla_cache_fp8 = is_quantized_kv_cache(mla_kv_cache_dtype) and not mla_cache_ds_mla
    mla_num_tiles = 1
    mla_ds_scale_view = torch.empty(0, dtype=torch.float32, device=device)
    mla_ds_rope_view = torch.empty(0, dtype=torch.bfloat16, device=device)
    if mla_kv_cache is not None and mla_kv_cache.numel() > 0:
        mla_block_size = mla_kv_cache.shape[1]
        if prepacked_kv:
            u8_cache = mla_kv_cache.view(torch.uint8)
            mla_block_stride = u8_cache.stride(0)
            mla_entry_stride = u8_cache.stride(1)
            mla_kv_cache = u8_cache
        elif mla_cache_ds_mla:
            # Custom byte-addressed layout: 656 B/token for fp8_ds_mla, 352 B
            # for nvfp4_ds_mla. mla_cache_ptr is the 1-byte fp8 view, so
            # block/entry strides are byte offsets and the fp32/bf16 views
            # (fp8_ds_mla only) share the same buffer.
            assert kv_dim == 512, "ds_mla layouts require kv_lora_rank == 512"
            mla_num_tiles = kv_dim // 16 if mla_cache_nvfp4 else kv_dim // 128
            u8_cache = mla_kv_cache.view(torch.uint8)
            mla_block_stride = u8_cache.stride(0)
            mla_entry_stride = u8_cache.stride(1)
            mla_ds_scale_view = u8_cache.view(torch.float32)
            mla_ds_rope_view = u8_cache.view(torch.bfloat16)
            mla_kv_cache = u8_cache.view(_FP8_DTYPE)
        else:
            mla_block_stride = mla_kv_cache.stride(0)
            mla_entry_stride = mla_kv_cache.stride(1)
            if mla_cache_fp8 and mla_kv_cache.dtype == torch.uint8:
                mla_kv_cache = mla_kv_cache.view(_FP8_DTYPE)
        if mla_k_scale is None:
            mla_k_scale = torch.ones(1, dtype=torch.float32, device=device)
    else:
        # Dummy cache values; a zero entry stride disables the cache write.
        mla_kv_cache = torch.empty(
            0, dtype=torch.uint8 if prepacked_kv else torch.bfloat16, device=device
        )
        mla_block_stride = 0
        mla_entry_stride = 0
        mla_block_size = 1
        mla_k_scale = _dummy((1,), torch.float32, device)

    quantize_q_c = q_c_fp8_out is not None
    if q_c_fp8_out is not None:
        assert q_c_scale_out is not None
        assert q_c_fp8_out.shape == (num_tokens, q_dim) and q_c_fp8_out.stride(1) == 1
        assert q_c_fp8_out.dtype == _FP8_DTYPE
        assert q_c_scale_out.shape == (num_tokens, 1)
        assert q_c_scale_out.is_contiguous() and q_c_scale_out.dtype == torch.float32
        q_c_fp8_out_stride = q_c_fp8_out.stride(0)
    else:
        q_c_fp8_out_stride = 0

    if write_q_c_out:
        assert q_c is not None
        if q_c_out is None:
            # empty_like's default would keep a one-token column slice's row stride;
            # low-latency GEMM tables behind q_b_proj and wq_b take packed rows.
            q_c_out = torch.empty_like(q_c, memory_format=torch.contiguous_format)
        q_c_out_stride = q_c_out.stride(0)
    else:
        q_c_out = None
        q_c_out_stride = 0
    kv_c_out_stride = 0
    k_pe_out_stride = 0
    index_k_out_stride = 0
    if kv_c_out is not None:
        assert kv_c is not None and kv_c_out.shape == kv_c.shape
        kv_c_out_stride = kv_c_out.stride(0)
    if k_pe_out is not None:
        assert k_pe is not None and k_pe_out.shape == k_pe.shape
        k_pe_out_stride = k_pe_out.stride(0)
    if index_k_out is not None:
        assert index_k_out.shape == index_k.shape
        index_k_out_stride = index_k_out.stride(0)
    use_pdl = current_platform.is_arch_support_pdl()
    pdl_kwargs = (
        {"USE_PDL": use_pdl, "launch_pdl": True} if use_pdl else {"USE_PDL": use_pdl}
    )
    if num_tokens > 0:
        _fused_norm_rope_kernel[(num_tokens, 4)](
            positions,
            # Q RMS norm (+ optional FP8 quant)
            q_c_arg,
            q_c_arg.stride(0),
            q_c_arg.shape[0],
            q_rms_norm_w,
            q_rms_eps,
            q_c_out,
            q_c_out_stride,
            q_dim,
            triton.next_power_of_2(q_dim),
            q_c_fp8_out,
            q_c_fp8_out_stride,
            q_c_scale_out,
            write_q_c_out,
            quantize_q_c,
            _FP8_MIN_SCALE,
            # KV RMS norm
            kv_c_arg,
            kv_c_arg.stride(0),
            kv_rms_norm_w,
            kv_rms_eps,
            kv_c_out,
            kv_c_out_stride,
            kv_dim,
            # KV RoPE
            k_pe_arg,
            k_pe_arg.stride(0),
            k_rope_cos_sin_cache,
            k_rope_cos_sin_cache.stride(0),
            k_pe_out,
            k_pe_out_stride,
            k_rope_cos_sin_cache.shape[-1] // 2,
            # Index K layer norm + RoPE + FP8 quant
            index_k,
            index_k.stride(0),
            index_k_layer_norm_w,
            index_k_layer_norm_bias,
            index_k_layer_norm_eps,
            index_k_dim,
            triton.next_power_of_2(index_k_dim),
            index_k_rope_cos_sin_cache,
            index_k_rope_cos_sin_cache.stride(0),
            index_k_out,
            index_k_out_stride,
            index_k_rope_cos_sin_cache.shape[-1] // 2,
            # Cache params
            slot_mapping,
            indexer_slot_mapping,
            indexer_k_cache,
            idx_cache_scale_view,
            idx_cache_block_size,
            idx_cache_stride,
            idx_cache_shuffle,
            _INDEXER_CACHE_BLOCK_TILE,
            idx_cache_head_tile,
            idx_cache_mx_scale,
            # MLA KV cache (uses same slot_mapping)
            mla_kv_cache,
            mla_block_stride,
            mla_entry_stride,
            mla_block_size,
            mla_cache_fp8,
            mla_cache_fp8 and skip_scale,
            mla_k_scale,
            mla_ds_scale_view,
            mla_ds_rope_view,
            mla_cache_ds_mla and not mla_cache_nvfp4,
            mla_cache_nvfp4,
            mla_num_tiles,
            kv_dim // mla_num_tiles if mla_cache_ds_mla else 1,
            # Top k indices buffer
            topk_indices_buffer,
            topk_indices_buffer.stride(0),
            topk,
            TOPK_BLOCK_SIZE=1024,
            HAS_INDEXER=has_indexer,
            INDEX_ROPE_INTERLEAVE=index_rope_interleave,
            FP8_MAX=_FP8_MAX,
            USE_FNUZ=_USE_FNUZ,
            PREPACKED_Q_C=prepacked_q,
            PREPACKED_Q_I32_BLOCK=triton.next_power_of_2(q_dim // 4)
            if prepacked_q
            else 1,
            PREPACKED_Q_SCALE_OFF=prepacked_q_scale_off,
            PREPACKED_KV=prepacked_kv,
            PREPACKED_KV_I32=prepacked_kv_i32,
            PREPACKED_KV_I32_BLOCK=prepacked_kv_i32_block,
            **pdl_kwargs,
        )
    return q_c_out


@triton.jit
def _fused_q_kernel(
    pos_ptr,
    # MQA query PE: RoPE + FP8 pack into output tail
    q_pe_ptr,
    q_pe_stride0,
    q_pe_stride1,
    NUM_Q_HEADS: tl.constexpr,
    q_pe_cos_sin_ptr,
    q_pe_cos_sin_stride,
    Q_PE_HALF_ROT_DIM: tl.constexpr,
    # Index Q RoPE
    index_q_ptr,
    index_q_stride0,
    index_q_stride1,
    NUM_INDEX_Q_HEADS: tl.constexpr,
    index_q_cos_sin_ptr,
    index_q_cos_sin_stride,
    INDEX_Q_HALF_ROT_DIM: tl.constexpr,
    # Index Q Quantize
    index_q_fp8_ptr,
    index_q_fp8_stride0,
    index_q_fp8_stride1,
    INDEX_Q_HEAD_DIM: tl.constexpr,
    # MQA query pack: quantize ql_nope and RoPE+quantize q_pe into mqa_q_fp8
    ql_nope_ptr,
    ql_nope_stride0,
    ql_nope_stride1,
    mqa_q_fp8_ptr,
    mqa_q_fp8_stride0,
    mqa_q_fp8_stride1,
    q_scale_ptr,
    QL_NOPE_DIM: tl.constexpr,
    QL_NOPE_BLOCK: tl.constexpr,
    # bf16 MQA query RoPE output (when QUANTIZE_MQA is False); the NoPE part is
    # consumed directly from ql_nope, so only the RoPE'd q_pe is written here.
    q_pe_out_ptr,
    q_pe_out_stride0,
    q_pe_out_stride1,
    # Index weights
    index_weights_ptr,
    index_weights_stride,
    index_weights_softmax_scale,
    index_weights_head_scale,
    index_weights_out_ptr,
    index_weights_out_stride,
    HAS_INDEXER: tl.constexpr,
    INDEX_ROPE_INTERLEAVE: tl.constexpr,
    QUANTIZE_MQA: tl.constexpr,
    USE_PDL: tl.constexpr,
    FP8_MAX: tl.constexpr,
    USE_FNUZ: tl.constexpr,
):
    tok_idx = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1)
    head_idx = tl.program_id(2)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    fp8_dtype = tl.float8e4b8 if USE_FNUZ else tl.float8e4nv

    if pid == 2:
        # ql_nope quantize + pack into the front of mqa_q_fp8. On the bf16
        # query path ql_nope is consumed as-is (no pack), so skip entirely.
        if not QUANTIZE_MQA:
            return
        if 2 * head_idx >= NUM_Q_HEADS:
            return

        scale = tl.load(q_scale_ptr)
        for local_head in range(2):
            q_head_idx = head_idx * 2 + local_head
            if q_head_idx < NUM_Q_HEADS:
                ql_nope_off = tl.arange(0, QL_NOPE_BLOCK)
                ql_nope_mask = ql_nope_off < QL_NOPE_DIM
                ql_nope = tl.load(
                    ql_nope_ptr
                    + tok_idx * ql_nope_stride0
                    + q_head_idx * ql_nope_stride1
                    + ql_nope_off,
                    mask=ql_nope_mask,
                ).to(tl.float32)
                ql_nope_fp8 = (ql_nope / scale).to(fp8_dtype)
                tl.store(
                    mqa_q_fp8_ptr
                    + tok_idx * mqa_q_fp8_stride0
                    + q_head_idx * mqa_q_fp8_stride1
                    + ql_nope_off,
                    ql_nope_fp8,
                    mask=ql_nope_mask,
                )
        return
    elif pid == 0:
        # q_pe RoPE + quantize + pack into the tail of mqa_q_fp8.
        if 2 * head_idx >= NUM_Q_HEADS:
            return

        pos = tl.load(pos_ptr + tok_idx)
        cos, sin = _get_cos_sin(
            q_pe_cos_sin_ptr,
            q_pe_cos_sin_stride,
            pos,
            Q_PE_HALF_ROT_DIM,
        )

        scale = tl.load(q_scale_ptr)
        for local_head in range(2):
            q_head_idx = head_idx * 2 + local_head
            if q_head_idx < NUM_Q_HEADS:
                rot_off = tl.arange(0, Q_PE_HALF_ROT_DIM)
                x1 = tl.load(
                    q_pe_ptr
                    + tok_idx * q_pe_stride0
                    + q_head_idx * q_pe_stride1
                    + rot_off * 2,
                ).to(tl.float32)
                x2 = tl.load(
                    q_pe_ptr
                    + tok_idx * q_pe_stride0
                    + q_head_idx * q_pe_stride1
                    + rot_off * 2
                    + 1
                ).to(tl.float32)
                r1 = x1 * cos - x2 * sin
                r2 = x2 * cos + x1 * sin
                if QUANTIZE_MQA:
                    tl.store(
                        mqa_q_fp8_ptr
                        + tok_idx * mqa_q_fp8_stride0
                        + q_head_idx * mqa_q_fp8_stride1
                        + QL_NOPE_DIM
                        + rot_off * 2,
                        (r1 / scale).to(fp8_dtype),
                    )
                    tl.store(
                        mqa_q_fp8_ptr
                        + tok_idx * mqa_q_fp8_stride0
                        + q_head_idx * mqa_q_fp8_stride1
                        + QL_NOPE_DIM
                        + rot_off * 2
                        + 1,
                        (r2 / scale).to(fp8_dtype),
                    )
                else:
                    # bf16 query: write the RoPE'd q_pe unquantized.
                    out_ty = q_pe_out_ptr.dtype.element_ty
                    q_pe_dst = (
                        q_pe_out_ptr
                        + tok_idx * q_pe_out_stride0
                        + q_head_idx * q_pe_out_stride1
                    )
                    tl.store(q_pe_dst + rot_off * 2, r1.to(out_ty))
                    tl.store(q_pe_dst + rot_off * 2 + 1, r2.to(out_ty))
        return
    elif pid == 1:
        # Index Q RoPE + fp8 quant, all in registers. The roped bf16 index_q is
        # never consumed (only the fp8 below is), so we avoid an in-place
        # store-then-reload round-trip.
        if not HAS_INDEXER:
            return
        if head_idx >= NUM_INDEX_Q_HEADS:
            return
        _indexer_q_rope_quant(
            pos_ptr,
            index_q_ptr,
            index_q_stride0,
            index_q_stride1,
            index_q_cos_sin_ptr,
            index_q_cos_sin_stride,
            index_q_fp8_ptr,
            index_q_fp8_stride0,
            index_q_fp8_stride1,
            index_weights_ptr,
            index_weights_stride,
            index_weights_softmax_scale,
            index_weights_head_scale,
            index_weights_out_ptr,
            index_weights_out_stride,
            tok_idx,
            head_idx,
            INDEX_Q_HALF_ROT_DIM=INDEX_Q_HALF_ROT_DIM,
            INDEX_Q_HEAD_DIM=INDEX_Q_HEAD_DIM,
            INDEX_ROPE_INTERLEAVE=INDEX_ROPE_INTERLEAVE,
            FP8_MAX=FP8_MAX,
            USE_FNUZ=USE_FNUZ,
        )


@triton.jit
def _indexer_q_rope_quant(
    pos_ptr,
    index_q_ptr,
    index_q_stride0,
    index_q_stride1,
    index_q_cos_sin_ptr,
    index_q_cos_sin_stride,
    index_q_fp8_ptr,
    index_q_fp8_stride0,
    index_q_fp8_stride1,
    index_weights_ptr,
    index_weights_stride,
    index_weights_softmax_scale,
    index_weights_head_scale,
    index_weights_out_ptr,
    index_weights_out_stride,
    tok_idx,
    head_idx,
    INDEX_Q_HALF_ROT_DIM: tl.constexpr,
    INDEX_Q_HEAD_DIM: tl.constexpr,
    INDEX_ROPE_INTERLEAVE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    USE_FNUZ: tl.constexpr,
):
    pos = tl.load(pos_ptr + tok_idx)
    index_q_block = tl.arange(0, INDEX_Q_HEAD_DIM)
    iq_base = index_q_ptr + tok_idx * index_q_stride0 + head_idx * index_q_stride1
    index_q = tl.load(iq_base + index_q_block).to(tl.float32)

    in_rope = index_q_block < 2 * INDEX_Q_HALF_ROT_DIM
    if INDEX_ROPE_INTERLEAVE:
        cos_idx = index_q_block // 2
        partner_offs = tl.where(in_rope, index_q_block ^ 1, index_q_block)
        sign = tl.where(index_q_block % 2 == 0, -1.0, 1.0)
    else:
        cos_idx = index_q_block % INDEX_Q_HALF_ROT_DIM
        partner_offs = tl.where(
            in_rope, index_q_block ^ INDEX_Q_HALF_ROT_DIM, index_q_block
        )
        sign = tl.where(index_q_block < INDEX_Q_HALF_ROT_DIM, -1.0, 1.0)
    cos_full = tl.load(
        index_q_cos_sin_ptr + pos * index_q_cos_sin_stride + cos_idx,
        mask=in_rope,
        other=1.0,
    ).to(tl.float32)
    sin_full = tl.load(
        index_q_cos_sin_ptr
        + pos * index_q_cos_sin_stride
        + INDEX_Q_HALF_ROT_DIM
        + cos_idx,
        mask=in_rope,
        other=0.0,
    ).to(tl.float32)
    partner = tl.load(iq_base + partner_offs).to(tl.float32)
    roped = index_q * cos_full + sign * partner * sin_full
    index_q = tl.where(in_rope, roped, index_q)

    index_q_fp8, index_q_scale = _fp8_ue8m0_quantize(index_q, FP8_MAX, USE_FNUZ)
    tl.store(
        index_q_fp8_ptr
        + tok_idx * index_q_fp8_stride0
        + head_idx * index_q_fp8_stride1
        + index_q_block,
        index_q_fp8,
    )

    index_weights = tl.load(
        index_weights_ptr + tok_idx * index_weights_stride + head_idx
    ).to(tl.float32)
    index_weights *= index_q_scale
    index_weights *= index_weights_softmax_scale
    index_weights *= index_weights_head_scale
    tl.store(
        index_weights_out_ptr + tok_idx * index_weights_out_stride + head_idx,
        index_weights,
    )


@triton.jit
def _fused_indexer_q_kernel(
    pos_ptr,
    index_q_ptr,
    index_q_stride0,
    index_q_stride1,
    index_q_cos_sin_ptr,
    index_q_cos_sin_stride,
    INDEX_Q_HALF_ROT_DIM: tl.constexpr,
    index_q_fp8_ptr,
    index_q_fp8_stride0,
    index_q_fp8_stride1,
    INDEX_Q_HEAD_DIM: tl.constexpr,
    index_weights_ptr,
    index_weights_stride,
    index_weights_softmax_scale,
    index_weights_head_scale,
    index_weights_out_ptr,
    index_weights_out_stride,
    INDEX_ROPE_INTERLEAVE: tl.constexpr,
    USE_PDL: tl.constexpr,
    FP8_MAX: tl.constexpr,
    USE_FNUZ: tl.constexpr,
):
    tok_idx = tl.program_id(0).to(tl.int64)
    head_idx = tl.program_id(1).to(tl.int64)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    _indexer_q_rope_quant(
        pos_ptr,
        index_q_ptr,
        index_q_stride0,
        index_q_stride1,
        index_q_cos_sin_ptr,
        index_q_cos_sin_stride,
        index_q_fp8_ptr,
        index_q_fp8_stride0,
        index_q_fp8_stride1,
        index_weights_ptr,
        index_weights_stride,
        index_weights_softmax_scale,
        index_weights_head_scale,
        index_weights_out_ptr,
        index_weights_out_stride,
        tok_idx,
        head_idx,
        INDEX_Q_HALF_ROT_DIM=INDEX_Q_HALF_ROT_DIM,
        INDEX_Q_HEAD_DIM=INDEX_Q_HEAD_DIM,
        INDEX_ROPE_INTERLEAVE=INDEX_ROPE_INTERLEAVE,
        FP8_MAX=FP8_MAX,
        USE_FNUZ=USE_FNUZ,
    )


def fused_indexer_q(
    positions: torch.Tensor,
    index_q: torch.Tensor,
    index_q_cos_sin_cache: torch.Tensor,
    index_weights: torch.Tensor,
    index_weights_softmax_scale: float,
    index_weights_head_scale: float,
    *,
    index_rope_interleave: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE + ue8m0 FP8 quantize indexer queries and scale indexer weights."""
    assert positions.ndim == 1 and positions.dtype == torch.int64
    assert index_q.ndim == 3
    assert index_q_cos_sin_cache.ndim == 2
    assert index_weights.ndim == 2
    index_q_fp8 = torch.empty_like(index_q, dtype=_FP8_DTYPE)
    index_weights_out = torch.empty_like(index_weights, dtype=torch.float32)

    if current_platform.is_cuda():
        from vllm.models.deepseek_v32.nvidia.ops.fused_q_cutedsl import (
            fused_indexer_q_cutedsl,
            is_fused_indexer_q_cutedsl_supported,
        )

        if is_fused_indexer_q_cutedsl_supported(
            index_q, index_q_cos_sin_cache, index_weights
        ):
            fused_indexer_q_cutedsl(
                positions,
                index_q,
                index_q_cos_sin_cache,
                index_weights,
                index_weights_softmax_scale,
                index_weights_head_scale,
                index_q_fp8,
                index_weights_out,
                index_rope_interleave=index_rope_interleave,
            )
            return index_q_fp8, index_weights_out

    use_pdl = current_platform.is_arch_support_pdl()
    pdl_kwargs = (
        {"USE_PDL": use_pdl, "launch_pdl": True} if use_pdl else {"USE_PDL": use_pdl}
    )
    _fused_indexer_q_kernel[(positions.shape[0], index_q.shape[1])](
        positions,
        index_q,
        index_q.stride(0),
        index_q.stride(1),
        index_q_cos_sin_cache,
        index_q_cos_sin_cache.stride(0),
        index_q_cos_sin_cache.shape[-1] // 2,
        index_q_fp8,
        index_q_fp8.stride(0),
        index_q_fp8.stride(1),
        index_q.shape[2],
        index_weights,
        index_weights.stride(0),
        index_weights_softmax_scale,
        index_weights_head_scale,
        index_weights_out,
        index_weights_out.stride(0),
        INDEX_ROPE_INTERLEAVE=index_rope_interleave,
        FP8_MAX=_FP8_MAX,
        USE_FNUZ=_USE_FNUZ,
        **pdl_kwargs,
        num_warps=1,
    )
    return index_q_fp8, index_weights_out


def fused_q(
    positions: torch.Tensor,
    q_pe: torch.Tensor,
    q_pe_cos_sin_cache: torch.Tensor,
    index_q: torch.Tensor | None,
    index_q_cos_sin_cache: torch.Tensor | None,
    ql_nope: torch.Tensor,
    q_scale: torch.Tensor,
    # Index weights
    index_weights: torch.Tensor | None,
    index_weights_softmax_scale: float,
    index_weights_head_scale: float,
    has_indexer: bool = True,
    index_rope_interleave: bool = False,
    quantize_mqa: bool = True,
    q_pe_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse the MQA-query and indexer-query RoPE/quantization.

    Returns `(index_q_fp8, index_weights_out, mqa_q)`. When `quantize_mqa`
    is True (FlashInfer sparse, fp8 query) `mqa_q` is a single fp8 tensor
    packing `[ql_nope; q_pe]`. When False (bf16 query) it is the RoPE'd
    `q_pe` in bf16; passing a pre-allocated strided tail view via `q_pe_out`
    (e.g. `mqa_q_buf[..., kv_lora_rank:]`) writes RoPE'd `q_pe` directly into
    a contiguous `[ql_nope; q_pe]` buffer without a subsequent `torch.cat`.
    """
    assert positions.ndim == 1
    assert positions.dtype == torch.int64
    assert q_pe.ndim == 3
    assert q_pe_cos_sin_cache.ndim == 2
    assert ql_nope.ndim == 3
    assert ql_nope.shape[:2] == q_pe.shape[:2]
    assert q_scale.dtype == torch.float32 and q_scale.numel() == 1
    num_tokens = positions.shape[0]
    num_q_heads = q_pe.shape[1]
    # Grid's 3rd dim must cover the MQA-pack heads (pid 0/2 iterate 2 heads
    # each) and, when present, the indexer heads (pid 1).
    mqa_grid_heads = (num_q_heads + 1) // 2
    if not has_indexer:
        # Shared layer: cached 1-element dummies; pid 1 skipped by HAS_INDEXER
        # and never dereferences them.
        index_q = _dummy((1, 1, 1), q_pe.dtype, q_pe.device)
        index_q_cos_sin_cache = q_pe_cos_sin_cache
        index_weights = _dummy((1, 1), torch.float32, q_pe.device)
    assert index_q is not None and index_q.ndim == 3
    assert index_q_cos_sin_cache is not None
    assert index_weights is not None
    num_index_q_heads = index_q.shape[1]
    index_q_head_dim = index_q.shape[2]
    if quantize_mqa:
        assert q_pe_out is None, "q_pe_out is only supported when quantize_mqa=False"
        # fp8 path: pack [ql_nope; q_pe] into a single fp8 tensor.
        mqa_q_fp8 = torch.empty(
            q_pe.shape[0],
            q_pe.shape[1],
            ql_nope.shape[2] + q_pe.shape[2],
            dtype=_FP8_DTYPE,
            device=q_pe.device,
        )
        # Placeholder; pid 0 packs q_pe into mqa_q_fp8 instead.
        q_pe_out_buf = mqa_q_fp8
        mqa_q = mqa_q_fp8
    else:
        # bf16 path: write the RoPE'd q_pe into the caller's tail view or a
        # standalone buffer when no pre-allocated view is supplied.
        if q_pe_out is None:
            q_pe_out_buf = torch.empty_like(q_pe)
        else:
            assert q_pe_out.shape == q_pe.shape
            assert q_pe_out.dtype == q_pe.dtype
            assert q_pe_out.device == q_pe.device
            assert q_pe_out.stride(2) == 1
            q_pe_out_buf = q_pe_out
        mqa_q_fp8 = q_pe_out_buf  # unused placeholder for the fp8 pack pointer
        mqa_q = q_pe_out_buf

    # fused_q is shared with the ROCm path, and the CuTeDSL module imports
    # cutlass at module scope, so only reach for it on CUDA.
    cutedsl_kernel: Callable[..., None] | None = None
    if current_platform.is_cuda():
        from vllm.models.deepseek_v32.nvidia.ops.fused_q_cutedsl import (
            fused_q_cutedsl,
            is_fused_q_cutedsl_supported,
        )

        if is_fused_q_cutedsl_supported(
            q_pe,
            index_q,
            ql_nope,
            has_indexer=has_indexer,
            quantize_mqa=quantize_mqa,
            q_pe_out=None if quantize_mqa else q_pe_out_buf,
        ):
            cutedsl_kernel = fused_q_cutedsl
    grid_heads = max(mqa_grid_heads, num_index_q_heads)

    index_q_fp8 = torch.empty_like(index_q, dtype=_FP8_DTYPE)
    index_weights_out = torch.empty_like(index_weights, dtype=torch.float32)
    if cutedsl_kernel is not None:
        cutedsl_kernel(
            positions,
            q_pe,
            q_pe_cos_sin_cache,
            ql_nope,
            q_scale,
            mqa_q,
            index_q,
            index_q_cos_sin_cache,
            index_weights,
            index_weights_softmax_scale,
            index_weights_head_scale,
            index_q_fp8,
            index_weights_out,
            has_indexer=has_indexer,
            index_rope_interleave=index_rope_interleave,
            quantize_mqa=quantize_mqa,
        )
        return index_q_fp8, index_weights_out, mqa_q

    use_pdl = current_platform.is_arch_support_pdl()
    pdl_kwargs = (
        {"USE_PDL": use_pdl, "launch_pdl": True} if use_pdl else {"USE_PDL": use_pdl}
    )
    _fused_q_kernel[(num_tokens, 3, grid_heads)](
        positions,
        q_pe,
        q_pe.stride(0),
        q_pe.stride(1),
        num_q_heads,
        q_pe_cos_sin_cache,
        q_pe_cos_sin_cache.stride(0),
        q_pe_cos_sin_cache.shape[-1] // 2,
        index_q,
        index_q.stride(0),
        index_q.stride(1),
        num_index_q_heads,
        index_q_cos_sin_cache,
        index_q_cos_sin_cache.stride(0),
        index_q_cos_sin_cache.shape[-1] // 2,
        index_q_fp8,
        index_q_fp8.stride(0),
        index_q_fp8.stride(1),
        index_q_head_dim,
        ql_nope,
        ql_nope.stride(0),
        ql_nope.stride(1),
        mqa_q_fp8,
        mqa_q_fp8.stride(0),
        mqa_q_fp8.stride(1),
        q_scale,
        ql_nope.shape[2],
        triton.next_power_of_2(ql_nope.shape[2]),
        q_pe_out_buf,
        q_pe_out_buf.stride(0),
        q_pe_out_buf.stride(1),
        index_weights,
        index_weights.stride(0),
        index_weights_softmax_scale,
        index_weights_head_scale,
        index_weights_out,
        index_weights_out.stride(0),
        HAS_INDEXER=has_indexer,
        INDEX_ROPE_INTERLEAVE=index_rope_interleave,
        QUANTIZE_MQA=quantize_mqa,
        FP8_MAX=_FP8_MAX,
        USE_FNUZ=_USE_FNUZ,
        **pdl_kwargs,
        # num_warps=1 is optimal here: each program is a single 128-element
        # rope+quant, so the kernel is program-count/occupancy bound, not
        # per-program compute bound (swept 1/2/4/8 — 1 wins or ties everywhere).
        num_warps=1,
    )
    return index_q_fp8, index_weights_out, mqa_q


@triton.jit
def _fused_eh_norm_kernel(
    pos_ptr,
    embeds_ptr,
    embeds_stride,
    prev_ptr,
    prev_stride,
    enorm_w_ptr,
    hnorm_w_ptr,
    eps,
    out_ptr,
    out_stride,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """MTP input fusion: zero embeds at position 0, RMSNorm(embeds) with enorm
    and RMSNorm(prev_hidden) with hnorm, written side-by-side into `out`
    ([N, 2H]) ready for the eh_proj GEMM. Replaces where + 2x RMSNorm + cat."""
    tok = tl.program_id(0)
    off = tl.arange(0, BLOCK)
    mask = off < H

    pos = tl.load(pos_ptr + tok)
    e = tl.load(embeds_ptr + tok * embeds_stride + off, mask=mask, other=0.0)
    e = tl.where(pos == 0, 0.0, e.to(tl.float32))
    ew = tl.load(enorm_w_ptr + off, mask=mask)
    e_normed = _rms_norm(e, ew, eps, H)
    tl.store(out_ptr + tok * out_stride + off, e_normed, mask=mask)

    p = tl.load(prev_ptr + tok * prev_stride + off, mask=mask, other=0.0)
    hw = tl.load(hnorm_w_ptr + off, mask=mask)
    p_normed = _rms_norm(p, hw, eps, H)
    tl.store(out_ptr + tok * out_stride + H + off, p_normed, mask=mask)


def fused_eh_norm(
    positions: torch.Tensor,
    inputs_embeds: torch.Tensor,
    previous_hidden: torch.Tensor,
    enorm_w: torch.Tensor,
    hnorm_w: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Returns cat([enorm(masked embeds), hnorm(prev_hidden)]) -> [N, 2H]."""
    n, h = inputs_embeds.shape
    out = torch.empty(n, 2 * h, dtype=inputs_embeds.dtype, device=inputs_embeds.device)
    _fused_eh_norm_kernel[(n,)](
        positions,
        inputs_embeds,
        inputs_embeds.stride(0),
        previous_hidden,
        previous_hidden.stride(0),
        enorm_w,
        hnorm_w,
        eps,
        out,
        out.stride(0),
        h,
        triton.next_power_of_2(h),
    )
    return out
