# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V4.1 state saving/compression and independently schedulable cache insertion."""

from collections.abc import Mapping

import torch

from vllm.models.deepseek_v4.common.ops.fused_indexer_q import _fp32x2_to_fp4x2
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

if current_platform.is_rocm():
    from vllm.platforms.rocm import _ON_GFX950
else:
    _ON_GFX950 = False

# The ring and raw rows a ratio-2 request program pools are not adjacent, so
# reading them as one tile means joining two pointers. ROCm's Triton fails to
# legalize `tt.join` on pointers, so there the two rows are loaded separately.
_JOIN_ROW_PTRS = not current_platform.is_rocm()


def fused_save_compress_norm(
    kv_score: torch.Tensor,
    positions: torch.Tensor,
    state_cache: torch.Tensor | None,
    slot_mapping: torch.Tensor,
    query_start_loc: torch.Tensor | None,
    token_to_req_indices: torch.Tensor | None,
    rms_norm_weight: torch.Tensor,
    rms_norm_eps: float,
    compress_ratio: int,
    latent_out: torch.Tensor,
    prev_rows: torch.Tensor | None = None,
    prev_row_indices: torch.Tensor | None = None,
    kv_cache: torch.Tensor | None = None,
    kv_slot_mapping: torch.Tensor | None = None,
    cos_sin_cache: torch.Tensor | None = None,
    footer_scales: bool = False,
) -> None:
    """Pool each closed group into a normalized BF16 latent; save FP32 states.

    The latent feeds the main-cache insert and the indexer K path, which the
    attention layer schedules on separate streams.

    Ratio 2 keeps one ring block per request holding the open group's rows:
    position `p` lives in row `p % capacity` and `slot_mapping` encodes
    `block * capacity + p % capacity`. The grid has one program per request
    followed by one per pair of packed tokens. A request program handles the
    group that the chunk's first token closes with its predecessor's ring row,
    then stores the chunk's last `capacity` rows to the ring; because the
    same program does both, ring reads and writes never race. A pair program
    handles the group that ends inside its pair, reading both rows from the
    raw input. Ratio 1 has no ring and one program per token; `slot_mapping`
    then only marks valid tokens.

    Args:
        kv_score: FP32 [tokens, 512] for CR1, [tokens, 1024] for CR2.
        positions: Absolute positions of the packed request tokens.
        state_cache: Ring FP32 [blocks, capacity, 1024] KV/score states (CR2).
        slot_mapping: Ring slots (CR2) or main-cache slots (CR1).
        query_start_loc: [num_reqs + 1] token offsets of each request's chunk.
        token_to_req_indices: Request indices for the packed token rows.
        rms_norm_weight: BF16 [512] normalization weight.
        rms_norm_eps: RMSNorm epsilon.
        compress_ratio: Group size, either 1 or 2.
        latent_out: BF16 [tokens, 512], written only at valid group boundaries.
        prev_rows: FP32 [rows, 1024] rows gathered from all PCP ranks (CR2). A
            chunk reads its predecessor here where `prev_row_indices` is set,
            and the ring is left to `save_ring_rows`.
        prev_row_indices: [num_reqs] row in `prev_rows` holding the token
            before each chunk's first token, or -1 to read the ring.
        kv_cache: Paged main cache of 584 B V4 or 528 B V4.1 MXFP8 records
            (uint8) to insert the latent into, as `rope_quant_insert` does.
        kv_slot_mapping: Main-cache slots; at most as many as `slot_mapping`.
        cos_sin_cache: The RoPE [cos | sin] table `rope_quant_insert` reads.
        footer_scales: When True, store 528-byte V4.1 MXFP8 scales in a
            per-page footer instead of inline per token.

    """
    assert compress_ratio in (1, 2)
    assert kv_score.dtype == torch.float32
    assert kv_score.shape[1] == 512 * compress_ratio and kv_score.stride(1) == 1
    assert latent_out.shape == (kv_score.shape[0], 512)
    assert latent_out.is_contiguous() and latent_out.dtype == torch.bfloat16
    assert positions.is_contiguous() and slot_mapping.is_contiguous()
    # Rows stay 64-byte aligned, as the kernel's tl.multiple_of hint promises.
    assert kv_score.stride(0) % 16 == 0
    if compress_ratio == 2:
        assert state_cache is not None and query_start_loc is not None
        assert token_to_req_indices is not None
        assert query_start_loc.is_contiguous()
        assert token_to_req_indices.is_contiguous()
        assert state_cache.dtype == torch.float32
        assert state_cache.shape[2] == 1024 and state_cache.stride(2) == 1
        assert state_cache.stride(1) % 16 == 0
        state_stride, state_row_stride, state_block = (
            state_cache.stride(0),
            state_cache.stride(1),
            state_cache.shape[1],
        )
        num_reqs = query_start_loc.numel() - 1
        if prev_rows is not None:
            assert prev_row_indices is not None
            assert prev_row_indices.numel() >= num_reqs
            assert prev_rows.dtype == torch.float32 and prev_rows.shape[1] == 1024
            assert prev_rows.stride(1) == 1 and prev_rows.stride(0) % 16 == 0
    else:
        state_cache = query_start_loc = token_to_req_indices = None
        state_stride = state_row_stride = state_block = 1
        num_reqs = 0
    num_tokens = slot_mapping.numel()
    assert num_tokens <= min(kv_score.shape[0], positions.numel())
    if num_tokens == 0:
        return
    has_prev_rows = prev_rows is not None
    prev_row_stride = prev_rows.stride(0) if prev_rows is not None else 1
    num_cache_tokens = None
    cos_stride = cache_stride = cache_block = 1
    if kv_cache is not None:
        assert not has_prev_rows
        assert kv_slot_mapping is not None and cos_sin_cache is not None
        assert kv_cache.dtype == torch.uint8 and kv_cache.shape[-1] in (584, 528)
        assert kv_slot_mapping.is_contiguous()
        num_cache_tokens = kv_slot_mapping.numel()
        assert num_cache_tokens <= num_tokens
        cos_stride = cos_sin_cache.stride(0)
        cache_stride, cache_block = kv_cache.stride(0), kv_cache.shape[1]
    grid = num_reqs + triton.cdiv(num_tokens, compress_ratio)
    _fused_save_compress_norm_kernel[(grid,)](
        kv_score,
        positions,
        state_cache,
        slot_mapping,
        query_start_loc,
        token_to_req_indices,
        rms_norm_weight,
        latent_out,
        prev_rows if has_prev_rows else kv_score,
        prev_row_indices if has_prev_rows else slot_mapping,
        cos_sin_cache,
        kv_cache,
        kv_slot_mapping,
        num_cache_tokens,
        num_tokens,
        num_reqs,
        RAW_STRIDE=kv_score.stride(0),
        PREV_ROW_STRIDE=prev_row_stride,
        STATE_STRIDE=state_stride,
        STATE_ROW_STRIDE=state_row_stride,
        STATE_BLOCK=state_block,
        COMPRESS_RATIO=compress_ratio,
        EPS=rms_norm_eps,
        JOIN_ROW_PTRS=_JOIN_ROW_PTRS,
        HAS_PREV_ROWS=has_prev_rows,
        COS_STRIDE=cos_stride,
        CACHE_STRIDE=cache_stride,
        CACHE_BLOCK=cache_block,
        INSERT_CACHE=kv_cache is not None,
        MXFP8_RECORD=kv_cache is not None and kv_cache.shape[-1] == 528,
        FOOTER_SCALES=footer_scales,
        SANITIZE_CACHE_NANS=_ON_GFX950,
        num_warps=4,
        **({"launch_pdl": False} if current_platform.is_cuda() else {}),
    )


@triton.jit(do_not_specialize=["num_cache_tokens", "num_tokens", "num_reqs"])
def _fused_save_compress_norm_kernel(
    raw,
    positions,
    state,
    state_slots,
    query_start_loc,
    req_ids,
    norm_weight,
    latent,
    prev_rows,
    prev_row_indices,
    cos_sin,
    cache,
    cache_slots,
    num_cache_tokens,
    num_tokens,
    num_reqs,
    RAW_STRIDE: tl.constexpr,
    PREV_ROW_STRIDE: tl.constexpr,
    STATE_STRIDE: tl.constexpr,
    STATE_ROW_STRIDE: tl.constexpr,
    STATE_BLOCK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    EPS: tl.constexpr,
    JOIN_ROW_PTRS: tl.constexpr,
    HAS_PREV_ROWS: tl.constexpr,
    COS_STRIDE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    INSERT_CACHE: tl.constexpr,
    MXFP8_RECORD: tl.constexpr,
    FOOTER_SCALES: tl.constexpr,
    SANITIZE_CACHE_NANS: tl.constexpr,
):
    pid = tl.program_id(0)
    d = tl.arange(0, 512)

    if COMPRESS_RATIO == 2:  # noqa: SIM102 (constexpr branch, then runtime)
        if pid < num_reqs:
            # Request program: the group closed by the chunk's first token,
            # then the ring tail store.
            start = tl.load(query_start_loc + pid)
            end = tl.load(query_start_loc + pid + 1)
            if start >= end:
                return
            state_slot = tl.load(state_slots + start)
            if state_slot < 0:
                return
            position = tl.load(positions + start)
            if (position + 1) % 2 == 0:
                ring = state + (state_slot // STATE_BLOCK).to(tl.int64) * STATE_STRIDE
                prev = ring + ((position - 1) % STATE_BLOCK) * STATE_ROW_STRIDE
                if HAS_PREV_ROWS:
                    prev_idx = tl.load(prev_row_indices + pid)
                    # ROCm's pointer canonicalization fails on an scf.if that
                    # merges a >2 GiB ring pointer with a smaller tensor's
                    # (triton-lang/triton#12695).
                    prev = tl.where(
                        prev_idx >= 0,
                        prev_rows + prev_idx.to(tl.int64) * PREV_ROW_STRIDE,
                        prev,
                    )
                current = raw + start.to(tl.int64) * RAW_STRIDE
                if JOIN_ROW_PTRS:
                    # Joining pointers hides row alignment from Triton; restate it.
                    rows = tl.multiple_of(tl.join(prev, current)[:, None], (16, 16))
                    kv = tl.load(rows + d[None, :])
                    score = tl.load(rows + 512 + d[None, :])
                    # Every lane has read the ring before the tail store below
                    # writes it.
                    tl.debug_barrier()
                    pooled = tl.sum(kv * tl.softmax(score, 0), 0)
                else:
                    kv_prev = tl.load(prev + d)
                    score_prev = tl.load(prev + 512 + d)
                    kv_current = tl.load(current + d)
                    score_current = tl.load(current + 512 + d)
                    # Every lane has read the ring before the tail store below
                    # writes it.
                    tl.debug_barrier()
                    peak = tl.maximum(score_prev, score_current)
                    weight_prev = tl.exp(score_prev - peak)
                    weight_current = tl.exp(score_current - peak)
                    pooled = (kv_prev * weight_prev + kv_current * weight_current) / (
                        weight_prev + weight_current
                    )
                row = _store_latent(pooled, start, norm_weight, latent, EPS)
                if INSERT_CACHE:
                    _insert_latent(
                        row,
                        start,
                        position,
                        cos_sin,
                        cache,
                        cache_slots,
                        num_cache_tokens,
                        COS_STRIDE,
                        CACHE_STRIDE,
                        CACHE_BLOCK,
                        COMPRESS_RATIO,
                        MXFP8_RECORD,
                        FOOTER_SCALES,
                        SANITIZE_CACHE_NANS,
                    )
            if not HAS_PREV_ROWS:
                num_rows = tl.minimum(end - start, STATE_BLOCK)
                for k in tl.range(0, num_rows):
                    token = end - num_rows + k
                    slot = tl.load(state_slots + token)
                    if slot >= 0:
                        row = (
                            state
                            + (slot // STATE_BLOCK).to(tl.int64) * STATE_STRIDE
                            + (slot % STATE_BLOCK) * STATE_ROW_STRIDE
                        )
                        src = raw + token.to(tl.int64) * RAW_STRIDE
                        tl.store(row + d, tl.load(src + d))
                        tl.store(row + 512 + d, tl.load(src + 512 + d))
            return

    # Group program: one token (ratio 1) or the token of the pair that ends
    # a group (ratio 2). A chunk's first token belongs to its request program.
    t = (pid - num_reqs) * COMPRESS_RATIO
    if COMPRESS_RATIO == 2:
        t += (tl.load(positions + t) + 1) % 2
    state_slot = tl.load(state_slots + t, t < num_tokens, other=-1)
    if state_slot < 0:
        return
    if COMPRESS_RATIO == 1:
        pooled = tl.load(raw + t.to(tl.int64) * RAW_STRIDE + d)
    else:
        if t == tl.load(query_start_loc + tl.load(req_ids + t)):
            return
        rows = raw + (t.to(tl.int64) - 1 + tl.arange(0, 2)[:, None]) * RAW_STRIDE
        kv = tl.load(rows + d[None, :])
        score = tl.load(rows + 512 + d[None, :])
        pooled = tl.sum(kv * tl.softmax(score, 0), 0)
    row = _store_latent(pooled, t, norm_weight, latent, EPS)
    if INSERT_CACHE:
        _insert_latent(
            row,
            t,
            tl.load(positions + t),
            cos_sin,
            cache,
            cache_slots,
            num_cache_tokens,
            COS_STRIDE,
            CACHE_STRIDE,
            CACHE_BLOCK,
            COMPRESS_RATIO,
            MXFP8_RECORD,
            FOOTER_SCALES,
            SANITIZE_CACHE_NANS,
        )


def save_ring_rows(
    rows: torch.Tensor, slot_mapping: torch.Tensor, state_cache: torch.Tensor
) -> None:
    """Store FP32 [kv, score] rows to their ring slots, skipping slot -1."""
    assert rows.dtype == torch.float32 and rows.shape[1] == 1024
    assert rows.stride(1) == 1 and state_cache.stride(2) == 1
    assert slot_mapping.numel() == rows.shape[0]
    if rows.shape[0] == 0:
        return
    _save_ring_rows_kernel[(rows.shape[0],)](
        rows,
        slot_mapping,
        state_cache,
        ROW_STRIDE=rows.stride(0),
        STATE_STRIDE=state_cache.stride(0),
        STATE_ROW_STRIDE=state_cache.stride(1),
        STATE_BLOCK=state_cache.shape[1],
        num_warps=4,
    )


@triton.jit
def _save_ring_rows_kernel(
    rows,
    slot_mapping,
    state,
    ROW_STRIDE: tl.constexpr,
    STATE_STRIDE: tl.constexpr,
    STATE_ROW_STRIDE: tl.constexpr,
    STATE_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    slot = tl.load(slot_mapping + pid)
    if slot < 0:
        return
    d = tl.arange(0, 1024)
    dst = (
        state
        + (slot // STATE_BLOCK).to(tl.int64) * STATE_STRIDE
        + (slot % STATE_BLOCK) * STATE_ROW_STRIDE
    )
    tl.store(dst + d, tl.load(rows + pid.to(tl.int64) * ROW_STRIDE + d))


@triton.jit
def _store_latent(pooled, t, norm_weight, latent, EPS: tl.constexpr):
    d = tl.arange(0, 512)
    weight = tl.load(norm_weight + d).to(tl.float32)
    variance = tl.sum(pooled * pooled, 0) / 512
    normed = pooled * tl.rsqrt(variance + EPS) * weight
    row = normed.to(tl.bfloat16)
    tl.store(latent + t.to(tl.int64) * 512 + d, row)
    return row


@triton.jit
def _insert_latent(
    row,
    t,
    position,
    cos_sin,
    cache,
    cache_slots,
    num_cache_tokens,
    COS_STRIDE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    MXFP8_RECORD: tl.constexpr,
    FOOTER_SCALES: tl.constexpr,
    SANITIZE_CACHE_NANS: tl.constexpr,
):
    slot = tl.load(cache_slots + t, t < num_cache_tokens, other=-1)
    if (slot >= 0) & ((position + 1) % COMPRESS_RATIO == 0):
        if MXFP8_RECORD:
            _store_v41_mxfp8_record(
                row.to(tl.float32),
                position,
                slot,
                cos_sin,
                cache,
                COS_STRIDE,
                CACHE_STRIDE,
                CACHE_BLOCK,
                COMPRESS_RATIO,
                SANITIZE_CACHE_NANS,
                FOOTER_SCALES,
            )
        else:
            _store_v4_record(
                row.to(tl.float32),
                position,
                slot,
                cos_sin,
                cache,
                COS_STRIDE,
                CACHE_STRIDE,
                CACHE_BLOCK,
                COMPRESS_RATIO,
                SANITIZE_CACHE_NANS,
            )


# Value bytes per packed row width. The 584-byte V4 main KV row and the FP8 and
# MXFP4 indexer K rows keep their scales after the values of the whole page; the
# 528-byte and 288-byte V4.1 rows default to inline per-token scales, or use
# page-footer scales when `footer_scales=True` (512 / 256 value bytes).
_PIPELINE_CACHE_VALUE_BYTES = {584: 576, 528: 528, 288: 288, 132: 128, 68: 64}
_PIPELINE_CACHE_FOOTER_VALUE_BYTES = {584: 576, 528: 512, 288: 256, 132: 128, 68: 64}


def copy_pipeline_cache_rows(
    cache: torch.Tensor,
    rows: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    compress_ratio: int,
    *,
    scatter: bool,
    footer_scales: bool = False,
) -> None:
    assert cache.dtype == rows.dtype == torch.uint8
    assert cache.ndim == 3 and cache.stride(-1) == 1
    assert rows.shape == (positions.numel(), cache.shape[-1])
    assert rows.is_contiguous() and positions.is_contiguous()
    assert slot_mapping.is_contiguous() and slot_mapping.numel() <= rows.shape[0]
    assert compress_ratio in (1, 2)
    value_table = (
        _PIPELINE_CACHE_FOOTER_VALUE_BYTES
        if footer_scales
        else _PIPELINE_CACHE_VALUE_BYTES
    )
    value_bytes = value_table.get(cache.shape[-1])
    assert value_bytes is not None, f"unsupported paged cache row {cache.shape[-1]} B"
    if rows.shape[0] == 0:
        return
    _copy_pipeline_cache_rows[(rows.shape[0],)](
        cache,
        rows,
        positions,
        slot_mapping,
        slot_mapping.numel(),
        CACHE_STRIDE=cache.stride(0),
        CACHE_BLOCK=cache.shape[1],
        ROW_BYTES=cache.shape[-1],
        VALUE_BYTES=value_bytes,
        COMPRESS_RATIO=compress_ratio,
        SCATTER=scatter,
        BLOCK=triton.next_power_of_2(cache.shape[-1]),
        num_warps=4,
        launch_pdl=False,
    )


@triton.jit(do_not_specialize=["num_slots"])
def _copy_pipeline_cache_rows(
    cache,
    rows,
    positions,
    slots,
    num_slots,
    CACHE_STRIDE: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    VALUE_BYTES: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    SCATTER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    slot = tl.load(slots + token, mask=token < num_slots, other=-1)
    position = tl.load(positions + token)
    valid = (slot >= 0) & ((position + 1) % COMPRESS_RATIO == 0)
    byte = tl.arange(0, BLOCK)
    row = slot % CACHE_BLOCK
    # For split layouts, each page stores all values before all scales.
    offset = tl.where(
        byte < VALUE_BYTES,
        row * VALUE_BYTES + byte,
        CACHE_BLOCK * VALUE_BYTES
        + row * (ROW_BYTES - VALUE_BYTES)
        + byte
        - VALUE_BYTES,
    )
    cache_ptr = cache + (slot // CACHE_BLOCK).to(tl.int64) * CACHE_STRIDE + offset
    row_ptr = rows + token.to(tl.int64) * ROW_BYTES + byte
    if SCATTER:
        value = tl.load(row_ptr, mask=byte < ROW_BYTES, other=0)
        tl.store(cache_ptr, value, mask=valid & (byte < ROW_BYTES))
    else:
        value = tl.load(cache_ptr, mask=valid & (byte < ROW_BYTES), other=0)
        tl.store(row_ptr, value, mask=byte < ROW_BYTES)


def rope_quant_insert(
    latent: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    compress_ratio: int,
    fp8_scale: torch.Tensor | None = None,
    footer_scales: bool = False,
) -> None:
    """Apply GPT-J RoPE and publish a latent to the compressed KV cache.

    The BF16 latent supplies both NoPE quantization and RoPE input. It is read
    only for valid slots at group boundaries. The cache dtype selects the
    layout: `uint8` is a paged FlashMLA layout, whose record the per-token
    byte width names -- 584 B for V4 (576 value bytes and eight segregated
    UE8M0 scale bytes, including one zero padding scale), 528 B for V4.1
    (512 MXFP8 value bytes covering the RoPE dims too, then 16 UE8M0 scales of
    32 dims each), or 288 B for V4.1 NVFP4 (256 bytes of e2m1 pairs then 32
    e4m3 scales of 16 dims each), which only the compressed cache uses. By
    default the two V4.1 records keep each token's scales right after its own
    values (inline); with `footer_scales=True` they store all value rows of a
    page before all scale rows of that page (FlashInfer Cake SM120 footer ABI).
    `bfloat16` and `float8_e4m3fn` are the plain [448 NoPE | 64 RoPE] rows
    read by FlashInfer, the latter scaled by the per-tensor `fp8_scale`.
    """
    assert compress_ratio in (1, 2)
    assert latent.shape[1] == 512 and latent.dtype == torch.bfloat16
    assert latent.is_contiguous()
    num_tokens = slot_mapping.numel()
    assert num_tokens <= min(latent.shape[0], positions.numel())
    if num_tokens == 0:
        return
    launch_kwargs = {"launch_pdl": False} if current_platform.is_cuda() else {}
    if kv_cache.dtype == torch.uint8:
        row_bytes = kv_cache.shape[-1]
        kernel = {
            584: _rope_quant_insert_kernel,
            528: _rope_quant_insert_mxfp8_kernel,
            288: _rope_quant_insert_nvfp4_kernel,
        }.get(row_bytes)
        assert kernel is not None, f"unsupported paged KV record width {row_bytes}"
        footer_kwargs = {"FOOTER_SCALES": footer_scales} if row_bytes != 584 else {}
        kernel[(num_tokens,)](
            latent,
            positions,
            cos_sin_cache,
            kv_cache,
            slot_mapping,
            COS_STRIDE=cos_sin_cache.stride(0),
            CACHE_STRIDE=kv_cache.stride(0),
            CACHE_BLOCK=kv_cache.shape[1],
            COMPRESS_RATIO=compress_ratio,
            SANITIZE_CACHE_NANS=_ON_GFX950,
            **footer_kwargs,
            num_warps=4,
            **launch_kwargs,
        )
        return

    assert kv_cache.dtype in (torch.bfloat16, torch.float8_e4m3fn)
    assert kv_cache.shape[-1] == 512 and kv_cache.stride(-1) == 1
    store_fp8 = kv_cache.dtype == torch.float8_e4m3fn
    if store_fp8:
        assert fp8_scale is not None and fp8_scale.numel() == 1
        assert fp8_scale.dtype == torch.float32
    _rope_plain_insert_kernel[(num_tokens,)](
        latent,
        positions,
        cos_sin_cache,
        kv_cache,
        slot_mapping,
        fp8_scale if store_fp8 else None,
        COS_STRIDE=cos_sin_cache.stride(0),
        CACHE_STRIDE=kv_cache.stride(0),
        ROW_STRIDE=kv_cache.stride(1),
        CACHE_BLOCK=kv_cache.shape[1],
        COMPRESS_RATIO=compress_ratio,
        STORE_FP8=store_fp8,
        num_warps=4,
        **launch_kwargs,
    )


@triton.jit
def _rope_quant_insert_kernel(
    latent,
    positions,
    cos_sin,
    cache,
    cache_slots,
    COS_STRIDE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    SANITIZE_CACHE_NANS: tl.constexpr,
):
    t = tl.program_id(0)
    slot = tl.load(cache_slots + t)
    if slot < 0:
        return
    position = tl.load(positions + t)
    if (position + 1) % COMPRESS_RATIO != 0:
        return
    d = tl.arange(0, 512)
    normed = tl.load(latent + t.to(tl.int64) * 512 + d).to(tl.float32)
    _store_v4_record(
        normed,
        position,
        slot,
        cos_sin,
        cache,
        COS_STRIDE,
        CACHE_STRIDE,
        CACHE_BLOCK,
        COMPRESS_RATIO,
        SANITIZE_CACHE_NANS,
    )


@triton.jit
def _store_v4_record(
    normed,
    position,
    slot,
    cos_sin,
    cache,
    COS_STRIDE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    SANITIZE_CACHE_NANS: tl.constexpr,
):
    d = tl.arange(0, 512)
    page = cache + (slot // CACHE_BLOCK).to(tl.int64) * CACHE_STRIDE
    values = page + (slot % CACHE_BLOCK) * 576
    scales = page + CACHE_BLOCK * 576 + (slot % CACHE_BLOCK) * 8

    quant = tl.reshape(normed, (8, 64))
    amax = tl.maximum(tl.max(tl.abs(quant), 1), 1e-4)
    exponent = tl.ceil(tl.log2(amax * (1.0 / 448.0)))
    scaled = quant * tl.reshape(tl.exp2(-exponent), (8, 1))
    fp8 = tl.clamp(scaled, -448.0, 448.0).to(tl.float8e4nv)
    packed = tl.reshape(fp8.to(tl.uint8, bitcast=True), (512,))
    tl.store(values + d, packed, d < 448)
    s = tl.arange(0, 8)
    max_encoded: tl.constexpr = 254.0 if SANITIZE_CACHE_NANS else 255.0
    encoded = tl.minimum(tl.maximum(exponent + 127.0, 0.0), max_encoded)
    tl.store(scales + s, encoded.to(tl.uint8), s < 7)
    tl.store(scales + 7, tl.full((), 0, tl.uint8))

    even, odd = tl.split(tl.reshape(normed, (256, 2)))
    pair = tl.arange(0, 256) - 224
    cs = cos_sin + (position // COMPRESS_RATIO * COMPRESS_RATIO) * COS_STRIDE
    c = tl.load(cs + tl.maximum(pair, 0), pair >= 0, other=1.0).to(tl.float32)
    s = tl.load(cs + 32 + tl.maximum(pair, 0), pair >= 0, other=0.0).to(tl.float32)
    rotated = tl.interleave(even * c - odd * s, odd * c + even * s)
    if SANITIZE_CACHE_NANS:
        rotated = tl.where(rotated == rotated, rotated, 0.0)
    rope_dst = (values + 448).to(tl.pointer_type(tl.bfloat16))
    tl.store(rope_dst + d - 448, rotated.to(tl.bfloat16), d >= 448)


@triton.jit
def _rope_quant_insert_mxfp8_kernel(
    latent,
    positions,
    cos_sin,
    cache,
    cache_slots,
    COS_STRIDE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    SANITIZE_CACHE_NANS: tl.constexpr,
    FOOTER_SCALES: tl.constexpr = False,
):
    t = tl.program_id(0)
    slot = tl.load(cache_slots + t)
    if slot < 0:
        return
    position = tl.load(positions + t)
    if (position + 1) % COMPRESS_RATIO != 0:
        return
    d = tl.arange(0, 512)
    normed = tl.load(latent + t.to(tl.int64) * 512 + d).to(tl.float32)
    _store_v41_mxfp8_record(
        normed,
        position,
        slot,
        cos_sin,
        cache,
        COS_STRIDE,
        CACHE_STRIDE,
        CACHE_BLOCK,
        COMPRESS_RATIO,
        SANITIZE_CACHE_NANS,
        FOOTER_SCALES,
    )


@triton.jit
def _store_v41_mxfp8_record(
    normed,
    position,
    slot,
    cos_sin,
    cache,
    COS_STRIDE,
    CACHE_STRIDE,
    CACHE_BLOCK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    SANITIZE_CACHE_NANS: tl.constexpr,
    FOOTER_SCALES: tl.constexpr = False,
):
    """V4.1 record: RoPE first, then MXFP8-quantize all 512 dims.

    The RoPE dims are quantized here too, so unlike the V4 record the rotation
    has to happen before the scales are picked. With `FOOTER_SCALES=True`, each
    page stores `CACHE_BLOCK * 512` data bytes followed by `CACHE_BLOCK * 16`
    UE8M0 scale bytes (FlashInfer Cake SM120 footer ABI).
    """
    d = tl.arange(0, 512)
    # NoPE pairs load (cos, sin) = (1, 0), so the rotation is the identity there.
    even, odd = tl.split(tl.reshape(normed, (256, 2)))
    pair = tl.arange(0, 256) - 224
    cs = cos_sin + (position // COMPRESS_RATIO * COMPRESS_RATIO) * COS_STRIDE
    c = tl.load(cs + tl.maximum(pair, 0), pair >= 0, other=1.0).to(tl.float32)
    s = tl.load(cs + 32 + tl.maximum(pair, 0), pair >= 0, other=0.0).to(tl.float32)
    rotated = tl.interleave(even * c - odd * s, odd * c + even * s)
    if SANITIZE_CACHE_NANS:
        rotated = tl.where(rotated == rotated, rotated, 0.0)

    page = cache + (slot // CACHE_BLOCK).to(tl.int64) * CACHE_STRIDE
    pos_in_block = slot % CACHE_BLOCK
    if FOOTER_SCALES:
        values = page + pos_in_block * 512
        scales = page + CACHE_BLOCK * 512 + pos_in_block * 16
    else:
        values = page + pos_in_block * 528
        scales = values + 512

    quant = tl.reshape(rotated, (16, 32))
    amax = tl.maximum(tl.max(tl.abs(quant), 1), 1e-4)
    exponent = tl.ceil(tl.log2(amax * (1.0 / 448.0)))
    scaled = quant * tl.reshape(tl.exp2(-exponent), (16, 1))
    fp8 = tl.clamp(scaled, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(values + d, tl.reshape(fp8.to(tl.uint8, bitcast=True), (512,)))

    max_encoded: tl.constexpr = 254.0 if SANITIZE_CACHE_NANS else 255.0
    encoded = tl.minimum(tl.maximum(exponent + 127.0, 0.0), max_encoded)
    tl.store(scales + tl.arange(0, 16), encoded.to(tl.uint8))


@triton.jit
def _rope_quant_insert_nvfp4_kernel(
    latent,
    positions,
    cos_sin,
    cache,
    cache_slots,
    COS_STRIDE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    SANITIZE_CACHE_NANS: tl.constexpr,
    FOOTER_SCALES: tl.constexpr = False,
):
    """V4.1 NVFP4 record: RoPE, then e2m1 with one e4m3 scale per 16 dims.

    The scale is `amax / 6` (6 is e2m1's largest magnitude) clamped to the
    e4m3 range, with no per-tensor scale on top. With `FOOTER_SCALES=True`,
    each page stores `CACHE_BLOCK * 256` data bytes followed by
    `CACHE_BLOCK * 32` scale bytes (FlashInfer Cake SM120 footer ABI).
    """
    t = tl.program_id(0)
    slot = tl.load(cache_slots + t)
    if slot < 0:
        return
    position = tl.load(positions + t)
    if (position + 1) % COMPRESS_RATIO != 0:
        return
    d = tl.arange(0, 512)
    normed = tl.load(latent + t.to(tl.int64) * 512 + d).to(tl.float32)

    # NoPE pairs load (cos, sin) = (1, 0), so the rotation is the identity there.
    even, odd = tl.split(tl.reshape(normed, (256, 2)))
    pair = tl.arange(0, 256) - 224
    cs = cos_sin + (position // COMPRESS_RATIO * COMPRESS_RATIO) * COS_STRIDE
    c = tl.load(cs + tl.maximum(pair, 0), pair >= 0, other=1.0).to(tl.float32)
    s = tl.load(cs + 32 + tl.maximum(pair, 0), pair >= 0, other=0.0).to(tl.float32)
    rotated = tl.interleave(even * c - odd * s, odd * c + even * s)
    if SANITIZE_CACHE_NANS:
        rotated = tl.where(rotated == rotated, rotated, 0.0)

    tiles = tl.reshape(rotated, (32, 16))
    amax = tl.max(tl.abs(tiles), 1)
    # 2**-9 is the smallest normal e4m3 magnitude; 448 the largest.
    scale = tl.clamp(amax * (1.0 / 6.0), 0.001953125, 448.0).to(tl.float8e4nv)
    # Round-to-nearest division: Triton's default div.full misplaces values
    # that land exactly on an e2m1 tie.
    scaled = tl.math.div_rn(tiles, tl.reshape(scale.to(tl.float32), (32, 1)))
    lo, hi = tl.split(tl.reshape(tl.reshape(scaled, (512,)), (256, 2)))

    page = cache + (slot // CACHE_BLOCK).to(tl.int64) * CACHE_STRIDE
    pos_in_block = slot % CACHE_BLOCK
    if FOOTER_SCALES:
        values = page + pos_in_block * 256
        scales = page + CACHE_BLOCK * 256 + pos_in_block * 32
    else:
        values = page + pos_in_block * 288
        scales = values + 256
    tl.store(values + tl.arange(0, 256), _fp32x2_to_fp4x2(lo, hi))
    tl.store(scales + tl.arange(0, 32), scale.to(tl.uint8, bitcast=True))


def fused_qrope_kv_mxfp8_footer_insert(
    q: torch.Tensor,
    kv: torch.Tensor,
    swa_kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_head_padded: int,
) -> torch.Tensor:
    """Fused Q GPT-J RoPE + zero-pad and KV RoPE + MXFP8 footer-scale insert.

    Single Triton launch mirroring `fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert`
    (with `apply_q_norm=False`, `apply_q_rope=True`, `is_q_interleaved=False`,
    `kv_mxfp8=True`) while writing 528-byte V4.1 MXFP8 KV pages in the
    page-footer layout required by FlashInfer's SM120 Cake decode kernel:
    `[block_size * 512 B E4M3 data | block_size * 16 B UE8M0 scales]`.
    """
    assert q.ndim == 3 and q.shape[2] == 512 and q.dtype == torch.bfloat16
    assert kv.ndim == 2 and kv.shape[1] == 512 and kv.dtype == torch.bfloat16
    assert q.shape[0] == kv.shape[0] == positions.shape[0]
    assert swa_kv_cache.ndim == 3 and swa_kv_cache.dtype == torch.uint8
    assert swa_kv_cache.shape[2] == 528 and swa_kv_cache.stride(2) == 1
    assert swa_kv_cache.stride(1) == 528
    assert q_head_padded >= q.shape[1]
    assert slot_mapping.ndim == 1 and slot_mapping.numel() <= q.shape[0]

    q = q.contiguous()
    kv = kv.contiguous()
    positions = positions.contiguous()
    slot_mapping = slot_mapping.contiguous()
    num_tokens_full, num_heads_q, _ = q.shape
    num_tokens_insert = slot_mapping.numel()

    from vllm import envs

    if int(getattr(envs, "VLLM_D16_FAST_QROPE_FOOTER", 0)) > 0:
        _d16_launch_kwargs = (
            {"launch_pdl": False} if current_platform.is_cuda() else {}
        )
        return _d16_fused_qrope_kv_mxfp8_footer_insert(
            q,
            kv,
            swa_kv_cache,
            slot_mapping,
            positions,
            cos_sin_cache,
            q_head_padded,
            _d16_launch_kwargs,
        )
    q_out = q.new_empty((num_tokens_full, q_head_padded, 512))
    if num_tokens_full == 0:
        return q_out

    launch_kwargs = {"launch_pdl": False} if current_platform.is_cuda() else {}
    _fused_qrope_kv_mxfp8_footer_insert_kernel[(num_tokens_full, q_head_padded + 1)](
        q,
        q_out,
        kv,
        swa_kv_cache,
        slot_mapping,
        positions,
        cos_sin_cache,
        num_tokens_full,
        num_tokens_insert,
        cos_sin_cache.stride(0),
        swa_kv_cache.stride(0),
        NUM_HEADS_Q=num_heads_q,
        NUM_HEADS_Q_PADDED=q_head_padded,
        CACHE_BLOCK=swa_kv_cache.shape[1],
        SANITIZE_CACHE_NANS=_ON_GFX950,
        num_warps=4,
        **launch_kwargs,
    )
    return q_out


@triton.jit(
    do_not_specialize=[
        "num_tokens_full",
        "num_tokens_insert",
        "cos_stride",
        "cache_stride",
    ]
)
def _fused_qrope_kv_mxfp8_footer_insert_kernel(
    q_in,
    q_out,
    kv_in,
    cache,
    slot_mapping,
    positions,
    cos_sin,
    num_tokens_full,
    num_tokens_insert,
    cos_stride,
    cache_stride,
    NUM_HEADS_Q: tl.constexpr,
    NUM_HEADS_Q_PADDED: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    SANITIZE_CACHE_NANS: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    slot_idx = tl.program_id(1).to(tl.int64)
    if token_idx >= num_tokens_full:
        return
    d = tl.arange(0, 512)

    if slot_idx == NUM_HEADS_Q_PADDED:
        if token_idx >= num_tokens_insert:
            return
        slot = tl.load(slot_mapping + token_idx)
        if slot < 0:
            return
        position = tl.load(positions + token_idx)
        normed = tl.load(kv_in + token_idx * 512 + d).to(tl.float32)
        _store_v41_mxfp8_record(
            normed,
            position,
            slot,
            cos_sin,
            cache,
            cos_stride,
            cache_stride,
            CACHE_BLOCK,
            1,  # COMPRESS_RATIO
            SANITIZE_CACHE_NANS,
            True,  # FOOTER_SCALES
        )
        return

    out_ptr = q_out + (token_idx * NUM_HEADS_Q_PADDED + slot_idx) * 512 + d
    if slot_idx >= NUM_HEADS_Q:
        tl.store(out_ptr, tl.zeros([512], dtype=tl.bfloat16))
        return

    q_row = tl.load(q_in + (token_idx * NUM_HEADS_Q + slot_idx) * 512 + d).to(
        tl.float32
    )
    position = tl.load(positions + token_idx)
    even, odd = tl.split(tl.reshape(q_row, (256, 2)))
    pair = tl.arange(0, 256) - 224
    cs = cos_sin + position * cos_stride
    c = tl.load(cs + tl.maximum(pair, 0), pair >= 0, other=1.0).to(tl.float32)
    s = tl.load(cs + 32 + tl.maximum(pair, 0), pair >= 0, other=0.0).to(tl.float32)
    rot_even = tl.where(pair >= 0, even * c - odd * s, even)
    rot_odd = tl.where(pair >= 0, odd * c + even * s, odd)
    rotated = tl.interleave(rot_even, rot_odd).to(tl.bfloat16)
    tl.store(out_ptr, rotated)


@triton.jit
def _rope_plain_insert_kernel(
    latent,
    positions,
    cos_sin,
    cache,
    cache_slots,
    fp8_scale,
    COS_STRIDE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    STORE_FP8: tl.constexpr,
):
    t = tl.program_id(0)
    slot = tl.load(cache_slots + t)
    if slot < 0:
        return
    position = tl.load(positions + t)
    if (position + 1) % COMPRESS_RATIO != 0:
        return
    d = tl.arange(0, 512)
    normed = tl.load(latent + t.to(tl.int64) * 512 + d).to(tl.float32)

    # NoPE pairs load (cos, sin) = (1, 0), so the rotation is the identity there.
    even, odd = tl.split(tl.reshape(normed, (256, 2)))
    pair = tl.arange(0, 256) - 224
    cs = cos_sin + (position // COMPRESS_RATIO * COMPRESS_RATIO) * COS_STRIDE
    c = tl.load(cs + tl.maximum(pair, 0), pair >= 0, other=1.0).to(tl.float32)
    s = tl.load(cs + 32 + tl.maximum(pair, 0), pair >= 0, other=0.0).to(tl.float32)
    row = tl.interleave(even * c - odd * s, odd * c + even * s).to(tl.bfloat16)

    dst = (
        cache
        + (slot // CACHE_BLOCK).to(tl.int64) * CACHE_STRIDE
        + (slot % CACHE_BLOCK) * ROW_STRIDE
    )
    if STORE_FP8:
        scaled = row.to(tl.float32) * (1.0 / tl.load(fp8_scale))
        tl.store(dst + d, tl.clamp(scaled, -448.0, 448.0).to(tl.float8e4nv))
    else:
        tl.store(dst + d, row)


# ---------------------------------------------------------------------------
# D16 Target 2: Fast Vectorized Q-RoPE + Exact IEEE-754 MXFP8 KV Footer Insert
# ---------------------------------------------------------------------------


@triton.jit
def _d16_mxfp8_quantize_blocks_ieee(
    quant,
    SANITIZE_CACHE_NANS: tl.constexpr,
):
    """Exact bit-identical UE8M0 MXFP8 block quantization (zero SFU lg2/ex2).

    Replaces `tl.ceil(tl.log2(amax * (1/448)))` and `tl.exp2(-exponent)` with
    exact IEEE-754 float32 exponent extraction `((bits + 0x007FFFFF) >> 23)`
    and exact power-of-two reciprocal `0x7F000000 - (enc << 23)`.
    """
    amax = tl.maximum(tl.max(tl.abs(quant), 1), 1e-4)
    v_bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    max_enc: tl.constexpr = 254 if SANITIZE_CACHE_NANS else 255
    enc_i32 = tl.minimum(tl.maximum((v_bits + 0x007FFFFF) >> 23, 0), max_enc)
    # Clamp reciprocal >= 2^-126 (0x00800000) so adversarial Inf never hits 0.0*Inf=NaN.
    inv_scale = tl.maximum(0x7F000000 - (enc_i32 << 23), 0x00800000).to(
        tl.float32, bitcast=True
    )
    scaled = quant * inv_scale[:, None]
    fp8 = tl.clamp(scaled, -448.0, 448.0).to(tl.float8e4nv)
    return fp8, enc_i32.to(tl.uint8)


@triton.jit
def _d16_store_v41_mxfp8_footer_fast_cs(
    kv_in,
    token_idx,
    slot,
    c,
    s,
    cache,
    cache_stride,
    CACHE_BLOCK: tl.constexpr,
    SANITIZE_CACHE_NANS: tl.constexpr,
):
    """Fast V4.1 MXFP8 footer-scale KV insert reusing preloaded `c, s` [32].

    Avoids 256-element masked cos/sin loads and 224 useless NoPE rotations:
    quantizes all 448 NoPE dims directly and rotates ONLY the 64 RoPE tail dims.
    """
    d_all = tl.arange(0, 512)
    kv_row_ptr = kv_in + token_idx * 512
    kv_all = tl.load(kv_row_ptr + d_all).to(tl.float32)
    if SANITIZE_CACHE_NANS:
        kv_all = tl.where(kv_all == kv_all, kv_all, 0.0)

    page = cache + (slot // CACHE_BLOCK).to(tl.int64) * cache_stride
    pos_in_block = slot % CACHE_BLOCK
    values = page + pos_in_block * 512
    scales = page + CACHE_BLOCK * 512 + pos_in_block * 16

    # 1. Quantize and write the 14 untouched NoPE blocks (dims 0..447).
    fp8_all, enc_all = _d16_mxfp8_quantize_blocks_ieee(
        tl.reshape(kv_all, (16, 32)), SANITIZE_CACHE_NANS
    )
    tl.store(
        values + d_all,
        tl.reshape(fp8_all.to(tl.uint8, bitcast=True), (512,)),
        mask=d_all < 448,
    )
    s_idx = tl.arange(0, 16)
    tl.store(scales + s_idx, enc_all, mask=s_idx < 14)

    # 2. Rotate & quantize ONLY the 2 RoPE tail blocks (dims 448..511; L1 hit).
    d_rope = tl.arange(0, 64)
    kv_tail = tl.load(kv_row_ptr + 448 + d_rope).to(tl.float32)
    even, odd = tl.split(tl.reshape(kv_tail, (32, 2)))
    rot_tail = tl.interleave(even * c - odd * s, odd * c + even * s)
    if SANITIZE_CACHE_NANS:
        rot_tail = tl.where(rot_tail == rot_tail, rot_tail, 0.0)
    fp8_tail, enc_tail = _d16_mxfp8_quantize_blocks_ieee(
        tl.reshape(rot_tail, (2, 32)), SANITIZE_CACHE_NANS
    )
    tl.store(
        values + 448 + d_rope,
        tl.reshape(fp8_tail.to(tl.uint8, bitcast=True), (64,)),
    )
    tl.store(scales + 14 + tl.arange(0, 2), enc_tail)


@triton.jit(
    do_not_specialize=[
        "num_tokens_full",
        "num_tokens_insert",
        "cos_stride",
        "cache_stride",
    ]
)
def _d16_fused_qrope64_inplace_kv_1cta_kernel(
    q_io,
    kv_in,
    cache,
    slot_mapping,
    positions,
    cos_sin,
    num_tokens_full,
    num_tokens_insert,
    cos_stride,
    cache_stride,
    NUM_HEADS_Q: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    SANITIZE_CACHE_NANS: tl.constexpr,
    HEADS_STEP: tl.constexpr,
    EVICT_Q_FIRST: tl.constexpr,
):
    """Large-M (Prefill) 1-CTA-per-token fused Q-RoPE64 + KV MXFP8 footer insert.

    Cuts grid 9x (`100,359 -> 11,151` at M=11151), loads `position` + `cos/sin`
    ONCE per token and reuses them across all 64 Q heads AND KV tail, and issues
    128-bit coalesced 2D `(HEADS_STEP, 64)` loads/stores with 100% warp activity.
    """
    token_idx = tl.program_id(0).to(tl.int64)
    if token_idx >= num_tokens_full:
        return

    position = tl.load(positions + token_idx)
    pair = tl.arange(0, 32)
    cs = cos_sin + position * cos_stride
    c = tl.load(cs + pair).to(tl.float32)
    s = tl.load(cs + 32 + pair).to(tl.float32)

    d_rope = 448 + tl.arange(0, 64)
    q_tok_base = q_io + token_idx * NUM_HEADS_Q * 512
    num_h_steps: tl.constexpr = (NUM_HEADS_Q + HEADS_STEP - 1) // HEADS_STEP
    for h_step in tl.static_range(num_h_steps):
        h_base = h_step * HEADS_STEP
        h_offs = h_base + tl.arange(0, HEADS_STEP)
        h_mask = h_offs[:, None] < NUM_HEADS_Q
        ptrs = q_tok_base + h_offs[:, None].to(tl.int64) * 512 + d_rope[None, :]
        if EVICT_Q_FIRST:
            q_tail = tl.load(
                ptrs, mask=h_mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
        else:
            q_tail = tl.load(ptrs, mask=h_mask, other=0.0).to(tl.float32)
        even_flat, odd_flat = tl.split(tl.reshape(q_tail, (HEADS_STEP * 32, 2)))
        even = tl.reshape(even_flat, (HEADS_STEP, 32))
        odd = tl.reshape(odd_flat, (HEADS_STEP, 32))
        rot_even = tl.reshape(even * c[None, :] - odd * s[None, :], (HEADS_STEP * 32,))
        rot_odd = tl.reshape(odd * c[None, :] + even * s[None, :], (HEADS_STEP * 32,))
        rotated = tl.reshape(
            tl.interleave(rot_even, rot_odd), (HEADS_STEP, 64)
        ).to(tl.bfloat16)
        if EVICT_Q_FIRST:
            tl.store(ptrs, rotated, mask=h_mask, eviction_policy="evict_first")
        else:
            tl.store(ptrs, rotated, mask=h_mask)

    if token_idx < num_tokens_insert:
        slot = tl.load(slot_mapping + token_idx)
        if slot >= 0:
            _d16_store_v41_mxfp8_footer_fast_cs(
                kv_in,
                token_idx,
                slot,
                c,
                s,
                cache,
                cache_stride,
                CACHE_BLOCK,
                SANITIZE_CACHE_NANS,
            )


@triton.jit(
    do_not_specialize=[
        "num_tokens_full",
        "num_tokens_insert",
        "cos_stride",
        "cache_stride",
    ]
)
def _d16_fused_qrope64_inplace_kv_vec2d_kernel(
    q_io,
    kv_in,
    cache,
    slot_mapping,
    positions,
    cos_sin,
    num_tokens_full,
    num_tokens_insert,
    cos_stride,
    cache_stride,
    NUM_HEADS_Q: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    SANITIZE_CACHE_NANS: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
    EVICT_Q_FIRST: tl.constexpr,
):
    """Small/Medium-M (Decode) 2D vectorized split-head in-place Q-RoPE64 + KV."""
    token_idx = tl.program_id(0).to(tl.int64)
    blk_idx = tl.program_id(1).to(tl.int64)
    if token_idx >= num_tokens_full:
        return
    num_h_blks = (NUM_HEADS_Q + HEADS_PER_CTA - 1) // HEADS_PER_CTA

    if blk_idx == num_h_blks:
        if token_idx >= num_tokens_insert:
            return
        slot = tl.load(slot_mapping + token_idx)
        if slot < 0:
            return
        position = tl.load(positions + token_idx)
        pair = tl.arange(0, 32)
        cs = cos_sin + position * cos_stride
        c = tl.load(cs + pair).to(tl.float32)
        s = tl.load(cs + 32 + pair).to(tl.float32)
        _d16_store_v41_mxfp8_footer_fast_cs(
            kv_in,
            token_idx,
            slot,
            c,
            s,
            cache,
            cache_stride,
            CACHE_BLOCK,
            SANITIZE_CACHE_NANS,
        )
        return

    position = tl.load(positions + token_idx)
    pair = tl.arange(0, 32)
    cs = cos_sin + position * cos_stride
    c = tl.load(cs + pair).to(tl.float32)
    s = tl.load(cs + 32 + pair).to(tl.float32)

    h_offs = blk_idx * HEADS_PER_CTA + tl.arange(0, HEADS_PER_CTA)
    h_mask = h_offs[:, None] < NUM_HEADS_Q
    d_rope = 448 + tl.arange(0, 64)
    ptrs = q_io + (token_idx * NUM_HEADS_Q + h_offs[:, None]) * 512 + d_rope[None, :]
    if EVICT_Q_FIRST:
        q_tail = tl.load(
            ptrs, mask=h_mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
    else:
        q_tail = tl.load(ptrs, mask=h_mask, other=0.0).to(tl.float32)
    even_flat, odd_flat = tl.split(tl.reshape(q_tail, (HEADS_PER_CTA * 32, 2)))
    even = tl.reshape(even_flat, (HEADS_PER_CTA, 32))
    odd = tl.reshape(odd_flat, (HEADS_PER_CTA, 32))
    rot_even = tl.reshape(even * c[None, :] - odd * s[None, :], (HEADS_PER_CTA * 32,))
    rot_odd = tl.reshape(odd * c[None, :] + even * s[None, :], (HEADS_PER_CTA * 32,))
    rotated = tl.reshape(
        tl.interleave(rot_even, rot_odd), (HEADS_PER_CTA, 64)
    ).to(tl.bfloat16)
    if EVICT_Q_FIRST:
        tl.store(ptrs, rotated, mask=h_mask, eviction_policy="evict_first")
    else:
        tl.store(ptrs, rotated, mask=h_mask)


@triton.jit(
    do_not_specialize=[
        "num_tokens_full",
        "num_tokens_insert",
        "cos_stride",
        "cache_stride",
    ]
)
def _d16_fused_qrope_padded_kv_vec2d_kernel(
    q_in,
    q_out,
    kv_in,
    cache,
    slot_mapping,
    positions,
    cos_sin,
    num_tokens_full,
    num_tokens_insert,
    cos_stride,
    cache_stride,
    NUM_HEADS_Q: tl.constexpr,
    NUM_HEADS_Q_PADDED: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    SANITIZE_CACHE_NANS: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
):
    """Padded out-of-place Q-RoPE + zero-pad + fast KV MXFP8 footer insert.

    Copies dims 0..447 as raw BF16 (zero FP32 cast/split/interleave/where) and
    rotates ONLY the 64 tail dims while sharing one cos/sin load across heads.
    """
    token_idx = tl.program_id(0).to(tl.int64)
    blk_idx = tl.program_id(1).to(tl.int64)
    if token_idx >= num_tokens_full:
        return
    num_h_blks = (NUM_HEADS_Q_PADDED + HEADS_PER_CTA - 1) // HEADS_PER_CTA

    if blk_idx == num_h_blks:
        if token_idx >= num_tokens_insert:
            return
        slot = tl.load(slot_mapping + token_idx)
        if slot < 0:
            return
        position = tl.load(positions + token_idx)
        pair = tl.arange(0, 32)
        cs = cos_sin + position * cos_stride
        c = tl.load(cs + pair).to(tl.float32)
        s = tl.load(cs + 32 + pair).to(tl.float32)
        _d16_store_v41_mxfp8_footer_fast_cs(
            kv_in,
            token_idx,
            slot,
            c,
            s,
            cache,
            cache_stride,
            CACHE_BLOCK,
            SANITIZE_CACHE_NANS,
        )
        return

    h_base = blk_idx * HEADS_PER_CTA
    d_all = tl.arange(0, 512)
    if h_base >= NUM_HEADS_Q:
        zeros = tl.zeros([512], dtype=tl.bfloat16)
        for hi in tl.static_range(HEADS_PER_CTA):
            h = h_base + hi
            if h < NUM_HEADS_Q_PADDED:
                tl.store(
                    q_out + (token_idx * NUM_HEADS_Q_PADDED + h) * 512 + d_all, zeros
                )
        return

    position = tl.load(positions + token_idx)
    pair = tl.arange(0, 32)
    cs = cos_sin + position * cos_stride
    c = tl.load(cs + pair).to(tl.float32)
    s = tl.load(cs + 32 + pair).to(tl.float32)

    # Raw BF16 copy for NoPE dims 0..447 + exact 1D 64-dim tail RoPE (zero
    # FP32 cast on NoPE, exact stock FMA order on RoPE tail -> 100% bit-exact).
    d_rope = 448 + tl.arange(0, 64)
    for hi in tl.static_range(HEADS_PER_CTA):
        h = h_base + hi
        if h < NUM_HEADS_Q:
            in_base = q_in + (token_idx * NUM_HEADS_Q + h) * 512
            out_base = q_out + (token_idx * NUM_HEADS_Q_PADDED + h) * 512
            nope = tl.load(in_base + d_all, mask=d_all < 448, other=0.0)
            tl.store(out_base + d_all, nope, mask=d_all < 448)
            q_tail = tl.load(in_base + d_rope).to(tl.float32)
            even, odd = tl.split(tl.reshape(q_tail, (32, 2)))
            rotated = tl.interleave(
                even * c - odd * s, odd * c + even * s
            ).to(tl.bfloat16)
            tl.store(out_base + d_rope, rotated)
        elif h < NUM_HEADS_Q_PADDED:
            tl.store(
                q_out + (token_idx * NUM_HEADS_Q_PADDED + h) * 512 + d_all,
                tl.zeros([512], dtype=tl.bfloat16),
            )


def _d16_fused_qrope_kv_mxfp8_footer_insert(
    q: torch.Tensor,
    kv: torch.Tensor,
    swa_kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_head_padded: int,
    launch_kwargs: Mapping[str, object],
    *,
    force_mode: str | None = None,
    heads_per_cta: int | None = None,
    evict_q_first: bool | None = None,
) -> torch.Tensor:
    """D16 fast vectorized dispatcher for `fused_qrope_kv_mxfp8_footer_insert`."""
    num_tokens_full, num_heads_q, _ = q.shape
    num_tokens_insert = slot_mapping.numel()
    if evict_q_first is None:
        from vllm import envs

        evict_q_first = bool(getattr(envs, "VLLM_D16_QROPE_PREFILL_EVICT", False))

    if q_head_padded == num_heads_q:
        if num_tokens_full == 0:
            return q
        use_1cta = (
            force_mode == "1cta"
            if force_mode is not None
            else (num_tokens_full >= 1024 and num_heads_q >= 16)
        )
        if use_1cta:
            h_step = heads_per_cta or (16 if num_heads_q >= 16 else 8)
            _d16_fused_qrope64_inplace_kv_1cta_kernel[(num_tokens_full,)](
                q,
                kv,
                swa_kv_cache,
                slot_mapping,
                positions,
                cos_sin_cache,
                num_tokens_full,
                num_tokens_insert,
                cos_sin_cache.stride(0),
                swa_kv_cache.stride(0),
                NUM_HEADS_Q=num_heads_q,
                CACHE_BLOCK=swa_kv_cache.shape[1],
                SANITIZE_CACHE_NANS=_ON_GFX950,
                HEADS_STEP=h_step,
                EVICT_Q_FIRST=bool(evict_q_first),
                num_warps=4,
                **launch_kwargs,
            )
            return q

        if heads_per_cta is not None:
            h_cta = heads_per_cta
        elif num_tokens_full >= 64 and num_heads_q >= 16:
            h_cta = 16
        elif num_heads_q >= 8:
            h_cta = 8
        elif num_heads_q >= 4:
            h_cta = 4
        else:
            h_cta = 1
        n_warps = 4 if h_cta >= 16 else (2 if h_cta == 8 else 1)
        num_h_blks = (num_heads_q + h_cta - 1) // h_cta
        _d16_fused_qrope64_inplace_kv_vec2d_kernel[(num_tokens_full, num_h_blks + 1)](
            q,
            kv,
            swa_kv_cache,
            slot_mapping,
            positions,
            cos_sin_cache,
            num_tokens_full,
            num_tokens_insert,
            cos_sin_cache.stride(0),
            swa_kv_cache.stride(0),
            NUM_HEADS_Q=num_heads_q,
            CACHE_BLOCK=swa_kv_cache.shape[1],
            SANITIZE_CACHE_NANS=_ON_GFX950,
            HEADS_PER_CTA=h_cta,
            EVICT_Q_FIRST=bool(evict_q_first) and num_tokens_full >= 1024,
            num_warps=n_warps,
            **launch_kwargs,
        )
        return q

    q_out = q.new_empty((num_tokens_full, q_head_padded, 512))
    if num_tokens_full == 0:
        return q_out

    # Use HEADS_PER_CTA=2 (num_warps=4): saturates SM120 on M=288 (9,504 CTAs)
    # matching cold stock OOP (1.00x) while cutting warm CG latency ~1.49x.
    h_cta = heads_per_cta or (2 if q_head_padded >= 2 else 1)
    num_h_blks = (q_head_padded + h_cta - 1) // h_cta
    _d16_fused_qrope_padded_kv_vec2d_kernel[(num_tokens_full, num_h_blks + 1)](
        q,
        q_out,
        kv,
        swa_kv_cache,
        slot_mapping,
        positions,
        cos_sin_cache,
        num_tokens_full,
        num_tokens_insert,
        cos_sin_cache.stride(0),
        swa_kv_cache.stride(0),
        NUM_HEADS_Q=num_heads_q,
        NUM_HEADS_Q_PADDED=q_head_padded,
        CACHE_BLOCK=swa_kv_cache.shape[1],
        SANITIZE_CACHE_NANS=_ON_GFX950,
        HEADS_PER_CTA=h_cta,
        num_warps=4,
        **launch_kwargs,
    )
    return q_out


@triton.jit(
    do_not_specialize=[
        "num_tokens_insert",
        "cos_stride",
        "cache_stride",
    ]
)
def _d19_kv_mxfp8_footer_insert_only_kernel(
    kv_in,
    cache,
    slot_mapping,
    positions,
    cos_sin,
    num_tokens_insert,
    cos_stride,
    cache_stride,
    CACHE_BLOCK: tl.constexpr,
    SANITIZE_CACHE_NANS: tl.constexpr,
):
    """KV-only RoPE64 + MXFP8 footer-scale cache insert when Q was pre-rotated
    inside `wq_b` (`VLLM_D19_PREFILL_WQB_OPT=rope` or `l2_stripe`).

    Zero Q reads or writes: eliminates 182.7 MB/layer of DRAM Q-RoPE traffic
    while preserving 100% bit-exact KV quantization via
    `_d16_store_v41_mxfp8_footer_fast_cs`.
    """
    token_idx = tl.program_id(0).to(tl.int64)
    if token_idx >= num_tokens_insert:
        return
    slot = tl.load(slot_mapping + token_idx)
    if slot < 0:
        return
    position = tl.load(positions + token_idx)
    pair = tl.arange(0, 32)
    cs = cos_sin + position * cos_stride
    c = tl.load(cs + pair).to(tl.float32)
    s = tl.load(cs + 32 + pair).to(tl.float32)
    _d16_store_v41_mxfp8_footer_fast_cs(
        kv_in,
        token_idx,
        slot,
        c,
        s,
        cache,
        cache_stride,
        CACHE_BLOCK,
        SANITIZE_CACHE_NANS,
    )


def d19_kv_mxfp8_footer_insert_only(
    kv: torch.Tensor,
    swa_kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
) -> None:
    """Insert KV with RoPE64 + MXFP8 footer scales without touching Q."""
    assert kv.ndim == 2 and kv.shape[1] == 512 and kv.dtype == torch.bfloat16
    assert swa_kv_cache.ndim == 3 and swa_kv_cache.dtype == torch.uint8
    assert swa_kv_cache.shape[2] == 528 and swa_kv_cache.stride(2) == 1
    assert swa_kv_cache.stride(1) == 528
    assert slot_mapping.ndim == 1 and slot_mapping.numel() <= kv.shape[0]
    num_tokens_insert = int(slot_mapping.numel())
    if num_tokens_insert == 0:
        return
    kv = kv.contiguous()
    positions = positions.contiguous()
    slot_mapping = slot_mapping.contiguous()
    launch_kwargs = {"launch_pdl": False} if current_platform.is_cuda() else {}
    _d19_kv_mxfp8_footer_insert_only_kernel[(num_tokens_insert,)](
        kv,
        swa_kv_cache,
        slot_mapping,
        positions,
        cos_sin_cache,
        num_tokens_insert,
        cos_sin_cache.stride(0),
        swa_kv_cache.stride(0),
        CACHE_BLOCK=swa_kv_cache.shape[1],
        SANITIZE_CACHE_NANS=_ON_GFX950,
        num_warps=2,
        **launch_kwargs,
    )


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "cos_stride",
    ]
)
def _d19_qrope64_inplace_only_kernel(
    q_io,
    positions,
    cos_sin,
    num_tokens,
    cos_stride,
    NUM_HEADS_Q: tl.constexpr,
    HEADS_STEP: tl.constexpr,
    EVICT_Q_FIRST: tl.constexpr,
):
    """In-place GPT-J Q-RoPE64 on an L2-hot `[S, NUM_HEADS_Q, 512]` stripe."""
    token_idx = tl.program_id(0).to(tl.int64)
    if token_idx >= num_tokens:
        return
    position = tl.load(positions + token_idx)
    pair = tl.arange(0, 32)
    cs = cos_sin + position * cos_stride
    c = tl.load(cs + pair).to(tl.float32)
    s = tl.load(cs + 32 + pair).to(tl.float32)
    d_rope = 448 + tl.arange(0, 64)
    q_tok_base = q_io + token_idx * NUM_HEADS_Q * 512
    num_h_steps: tl.constexpr = (NUM_HEADS_Q + HEADS_STEP - 1) // HEADS_STEP
    for h_step in tl.static_range(num_h_steps):
        h_base = h_step * HEADS_STEP
        h_offs = h_base + tl.arange(0, HEADS_STEP)
        h_mask = h_offs[:, None] < NUM_HEADS_Q
        ptrs = q_tok_base + h_offs[:, None].to(tl.int64) * 512 + d_rope[None, :]
        if EVICT_Q_FIRST:
            q_tail = tl.load(
                ptrs, mask=h_mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
        else:
            q_tail = tl.load(ptrs, mask=h_mask, other=0.0).to(tl.float32)
        even_flat, odd_flat = tl.split(tl.reshape(q_tail, (HEADS_STEP * 32, 2)))
        even = tl.reshape(even_flat, (HEADS_STEP, 32))
        odd = tl.reshape(odd_flat, (HEADS_STEP, 32))
        rot_even = tl.reshape(even * c[None, :] - odd * s[None, :], (HEADS_STEP * 32,))
        rot_odd = tl.reshape(odd * c[None, :] + even * s[None, :], (HEADS_STEP * 32,))
        rotated = tl.reshape(
            tl.interleave(rot_even, rot_odd), (HEADS_STEP, 64)
        ).to(tl.bfloat16)
        if EVICT_Q_FIRST:
            tl.store(ptrs, rotated, mask=h_mask, eviction_policy="evict_first")
        else:
            tl.store(ptrs, rotated, mask=h_mask)


def d19_qrope64_inplace_only(
    q: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    evict_q_first: bool = True,
) -> torch.Tensor:
    """In-place GPT-J Q-RoPE64 on `[S, H, 512]` without touching KV cache."""
    assert q.ndim == 3 and q.shape[2] == 512 and q.dtype == torch.bfloat16
    assert positions.ndim == 1 and positions.shape[0] == q.shape[0]
    num_tokens, num_heads_q, _ = map(int, q.shape)
    if num_tokens == 0:
        return q
    q = q.contiguous()
    positions = positions.contiguous()
    h_step = 16 if num_heads_q >= 16 else 8
    launch_kwargs = {"launch_pdl": False} if current_platform.is_cuda() else {}
    _d19_qrope64_inplace_only_kernel[(num_tokens,)](
        q,
        positions,
        cos_sin_cache,
        num_tokens,
        cos_sin_cache.stride(0),
        NUM_HEADS_Q=num_heads_q,
        HEADS_STEP=h_step,
        EVICT_Q_FIRST=bool(evict_q_first),
        num_warps=4,
        **launch_kwargs,
    )
    return q
