# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4 FlashInfer sparse MLA backend."""

import importlib
import sys
from collections.abc import Hashable, Iterable, Mapping
from typing import TYPE_CHECKING, Any, ClassVar, cast

import torch

import vllm.envs as envs
from vllm.config import CUDAGraphMode, VllmConfig, get_current_vllm_config_or_none
from vllm.config.cache import CacheDType
from vllm.forward_context import (
    get_forward_context,
    in_cudagraph_capture_warmup,
    in_piecewise_cudagraph_capture_warmup,
    is_forward_context_available,
)
from vllm.logger import init_logger
from vllm.models.deepseek_v4.nvidia.flashinfer_sparse import (
    _require_flashinfer_dsv4_workspace_bytes,
    get_flashinfer_dsv4_workspace,
    packed_block_span,
    pad_to_supported_q_heads,
    required_sm120_sparse_topk,
    sm120_splitk_workspace_bytes,
)
from vllm.models.deepseek_v4.nvidia.ops.o_proj import compute_fp8_einsum_recipe
from vllm.models.deepseek_v41.attention import DeepseekV4Attention
from vllm.models.deepseek_v41.common.ops import (
    build_flashinfer_mixed_sparse_indices,
    compute_global_topk_indices_and_lens,
)
from vllm.models.deepseek_v41.nvidia.ops.o_proj import (
    _can_consume_b12x_grouped_mxfp8_wo_a,
    _can_consume_b12x_single_mxfp8_wo_a,
    _can_fuse_b12x_wo_a_to_wo_b,
    _is_b12x_mxfp8_rows,
    dsv41_o_proj,
    register_dsv41_o_proj_warmup,
)
from vllm.models.deepseek_v41.sparse_mla import (
    DeepseekV4FlashMLAMetadata,
    DeepseekV4SparseMLABackend,
    DeepseekV4SparseMLAMetadataBuilder,
    DeepseekV41SparseSWAMetadataBuilder,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.triton_utils import tl, triton
from vllm.utils.b12x import get_b12x_wo_mxfp8
from vllm.utils.flashinfer import flashinfer_trtllm_batch_decode_sparse_mla_dsv4
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    CommonAttentionMetadata,
    MultipleOf,
    max_decode_query_len,
)
from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWABackend
from vllm.v1.attention.backends.mla.sparse_utils import (
    align_blocks_to_rows,
    block_stride_rows,
    sm120_decode_row_chunks,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec, MLAAttentionSpec
from vllm.v1.worker.ubatching import dbo_token_rows

if TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

logger = init_logger(__name__)

# VLLM_CAKE_FUSED_MXFP8: env-gated SM120 dual-cache CAKE fused inv-RoPE + MXFP8 prefill helpers.
_DEVICE_FACTS: dict[int, tuple[int, bool]] = {}
_CAKE_FUSED_FNS: tuple[Any, Any, Any, Any] | None = None
_CAKE_FUSED_RESOLVED = False
_CAKE_MOD_NAME = "flashinfer.mla._sparse_mla_sm120.cake_dsv41_mixed"
_CAKE_PLAN_SPLITS_CACHE: dict[tuple[Any, ...], tuple[int, Any]] = {}
_CAKE_PLAN_SPLITS_CACHE_MAX = 512


def _cake_fused_mxfp8_enabled() -> bool:
    return envs.VLLM_CAKE_FUSED_MXFP8


def _cake_fused_mxfp8_decode_enabled() -> bool:
    # VLLM_CAKE_FUSED_MXFP8_DECODE: defaults ON whenever VLLM_CAKE_FUSED_MXFP8=1 unless
    # explicitly disabled via VLLM_CAKE_FUSED_MXFP8_DECODE=0.
    return _cake_fused_mxfp8_enabled() and envs.VLLM_CAKE_FUSED_MXFP8_DECODE


def _cake_fused_mxfp8_min_tokens() -> int:
    """Minimum token count to allow single-split CAKE fused inv-RoPE + MXFP8
    even when `plan_splits` recommends `splits > 1` (opt-in; 0 disables)."""
    return max(0, envs.VLLM_CAKE_FUSED_MXFP8_MIN_TOKENS)


def _cake_fused_mxfp8_mixed_enabled() -> bool:
    """Opt-in support for mixed decode+prefill and PIECEWISE Boundary Decoder
    steps on CAKE fused inv-RoPE + MXFP8."""
    return _cake_fused_mxfp8_decode_enabled() and envs.VLLM_CAKE_FUSED_MXFP8_MIXED


def _cake_fused_mxfp8_fast_tail_enabled() -> bool:
    """Opt-in single-launch vectorized Triton tail zero+scale-127 fill and
    zero-redundant-wipe PIECEWISE allocation for CAKE fused MXFP8Rows."""
    return _cake_fused_mxfp8_enabled() and envs.VLLM_CAKE_FUSED_MXFP8_FAST_TAIL


def _import_cake_dsv41_mixed() -> Any | None:
    cake_mod = sys.modules.get(_CAKE_MOD_NAME)
    if cake_mod is None:
        try:
            cake_mod = importlib.import_module(_CAKE_MOD_NAME)
        except ImportError:
            return None
    return cake_mod


def _cake_fused_mxfp8_split_merge_enabled() -> bool:
    """True when FlashInfer's split-K + fused inv-RoPE/MXFP8 merge path is
    active (`FLASHINFER_CAKE_FUSED_SPLIT_MERGE`) and allowed by vLLM
    (`VLLM_CAKE_FUSED_MXFP8_SPLIT_MERGE`, default ON).

    Falls back to False on older FlashInfer builds without the split-merge export.
    """
    if not envs.VLLM_CAKE_FUSED_MXFP8_SPLIT_MERGE:
        return False
    cake_mod = _import_cake_dsv41_mixed()
    if cake_mod is None:
        return False
    fn = getattr(
        cake_mod,
        "cake_sparse_mla_sm120_dsv41_mixed_fused_mxfp8_split_merge_enabled",
        None,
    )
    if callable(fn):
        return bool(fn())
    return False


def _cake_fused_mxfp8_h8_enabled() -> bool:
    """True when opt-in SM120 H=8 (Pure-TP8) CAKE fused inv-RoPE + MXFP8 is
    enabled (`VLLM_CAKE_FUSED_MXFP8_H8=1`, default OFF) and supported by the
    installed FlashInfer build."""
    if not envs.VLLM_CAKE_FUSED_MXFP8_H8:
        return False
    cake_mod = _import_cake_dsv41_mixed()
    if cake_mod is None:
        return False
    fn = getattr(
        cake_mod,
        "cake_sparse_mla_sm120_dsv41_mixed_fused_mxfp8_supported_heads",
        None,
    )
    if callable(fn):
        return 8 in fn()
    return False


def _cake_fused_mxfp8_plan_fused_splits_fn() -> Any | None:
    cake_mod = _import_cake_dsv41_mixed()
    if cake_mod is None:
        return None
    fn = getattr(
        cake_mod,
        "cake_sparse_mla_sm120_dsv41_mixed_plan_fused_mxfp8_splits",
        None,
    )
    return fn if callable(fn) else None


def _cake_fused_mxfp8_plan_cache_tag() -> tuple[str | None, bool | None]:
    cake_mod = _import_cake_dsv41_mixed()
    if cake_mod is None:
        return None, None
    mode_fn = getattr(cake_mod, "_cake_fused_split_merge_mode", None)
    long_fn = getattr(cake_mod, "_cake_fused_long_topk_enabled", None)
    mode = str(mode_fn()) if callable(mode_fn) else None
    long_topk = bool(long_fn()) if callable(long_fn) else None
    return mode, long_topk


def _plan_fused_splits_cached(
    plan_fused_splits_fn: Any,
    *,
    num_tokens: int,
    topk: int,
    extra_topk: int,
    num_sms: int,
    unified_memory: bool,
    num_heads: int,
) -> tuple[int, Any]:
    mode_tag, long_tag = _cake_fused_mxfp8_plan_cache_tag()
    cache_key: tuple[Any, ...] | None = None
    if mode_tag is not None:
        cache_key = (
            id(plan_fused_splits_fn),
            mode_tag,
            long_tag,
            num_tokens,
            topk,
            extra_topk,
            num_sms,
            unified_memory,
            num_heads,
        )
        cached = _CAKE_PLAN_SPLITS_CACHE.get(cache_key)
        if cached is not None:
            return cached
    plan_kwargs: dict[str, Any] = {
        "num_tokens": num_tokens,
        "topk": topk,
        "extra_topk": extra_topk,
        "num_sms": num_sms,
        "unified_memory": unified_memory,
    }
    if num_heads != 64:
        plan_kwargs["num_heads"] = num_heads
    result = plan_fused_splits_fn(**plan_kwargs)
    if cache_key is not None:
        if len(_CAKE_PLAN_SPLITS_CACHE) >= _CAKE_PLAN_SPLITS_CACHE_MAX:
            _CAKE_PLAN_SPLITS_CACHE.clear()
        _CAKE_PLAN_SPLITS_CACHE[cache_key] = result
    return result


def _carve_cake_fused_split_scratch(
    workspace: torch.Tensor,
    *,
    num_tokens: int,
    topk: int,
    extra_topk: int,
    device: torch.device,
    num_heads: int = 64,
    _split_merge_checked: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Carve capture-safe `(mid_out, mid_lse)` split-K scratch views from the
    pre-allocated static FlashInfer workspace when fused split-merge plans
    `splits > 1`, avoiding dynamic allocations during CUDA Graph capture."""
    if num_tokens <= 0 or (
        not _split_merge_checked and not _cake_fused_mxfp8_split_merge_enabled()
    ):
        return None, None
    plan_fused_splits_fn = _cake_fused_mxfp8_plan_fused_splits_fn()
    if plan_fused_splits_fn is None:
        return None, None
    num_sms, unified_memory = _get_device_facts(device)
    splits, _ = _plan_fused_splits_cached(
        plan_fused_splits_fn,
        num_tokens=num_tokens,
        topk=topk,
        extra_topk=extra_topk,
        num_sms=num_sms,
        unified_memory=unified_memory,
        num_heads=num_heads,
    )
    if splits <= 1:
        return None, None
    mid_out_bytes = num_tokens * num_heads * splits * 512 * 2
    mid_lse_off = (mid_out_bytes + 15) & ~15
    mid_lse_bytes = num_tokens * num_heads * splits * 4
    if (
        workspace.dtype != torch.uint8
        or workspace.ndim != 1
        or not workspace.is_contiguous()
        or workspace.device != device
        or (workspace.data_ptr() % 16) != 0
        or mid_lse_off + mid_lse_bytes > workspace.numel()
    ):
        return None, None
    mid_out = (
        workspace[:mid_out_bytes]
        .view(torch.bfloat16)
        .view(num_tokens, num_heads, splits, 512)
    )
    mid_lse = (
        workspace[mid_lse_off : mid_lse_off + mid_lse_bytes]
        .view(torch.float32)
        .view(num_tokens, num_heads, splits)
    )
    return mid_out, mid_lse


def _cake_fused_mxfp8_max_chunks() -> int:
    """Query FlashInfer `fused_mxfp8` chunk limit, falling back to 16 when
    running against an older FlashInfer build without long-topk / split-merge."""
    cake_mod = _import_cake_dsv41_mixed()
    if cake_mod is None:
        return 16
    fn = getattr(
        cake_mod,
        "cake_sparse_mla_sm120_dsv41_mixed_fused_mxfp8_max_chunks",
        None,
    )
    if callable(fn):
        return max(16, int(fn()))
    return 16


def _cake_fused_mxfp8_width_ok(
    swa_width: int, extra_width: int, max_chunks: int
) -> bool:
    """Validate `(swa_width, extra_width)` against CAKE fused MXFP8 limits.

    Legacy FlashInfer (`max_chunks == 16`) bounds `swa_width <= 128` and
    `extra_width <= 512`. Extended FlashInfer (`max_chunks > 16`, e.g. 128 under
    `FLASHINFER_CAKE_FUSED_LONG_TOPK=1` or `FLASHINFER_CAKE_FUSED_SPLIT_MERGE`)
    lifts those bounds up to
    `ceil(swa_width / 64) + ceil(extra_width / 64) <= max_chunks`.
    """
    if swa_width <= 0 or swa_width % 4 != 0 or extra_width <= 0 or extra_width % 4 != 0:
        return False
    if max_chunks <= 16 and (swa_width > 128 or extra_width > 512):
        return False
    chunks = ((swa_width + 63) // 64) + ((extra_width + 63) // 64)
    return 0 < chunks <= max_chunks


def _cake_fused_mxfp8_splits_ok(
    num_tokens: int,
    swa_width: int,
    extra_width: int,
    num_sms: int,
    unified_memory: bool,
    plan_splits_fn: Any,
    *,
    num_heads: int = 64,
    max_chunks: int | None = None,
    allow_small_for_min_tokens: bool = False,
    split_merge_enabled: bool | None = None,
) -> bool:
    """Check whether CAKE fused inv-RoPE + MXFP8 is eligible for `(num_tokens,
    swa_width, extra_width)` under kernel hardware limits (`<= max_chunks`),
    FlashInfer split-K fused merge (`FLASHINFER_CAKE_FUSED_SPLIT_MERGE`), and
    optional single-split `VLLM_CAKE_FUSED_MXFP8_MIN_TOKENS` override."""
    eff_max_chunks = (
        _cake_fused_mxfp8_max_chunks() if max_chunks is None else max_chunks
    )
    if not _cake_fused_mxfp8_width_ok(swa_width, extra_width, eff_max_chunks):
        return False
    eff_split_merge = (
        _cake_fused_mxfp8_split_merge_enabled()
        if split_merge_enabled is None
        else split_merge_enabled
    )
    if eff_split_merge:
        return True
    splits, _ = plan_splits_fn(
        num_tokens=num_tokens,
        num_heads=num_heads,
        topk=swa_width,
        extra_topk=extra_width,
        num_sms=num_sms,
        head_tiles=2 if num_heads == 64 else 1,
        unified_memory=unified_memory,
        ragged=True,
    )
    if splits == 1:
        return True
    if allow_small_for_min_tokens:
        return True
    min_tokens = _cake_fused_mxfp8_min_tokens()
    if min_tokens > 0:
        return num_tokens >= min_tokens
    return False


def _fill_swizzled_scale_tail_rows(
    scale_phys_u8: torch.Tensor, start_row: int, end_row: int
) -> None:
    """Set swizzled UE8M0 scales for arbitrary rows `[start_row, end_row)` to
    127 (1.0) without host-device syncs.

    `scale_phys_u8` has shape `(8, m_tiles, k_tiles, 32, 4, 4)` (uint8), where
    row `r` maps to `(m_tile=r >> 7, row4=(r >> 5) & 3, row32=r & 31)`.
    """
    if start_row >= end_row:
        return
    if start_row <= 0 and end_row >= scale_phys_u8.shape[1] * 128:
        scale_phys_u8.fill_(127)
        return
    cur = max(0, start_row)
    # 1. Partial 32-row sub-tile at start_row.
    if cur & 31:
        sub_end = min(end_row, (cur + 31) & ~31)
        scale_phys_u8[
            :,
            cur >> 7,
            :,
            (cur & 31) : (cur & 31) + (sub_end - cur),
            (cur >> 5) & 3,
            :,
        ].fill_(127)
        cur = sub_end
    # 2. Remaining full 32-row sub-tiles inside the starting 128-row tile.
    if cur < end_row and (cur & 127):
        tile_end = min(end_row, (cur + 127) & ~127)
        full_sub_end = tile_end & ~31
        if full_sub_end > cur:
            r4_start = (cur >> 5) & 3
            r4_end = r4_start + ((full_sub_end - cur) >> 5)
            scale_phys_u8[:, cur >> 7, :, :, r4_start:r4_end, :].fill_(127)
            cur = full_sub_end
        if cur < tile_end:
            scale_phys_u8[
                :, cur >> 7, :, 0 : (tile_end - cur), (cur >> 5) & 3, :
            ].fill_(127)
            cur = tile_end
    # 3. Full 128-row tiles.
    full_tile_end = end_row & ~127
    if full_tile_end > cur:
        scale_phys_u8[:, (cur >> 7) : (full_tile_end >> 7), :, :, :, :].fill_(127)
        cur = full_tile_end
    # 4. Full 32-row sub-tiles in the final 128-row tile.
    full_sub_end = end_row & ~31
    if full_sub_end > cur:
        r4_start = (cur >> 5) & 3
        r4_end = r4_start + ((full_sub_end - cur) >> 5)
        scale_phys_u8[:, cur >> 7, :, :, r4_start:r4_end, :].fill_(127)
        cur = full_sub_end
    # 5. Trailing partial 32-row sub-tile.
    if cur < end_row:
        scale_phys_u8[:, cur >> 7, :, 0 : (end_row - cur), (cur >> 5) & 3, :].fill_(127)


_FUSED_ZERO_TAIL_WARMED_DEVICES: set[int] = set()


@triton.jit(
    do_not_specialize=[
        "alloc_tokens",
        "m_tiles",
        "start_row",
        "tail_rows",
    ]
)
def _fused_zero_mxfp8_rows_tail_kernel(
    values_u32_ptr,
    scales_u32_ptr,
    alloc_tokens,
    m_tiles,
    start_row,
    tail_rows,
    ROW_WORDS: tl.constexpr,
    K_TILES: tl.constexpr,
):
    """Single-launch vectorized zero + scale-127 fill for MXFP8Rows tail rows.

    Replaces the unfused non-contiguous `values_base[:, start:end, :].zero_()`
    + 1..5x 6D `_fill_swizzled_scale_tail_rows` (`at::native::elementwise_kernel`)
    chain with one coalesced 128-bit store kernel (0-ULP bit-exact):
      - Grid: `(num_groups * tail_rows,)` (1 CTA per `(group, row)`).
      - `values_base`: contiguous `(G, alloc_tokens, 4096)` viewed as `int32`
        (`ROW_WORDS = 1024` words = 4096 B/row).
      - `scale_phys`: contiguous `(G, m_tiles, K_TILES=32, 32, 4, 4)` uint8
        viewed as `int32` `(G, m_tiles, 32, 32, 4)`; writes `0x7F7F7F7F`
        (four 127 = 1.0 UE8M0 bytes) across all 32 `k_tile` slots for `(g, r)`.
    """
    pid = tl.program_id(0).to(tl.int64)
    g = pid // tail_rows
    r = start_row + (pid - g * tail_rows)

    val_base = (g * alloc_tokens + r) * ROW_WORDS
    w_offs = tl.arange(0, ROW_WORDS)
    tl.store(
        values_u32_ptr + val_base + w_offs,
        tl.zeros((ROW_WORDS,), dtype=tl.int32),
    )

    m_tile = r >> 7
    r4 = (r >> 5) & 3
    r32 = r & 31
    kt = tl.arange(0, K_TILES).to(tl.int64)
    sf_base = (g * m_tiles + m_tile) * K_TILES
    sf_offs = ((sf_base + kt) * 32 + r32) * 4 + r4
    tl.store(
        scales_u32_ptr + sf_offs,
        tl.full((K_TILES,), 0x7F7F7F7F, dtype=tl.int32),
    )


def _warmup_fused_zero_mxfp8_rows_tail(device: torch.device) -> None:
    """Pre-compile `_fused_zero_mxfp8_rows_tail_kernel` outside CUDA Graph capture."""
    if device.type != "cuda" or torch.cuda.is_current_stream_capturing():
        return
    dev_idx = (
        int(device.index)
        if device.index is not None
        else int(torch.accelerator.current_device_index())
    )
    if dev_idx in _FUSED_ZERO_TAIL_WARMED_DEVICES:
        return
    warm_vals = torch.empty((1, 1, 4096), dtype=torch.float8_e4m3fn, device=device)
    warm_scales = torch.empty((1, 1, 32, 32, 4, 4), dtype=torch.uint8, device=device)
    _fused_zero_mxfp8_rows_tail_kernel[(1,)](
        warm_vals.view(torch.uint8).view(torch.int32),
        warm_scales.view(torch.int32),
        1,
        1,
        0,
        1,
        ROW_WORDS=1024,
        K_TILES=32,
        num_warps=4,
    )
    _FUSED_ZERO_TAIL_WARMED_DEVICES.add(dev_idx)


def _fused_zero_mxfp8_rows_tail(
    values_base: torch.Tensor,
    scale_phys_u8: torch.Tensor,
    start_row: int,
    end_row: int,
) -> bool:
    """Zero `values_base[:, start_row:end_row, :]` and set swizzled UE8M0 scales
    for rows `[start_row, end_row)` to 127 in one vectorized Triton launch.

    Returns `True` when executed via the fused kernel, or `False` if layout,
    device, or un-warmed capture state requires the stock fallback.
    """
    if values_base.ndim != 3 or scale_phys_u8.ndim != 6:
        return False
    num_groups, alloc_tokens, hidden = values_base.shape
    start = max(0, int(start_row))
    end = min(int(alloc_tokens), int(end_row))
    tail_rows = end - start
    if tail_rows <= 0 or num_groups <= 0:
        return True
    if (
        not values_base.is_cuda
        or not scale_phys_u8.is_cuda
        or values_base.device != scale_phys_u8.device
        or values_base.element_size() != 1
        or scale_phys_u8.dtype != torch.uint8
        or hidden != 4096
        or scale_phys_u8.shape[0] != num_groups
        or scale_phys_u8.shape[2:] != (32, 32, 4, 4)
        or not values_base.is_contiguous()
        or not scale_phys_u8.is_contiguous()
        or (values_base.data_ptr() & 3) != 0
        or (scale_phys_u8.data_ptr() & 3) != 0
    ):
        return False
    m_tiles = int(scale_phys_u8.shape[1])
    if (end - 1) >> 7 >= m_tiles:
        return False
    dev_idx = (
        int(values_base.device.index)
        if values_base.device.index is not None
        else int(torch.accelerator.current_device_index())
    )
    is_capturing = torch.cuda.is_current_stream_capturing()
    if is_capturing and dev_idx not in _FUSED_ZERO_TAIL_WARMED_DEVICES:
        return False
    _fused_zero_mxfp8_rows_tail_kernel[(num_groups * tail_rows,)](
        values_base.view(torch.uint8).view(torch.int32),
        scale_phys_u8.view(torch.int32),
        int(alloc_tokens),
        m_tiles,
        start,
        tail_rows,
        ROW_WORDS=1024,
        K_TILES=32,
        num_warps=4,
    )
    if not is_capturing:
        _FUSED_ZERO_TAIL_WARMED_DEVICES.add(dev_idx)
    return True


def _zero_mxfp8_rows_tail(
    mxfp8_rows: Any,
    start_row: int,
    end_row: int,
) -> None:
    """Zero MXFP8Rows padding/tail rows `[start_row, end_row)` and fill their
    swizzled UE8M0 scales with 127, using the fused Triton kernel when enabled."""
    if start_row >= end_row:
        return
    if _cake_fused_mxfp8_fast_tail_enabled():
        fp8_values_base = mxfp8_rows.values.permute(2, 0, 1)
        fp8_scale_phys = mxfp8_rows.scale_mma.permute(5, 2, 4, 0, 1, 3).view(
            torch.uint8
        )
        if _fused_zero_mxfp8_rows_tail(
            fp8_values_base, fp8_scale_phys, start_row, end_row
        ):
            return
    if start_row <= 0 and end_row >= int(mxfp8_rows.values.shape[0]):
        mxfp8_rows.values.zero_()
        mxfp8_rows.scale_mma.view(torch.uint8).fill_(127)
        return
    fp8_values_base = mxfp8_rows.values.permute(2, 0, 1)
    fp8_values_base[:, start_row:end_row, :].zero_()
    fp8_scale_phys = mxfp8_rows.scale_mma.permute(5, 2, 4, 0, 1, 3).view(torch.uint8)
    _fill_swizzled_scale_tail_rows(fp8_scale_phys, start_row, end_row)


def _get_device_facts(device: torch.device) -> tuple[int, bool]:
    idx = (
        int(device.index)
        if device.index is not None
        else int(torch.cuda.current_device())
    )
    facts = _DEVICE_FACTS.get(idx)
    if facts is None:
        props = torch.cuda.get_device_properties(idx)
        facts = (
            int(props.multi_processor_count),
            (int(props.major), int(props.minor)) == (12, 1),
        )
        _DEVICE_FACTS[idx] = facts
    return facts


def _get_cake_fused_fns() -> tuple[Any, Any, Any, Any] | None:
    global _CAKE_FUSED_FNS, _CAKE_FUSED_RESOLVED
    if not _CAKE_FUSED_RESOLVED:
        try:
            from flashinfer.mla._sparse_mla_sm120 import cake_dsv41_mixed

            fused_avail = getattr(
                cake_dsv41_mixed,
                "cake_sparse_mla_sm120_dsv41_mixed_fused_mxfp8_available",
                None,
            )
            fused_decode = getattr(
                cake_dsv41_mixed,
                "cake_sparse_mla_sm120_dsv41_mixed_decode_mxfp8_inv_rope",
                None,
            )
            plan_splits = getattr(
                cake_dsv41_mixed,
                "cake_sparse_mla_sm120_dsv41_mixed_plan_splits",
                None,
            )
            page_geom = getattr(cake_dsv41_mixed, "cache_page_geometry", None)
            if (
                fused_avail is not None
                and fused_decode is not None
                and plan_splits is not None
                and page_geom is not None
            ):
                _CAKE_FUSED_FNS = (
                    fused_avail,
                    fused_decode,
                    plan_splits,
                    page_geom,
                )
            else:
                _CAKE_FUSED_FNS = None
        except ImportError:
            _CAKE_FUSED_FNS = None
        _CAKE_FUSED_RESOLVED = True
    return _CAKE_FUSED_FNS


def _alloc_mxfp8_rows(
    num_tokens: int,
    device: torch.device,
    *,
    num_groups: int = 8,
    init_padding: bool = False,
) -> Any:
    """Allocate grouped MXFP8Rows without BF16 attn_out or unused scale_rows."""
    wo = get_b12x_wo_mxfp8()
    assert wo is not None
    # VLLM_MXFP8_CUBLAS_M16_ZEROPAD: pad large-M unaligned OPT14-B CAKE MXFP8Rows to 16-row boundary
    # so downstream wo_a runs aligned cuBLASLt launches instead of split tails.
    alloc_tokens = num_tokens
    if (
        (num_tokens % 16) != 0
        and not torch.compiler.is_compiling()
        and not torch.cuda.is_current_stream_capturing()
    ):
        from vllm.model_executor.kernels.linear.mxfp8.b12x import (
            _attach_m16_grouped_meta,
            _fill_swizzled_scale_pad_rows,
            _m16_zeropad_bmm_min_tokens,
            _m16_zeropad_enabled,
        )

        if num_tokens >= _m16_zeropad_bmm_min_tokens() and _m16_zeropad_enabled():
            alloc_tokens = (num_tokens + 15) & ~15
    m_tiles = (alloc_tokens + 127) // 128
    values_base = torch.empty(
        (num_groups, alloc_tokens, 4096), dtype=torch.float8_e4m3fn, device=device
    )
    scale_physical_base = torch.empty(
        (num_groups, m_tiles, 32, 32, 4, 4), dtype=torch.uint8, device=device
    )
    if init_padding:
        values_base.zero_()
        scale_physical_base.fill_(127)
    elif alloc_tokens > num_tokens:
        if not (
            _cake_fused_mxfp8_fast_tail_enabled()
            and _fused_zero_mxfp8_rows_tail(
                values_base, scale_physical_base, num_tokens, alloc_tokens
            )
        ):
            values_base[:, num_tokens:, :].zero_()
            _fill_swizzled_scale_pad_rows(
                scale_physical_base, num_tokens, alloc_tokens
            )
    values = values_base.as_strided(
        (alloc_tokens, 4096, num_groups), (4096, 1, alloc_tokens * 4096)
    )
    if alloc_tokens > num_tokens:
        _attach_m16_grouped_meta(values, num_tokens, scales_clean=True)
    scale_rows = scale_physical_base.new_empty((0,), dtype=torch.float8_e8m0fnu)
    scale_mma = scale_physical_base.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
    return wo.MXFP8Rows(values=values, scale_rows=scale_rows, scale_mma=scale_mma)


def _requested_sparse_mla_kernel(vllm_config: VllmConfig | None = None) -> str:
    if vllm_config is None:
        vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return "auto"
    return getattr(vllm_config.kernel_config, "flashinfer_sparse_mla_kernel", "auto")


def _mixed_cache_error() -> str | None:
    from vllm.utils.flashinfer import has_flashinfer_dsv41_inline_fp4_ca

    if not has_flashinfer_dsv41_inline_fp4_ca():
        return "SM120 nvfp4_ds_mla requires FlashInfer's fp8_dsv41_inline_fp4_ca format"
    return None


def _cake_mixed_cache_error() -> str | None:
    from vllm.utils.flashinfer import has_flashinfer_dsv41_cake_mixed

    if not has_flashinfer_dsv41_cake_mixed():
        return (
            "SM120 flashinfer_sparse_mla_kernel='cake' requires FlashInfer's "
            "Cake DSv4.1 mixed-cache decode family (fp8_dsv41_fp4_ca)"
        )
    return None


def _sm120_kv_format(
    inline: bool,
    compressed_dtype: str | None,
    *,
    footer_scales: bool = False,
) -> str:
    if not inline:
        return "fp8"
    if footer_scales:
        return "fp8_dsv41_fp4_ca" if compressed_dtype == "nvfp4_ds_mla" else "fp8_dsv41"
    return (
        "fp8_dsv41_inline_fp4_ca"
        if compressed_dtype == "nvfp4_ds_mla"
        else "fp8_dsv41_inline"
    )


class DeepseekV4FlashInferMLASparseBackend(DeepseekV4SparseMLABackend):
    """FlashInfer backend using the DSv4 sparse metadata/cache layout.

    Inherits the base and backend reuses its`DeepseekV4SparseMLAMetadataBuilder`
    """

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "fp8_ds_mla",
        "nvfp4_ds_mla",
    ]

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        # SM12x kernels only instantiate 64-token sparse-MLA blocks (128
        # trips the block_kv assert, #59203).
        if current_platform.is_device_capability_family(120):
            return [64]
        return [128]

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        if (
            isinstance(spec, MLAAttentionSpec)
            and spec.cache_dtype_str == "nvfp4_ds_mla"
        ):
            # The reader addresses whole records; a split manager block must
            # also start at a whole kernel page in the expanded block table.
            (kernel_tokens,) = cls.get_supported_kernel_block_sizes(spec)
            assert isinstance(kernel_tokens, int)
            rows = (
                spec.get_num_kernel_states(kernel_tokens)
                if spec.block_size > kernel_tokens
                else 1
            )
            return align_blocks_to_rows(spec, rows)
        return super().customize_spec(spec)

    @classmethod
    def supports_pcp(cls) -> bool:
        return current_platform.is_device_capability_family(120)

    @staticmethod
    def get_name() -> str:
        return "FLASHINFER_MLA_SPARSE_DSV41"

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [512]

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major in [10, 12]

    @classmethod
    def supports_combination(
        cls,
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype: CacheDType | None,
        block_size: int | None,
        use_mla: bool,
        has_sink: bool,
        use_sparse: bool,
        use_mm_prefix: bool,
        device_capability: DeviceCapability,
    ) -> str | None:
        if device_capability.major == 10:
            if kv_cache_dtype == "fp8_ds_mla":
                return (
                    "FLASHINFER_MLA_SPARSE_DSV4 SM10x uses the plain "
                    "per-tensor FP8 KV layout, not fp8_ds_mla"
                )
            if kv_cache_dtype not in (None, "auto", "bfloat16", "fp8", "fp8_e4m3"):
                return "kv_cache_dtype not supported"
            return None
        if device_capability.major == 12:
            want_cake = _requested_sparse_mla_kernel() == "cake"
            if kv_cache_dtype == "nvfp4_ds_mla":
                if error := (
                    _cake_mixed_cache_error() if want_cake else _mixed_cache_error()
                ):
                    return error
            elif kv_cache_dtype not in ("fp8", "fp8_e4m3", "fp8_ds_mla"):
                return "kv_cache_dtype not supported"
            elif want_cake:
                import vllm.envs as envs

                if envs.VLLM_DSV41_MXFP8_KV and (error := _cake_mixed_cache_error()):
                    return error
            from vllm.utils.flashinfer import has_flashinfer_sparse_mla_sm120

            if not has_flashinfer_sparse_mla_sm120():
                return (
                    "FLASHINFER_MLA_SPARSE_DSV4 SM120 requires FlashInfer's "
                    "sparse MLA decode API"
                )
            return None
        return "FLASHINFER_MLA_SPARSE_DSV4 requires SM10x or SM12x"

    @staticmethod
    def get_builder_cls() -> type["DeepseekV4FlashInferSparseMLAMetadataBuilder"]:
        return DeepseekV4FlashInferSparseMLAMetadataBuilder


class DeepseekV4FlashInferSparseMLAMetadataBuilder(DeepseekV4SparseMLAMetadataBuilder):
    """Varlen-decode-capable metadata builder for the FlashInfer sparse MLA backend."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH

    @classmethod
    def get_varlen_cudagraph_max_query_len(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec: KVCacheSpec,
    ) -> int | None:
        # Decode replays use device request boundaries; prefill metadata is
        # not graph-safe.
        return max_decode_query_len(vllm_config)


class DeepseekSparseSWAFlashInferMetadataBuilder(DeepseekV41SparseSWAMetadataBuilder):
    """SWA metadata for the FlashInfer sparse decode path (varlen decode)."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH

    @classmethod
    def get_varlen_cudagraph_max_query_len(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec: KVCacheSpec,
    ) -> int | None:
        # Decode replays use device request boundaries; prefill metadata is
        # not graph-safe.
        return max_decode_query_len(vllm_config)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Graphs retain these addresses while each build refreshes their contents.
        self._decode_topk_lens = torch.empty(
            self._max_tokens, dtype=torch.int32, device=self.device
        )
        self._decode_seq_lens = torch.empty_like(self._decode_topk_lens)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
        replay_start: torch.Tensor | None = None,
        cache_positions: torch.Tensor | None = None,
    ) -> "DeepseekSparseSWAMetadata":
        metadata = super().build(
            common_prefix_len,
            common_attn_metadata,
            fast_build,
            replay_start,
            cache_positions,
        )
        if not common_attn_metadata.causal and metadata.num_decode_tokens > 0:
            self._fill_noncausal_decode_lens(metadata)
        return metadata

    def update_draft_decode_metadata(
        self, metadata: "DeepseekSparseSWAMetadata"
    ) -> None:
        super().update_draft_decode_metadata(metadata)
        if metadata.flashinfer_decode_topk_lens is not None:
            self._fill_noncausal_decode_lens(metadata)

    def _fill_noncausal_decode_lens(
        self, metadata: "DeepseekSparseSWAMetadata"
    ) -> None:
        num_tokens = metadata.num_decode_tokens
        assert metadata.decode_swa_lens is not None
        assert metadata.seq_lens is not None
        assert metadata.token_to_req_indices is not None
        topk_lens = self._decode_topk_lens[:num_tokens]
        seq_lens = self._decode_seq_lens[:num_tokens]
        torch.clamp(metadata.decode_swa_lens, min=self.window_size, out=topk_lens)
        torch.index_select(
            metadata.seq_lens,
            0,
            metadata.token_to_req_indices[:num_tokens],
            out=seq_lens,
        )
        metadata.flashinfer_decode_topk_lens = topk_lens
        metadata.flashinfer_decode_seq_lens = seq_lens


class DeepseekSparseSWAFlashInferBackend(DeepseekSparseSWABackend):
    @classmethod
    def supports_pcp(cls) -> bool:
        return current_platform.is_device_capability_family(120)

    @staticmethod
    def get_builder_cls() -> type[DeepseekSparseSWAFlashInferMetadataBuilder]:
        return DeepseekSparseSWAFlashInferMetadataBuilder


class DeepseekV4FlashInferMLAAttention(DeepseekV4Attention):
    """FlashInfer TRTLLM-gen sparse MLA attention layer for SM100 DeepSeek V4."""

    backend_cls = DeepseekV4FlashInferMLASparseBackend
    swa_backend_cls = DeepseekSparseSWAFlashInferBackend
    use_fp8_ds_mla_layout: ClassVar[bool] = False

    @classmethod
    def get_padded_num_q_heads(cls, num_heads: int) -> int:
        return pad_to_supported_q_heads(num_heads)

    def _o_proj(self, attn_out: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        return dsv41_o_proj(self, attn_out, positions)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._einsum_recipe, self._tma_aligned_scales = compute_fp8_einsum_recipe(
            self._o_proj_block_size
        )
        register_dsv41_o_proj_warmup(self)
        # Per-tensor FP8 scale buffers + precomputed scalar BMM scales. Only the
        # per-tensor FP8 cache path consumes these; bf16 reads ``self.scale``.
        if self.kv_cache_torch_dtype != torch.float8_e4m3fn:
            return
        fp8_q_scale = 1.0
        fp8_kv_scale = 1.0
        self.register_buffer(
            "_flashinfer_fp8_q_scale",
            torch.tensor([fp8_q_scale], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_flashinfer_fp8_q_scale_inv",
            torch.tensor([1.0 / fp8_q_scale], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_flashinfer_fp8_kv_scale",
            torch.tensor([fp8_kv_scale], dtype=torch.float32),
            persistent=False,
        )
        # TRTLLM-gen takes scalar scale args on a distinct C++ path vs
        # one-element tensors, so these are Python floats.
        self._flashinfer_fp8_bmm1_scale = self.scale * fp8_q_scale * fp8_kv_scale
        self._flashinfer_fp8_bmm2_scale = fp8_kv_scale

    def forward_mqa(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        # The TRTLLM-gen kernel requires h_q in {64, 128}, so the output buffer
        # is allocated at the padded head count while q arrives at the local
        # head count; _forward pads q to match before the launcher.
        assert output.shape[0] == q.shape[0] and output.shape[-1] == q.shape[-1], (
            f"output buffer shape {output.shape} incompatible with q shape {q.shape}"
        )
        assert output.shape[1] >= q.shape[1], (
            f"output heads {output.shape[1]} must be >= q heads {q.shape[1]}"
        )
        # Per-tensor FP8 q produces a bf16 attention output.
        expected_output_dtype = (
            torch.bfloat16 if q.dtype == torch.float8_e4m3fn else q.dtype
        )
        assert output.dtype == expected_output_dtype, (
            f"output dtype {output.dtype} must match expected {expected_output_dtype} "
            f"for q dtype {q.dtype}"
        )

        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        if attn_metadata is None:
            # Warmup dummy run: FlashInfer reads the cache directly and lazily
            # allocates its workspace, so nothing to reserve here.
            output.zero_()
            return

        assert isinstance(attn_metadata, dict)
        # Compressed-cache metadata lives on the kv-source layer's prefix;
        # consumers share that cache and its block table.
        flashmla_metadata = cast(
            DeepseekV4FlashMLAMetadata | None,
            attn_metadata.get(self.compressed_cache_prefix)
            if self.compressed_cache_prefix is not None
            else None,
        )
        swa_metadata = cast(
            "DeepseekSparseSWAMetadata | None",
            attn_metadata.get(self.swa_cache_layer.prefix),
        )
        assert swa_metadata is not None

        swa_only = self.compress_ratio == 0
        # SWA-only layers have no compressed KV cache; consumers read the kv
        # source's cache.
        self_kv_cache = None if swa_only else self._compressed_kv_cache()
        swa_kv_cache = self.swa_cache_layer.kv_cache

        self._forward(
            q=q,
            kv_cache=self_kv_cache,
            swa_k_cache=swa_kv_cache,
            swa_metadata=swa_metadata,
            attn_metadata=flashmla_metadata,
            swa_only=swa_only,
            output=output,
        )

    def _build_sparse_index_metadata(
        self,
        kv_cache: torch.Tensor | None,
        swa_k_cache: torch.Tensor,
        swa_metadata: "DeepseekSparseSWAMetadata",
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_only: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build the combined sparse-index tensors for the mixed batch.

        Returns `(compressed_kv_cache, seq_lens, sparse_indices,
        sparse_topk_lens)`.
        """
        num_decodes = swa_metadata.num_decodes
        num_prefills = swa_metadata.num_prefills
        num_decode_tokens = swa_metadata.num_decode_tokens
        num_prefill_tokens = swa_metadata.num_prefill_tokens
        num_reqs = num_decodes + num_prefills
        num_tokens = num_decode_tokens + num_prefill_tokens

        assert swa_metadata.seq_lens is not None
        assert swa_metadata.query_start_loc is not None
        assert swa_metadata.token_to_req_indices is not None
        assert swa_metadata.decode_swa_indices is not None
        assert swa_metadata.block_table is not None
        assert swa_metadata.replay_start is not None

        decode_swa_indices = swa_metadata.decode_swa_indices.reshape(
            num_decode_tokens, swa_metadata.decode_swa_width
        )
        decode_compressed_topk_lens = None
        decode_compressed_indices_are_local = False
        decode_is_valid_token = None

        if swa_only:
            assert self.topk_indices_buffer is not None
            compressed_kv_cache = swa_k_cache
            decode_compressed_indices = None
            prefill_topk_indices = dbo_token_rows(self.topk_indices_buffer)[
                num_decode_tokens:num_tokens, :0
            ]
            compressed_block_table = None
            compressed_block_size = swa_metadata.block_size
            top_k = 0
        else:
            assert kv_cache is not None
            assert attn_metadata is not None
            assert self.topk_indices_buffer is not None
            assert swa_metadata.is_valid_token is not None
            compressed_kv_cache = kv_cache
            compressed_block_table = attn_metadata.block_table[:num_reqs]
            compressed_block_size = attn_metadata.block_size // self.compress_ratio

            # Local indices filled by the index-source layer's indexer.
            if num_prefill_tokens > 0:
                prefill_topk_indices = dbo_token_rows(self.topk_indices_buffer)[
                    num_decode_tokens:num_tokens
                ]
                top_k = prefill_topk_indices.shape[-1]
            else:
                prefill_topk_indices = dbo_token_rows(self.topk_indices_buffer)[:0, :0]
                top_k = 0

            decode_compressed_indices_are_local = True
            decode_is_valid_token = swa_metadata.is_valid_token[:num_decode_tokens]
            if num_decode_tokens > 0:
                decode_compressed_indices = dbo_token_rows(self.topk_indices_buffer)[
                    :num_decode_tokens
                ]
            else:
                # Keep the logical width aligned with the mixed-batch case so
                # pure-prefill steps reuse the same Triton specialization.
                decode_compressed_indices = prefill_topk_indices[:0]

        query_start_loc = swa_metadata.query_start_loc[: num_reqs + 1]
        seq_lens = swa_metadata.seq_lens[:num_reqs]
        assert seq_lens.dtype == torch.int32
        # SWA-only layers all build the same mixed sparse indices, so the first
        # one caches them for the step; indexer layers depend on their own topk
        # indices and stay uncached.
        cached_sparse = (
            swa_metadata.flashinfer_sparse_index_cache.get("swa_only")
            if swa_only
            else None
        )
        if cached_sparse is None:
            swa_block_span = packed_block_span(swa_k_cache)
            compressed_block_span = packed_block_span(compressed_kv_cache)
            sparse_indices, sparse_topk_lens = build_flashinfer_mixed_sparse_indices(
                decode_swa_indices,
                decode_compressed_indices,
                decode_compressed_topk_lens,
                prefill_topk_indices[:num_prefill_tokens],
                query_start_loc,
                seq_lens,
                swa_metadata.token_to_req_indices[:num_tokens],
                swa_metadata.block_table[:num_reqs],
                swa_metadata.block_size,
                compressed_block_table,
                compressed_block_size,
                self.window_size,
                self.compress_ratio,
                top_k,
                decode_compressed_indices_are_local=decode_compressed_indices_are_local,
                decode_is_valid_token=decode_is_valid_token,
                swa_block_span=swa_block_span,
                compressed_block_span=compressed_block_span,
                replay_start=swa_metadata.replay_start[:num_reqs],
            )
            if swa_only:
                swa_metadata.flashinfer_sparse_index_cache["swa_only"] = (
                    sparse_indices,
                    sparse_topk_lens,
                )
        else:
            sparse_indices, sparse_topk_lens = cached_sparse
        return compressed_kv_cache, seq_lens, sparse_indices, sparse_topk_lens

    def _forward(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor | None,
        swa_k_cache: torch.Tensor,
        swa_metadata: "DeepseekSparseSWAMetadata",
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_only: bool,
        output: torch.Tensor,
    ) -> None:
        assert self.kv_cache_torch_dtype in (torch.bfloat16, torch.float8_e4m3fn)
        num_decodes = swa_metadata.num_decodes
        num_prefills = swa_metadata.num_prefills
        num_decode_tokens = swa_metadata.num_decode_tokens
        num_prefill_tokens = swa_metadata.num_prefill_tokens
        num_reqs = num_decodes + num_prefills
        num_tokens = num_decode_tokens + num_prefill_tokens
        if num_tokens == 0:
            return

        (
            compressed_kv_cache,
            seq_lens,
            sparse_indices,
            sparse_topk_lens,
        ) = self._build_sparse_index_metadata(
            kv_cache=kv_cache,
            swa_k_cache=swa_k_cache,
            swa_metadata=swa_metadata,
            attn_metadata=attn_metadata,
            swa_only=swa_only,
        )

        # CUDA graph execution can pad q/output past the scheduled token count;
        # restrict to the real tokens (the launcher validates sparse indices).
        query = q[:num_tokens]
        output = output[:num_tokens]
        bmm1_scale: float | torch.Tensor = self.scale
        bmm2_scale: float | torch.Tensor = 1.0
        if self.kv_cache_torch_dtype == torch.float8_e4m3fn:
            assert query.dtype == torch.float8_e4m3fn
            bmm1_scale = self._flashinfer_fp8_bmm1_scale
            bmm2_scale = self._flashinfer_fp8_bmm2_scale
        else:
            assert query.dtype == torch.bfloat16
            query = query.contiguous()

        # The TRTLLM-gen sparse-MLA kernel requires h_q in {64, 128}; zero-pad
        # the query heads to the allocated output head count. Padded heads attend
        # to the shared KV and are sliced off downstream (output is padded too).
        padded_heads = output.shape[1]
        if query.shape[1] < padded_heads:
            padded_query = query.new_empty(
                (query.shape[0], padded_heads, query.shape[2])
            )
            padded_query[:, : query.shape[1], :].copy_(query)
            padded_query[:, query.shape[1] :, :].zero_()
            query = padded_query

        workspace = get_flashinfer_dsv4_workspace(q.device)
        query_start_loc = swa_metadata.query_start_loc
        query_start_loc_cpu = swa_metadata.query_start_loc_cpu
        assert query_start_loc is not None and query_start_loc_cpu is not None

        # Keep the TRTLLM-gen decode/prefill split: the launcher is tuned for
        # uniform-q batches, and this avoids flattening mixed batches into one call.
        if num_decode_tokens > 0:
            decode_query = query[:num_decode_tokens]
            decode_output = output[:num_decode_tokens]
            decode_cu = query_start_loc[: num_decodes + 1]
            decode_seq_lens = seq_lens[:num_decodes]
            decode_topk_lens = sparse_topk_lens[:num_decode_tokens]
            max_decode_query_len = swa_metadata.max_decode_query_len
            if swa_metadata.decode_swa_width > self.window_size:
                # DSpark's non-causal window extends past the fixed 128 SWA
                # columns into the aliased compressed pool. Exclude padding,
                # and expose the full block to each query instead of letting
                # TRTLLM derive a causal SWA length from its query position.
                assert swa_only
                assert swa_metadata.flashinfer_decode_topk_lens is not None
                assert swa_metadata.flashinfer_decode_seq_lens is not None
                decode_topk_lens = swa_metadata.flashinfer_decode_topk_lens
                decode_seq_lens = swa_metadata.flashinfer_decode_seq_lens
                decode_query = decode_query.unsqueeze(1)
                decode_output = decode_output.unsqueeze(1)
                decode_cu = None
                max_decode_query_len = 1
            flashinfer_trtllm_batch_decode_sparse_mla_dsv4(
                query=decode_query,
                swa_kv_cache=swa_k_cache,
                workspace_buffer=workspace,
                sparse_indices=sparse_indices[:num_decode_tokens],
                sparse_indices_are_storage_offsets=True,
                compressed_kv_cache=compressed_kv_cache,
                sparse_topk_lens=decode_topk_lens,
                seq_lens=decode_seq_lens,
                out=decode_output,
                bmm1_scale=bmm1_scale,
                bmm2_scale=bmm2_scale,
                sinks=self.attn_sink,
                cum_seq_lens_q=decode_cu,
                max_q_len=max_decode_query_len,
            )

        if num_prefill_tokens > 0:
            # The prefill query view re-anchors at offset 0, so rebase the
            # cumulative query offsets to start at 0.
            prefill_cu = (
                query_start_loc[num_decodes : num_reqs + 1]
                - query_start_loc[num_decodes]
            )
            prefill_cu_cpu = query_start_loc_cpu[num_decodes : num_reqs + 1]
            prefill_lens_cpu = prefill_cu_cpu[1:] - prefill_cu_cpu[:-1]
            flashinfer_trtllm_batch_decode_sparse_mla_dsv4(
                query=query[num_decode_tokens:num_tokens],
                swa_kv_cache=swa_k_cache,
                workspace_buffer=workspace,
                sparse_indices=sparse_indices[num_decode_tokens:num_tokens],
                sparse_indices_are_storage_offsets=True,
                compressed_kv_cache=compressed_kv_cache,
                sparse_topk_lens=sparse_topk_lens[num_decode_tokens:num_tokens],
                seq_lens=seq_lens[num_decodes:num_reqs],
                out=output[num_decode_tokens:num_tokens],
                bmm1_scale=bmm1_scale,
                bmm2_scale=bmm2_scale,
                sinks=self.attn_sink,
                cum_seq_lens_q=prefill_cu,
                max_q_len=int(prefill_lens_cpu.max().item()),
            )


class DeepseekV4FlashInferSM120Attention(DeepseekV4Attention):
    """DeepSeek V4 sparse MLA attention through FlashInfer's SM120 kernels."""

    backend_cls = DeepseekV4FlashInferMLASparseBackend
    swa_backend_cls = DeepseekSparseSWAFlashInferBackend
    use_fp8_ds_mla_layout: ClassVar[bool] = True

    @staticmethod
    def _get_workspace(device: torch.device) -> torch.Tensor:
        return get_flashinfer_dsv4_workspace(device)

    @staticmethod
    def _as_sparse_cache(kv_cache: torch.Tensor) -> torch.Tensor:
        if kv_cache.dtype == torch.float8_e4m3fn:
            kv_cache = kv_cache.view(torch.uint8)
        if kv_cache.dim() == 4:
            return kv_cache
        return kv_cache.unsqueeze(-2)

    @classmethod
    def get_padded_num_q_heads(cls, num_heads: int) -> int:
        return pad_to_supported_q_heads(num_heads)

    def _o_proj(
        self, attn_out: torch.Tensor | Any, positions: torch.Tensor
    ) -> torch.Tensor:
        return dsv41_o_proj(self, attn_out, positions)

    def __init__(self, vllm_config: VllmConfig, *args, **kwargs) -> None:
        want_cake = _requested_sparse_mla_kernel(vllm_config) == "cake"
        if vllm_config.cache_config.cache_dtype == "nvfp4_ds_mla" and (
            error := (_cake_mixed_cache_error() if want_cake else _mixed_cache_error())
        ):
            raise ValueError(error)
        super().__init__(vllm_config, *args, **kwargs)
        if self.kv_footer_scales and (error := _cake_mixed_cache_error()):
            raise ValueError(error)
        from vllm.utils.flashinfer import (
            flashinfer_dsv41_cake_mixed_supported_heads,
            has_flashinfer_sparse_mla_sm120_config,
        )

        required_topk = required_sm120_sparse_topk(vllm_config, self.window_size)
        if not has_flashinfer_sparse_mla_sm120_config(self.padded_heads, required_topk):
            raise RuntimeError(
                "FLASHINFER_MLA_SPARSE_DSV4 on SM120 requires a FlashInfer "
                "DSV4 sparse MLA decode specialization for "
                f"(num_q_heads={self.padded_heads}, top_k={required_topk}). "
                "Install a FlashInfer build containing "
                "flashinfer-ai/flashinfer#4380."
            )
        extra_topk = (
            vllm_config.model_config.hf_config.index_topk
            if self.compress_ratio > 0
            else 0
        )
        # Split-K decode needs bf16 partials and fp32 LSEs for up to 64 tokens.
        _require_flashinfer_dsv4_workspace_bytes(
            sm120_splitk_workspace_bytes(self.padded_heads, required_topk, extra_topk)
        )
        self._einsum_recipe, self._tma_aligned_scales = compute_fp8_einsum_recipe(
            self._o_proj_block_size
        )
        self._kv_cache_format = _sm120_kv_format(
            self.kv_mxfp8,
            self.kv_cache_dtype if self.compress_ratio else None,
            footer_scales=self.kv_footer_scales,
        )
        self._cake_supported_heads: frozenset[int] = (
            flashinfer_dsv41_cake_mixed_supported_heads()
            if self.kv_footer_scales
            else frozenset()
        )
        self._use_cake_decode = (
            self.kv_footer_scales
            and (self.compress_ratio == 0 or self.kv_cache_dtype == "nvfp4_ds_mla")
            and self.padded_heads in self._cake_supported_heads
        )
        if want_cake and not self._use_cake_decode:
            logger.warning_once(
                "SM120 flashinfer_sparse_mla_kernel='cake' is unsupported for "
                "layer %s (kv_cache_dtype=%s, kv_mxfp8=%s, compress_ratio=%d, "
                "padded_heads=%d); falling back to backend='sparse'.",
                self.prefix,
                self.kv_cache_dtype,
                self.kv_mxfp8,
                self.compress_ratio,
                self.padded_heads,
            )
        # FlashInfer reads inline records at `row * record bytes`, while footer
        # layouts (including Cake) address logical `page * page_size + slot`.
        self.swa_cache_layer.index_rows = self._uses_inline_row_indexing
        # Per-tensor FP8 cache path scales.
        if self.kv_cache_torch_dtype != torch.float8_e4m3fn:
            return
        fp8_q_scale = 1.0
        fp8_kv_scale = 1.0
        self.register_buffer(
            "_flashinfer_fp8_q_scale",
            torch.tensor([fp8_q_scale], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_flashinfer_fp8_q_scale_inv",
            torch.tensor([1.0 / fp8_q_scale], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_flashinfer_fp8_kv_scale",
            torch.tensor([fp8_kv_scale], dtype=torch.float32),
            persistent=False,
        )
        # FlashInfer expects scalar scale arguments for this path.
        self._flashinfer_fp8_bmm1_scale = self.scale * fp8_q_scale * fp8_kv_scale
        self._flashinfer_fp8_bmm2_scale = fp8_kv_scale

    def _reserve_empty_forward_workspace(self) -> None:
        self._get_workspace(
            torch.device("cuda", torch.accelerator.current_device_index())
        )

    @property
    def _uses_inline_row_indexing(self) -> bool:
        return bool(self.kv_mxfp8 and not getattr(self, "kv_footer_scales", False))

    def _can_use_cake_decode(
        self,
        q: torch.Tensor,
        swa_cache: torch.Tensor,
        extra_cache: torch.Tensor | None,
    ) -> bool:
        if not getattr(self, "_use_cake_decode", False):
            return False
        supported_heads: frozenset[int] = getattr(
            self, "_cake_supported_heads", frozenset()
        )
        if (
            q.dtype != torch.bfloat16
            or q.shape[-1] != 512
            or q.shape[1] not in supported_heads
        ):
            return False
        if swa_cache.dtype != torch.uint8 or swa_cache.shape[-1] != 528:
            return False
        return extra_cache is None or (
            extra_cache.dtype == torch.uint8 and extra_cache.shape[-1] == 288
        )

    def _can_use_cake_prefill(
        self,
        q: torch.Tensor,
        swa_cache: torch.Tensor,
        extra_cache: torch.Tensor | None,
        swa_indices: torch.Tensor,
        extra_indices: torch.Tensor | None,
    ) -> bool:
        # Use Cake only for dual-cache (SWA + compressed NVFP4) prefill layers;
        # SWA-only layers stay on FlashInfer's "sparse" path.
        if extra_cache is None or extra_indices is None:
            return False
        if not self._can_use_cake_decode(q, swa_cache, extra_cache):
            return False
        if not (swa_indices.is_contiguous() and extra_indices.is_contiguous()):
            return False
        swa_width = int(swa_indices.shape[-1])
        extra_width = int(extra_indices.shape[-1])
        return (
            0 < swa_width <= 128
            and swa_width % 4 == 0
            and 0 < extra_width <= 512
            and extra_width % 4 == 0
        )

    def _can_use_cake_fused_mxfp8_heads_and_wo_a(
        self, num_tokens: int, *, split_merge: bool
    ) -> bool:
        if (
            self.padded_heads == 64
            and self.n_local_heads == 64
            and self.n_local_groups == 8
        ):
            if split_merge:
                return _can_consume_b12x_grouped_mxfp8_wo_a(self)
            if not _can_fuse_b12x_wo_a_to_wo_b(self, num_tokens):
                return False
            packed_a = getattr(self.wo_a, "b12x_mxfp8_packed_weight", None)
            return (
                packed_a is not None
                and packed_a.num_groups == 8
                and packed_a.in_features == 4096
                and get_b12x_wo_mxfp8() is not None
            )
        if (
            self.padded_heads == 8
            and self.n_local_heads == 8
            and self.n_local_groups == 1
        ):
            return _cake_fused_mxfp8_h8_enabled() and (
                _can_consume_b12x_single_mxfp8_wo_a(self, num_tokens)
            )
        return False

    def _can_use_cake_fused_mxfp8_prefill(
        self,
        num_tokens: int,
        hidden_states: torch.Tensor,
    ) -> bool:
        if not _cake_fused_mxfp8_enabled():
            return False
        if (
            num_tokens <= 0
            or not hidden_states.is_cuda
            or hidden_states.dtype != torch.bfloat16
            or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing()
        ):
            return False
        if (
            not getattr(self, "_use_cake_decode", False)
            or self.compress_ratio <= 0
            or self.use_pcp
            or self.head_dim != 512
            or self.nope_head_dim != 448
            or self.rope_head_dim != 64
            or self.kv_cache_torch_dtype == torch.float8_e4m3fn
            or self.topk_indices_buffer is None
        ):
            return False
        cos_sin_cache = getattr(self.rotary_emb, "cos_sin_cache", None)
        if (
            not isinstance(cos_sin_cache, torch.Tensor)
            or cos_sin_cache.dtype != torch.float32
            or cos_sin_cache.ndim != 2
            or int(cos_sin_cache.shape[1]) != 64
            or cos_sin_cache.stride(1) != 1
        ):
            return False
        split_merge = _cake_fused_mxfp8_split_merge_enabled()
        if not self._can_use_cake_fused_mxfp8_heads_and_wo_a(
            num_tokens, split_merge=split_merge
        ):
            return False
        fns = _get_cake_fused_fns()
        if fns is None:
            return False
        fused_avail, _, plan_splits_fn, page_geom_fn = fns
        if not fused_avail():
            return False

        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict):
            return False
        swa_metadata = cast(
            "DeepseekSparseSWAMetadata | None",
            attn_metadata.get(self.swa_cache_layer.prefix),
        )
        flashmla_metadata = cast(
            DeepseekV4FlashMLAMetadata | None,
            attn_metadata.get(self.compressed_cache_prefix)
            if self.compressed_cache_prefix is not None
            else None,
        )
        if swa_metadata is None or flashmla_metadata is None:
            return False
        if (
            swa_metadata.num_decodes != 0
            or swa_metadata.num_decode_tokens != 0
            or swa_metadata.num_prefill_tokens != num_tokens
            or swa_metadata.num_prefills <= 0
            or swa_metadata.prefill_swa_indices is None
            or swa_metadata.prefill_swa_lens is None
            or swa_metadata.query_start_loc_cpu is None
            or swa_metadata.token_to_req_indices is None
            or swa_metadata.is_valid_token is None
        ):
            return False

        swa_kv = self._as_sparse_cache(self.swa_cache_layer.kv_cache)
        extra_kv = self._as_sparse_cache(self._compressed_kv_cache())
        if (
            swa_kv.numel() == 0
            or extra_kv.numel() == 0
            or swa_kv.dtype != torch.uint8
            or swa_kv.shape[-1] != 528
            or extra_kv.dtype != torch.uint8
            or extra_kv.shape[-1] != 288
        ):
            return False
        try:
            _, swa_ps, _ = page_geom_fn(
                swa_kv.shape, swa_kv.stride(), bytes_per_token=528, name="kv_cache"
            )
            _, extra_ps, _ = page_geom_fn(
                extra_kv.shape,
                extra_kv.stride(),
                bytes_per_token=288,
                name="extra_kv_cache",
            )
        except ValueError:
            return False
        if (swa_ps & (swa_ps - 1)) != 0 or (extra_ps & (extra_ps - 1)) != 0:
            return False

        swa_indices = swa_metadata.prefill_swa_indices
        if not swa_indices.is_contiguous():
            return False
        swa_width = int(swa_indices.shape[-1])
        extra_width = int(dbo_token_rows(self.topk_indices_buffer).shape[-1])
        max_chunks = _cake_fused_mxfp8_max_chunks()
        if not _cake_fused_mxfp8_width_ok(swa_width, extra_width, max_chunks):
            return False

        # Require single-split (`num_splits == 1`) across every prefill chunk
        # unless FlashInfer fused split-merge is active.
        num_sms, unified_memory = _get_device_facts(hidden_states.device)
        query_start_loc_cpu = swa_metadata.query_start_loc_cpu
        num_prefills = swa_metadata.num_prefills
        num_chunks = (
            num_prefills + self.PREFILL_CHUNK_SIZE - 1
        ) // self.PREFILL_CHUNK_SIZE
        for chunk_idx in range(num_chunks):
            chunk_start = chunk_idx * self.PREFILL_CHUNK_SIZE
            chunk_end = min(chunk_start + self.PREFILL_CHUNK_SIZE, num_prefills)
            chunk_tokens = int(query_start_loc_cpu[chunk_end]) - int(
                query_start_loc_cpu[chunk_start]
            )
            if chunk_tokens <= 0:
                continue
            if not _cake_fused_mxfp8_splits_ok(
                chunk_tokens,
                swa_width,
                extra_width,
                num_sms,
                unified_memory,
                plan_splits_fn,
                num_heads=self.n_local_heads,
                max_chunks=max_chunks,
                split_merge_enabled=split_merge,
            ):
                return False
        return True

    def _can_use_cake_fused_mxfp8_static(
        self,
        num_tokens: int,
        hidden_states: torch.Tensor,
    ) -> tuple[Any, int] | None:
        """Shared static checks for CAKE fused inv-RoPE + MXFP8 decode/mixed."""
        if (
            num_tokens <= 0
            or not hidden_states.is_cuda
            or hidden_states.dtype != torch.bfloat16
            or torch.compiler.is_compiling()
        ):
            return None
        if (
            not getattr(self, "_use_cake_decode", False)
            or self.compress_ratio <= 0
            or self.use_pcp
            or self.head_dim != 512
            or self.nope_head_dim != 448
            or self.rope_head_dim != 64
            or self.kv_cache_torch_dtype == torch.float8_e4m3fn
            or self.topk_indices_buffer is None
        ):
            return None
        cos_sin_cache = getattr(self.rotary_emb, "cos_sin_cache", None)
        if (
            not isinstance(cos_sin_cache, torch.Tensor)
            or cos_sin_cache.dtype != torch.float32
            or cos_sin_cache.ndim != 2
            or int(cos_sin_cache.shape[1]) != 64
            or cos_sin_cache.stride(1) != 1
        ):
            return None
        if not self._can_use_cake_fused_mxfp8_heads_and_wo_a(
            num_tokens, split_merge=_cake_fused_mxfp8_split_merge_enabled()
        ):
            return None
        fns = _get_cake_fused_fns()
        if fns is None:
            return None
        fused_avail, _, _, page_geom_fn = fns
        if not fused_avail():
            return None
        swa_kv = self._as_sparse_cache(self.swa_cache_layer.kv_cache)
        extra_kv = self._as_sparse_cache(self._compressed_kv_cache())
        if (
            swa_kv.numel() == 0
            or extra_kv.numel() == 0
            or swa_kv.dtype != torch.uint8
            or swa_kv.shape[-1] != 528
            or extra_kv.dtype != torch.uint8
            or extra_kv.shape[-1] != 288
        ):
            return None
        try:
            _, swa_ps, _ = page_geom_fn(
                swa_kv.shape, swa_kv.stride(), bytes_per_token=528, name="kv_cache"
            )
            _, extra_ps, _ = page_geom_fn(
                extra_kv.shape,
                extra_kv.stride(),
                bytes_per_token=288,
                name="extra_kv_cache",
            )
        except ValueError:
            return None
        if (swa_ps & (swa_ps - 1)) != 0 or (extra_ps & (extra_ps - 1)) != 0:
            return None
        extra_width = int(dbo_token_rows(self.topk_indices_buffer).shape[-1])
        max_chunks = _cake_fused_mxfp8_max_chunks()
        if extra_width <= 0 or extra_width % 4 != 0:
            return None
        if max_chunks <= 16 and extra_width > 512:
            return None
        if ((extra_width + 63) // 64) >= max_chunks:
            return None
        return fns, extra_width

    def _can_use_cake_fused_mxfp8_decode(
        self,
        num_tokens: int,
        hidden_states: torch.Tensor,
        *,
        attn_metadata: Mapping[str, Any] | None = None,
    ) -> bool:
        if not _cake_fused_mxfp8_decode_enabled():
            return False
        if torch.cuda.is_current_stream_capturing():
            if (
                not is_forward_context_available()
                or get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.FULL
            ):
                return False

        meta = (
            attn_metadata
            if attn_metadata is not None
            else (
                get_forward_context().attn_metadata
                if is_forward_context_available()
                else None
            )
        )
        if not isinstance(meta, Mapping):
            return False
        swa_metadata = cast(
            "DeepseekSparseSWAMetadata | None",
            meta.get(self.swa_cache_layer.prefix),
        )
        flashmla_metadata = cast(
            DeepseekV4FlashMLAMetadata | None,
            meta.get(self.compressed_cache_prefix)
            if self.compressed_cache_prefix is not None
            else None,
        )
        if swa_metadata is None or flashmla_metadata is None:
            return False
        if (
            swa_metadata.num_prefills != 0
            or swa_metadata.num_prefill_tokens != 0
            or swa_metadata.num_decodes <= 0
            or swa_metadata.num_decode_tokens != num_tokens
            or swa_metadata.decode_swa_indices is None
            or swa_metadata.decode_swa_lens is None
            or swa_metadata.is_valid_token is None
        ):
            return False

        static = self._can_use_cake_fused_mxfp8_static(num_tokens, hidden_states)
        if static is None:
            return False
        (_, _, plan_splits_fn, _), extra_width = static

        swa_indices = swa_metadata.decode_swa_indices
        if int(swa_indices.shape[0]) < num_tokens:
            return False
        swa_indices_slice = swa_indices[:num_tokens]
        if not swa_indices_slice.is_contiguous():
            return False
        swa_width = int(swa_indices_slice.shape[-1])
        max_chunks = _cake_fused_mxfp8_max_chunks()
        if not _cake_fused_mxfp8_width_ok(swa_width, extra_width, max_chunks):
            return False

        num_sms, unified_memory = _get_device_facts(hidden_states.device)
        return _cake_fused_mxfp8_splits_ok(
            num_tokens,
            swa_width,
            extra_width,
            num_sms,
            unified_memory,
            plan_splits_fn,
            num_heads=self.n_local_heads,
            max_chunks=max_chunks,
        )

    def _can_use_cake_fused_mxfp8_mixed(
        self,
        num_tokens: int,
        hidden_states: torch.Tensor,
        *,
        attn_metadata: Mapping[str, Any] | None = None,
    ) -> bool:
        """Eligibility for mixed decode+prefill (Boundary Replay) and
        PIECEWISE Boundary Decoder CUDA graph capture on CAKE fused MXFP8.

        Decode writes `[0, num_decode_tokens)` and prefill chunks write
        `[num_decode_tokens + query_start, num_decode_tokens + query_end)`
        into the same `MXFP8Rows` (bijective per-row writes in the kernel).
        """
        if not _cake_fused_mxfp8_mixed_enabled():
            return False
        # Reject non-PIECEWISE CG warmup (e.g. FULL decode warmup runs with
        # cudagraph_runtime_mode=NONE and is_current_stream_capturing()=False;
        # warming MXFP8 here would diverge from FULL capture falling back to
        # BF16 when `_can_use_cake_fused_mxfp8_decode` rejects small T).
        is_piecewise_warmup = in_piecewise_cudagraph_capture_warmup()
        if in_cudagraph_capture_warmup() and not is_piecewise_warmup:
            return False
        static = self._can_use_cake_fused_mxfp8_static(num_tokens, hidden_states)
        if static is None:
            return False
        (_, _, plan_splits_fn, _), extra_width = static
        num_sms, unified_memory = _get_device_facts(hidden_states.device)

        meta = (
            attn_metadata
            if attn_metadata is not None
            else (
                get_forward_context().attn_metadata
                if is_forward_context_available()
                else None
            )
        )
        swa_metadata = (
            cast(
                "DeepseekSparseSWAMetadata | None",
                meta.get(self.swa_cache_layer.prefix),
            )
            if isinstance(meta, Mapping)
            else None
        )
        flashmla_metadata = (
            cast(
                DeepseekV4FlashMLAMetadata | None,
                meta.get(self.compressed_cache_prefix)
                if self.compressed_cache_prefix is not None
                else None,
            )
            if isinstance(meta, Mapping)
            else None
        )

        max_chunks = _cake_fused_mxfp8_max_chunks()
        # PIECEWISE capture and PIECEWISE warmup (e.g. Boundary Decoder
        # L20..39): freeze `MXFP8Rows` into captured segments, so require
        # static guarantees that EVERY future replay (decode, prefill, mixed,
        # or empty DP dummy) fits.
        is_capturing = torch.cuda.is_current_stream_capturing()
        if is_capturing or is_piecewise_warmup:
            if is_capturing and (
                not is_forward_context_available()
                or get_forward_context().cudagraph_runtime_mode
                != CUDAGraphMode.PIECEWISE
            ):
                return False
            swa_width = int(self.window_size)
            if not _cake_fused_mxfp8_width_ok(swa_width, extra_width, max_chunks):
                return False
            # VL guard: vision models widen `prefill_swa_indices` to
            # `window_size + vision_max_n_token`. Reject if that exceeds limits.
            vllm_config = get_current_vllm_config_or_none()
            hf_config = (
                getattr(vllm_config.model_config, "hf_config", None)
                if vllm_config is not None
                else None
            )
            if hf_config is not None and getattr(hf_config, "vision_n_layers", 0) > 0:
                vl_width = swa_width + int(getattr(hf_config, "vision_max_n_token", 0))
                if not _cake_fused_mxfp8_width_ok(vl_width, extra_width, max_chunks):
                    return False
                swa_width = max(swa_width, vl_width)
            if (
                swa_metadata is not None
                and swa_metadata.prefill_swa_indices is not None
            ):
                pf_width = int(swa_metadata.prefill_swa_indices.shape[-1])
                if not _cake_fused_mxfp8_width_ok(pf_width, extra_width, max_chunks):
                    return False
                swa_width = max(swa_width, pf_width)
            return _cake_fused_mxfp8_splits_ok(
                num_tokens,
                swa_width,
                extra_width,
                num_sms,
                unified_memory,
                plan_splits_fn,
                num_heads=self.n_local_heads,
                max_chunks=max_chunks,
                allow_small_for_min_tokens=True,
            )

        if swa_metadata is None or flashmla_metadata is None:
            return False
        num_decode_tokens = swa_metadata.num_decode_tokens
        num_prefill_tokens = swa_metadata.num_prefill_tokens
        # Outside PIECEWISE capture/replay, only handle batches with prefill
        # tokens (mixed Boundary Replay / prefill); pure-decode batches follow
        # `_can_use_cake_fused_mxfp8_decode`'s MIN_TOKENS policy.
        cg_mode = (
            get_forward_context().cudagraph_runtime_mode
            if is_forward_context_available()
            else CUDAGraphMode.NONE
        )
        if cg_mode != CUDAGraphMode.PIECEWISE and num_prefill_tokens <= 0:
            return False
        active_tokens = num_decode_tokens + num_prefill_tokens
        if active_tokens <= 0 or active_tokens > num_tokens:
            return False
        if swa_metadata.is_valid_token is None:
            return False

        max_swa_width = 0
        if num_decode_tokens > 0:
            if (
                swa_metadata.num_decodes <= 0
                or swa_metadata.decode_swa_indices is None
                or swa_metadata.decode_swa_lens is None
                or int(swa_metadata.decode_swa_indices.shape[0]) < num_decode_tokens
            ):
                return False
            dec_slice = swa_metadata.decode_swa_indices[:num_decode_tokens]
            if not dec_slice.is_contiguous():
                return False
            dec_width = int(dec_slice.shape[-1])
            if not _cake_fused_mxfp8_width_ok(dec_width, extra_width, max_chunks):
                return False
            max_swa_width = max(max_swa_width, dec_width)

        if num_prefill_tokens > 0:
            if (
                swa_metadata.num_prefills <= 0
                or swa_metadata.prefill_swa_indices is None
                or swa_metadata.prefill_swa_lens is None
                or swa_metadata.query_start_loc_cpu is None
                or swa_metadata.token_to_req_indices is None
                or int(swa_metadata.prefill_swa_indices.shape[0]) < num_prefill_tokens
            ):
                return False
            pf_slice = swa_metadata.prefill_swa_indices[:num_prefill_tokens]
            if not pf_slice.is_contiguous():
                return False
            pf_width = int(pf_slice.shape[-1])
            if not _cake_fused_mxfp8_width_ok(pf_width, extra_width, max_chunks):
                return False
            max_swa_width = max(max_swa_width, pf_width)

        return _cake_fused_mxfp8_splits_ok(
            active_tokens,
            max_swa_width,
            extra_width,
            num_sms,
            unified_memory,
            plan_splits_fn,
            num_heads=self.n_local_heads,
            max_chunks=max_chunks,
            allow_small_for_min_tokens=True,
        )

    def _alloc_attn_out(
        self, num_tokens: int, hidden_states: torch.Tensor
    ) -> "torch.Tensor | Any":
        # Fast-reject SWA-only layers (20/40 layers) and disabled flag before
        # running any per-layer CAKE static/metadata checks.
        if (
            not _cake_fused_mxfp8_enabled()
            or getattr(self, "compress_ratio", 1) <= 0
            or not getattr(self, "_use_cake_decode", True)
        ):
            return super()._alloc_attn_out(num_tokens, hidden_states)
        if self._can_use_cake_fused_mxfp8_prefill(num_tokens, hidden_states):
            logger.info_once(
                "Opt14-B: SM120 CAKE fused inv-RoPE + MXFP8 prefill epilogue active "
                "(layer=%s, H=%d, T=%d)",
                self.prefix,
                self.n_local_heads,
                num_tokens,
            )
            return _alloc_mxfp8_rows(
                num_tokens, hidden_states.device, num_groups=self.n_local_groups
            )
        if self._can_use_cake_fused_mxfp8_decode(num_tokens, hidden_states):
            logger.info_once(
                "Opt14-B: SM120 CAKE fused inv-RoPE + MXFP8 decode epilogue active "
                "(layer=%s, H=%d, T=%d)",
                self.prefix,
                self.n_local_heads,
                num_tokens,
            )
            return _alloc_mxfp8_rows(
                num_tokens, hidden_states.device, num_groups=self.n_local_groups
            )
        if self._can_use_cake_fused_mxfp8_mixed(num_tokens, hidden_states):
            logger.info_once(
                "D25-C: SM120 CAKE fused inv-RoPE + MXFP8 mixed/PIECEWISE epilogue "
                "active (layer=%s, H=%d, T=%d)",
                self.prefix,
                self.n_local_heads,
                num_tokens,
            )
            return _alloc_mxfp8_rows(
                num_tokens,
                hidden_states.device,
                num_groups=self.n_local_groups,
                init_padding=not _cake_fused_mxfp8_fast_tail_enabled(),
            )
        return super()._alloc_attn_out(num_tokens, hidden_states)

    def cudagraph_pre_capture_key(self) -> Hashable:
        swa_kv = self.swa_cache_layer.kv_cache
        swa_only = self.compress_ratio == 0
        extra_kv = None if swa_only else self._compressed_kv_cache()
        return (
            type(self),
            self.swa_cache_layer.prefix.partition(".")[0],
            self.compress_ratio,
            self.window_size,
            self.padded_heads,
            self.head_dim,
            self._kv_cache_format,
            getattr(self, "_use_cake_decode", False),
            self.kv_cache_torch_dtype,
            None
            if self.topk_indices_buffer is None
            else tuple(self.topk_indices_buffer.shape[1:]),
            (tuple(swa_kv.shape), tuple(swa_kv.stride()), swa_kv.dtype),
            None
            if extra_kv is None
            else (tuple(extra_kv.shape), tuple(extra_kv.stride()), extra_kv.dtype),
        )

    def prepare_for_cudagraph_capture(
        self,
        num_tokens: int,
        attn_metadata: Mapping[str, Any] | None,
    ) -> None:
        """Populate FlashInfer SM120 per-shape functional attention plans
        outside CUDA graph capture when full-model eager warmup is skipped."""
        if attn_metadata is None:
            return
        swa_metadata = cast(
            "DeepseekSparseSWAMetadata | None",
            attn_metadata.get(self.swa_cache_layer.prefix),
        )
        if swa_metadata is None:
            return
        swa_kv_cache = self.swa_cache_layer.kv_cache
        if swa_kv_cache.numel() == 0:
            return
        if self.attn_sink.numel() != self.padded_heads:
            return
        active_tokens = swa_metadata.num_decode_tokens + swa_metadata.num_prefill_tokens
        if active_tokens <= 0:
            return
        swa_only = self.compress_ratio == 0
        self_kv_cache = None if swa_only else self._compressed_kv_cache()
        if self_kv_cache is not None and self_kv_cache.numel() == 0:
            return
        flashmla_metadata = cast(
            DeepseekV4FlashMLAMetadata | None,
            attn_metadata.get(self.compressed_cache_prefix)
            if self.compressed_cache_prefix is not None
            else None,
        )
        q_dtype = (
            torch.float8_e4m3fn
            if self.kv_cache_torch_dtype == torch.float8_e4m3fn
            else torch.bfloat16
        )
        device = swa_kv_cache.device
        q = torch.empty(
            (active_tokens, self.padded_heads, self.head_dim),
            dtype=q_dtype,
            device=device,
        )
        output = torch.empty(
            (active_tokens, self.padded_heads, self.head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        saved_decode_keys = (
            set(flashmla_metadata.decode_global_topk.keys())
            if flashmla_metadata is not None
            else None
        )
        saved_prefill_keys = (
            set(flashmla_metadata.prefill_global_topk.keys())
            if flashmla_metadata is not None
            else None
        )
        try:
            self._forward_sparse_impl(
                q=q,
                output=output,
                flashmla_metadata=flashmla_metadata,
                swa_metadata=swa_metadata,
                self_kv_cache=self_kv_cache,
                swa_kv_cache=swa_kv_cache,
                swa_only=swa_only,
            )
            if _cake_fused_mxfp8_fast_tail_enabled():
                _warmup_fused_zero_mxfp8_rows_tail(device)
            if self._can_use_cake_fused_mxfp8_decode(
                active_tokens, q, attn_metadata=attn_metadata
            ) or self._can_use_cake_fused_mxfp8_mixed(
                active_tokens, q, attn_metadata=attn_metadata
            ):
                # Warm JIT load + OptInDynamicSmem outside CUDA Graph capture so
                # FULL / PIECEWISE CG capture performs zero driver/attribute calls.
                fused_out = _alloc_mxfp8_rows(
                    active_tokens,
                    device,
                    num_groups=self.n_local_groups,
                    init_padding=True,
                )
                warm_positions = torch.zeros(
                    active_tokens, dtype=torch.int64, device=device
                )
                self._forward_sparse_impl(
                    q=q,
                    output=fused_out,
                    flashmla_metadata=flashmla_metadata,
                    swa_metadata=swa_metadata,
                    self_kv_cache=self_kv_cache,
                    swa_kv_cache=swa_kv_cache,
                    swa_only=swa_only,
                    positions=warm_positions,
                )
        finally:
            if flashmla_metadata is not None:
                if saved_decode_keys is not None:
                    for key in list(flashmla_metadata.decode_global_topk.keys()):
                        if key not in saved_decode_keys:
                            del flashmla_metadata.decode_global_topk[key]
                if saved_prefill_keys is not None:
                    for key in list(flashmla_metadata.prefill_global_topk.keys()):
                        if key not in saved_prefill_keys:
                            del flashmla_metadata.prefill_global_topk[key]

    def _forward_sparse_impl(
        self,
        q: torch.Tensor,
        output: torch.Tensor | Any,
        flashmla_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_metadata: "DeepseekSparseSWAMetadata",
        self_kv_cache: torch.Tensor | None,
        swa_kv_cache: torch.Tensor,
        swa_only: bool,
        positions: torch.Tensor | None = None,
    ) -> None:
        if _is_b12x_mxfp8_rows(output):
            assert positions is not None
            mxfp8_rows: Any = output
            num_decode_tokens = swa_metadata.num_decode_tokens
            num_prefill_tokens = swa_metadata.num_prefill_tokens
            active_tokens = num_decode_tokens + num_prefill_tokens
            total_tokens = int(mxfp8_rows.values.shape[0])
            if active_tokens == 0:
                _zero_mxfp8_rows_tail(mxfp8_rows, 0, total_tokens)
                return
            if num_decode_tokens > 0:
                self._forward_decode(
                    q=q[:num_decode_tokens],
                    kv_cache=self_kv_cache,
                    swa_metadata=swa_metadata,
                    attn_metadata=flashmla_metadata,
                    swa_only=swa_only,
                    output=output,
                    positions=positions[:num_decode_tokens],
                )
            if num_prefill_tokens > 0:
                self._forward_prefill(
                    q=q[num_decode_tokens : num_decode_tokens + num_prefill_tokens],
                    compressed_k_cache=self_kv_cache,
                    swa_k_cache=swa_kv_cache,
                    output=output,
                    attn_metadata=flashmla_metadata,
                    swa_metadata=swa_metadata,
                    positions=positions[
                        num_decode_tokens : num_decode_tokens + num_prefill_tokens
                    ],
                )
            if active_tokens < total_tokens:
                _zero_mxfp8_rows_tail(mxfp8_rows, active_tokens, total_tokens)
            return
        num_decode_tokens = swa_metadata.num_decode_tokens
        # Trimming and token sharding can leave requests with no local tokens.
        if swa_metadata.num_prefill_tokens > 0:
            self._forward_prefill(
                q=q[num_decode_tokens:],
                compressed_k_cache=self_kv_cache,
                swa_k_cache=swa_kv_cache,
                output=output[num_decode_tokens:],
                attn_metadata=flashmla_metadata,
                swa_metadata=swa_metadata,
                positions=(
                    positions[num_decode_tokens:] if positions is not None else None
                ),
            )
        if num_decode_tokens > 0:
            self._forward_decode(
                q=q[:num_decode_tokens],
                kv_cache=self_kv_cache,
                swa_metadata=swa_metadata,
                attn_metadata=flashmla_metadata,
                swa_only=swa_only,
                output=output[:num_decode_tokens],
            )

    def forward_mqa(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor | Any,
    ) -> None:
        is_fused_mxfp8 = _is_b12x_mxfp8_rows(output)
        mxfp8_rows: Any = output
        if is_fused_mxfp8:
            assert q.dtype == torch.bfloat16 and q.ndim == 3, (
                f"fused MXFP8 CAKE requires BF16 3D q, got {q.shape} {q.dtype}"
            )
            assert q.shape[1] in (8, 64) and q.shape[2] == 512, (
                f"fused MXFP8 CAKE requires [T, 8|64, 512] q, got {q.shape}"
            )
            rows_val_shape = mxfp8_rows.values.shape
            expected_groups = int(q.shape[1]) // 8
            assert rows_val_shape[1:] == (
                4096,
                expected_groups,
            ) and rows_val_shape[0] in (
                q.shape[0],
                (q.shape[0] + 15) & ~15,
            ), f"MXFP8Rows values shape {rows_val_shape} incompatible with q {q.shape}"
        else:
            # Output may be padded to backend-supported head counts.
            assert output.shape[0] == q.shape[0] and output.shape[-1] == q.shape[-1], (
                f"output buffer shape {output.shape} incompatible with q shape {q.shape}"
            )
            assert output.shape[1] >= q.shape[1], (
                f"output heads {output.shape[1]} must be >= q heads {q.shape[1]}"
            )
            # Per-tensor FP8 q produces a bf16 attention output.
            expected_output_dtype = (
                torch.bfloat16 if q.dtype == torch.float8_e4m3fn else q.dtype
            )
            assert output.dtype == expected_output_dtype, (
                f"output dtype {output.dtype} must match expected {expected_output_dtype} "
                f"for q dtype {q.dtype}"
            )

        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        if attn_metadata is None:
            self._reserve_empty_forward_workspace()
            if is_fused_mxfp8:
                _zero_mxfp8_rows_tail(
                    mxfp8_rows, 0, int(mxfp8_rows.values.shape[0])
                )
            else:
                output.zero_()
            return

        assert isinstance(attn_metadata, dict)
        # Compressed-cache metadata lives on the kv-source layer's prefix;
        # consumers share that cache and its block table.
        flashmla_metadata = cast(
            DeepseekV4FlashMLAMetadata | None,
            attn_metadata.get(self.compressed_cache_prefix)
            if self.compressed_cache_prefix is not None
            else None,
        )
        swa_metadata = cast(
            "DeepseekSparseSWAMetadata | None",
            attn_metadata.get(self.swa_cache_layer.prefix),
        )
        assert swa_metadata is not None

        if self.use_pcp:
            # The token shard is padded to the group's shape; attend its real
            # tokens only.
            num_tokens = (
                swa_metadata.num_decode_tokens + swa_metadata.num_prefill_tokens
            )
            output[num_tokens:].zero_()
            if num_tokens == 0:
                return
            q = q[:num_tokens]
            output = output[:num_tokens]

        swa_only = self.compress_ratio == 0
        # SWA-only layers have no compressed KV cache; consumers read the kv
        # source's cache.
        self_kv_cache = None if swa_only else self._compressed_kv_cache()
        swa_kv_cache = self.swa_cache_layer.kv_cache

        self._forward_sparse_impl(
            q=q,
            output=output,
            flashmla_metadata=flashmla_metadata,
            swa_metadata=swa_metadata,
            self_kv_cache=self_kv_cache,
            swa_kv_cache=swa_kv_cache,
            swa_only=swa_only,
            positions=positions,
        )

    def _prepare_query(self, q: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        if self.kv_cache_torch_dtype == torch.float8_e4m3fn:
            assert q.dtype == torch.float8_e4m3fn
            q = q.to(torch.bfloat16)
        else:
            assert q.dtype == torch.bfloat16
        padded_heads = output.shape[1]
        if q.shape[1] < padded_heads:
            padded_query = q.new_empty((q.shape[0], padded_heads, q.shape[2]))
            padded_query[:, : q.shape[1], :].copy_(q)
            padded_query[:, q.shape[1] :, :].zero_()
            q = padded_query
        return q.contiguous()

    def _forward_decode(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor | None,
        swa_metadata: "DeepseekSparseSWAMetadata",
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_only: bool,
        output: torch.Tensor | Any,
        positions: torch.Tensor | None = None,
    ) -> None:
        num_decodes = swa_metadata.num_decodes
        num_decode_tokens = swa_metadata.num_decode_tokens

        extra_sparse_indices = None
        extra_sparse_lengths = None
        if not swa_only:
            if attn_metadata is None:
                raise RuntimeError(
                    "Sparse MLA metadata is required for compressed layers."
                )
            if swa_metadata.is_valid_token is None:
                raise RuntimeError(
                    "SWA validity metadata is required for compressed layers."
                )
            if self.topk_indices_buffer is None:
                raise RuntimeError(
                    "Compressed-layer decode requires top-k indices from the indexer."
                )
            # Local indices filled by the index-source layer's indexer, mapped
            # once for every layer of this cache group that reuses them.
            topk_indices = dbo_token_rows(self.topk_indices_buffer)[:num_decode_tokens]
            assert kv_cache is not None
            row_span = (
                block_stride_rows(kv_cache) if self._uses_inline_row_indexing else None
            )
            key = (
                self.index_source_layer_id,
                self.compress_ratio,
                topk_indices.data_ptr(),
                num_decode_tokens,
                row_span,
            )
            cache = attn_metadata.decode_global_topk
            if key not in cache:
                cache[key] = compute_global_topk_indices_and_lens(
                    topk_indices,
                    swa_metadata.token_to_req_indices,
                    attn_metadata.block_table[:num_decodes],
                    attn_metadata.block_size // self.compress_ratio,
                    swa_metadata.is_valid_token[:num_decode_tokens],
                    row_span=row_span,
                )
            global_indices, extra_sparse_lengths = cache[key]
            extra_sparse_indices = global_indices.view(num_decode_tokens, 1, -1)

        swa_cache = self._as_sparse_cache(self.swa_cache_layer.kv_cache)
        swa_indices = swa_metadata.decode_swa_indices
        assert swa_indices is not None
        swa_lens = swa_metadata.decode_swa_lens
        assert swa_lens is not None
        extra_cache = self._as_sparse_cache(kv_cache) if kv_cache is not None else None
        if extra_cache is not None and extra_sparse_indices is None:
            raise RuntimeError(
                "Compressed sparse MLA decode requires compressed sparse indices."
            )
        if _is_b12x_mxfp8_rows(output):
            assert extra_cache is not None
            assert extra_sparse_indices is not None
            assert positions is not None
            mxfp8_rows: Any = output
            q = q.contiguous()
            fp8_values_base = mxfp8_rows.values.permute(2, 0, 1)
            fp8_scale_mma_base = mxfp8_rows.scale_mma.permute(5, 2, 4, 0, 1, 3).view(
                torch.uint8
            )
            fns = _get_cake_fused_fns()
            assert fns is not None
            decode_swa_idx = swa_indices[:num_decode_tokens]
            decode_extra_idx = extra_sparse_indices[:num_decode_tokens]
            split_kwargs: dict[str, Any] = {}
            if _cake_fused_mxfp8_split_merge_enabled():
                mid_out, mid_lse = _carve_cake_fused_split_scratch(
                    self._get_workspace(q.device),
                    num_tokens=int(q.shape[0]),
                    topk=int(decode_swa_idx.shape[-1]),
                    extra_topk=int(decode_extra_idx.shape[-1]),
                    device=q.device,
                    num_heads=int(q.shape[1]),
                    _split_merge_checked=True,
                )
                if mid_out is not None and mid_lse is not None:
                    split_kwargs["mid_out"] = mid_out
                    split_kwargs["mid_lse"] = mid_lse
            fns[1](
                q=q,
                kv_cache=swa_cache,
                indices=decode_swa_idx,
                extra_kv_cache=extra_cache,
                extra_indices=decode_extra_idx,
                positions=positions[:num_decode_tokens],
                cos_sin_cache=self.rotary_emb.cos_sin_cache,
                fp8_values=fp8_values_base,
                fp8_scale_mma=fp8_scale_mma_base,
                sm_scale=self.scale,
                topk_length=swa_lens[:num_decode_tokens],
                extra_topk_length=(
                    extra_sparse_lengths[:num_decode_tokens]
                    if extra_sparse_lengths is not None
                    else None
                ),
                attn_sink=self.attn_sink,
                token_offset=0,
                total_tokens=int(mxfp8_rows.values.shape[0]),
                **split_kwargs,
            )
            return
        q = self._prepare_query(q, output)
        workspace = self._get_workspace(q.device)
        use_cake = self._can_use_cake_decode(q, swa_cache, extra_cache)
        if use_cake:
            # Cake DSv4.1 mixed-cache decode handles arbitrary batch sizes
            # natively via internal K-chunk splitting, avoiding the 64-row
            # split-K cap of FlashInfer's "sparse" SM120 path.
            backend = "cake"
            kv_cache_format = "fp8_dsv41_fp4_ca"
            row_chunks: Iterable[slice] = (slice(0, num_decode_tokens),)
        else:
            # FlashInfer offers its SM120 split-K decode kernels only up to 64
            # rows; chunking honors VLLM_SPARSE_MLA_SM120_DECODE_CHUNK without
            # host syncs.
            backend = "sparse"
            kv_cache_format = self._kv_cache_format
            row_chunks = sm120_decode_row_chunks(num_decode_tokens)
        for rows in row_chunks:
            flashinfer_trtllm_batch_decode_sparse_mla_dsv4(
                query=q[rows],
                swa_kv_cache=swa_cache,
                workspace_buffer=workspace,
                sparse_indices=swa_indices[rows],
                compressed_kv_cache=extra_cache,
                out=output[rows],
                bmm1_scale=self.scale,
                sinks=self.attn_sink,
                kv_layout="NHD",
                swa_topk_lens=swa_lens[rows],
                extra_sparse_indices=(
                    extra_sparse_indices[rows]
                    if extra_sparse_indices is not None
                    else None
                ),
                extra_sparse_topk_lens=(
                    extra_sparse_lengths[rows]
                    if extra_sparse_lengths is not None
                    else None
                ),
                kv_cache_format=kv_cache_format,
                backend=backend,
            )

    def _forward_prefill(
        self,
        q: torch.Tensor,
        compressed_k_cache: torch.Tensor | None,
        swa_k_cache: torch.Tensor,
        output: torch.Tensor | Any,
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_metadata: "DeepseekSparseSWAMetadata",
        positions: torch.Tensor | None = None,
    ) -> None:
        swa_only = self.compress_ratio == 0

        num_prefills = swa_metadata.num_prefills
        num_decodes = swa_metadata.num_decodes
        num_decode_tokens = swa_metadata.num_decode_tokens
        num_prefill_tokens = swa_metadata.num_prefill_tokens

        query_start_loc_cpu = swa_metadata.query_start_loc_cpu
        assert query_start_loc_cpu is not None
        prefill_token_base = query_start_loc_cpu[num_decodes]

        extra_sparse_indices: torch.Tensor | None = None
        extra_sparse_lengths: torch.Tensor | None = None
        if not swa_only:
            if self.topk_indices_buffer is None:
                raise RuntimeError(
                    "Compressed-layer prefill requires top-k indices from the indexer."
                )
            if attn_metadata is None:
                raise RuntimeError("Compressed-layer prefill metadata is missing.")
            if swa_metadata.token_to_req_indices is None:
                raise RuntimeError(
                    "Compressed-layer prefill request mapping is missing."
                )
            if swa_metadata.is_valid_token is None:
                raise RuntimeError(
                    "Compressed-layer prefill validity metadata is missing."
                )
            # Local indices filled by the index-source layer's indexer, mapped
            # once for every layer of this cache group that reuses them.
            local_topk_indices = dbo_token_rows(self.topk_indices_buffer)[
                num_decode_tokens : num_decode_tokens + num_prefill_tokens
            ]
            prefill_token_slice = slice(
                num_decode_tokens, num_decode_tokens + num_prefill_tokens
            )
            if compressed_k_cache is None:
                raise RuntimeError(
                    "Compressed sparse MLA layers require their KV cache"
                )
            row_span = (
                block_stride_rows(compressed_k_cache)
                if self._uses_inline_row_indexing
                else None
            )
            key = (
                self.index_source_layer_id,
                self.compress_ratio,
                local_topk_indices.data_ptr(),
                num_prefill_tokens,
                row_span,
            )
            cache = attn_metadata.prefill_global_topk
            if key not in cache:
                cache[key] = compute_global_topk_indices_and_lens(
                    local_topk_indices,
                    swa_metadata.token_to_req_indices[prefill_token_slice],
                    attn_metadata.block_table,
                    attn_metadata.block_size // self.compress_ratio,
                    swa_metadata.is_valid_token[prefill_token_slice],
                    row_span=row_span,
                )
            extra_sparse_indices, extra_sparse_lengths = cache[key]

        assert swa_metadata.prefill_swa_indices is not None
        assert swa_metadata.prefill_swa_lens is not None

        is_fused_mxfp8 = _is_b12x_mxfp8_rows(output)
        if is_fused_mxfp8:
            assert positions is not None
            mxfp8_rows: Any = output
            q = q.contiguous()
            fp8_values_base = mxfp8_rows.values.permute(2, 0, 1)
            fp8_scale_mma_base = mxfp8_rows.scale_mma.permute(5, 2, 4, 0, 1, 3).view(
                torch.uint8
            )
            total_tokens = int(mxfp8_rows.values.shape[0])
            cos_sin_cache = self.rotary_emb.cos_sin_cache
            fns = _get_cake_fused_fns()
            assert fns is not None
            fused_decode_fn = fns[1]
        else:
            q = self._prepare_query(q, output)
            fp8_values_base = None
            fp8_scale_mma_base = None
            total_tokens = 0
            cos_sin_cache = None
            fused_decode_fn = None

        swa_kv_paged = self._as_sparse_cache(swa_k_cache)
        extra_kv_paged = (
            self._as_sparse_cache(compressed_k_cache)
            if not swa_only and compressed_k_cache is not None
            else None
        )

        num_chunks = (
            num_prefills + self.PREFILL_CHUNK_SIZE - 1
        ) // self.PREFILL_CHUNK_SIZE
        for chunk_idx in range(num_chunks):
            chunk_start = chunk_idx * self.PREFILL_CHUNK_SIZE
            chunk_end = min(chunk_start + self.PREFILL_CHUNK_SIZE, num_prefills)
            query_start = (
                query_start_loc_cpu[num_decodes + chunk_start] - prefill_token_base
            )
            query_end = (
                query_start_loc_cpu[num_decodes + chunk_end] - prefill_token_base
            )
            if query_end == query_start:
                continue

            extra_sparse_indices_chunk = (
                extra_sparse_indices[query_start:query_end]
                if extra_sparse_indices is not None
                else None
            )
            extra_sparse_lengths_chunk = (
                extra_sparse_lengths[query_start:query_end]
                if extra_sparse_lengths is not None
                else None
            )

            q_chunk = q[query_start:query_end]
            swa_indices_chunk = swa_metadata.prefill_swa_indices[query_start:query_end]
            swa_lens_chunk = swa_metadata.prefill_swa_lens[query_start:query_end]
            if extra_kv_paged is not None and extra_sparse_indices_chunk is None:
                raise RuntimeError(
                    "Compressed sparse MLA prefill requires compressed sparse indices."
                )
            if is_fused_mxfp8:
                assert extra_kv_paged is not None
                assert extra_sparse_indices_chunk is not None
                assert positions is not None
                assert cos_sin_cache is not None
                assert fp8_values_base is not None
                assert fp8_scale_mma_base is not None
                assert fused_decode_fn is not None
                split_kwargs_pf: dict[str, Any] = {}
                if _cake_fused_mxfp8_split_merge_enabled():
                    mid_out, mid_lse = _carve_cake_fused_split_scratch(
                        self._get_workspace(q_chunk.device),
                        num_tokens=int(q_chunk.shape[0]),
                        topk=int(swa_indices_chunk.shape[-1]),
                        extra_topk=int(extra_sparse_indices_chunk.shape[-1]),
                        device=q_chunk.device,
                        num_heads=int(q_chunk.shape[1]),
                        _split_merge_checked=True,
                    )
                    if mid_out is not None and mid_lse is not None:
                        split_kwargs_pf["mid_out"] = mid_out
                        split_kwargs_pf["mid_lse"] = mid_lse
                fused_decode_fn(
                    q=q_chunk,
                    kv_cache=swa_kv_paged,
                    indices=swa_indices_chunk,
                    extra_kv_cache=extra_kv_paged,
                    extra_indices=extra_sparse_indices_chunk,
                    positions=positions[query_start:query_end],
                    cos_sin_cache=cos_sin_cache,
                    fp8_values=fp8_values_base,
                    fp8_scale_mma=fp8_scale_mma_base,
                    sm_scale=self.scale,
                    topk_length=swa_lens_chunk,
                    extra_topk_length=extra_sparse_lengths_chunk,
                    attn_sink=self.attn_sink,
                    token_offset=num_decode_tokens + int(query_start),
                    total_tokens=total_tokens,
                    **split_kwargs_pf,
                )
                continue
            use_cake_prefill = self._can_use_cake_prefill(
                q_chunk,
                swa_kv_paged,
                extra_kv_paged,
                swa_indices_chunk,
                extra_sparse_indices_chunk,
            )
            flashinfer_trtllm_batch_decode_sparse_mla_dsv4(
                query=q_chunk,
                swa_kv_cache=swa_kv_paged,
                workspace_buffer=self._get_workspace(q.device),
                sparse_indices=swa_indices_chunk,
                compressed_kv_cache=extra_kv_paged,
                out=output[query_start:query_end],
                bmm1_scale=self.scale,
                sinks=self.attn_sink,
                kv_layout="NHD",
                swa_topk_lens=swa_lens_chunk,
                extra_sparse_indices=extra_sparse_indices_chunk,
                extra_sparse_topk_lens=extra_sparse_lengths_chunk,
                kv_cache_format=(
                    "fp8_dsv41_fp4_ca" if use_cake_prefill else self._kv_cache_format
                ),
                backend="cake" if use_cake_prefill else "sparse",
            )
