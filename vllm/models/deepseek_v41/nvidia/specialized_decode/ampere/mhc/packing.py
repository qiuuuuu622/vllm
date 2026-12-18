# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
"""Packing of the mHC projection weights for the MMA kernels."""

import weakref
import torch
from .common import (
    COEF_WARPS,
    HC,
    MIXES,
    MMA_N_TILES,
    MMA_SLICE,
)
from .kernels import (
    _mhc_coeff_mode,
    _mhc_coeff_p2_bf16_1x,
    _mhc_coeff_p2_flags,
    _mhc_coeff_p2_slices,
)


# Weakref-guarded cache for lazily pre-packed static `fn` weights:
#   key: (device_index, data_ptr, shape, slice_cols)
#   val: (weakref.ref(fn), fn._version, packed_int32_tensor)
_FN_PACKED_CACHE: dict[
    tuple[int, int, tuple[int, ...], int],
    tuple[weakref.ReferenceType[torch.Tensor], int, torch.Tensor],
] = {}


def pack_mhc_fn(fn: torch.Tensor, slice_cols: int = MMA_SLICE) -> torch.Tensor:
    """Pre-pack static FP32 `fn` `[24, 4 * hidden]` into exact `mma.sync`
    m16n8k16 B-fragment `(hi0, hi1, lo0, lo1)` layout `[ctas, 8, k_tiles, 3, 32, 4]`
    (int32/uint32 words, identical byte footprint `1.97 MB` at `hidden=5120`,
    zero precision loss vs `CoefficientsMma`)."""
    assert fn.ndim == 2 and fn.shape[0] == MIXES and fn.dtype == torch.float32
    assert slice_cols in (32, 64, MMA_SLICE, 256)
    assert fn.shape[1] % (HC * slice_cols) == 0
    hidden = fn.shape[1] // HC
    ctas = hidden // slice_cols
    warp_k = slice_cols // 2
    k_tiles = warp_k // 16

    fn_c = fn.contiguous()
    hi_bf16 = fn_c.to(torch.bfloat16)
    lo_bf16 = (fn_c - hi_bf16.float()).to(torch.bfloat16)
    hi_u32 = hi_bf16.view(torch.int32)
    lo_u32 = lo_bf16.view(torch.int32)

    shape_8d = (MMA_N_TILES, 8, HC, ctas, 2, k_tiles, 2, 4)
    hi_8d = hi_u32.view(shape_8d)
    lo_8d = lo_u32.view(shape_8d)
    # [term=2, nt=3, g=8, stream=4, cta, half=2, kt, w=2, t=4]
    # -> [cta, stream, half, kt, nt, g, t, term, w]
    # == [cta, warp=8, kt, nt=3, lane=32, (hi0, hi1, lo0, lo1)]
    packed = torch.stack((hi_8d, lo_8d), dim=0)
    packed = packed.permute(4, 3, 5, 6, 1, 2, 8, 0, 7).contiguous()
    return packed.view(ctas, COEF_WARPS, k_tiles, MMA_N_TILES, 32, 4)


_FN_PACKED_BF16_CACHE: dict[
    tuple[int, int, tuple[int, ...], int],
    tuple[weakref.ReferenceType[torch.Tensor], int, torch.Tensor],
] = {}


def pack_mhc_fn_bf16(fn: torch.Tensor, slice_cols: int = MMA_SLICE) -> torch.Tensor:
    """Pre-pack static FP32 `fn` `[24, 4 * hidden]` into single-BF16 `mma.sync`
    m16n8k16 B-fragment `(hi0, hi1)` layout `[ctas, 8, k_tiles, 3, 32, 2]`
    (int32/uint32 words, `0.98 MB` at `hidden=5120`, bit-exact to
    `pack_mhc_fn(fn, slice_cols)[..., :2]`)."""
    assert fn.ndim == 2 and fn.shape[0] == MIXES and fn.dtype == torch.float32
    assert slice_cols in (32, 64, MMA_SLICE, 256)
    assert fn.shape[1] % (HC * slice_cols) == 0
    hidden = fn.shape[1] // HC
    ctas = hidden // slice_cols
    warp_k = slice_cols // 2
    k_tiles = warp_k // 16

    hi_u32 = fn.contiguous().to(torch.bfloat16).view(torch.int32)
    shape_8d = (MMA_N_TILES, 8, HC, ctas, 2, k_tiles, 2, 4)
    hi_8d = hi_u32.view(shape_8d)
    # [nt=3, g=8, stream=4, cta, half=2, kt, w=2, t=4]
    # -> [cta, stream, half, kt, nt, g, t, w]
    # == [cta, warp=8, kt, nt=3, lane=32, (hi0, hi1)]
    packed = hi_8d.permute(3, 2, 4, 5, 0, 1, 7, 6).contiguous()
    return packed.view(ctas, COEF_WARPS, k_tiles, MMA_N_TILES, 32, 2)


def _get_or_pack_mhc_fn_bf16(
    fn: torch.Tensor, slice_cols: int
) -> tuple[torch.Tensor | None, bool]:
    """Return `(packed_fn_bf16, newly_packed)` from the weakref/version cache."""
    dev_idx = -1 if fn.device.index is None else int(fn.device.index)
    key = (dev_idx, int(fn.data_ptr()), tuple(fn.shape), int(slice_cols))
    ver = int(getattr(fn, "_version", 0))
    entry = _FN_PACKED_BF16_CACHE.get(key)
    if entry is not None:
        ref, cached_ver, packed = entry
        if ref() is fn and cached_ver == ver:
            return packed, False
        _FN_PACKED_BF16_CACHE.pop(key, None)
    if fn.is_cuda and torch.cuda.is_current_stream_capturing():
        return None, False
    packed = pack_mhc_fn_bf16(fn, slice_cols)

    def _evict(_dead_ref, _key=key):
        cur = _FN_PACKED_BF16_CACHE.get(_key)
        if cur is not None and cur[0] is _dead_ref:
            _FN_PACKED_BF16_CACHE.pop(_key, None)

    _FN_PACKED_BF16_CACHE[key] = (weakref.ref(fn, _evict), ver, packed)
    return packed, True


def clear_fn_packed_cache() -> None:
    """Clear cached pre-packed `fn` weights (for tests and benchmarks)."""
    _FN_PACKED_CACHE.clear()
    _FN_PACKED_BF16_CACHE.clear()


def _get_or_pack_mhc_fn(
    fn: torch.Tensor, slice_cols: int
) -> tuple[torch.Tensor | None, bool]:
    """Return `(packed_fn, newly_packed)` from the weakref/version-validated cache.

    Never allocates or mutates cache while CUDA Graph capture is active (returns
    `(None, False)` on capture-time miss so caller falls back to unpacked P2).
    """
    dev_idx = -1 if fn.device.index is None else int(fn.device.index)
    key = (dev_idx, int(fn.data_ptr()), tuple(fn.shape), int(slice_cols))
    ver = int(getattr(fn, "_version", 0))
    entry = _FN_PACKED_CACHE.get(key)
    if entry is not None:
        ref, cached_ver, packed = entry
        if ref() is fn and cached_ver == ver:
            return packed, False
        _FN_PACKED_CACHE.pop(key, None)
    if fn.is_cuda and torch.cuda.is_current_stream_capturing():
        return None, False
    packed = pack_mhc_fn(fn, slice_cols)

    def _evict(_dead_ref, _key=key):
        cur = _FN_PACKED_CACHE.get(_key)
        if cur is not None and cur[0] is _dead_ref:
            _FN_PACKED_CACHE.pop(_key, None)

    _FN_PACKED_CACHE[key] = (weakref.ref(fn, _evict), ver, packed)
    return packed, True


def prepack_mhc_fn(
    fn: torch.Tensor,
    slice_cols: int | None = None,
    *,
    bf16_1x: bool | None = None,
) -> torch.Tensor | None:
    """Eagerly pre-pack `fn` into the P2 cache (optional; otherwise lazy on warmup).

    For dynamic `p2_prepack[_bf16]_auto` modes (`slice_cols is None`), packs
    all active slice widths `(32, 64, 128)` up front so CUDA graph captures
    never miss the cache across any batch-size bucket.
    """
    if slice_cols is None:
        mode = _mhc_coeff_mode()
        is_p2, use_prepack = _mhc_coeff_p2_flags(mode)
        if not (is_p2 and use_prepack):
            return None
        use_bf16 = _mhc_coeff_p2_bf16_1x(mode) if bf16_1x is None else bf16_1x
        packer = _get_or_pack_mhc_fn_bf16 if use_bf16 else _get_or_pack_mhc_fn
        last: torch.Tensor | None = None
        for sc in _mhc_coeff_p2_slices(mode):
            if fn.ndim == 2 and fn.shape[1] % (HC * sc) == 0:
                last, _ = packer(fn, sc)
        return last
    use_bf16 = False if bf16_1x is None else bf16_1x
    packer = _get_or_pack_mhc_fn_bf16 if use_bf16 else _get_or_pack_mhc_fn
    packed, _ = packer(fn, slice_cols)
    return packed
