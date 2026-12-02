# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 small-M W8A8 FP8 per-token / per-channel Split-K GEMM dispatch.

Directly reads the column-major `[K, N]` FP8 weight (`[N, K]` row-major) with
zero weight repacking or extra VRAM, selecting an occupancy-balanced Split-K
configuration per `(N, K, x_tiles)` bucket.
"""

from __future__ import annotations

from functools import cache

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64
from cutlass.cute.runtime import make_fake_stream

import vllm.envs as envs
from vllm.platforms import current_platform
from vllm.utils.torch_utils import current_stream

from ._fp8_ptpc_kernel import K_TILE, TILE_M, TILE_N, Fp8PtpcGemm, PtpcConfig

MAX_ROWS_DEFAULT = 32
MAX_ROWS_NO_SPLIT = 48
MAX_ROWS_WIDE = 64
WIDE_DIM_THRESHOLD = 8192
DEFAULT_COUNTERS = 4096

_SEEN_SHAPES: set[tuple[int, int, int, torch.dtype, bool]] = set()
_SM120_SUPPORTED: bool | None = None


@cache
def _device_limits(device_index: int) -> tuple[int, int]:
    props = torch.cuda.get_device_properties(device_index)
    smem = props.shared_memory_per_block_optin  # type: ignore[attr-defined]
    return props.multi_processor_count, smem


@cache
def default_config(
    n: int, k: int, x_tiles: int, device_index: int
) -> PtpcConfig | None:
    """Select an occupancy-balanced Split-K config for `(n, k, x_tiles)`."""
    sms, smem_limit = _device_limits(device_index)
    rows = x_tiles * TILE_M
    candidates: list[tuple[bool, float, PtpcConfig]] = []
    for warps_n in (1, 2, 4):
        for warps_k in (2, 4):
            warps = warps_n * warps_k
            if warps < 4 or warps > 8:
                continue
            for b_tiles_n in (1, 2):
                cta_n = warps_n * b_tiles_n * TILE_N
                cta_k = warps_k * K_TILE
                if n % cta_n != 0 or k % cta_k != 0:
                    continue
                n_blocks = n // cta_n
                for splits in (1, 2, 3, 4):
                    if k % (splits * cta_k) != 0:
                        continue
                    k_iters = k // (splits * cta_k)
                    if k_iters < 2:
                        continue
                    cfg = PtpcConfig(
                        warps_n, warps_k, splits, stages=3, b_tiles_n=b_tiles_n
                    )
                    kernel = Fp8PtpcGemm(n, k, x_tiles, cfg)
                    smem = kernel.smem_bytes()
                    if smem > smem_limit:
                        continue
                    est_regs = 40 + 6 * b_tiles_n * x_tiles
                    regs_per_cta = ((est_regs + 7) // 8 * 8) * kernel.threads
                    ctas_per_sm = min(
                        smem_limit // max(smem, 1),
                        1536 // kernel.threads,
                        65536 // max(regs_per_cta, 1),
                        4,
                    )
                    if ctas_per_sm < 1:
                        continue
                    total_ctas = n_blocks * splits
                    slots = sms * min(ctas_per_sm, 3)
                    waves = -(-total_ctas // slots)
                    active_ctas = min(total_ctas, slots)
                    occ_factor = max(1.0, (2.0 * sms) / max(active_ctas, 1))
                    wave_factor = 1.0 + 0.35 * (waves * active_ctas / total_ctas - 1.0)
                    total_work = (
                        n * k
                        + 0.25 * n_blocks * rows * k
                        + (n_blocks * k // cta_k) * 4096
                    )
                    split_cost = (
                        (splits * rows * n * 16 + total_ctas * 24576)
                        if splits > 1
                        else 0
                    )
                    cost = occ_factor * wave_factor * total_work + split_cost
                    good_grid = sms <= total_ctas <= 4 * sms
                    candidates.append((not good_grid, cost, cfg))
    if not candidates:
        return None
    return min(candidates, key=lambda item: (item[0], item[1]))[2]


@cache
def _compile_kernel(
    device_index: int,
    n: int,
    k: int,
    x_tiles: int,
    cfg: PtpcConfig,
    is_bf16: bool,
    has_bias: bool,
    pdl: bool,
):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            Fp8PtpcGemm(
                n,
                k,
                x_tiles,
                cfg,
                is_bf16=is_bf16,
                has_bias=has_bias,
                pdl=pdl,
            ),
            *(Int64(0),) * 8,
            *(Int32(1),) * 5,
            make_fake_stream(),
        )


@cache
def _default_counters(device_index: int) -> torch.Tensor:
    return torch.zeros(
        DEFAULT_COUNTERS, dtype=torch.int32, device=f"cuda:{device_index}"
    )


def is_fp8_ptpc_gemm_supported() -> bool:
    global _SM120_SUPPORTED
    if _SM120_SUPPORTED is None:
        _SM120_SUPPORTED = (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
        )
    return _SM120_SUPPORTED


def max_rows_for_shape(n: int, k: int) -> int:
    if n >= WIDE_DIM_THRESHOLD or k >= WIDE_DIM_THRESHOLD:
        return MAX_ROWS_WIDE
    if n >= 4096 and k <= 2048:
        return MAX_ROWS_NO_SPLIT
    return MAX_ROWS_DEFAULT


def can_use_fp8_ptpc_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> bool:
    if not is_fp8_ptpc_gemm_supported() or envs.VLLM_BATCH_INVARIANT:
        return False
    if (
        a.dtype != torch.float8_e4m3fn
        or b.dtype != torch.float8_e4m3fn
        or scale_a.dtype != torch.float32
        or scale_b.dtype != torch.float32
        or out_dtype not in (torch.bfloat16, torch.float16)
    ):
        return False
    m, k = a.shape
    bk, n = b.shape
    if bk != k or m <= 0 or m > max_rows_for_shape(n, k):
        return False
    if n % TILE_N != 0 or k % (2 * K_TILE) != 0:
        return False
    if (
        a.stride(1) != 1
        or a.stride(0) % 16 != 0
        or a.data_ptr() % 16 != 0
        or b.stride(0) != 1
        or b.stride(1) != k
        or b.data_ptr() % 16 != 0
        or not scale_a.is_contiguous()
        or not scale_b.is_contiguous()
        or (scale_b.numel() > 1 and scale_b.data_ptr() % 16 != 0)
    ):
        return False
    if bias is not None and (
        bias.dtype != out_dtype
        or bias.numel() != n
        or not bias.is_contiguous()
        or bias.data_ptr() % 8 != 0
    ):
        return False
    x_tiles = (m + TILE_M - 1) // TILE_M
    return default_config(n, k, x_tiles, a.device.index) is not None


def fp8_ptpc_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
    counters: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run SM120 small-M W8A8 FP8 Split-K GEMM on column-major `b [K, N]`."""
    m, k = a.shape
    n = b.shape[1]
    dev_idx = a.device.index
    x_tiles = (m + TILE_M - 1) // TILE_M
    cfg = default_config(n, k, x_tiles, dev_idx)
    assert cfg is not None
    is_bf16 = out_dtype == torch.bfloat16
    has_bias = bias is not None
    pdl = current_platform.is_arch_support_pdl()
    _SEEN_SHAPES.add((dev_idx, n, k, out_dtype, has_bias))

    kernel = _compile_kernel(dev_idx, n, k, x_tiles, cfg, is_bf16, has_bias, pdl)
    out = torch.empty((m, n), dtype=out_dtype, device=a.device)
    if counters is None:
        n_blocks = n // (cfg.warps_n * cfg.b_tiles_n * TILE_N)
        counters = (
            _default_counters(dev_idx)
            if n_blocks <= DEFAULT_COUNTERS
            else torch.zeros(n_blocks, dtype=torch.int32, device=a.device)
        )
    partials_elems = cfg.splits * x_tiles * TILE_M * n if cfg.splits > 1 else 0
    partials = torch.empty(partials_elems, dtype=torch.float32, device=a.device)

    kernel(
        Int64(a.data_ptr()),
        Int64(b.data_ptr()),
        Int64(scale_a.data_ptr()),
        Int64(scale_b.data_ptr()),
        Int64(bias.data_ptr() if bias is not None else 0),
        Int64(out.data_ptr()),
        Int64(partials.data_ptr()),
        Int64(counters.data_ptr()),
        Int32(m),
        Int32(a.stride(0)),
        Int32(out.stride(0)),
        Int32(1 if scale_a.numel() > 1 else 0),
        Int32(1 if scale_b.numel() > 1 else 0),
        cuda.CUstream(current_stream().cuda_stream),
    )
    return out


def warm_fp8_ptpc_gemm_rows() -> int:
    """Compile every `x_tiles` bucket for every `(n, k, out_dtype, has_bias)` seen."""
    if not _SEEN_SHAPES:
        return 0
    before = _compile_kernel.cache_info().currsize
    pdl = current_platform.is_arch_support_pdl()
    for dev_idx, n, k, out_dtype, has_bias in sorted(
        _SEEN_SHAPES, key=lambda x: (x[0], x[1], x[2], str(x[3]), x[4])
    ):
        max_xt = max_rows_for_shape(n, k) // TILE_M
        is_bf16 = out_dtype == torch.bfloat16
        for xt in range(1, max_xt + 1):
            cfg = default_config(n, k, xt, dev_idx)
            if cfg is not None:
                _compile_kernel(dev_idx, n, k, xt, cfg, is_bf16, has_bias, pdl)
    return _compile_kernel.cache_info().currsize - before
