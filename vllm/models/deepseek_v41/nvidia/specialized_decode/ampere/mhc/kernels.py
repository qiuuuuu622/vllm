# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
"""Compiled-kernel caches, scratch buffers, launch plans and the zero-alloc launcher."""

import ctypes
import threading
from collections.abc import Callable
from functools import cache
from typing import Any
import cuda.bindings.driver as cuda
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from cutlass.cute.runtime import make_fake_stream
import vllm.envs as envs
from vllm.platforms import current_platform
from .common import (
    HC,
    MAX_ROW_GROUPS,
    MMA_SLICE,
    MMA_SM12X_CTAS_PER_SM,
    QUANT_NONE,
    ROW_GROUP,
    STATS,
    VEC,
    _post_collapse_min_blocks,
)
from .post import (
    PostCollapse,
    PostCollapseV2Prefetch,
    PostCollapseV2PrefetchExtras,
    PostOnlyV2Prefetch,
    PostOnlyV2PrefetchExtras,
)
from .coefficients import (
    Coefficients,
)
from .coefficients_mma import (
    CoefficientsMma,
    CoefficientsMmaAtomic,
)
from .stats import (
    StatsFinish,
    StatsFinishV2,
)
from .coefficients_p2 import (
    CoefficientsMmaP2,
    P2_ACCUM_GROUP_FLOATS,
    P2_COUNTER_STRIDE_I32,
)
from .prefill_fused import (
    CollapseNormStatsFinish,
    PostPrenormFusedMma,
    PostPrenormFusedMmaExtras,
)


def _fake_stream():
    """A placeholder stream for compilation."""
    return make_fake_stream()


@cache
def _post_collapse_kernel(
    device_index: int,
    hidden: int,
    has_post: bool,
    write_aux: bool,
    vecs_per_thread: int = 1,
    quant_mode: int = QUANT_NONE,
    min_blocks: int | None = None,
):
    """`PostCollapse` compiled for a device and variant."""
    resolved_min_blocks = (
        _post_collapse_min_blocks(
            vecs_per_thread, hidden // (vecs_per_thread * VEC), quant_mode
        )
        if min_blocks is None
        else min_blocks
    )
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            PostCollapse(
                hidden,
                has_post,
                write_aux,
                vecs_per_thread=vecs_per_thread,
                quant_mode=quant_mode,
                min_blocks=resolved_min_blocks,
            ),
            *(Int64(0),) * 5,
            Int32(4),
            *(Int64(0),) * 7,
            Int32(1),
            Int32(1),
            Float32(1e-6),
            _fake_stream(),
        )


@cache
def _coefficients_kernel(device_index: int, hidden: int, streams: int, has_post: bool):
    """`Coefficients` compiled for a device and variant."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            Coefficients(hidden, streams, has_post),
            *(Int64(0),) * 12,
            Int32(1),
            *(Float32(1e-6),) * 4,
            Int32(20),
            _fake_stream(),
        )


@cache
def _coefficients_mma_kernel(
    device_index: int,
    hidden: int,
    has_post: bool,
    slice_cols: int = MMA_SLICE,
):
    """`CoefficientsMma` compiled for a device, variant and slice width."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            CoefficientsMma(hidden, has_post, slice_cols=slice_cols),
            *(Int64(0),) * 12,
            Int32(1),
            Int32(1),
            *(Float32(1e-6),) * 4,
            Int32(20),
            _fake_stream(),
        )


def _mhc_post_v2_prefetch_enabled() -> bool:
    return bool(
        envs.VLLM_DSV41_MHC_POST_V2_PREFETCH
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
    )


def _mhc_post_v2_prefetch_full_m_enabled() -> bool:
    return bool(
        envs.VLLM_DSV41_MHC_POST_V2_PREFETCH_FULL_M
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
    )


def _mhc_post_cute_enabled() -> bool:
    return bool(
        envs.VLLM_DSV41_MHC_POST_CUTE
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
    )


@cache
def _post_only_v2_prefetch_kernel(
    device_index: int,
    hidden: int,
    write_aux: bool = False,
):
    """D24 SM120 `PostOnlyV2Prefetch` (`min_blocks=2`, zero smem)."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            PostOnlyV2Prefetch(
                hidden,
                min_blocks=2,
                write_aux=write_aux,
            ),
            *(Int64(0),) * 6,
            Int32(1),
            _fake_stream(),
        )


@cache
def _post_only_v2_prefetch_extras_kernel(
    device_index: int,
    hidden: int,
    num_x_extras: int,
    write_aux: bool = False,
):
    """SM120 `PostOnlyV2PrefetchExtras` fusing 1 or 2 BF16 extra inputs."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            PostOnlyV2PrefetchExtras(
                hidden,
                num_x_extras=num_x_extras,
                min_blocks=2,
                write_aux=write_aux,
            ),
            *(Int64(0),) * 8,
            Int32(1),
            _fake_stream(),
        )


@cache
def _post_collapse_v2_prefetch_kernel(
    device_index: int,
    hidden: int,
    quant_mode: int = QUANT_NONE,
    write_aux: bool = False,
    write_residual: bool = True,
):
    """D21/D23/D28 SM120 `PostCollapseV2Prefetch` (`has_post=True`, `min_blocks=2`)."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            PostCollapseV2Prefetch(
                hidden,
                quant_mode=quant_mode,
                min_blocks=2,
                write_aux=write_aux,
                write_residual=write_residual,
            ),
            *(Int64(0),) * 5,
            Int32(4),
            *(Int64(0),) * 7,
            Int32(1),
            Int32(1),
            Float32(1e-6),
            _fake_stream(),
        )


@cache
def _post_collapse_v2_prefetch_extras_kernel(
    device_index: int,
    hidden: int,
    num_x_extras: int,
    quant_mode: int = QUANT_NONE,
    write_aux: bool = False,
    write_residual: bool = True,
):
    """SM120 `PostCollapseV2PrefetchExtras` fusing 1 or 2 BF16 extra inputs."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            PostCollapseV2PrefetchExtras(
                hidden,
                num_x_extras=num_x_extras,
                quant_mode=quant_mode,
                min_blocks=2,
                write_aux=write_aux,
                write_residual=write_residual,
            ),
            *(Int64(0),) * 7,
            Int32(4),
            *(Int64(0),) * 7,
            Int32(1),
            Int32(1),
            Float32(1e-6),
            _fake_stream(),
        )


@cache
def _stats_finish_kernel(device_index: int):
    """`StatsFinish` compiled once per device (runtime `rows`, `n_splits`,
    `rms_numel`)."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            StatsFinish(),
            *(Int64(0),) * 7,
            Int32(1),
            Int32(1),
            Int32(1),
            *(Float32(1e-6),) * 4,
            Int32(20),
            _fake_stream(),
        )


@cache
def _stats_finish_v2_kernel(device_index: int):
    """D21 SM120 `StatsFinishV2(row_group=4, min_blocks=8)` compiled once per
    device."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            StatsFinishV2(row_group=4, min_blocks=8),
            *(Int64(0),) * 7,
            Int32(1),
            Int32(1),
            Int32(1),
            *(Float32(1e-6),) * 4,
            Int32(20),
            _fake_stream(),
        )


def _address(tensor: torch.Tensor | None) -> Int64:
    """A tensor's device address as a kernel argument (0 for None)."""
    return Int64(0 if tensor is None else tensor.data_ptr())


def _validate_x_extras(
    x: torch.Tensor, x_extras: tuple[torch.Tensor, ...]
) -> tuple[int, int, int]:
    """Validate 1 or 2 contiguous BF16 extra inputs matching `x` and return
    `(count, ptr1, ptr2)`."""
    n = len(x_extras)
    assert 1 <= n <= 2, f"x_extras supports 1 or 2 tensors, got {n}"
    for extra in x_extras:
        assert (
            extra.shape == x.shape
            and extra.dtype == torch.bfloat16
            and extra.device == x.device
            and extra.is_contiguous()
        )
    ptr1 = int(x_extras[0].data_ptr())
    ptr2 = int(x_extras[1].data_ptr()) if n == 2 else 0
    return n, ptr1, ptr2


@cache
def _counters(device_index: int) -> torch.Tensor:
    """The per-device ticket counters of `Coefficients`, zeroed once."""
    return torch.zeros(
        MAX_ROW_GROUPS, dtype=torch.int32, device=torch.device("cuda", device_index)
    )


_P2_AUTO_SLICES = (32, 64, MMA_SLICE)

_P2_UNPACKED_MODES = ("p2", "p2_s32", "p2_s64")

_P2_PREPACK_HILO_MODES = (
    "p2_prepack",
    "p2_prepack_s32",
    "p2_prepack_s64",
    "p2_prepack_s256",
    "p2_prepack_auto",
)

_P2_PREPACK_BF16_MODES = (
    "p2_prepack_bf16",
    "p2_prepack_bf16_s32",
    "p2_prepack_bf16_s64",
    "p2_prepack_bf16_s256",
    "p2_prepack_bf16_auto",
)

_P2_AUTO_MODES = ("p2_prepack_auto", "p2_prepack_bf16_auto")


def _mhc_coeff_mode() -> str:
    """Resolve `VLLM_DSV41_MHC_COEFF_MMA` mode:
    - "off" (default "0"): untouched stock path
    - "s64" ("1"/"s64"): Phase 1 CoefficientsMmaAtomic(slice_cols=64)
    - "s32": Phase 1 CoefficientsMmaAtomic(slice_cols=32)
    - "s128": Phase 1 CoefficientsMmaAtomic(slice_cols=128)
    - "mt_only": stock CoefficientsMma(slice_cols=128) with raised m_tiles cap
    - "p2" ("p2_s128"): Phase 2 Win 2A CoefficientsMmaP2(slice_cols=128, prepacked=False)
    - "p2_s64": Phase 2 Win 2A CoefficientsMmaP2(slice_cols=64, prepacked=False)
    - "p2_s32": Phase 2 Win 2A CoefficientsMmaP2(slice_cols=32, prepacked=False)
    - "p2_prepack" ("p2_prepack_s128"): Phase 2 Win 2B CoefficientsMmaP2(slice_cols=128, prepacked=True)
    - "p2_prepack_s64": Phase 2 Win 2B CoefficientsMmaP2(slice_cols=64, prepacked=True)
    - "p2_prepack_s32": Phase 2 Win 2B CoefficientsMmaP2(slice_cols=32, prepacked=True)
    - "p2_prepack_s256": Phase 2 Win 2B CoefficientsMmaP2(slice_cols=256, prepacked=True)
    - "p2_prepack_auto": dynamic slice (g<=1: 32, 2<=g<=4: 64, g>4: 128)
    - "p2_prepack_bf16" ("p2_prepack_bf16_s128"): single-BF16 prepacked (0.98 MB), slice_cols=128
    - "p2_prepack_bf16_s64": single-BF16 prepacked, slice_cols=64
    - "p2_prepack_bf16_s32": single-BF16 prepacked (0.98 MB, 160 CTAs), slice_cols=32
    - "p2_prepack_bf16_s256": single-BF16 prepacked, slice_cols=256
    - "p2_prepack_bf16_auto": single-BF16 prepacked dynamic slice (g<=1: 32, 2<=g<=4: 64, g>4: 128)
    """
    raw = envs.VLLM_DSV41_MHC_COEFF_MMA.lower()
    if not raw or raw in ("0", "false", "no", "off"):
        return "off"
    if raw in ("1", "true", "yes", "on", "s64"):
        return "s64"
    if raw in ("p2", "p2_s128"):
        return "p2"
    if raw in ("p2_prepack", "p2_prepack_s128"):
        return "p2_prepack"
    if raw in ("p2_prepack_bf16", "p2_prepack_bf16_s128"):
        return "p2_prepack_bf16"
    if raw in (
        "s32",
        "s128",
        "mt_only",
        *_P2_UNPACKED_MODES,
        *_P2_PREPACK_HILO_MODES,
        *_P2_PREPACK_BF16_MODES,
    ):
        return raw
    raise ValueError(
        f"Unknown VLLM_DSV41_MHC_COEFF_MMA={raw!r}; expected "
        "0|1|s64|s32|s128|mt_only|p2|p2_s32|p2_s64|p2_prepack|p2_prepack_s32|"
        "p2_prepack_s64|p2_prepack_s256|p2_prepack_auto|p2_prepack_bf16|"
        "p2_prepack_bf16_s32|p2_prepack_bf16_s64|p2_prepack_bf16_s256|"
        "p2_prepack_bf16_auto"
    )


def _mhc_coeff_p2_flags(mode: str) -> tuple[bool, bool]:
    """Return `(is_p2, use_prepack)` for a resolved `VLLM_DSV41_MHC_COEFF_MMA` mode."""
    if mode in _P2_UNPACKED_MODES:
        return True, False
    if mode in _P2_PREPACK_HILO_MODES or mode in _P2_PREPACK_BF16_MODES:
        return True, True
    return False, False


def _mhc_coeff_p2_bf16_1x(mode: str) -> bool:
    """Whether `mode` uses single-BF16 (`0.98 MB`) prepacked weights in P2."""
    return mode in _P2_PREPACK_BF16_MODES


def _mhc_coeff_p2_is_auto(mode: str) -> bool:
    """Whether `mode` dynamically selects `slice_cols` by row-group count."""
    return mode in _P2_AUTO_MODES


def _mhc_coeff_slice_for_groups(mode: str, groups: int) -> int:
    """Resolve `slice_cols` for `mode` and row-group count `groups`."""
    if mode in _P2_AUTO_MODES:
        if groups <= 1:
            return 32
        if groups <= 4:
            return 64
        return MMA_SLICE
    return {
        "s32": 32,
        "s64": 64,
        "s128": 128,
        "mt_only": 128,
        "p2": 128,
        "p2_s32": 32,
        "p2_s64": 64,
        "p2_prepack": 128,
        "p2_prepack_s32": 32,
        "p2_prepack_s64": 64,
        "p2_prepack_s256": 256,
        "p2_prepack_bf16": 128,
        "p2_prepack_bf16_s32": 32,
        "p2_prepack_bf16_s64": 64,
        "p2_prepack_bf16_s256": 256,
    }[mode]


def _mhc_coeff_p2_slices(mode: str) -> tuple[int, ...]:
    """All `slice_cols` values a P2 mode may dispatch at runtime."""
    if mode in _P2_AUTO_MODES:
        return _P2_AUTO_SLICES
    return (_mhc_coeff_slice_for_groups(mode, 1),)


def _mhc_coeff_max_m_tiles(mode: str, slice_cols: int | None = None) -> int:
    raw = envs.VLLM_DSV41_MHC_COEFF_MAX_M_TILES
    if raw >= 0:
        return raw
    if mode in _P2_AUTO_MODES:
        sc = MMA_SLICE if slice_cols is None else slice_cols
        return {32: 4, 64: 8, MMA_SLICE: 4}.get(sc, 4)
    return {
        "s64": 4,
        "s32": 2,
        "s128": 4,
        "mt_only": 7,
        "p2": 4,
        "p2_s32": 4,
        "p2_s64": 4,
        "p2_prepack": 4,
        "p2_prepack_s32": 4,
        "p2_prepack_s64": 8,
        "p2_prepack_s256": 12,
        "p2_prepack_bf16": 4,
        "p2_prepack_bf16_s32": 4,
        "p2_prepack_bf16_s64": 8,
        "p2_prepack_bf16_s256": 12,
    }.get(mode, 4)


def _mhc_coeff_plan(
    device_index: int,
    hidden: int,
    groups: int,
    *,
    is_sm12x: bool | None = None,
    sm_count: int | None = None,
    max_m_tiles_override: int | None = None,
) -> tuple[bool, int, int]:
    """Return `(use_atomic, slice_cols, m_tiles)` for D20 SM120 mHC mode.

    When `VLLM_DSV41_MHC_COEFF_MMA` is disabled or hardware is non-SM12x,
    returns `(False, 0, 0)` to signal the untouched stock path.
    """
    mode = _mhc_coeff_mode()
    if mode == "off":
        return False, 0, 0
    if is_sm12x is None:
        is_sm12x = (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
        )
    if not is_sm12x:
        return False, 0, 0
    use_atomic = mode != "mt_only"
    is_p2 = mode.startswith("p2")
    slice_cols = _mhc_coeff_slice_for_groups(mode, groups)
    if hidden % slice_cols != 0:
        return False, 0, 0
    if groups <= 1:
        return use_atomic, slice_cols, 1
    k_ctas = hidden // slice_cols
    sms = _sm_count(device_index) if sm_count is None else sm_count
    if is_p2:
        ctas_per_sm = 4 if slice_cols <= 64 else (3 if slice_cols == 128 else 2)
    else:
        ctas_per_sm = 4 if (use_atomic and slice_cols <= 64) else MMA_SM12X_CTAS_PER_SM
    hw_cap = max(1, (ctas_per_sm * sms) // k_ctas)
    cfg_cap = (
        max_m_tiles_override
        if max_m_tiles_override is not None
        else _mhc_coeff_max_m_tiles(mode, slice_cols)
    )
    target = hw_cap if cfg_cap == 0 else min(hw_cap, cfg_cap)
    target = max(1, min(target, groups))
    max_per_tile = (groups + target - 1) // target
    m_tiles = (groups + max_per_tile - 1) // max_per_tile
    return use_atomic, slice_cols, m_tiles


@cache
def _coefficients_mma_atomic_kernel(
    device_index: int,
    hidden: int,
    has_post: bool,
    slice_cols: int = 64,
):
    """`CoefficientsMmaAtomic` compiled for a device, variant and slice width."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            CoefficientsMmaAtomic(hidden, has_post, slice_cols=slice_cols),
            *(Int64(0),) * 12,
            Int32(1),
            Int32(1),
            *(Float32(1e-6),) * 4,
            Int32(20),
            _fake_stream(),
        )


@cache
def _coefficients_mma_p2_kernel(
    device_index: int,
    hidden: int,
    has_post: bool,
    slice_cols: int = MMA_SLICE,
    prepacked: bool = False,
    use_pdl: bool = False,
    bf16_1x: bool = False,
):
    """`CoefficientsMmaP2` compiled for a device, variant, slice width & packing mode."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            CoefficientsMmaP2(
                hidden,
                has_post,
                slice_cols=slice_cols,
                prepacked=prepacked,
                use_pdl=use_pdl,
                bf16_1x=bf16_1x,
            ),
            *(Int64(0),) * 12,
            Int32(1),
            Int32(1),
            *(Float32(1e-6),) * 4,
            Int32(20),
            _fake_stream(),
        )


PREFILL_MHC_MODES = ("off", "fused", "fused_hilo", "tail_p2")

FUSED_MAX_ROWS = 1536

FUSED_MAX_ROW_GROUPS = FUSED_MAX_ROWS // ROW_GROUP

FUSED_MAX_ROWS_CEILING = 2048

TAIL_P2_MAX_ROWS = 768

FUSED_MIN_ROWS_SINGLE_CHUNK = 128


def _fused_max_rows() -> int:
    """Effective row ceiling per SM120 fused prefill mHC launch.

    Defaults to `FUSED_MAX_ROWS = 1536`; raising via
    `VLLM_DSV41_PREFILL_MHC_FUSED_MAX_ROWS=2048` lets `M=2048` prefill steps
    execute as a single 2-kernel boundary (`20.97 MB` collapsed scratch in
    SM120's `128 MiB` L2) instead of 2x1024 (4 kernels).
    """
    return int(envs.VLLM_DSV41_PREFILL_MHC_FUSED_MAX_ROWS)


def _prefill_mhc_prenorm_mode() -> str:
    """Resolve `VLLM_DSV41_PREFILL_MHC_PRENORM` mode:
    - "off" (default "0"): untouched stock / D21 / D23 / D24 path
    - "fused" ("1"/"fused"/"fused_bf16"): silicon-verified SM120 champion —
      2-kernel `PostPrenormFusedMma(bf16_1x=True, seq, allcs, mt=16)` +
      `CollapseNormStatsFinish` (`0-ULP` on residual/layer_input/aux/mxfp8,
      `cos >= 0.999999` on DSv4.1; wins on both pure GPU latency and `mJ/call`
      across `M=128..11151`)
    - "fused_hilo": explicit dual-BF16 `(hi+lo)` opt-in (`comb_max_f64 ~ 1e-6`,
      higher tensor-core power than single-BF16 `fused`)
    - "tail_p2": conservative non-fused mode keeping `tf32_hc_prenorm_gemm` for
      `chunk_rows > 768` and routing `chunk_rows <= 768` tails to PDL `p2_prepack`
    """
    raw = envs.VLLM_DSV41_PREFILL_MHC_PRENORM.lower()
    if not raw or raw in ("0", "false", "no", "off"):
        return "off"
    if raw in ("1", "true", "yes", "on", "fused", "fused_bf16"):
        return "fused"
    if raw in ("fused_hilo", "tail_p2"):
        return raw
    raise ValueError(
        f"Unknown VLLM_DSV41_PREFILL_MHC_PRENORM={raw!r}; expected "
        "0|off|1|fused|fused_bf16|fused_hilo|tail_p2"
    )


def _prefill_mhc_collapse_opt_enabled() -> bool:
    """Whether `VLLM_DSV41_PREFILL_MHC_COLLAPSE_OPT` micro-optimizations
    (4-byte packed `store_u32` scales, `min_blocks_per_mp=4`, late PDL) are on."""
    return bool(envs.VLLM_DSV41_PREFILL_MHC_COLLAPSE_OPT)


def _collapse_norm_min_blocks(hidden: int, collapse_opt: bool) -> int:
    """Select `min_blocks_per_mp` for `CollapseNormStatsFinish` on SM120.

    Default (`collapse_opt=False`): `2`.
    Opt-in (`collapse_opt=True`): up to `4` bounded by `1536 // threads`
    (`hidden=5120 -> 320T * 4 = 1280T <= 1536T/SM`, `48 regs * 1280T = 61,440
    <= 65,536 regs/SM` with zero spills via per-chunk `unpack(c0_w/c1_w)`).
    """
    if not collapse_opt:
        return 2
    threads = hidden // (2 * VEC)
    return max(2, min(4, 1536 // max(1, threads)))


def _dbo_enabled() -> bool:
    """Return True when dual-batch overlap (DBO) is active on this thread.

    D26-A kernels share per-device global scratch buffers
    (`_collapsed_scratch_buf`, `_prenorm_accum_buf`, `_accum_buf_p2`,
    `_counters_p2`) that are unsafe for concurrent DBO microbatch streams.
    """
    try:
        from vllm.v1.worker.ubatching import dbo_enabled
    except Exception:
        return False
    return bool(dbo_enabled())


def _prefill_m_tiles(
    device_index: int,
    hidden: int,
    groups: int,
    *,
    bf16_1x: bool = True,
    standalone_pdl: bool = False,
    is_sm12x: bool | None = None,
    sm_count: int | None = None,
    max_m_tiles_override: int | None = None,
) -> int:
    """Select `grid.y` (`m_tiles`) for D26-A SM120 Prefill mHC kernels.

    Defaults to `16` on SM12x (`hidden=5120` -> 40 K-CTAs x 16 = 640 CTAs),
    dividing `groups=64` (`M=1024`) evenly (4 row-groups/CTA) for optimal PDL
    overlap with `CollapseNormStatsFinish` and lowest `mJ/call`.
    """
    if is_sm12x is None:
        is_sm12x = (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
        )
    if not is_sm12x or groups <= 1 or hidden % MMA_SLICE != 0:
        return 1
    k_ctas = hidden // MMA_SLICE
    sms = _sm_count(device_index) if sm_count is None else sm_count
    hard_cap = max(16, (8 * sms) // k_ctas)
    if max_m_tiles_override is not None:
        cfg_cap = max_m_tiles_override
    else:
        cfg_cap = envs.VLLM_DSV41_PREFILL_MHC_M_TILES
    if cfg_cap < 0:
        target = min(hard_cap, 16)
    elif cfg_cap == 0:
        ctas_per_sm = 3 if (bf16_1x or standalone_pdl) else 2
        target = max(1, (ctas_per_sm * sms) // k_ctas)
    else:
        target = min(hard_cap, cfg_cap)
    target = max(1, min(target, groups))
    max_per_tile = (groups + target - 1) // target
    return (groups + max_per_tile - 1) // max_per_tile


class _FastCuteLauncher:
    """Thread-safe zero-allocation ctypes launcher for compiled CuTe DSL kernels.

    Avoids per-chunk Python `Int64`/`Int32`/`Float32` boxing and
    `generate_execution_args` overhead (~40 us/launch in eager Prefill). Falls
    back cleanly to standard `compiled_fn(*boxed_args)` if CUTLASS executor
    internals differ across versions.
    """

    def __init__(
        self,
        device_index: int,
        compiled_fn: Any,
        ctypes_spec: tuple[type, ...],
        box_spec: tuple[Callable[[Any], Any], ...],
    ) -> None:
        self._fn = compiled_fn
        self._ctypes_spec = ctypes_spec
        self._box_spec = box_spec
        self._tls = threading.local()
        self._fast = False
        try:
            with torch.accelerator.device_index(device_index):
                ex = compiled_fn.to(None)
            capi = getattr(ex, "capi_func", None)
            has_res = getattr(ex, "_has_cuda_result", None)
            num_extra = getattr(ex, "_num_extra_args", None)
            if capi is not None and has_res is not None and num_extra is not None:
                self._ex = ex
                self._capi = capi
                self._has_res = bool(has_res)
                self._cuda_res = getattr(ex, "cuda_result", None)
                self._cuda_res_addr = getattr(ex, "_cuda_result_addr", 0)
                self._kernel_ptrs = getattr(ex, "_kernel_ptrs", None)
                self._total_args = len(ctypes_spec) + int(num_extra)
                self._fast = True
        except Exception:
            self._fast = False

    def _get_tls_buf(self):
        buf = getattr(self._tls, "buf", None)
        if buf is None:
            slots = [t() for t in self._ctypes_spec]
            packed = (ctypes.c_void_p * self._total_args)()
            for i, s in enumerate(slots):
                packed[i] = ctypes.addressof(s)
            idx = len(slots)
            if self._has_res:
                packed[idx] = self._cuda_res_addr
                idx += 1
            if self._kernel_ptrs is not None:
                for ptr in self._kernel_ptrs:
                    packed[idx] = ptr
                    idx += 1
            buf = (slots, packed)
            self._tls.buf = buf
        return buf

    def launch(self, *vals: Any) -> None:
        if self._fast:
            slots, packed = self._get_tls_buf()
            for i, v in enumerate(vals):
                slots[i].value = v
            self._capi(packed)
            if (
                self._has_res
                and self._cuda_res is not None
                and self._cuda_res.value != 0
            ):
                raise RuntimeError(
                    f"CUDA error in CuTe DSL fast launch: {self._cuda_res.value}"
                )
            return
        boxed = [box(v) for box, v in zip(self._box_spec, vals)]
        self._fn(*boxed)


_FUSED_CTYPES_SPEC = (
    (ctypes.c_int64,) * 5
    + (ctypes.c_int32,)
    + (ctypes.c_int64,) * 5
    + (ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64)
)

_FUSED_BOX_SPEC = (Int64,) * 5 + (Int32,) + (Int64,) * 5 + (Int32, Int32, cuda.CUstream)

_FUSED_EXTRAS_CTYPES_SPEC = (
    (ctypes.c_int64,) * 7
    + (ctypes.c_int32,)
    + (ctypes.c_int64,) * 5
    + (ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64)
)

_FUSED_EXTRAS_BOX_SPEC = (
    (Int64,) * 7 + (Int32,) + (Int64,) * 5 + (Int32, Int32, cuda.CUstream)
)

_FINISH_CTYPES_SPEC = (
    (ctypes.c_int64,) * 12
    + (ctypes.c_int32, ctypes.c_int32)
    + (ctypes.c_float,) * 5
    + (ctypes.c_int32, ctypes.c_uint64)
)

_FINISH_BOX_SPEC = (
    (Int64,) * 12 + (Int32, Int32) + (Float32,) * 5 + (Int32, cuda.CUstream)
)

_P2_PDL_CTYPES_SPEC = (
    (ctypes.c_int64,) * 12
    + (ctypes.c_int32, ctypes.c_int32)
    + (ctypes.c_float,) * 4
    + (ctypes.c_int32, ctypes.c_uint64)
)

_P2_PDL_BOX_SPEC = (
    (Int64,) * 12 + (Int32, Int32) + (Float32,) * 4 + (Int32, cuda.CUstream)
)


@cache
def _post_prenorm_fused_mma_launcher(
    device_index: int,
    hidden: int,
    write_aux: bool = False,
    slice_cols: int = MMA_SLICE,
    bf16_1x: bool = True,
    late_pdl: bool = False,
) -> _FastCuteLauncher:
    fn = _post_prenorm_fused_mma_kernel(
        device_index, hidden, write_aux, slice_cols, bf16_1x, late_pdl
    )
    return _FastCuteLauncher(device_index, fn, _FUSED_CTYPES_SPEC, _FUSED_BOX_SPEC)


@cache
def _post_prenorm_fused_mma_extras_launcher(
    device_index: int,
    hidden: int,
    num_x_extras: int,
    write_aux: bool = False,
    slice_cols: int = MMA_SLICE,
    bf16_1x: bool = True,
    late_pdl: bool = False,
) -> _FastCuteLauncher:
    fn = _post_prenorm_fused_mma_extras_kernel(
        device_index, hidden, num_x_extras, write_aux, slice_cols, bf16_1x, late_pdl
    )
    return _FastCuteLauncher(
        device_index, fn, _FUSED_EXTRAS_CTYPES_SPEC, _FUSED_EXTRAS_BOX_SPEC
    )


@cache
def _collapse_norm_stats_finish_launcher(
    device_index: int,
    hidden: int,
    quant_mode: int = QUANT_NONE,
    collapse_opt: bool = False,
) -> _FastCuteLauncher:
    fn = _collapse_norm_stats_finish_kernel(
        device_index, hidden, quant_mode, collapse_opt
    )
    return _FastCuteLauncher(device_index, fn, _FINISH_CTYPES_SPEC, _FINISH_BOX_SPEC)


@cache
def _coefficients_mma_p2_pdl_launcher(
    device_index: int,
    hidden: int,
    slice_cols: int = MMA_SLICE,
) -> _FastCuteLauncher:
    fn = _coefficients_mma_p2_kernel(
        device_index, hidden, False, slice_cols, True, use_pdl=True
    )
    return _FastCuteLauncher(device_index, fn, _P2_PDL_CTYPES_SPEC, _P2_PDL_BOX_SPEC)


@cache
def _post_prenorm_fused_mma_kernel(
    device_index: int,
    hidden: int,
    write_aux: bool = False,
    slice_cols: int = MMA_SLICE,
    bf16_1x: bool = True,
    late_pdl: bool = False,
):
    """D26-A SM120 `PostPrenormFusedMma` compiled per device and variant."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            PostPrenormFusedMma(
                hidden,
                write_aux=write_aux,
                slice_cols=slice_cols,
                bf16_1x=bf16_1x,
                min_blocks=2,
                late_pdl=late_pdl,
            ),
            *(Int64(0),) * 5,
            Int32(4),
            *(Int64(0),) * 5,
            Int32(1),
            Int32(1),
            _fake_stream(),
        )


@cache
def _post_prenorm_fused_mma_extras_kernel(
    device_index: int,
    hidden: int,
    num_x_extras: int,
    write_aux: bool = False,
    slice_cols: int = MMA_SLICE,
    bf16_1x: bool = True,
    late_pdl: bool = False,
):
    """SM120 `PostPrenormFusedMmaExtras` fusing 1 or 2 BF16 extra inputs."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            PostPrenormFusedMmaExtras(
                hidden,
                num_x_extras=num_x_extras,
                write_aux=write_aux,
                slice_cols=slice_cols,
                bf16_1x=bf16_1x,
                min_blocks=2,
                late_pdl=late_pdl,
            ),
            *(Int64(0),) * 7,
            Int32(4),
            *(Int64(0),) * 5,
            Int32(1),
            Int32(1),
            _fake_stream(),
        )


@cache
def _collapse_norm_stats_finish_kernel(
    device_index: int,
    hidden: int,
    quant_mode: int = QUANT_NONE,
    collapse_opt: bool = False,
):
    """D26-A SM120 `CollapseNormStatsFinish` compiled per device and quant mode."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            CollapseNormStatsFinish(
                hidden,
                quant_mode=quant_mode,
                min_blocks=_collapse_norm_min_blocks(hidden, collapse_opt),
                pack_scales_u32=collapse_opt,
            ),
            *(Int64(0),) * 12,
            Int32(1),
            Int32(1),
            *(Float32(1e-6),) * 5,
            Int32(20),
            _fake_stream(),
        )


@cache
def _prenorm_accum_buf_sized(device_index: int, max_rows: int) -> torch.Tensor:
    return torch.zeros(
        (max_rows // ROW_GROUP, P2_ACCUM_GROUP_FLOATS),
        dtype=torch.float32,
        device=torch.device("cuda", device_index),
    )


def _prenorm_accum_buf(device_index: int) -> torch.Tensor:
    """Dedicated per-device self-resetting FP32 accumulator (`192 KB` at 1536,
    `256 KB` at 2048, L2-hot) isolated from Decode's `_accum_buf_p2`."""
    return _prenorm_accum_buf_sized(device_index, _fused_max_rows())


@cache
def _collapsed_scratch_buf_sized(
    device_index: int, hidden: int, max_rows: int
) -> torch.Tensor:
    return torch.empty(
        (max_rows, hidden),
        dtype=torch.bfloat16,
        device=torch.device("cuda", device_index),
    )


def _collapsed_scratch_buf(device_index: int, hidden: int) -> torch.Tensor:
    """Per-device L2-hot reusable `(max_rows, hidden)` BF16 scratch (`15.7 MB`
    at 1536, `20.97 MB` at 2048 for `hidden=5120`) bridging
    `PostPrenormFusedMma` and `CollapseNormStatsFinish`."""
    return _collapsed_scratch_buf_sized(device_index, hidden, _fused_max_rows())


@cache
def _accum_buf(device_index: int) -> torch.Tensor:
    """Per-device self-resetting FP32 atomic accumulator (`102.4 KB`, L2-hot)."""
    return torch.zeros(
        (MAX_ROW_GROUPS, ROW_GROUP, STATS),
        dtype=torch.float32,
        device=torch.device("cuda", device_index),
    )


@cache
def _accum_buf_p2(device_index: int) -> torch.Tensor:
    """Per-device Phase 2 2048B-aligned FP32 atomic accumulator (`128 KB`, L2-hot)."""
    return torch.zeros(
        (MAX_ROW_GROUPS, P2_ACCUM_GROUP_FLOATS),
        dtype=torch.float32,
        device=torch.device("cuda", device_index),
    )


@cache
def _counters_p2(device_index: int) -> torch.Tensor:
    """Per-device 128B cache-line-isolated ticket counters (`8 KB`), zeroed once."""
    return torch.zeros(
        (MAX_ROW_GROUPS, P2_COUNTER_STRIDE_I32),
        dtype=torch.int32,
        device=torch.device("cuda", device_index),
    )


@cache
def _select_first_stream(device_index: int) -> torch.Tensor:
    """The pre-mix `(1, 0, 0, 0)` that selects stream zero, for every row."""
    pre = torch.zeros(
        HC, dtype=torch.float32, device=torch.device("cuda", device_index)
    )
    pre[0] = 1.0
    return pre


@cache
def _sm_count(device_index: int) -> int:
    """Streaming multiprocessor count on `device_index`."""
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)
