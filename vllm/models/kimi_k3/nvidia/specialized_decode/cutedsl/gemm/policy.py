# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-Python Split-K GEMM geometry, SMEM sizing, and B300 decode projection
policy selection.

Shared by `splitk.py`, `projection.py`, `decode.py`, and `runtime/providers.py`
with zero CUDA/CuTe imports so host-side validation and CPU tests stay fast.
"""

from __future__ import annotations

from collections.abc import Iterable

import vllm.envs as envs

CTA_K = 128  # K elements per SplitKGemm CTA tile
ATOM_K = 64  # K elements per 128-byte swizzle atom (one weight TMA box)

# SM100 / SM103 (B300) shared-memory and TMEM limits:
# 228 KiB total SMEM per SM = 227 KiB max per-CTA dynamic SMEM + 1 KiB driver reserved.
SM100_SMEM_CAPACITY_BYTES = 232448
SM100_CTA_RESERVED_SMEM = 1024
SM100_SM_SMEM_BYTES = SM100_SMEM_CAPACITY_BYTES + SM100_CTA_RESERVED_SMEM  # 233472
# Reserve headroom on single-CTA-per-SM launches so a PDL predecessor
# (e.g. ClusterAttnRes, ~3 KB SMEM) can co-reside on the same SM without
# blocking tail CTAs from early PDL weight staging.
PDL_PREDECESSOR_SMEM = 4096
PDL_SAFE_SMEM_BUDGET = SM100_SMEM_CAPACITY_BYTES - PDL_PREDECESSOR_SMEM  # 228352
# 2-CTA/SM safe dynamic SMEM budget (leaves >= 2 KiB margin inside 228 KiB / SM
# after 2 * 1 KiB driver-reserved SMEM; TMEM fits 2 * 256 == 512 cols).
TWO_CTA_SAFE_SMEM_BUDGET = (
    (SM100_SM_SMEM_BYTES // 2) - SM100_CTA_RESERVED_SMEM - 1024
)  # 114688
SM100_TMEM_COLS_PER_SM = 512
SPLITK_TMEM_COLS = 256
B300_SM_COUNT = 148

WARP_ROWS = 16  # warp split-K up to here
SPLIT_K_ROWS = 64  # cluster split-K up to here; cuBLAS past it

_SUPPORTED_MMA_M = (64, 128)
_EPILOG_THREADS = 128
_AB_ELEMENT_BYTES = 2
_FP32_BYTES = 4
_MAX_AB_STAGES = 16

SPLITK_POLICIES = ("", "deep", "splitk4", "2cta")


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def splitk_smem_bytes(
    mma_m: int,
    mma_n: int,
    split_k: int,
    ab_stages: int,
) -> int:
    """Exact dynamic SMEM bytes required by `SplitKGemm.kernel`, rounded up to
    1024 B hardware allocation granularity.

    Mirrors the `cute_ext.allocate` layout in `splitk.py`:
      - sA: mma_m * CTA_K * 2 * ab_stages (align 1024)
      - sB: mma_n * CTA_K * 2 * ab_stages (align 1024)
      - bar_full[ab_stages], bar_empty[ab_stages], bar_tma_epilog,
        bar_mma_epilog, bar_tmem_alloc (8 B each, align 8)
      - tmem_base_ptr (4 B, align 4)
      - if split_k > 1: mailbox[(split_k - 1) * mma_m * mma_n] FP32 (align 128)
        + bar_reduce (8 B, align 8)
    """
    cursor = _align_up(mma_m * CTA_K * _AB_ELEMENT_BYTES * ab_stages, 1024)
    cursor += mma_n * CTA_K * _AB_ELEMENT_BYTES * ab_stages
    cursor = _align_up(cursor, 8) + (2 * ab_stages + 3) * 8
    cursor = _align_up(cursor, 4) + 4
    if split_k > 1:
        cursor = _align_up(cursor, 128) + (split_k - 1) * mma_m * mma_n * _FP32_BYTES
        cursor = _align_up(cursor, 8) + 8
    return _align_up(cursor, 1024)


def splitk_max_residency(
    mma_m: int,
    mma_n: int,
    split_k: int,
    ab_stages: int,
    *,
    exact_smem: bool = True,
) -> int:
    """Upper bound on co-resident `SplitKGemm` CTAs per SM100/SM103 SM from
    dynamic SMEM (plus 1 KiB reserved/CTA) and TMEM (256 of 512 cols/CTA)."""
    smem = (
        splitk_smem_bytes(mma_m, mma_n, split_k, ab_stages)
        if exact_smem
        else SM100_SMEM_CAPACITY_BYTES
    )
    by_smem = SM100_SM_SMEM_BYTES // (smem + SM100_CTA_RESERVED_SMEM)
    by_tmem = SM100_TMEM_COLS_PER_SM // SPLITK_TMEM_COLS
    return min(by_smem, by_tmem)


def splitk_grid_shape(
    n: int,
    m: int,
    mma_m: int,
    mma_n: int,
    split_k: int,
) -> tuple[int, int, int]:
    """Launch grid `(grid_x, grid_y, 1)` of `SplitKGemm` for `[M, K] @ [N, K]^T`."""
    return (
        (n + mma_m - 1) // mma_m,
        ((m + mma_n - 1) // mma_n) * split_k,
        1,
    )


def splitk_max_stages(
    mma_m: int,
    mma_n: int,
    split_k: int,
    *,
    smem_budget: int = PDL_SAFE_SMEM_BUDGET,
    k: int | None = None,
) -> int:
    """Deepest `ab_stages >= 2` whose exact SMEM fits `smem_budget` (clamped to
    the per-rank K-tile count when `k` is given); returns 0 if 2 stages do not fit."""
    limit = _MAX_AB_STAGES
    if k is not None:
        k_tiles = k // CTA_K // split_k
        limit = min(limit, max(2, k_tiles))
    best = 0
    for stages in range(2, limit + 1):
        if splitk_smem_bytes(mma_m, mma_n, split_k, stages) <= smem_budget:
            best = stages
    return best


def validate_splitk_tactic(
    tactic: tuple[int, int, int, int],
    *,
    k: int | None = None,
    smem_capacity: int = SM100_SMEM_CAPACITY_BYTES,
) -> None:
    """Fail-closed validation of a `SplitKGemm` tactic
    `(mma_m, mma_n, split_k, ab_stages)`."""
    mma_m, mma_n, split_k, ab_stages = tactic
    if mma_m not in _SUPPORTED_MMA_M:
        raise ValueError(f"unsupported SplitKGemm mma_m={mma_m}")
    if mma_n < 8 or mma_n % 8 != 0:
        raise ValueError(
            f"SplitKGemm mma_n must be a positive multiple of 8, got {mma_n}"
        )
    values_per_thread = (mma_m * mma_n) // _EPILOG_THREADS
    if values_per_thread % 4 != 0:
        raise ValueError(
            f"SplitKGemm tile ({mma_m}, {mma_n}) yields {values_per_thread} "
            "values/thread; remote stores require a multiple of 4"
        )
    if split_k < 1 or split_k > 8:
        raise ValueError(f"SplitKGemm split_k must be in [1, 8], got {split_k}")
    if ab_stages < 1 or ab_stages > _MAX_AB_STAGES:
        raise ValueError(
            f"SplitKGemm ab_stages must be in [1, {_MAX_AB_STAGES}], got {ab_stages}"
        )
    if k is not None and (k <= 0 or k % (CTA_K * split_k) != 0):
        raise ValueError(
            f"SplitKGemm K={k} is not divisible by CTA_K*split_k={CTA_K * split_k}"
        )
    smem = splitk_smem_bytes(mma_m, mma_n, split_k, ab_stages)
    if smem > smem_capacity:
        raise ValueError(
            f"SplitKGemm tactic {tactic} requires {smem} B SMEM > {smem_capacity} B"
        )


def proj_cublas_min_rows(override: int | None = None) -> int:
    """Minimum decode batch M routed to cuBLAS in `DecodeProjection`.

    Default `0` keeps stock `SPLIT_K_ROWS + 1` (65: warp `1..16`, split_k
    `17..64`, cuBLAS `65+`). Positive values lower the cutoff (clamped to `<= 65`
    so split_k never extends past its 64-column single-pass range).
    """
    raw = (
        envs.VLLM_KIMI_K3_B300_PROJ_CUBLAS_MIN_ROWS if override is None else override
    )
    if raw <= 0:
        return SPLIT_K_ROWS + 1
    return min(raw, SPLIT_K_ROWS + 1)


def proj_splitk_policy(override: str | None = None) -> str:
    """Validated B300 opt-in `SplitKGemm` projection tactic policy name."""
    raw = envs.VLLM_KIMI_K3_B300_PROJ_SPLITK_POLICY if override is None else override
    policy = raw.strip().lower()
    if policy not in SPLITK_POLICIES:
        raise ValueError(
            f"Unsupported VLLM_KIMI_K3_B300_PROJ_SPLITK_POLICY={raw!r}; "
            f"expected one of {SPLITK_POLICIES}"
        )
    return policy


def proj_splitk_exact_smem(
    override: bool | None = None,
    *,
    policy: str | None = None,
) -> bool:
    """Whether `DecodeProjection`'s `SplitKGemm` launches with exact dynamic SMEM.

    Default `False` keeps stock `get_smem_capacity_in_bytes()`. Enabled when
    `VLLM_KIMI_K3_B300_PROJ_SPLITK_EXACT_SMEM=1` or any non-empty opt-in
    `VLLM_KIMI_K3_B300_PROJ_SPLITK_POLICY` is active.
    """
    if override is not None:
        return bool(override)
    if envs.VLLM_KIMI_K3_B300_PROJ_SPLITK_EXACT_SMEM:
        return True
    return bool(proj_splitk_policy(policy))


def _clamp_split_k(requested: int, k: int | None) -> int:
    if k is None:
        return requested
    k_tiles = k // CTA_K
    for candidate in (requested, 2, 1):
        if candidate <= requested and k_tiles % candidate == 0:
            return candidate
    return 1


def _stock_projection_policies(
    tp: int,
    rows: int,
    batches: Iterable[int],
) -> dict[int, tuple[int, int, int, int]]:
    policies: dict[int, tuple[int, int, int, int]] = {}
    for batch in batches:
        n = next((b for b in (8, 16, 32) if batch <= b), 64)
        if rows == 6288 and (tp == 8 or n > 8):
            tactic = (64, 64, 1, 6) if n == 64 else (128, n, 2, 5 if n == 32 else 6)
        else:  # TP16 KDA B64: a sixth stage, -0.7 us per layer in the KDA chain
            stages = {8: 8, 16: 10, 32: 8, 64: 6 if rows == 3216 else 5}[n]
            tactic = (64, n, 4 if n == 8 else 2, stages)
        policies[batch] = tactic
    return policies


def resolve_projection_policies(
    tp: int,
    rows: int,
    batches: Iterable[int],
    *,
    k: int | None = None,
    policy: str | None = None,
) -> dict[int, tuple[int, int, int, int]]:
    """Split-K `(mma_m, mma_n, split_k, ab_stages)` tactics per decode batch.

    Default (`policy=""`) reproduces stock `projection_policies` verbatim.
    Opt-in modes customize `WARP_ROWS < batch <= SPLIT_K_ROWS` (`17..64`):
      - `"deep"`: 1-wave tight `mma_n` (`ceil8(batch)`) + max PDL-safe stages.
      - `"splitk4"`: tight `mma_n` + `split_k=4` + max PDL-safe stages (fills all
        148 B300 SMs on KDA `(6288, 7168)`: `grid=(99, 4)=396` CTAs = 3 balanced
        waves, 89.2% SM efficiency vs stock 66.9%).
      - `"2cta"`: tight `mma_n` + exact-SMEM `<= 112 KiB` 2-CTA/SM co-resident
        tactics (KDA `sk=2 -> 198` CTAs, DSA `sk=4 -> 240` CTAs in 1 wave across
        all 148 B300 SMs; falls back to 1-CTA/SM PDL-safe `deep` when 2-CTA does
        not fit with margin, e.g. DSA `M=57..64`).
    """
    batch_list = list(batches)
    stock = _stock_projection_policies(tp, rows, batch_list)
    mode = proj_splitk_policy(policy)
    if mode == "":
        return stock

    policies: dict[int, tuple[int, int, int, int]] = {}
    for batch in batch_list:
        if batch <= WARP_ROWS or batch > SPLIT_K_ROWS:
            policies[batch] = stock[batch]
            continue

        mma_n = _align_up(batch, 8)
        if mode == "deep":
            if rows == 6288 and tp == 8 and batch <= 32:
                mma_m, sk = 128, _clamp_split_k(2, k)
            elif rows == 6288 and (tp == 8 or batch > 8):
                mma_m, sk = 64, 1
            else:
                mma_m, sk = 64, _clamp_split_k(2, k)
            stages = splitk_max_stages(
                mma_m, mma_n, sk, smem_budget=PDL_SAFE_SMEM_BUDGET, k=k
            )
            tactic = (mma_m, mma_n, sk, stages)
        elif mode == "splitk4":
            mma_m = 64
            sk = _clamp_split_k(4, k)
            stages = splitk_max_stages(
                mma_m, mma_n, sk, smem_budget=PDL_SAFE_SMEM_BUDGET, k=k
            )
            tactic = (mma_m, mma_n, sk, stages)
        else:  # mode == "2cta"
            mma_m = 64
            # Target 1 wave @ 2 CTA/SM on 148 SMs (<= 296 CTAs):
            # > 74 N-tiles (rows > 4736, e.g. KDA 6288) -> split_k=2 (198 CTAs);
            # <= 74 N-tiles (e.g. DSA 3808) -> split_k=4 (240 CTAs).
            sk_req = 2 if rows > (B300_SM_COUNT // 2) * mma_m else 4
            sk = _clamp_split_k(sk_req, k)
            stages = splitk_max_stages(
                mma_m, mma_n, sk, smem_budget=TWO_CTA_SAFE_SMEM_BUDGET, k=k
            )
            if stages < 2:
                sk_fb = 1 if (rows == 6288 and (tp == 8 or batch > 8)) else 2
                sk = _clamp_split_k(sk_fb, k)
                stages = splitk_max_stages(
                    mma_m, mma_n, sk, smem_budget=PDL_SAFE_SMEM_BUDGET, k=k
                )
            tactic = (mma_m, mma_n, sk, stages)

        validate_splitk_tactic(tactic, k=k)
        policies[batch] = tactic
    return policies
