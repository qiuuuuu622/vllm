# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused MoE utilities for Humming."""

import contextlib
import copy
import dataclasses
import json
import math
import struct
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
import vllm.utils.humming as _hm
from vllm import envs
from vllm.forward_context import (
    get_forward_context,
    in_cudagraph_capture_or_warmup,
    is_forward_context_available,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
    apply_moe_activation_supported,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.fused_globalize_align_block_size import (
    fused_globalize_align_block_size,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    RoutingAlignment,
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.moe_fused_mul_sum import moe_fused_mul_sum
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.moe_permute_unpermute import (
    MoEPermuteScratch,
    get_moe_permute_scratch,
    moe_permute,
    moe_permute_unpermute_supported,
    moe_prepare_scatter,
    moe_unpermute,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    INT4_DTYPE,
    INT8_DTYPE,
    GroupShape,
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8DynamicTokenSym,
    kFp8Static128BlockSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
    kInt4Static,
    kInt8DynamicTokenSym,
    kInt8Static,
    kInt8StaticChannelSym,
    kMxfp4Dynamic,
    kMxfp4Static,
    kMxfp8Dynamic,
    kMxfp8Static,
    kNvfp4Dynamic,
    kNvfp4DynamicToken,
    kNvfp4Static,
    kStaticTensorScale,
)
from vllm.platforms import current_platform
from vllm.scalar_type import ScalarType
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.humming import create_humming_locks
from vllm.utils.import_utils import has_humming
from vllm.utils.platform_utils import num_compute_units

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.quantization.utils.humming import (
        HummingMoEQuantConfig,
    )
    from vllm.utils.humming import (
        GemmType as HummingGemmType,
    )
    from vllm.utils.humming import (
        LayerConfig as HummingLayerConfig,
    )


logger = init_logger(__name__)


@triton.jit(debug=True, do_not_specialize=["cap"])
def _compact_row_cap_guard_kernel(
    actual_rows_ptr,
    cap,
):
    """1-thread GPU device-side guard verifying `0 <= expert_offsets[-1] <= cap`.

    Compiled with `debug=True` so `tl.device_assert` always emits a real CUDA
    device-side trap even when `TRITON_DEBUG` is unset.
    """
    actual = tl.load(actual_rows_ptr).to(tl.int64)
    tl.device_assert(
        (actual >= 0) & (actual <= cap),
        "VLLM_HUMMING_COMPACT_ROW_CAP overflow: received compact rows "
        "exceeded cap.",
    )


def _launch_compact_row_cap_device_guard(
    expert_offsets: torch.Tensor,
    cap: int,
) -> None:
    """Launch a zero-sync 1-thread GPU bounds guard on the current CUDA stream."""
    last_row_count = expert_offsets.reshape(-1)[-1:]
    _compact_row_cap_guard_kernel[(1,)](
        last_row_count,
        int(cap),
        num_warps=1,
    )

# SM120 grouped_masked W4A16 tuning thresholds (tokens per local expert):
# - Promote BM=8 -> BM=16 once avg tokens/expert > 3.5 so skewed/Poisson hot
#   experts (>8 tokens) avoid 2-3x weight reloads, and keep BM=16 above that
#   where single-MMA warp_m=16 outperforms wider BM tiles.
# - When local expert weights exceed half of L2 capacity, keep
#   evict_weights_first=True up to 1.5*BM tokens/expert (24 for BM=16) so
#   single-tile TMA weight reads avoid L2 thrashing; smaller models keep 0.5*BM.
_SM120_GROUPED_MASKED_W4A16_BM16_MIN_TOKENS_PER_EXPERT = 3.5
_SM120_GROUPED_MASKED_W4A16_EVICT_LARGE_WEIGHT_TOKENS_PER_EXPERT = 24
_SM120_GROUPED_MASKED_W4A16_EVICT_SMALL_WEIGHT_TOKENS_PER_EXPERT = 8

# SM120 indexed W4A16 tuning thresholds:
# - Humming's Sm120Heuristics forces cp.async on indexed W4A16 BM<=16 tiles,
#   which disables L2 evict_weights_first on CUDA < 13.4 and leaves shallow-K
#   w2 tiles at 1 CTA/SM.
# - When local expert weights exceed half of L2, promote (64, bm16_hi] to
#   TMA-B with evict_weights_first=True (warp-specialized on deep-K 4-warp
#   tiles like w13, plain TMA-B at 2 CTAs/SM on shallow-K tiles like w2) so
#   streaming weights preserve L2 residency and skewed hot experts avoid
#   redundant BM=8 weight reloads while keeping w13/w2 block_m aligned.
_SM120_INDEXED_W4A16_MIN_VALID_SHAPE_M = 64
_SM120_INDEXED_W4A16_WARP_SPEC_MIN_K_TILES = 16
_SM120_INDEXED_W4A16_TARGET_CTAS_PER_SM = 2
_SM120_MAX_SMEM_BYTES = 99 * 1024
_SM120_MAX_REGS_PER_SM = 64 * 1024


def _is_sm120_w4a16_moe_refinable(
    layer_config: "HummingLayerConfig",
    tuning_config: list[list[Any]],
    *,
    use_f16_accum: bool,
    use_batch_invariant: bool,
) -> bool:
    return bool(
        tuning_config
        and not use_f16_accum
        and not use_batch_invariant
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
        and layer_config.num_experts
        and layer_config.a_dtype.is_floating_point_type
        and layer_config.a_dtype.num_bits == 16
        and layer_config.b_dtype.num_bits == 4
    )


def _merge_tuning_intervals(intervals: list[list[Any]]) -> list[list[Any]]:
    merged: list[list[Any]] = []
    for lo, hi, cfg in intervals:
        if merged and merged[-1][2] == cfg and merged[-1][1] == lo:
            merged[-1][1] = hi
        else:
            merged.append([lo, hi, cfg])
    return merged


def _fit_sm120_indexed_tma_b_config(
    layer_config: "HummingLayerConfig",
    base_cfg: dict[str, Any],
    *,
    use_warp_spec: bool,
    target_ctas: int,
) -> dict[str, Any] | None:
    block_shape = tuple(base_cfg["block_shape"])
    warp_shape = tuple(base_cfg["warp_shape"])
    max_stages = int(base_cfg.get("num_stages", 4))

    def _build(ws: bool, stages: int, ctas: int) -> dict[str, Any]:
        return {
            **base_cfg,
            "use_tma": True,
            "use_warp_spec": ws,
            "use_tma_a": False,
            "use_tma_as": False,
            "use_tma_as2": False,
            "use_tma_b": True,
            "use_tma_c": False,
            "use_tma_bs": False,
            "use_tma_bs2": False,
            "use_tma_bzp": False,
            "use_tma_bias": False,
            "evict_weights_first": True,
            "num_stages": stages,
            "num_ctas_per_sm": ctas,
        }

    if not (has_humming() and isinstance(layer_config, _hm.LayerConfig)):
        return _build(use_warp_spec, max_stages, target_ctas)

    gemm_type = _hm.GemmType.INDEXED
    smem_reuse_mode = base_cfg.get("smem_reuse_mode", "all_stages")
    ws_modes = (True, False) if use_warp_spec else (False,)
    for ws in ws_modes:
        for stages in range(max_stages, 1, -1):
            smem = _hm.estimate_smem_size_layer(
                layer_config,
                block_shape,
                gemm_type,
                stages,
                warp_shape=warp_shape,
                smem_reuse_mode=smem_reuse_mode,
                use_tma=True,
                use_warp_spec=ws,
                use_tma_c=False,
            )
            if smem > _SM120_MAX_SMEM_BYTES:
                continue
            max_ctas = min(target_ctas, _SM120_MAX_SMEM_BYTES // smem)
            for ctas in range(max_ctas, 0, -1):
                candidate = _build(ws, stages, ctas)
                tuning_cfg = _hm.TuningConfig(
                    block_shape=block_shape,
                    warp_shape=warp_shape,
                    num_stages=stages,
                    num_ctas_per_sm=ctas,
                    use_pdl=bool(candidate.get("use_pdl", True)),
                    evict_weights_first=True,
                    use_stream_k=bool(candidate.get("use_stream_k", False)),
                    use_tma=True,
                    use_warp_spec=ws,
                    use_tma_a=False,
                    use_tma_b=True,
                    use_tma_bs=False,
                    use_tma_c=False,
                    use_tma_as=False,
                    use_tma_as2=False,
                    use_tma_bs2=False,
                    use_tma_bzp=False,
                    use_tma_bias=False,
                )
                if (
                    _hm.get_register_budget_error(
                        layer_config, tuning_cfg, False, _SM120_MAX_REGS_PER_SM
                    )
                    is None
                ):
                    return candidate
    return None


def _refine_sm120_grouped_masked_w4a16_tuning_config(
    layer_config: "HummingLayerConfig",
    tuning_config: list[list[Any]],
    *,
    gemm_type: "HummingGemmType",
    use_f16_accum: bool,
    use_batch_invariant: bool,
    l2_cache_size: int,
) -> list[list[Any]]:
    from vllm.utils.humming import GemmType as HummingGemmType

    if gemm_type != HummingGemmType.GROUPED_MASKED or not _is_sm120_w4a16_moe_refinable(
        layer_config,
        tuning_config,
        use_f16_accum=use_f16_accum,
        use_batch_invariant=use_batch_invariant,
    ):
        return tuning_config

    bm16_base = next(
        (
            cfg
            for _, _, cfg in tuning_config
            if tuple(cfg["block_shape"]) == (16, 256, 64) and cfg.get("use_tma_b")
        ),
        None,
    )
    if bm16_base is None:
        return tuning_config

    num_experts = layer_config.num_experts
    bm16_cutoff = int(
        _SM120_GROUPED_MASKED_W4A16_BM16_MIN_TOKENS_PER_EXPERT * num_experts
    )
    weight_nbytes = getattr(layer_config, "weight_nbytes", 0)
    evict_tokens_per_expert = (
        _SM120_GROUPED_MASKED_W4A16_EVICT_LARGE_WEIGHT_TOKENS_PER_EXPERT
        if l2_cache_size > 0 and weight_nbytes >= l2_cache_size // 2
        else _SM120_GROUPED_MASKED_W4A16_EVICT_SMALL_WEIGHT_TOKENS_PER_EXPERT
    )
    evict_cutoff = max(bm16_cutoff, evict_tokens_per_expert * num_experts)

    bm16_evict = {**bm16_base, "evict_weights_first": True}
    bm16_no_evict = {**bm16_base, "evict_weights_first": False}

    # Build a fresh interval list without mutating Humming's lru_cache output.
    refined: list[list[Any]] = []
    max_bound = tuning_config[-1][1]
    for lo, hi, cfg in tuning_config:
        if lo >= bm16_cutoff:
            break
        clamped_hi = min(hi, bm16_cutoff)
        if clamped_hi > lo:
            refined.append([lo, clamped_hi, dict(cfg)])

    if bm16_cutoff < evict_cutoff:
        refined.append([bm16_cutoff, min(evict_cutoff, max_bound), bm16_evict])
    if evict_cutoff < max_bound:
        refined.append([evict_cutoff, max_bound, bm16_no_evict])

    return _merge_tuning_intervals(refined)


def _refine_sm120_indexed_w4a16_tuning_config(
    layer_config: "HummingLayerConfig",
    tuning_config: list[list[Any]],
    *,
    gemm_type: "HummingGemmType",
    use_f16_accum: bool,
    use_batch_invariant: bool,
    l2_cache_size: int,
) -> list[list[Any]]:
    from vllm.utils.humming import GemmType as HummingGemmType

    if gemm_type != HummingGemmType.INDEXED or not _is_sm120_w4a16_moe_refinable(
        layer_config,
        tuning_config,
        use_f16_accum=use_f16_accum,
        use_batch_invariant=use_batch_invariant,
    ):
        return tuning_config

    weight_nbytes = getattr(layer_config, "weight_nbytes", 0)
    if l2_cache_size <= 0 or weight_nbytes < l2_cache_size // 2:
        return tuning_config

    bm16_base: dict[str, Any] | None = None
    bm16_hi = 0
    for _, hi, cfg in tuning_config:
        if tuple(cfg["block_shape"])[0] == 16 and not cfg.get("use_tma", False):
            if bm16_base is None:
                bm16_base = cfg
            bm16_hi = max(bm16_hi, hi)

    shape_k = getattr(layer_config, "shape_k", 0)
    lo_cutoff = _SM120_INDEXED_W4A16_MIN_VALID_SHAPE_M
    if (
        bm16_base is None
        or "warp_shape" not in bm16_base
        or shape_k <= 0
        or lo_cutoff >= bm16_hi
    ):
        return tuning_config

    block_m, block_n, block_k = tuple(bm16_base["block_shape"])
    warp_m, warp_n, warp_k = tuple(bm16_base["warp_shape"])
    if block_k <= 0 or warp_m <= 0 or warp_n <= 0 or warp_k <= 0:
        return tuning_config

    num_math_warps = (block_m // warp_m) * (block_n // warp_n) * (block_k // warp_k)
    num_k_tiles = shape_k // block_k
    use_warp_spec = (
        num_k_tiles >= _SM120_INDEXED_W4A16_WARP_SPEC_MIN_K_TILES
        and num_math_warps == 4
    )

    bm16_tma = _fit_sm120_indexed_tma_b_config(
        layer_config,
        bm16_base,
        use_warp_spec=use_warp_spec,
        target_ctas=_SM120_INDEXED_W4A16_TARGET_CTAS_PER_SM,
    )
    if bm16_tma is None:
        return tuning_config

    # Build a fresh interval list without mutating Humming's lru_cache output.
    refined: list[list[Any]] = []
    for lo, hi, cfg in tuning_config:
        if lo >= lo_cutoff:
            break
        clamped_hi = min(hi, lo_cutoff)
        if clamped_hi > lo:
            refined.append([lo, clamped_hi, dict(cfg)])

    refined.append([lo_cutoff, bm16_hi, bm16_tma])

    for lo, hi, cfg in tuning_config:
        if hi <= bm16_hi:
            continue
        clamped_lo = max(lo, bm16_hi)
        if hi > clamped_lo:
            refined.append([clamped_lo, hi, dict(cfg)])

    return _merge_tuning_intervals(refined)


_SM120_MXFP8_MXFP4_MIN_VALID_SHAPE_M = 8192
# --- VLLM_HUMMING_SM120_TUNE ---


def _humming_tune_mode() -> str:
    raw = envs.VLLM_HUMMING_SM120_TUNE
    if raw in ("0", "false", "no", "off"):
        return "off"
    if raw in ("decode", "decode_only"):
        return "decode_only"
    if raw in ("prefill", "prefill_only"):
        return "prefill_only"
    return "all"


def _allows_w2_exact_partial_k(
    layer_config: "HummingLayerConfig",
    shape_k: int,
    block_k: int,
) -> bool:
    """Whether exact-K W2 (`shape_k % 32 == 0`, e.g. `K=288`) can legally use
    4D TMA-B `block_k=64` with hardware OOB zero-fill."""
    return bool(
        envs.VLLM_HUMMING_W2_EXACT_PAD_K
        and block_k == 64
        and shape_k % 32 == 0
        and not getattr(layer_config, "use_raw_weight", False)
        and not getattr(layer_config, "use_flat_weight", False)
    )


def _validate_sm120_mxfp8_mxfp4_cfg(
    layer_config: "HummingLayerConfig",
    gemm_type: "HummingGemmType",
    cfg: dict[str, Any],
) -> bool:
    bs = tuple(cfg.get("block_shape", ()))
    ws = tuple(cfg.get("warp_shape", ()))
    if len(bs) != 3 or len(ws) != 3:
        return False
    block_m, block_n, block_k = bs
    allow_partial_k = _allows_w2_exact_partial_k(
        layer_config, layer_config.shape_k, block_k
    )
    if (
        block_n <= 0
        or block_k <= 0
        or layer_config.shape_n % block_n != 0
        or (layer_config.shape_k % block_k != 0 and not allow_partial_k)
    ):
        return False
    num_stages = int(cfg.get("num_stages", 4))
    use_warp_spec = bool(cfg.get("use_warp_spec", False))
    # Hard safety guard: Humming livelocks on block_k=64, wspec=False, stg>=5.
    if not use_warp_spec and block_k == 64 and num_stages >= 5:
        return False
    ctas = int(cfg.get("num_ctas_per_sm", 1))
    use_tma = bool(cfg.get("use_tma", True))
    use_tma_c = bool(cfg.get("use_tma_c", use_tma))
    if gemm_type == _hm.GemmType.INDEXED:
        if (
            bool(cfg.get("use_tma_a", use_tma))
            or use_tma_c
            or bool(cfg.get("use_tma_as", False))
            or bool(cfg.get("use_tma_as2", False))
        ):
            return False
    srm = cfg.get("smem_reuse_mode", "last_stage")
    tma_extra = {
        k: bool(cfg[k])
        for k in (
            "use_tma_a",
            "use_tma_b",
            "use_tma_c",
            "use_tma_as",
            "use_tma_as2",
            "use_tma_bs",
            "use_tma_bs2",
            "use_tma_bzp",
            "use_tma_bias",
        )
        if k in cfg
    }
    try:
        smem = _hm.estimate_smem_size_layer(
            layer_config,
            bs,
            gemm_type,
            num_stages,
            warp_shape=ws,
            smem_reuse_mode=srm,
            use_tma=use_tma,
            use_warp_spec=use_warp_spec,
            use_tma_c=use_tma_c,
        )
        tc_obj = _hm.TuningConfig(
            mma_type=cfg.get("mma_type", "mxmma"),
            block_shape=bs,
            warp_shape=ws,
            num_stages=num_stages,
            num_ctas_per_sm=ctas,
            use_stream_k=bool(cfg.get("use_stream_k", False)),
            use_pdl=bool(cfg.get("use_pdl", True)),
            use_tma=use_tma,
            use_warp_spec=use_warp_spec,
            smem_reuse_mode=srm,
            evict_weights_first=bool(cfg.get("evict_weights_first", False)),
            **tma_extra,
        )
        reg_err = _hm.get_register_budget_error(
            layer_config, tc_obj, False, _SM120_MAX_REGS_PER_SM
        )
        return smem * ctas <= _SM120_MAX_SMEM_BYTES and reg_err is None
    except Exception:
        return False


_SM120_SAWTOOTH_MAX_EXPERTS = 64
_SM120_MASKED_LOW_M_OPT_MAX_EXPERTS = 64

_STALE_TMA_KEYS = (
    "use_tma_a",
    "use_tma_b",
    "use_tma_c",
    "use_tma_as",
    "use_tma_as2",
    "use_tma_bs",
    "use_tma_bs2",
    "use_tma_bzp",
    "use_tma_bias",
)


def _humming_masked_low_m_opt_mode() -> str:
    """Resolve `VLLM_HUMMING_MASKED_LOW_M_OPT`:
    - "off" (default ""/"0"): untouched stock/D21 low-M behavior
    - "bn64" ("1"/"bn64"): W13 (16, 64, 128) w=(16, 16, 128) c=2 stg=6,
      W2 (16, 128, 128) w=(16, 32, 128) c=2 stg=4 use_tma_c=False
    - "bn128": W13 & W2 (16, 128, 128) w=(16, 32, 128) c=2 stg=4 use_tma_c=False
    - "bn64_all": W13 & W2 (16, 64, 128) w=(16, 16, 128) c=2 stg=6 use_tma_c=False
    """
    raw = str(envs.VLLM_HUMMING_MASKED_LOW_M_OPT).strip().lower()
    if not raw or raw in ("0", "false", "no", "off"):
        return "off"
    if raw in ("1", "true", "yes", "on", "bn64"):
        return "bn64"
    if raw == "bn128":
        return "bn128"
    if raw == "bn64_all":
        return "bn64_all"
    raise ValueError(
        f"Unknown VLLM_HUMMING_MASKED_LOW_M_OPT={raw!r}; "
        "expected 0|1|bn64|bn128|bn64_all"
    )


def _build_sm120_masked_low_m_opt_template(
    layer_config: "HummingLayerConfig",
    gemm_type: "HummingGemmType",
    opt_mode: str,
) -> dict[str, Any] | None:
    """Build and SMEM/reg-validate a 2-CTA/SM narrow-BN template for low-M
    `GROUPED_MASKED` / `GROUPED_CONTIGUOUS`
    (`valid_shape_m <= VLLM_HUMMING_MASKED_LOW_M_MAX_M`, `num_experts <= 64`)."""
    shape_k = int(getattr(layer_config, "shape_k", 0) or 0)
    is_deep_k_w13 = shape_k >= 4096
    if opt_mode == "bn64_all" or (opt_mode == "bn64" and is_deep_k_w13):
        specs: tuple[tuple[tuple[int, int, int], tuple[int, int, int], int], ...] = (
            ((16, 64, 128), (16, 16, 128), 6),
            ((16, 64, 128), (16, 16, 128), 5),
            ((16, 128, 128), (16, 32, 128), 4),
        )
    else:
        specs = (
            ((16, 128, 128), (16, 32, 128), 4),
            ((16, 128, 128), (16, 32, 128), 3),
        )
    for use_tma in (True, False):
        for bs, ws, stg in specs:
            cand: dict[str, Any] = {
                "mma_type": "mxmma",
                "block_shape": bs,
                "warp_shape": ws,
                "num_stages": stg,
                "num_ctas_per_sm": 2,
                "use_stream_k": False,
                "use_warp_spec": False,
                "use_tma": use_tma,
                "use_tma_c": False,
                "use_pdl": True,
                "smem_reuse_mode": "last_stage",
                "evict_weights_first": True,
            }
            if _validate_sm120_mxfp8_mxfp4_cfg(layer_config, gemm_type, cand):
                return cand
    return None


def _split_intervals(intervals: list[list[Any]], cuts: list[int]) -> list[list[Any]]:
    valid_cuts = sorted({c for c in cuts if c > 0})
    out: list[list[Any]] = []
    for lo, hi, cfg in intervals:
        cur_lo = lo
        for c in valid_cuts:
            if cur_lo < c < hi:
                out.append([cur_lo, c, dict(cfg) if isinstance(cfg, dict) else cfg])
                cur_lo = c
        out.append([cur_lo, hi, dict(cfg) if isinstance(cfg, dict) else cfg])
    return out


def _refine_sm120_grouped_masked_mxfp8_mxfp4_tuning_config(
    layer_config: "HummingLayerConfig",
    tuning_config: list[list[Any]],
    *,
    gemm_type: "HummingGemmType",
    use_f16_accum: bool,
    use_batch_invariant: bool,
) -> list[list[Any]]:
    """SM120 MXFP8xMXFP4 GROUPED_MASKED / GROUPED_CONTIGUOUS tuning refinement.

    Includes D15 large-M baseline fallback (when VLLM_HUMMING_SM120_TUNE=0)
    and D17 silicon-verified Decode + Track 1B low-M + Prefill overrides."""
    from vllm.utils.humming import GemmType as HummingGemmType

    if not (
        tuning_config
        and has_humming()
        and not use_f16_accum
        and not use_batch_invariant
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
        and layer_config.num_experts
        and layer_config.a_dtype.is_floating_point_type
        and layer_config.a_dtype.num_bits == 8
        and layer_config.b_dtype.is_floating_point_type
        and layer_config.b_dtype.num_bits == 4
    ):
        return tuning_config

    mode = _humming_tune_mode()
    if mode == "off":
        # Preserve exact D15 behavior when D17 tuning is opted out.
        if gemm_type != HummingGemmType.GROUPED_MASKED:
            return tuning_config
        split_m = _SM120_MXFP8_MXFP4_MIN_VALID_SHAPE_M
        refined: list[list[Any]] = []
        for lo, hi, cfg in tuning_config:
            if hi <= split_m or not isinstance(cfg, dict):
                refined.append([lo, hi, dict(cfg) if isinstance(cfg, dict) else cfg])
                continue
            if lo < split_m:
                refined.append([lo, split_m, dict(cfg)])
                seg_lo = split_m
            else:
                seg_lo = lo
            new_cfg = dict(cfg)
            bs = tuple(new_cfg.get("block_shape", ()))
            ws = tuple(new_cfg.get("warp_shape", ()))
            if (
                bs == (64, 256, 64)
                and len(ws) == 3
                and new_cfg.get("mma_type") == "mxmma"
                and bool(new_cfg.get("use_warp_spec", False))
            ):
                new_cfg["use_stream_k"] = False
                if int(new_cfg.get("num_stages", 4)) < 6:
                    cand = dict(new_cfg)
                    cand["num_stages"] = 6
                    if _validate_sm120_mxfp8_mxfp4_cfg(layer_config, gemm_type, cand):
                        new_cfg["num_stages"] = 6
            refined.append([seg_lo, hi, new_cfg])
        return _merge_tuning_intervals(refined)

    num_experts = int(layer_config.num_experts)
    masked_tune_on = envs.VLLM_HUMMING_MASKED_TUNE
    prefill_2cta_on = envs.VLLM_HUMMING_MASKED_PREFILL_2CTA
    low_m_opt_mode = _humming_masked_low_m_opt_mode()
    low_m_max_m = max(0, int(envs.VLLM_HUMMING_MASKED_LOW_M_MAX_M))
    low_m_opt_active = low_m_opt_mode != "off" and low_m_max_m > 0
    enable_decode = mode in ("all", "decode_only") and gemm_type in (
        HummingGemmType.GROUPED_MASKED,
        HummingGemmType.GROUPED_CONTIGUOUS,
    )
    enable_prefill = mode in ("all", "prefill_only") and gemm_type in (
        HummingGemmType.GROUPED_MASKED,
        HummingGemmType.GROUPED_CONTIGUOUS,
    )
    # Gate Prefill 80x256x128: D20 uses max(4096, 64 * E) + 1; D21-1 raises to
    # max(4096, 128 * E) + 1 so 5P/1P EP4 E=96/100 vm=4096..11151 keep
    # (48/64, 256, 64) stg=6 ws=1 while b11040 vm>=16896 still hit 80x256x128.
    default_prefill_cut = (
        max(4096, 128 * num_experts) + 1
        if masked_tune_on
        else max(4096, 64 * num_experts) + 1
    )
    min_m_override = int(envs.VLLM_HUMMING_PREFILL_2CTA_MIN_M)
    if (
        prefill_2cta_on
        and min_m_override != 4097
        and min_m_override > 0
        and num_experts <= 32
    ):
        prefill_cut = min_m_override
    else:
        prefill_cut = default_prefill_cut
    decode_upper = (
        max(_SM120_MXFP8_MXFP4_MIN_VALID_SHAPE_M, prefill_cut)
        if masked_tune_on
        else _SM120_MXFP8_MXFP4_MIN_VALID_SHAPE_M
    )

    # Collect boundary cuts so each rule applies cleanly to exact M ranges.
    cuts: list[int] = [prefill_cut, _SM120_MXFP8_MXFP4_MIN_VALID_SHAPE_M]
    if enable_decode:
        cuts.extend([33, 1025])
        if low_m_opt_active:
            cuts.append(low_m_max_m + 1)
        if masked_tune_on and 4 <= num_experts <= _SM120_SAWTOOTH_MAX_EXPERTS:
            cuts.extend([56 * num_experts, 90 * num_experts])
        for lo, hi, cfg in tuning_config:
            if isinstance(cfg, dict) and "block_shape" in cfg:
                bm = int(cfg["block_shape"][0])
                cuts.append(num_experts * bm + 1)
                cuts.append(int(0.75 * num_experts * bm) + 1)

    split_intervals = _split_intervals(tuning_config, cuts)

    # Pre-validate static target overrides once per layer_config.
    prefill_template: dict[str, Any] | None = None
    if enable_prefill:
        if (
            prefill_2cta_on
            and gemm_type
            in (HummingGemmType.GROUPED_MASKED, HummingGemmType.GROUPED_CONTIGUOUS)
            and num_experts >= 16
        ):
            # Tier 1: D22 champion (48x256x128 c=2 stg=2 TMA tma_c=False) fits
            # GROUPED_MASKED (E<=199) and GROUPED_CONTIGUOUS (E<=95) at 50,176 B
            # per CTA (2x = 100,352 <= 101,376 B). Larger-E GROUPED_CONTIGUOUS
            # (e.g. 5P E=96/100/104/128) exceeds the 49 KB/CTA SMEM limit due to
            # expert_offset[E+1] + load_mbar and must fall back cleanly to the
            # production-verified 8-warp 80x256x128 w80x32 stg=3 c=1 TMA kernel
            # (cp.async 48x256 c=2 regresses heavily under Zipf + 32-SM comm +
            # 600W power wall on c33: W13 +7.6 ms, W2 +19.6 ms).
            cand_pf_c2 = {
                "mma_type": "mxmma",
                "block_shape": (48, 256, 128),
                "warp_shape": (48, 64, 128),
                "num_stages": 2,
                "num_ctas_per_sm": 2,
                "use_stream_k": False,
                "use_warp_spec": False,
                "use_tma": True,
                "use_tma_c": False,
                "use_pdl": True,
                "smem_reuse_mode": "last_stage",
                "evict_weights_first": False,
            }
            if _validate_sm120_mxfp8_mxfp4_cfg(layer_config, gemm_type, cand_pf_c2):
                prefill_template = cand_pf_c2
        if prefill_template is None:
            cand_pf = {
                "mma_type": "mxmma",
                "block_shape": (80, 256, 128),
                "warp_shape": (80, 32, 128),
                "num_stages": 3,
                "num_ctas_per_sm": 1,
                "use_stream_k": False,
                "use_warp_spec": False,
                "use_tma": True,
                "smem_reuse_mode": "last_stage",
                "evict_weights_first": False,
            }
            if _validate_sm120_mxfp8_mxfp4_cfg(layer_config, gemm_type, cand_pf):
                prefill_template = cand_pf

    masked_low_m_opt_template: dict[str, Any] | None = None
    if (
        enable_decode
        and low_m_opt_active
        and gemm_type
        in (HummingGemmType.GROUPED_MASKED, HummingGemmType.GROUPED_CONTIGUOUS)
        and num_experts <= _SM120_MASKED_LOW_M_OPT_MAX_EXPERTS
    ):
        masked_low_m_opt_template = _build_sm120_masked_low_m_opt_template(
            layer_config, gemm_type, low_m_opt_mode
        )

    low_m_template: dict[str, Any] | None = None
    if (
        enable_decode
        and masked_low_m_opt_template is None
        and gemm_type == HummingGemmType.GROUPED_MASKED
        and num_experts <= 8
    ):
        cand_low = {
            "mma_type": "mxmma",
            "block_shape": (16, 128, 128),
            "warp_shape": (16, 32, 128),
            "num_stages": 4,
            "num_ctas_per_sm": 2,
            "use_stream_k": False,
            "use_warp_spec": False,
            "use_tma": False,
            "use_pdl": True,
            "smem_reuse_mode": "last_stage",
            "evict_weights_first": True,
        }
        if _validate_sm120_mxfp8_mxfp4_cfg(layer_config, gemm_type, cand_low):
            low_m_template = cand_low

    refined = []
    for lo, hi, cfg in split_intervals:
        if not isinstance(cfg, dict):
            refined.append([lo, hi, cfg])
            continue
        new_cfg = dict(cfg)

        # 1) Large-M Prefill override (GM & GC): 2-CTA/SM when enabled, else 80x256x128
        if prefill_template is not None and lo >= prefill_cut:
            # Drop any stale per-operand TMA overrides before applying template.
            for k in (
                "use_tma_a",
                "use_tma_b",
                "use_tma_c",
                "use_tma_as",
                "use_tma_as2",
                "use_tma_bs",
                "use_tma_bs2",
                "use_tma_bzp",
                "use_tma_bias",
            ):
                new_cfg.pop(k, None)
            new_cfg.update(prefill_template)
            refined.append([lo, hi, new_cfg])
            continue

        # 2) Decode / sub-prefill_cut overrides (GM & GC)
        if enable_decode and hi <= decode_upper:
            # 2a-opt) Opt-in low-M narrow-BN 2-CTA/SM override
            # (VLLM_HUMMING_MASKED_LOW_M_OPT=1|bn64|bn128, M <= MAX_M, E <= 64)
            if masked_low_m_opt_template is not None and hi <= low_m_max_m + 1:
                for k in _STALE_TMA_KEYS:
                    new_cfg.pop(k, None)
                new_cfg.update(masked_low_m_opt_template)
                refined.append([lo, hi, new_cfg])
                continue

            # 2a) Track 1B low-M (M <= 32, E <= 8, GROUPED_MASKED)
            if low_m_template is not None and hi <= 33 and lo >= 4:
                for k in _STALE_TMA_KEYS:
                    new_cfg.pop(k, None)
                new_cfg.update(low_m_template)
                refined.append([lo, hi, new_cfg])
                continue

            bs = tuple(new_cfg.get("block_shape", ()))
            ws = tuple(new_cfg.get("warp_shape", ()))
            if len(bs) == 3 and len(ws) == 3 and new_cfg.get("mma_type") == "mxmma":
                # Eliminate intra-CTA K-split (block_k > warp_k) on block_m >= 32:
                # for small local expert counts (e.g. 2-wave Draft E=2/3/4/5),
                # Humming's grid heuristic halves block_n and doubles block_k while
                # keeping warp_k=64, triggering a 10-25x slowdown on SM120.
                if masked_tune_on and lo >= 33 and int(bs[0]) >= 32 and bs[2] > ws[2]:
                    bm_orig = int(bs[0])
                    cand_wide = dict(new_cfg)
                    cand_wide["block_shape"] = (bm_orig, 256, 64)
                    cand_wide["warp_shape"] = (bm_orig, 32, 64)
                    cand_wide["num_stages"] = max(4, int(new_cfg.get("num_stages", 4)))
                    cand_wide["use_warp_spec"] = True
                    cand_wide["use_tma"] = True
                    cand_wide["use_stream_k"] = True
                    if _validate_sm120_mxfp8_mxfp4_cfg(
                        layer_config, gemm_type, cand_wide
                    ):
                        new_cfg = cand_wide
                        bs = (bm_orig, 256, 64)
                        ws = (bm_orig, 32, 64)
                    else:
                        cand_noks = dict(new_cfg)
                        cand_noks["warp_shape"] = (bm_orig, int(ws[1]), int(bs[2]))
                        cand_noks["use_warp_spec"] = False
                        cand_noks["use_stream_k"] = False
                        if _validate_sm120_mxfp8_mxfp4_cfg(
                            layer_config, gemm_type, cand_noks
                        ):
                            new_cfg = cand_noks
                            ws = (bm_orig, int(ws[1]), int(bs[2]))

                # D21-1: Fix Sm120Heuristics sawtooth drop (64 -> 48 -> 64) for
                # 4 <= E <= 64 in [56*E, 90*E] by upgrading (48, 256, 64) to
                # (64, 256, 64) stg=6 evict_weights_first=True.
                if (
                    masked_tune_on
                    and 4 <= num_experts <= _SM120_SAWTOOTH_MAX_EXPERTS
                    and bs == (48, 256, 64)
                    and bool(new_cfg.get("use_warp_spec", False))
                    and lo >= 56 * num_experts
                    and hi <= 90 * num_experts
                ):
                    cand_sawtooth = dict(new_cfg)
                    cand_sawtooth["block_shape"] = (64, 256, 64)
                    cand_sawtooth["warp_shape"] = (64, 32, 64)
                    cand_sawtooth["num_stages"] = 6
                    cand_sawtooth["evict_weights_first"] = True
                    if _validate_sm120_mxfp8_mxfp4_cfg(
                        layer_config, gemm_type, cand_sawtooth
                    ):
                        new_cfg = cand_sawtooth
                        bs = (64, 256, 64)
                        ws = (64, 32, 64)

                bm = int(bs[0])
                # 2b) Fix sm120.py:252 `block_m / 2` bug -> evict_weights_first=True
                # whenever tokens_per_expert <= block_m (at most 1 M-tile/expert).
                if hi <= num_experts * bm + 1:
                    new_cfg["evict_weights_first"] = True

                # 2c) Track 1A Decode & Draft (and D21-1 5P/1P EP4 up to E<=128):
                # Upgrade num_stages 4 -> 6 on warp-specialized (32/48/64, 256, 64).
                # Gate (16, 256, 64) to E > 18 (e.g., single-node EP8 / 5P EP4) so
                # multi-node EP24/EP28 decode (5 <= E <= 8) never disables Stream-K
                # on bm=16 (which regressed 3D EP24 ITL P90 by +6.47 ms).
                min_2c_experts = 2 if masked_tune_on else 4
                max_2c_experts = 128 if masked_tune_on else 18
                valid_2c_bs = (
                    ((16, 256, 64), (32, 256, 64), (48, 256, 64), (64, 256, 64))
                    if num_experts > 18
                    else ((32, 256, 64), (48, 256, 64), (64, 256, 64))
                )
                min_2c_lo = 0 if low_m_opt_active else 33
                if (
                    lo >= min_2c_lo
                    and min_2c_experts <= num_experts <= max_2c_experts
                    and bs in valid_2c_bs
                    and bool(new_cfg.get("use_warp_spec", False))
                ):
                    # Disable Stream-K only when the output grid is near-full
                    # (5 <= E <= 8) and strictly single-wave low-skew.
                    # For E <= 4 (e.g. 2-wave Draft), E * (N / 256) <= 80 tiles
                    # underfills 156+ SMs, so keeping Stream-K enabled is faster.
                    single_wave_safe = (
                        5 <= num_experts <= 8 and hi <= int(0.75 * num_experts * bm) + 1
                    )
                    if single_wave_safe:
                        new_cfg["use_stream_k"] = False
                    if int(new_cfg.get("num_stages", 4)) < 6:
                        for target_stg in (6, 5):
                            cand = dict(new_cfg)
                            cand["num_stages"] = target_stg
                            if _validate_sm120_mxfp8_mxfp4_cfg(
                                layer_config, gemm_type, cand
                            ):
                                new_cfg["num_stages"] = target_stg
                                break

        refined.append([lo, hi, new_cfg])

    return _merge_tuning_intervals(refined)


def _estimate_indexed_m_tiles(
    num_experts: int, valid_shape_m: int, block_m: int
) -> int:
    """Expected M-tile count for INDEXED MoE under uniform routing."""
    if valid_shape_m <= 0 or num_experts <= 0 or block_m <= 0:
        return 0
    active_experts = num_experts * (1.0 - (1.0 - 1.0 / num_experts) ** valid_shape_m)
    overflow_tiles = max(0, (valid_shape_m - num_experts) // block_m)
    return max(
        math.ceil(valid_shape_m / block_m), int(round(active_experts)) + overflow_tiles
    )


def _indexed_stream_k_off_cut(
    num_experts: int,
    shape_n: int,
    block_m: int,
    block_n: int,
    num_sms: int,
) -> int:
    """Smallest valid_shape_m whose expected output tiles reach 2 * num_sms."""
    n_tiles = max(1, shape_n // block_n)
    target_tiles = 2 * max(1, num_sms)
    if _estimate_indexed_m_tiles(num_experts, 1, block_m) * n_tiles >= target_tiles:
        return 1
    lo, hi = 1, max(target_tiles * block_m, num_experts * block_m)
    while lo < hi:
        mid = (lo + hi) // 2
        if (
            _estimate_indexed_m_tiles(num_experts, mid, block_m) * n_tiles
            >= target_tiles
        ):
            hi = mid
        else:
            lo = mid + 1
    return lo


_INDEXED_W13_PROFILES: dict[
    str, tuple[tuple[int, int, int], tuple[int, int, int], int, int, bool]
] = {
    # PAD_N=64 (BN=64, N=576, K=5120) — all verified 0/0 spills via sm_120a nvcc
    "bk128_c2_s6": ((16, 64, 128), (16, 16, 128), 2, 6, False),
    "bk128_c3_s4": ((16, 64, 128), (16, 16, 128), 3, 4, False),
    "bk128_c4_s3": ((16, 64, 128), (16, 16, 128), 4, 3, False),
    "bk256_kw1_c2_s3": ((16, 64, 256), (16, 16, 256), 2, 3, False),
    "bk256_kw2_c2_s3": ((16, 64, 256), (16, 32, 128), 2, 3, False),
    "bk128_mw2_c4_s3": ((16, 64, 128), (16, 32, 128), 4, 3, False),
    "bk64_c3_s4": ((16, 64, 64), (16, 16, 64), 3, 4, False),
    "bk128_ws1_c2_s6": ((16, 64, 128), (16, 16, 128), 2, 6, True),
    "bk256_ws1_c2_s3": ((16, 64, 256), (16, 32, 128), 2, 3, True),
    # PAD_N=128 (BN=128, N=640, K=5120) — verified 0/0 spills via sm_120a nvcc
    "bn128_bk128_c2_s4": ((16, 128, 128), (16, 32, 128), 2, 4, False),
    "bn128_bk256_c2_s2": ((16, 128, 256), (16, 32, 256), 2, 2, False),
    "bn128_bk128_ws1_c2_s4": ((16, 128, 128), (16, 32, 128), 2, 4, True),
}

_INDEXED_W2_PROFILES: dict[
    str, tuple[tuple[int, int, int], tuple[int, int, int], int, int, bool]
] = {
    # PAD_N=64 (K=320, bk=64) — verified 0/0 spills via sm_120a nvcc
    "w2_bn128_wn16_c2_s4": ((16, 128, 64), (16, 16, 64), 2, 4, False),
    "w2_bn128_wn32_c2_s4": ((16, 128, 64), (16, 32, 64), 2, 4, False),
    "w2_bn64_wn16_c3_s4": ((16, 64, 64), (16, 16, 64), 3, 4, False),
    "w2_bn64_wn16_c4_s4": ((16, 64, 64), (16, 16, 64), 4, 4, False),
    # PAD_N=128 (K=384, bk=128) — verified 0/0 spills via sm_120a nvcc
    "w2_p128_bn128_wn16_c2_s3": ((16, 128, 128), (16, 16, 128), 2, 3, False),
    "w2_p128_bn128_wn32_c2_s3": ((16, 128, 128), (16, 32, 128), 2, 3, False),
}


def _indexed_w2_2cta_enabled() -> bool:
    raw = str(envs.VLLM_HUMMING_INDEXED_W2_2CTA).strip().lower()
    if raw in ("", "auto"):
        return bool(envs.VLLM_HUMMING_INDEXED_W13_2CTA)
    return raw in ("1", "true", "yes", "on")


def _parse_indexed_profile() -> tuple[str | None, str | None]:
    raw = str(envs.VLLM_HUMMING_INDEXED_PROFILE).strip()
    if not raw:
        return None, None
    w13_prof: str | None = None
    w2_prof: str | None = None
    for part in (p.strip() for p in raw.split(",") if p.strip()):
        if "=" in part:
            k, v = (x.strip() for x in part.split("=", 1))
            if k == "w13":
                w13_prof = v
            elif k == "w2":
                w2_prof = v
        elif part.startswith("w2_"):
            w2_prof = part
        else:
            w13_prof = part
    return w13_prof, w2_prof


_INDEXED_W13_2CTA_PREFILL_DEFAULT_MIN_M = 768


def _indexed_w13_2cta_min_m() -> int:
    """Minimum valid_shape_m (inclusive) for SM120 INDEXED W13 2-CTA/SM.

    When `VLLM_HUMMING_INDEXED_W13_2CTA_MIN_M` is unset, defaults to 768
    (prefill M >= 128 at topk=6) when `VLLM_HUMMING_INDEXED_LOW_M_OPT=1`,
    keeping decode at 1 CTA/SM while preserving prefill 2-CTA; otherwise 0
    for backward compatibility.
    """
    override = envs.VLLM_HUMMING_INDEXED_W13_2CTA_MIN_M
    if override is not None:
        return max(0, int(override))
    if envs.VLLM_HUMMING_INDEXED_LOW_M_OPT:
        return _INDEXED_W13_2CTA_PREFILL_DEFAULT_MIN_M
    return 0


def _select_indexed_low_m_candidate(
    layer_config: "HummingLayerConfig",
    gemm_type: "HummingGemmType",
    tma_base: dict[str, Any],
    *,
    bm: int,
    bn: int,
    shape_n: int,
    shape_k: int,
    allow_w2_bn64: bool,
) -> dict[str, Any] | None:
    """Select an SMEM/register-validated narrow-BN (`bn=64`) SM120 INDEXED tile
    at ultra-low M (`valid_shape_m <= VLLM_HUMMING_INDEXED_LOW_M_MAX_M`).

    - Deep-K narrow-N W13 (`shape_k >= 2048, shape_n <= 1024`, e.g. `N=640,
      bn=128`): shrinks `bn` to `64` at `num_ctas_per_sm=1` with
      `use_stream_k=True`, doubling output N-tiles (5 -> 10) and avoiding
      2-CTA decode regression.
    - Shallow-K wide-N W2 (`shape_k <= 512, shape_n >= 2048`, e.g. `N=5120`):
      when `bn=128` still underfills `2 * num_sms` (e.g. `M=1`), shrinks `bn`
      to `64` (`80` N-tiles -> `480+` CTAs) using verified 0-spill tiles.
    """
    if bm != 16 or bn <= 64 or shape_n % 64 != 0:
        return None

    specs: list[
        tuple[tuple[int, int, int], tuple[int, int, int], int, int, bool]
    ] = []
    if shape_k >= 2048 and shape_n <= 1024:
        specs.extend(
            [
                ((16, 64, 128), (16, 16, 128), 1, 6, True),
                ((16, 64, 256), (16, 16, 256), 1, 3, True),
                ((16, 64, 128), (16, 16, 128), 1, 4, True),
            ]
        )
    elif allow_w2_bn64 and shape_k <= 512 and shape_n >= 2048:
        if shape_k % 128 != 0 and (
            shape_k % 64 == 0
            or _allows_w2_exact_partial_k(layer_config, shape_k, 64)
        ):
            specs.extend(
                [
                    ((16, 64, 64), (16, 16, 64), 2, 4, False),
                    ((16, 64, 64), (16, 16, 64), 1, 4, False),
                ]
            )
        elif shape_k % 128 == 0:
            specs.extend(
                [
                    ((16, 64, 128), (16, 16, 128), 2, 3, False),
                    ((16, 64, 128), (16, 16, 128), 1, 3, False),
                ]
            )
    else:
        return None

    for bs_cand, ws_cand, ctas_cand, stg_cand, sk_cand in specs:
        _, cand_bn, cand_bk = bs_cand
        allow_partial_k = _allows_w2_exact_partial_k(layer_config, shape_k, cand_bk)
        if shape_n % cand_bn != 0 or (shape_k % cand_bk != 0 and not allow_partial_k):
            continue
        max_stg = min(stg_cand, max(2, math.ceil(shape_k / cand_bk)))
        for srm in ("last_stage", "all_stages"):
            for stages in range(max_stg, 1, -1):
                cand = dict(tma_base)
                cand.update(
                    block_shape=bs_cand,
                    warp_shape=ws_cand,
                    num_ctas_per_sm=ctas_cand,
                    num_stages=stages,
                    smem_reuse_mode=srm,
                    use_warp_spec=False,
                    use_stream_k=sk_cand,
                    evict_weights_first=True,
                )
                if _validate_sm120_mxfp8_mxfp4_cfg(layer_config, gemm_type, cand):
                    return cand
    return None


def _select_indexed_multi_cta_candidate(
    layer_config: "HummingLayerConfig",
    gemm_type: "HummingGemmType",
    tma_base: dict[str, Any],
    *,
    bm: int,
    bn: int,
    shape_n: int,
    shape_k: int,
    disable_sk: bool,
    hi: int | None = None,
    w13_2cta_allowed: bool = True,
) -> dict[str, Any] | None:
    """D20-1b SM120 INDEXED multi-CTA candidate selector for W13 and W2.

    For W2 (`shape_k <= 512`, `shape_n >= 2048`), stock SM120 INDEXED heuristics
    choose `(32|48|64|80, 256, 64)` with large per-warp tiles, which blows past
    the 255-register hardware cap and spills kilobytes/thread to local memory
    on prefill. Replacing these tiles with the
    0-spill 2-CTA/SM `(16, 128, 64)` (`warp_shape=(16, 16, 64)`) kernel runs 5-9x
    faster with bit-exact 0-ULP output and zero extra fatbin compilation.
    """
    if not disable_sk:
        return None
    w13_prof, w2_prof = _parse_indexed_profile()

    specs: list[tuple[tuple[int, int, int], tuple[int, int, int], int, int, bool]] = []
    # The caller splits at one 16-row tile per expert. Only larger buckets
    # exhibited spilling on 64x64 W13 and 80x256 W2.
    num_experts = int(getattr(layer_config, "num_experts", 0) or 0)
    large = hi is not None and num_experts > 0 and hi > 16 * num_experts
    # Deep-K narrow-N W13 regime (e.g. N=576/640, K=5120): replace 1-CTA
    # block_k=512 (smem=80KB, 4 K-warps) with 0-spill 2+ CTA/SM kw=1 tiles.
    if (
        (bm == 16 or (large and (bm, bn) == (64, 64)))
        and w13_2cta_allowed
        and envs.VLLM_HUMMING_INDEXED_W13_2CTA
        and shape_k >= 2048
        and shape_n <= 1024
        and bn in (64, 128)
    ):
        if w13_prof == "base":
            return None
        if w13_prof is not None and w13_prof in _INDEXED_W13_PROFILES:
            specs.append(_INDEXED_W13_PROFILES[w13_prof])
        elif bn == 64:
            specs.extend(
                [
                    _INDEXED_W13_PROFILES["bk128_c2_s6"],
                    _INDEXED_W13_PROFILES["bk256_kw1_c2_s3"],
                    _INDEXED_W13_PROFILES["bk128_c3_s4"],
                ]
            )
        else:
            specs.extend(
                [
                    _INDEXED_W13_PROFILES["bn128_bk128_c2_s4"],
                    _INDEXED_W13_PROFILES["bn128_bk256_c2_s2"],
                ]
            )
    # Shallow-K wide-N W2 regime (e.g. N=5120, K=288/320 -> bk=64, 5 k-tiles):
    # D19 missed 2 CTAs/SM because num_k_tiles=5 > 4, and BN=256 at bm>=32
    # spills to local memory (r=255, 1.5-3.0 ms/layer). BN=128 WN=16 bm=16
    # ctas=2 stg=4 is 128 regs, 0/0 spills, and 5-9x faster across decode & prefill.
    elif (
        _indexed_w2_2cta_enabled()
        and (bm in (16, 32, 48, 64) or (large and (bm, bn) == (80, 256)))
        and shape_k <= 512
        and shape_n >= 2048
        and shape_n % 128 == 0
    ):
        if w2_prof == "w2_base":
            return None
        if w2_prof is not None and w2_prof in _INDEXED_W2_PROFILES:
            specs.append(_INDEXED_W2_PROFILES[w2_prof])
        elif shape_k % 128 != 0 and (
            shape_k % 64 == 0 or _allows_w2_exact_partial_k(layer_config, shape_k, 64)
        ):
            specs.extend(
                [
                    _INDEXED_W2_PROFILES["w2_bn128_wn16_c2_s4"],
                    _INDEXED_W2_PROFILES["w2_bn128_wn32_c2_s4"],
                ]
            )
        else:
            # PAD_N=128 W2 (K=384, bk=128) is already 2 CTAs/SM (106r, 0 spills)
            # under D19; keep unless explicitly overridden via profile.
            return None
    else:
        return None

    for bs_cand, ws_cand, ctas_cand, stg_cand, wspec_cand in specs:
        cand_bm, cand_bn, cand_bk = bs_cand
        allow_partial_k = _allows_w2_exact_partial_k(layer_config, shape_k, cand_bk)
        if shape_n % cand_bn != 0 or (shape_k % cand_bk != 0 and not allow_partial_k):
            continue
        evict_cand = (
            True
            if (hi is None or num_experts <= 0)
            else (hi <= num_experts * cand_bm)
        )
        max_stg = min(stg_cand, max(2, math.ceil(shape_k / cand_bk)))
        for srm in ("last_stage", "all_stages"):
            for stages in range(max_stg, 1, -1):
                cand = dict(tma_base)
                cand.update(
                    block_shape=bs_cand,
                    warp_shape=ws_cand,
                    num_ctas_per_sm=ctas_cand,
                    num_stages=stages,
                    smem_reuse_mode=srm,
                    use_warp_spec=wspec_cand,
                    use_stream_k=False,
                    evict_weights_first=evict_cand,
                )
                if _validate_sm120_mxfp8_mxfp4_cfg(layer_config, gemm_type, cand):
                    return cand
    return None


def _refine_sm120_indexed_mxfp8_mxfp4_tuning_config(
    layer_config: "HummingLayerConfig",
    tuning_config: list[list[Any]],
    *,
    gemm_type: "HummingGemmType",
    use_f16_accum: bool,
    use_batch_invariant: bool,
    num_sms: int,
) -> list[list[Any]]:
    """D19-TP8 + D20-1b SM120 INDEXED MXFP8xMXFP4 tuning refinement.

    Promotes cp.async low-bit INDEXED tiles to TMA-B (`use_tma_b=True`,
    `use_tma_a=False`, `use_tma_c=False`), fixes `evict_weights_first=True`
    for `tokens_per_expert <= block_m`, disables Stream-K once output tiles
    reach `2 * num_sms`, and fits the deepest SMEM/register-legal pipeline
    stages while preserving `block_m` alignment across w13/w2 and D18-1/D20-1a
    fused W13+SiLU+MXFP8 compatibility.

    When `VLLM_HUMMING_INDEXED_W13_2CTA=1`, additionally reshapes 1-CTA
    deep-K W13 (`block_k=512`, `smem=80KB`) and shallow-K W2 (`K=320`) tiles
    into spill-free 2+ CTA/SM configs verified on SM120 (`sm_120a`).
    """
    from vllm.utils.humming import GemmType as HummingGemmType

    indexed_tune_on = bool(envs.VLLM_HUMMING_INDEXED_SM120_TUNE)
    indexed_2cta_on = bool(envs.VLLM_HUMMING_INDEXED_W13_2CTA) or (
        str(envs.VLLM_HUMMING_INDEXED_W2_2CTA).strip().lower()
        in ("1", "true", "yes", "on")
    )
    indexed_low_m_on = bool(envs.VLLM_HUMMING_INDEXED_LOW_M_OPT)
    low_m_max_m = max(0, int(envs.VLLM_HUMMING_INDEXED_LOW_M_MAX_M))
    low_m_opt_active = indexed_low_m_on and low_m_max_m > 0
    w13_2cta_min_m = _indexed_w13_2cta_min_m()
    if not (
        (indexed_tune_on or indexed_2cta_on or low_m_opt_active)
        and tuning_config
        and has_humming()
        and gemm_type == HummingGemmType.INDEXED
        and not use_f16_accum
        and not use_batch_invariant
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
        and layer_config.num_experts
        and int(layer_config.num_experts) >= 64
        and layer_config.a_dtype.is_floating_point_type
        and layer_config.a_dtype.num_bits == 8
        and layer_config.b_dtype.is_floating_point_type
        and layer_config.b_dtype.num_bits == 4
    ):
        return tuning_config

    num_experts = int(layer_config.num_experts)
    shape_n = int(layer_config.shape_n)
    shape_k = int(layer_config.shape_k)
    if shape_n <= 0 or shape_k <= 0:
        return tuning_config

    is_w13_shape = shape_k >= 2048 and shape_n <= 1024
    is_w2_shape = shape_k <= 512 and shape_n >= 2048
    w2_bn64_hi = 0
    cuts: list[int] = []
    if (_indexed_w2_2cta_enabled() and is_w2_shape) or (
        envs.VLLM_HUMMING_INDEXED_W13_2CTA and is_w13_shape
    ):
        cuts.append(num_experts * 16)
    if low_m_opt_active:
        cuts.append(low_m_max_m)
        if is_w2_shape and shape_n % 128 == 0:
            cut_bn128 = _indexed_stream_k_off_cut(
                num_experts, shape_n, 16, 128, num_sms
            )
            w2_bn64_hi = min(low_m_max_m, cut_bn128)
            if w2_bn64_hi > 0:
                cuts.append(w2_bn64_hi)
    if w13_2cta_min_m > 1 and envs.VLLM_HUMMING_INDEXED_W13_2CTA and is_w13_shape:
        cuts.append(w13_2cta_min_m - 1)
    for _, _, cfg in tuning_config:
        if isinstance(cfg, dict) and "block_shape" in cfg:
            bm, bn, _ = map(int, cfg["block_shape"])
            if bm > 0 and bn > 0:
                cuts.append(num_experts * bm + 1)
                cuts.append(
                    _indexed_stream_k_off_cut(num_experts, shape_n, bm, bn, num_sms)
                )
    split_intervals = _split_intervals(tuning_config, cuts)

    refined: list[list[Any]] = []
    for lo, hi, cfg in split_intervals:
        if not isinstance(cfg, dict):
            refined.append([lo, hi, cfg])
            continue
        new_cfg = dict(cfg)
        bs = tuple(new_cfg.get("block_shape", ()))
        ws = tuple(new_cfg.get("warp_shape", ()))
        if len(bs) != 3 or len(ws) != 3 or new_cfg.get("mma_type") != "mxmma":
            refined.append([lo, hi, new_cfg])
            continue

        bm, bn, bk = map(int, bs)
        if bm > 64 and not (
            is_w2_shape
            and (bm, bn, bk) == (80, 256, 64)
            and lo >= 16 * num_experts
            and _indexed_w2_2cta_enabled()
        ):
            refined.append([lo, hi, new_cfg])
            continue
        allow_partial_k = _allows_w2_exact_partial_k(layer_config, shape_k, bk)
        if (
            bk <= 0
            or bn <= 0
            or (shape_k % bk != 0 and not allow_partial_k)
            or shape_n % bn != 0
        ):
            refined.append([lo, hi, new_cfg])
            continue

        is_low_m = low_m_opt_active and bm == 16 and hi <= low_m_max_m
        evict = hi <= num_experts * bm + 1
        n_tiles = max(1, shape_n // bn)
        est_out_tiles = _estimate_indexed_m_tiles(num_experts, max(lo, 1), bm) * n_tiles
        disable_sk = est_out_tiles >= 2 * max(1, num_sms)
        if is_low_m and is_w13_shape:
            # Low-M W13 (`valid_shape_m <= 48`): keep Stream-K active across
            # deep K-tiles (unfused W13) and disable 2-CTA on decode.
            disable_sk = False
            new_cfg["use_stream_k"] = True
        if evict:
            new_cfg["evict_weights_first"] = True
        if disable_sk:
            new_cfg["use_stream_k"] = False

        num_k_tiles = max(2, math.ceil(shape_k / bk))
        cur_ctas = (
            1
            if (is_low_m and is_w13_shape)
            else int(new_cfg.get("num_ctas_per_sm", 1))
        )
        # Build TMA-B-only base (INDEXED requires use_tma_a/c/as/as2=False).
        tma_base = dict(new_cfg)
        tma_base.update(
            use_tma=True,
            use_tma_a=False,
            use_tma_b=True,
            use_tma_c=False,
            use_tma_as=False,
            use_tma_as2=False,
            use_warp_spec=False,
            output_chunk_rows=0,
        )
        chosen: dict[str, Any] | None = None
        if is_low_m:
            chosen = _select_indexed_low_m_candidate(
                layer_config,
                gemm_type,
                tma_base,
                bm=bm,
                bn=bn,
                shape_n=shape_n,
                shape_k=shape_k,
                allow_w2_bn64=is_w2_shape and w2_bn64_hi > 0 and hi <= w2_bn64_hi,
            )
        w13_2cta_allowed = (w13_2cta_min_m <= 0) or (lo >= w13_2cta_min_m - 1)
        multi_cta_disable_sk = disable_sk or (
            is_low_m and is_w2_shape and w2_bn64_hi > 0 and lo >= w2_bn64_hi
        )
        if chosen is None and indexed_2cta_on:
            chosen = _select_indexed_multi_cta_candidate(
                layer_config,
                gemm_type,
                tma_base,
                bm=bm,
                bn=bn,
                shape_n=shape_n,
                shape_k=shape_k,
                disable_sk=multi_cta_disable_sk,
                hi=hi,
                w13_2cta_allowed=w13_2cta_allowed,
            )
        if bm > 64 and chosen is None:
            refined.append([lo, hi, cfg])
            continue
        if chosen is None and (indexed_tune_on or (is_low_m and is_w13_shape)):
            # Cap stages at 4 when bk==64 & wspec=False (hard livelock guard).
            max_stage_cap = 4 if bk == 64 else 6
            max_stages = min(max_stage_cap, num_k_tiles)
            # For shallow-K (e.g. W2 K=320/384), prefer 2 CTAs/SM when legal.
            cta_order = (
                (2, cur_ctas)
                if (num_k_tiles <= 4 and cur_ctas == 1 and disable_sk)
                else (cur_ctas,)
            )
            for ctas in cta_order:
                for srm in ("last_stage", "all_stages"):
                    for stages in range(max_stages, 1, -1):
                        cand = dict(tma_base)
                        cand["num_ctas_per_sm"] = ctas
                        cand["smem_reuse_mode"] = srm
                        cand["num_stages"] = stages
                        if _validate_sm120_mxfp8_mxfp4_cfg(
                            layer_config, gemm_type, cand
                        ):
                            chosen = cand
                            break
                    if chosen is not None:
                        break
                if chosen is not None:
                    break

        if chosen is not None:
            refined.append([lo, hi, chosen])
        else:
            refined.append([lo, hi, new_cfg])

    return _merge_tuning_intervals(refined)


def _refine_sm120_w4a16_tuning_config(
    layer_config: "HummingLayerConfig",
    tuning_config: list[list[Any]],
    *,
    gemm_type: "HummingGemmType",
    use_f16_accum: bool,
    use_batch_invariant: bool,
    l2_cache_size: int,
    num_sms: int,
) -> list[list[Any]]:
    from vllm.utils.humming import GemmType as HummingGemmType

    if gemm_type == HummingGemmType.GROUPED_MASKED:
        out = _refine_sm120_grouped_masked_w4a16_tuning_config(
            layer_config,
            tuning_config,
            gemm_type=gemm_type,
            use_f16_accum=use_f16_accum,
            use_batch_invariant=use_batch_invariant,
            l2_cache_size=l2_cache_size,
        )
        return _refine_sm120_grouped_masked_mxfp8_mxfp4_tuning_config(
            layer_config,
            out,
            gemm_type=gemm_type,
            use_f16_accum=use_f16_accum,
            use_batch_invariant=use_batch_invariant,
        )
    if gemm_type == HummingGemmType.GROUPED_CONTIGUOUS:
        return _refine_sm120_grouped_masked_mxfp8_mxfp4_tuning_config(
            layer_config,
            tuning_config,
            gemm_type=gemm_type,
            use_f16_accum=use_f16_accum,
            use_batch_invariant=use_batch_invariant,
        )
    if gemm_type == HummingGemmType.INDEXED:
        out = _refine_sm120_indexed_w4a16_tuning_config(
            layer_config,
            tuning_config,
            gemm_type=gemm_type,
            use_f16_accum=use_f16_accum,
            use_batch_invariant=use_batch_invariant,
            l2_cache_size=l2_cache_size,
        )
        return _refine_sm120_indexed_mxfp8_mxfp4_tuning_config(
            layer_config,
            out,
            gemm_type=gemm_type,
            use_f16_accum=use_f16_accum,
            use_batch_invariant=use_batch_invariant,
            num_sms=num_sms,
        )
    return tuning_config


def _is_humming_quant_method() -> bool:
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    return (
        vllm_config is not None
        and vllm_config.model_config is not None
        and vllm_config.model_config.quantization == "humming"
    )


def _is_supported_wna16_weight_key(weight_key: QuantKey | None) -> bool:
    if weight_key is None or weight_key.scale2 is not None:
        return False

    group_shape = weight_key.scale.group_shape
    if not (
        group_shape == GroupShape.PER_CHANNEL
        or (group_shape.row == 1 and group_shape.col > 0)
    ):
        return False

    dtype = weight_key.dtype
    if dtype in (INT4_DTYPE, INT8_DTYPE, torch.uint8):
        return True

    return (
        isinstance(dtype, ScalarType)
        and dtype.is_integer()
        and not dtype.is_signed()
        and 2 <= dtype.size_bits <= 8
    )


def is_humming_moe_gemm_type_explicit() -> bool:
    """Return True when the user explicitly pinned VLLM_HUMMING_MOE_GEMM_TYPE."""
    env_gemm_type: str | None = envs.VLLM_HUMMING_MOE_GEMM_TYPE
    return env_gemm_type is not None and env_gemm_type.lower() != "auto"


def get_humming_moe_gemm_type(
    moe_config: FusedMoEConfig | None = None,
    *,
    unquantized_activation: bool = False,
) -> str:
    env_gemm_type: str | None = envs.VLLM_HUMMING_MOE_GEMM_TYPE
    if is_humming_moe_gemm_type_explicit():
        assert env_gemm_type is not None
        env_gemm_type = env_gemm_type.lower()
        if env_gemm_type == "grouped":
            gemm_type = "grouped_contiguous"
        else:
            gemm_type = env_gemm_type
    elif moe_config is not None and moe_config.use_batched_activation_format:
        gemm_type = "grouped_masked"
    elif (
        moe_config is not None
        and moe_config.moe_parallel_config.use_ep
        and not (
            unquantized_activation
            and current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
        )
    ):
        gemm_type = "grouped_contiguous"
    else:
        gemm_type = "indexed"

    logger.info_once(f"Using {gemm_type} gemm for humming moe")  # noqa
    return gemm_type


def _humming_fp8_weight_schema(
    layer: "RoutedExperts", weight: torch.Tensor, weight_scale: torch.Tensor
) -> dict[str, Any]:
    """Build the humming weight schema from the canonical on-device fp8/mxfp8
    tensors (scale dtype/shape, block size), not the producing quant method."""
    # mxfp8: e8m0 group-32 scales (stored as uint8 bytes or e8m0). humming has
    # no compressed-tensors mxfp8 loader; its modelopt schema fits both sources.
    if weight_scale.dtype in (torch.uint8, torch.float8_e8m0fnu):
        return {"quant_method": "modelopt", "quant_algo": "mxfp8"}

    if hasattr(layer, "w13_weight_scale_inv"):
        assert hasattr(layer, "weight_block_size")
        return {"quant_method": "fp8", "weight_block_size": layer.weight_block_size}

    # fp8 (e4m3): recover the strategy from the scale layout (block from
    # weight_block_size, else channel vs tensor by per-expert scale count).
    config: dict[str, Any] = {
        "quant_method": "compressed-tensors",
        "format": "float-quantized",
        "type": "float",
        "num_bits": 8,
        "symmetric": True,
    }
    weight_block_size = getattr(layer, "weight_block_size", None)
    num_experts, num_output = weight.shape[0], weight.shape[-2]
    if weight_block_size is not None:
        config["strategy"] = "block"
        config["block_structure"] = list(weight_block_size)
    elif weight_scale.numel() >= num_experts * num_output:
        config["strategy"] = "channel"
    else:
        config["strategy"] = "tensor"
    return config


def _clone_humming_config_with_num_experts(config: Any, num_experts: int) -> Any:
    if getattr(config, "num_experts", None) == num_experts:
        return config
    if dataclasses.is_dataclass(config) and not isinstance(config, type):
        return dataclasses.replace(config, num_experts=num_experts)
    if hasattr(config, "model_copy"):
        return config.model_copy(update={"num_experts": num_experts})
    cloned = copy.copy(config)
    cloned.num_experts = num_experts
    return cloned


def _slice_expert_tensor(
    tensor: torch.Tensor | None,
    start: int,
    end: int,
    total_experts: int,
) -> torch.Tensor | None:
    if tensor is None or tensor.ndim == 0 or tensor.shape[0] != total_experts:
        return tensor
    return tensor[start:end]


def _tuning_interval_allows_pdl(
    tuning_config: list[list[Any]] | Any,
    valid_shape_m: int,
) -> bool:
    """Return True iff the matched `(lo, hi]` Humming tuning interval has
    `use_tma_c=False` and `use_pdl != False`, making explicit PDL launch safe
    from Humming's back-to-back `tensor_map_buffer` overwrite race."""
    if not isinstance(tuning_config, list):
        return False
    for lo, hi, cfg in tuning_config:
        if lo < valid_shape_m <= hi:
            if not isinstance(cfg, dict):
                return False
            use_tma_c = bool(cfg.get("use_tma_c", cfg.get("use_tma", True)))
            return (not use_tma_c) and bool(cfg.get("use_pdl", True))
    return False


def _disable_pdl_in_tuning_config(
    tuning_config: list[list[Any]],
    *,
    only_tma_c: bool = False,
) -> list[list[Any]]:
    """Return a copy of a Humming tuning interval table with `use_pdl=False`.

    Humming's non-UMMA (`humming_ws.cuh` / `humming.cuh`) GROUPED_MASKED
    kernels update `tensor_map_buffer[blockIdx.x]` inside `epilogue.seek()`
    before `griddepcontrol.wait()`, while `launcher.cpp` allocates
    `tensor_map_buffer` as a transient per-launch tensor. Back-to-back PDL
    launches (e.g. Wave 0 `w2` -> Wave 1 `w13` in the 2-wave RDMA pipeline,
    or consecutive unfused `w13`/`w2` TMA-C launches) reuse the same CUDA
    pool address and overwrite the live 128-byte `CUtensorMap` mid-TMA store
    (`CUDA_ERROR_ILLEGAL_ADDRESS`).

    When `only_tma_c=True`, only intervals whose effective `use_tma_c` is True
    have `use_pdl` forced to False, preserving PDL on non-TMA-C paths such as
    D22 `VLLM_HUMMING_MASKED_PREFILL_2CTA` (`use_tma_c=False`) and `use_tma=False`
    low-M intervals.
    """
    return [
        [lo, hi, {**cfg, "use_pdl": False}]
        if isinstance(cfg, dict)
        and (not only_tma_c or bool(cfg.get("use_tma_c", cfg.get("use_tma", True))))
        else [lo, hi, cfg]
        for lo, hi, cfg in tuning_config
    ]


def _float_to_u32_bits(value: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", float(value)))[0])


# D19_P1_D18_UNIFIED_GATES_V1: automatic regime gate thresholds for D18-1.
# EpilogueFusedSiluMxfp8 requires use_stream_k=False (nonlinear SiLU*Mul +
# dynamic group-32 UE8M0 amax cannot reduce across K-splits without an extra
# GMEM partial buffer). Keep it active for pure TP8 (ep_size==1, E=384),
# Prefill (valid_shape_m >= 4096), and single-wave Decode (<= 288), while
# automatically bypassing EP>1 multi-wave skew (288 < valid_shape_m < 4096)
# so Humming's native use_stream_k=True prevents cross-rank stragglers.
_W13_FUSED_SINGLE_WAVE_MAX_M = 288
_W13_FUSED_PREFILL_MIN_M = 4096


def should_use_w13_fused_silu_mxfp8(
    *,
    ep_size: int,
    valid_shape_m: int,
    auto_gate: bool = True,
    single_wave_max_m: int | None = None,
    prefill_min_m: int = _W13_FUSED_PREFILL_MIN_M,
) -> bool:
    """Return True when D18-1 fused W13 SiLU*Mul+MXFP8 epilogue should execute."""
    if not auto_gate:
        return True
    if ep_size <= 1:
        return True
    if valid_shape_m >= prefill_min_m:
        return True
    max_m = (
        max(0, envs.VLLM_HUMMING_FUSED_W13_SILU_MXFP8_MAX_M)
        if single_wave_max_m is None
        else single_wave_max_m
    )
    return valid_shape_m <= max_m


def _adapt_tuning_config_for_fused_silu_mxfp8(
    tuning_config: list[list[Any]],
) -> list[list[Any]]:
    """Disable Stream-K, TMA-C, PDL, and output chunking for D18 fused W13
    SiLU*Mul+MXFP8 epilogue.

    Humming's Scheduler reads `expert_layout` before `griddepcontrol_wait()`, so
    leaving PDL enabled on fused W13 risks reading stale token counts if an
    upstream dispatch/quant kernel fires `griddepcontrol_launch_dependents()`.
    """
    return [
        [
            lo,
            hi,
            {
                **cfg,
                "use_stream_k": False,
                "use_tma_c": False,
                "use_pdl": False,
                "output_chunk_rows": 0,
            },
        ]
        if isinstance(cfg, dict)
        else [lo, hi, cfg]
        for lo, hi, cfg in tuning_config
    ]


def _with_num_sms_in_tuning_config(
    tuning_config: list[list[Any]],
    num_sms: int,
) -> list[list[Any]]:
    """Return a copy of a Humming tuning interval table with `num_sms` capped.

    Humming pops `num_sms` before kernel compilation (`HummingKernel.prepare_kernels`)
    and passes it only to the runtime launcher (`gridDimX = num_ctas_per_sm * num_sms`),
    so overriding `num_sms` reuses the exact same compiled cubin with zero
    recompilation while leaving free SMs for concurrent RDMA comm streams.
    """
    return [
        [lo, hi, {**cfg, "num_sms": num_sms}]
        if isinstance(cfg, dict)
        else [lo, hi, cfg]
        for lo, hi, cfg in tuning_config
    ]


class HummingExpertsBase(mk.FusedMoEExpertsModular):
    quant_config: "HummingMoEQuantConfig"
    # The alignment of the next call's top-k ids from a fused routing kernel
    # (`routing_alignment_block_size`), consumed by that call.
    routing_alignment: RoutingAlignment | None = None
    # Programmatic dependent launch for every Humming kernel; None leaves it to
    # Humming's per-shape heuristic. Humming's scheduler reads the routing
    # before its dependency wait, so only routing kernels that never trigger
    # their dependents early may feed a PDL launch.
    use_pdl: bool | None = None
    _compact_grouped_contiguous: bool = False
    _compact_max_rows: int | None = None
    _compact_full_max_rows: int | None = None
    _active_compact_exec_rows: int | None = None
    skip_w13_input_quant_workspace: bool = False
    _active_chunk_global_num_tokens: int | None = None

    @staticmethod
    def prepare_fp8_weights(
        layer: "RoutedExperts",
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        w13_input_scale: torch.Tensor | None,
        w2_input_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from vllm.model_executor.layers.quantization.utils.humming import (
            convert_to_humming_moe_kernel_format,
            stage_moe_weights_for_humming,
        )
        from vllm.model_executor.utils import move_parameter, set_kernel_parameter

        scale_name = stage_moe_weights_for_humming(
            layer, w13, w2, w13_scale, w2_scale, w13_input_scale, w2_input_scale
        )
        convert_to_humming_moe_kernel_format(
            layer, quant_config=_humming_fp8_weight_schema(layer, w13, w13_scale)
        )
        if scale_name == "weight_scale_inv":
            # One param under both names: the loaded `_inv` holds the runtime scale.
            for prefix in ("w13", "w2"):
                scale = layer._parameters.pop(f"{prefix}_weight_scale").data
                move_parameter(
                    layer, f"{prefix}_{scale_name}", f"{prefix}_weight_scale"
                )
                set_kernel_parameter(layer, f"{prefix}_weight_scale", scale)
        return (
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
        )

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int | None = None,
        num_dispatchers: int | None = None,
    ):
        humming_quant_config = cast("HummingMoEQuantConfig", quant_config)
        self.humming_configs: dict[str, HummingLayerConfig] = {
            "w13": humming_quant_config.w1_humming_config,
            "w2": humming_quant_config.w2_humming_config,
        }
        self.locks = create_humming_locks(moe_config.device)
        self.num_experts = moe_config.num_local_experts
        self.global_num_experts = moe_config.num_experts
        self._ep_size: int = int(getattr(moe_config, "ep_size", 1))
        self.quant_config = humming_quant_config
        self._sliced_humming_configs: dict[tuple[str, int], Any] = {}
        self._sliced_tuning_config_strs: dict[
            tuple[str, int, bool, bool, int | None, bool], str
        ] = {}
        self._w13_fused_silu_mxfp8: bool = False
        self._w13_fused_auto_gate: bool = False
        self._w13_fused_single_wave_max_m: int = _W13_FUSED_SINGLE_WAVE_MAX_M
        self._w13_fused_can_bypass: bool = False
        self._w13_fused_activation: MoEActivation | None = None
        self._w13_fused_compute_config_str: str = "{}"
        self._compact_grouped_contiguous: bool = False
        self._compact_max_rows: int | None = None
        self._compact_full_max_rows: int | None = None
        self._active_compact_exec_rows: int | None = None
        self.skip_w13_input_quant_workspace: bool = False
        self._init_w13_fused_silu_mxfp8(moe_config, humming_quant_config)
        self.init_humming_moe()

        if self.is_batched():
            assert max_num_tokens is not None and num_dispatchers is not None

        super().__init__(
            moe_config=moe_config,
            quant_config=quant_config,
            max_num_tokens=max_num_tokens,
            num_dispatchers=num_dispatchers,
        )

    def _init_w13_fused_silu_mxfp8(
        self,
        moe_config: FusedMoEConfig,
        quant_config: "HummingMoEQuantConfig",
    ) -> None:
        if not getattr(quant_config, "w13_paired_gate_up", False):
            return
        from vllm.model_executor.layers.quantization.utils.humming.masked_activation import (  # noqa: E501
            masked_activation_params,
            masked_mxfp8_supported,
        )

        w13_cfg = self.humming_configs["w13"]
        w2_cfg = self.humming_configs["w2"]
        gate_up_dim = w13_cfg.shape_n - w13_cfg.pad_shape_n
        intermediate_dim = w2_cfg.shape_k - w2_cfg.pad_shape_k
        act_cfg = ApplyMoEActivationConfig.from_configs(moe_config, quant_config)
        params = masked_activation_params(moe_config.activation, act_cfg)
        if (
            params is None
            or (
                params.is_situ
                and not hasattr(_hm.ComputeConfig, "epilogue_silu_is_situ")
            )
            or envs.VLLM_HUMMING_USE_F16_ACCUM
            or gate_up_dim != 2 * intermediate_dim
            or not masked_mxfp8_supported(w2_cfg, intermediate_dim)
            or (getattr(quant_config, "w2_hadamard_block_size", 1) or 1) > 1
            or getattr(quant_config, "w2_input_scale", None) is not None
            or w13_cfg.has_bias
            or w13_cfg.has_zero_point
            or w13_cfg.has_channel_weight_scale
        ):
            raise RuntimeError(
                "D18 w13 weights were gate/up pair-interleaved at load time, but "
                "fused SiLU*Mul+MXFP8 epilogue preconditions were not met "
                f"(activation={moe_config.activation}, gate_up_dim={gate_up_dim}, "
                f"intermediate_dim={intermediate_dim})."
            )
        clamped, limit, alpha, beta = params[:4]
        self._w13_fused_silu_mxfp8 = True
        self._w13_fused_auto_gate = envs.VLLM_HUMMING_FUSED_W13_AUTO_GATE
        self._w13_fused_single_wave_max_m = max(
            0, envs.VLLM_HUMMING_FUSED_W13_SILU_MXFP8_MAX_M
        )
        # Harmonize P1 EP>1 auto-gate with D20-1a INDEXED fused W13:
        # keep pure TP8 (ep_size==1) and D20-1a INDEXED-only runs always fused,
        # while EP>1 D18-1 runs retain P1's multi-wave skew auto-gate.
        indexed_only = (
            envs.VLLM_HUMMING_INDEXED_FUSED_W13_SILU_MXFP8
            and self.humming_gemm_type() == _hm.GemmType.INDEXED
            and not envs.VLLM_HUMMING_FUSED_W13_SILU_MXFP8
        )
        self._w13_fused_can_bypass = (
            self._w13_fused_auto_gate and self._ep_size > 1 and not indexed_only
        )
        self._w13_fused_activation = moe_config.activation
        self._w13_fused_epilogue_fields = {
            "epilogue_fused_silu_mxfp8": True,
            "epilogue_silu_clamped": bool(clamped),
            "epilogue_silu_limit_bits": _float_to_u32_bits(limit) if clamped else 0,
            "epilogue_silu_alpha_bits": _float_to_u32_bits(alpha),
            "epilogue_silu_beta_bits": _float_to_u32_bits(beta),
            "epilogue_silu_round_bf16": bool(envs.VLLM_HUMMING_FUSED_W13_ROUND_BF16),
        }
        if params.is_situ:
            self._w13_fused_epilogue_fields["epilogue_silu_is_situ"] = True
        logger.info_once(
            "Enabled D18 Humming W13 fused %s*Mul+MXFP8 epilogue "
            "(gemm=%s, ep_size=%d, auto_gate=%s, single_wave_max_m=%d, "
            "is_situ=%s, clamped=%s, limit=%s, beta=%s, round_bf16=%s).",
            "SiTU" if params.is_situ else "SiLU",
            self.humming_gemm_type().value,
            self._ep_size,
            self._w13_fused_auto_gate,
            self._w13_fused_single_wave_max_m,
            params.is_situ,
            clamped,
            limit if clamped else None,
            beta,
            self._w13_fused_epilogue_fields["epilogue_silu_round_bf16"],
        )

    def _device_l2_and_sms(self) -> tuple[int, int]:
        """L2 size and SM count of the experts' device; (0, 0) off CUDA."""
        if not self.locks.is_cuda:
            return 0, 0
        props = torch.cuda.get_device_properties(self.locks.device)
        return props.L2_cache_size, props.multi_processor_count

    def _should_use_w13_fused_silu_mxfp8(self, valid_shape_m: int) -> bool:
        if not self._w13_fused_silu_mxfp8:
            return False
        if not self._w13_fused_can_bypass:
            return True
        return should_use_w13_fused_silu_mxfp8(
            ep_size=self._ep_size,
            valid_shape_m=valid_shape_m,
            auto_gate=self._w13_fused_auto_gate,
            single_wave_max_m=getattr(self, "_w13_fused_single_wave_max_m", None),
        )

    def init_humming_moe(self):
        from vllm.utils.humming import get_heuristics_config

        self._sliced_tuning_config_strs.clear()
        self._init_buffer_layout()
        gemm_type = self.effective_humming_gemm_type()
        use_f16_accum = envs.VLLM_HUMMING_USE_F16_ACCUM
        use_batch_invariant = envs.VLLM_BATCH_INVARIANT
        l2_cache_size, num_sms = self._device_l2_and_sms()

        self.compute_config = {
            "use_batch_invariant": use_batch_invariant,
            "use_f16_accum": use_f16_accum,
            "gemm_type": gemm_type.value,
        }
        self.w13_tuning_config = _refine_sm120_w4a16_tuning_config(
            self.humming_configs["w13"],
            get_heuristics_config(
                layer_config=self.humming_configs["w13"],
                use_f16_accum=use_f16_accum,
                use_batch_invariant=use_batch_invariant,
                gemm_type=gemm_type,
            ),
            gemm_type=gemm_type,
            use_f16_accum=use_f16_accum,
            use_batch_invariant=use_batch_invariant,
            l2_cache_size=l2_cache_size,
            num_sms=num_sms,
        )
        self.w2_tuning_config = _refine_sm120_w4a16_tuning_config(
            self.humming_configs["w2"],
            get_heuristics_config(
                layer_config=self.humming_configs["w2"],
                use_f16_accum=use_f16_accum,
                use_batch_invariant=use_batch_invariant,
                gemm_type=gemm_type,
            ),
            gemm_type=gemm_type,
            use_f16_accum=use_f16_accum,
            use_batch_invariant=use_batch_invariant,
            l2_cache_size=l2_cache_size,
            num_sms=num_sms,
        )
        self.w13_unfused_tuning_config = self.w13_tuning_config
        self.w13_unfused_tuning_config_str = json.dumps(self.w13_unfused_tuning_config)
        if self._w13_fused_silu_mxfp8:
            self.w13_fused_tuning_config = _adapt_tuning_config_for_fused_silu_mxfp8(
                self.w13_unfused_tuning_config
            )
            self.w13_fused_tuning_config_str = json.dumps(self.w13_fused_tuning_config)
            self.w13_tuning_config = self.w13_fused_tuning_config
            self._w13_fused_compute_config_str = json.dumps(
                {**self.compute_config, **self._w13_fused_epilogue_fields}
            )
        else:
            self.w13_fused_tuning_config = self.w13_tuning_config
            self.w13_fused_tuning_config_str = self.w13_unfused_tuning_config_str
        self.compute_config_str = json.dumps(self.compute_config)
        self.w13_tuning_config_str = json.dumps(self.w13_tuning_config)
        self.w2_tuning_config_str = json.dumps(self.w2_tuning_config)

    def _init_buffer_layout(self) -> None:
        """Precompute the M-independent part of `get_buffer_metas`."""
        dtypes = _hm.dtypes
        w13_config = self.humming_configs["w13"]
        w2_config = self.humming_configs["w2"]
        gate_up_dim = w13_config.shape_n - w13_config.pad_shape_n
        intermediate_dim = w2_config.shape_k - w2_config.pad_shape_k
        hidden_dim = w13_config.shape_k - w13_config.pad_shape_k
        assert isinstance(self.num_experts, int)
        assert isinstance(gate_up_dim, int)
        assert isinstance(intermediate_dim, int)
        assert isinstance(hidden_dim, int)

        torch_dtype_map = {
            dtypes.float16: torch.float16,
            dtypes.bfloat16: torch.bfloat16,
            dtypes.float32: torch.float32,
            dtypes.float8e3m4: torch.uint8,
            dtypes.float8e4m3: torch.float8_e4m3fn,
            dtypes.float8e5m2: torch.float8_e5m2,
            dtypes.int8: torch.int8,
            dtypes.int4: torch.uint8,
            dtypes.float4e0m3: torch.uint8,
            dtypes.float4e2m1: torch.uint8,
        }

        def packed_width(key: str, width: int, num_bits: int) -> int:
            if num_bits != 4:
                return width
            if width % 2 != 0:
                raise ValueError(
                    f"Int4 packing requires last dimension to be even, "
                    f"got {width} for buffer '{key}'"
                )
            return width // 2

        self._gate_up_dim = gate_up_dim
        self._intermediate_dim = intermediate_dim
        self._hidden_dim = hidden_dim
        self._indexed_input = self.effective_humming_gemm_type() == _hm.GemmType.INDEXED
        self._gate_up_input_width = packed_width(
            "quanted_gate_up_input", hidden_dim, w13_config.a_dtype.num_bits
        )
        self._down_input_width = packed_width(
            "quanted_down_input", intermediate_dim, w2_config.a_dtype.num_bits
        )
        self._a_torch_dtype = torch_dtype_map[w13_config.a_dtype]
        self._c_torch_dtype = torch_dtype_map[w13_config.c_dtype]
        self._down_a_torch_dtype = torch_dtype_map[w2_config.a_dtype]

        def group_scale(
            config: "HummingLayerConfig", width: int
        ) -> tuple[int, torch.dtype] | None:
            """Columns and dtype of the input group scales per row."""
            if not config.input_quant_mode.has_group_scale:
                return None
            groups = math.ceil(width / config.input_scale_group_size)
            if config.as_dtype.num_bits == 8:
                # Four 8-bit scales per int32.
                return (groups + 3) // 4, torch.int32
            return groups, torch_dtype_map[config.as_dtype]

        self._w13_group_scale = group_scale(w13_config, hidden_dim)
        self._w2_group_scale = group_scale(w2_config, intermediate_dim)
        # Set via prepare_finalize.post_init_setup() when wire-quantized inputs
        # always reach w13 directly (`a1q_scale is not None`), so the batched
        # w13 quantization workspace is never written.
        self.skip_w13_input_quant_workspace = bool(
            getattr(self, "skip_w13_input_quant_workspace", False)
        )

    def output_hidden_dim(self, hidden_dim: int) -> int:
        return self._hidden_dim

    def _get_humming_config(
        self, sublayer_name: str, num_experts: int | None = None
    ) -> Any:
        if num_experts is None or num_experts == self.num_experts:
            return self.humming_configs[sublayer_name]
        key = (sublayer_name, num_experts)
        cfg = self._sliced_humming_configs.get(key)
        if cfg is None:
            cfg = _clone_humming_config_with_num_experts(
                self.humming_configs[sublayer_name], num_experts
            )
            self._sliced_humming_configs[key] = cfg
        return cfg

    def _get_tuning_config_str(
        self,
        sublayer_name: str,
        num_experts: int | None = None,
        *,
        disable_pdl: bool = False,
        disable_pdl_tma_c: bool = False,
        num_sms: int | None = None,
        fused: bool | None = None,
    ) -> str:
        use_fused = (
            (self._w13_fused_silu_mxfp8 if fused is None else bool(fused))
            if sublayer_name == "w13"
            else False
        )
        if sublayer_name == "w13":
            default_str = (
                self.w13_fused_tuning_config_str
                if use_fused
                else self.w13_unfused_tuning_config_str
            )
        else:
            default_str = self.w2_tuning_config_str
        if (
            not disable_pdl
            and not disable_pdl_tma_c
            and num_sms is None
            and (num_experts is None or num_experts == self.num_experts)
        ):
            return default_str
        effective_experts = self.num_experts if num_experts is None else num_experts
        key = (
            sublayer_name,
            effective_experts,
            disable_pdl,
            disable_pdl_tma_c,
            num_sms,
            use_fused,
        )
        cached = self._sliced_tuning_config_strs.get(key)
        if cached is not None:
            return cached
        if effective_experts == self.num_experts or not has_humming():
            if sublayer_name == "w13":
                base_cfg = (
                    self.w13_fused_tuning_config
                    if use_fused
                    else self.w13_unfused_tuning_config
                )
            else:
                base_cfg = self.w2_tuning_config
            if isinstance(base_cfg, list) and (
                disable_pdl or disable_pdl_tma_c or num_sms is not None
            ):
                updated = base_cfg
                if disable_pdl:
                    updated = _disable_pdl_in_tuning_config(updated)
                elif disable_pdl_tma_c:
                    updated = _disable_pdl_in_tuning_config(updated, only_tma_c=True)
                if num_sms is not None:
                    updated = _with_num_sms_in_tuning_config(updated, num_sms)
                tuning_str = json.dumps(updated)
            else:
                tuning_str = default_str
            self._sliced_tuning_config_strs[key] = tuning_str
            return tuning_str
        from vllm.utils.humming import get_heuristics_config

        cfg = self._get_humming_config(sublayer_name, effective_experts)
        gemm_type = self.effective_humming_gemm_type()
        use_f16_accum = envs.VLLM_HUMMING_USE_F16_ACCUM
        use_batch_invariant = envs.VLLM_BATCH_INVARIANT
        l2_cache_size, device_sms = self._device_l2_and_sms()
        tuning_cfg = _refine_sm120_w4a16_tuning_config(
            cfg,
            get_heuristics_config(
                layer_config=cfg,
                use_f16_accum=use_f16_accum,
                use_batch_invariant=use_batch_invariant,
                gemm_type=gemm_type,
            ),
            gemm_type=gemm_type,
            use_f16_accum=use_f16_accum,
            use_batch_invariant=use_batch_invariant,
            l2_cache_size=l2_cache_size,
            num_sms=device_sms,
        )
        if sublayer_name == "w13" and use_fused:
            tuning_cfg = _adapt_tuning_config_for_fused_silu_mxfp8(tuning_cfg)
        if disable_pdl:
            tuning_cfg = _disable_pdl_in_tuning_config(tuning_cfg)
        elif disable_pdl_tma_c:
            tuning_cfg = _disable_pdl_in_tuning_config(tuning_cfg, only_tma_c=True)
        if num_sms is not None:
            tuning_cfg = _with_num_sms_in_tuning_config(tuning_cfg, num_sms)
        tuning_str = json.dumps(tuning_cfg)
        self._sliced_tuning_config_strs[key] = tuning_str
        return tuning_str

    def process_input(
        self,
        sublayer_name: str,
        inputs: torch.Tensor,
        quanted_input: torch.Tensor | None,
        input_scale: torch.Tensor | None = None,
        input_scale_2: torch.Tensor | None = None,
        group_scales: torch.Tensor | None = None,
        expert_tokens: torch.Tensor | None = None,
        activation: MoEActivation | None = None,
        scatter_idx: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        expert_slice: tuple[int, int] | None = None,
        paired_gate_up: bool = False,
        use_pdl: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        from vllm.model_executor.layers.quantization.utils.humming.activation import (
            get_humming_activation,
        )
        from vllm.model_executor.layers.quantization.utils.humming.masked_activation import (  # noqa: E501
            contiguous_gated_activation_mxfp8,
            masked_activation_params,
            masked_gated_activation,
            masked_gated_activation_mxfp8,
            masked_mxfp8_supported,
        )

        if input_scale is not None:
            assert scatter_idx is None
            if activation is not None:
                raise ValueError("Cannot apply activation to prequantized input")
            return inputs, input_scale, input_scale_2

        quant_config = self.quant_config
        slice_experts = (
            None if expert_slice is None else expert_slice[1] - expert_slice[0]
        )
        config = self._get_humming_config(sublayer_name, slice_experts)
        prefix = "w1" if sublayer_name == "w13" else "w2"
        mode = config.input_quant_mode
        hadamard_block_size = getattr(quant_config, f"{prefix}_hadamard_block_size")
        has_transform = hadamard_block_size is not None and hadamard_block_size > 1
        has_input_processing = (
            mode.should_quantize
            or has_transform
            or activation is not None
            or scatter_idx is not None
            or num_valid_tokens is not None
        )
        if not has_input_processing:
            # may_process_input would return the inputs unchanged, without scales.
            return inputs, None, None

        activation_kwargs = {}
        if activation is not None:
            activation_kwargs = get_humming_activation(
                activation, self.activation_config
            )

        scale = getattr(quant_config, f"{prefix}_input_scale")
        scale2 = getattr(quant_config, f"{prefix}_input_scale_2")
        if expert_slice is not None:
            start, end = expert_slice
            scale = _slice_expert_tensor(scale, start, end, self.num_experts)
            scale2 = _slice_expert_tensor(scale2, start, end, self.num_experts)
        layout = (
            "grouped_mask"
            if (self.is_batched() and not self._compact_grouped_contiguous)
            else "normal"
        )
        if scatter_idx is not None:
            layout = "scatter"

        token_scales = scale2 if mode.has_secondary_scale else scale
        workspace_group_scales = (
            group_scales
            if mode.has_group_scale
            and group_scales is not None
            and quanted_input is not None
            and group_scales.size(0) == quanted_input.size(0)
            else None
        )
        masked_params = None
        masked_mxfp8 = False
        if (
            layout == "grouped_mask"
            and activation is not None
            and quanted_input is not None
            and expert_tokens is not None
            and num_valid_tokens is None
            and not has_transform
        ):
            # Process each expert's valid rows, not the whole batched capacity
            # Humming's kernel launches CTAs for: activation only, or
            # activation + dynamic MXFP8 into the workspace group scales.
            if not mode.should_quantize:
                masked_params = masked_activation_params(
                    activation, self.activation_config
                )
            elif (
                workspace_group_scales is not None
                and token_scales is None
                and masked_mxfp8_supported(config, quanted_input.size(1))
            ):
                masked_params = masked_activation_params(
                    activation, self.activation_config
                )
                masked_mxfp8 = masked_params is not None
        if masked_params is not None:
            assert expert_tokens is not None and quanted_input is not None
            if masked_mxfp8:
                assert workspace_group_scales is not None
                inputs, group_scales_out = masked_gated_activation_mxfp8(
                    inputs,
                    quanted_input,
                    workspace_group_scales,
                    expert_tokens,
                    masked_params,
                    paired_gate_up=paired_gate_up,
                )
            else:
                inputs = masked_gated_activation(
                    inputs,
                    quanted_input,
                    expert_tokens,
                    masked_params,
                    paired_gate_up=paired_gate_up,
                )
                group_scales_out = None
        elif (
            (paired_gate_up or num_valid_tokens is not None)
            and layout == "normal"
            and activation is not None
            and quanted_input is not None
            and workspace_group_scales is not None
            and token_scales is None
            and not has_transform
            and masked_mxfp8_supported(config, quanted_input.size(1))
            and (
                contig_params := masked_activation_params(
                    activation, self.activation_config
                )
            )
            is not None
        ):
            inputs, group_scales_out = contiguous_gated_activation_mxfp8(
                inputs,
                quanted_input,
                workspace_group_scales,
                contig_params,
                num_valid_tokens=num_valid_tokens,
                paired_gate_up=paired_gate_up,
            )
        else:
            if paired_gate_up and activation is not None:
                # Convert [g0, u0, ...] -> [g0..g_{N-1}, u0..u_{N-1}] for generic fallback.
                inputs = (
                    inputs.view(*inputs.shape[:-1], -1, 2)
                    .transpose(-2, -1)
                    .contiguous()
                    .view_as(inputs)
                )
            # Module attribute, not a function-level import: importing from the
            # lazy facade inside a hot function costs a failed `__path__` lookup
            # per call.
            inputs, group_scales_out, token_scales = _hm.may_process_input(
                config,
                inputs=inputs,
                outputs=quanted_input,
                group_scales=workspace_group_scales,
                token_scales=token_scales,
                hadamard_block_size=hadamard_block_size,
                layout=layout,
                expert_tokens=expert_tokens if layout == "grouped_mask" else None,
                scatter_idx=scatter_idx,
                num_valid_tokens=num_valid_tokens,
                use_pdl=(
                    False
                    if expert_slice is not None
                    else (self.use_pdl if use_pdl is None else use_pdl)
                ),
                **activation_kwargs,
            )
        input_scale = group_scales_out if mode.has_group_scale else token_scales
        input_scale_2 = token_scales if mode.has_secondary_scale else None
        return inputs, input_scale, input_scale_2

    def _resolve_masked_w2_pdl(
        self,
        valid_shape_m: int,
        expert_slice: tuple[int, int] | None = None,
    ) -> bool | None:
        """Resolve TMA-C-safe `use_pdl` for GROUPED_MASKED / GROUPED_CONTIGUOUS
        W2 launches under `VLLM_HUMMING_MASKED_PDL`."""
        if expert_slice is not None:
            return False
        if not envs.VLLM_HUMMING_MASKED_PDL:
            return self.use_pdl
        return _tuning_interval_allows_pdl(self.w2_tuning_config, valid_shape_m)

    def humming_forward(
        self,
        sublayer_name: str,
        inputs: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor | None,
        outputs: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        input_scale_2: torch.Tensor | None = None,
        expert_slice: tuple[int, int] | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        index = 1 if sublayer_name == "w13" else 2
        kwargs.setdefault(
            "use_pdl", False if expert_slice is not None else self.use_pdl
        )
        weight_scale = getattr(self.quant_config, f"w{index}_scale")
        zero_point = getattr(self.quant_config, f"w{index}_zp")
        bias = getattr(self.quant_config, f"w{index}_bias")
        weight_scale_2 = getattr(self.quant_config, f"g{index}_alphas")
        if expert_slice is not None:
            start, end = expert_slice
            cfg = self._get_humming_config(sublayer_name, end - start)
            weight_scale = _slice_expert_tensor(
                weight_scale, start, end, self.num_experts
            )
            zero_point = _slice_expert_tensor(zero_point, start, end, self.num_experts)
            bias = _slice_expert_tensor(bias, start, end, self.num_experts)
            weight_scale_2 = _slice_expert_tensor(
                weight_scale_2, start, end, self.num_experts
            )
        else:
            cfg = self.humming_configs[sublayer_name]
        return _hm.humming_forward(
            cfg,
            inputs=inputs,
            weight=weight,
            weight_scale=weight_scale,
            zero_point=zero_point,
            bias=bias,
            weight_scale_2=weight_scale_2,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=outputs,
            output_scale=output_scale,
            locks=self.locks,
            **kwargs,
        )

    def _get_permute_scratch(self) -> MoEPermuteScratch | None:
        if not moe_permute_unpermute_supported():
            return None

        return get_moe_permute_scratch(
            num_experts=self.moe_config.num_experts,
            num_local_experts=self.moe_config.num_local_experts,
            device=torch.device(self.moe_config.device),
        )

    @contextlib.contextmanager
    def _chunk_global_tokens_override(self, global_num_tokens: int | None):
        """Scope an exact per-chunk global token count across EP/DP ranks for
        `get_global_valid_shape_m` during RDMA chunk-pipeline execution."""
        prev = self._active_chunk_global_num_tokens
        self._active_chunk_global_num_tokens = global_num_tokens
        try:
            yield
        finally:
            self._active_chunk_global_num_tokens = prev

    def get_global_valid_shape_m(self, topk_ids: torch.Tensor):
        if self._active_chunk_global_num_tokens is not None:
            num_tokens = self._active_chunk_global_num_tokens
            if (
                self.is_batched()
                and self.max_num_tokens is not None
                and self.num_dispatchers is not None
            ):
                num_tokens = min(num_tokens, self.max_num_tokens * self.num_dispatchers)
            return num_tokens * int(topk_ids.size(1))

        ctx = get_forward_context()
        if ctx.dp_metadata is not None:
            if ctx.dp_metadata.local_sizes is not None:
                num_tokens = sum(ctx.dp_metadata.local_sizes)
            else:
                num_tokens = ctx.dp_metadata.num_tokens_across_dp_cpu.sum().item()
            if (
                self.is_batched()
                and self.max_num_tokens is not None
                and self.num_dispatchers is not None
            ):
                num_tokens = min(num_tokens, self.max_num_tokens * self.num_dispatchers)
            return num_tokens * self.moe_config.experts_per_token

        return topk_ids.size(0) * topk_ids.size(1)

    def estimate_local_valid_shape_m(
        self, topk_ids: torch.Tensor, num_experts: int | None = None
    ):
        # estimate shape_m for kernel tuning
        global_valid_shape_m = self.get_global_valid_shape_m(topk_ids)
        local_experts = self.num_experts if num_experts is None else num_experts
        global_num_experts = self.global_num_experts
        return math.ceil(global_valid_shape_m * local_experts / global_num_experts)

    @staticmethod
    def humming_gemm_type() -> "HummingGemmType":
        raise NotImplementedError

    def effective_humming_gemm_type(self) -> "HummingGemmType":
        return self.humming_gemm_type()

    @classmethod
    def is_batched(cls) -> bool:
        return cls.activation_format().is_batched

    @staticmethod
    def executed_activation_key(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> QuantKey | None:
        # Humming runs the input schema its weights are converted with. The
        # Humming quant method, VLLM_HUMMING_INPUT_QUANT_CONFIG, the W4A8
        # (INT4) and MXFP4 oracles, and SM120 per-token NVFP4 supply one;
        # the remaining FP8/NVFP4/MXFP8/INT8 paths run unquantized activations.
        if (
            envs.VLLM_HUMMING_INPUT_QUANT_CONFIG
            or weight_key in (kInt4Static, kMxfp4Static)
            or (
                weight_key == kNvfp4Static
                and activation_key == kNvfp4DynamicToken
                and current_platform.is_device_capability_family(120)
            )
            or _is_supported_wna16_weight_key(weight_key)
            or _is_humming_quant_method()
        ):
            return activation_key
        return None

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        if (
            activation_key is not None
            and activation_key.scale == kNvfp4Dynamic.scale
            and activation_key.dtype == kNvfp4Dynamic.dtype
            and activation_key.scale2 is not None
            and not activation_key.scale2.static
            and activation_key.scale2.group_shape == GroupShape.PER_TOKEN
            and activation_key.scale2.dtype == torch.float32
        ):
            activation_key = replace(activation_key, scale2=kStaticTensorScale)
        SUPPORTED_W_A = [
            (kMxfp4Static, None),
            (kMxfp4Static, kMxfp4Dynamic),
            (kMxfp4Static, kMxfp8Dynamic),
            (kMxfp4Static, kFp8DynamicTokenSym),
            # MXFP4 weight (group-32 e8m0) with block-FP8 activation
            # (group-128 float32). Runs via WGMMA software dequant, so it
            # works on Hopper (SM90/H200) as well as Blackwell.
            (kMxfp4Static, kFp8Dynamic128Sym),
            (kNvfp4Static, None),
            (kNvfp4Static, kFp8DynamicTokenSym),
            (kMxfp8Static, None),
            (kMxfp8Static, kFp8DynamicTokenSym),
            (kFp8StaticChannelSym, None),
            (kFp8StaticChannelSym, kFp8DynamicTokenSym),
            (kFp8Static128BlockSym, None),
            (kFp8Static128BlockSym, kFp8DynamicTokenSym),
            (kInt4Static, None),
            (kInt4Static, kFp8DynamicTokenSym),
            (kInt8Static, None),
            (kInt8Static, kFp8DynamicTokenSym),
            # Checkpoint-driven (weight, activation) pairs the dense/MoE oracles
            # pass. Humming defers input quant (see expects_unquantized_inputs),
            # so the activation key does not constrain support.
            # fp8 (compressed-tensors / native / modelopt)
            (kFp8StaticChannelSym, kFp8StaticTensorSym),
            (kFp8StaticChannelSym, kFp8Dynamic128Sym),
            (kFp8StaticTensorSym, None),
            (kFp8StaticTensorSym, kFp8DynamicTokenSym),
            (kFp8StaticTensorSym, kFp8StaticTensorSym),
            (kFp8StaticTensorSym, kFp8Dynamic128Sym),
            (kFp8Static128BlockSym, kFp8Dynamic128Sym),
            # int8 (compressed-tensors w8a8 / experts_int8)
            (kInt8StaticChannelSym, None),
            (kInt8StaticChannelSym, kInt8DynamicTokenSym),
            # nvfp4 (compressed-tensors / modelopt / quark)
            (kNvfp4Static, kNvfp4Dynamic),
            # mxfp8 (compressed-tensors / modelopt / online)
            (kMxfp8Static, kMxfp8Dynamic),
        ]
        return (weight_key, activation_key) in SUPPORTED_W_A or (
            activation_key in (None, kFp8DynamicTokenSym, kInt8DynamicTokenSym)
            and _is_supported_wna16_weight_key(weight_key)
        )

    def _prequantizes_dispatch_activation(self) -> bool:
        """Whether the prepare/finalize step should quantize activations before
        the (EP all-to-all) dispatch instead of leaving it to Humming.

        This is enabled only for block-FP8 (group-128) activations: quantizing
        to FP8 before dispatch sends FP8 rather than BF16 over the interconnect,
        and Humming then consumes the pre-quantized FP8 + scale directly (see
        the apply() methods, which forward the dispatch scale into
        HummingExpertsBase.process_input, which is a
        no-op when an input scale is already supplied). The scale layout
        produced by vLLM's block-FP8 quantization ([M, K // 128] float32,
        row-major) matches what the Humming WGMMA grouped GEMM expects.
        """
        quant_config = self.quant_config
        return (
            quant_config.is_block_quantized
            and quant_config.quant_dtype == current_platform.fp8_dtype()
        )

    @property
    def expects_unquantized_inputs(self) -> bool:
        """Whether the prepare/finalize step should defer input quantization to
        the experts (by setting defer_input_quant=True and passing unquantized
        inputs).

        Humming normally quantizes inputs internally via
        HummingExpertsBase.process_input() in apply(), so we defer quantization
        (return True) to avoid quantizing twice -- once in prepare and once in
        Humming's apply().

        The exception is block-FP8 (group-128) activations, which are quantized
        before the dispatch to save interconnect bandwidth (see
        _prequantizes_dispatch_activation): for those we must NOT defer.
        """
        return not self._prequantizes_dispatch_activation()

    @staticmethod
    def _supports_current_device() -> bool:
        platform = current_platform
        return (
            has_humming()
            and platform.is_cuda()
            and platform.has_device_capability((7, 5))
        )

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return apply_moe_activation_supported(activation)

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return True

    @staticmethod
    def _supports_batch_invariance() -> bool:
        return True

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        meta1 = self.humming_configs["w13"]
        meta2 = self.humming_configs["w2"]

        assert meta1.num_experts == meta2.num_experts

        num_experts = meta1.num_experts
        top_k = topk_ids.size(1)
        assert w1.size(0) == num_experts
        assert w2.size(0) == num_experts

        if not self.is_batched():
            num_tokens = a1.size(0)
            assert topk_ids.size(0) == num_tokens
        elif self._compact_grouped_contiguous:
            assert a1.dim() == 2
            num_tokens = a1.size(0)
        else:
            assert a1.dim() == 3
            assert a1.size(0) == num_experts
            num_tokens = a1.size(1)

        intermediate_dim = meta2.shape_k - meta2.pad_shape_k
        hidden_dim = meta1.shape_k - meta1.pad_shape_k
        return meta1.num_experts, num_tokens, intermediate_dim, hidden_dim, top_k

    def get_buffer_metas(
        self,
        M: int,
        topk: int,
        activation: MoEActivation,
        *,
        num_experts: int | None = None,
        max_tokens_per_expert: int | None = None,
        compact_rows: int | None = None,
    ):
        num_experts = self.num_experts if num_experts is None else num_experts
        gate_up_dim = self._gate_up_dim
        intermediate_dim = self._intermediate_dim
        K = self._hidden_dim
        assert intermediate_dim == self.adjust_N_for_activation(gate_up_dim, activation)

        # hidden_states
        # -> quanted_gate_up_input (Hadamard + optional quantization)
        # -> gate_up_output
        # -> quanted_down_input (activation + Hadamard + optional quantization)
        # -> down_output
        # (-> output) (if not is_batched)
        # Neighboring nodes are required to utilize distinct workspaces.
        # The final output buffer is supplied by the modular kernel and may
        # alias workspace1.

        output_shape: tuple[int, ...]
        down_output_shape: tuple[int, ...]
        is_batched = self.is_batched()
        if is_batched and self._compact_grouped_contiguous:
            assert self._compact_max_rows is not None
            real_shape_m = (
                self._compact_max_rows if compact_rows is None else int(compact_rows)
            )
            input_shape_m = real_shape_m
            output_shape = (real_shape_m, K)
            down_output_shape = output_shape
        elif is_batched:
            if max_tokens_per_expert is not None:
                stride_m = max_tokens_per_expert
            else:
                max_num_tokens = self.max_num_tokens
                num_dispatchers = self.num_dispatchers
                assert max_num_tokens is not None and num_dispatchers is not None
                stride_m = max_num_tokens * num_dispatchers
            real_shape_m = num_experts * stride_m
            input_shape_m = real_shape_m
            output_shape = (num_experts, stride_m, K)
            down_output_shape = output_shape
        else:
            real_shape_m = M * topk
            input_shape_m = M if self._indexed_input else real_shape_m
            output_shape = (M, K)
            down_output_shape = (real_shape_m, K)

        c_dtype = self._c_torch_dtype
        buffer_metas = {
            "quanted_gate_up_input": {
                "shape": (input_shape_m, self._gate_up_input_width),
                "dtype": self._a_torch_dtype,
            },
            "gate_up_output": {
                "shape": (real_shape_m, gate_up_dim),
                "dtype": c_dtype,
            },
            "quanted_down_input": {
                "shape": (real_shape_m, self._down_input_width),
                "dtype": self._down_a_torch_dtype,
            },
            "down_output": {"shape": down_output_shape, "dtype": c_dtype},
            "output": {"shape": output_shape, "dtype": c_dtype},
        }

        for name, group_scale, rows in (
            ("w13_group_scales", self._w13_group_scale, input_shape_m),
            ("w2_group_scales", self._w2_group_scale, real_shape_m),
        ):
            if group_scale is not None:
                cols, dtype = group_scale
                buffer_metas[name] = {"shape": (rows, cols), "dtype": dtype}

        if self._w13_fused_silu_mxfp8 and not self._w13_fused_can_bypass:
            required_buffers = [
                "quanted_down_input",
                "down_output",
            ]
        else:
            required_buffers = [
                "gate_up_output",
                "quanted_down_input",
                "down_output",
            ]
        if not (is_batched and self.skip_w13_input_quant_workspace):
            required_buffers.insert(0, "quanted_gate_up_input")

        # batched moe use down_output as output
        if not is_batched:
            required_buffers.append("output")

        return buffer_metas, required_buffers

    _GROUP_SCALE_COMPANION = {
        "quanted_gate_up_input": "w13_group_scales",
        "quanted_down_input": "w2_group_scales",
    }

    @staticmethod
    def _align_up_16(nbytes: int) -> int:
        return (nbytes + 15) & ~15

    def _workspace_shapes(
        self,
        M: int,
        topk: int,
        activation: MoEActivation,
        *,
        num_experts: int | None = None,
        max_tokens_per_expert: int | None = None,
        compact_rows: int | None = None,
    ):
        buffer_metas, required_buffers = self.get_buffer_metas(
            M,
            topk,
            activation,
            num_experts=num_experts,
            max_tokens_per_expert=max_tokens_per_expert,
            compact_rows=compact_rows,
        )

        workspace1_nbytes = 0
        workspace2_nbytes = 0

        def _entry_nbytes(name: str) -> int:
            meta = buffer_metas[name]
            nb = math.prod(meta["shape"]) * meta["dtype"].itemsize
            sname = self._GROUP_SCALE_COMPANION.get(name)
            if sname is not None and sname in buffer_metas:
                smeta = buffer_metas[sname]
                nb = (
                    self._align_up_16(nb)
                    + math.prod(smeta["shape"]) * smeta["dtype"].itemsize
                )
            return nb

        co_live_fused_io = (
            self._w13_fused_silu_mxfp8
            and self._w13_fused_can_bypass
            and "quanted_gate_up_input" in required_buffers
            and "quanted_down_input" in required_buffers
        )

        for index, name in enumerate(required_buffers[::-1]):
            nbytes = _entry_nbytes(name)
            if co_live_fused_io and name == "quanted_gate_up_input":
                # Place quanted_gate_up_input(+scales) right after
                # quanted_down_input(+scales) in the same workspace so fused
                # W13 never overwrites its own input while reading it.
                nbytes = (
                    self._align_up_16(_entry_nbytes("quanted_down_input")) + nbytes
                )
            if index % 2 == 0:
                workspace1_nbytes = max(workspace1_nbytes, nbytes)
            else:
                workspace2_nbytes = max(workspace2_nbytes, nbytes)

        output_key = "down_output" if self.is_batched() else "output"
        output_shape = buffer_metas[output_key]["shape"]
        elem_size = self.moe_config.in_dtype.itemsize

        return (
            ((workspace1_nbytes + elem_size - 1) // elem_size,),
            ((workspace2_nbytes + elem_size - 1) // elem_size,),
            output_shape,
        )

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        return self._workspace_shapes(M, topk, activation)

    def prepare_buffers(
        self,
        workspace1: torch.Tensor,
        workspace2: torch.Tensor,
        M: int,
        topk: int,
        activation: MoEActivation,
        *,
        num_experts: int | None = None,
        max_tokens_per_expert: int | None = None,
        compact_rows: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Views of the intermediate buffers in the workspaces. The final
        output (`output`, or `down_output` when batched) is supplied by the
        modular kernel, so no view is made for it."""
        buffer_metas, required_buffers = self.get_buffer_metas(
            M,
            topk,
            activation,
            num_experts=num_experts,
            max_tokens_per_expert=max_tokens_per_expert,
            compact_rows=compact_rows,
        )
        co_live_fused_io = (
            self._w13_fused_silu_mxfp8
            and self._w13_fused_can_bypass
            and "quanted_gate_up_input" in required_buffers
            and "quanted_down_input" in required_buffers
        )
        buffers = {}
        down_end_bytes = 0
        for index, name in enumerate(required_buffers[::-1]):
            if index == 0:
                continue
            buffer_meta = buffer_metas[name]
            workspace = workspace1 if index % 2 == 0 else workspace2
            raw = workspace.reshape(-1).view(torch.uint8)
            base_offset = (
                down_end_bytes
                if (co_live_fused_io and name == "quanted_gate_up_input")
                else 0
            )
            data_nbytes = (
                math.prod(buffer_meta["shape"]) * buffer_meta["dtype"].itemsize
            )
            buffers[name] = (
                raw[base_offset : base_offset + data_nbytes]
                .view(buffer_meta["dtype"])
                .view(buffer_meta["shape"])
            )
            end_offset = base_offset + data_nbytes
            scale_name = self._GROUP_SCALE_COMPANION.get(name)
            if scale_name is not None and scale_name in buffer_metas:
                scale_meta = buffer_metas[scale_name]
                offset = self._align_up_16(end_offset)
                scale_nbytes = (
                    math.prod(scale_meta["shape"]) * scale_meta["dtype"].itemsize
                )
                buffers[scale_name] = (
                    raw[offset : offset + scale_nbytes]
                    .view(scale_meta["dtype"])
                    .view(scale_meta["shape"])
                )
                end_offset = offset + scale_nbytes
            if name == "quanted_down_input":
                down_end_bytes = self._align_up_16(end_offset)

        return buffers

    # Note: apply method is implemented by subclasses following the
    # standard FusedMoEExpertsModular.apply signature

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        # Check the gemm type first: the base check warns about activation
        # quantization fallbacks of kernels it accepts.
        if cls._supports_current_device():
            assert hasattr(cls, "humming_gemm_type")
            gemm_type = cls.humming_gemm_type().value.lower()
            preferred_gemm_type = get_humming_moe_gemm_type(
                moe_config,
                unquantized_activation=(
                    cls.executed_activation_key(weight_key, activation_key) is None
                ),
            )
            if preferred_gemm_type.lower() != gemm_type:
                return False, (
                    f"preferred gemm type {preferred_gemm_type} != "
                    f"supported gemm type {gemm_type}"
                )
        return mk.FusedMoEExpertsModular.is_supported_config(
            cls,
            moe_config,
            weight_key,
            activation_key,
            activation_format,
        )

    @staticmethod
    def validate_selected_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        """Validate a concrete Humming experts class selected outside the oracle.

        Enforces all device, quantization, activation, parallel, and
        activation-format constraints strictly. When only the heuristic
        `preferred_gemm_type` disagrees with `cls.humming_gemm_type()` and the
        user did not pin `VLLM_HUMMING_MOE_GEMM_TYPE`, fall back to the class's
        supported GEMM type with a warning instead of crashing startup.
        """
        supported, reason = mk.FusedMoEExpertsModular.is_supported_config(
            cls,
            moe_config,
            weight_key,
            activation_key,
            activation_format,
        )
        if not supported:
            return False, reason
        assert hasattr(cls, "humming_gemm_type")
        gemm_type = cls.humming_gemm_type().value.lower()
        preferred_gemm_type = get_humming_moe_gemm_type(
            moe_config,
            unquantized_activation=(
                cls.executed_activation_key(weight_key, activation_key) is None
            ),
        )
        if preferred_gemm_type.lower() != gemm_type:
            if is_humming_moe_gemm_type_explicit():
                return False, (
                    f"preferred gemm type {preferred_gemm_type} != "
                    f"supported gemm type {gemm_type}"
                )
            logger.warning_once(
                "%s only supports Humming GEMM type '%s' (preferred '%s'); "
                "falling back to '%s'.",
                cls.__name__,
                gemm_type,
                preferred_gemm_type,
                gemm_type,
            )
        return True, None

    def apply_activation(
        self,
        activation: MoEActivation,
        output: torch.Tensor,
        input: torch.Tensor,
        valid_token_counts: torch.Tensor | None = None,
    ) -> None:
        activation_kwargs: dict[str, Any] = dict(
            activation=activation,
            input=input,
            output=output,
        )
        if valid_token_counts is not None:
            activation_kwargs["valid_token_counts"] = valid_token_counts
        self.activation(**activation_kwargs)


class HummingIndexedExperts(HummingExpertsBase):
    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def input_quant_key(self) -> QuantKey | None:
        """The pre-quantized row format GEMM1 accepts directly:
        - `kMxfp8Dynamic`: E4M3 codes + UE8M0 group-32 scales (row-major, four
          groups packed per int32 low byte first).
        - `kNvfp4DynamicToken`: packed E2M1 codes (`[T, H/2]` uint8) + E4M3
          group-16 scales (row-major, four groups packed per int32 low byte
          first) + float32 per-token scales (`[T, 1]`)."""
        from vllm.utils.humming import InputQuantizationMode, dtypes

        config = self.humming_configs["w13"]
        hadamard = self.quant_config.w1_hadamard_block_size
        if (hadamard is not None and hadamard > 1) or self.compute_config.get(
            "use_m_major_input_scale", False
        ):
            return None
        if (
            config.input_quant_mode == InputQuantizationMode.DynamicGroup
            and config.a_dtype == dtypes.float8e4m3
            and config.as_dtype == dtypes.float8e8m0
            and config.input_scale_group_size == 32
        ):
            return kMxfp8Dynamic
        if (
            config.input_quant_mode == InputQuantizationMode.DynamicGroupToken
            and config.a_dtype == dtypes.float4e2m1
            and config.as_dtype == dtypes.float8e4m3
            and config.input_scale_group_size == 16
        ):
            return kNvfp4DynamicToken
        return None

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.PaddedStandard

    @staticmethod
    def humming_gemm_type() -> "HummingGemmType":
        from vllm.utils.humming import GemmType as HummingGemmType

        return HummingGemmType.INDEXED

    def _w13_block_size(self, valid_shape_m: int) -> int:
        """GEMM1's tuned token block for `valid_shape_m` routed rows."""
        for min_shape_m, max_shape_m, config in self.w13_tuning_config:
            if valid_shape_m > min_shape_m and valid_shape_m <= max_shape_m:
                return config["block_shape"][0]
        logger.warning_once(
            "No tuning config found for shape %s, using default block_size=64",
            valid_shape_m,
        )
        return 64

    def routing_alignment_block_size(self, num_tokens: int, top_k: int) -> int | None:
        """The block of the alignment a fused routing kernel may hand these
        experts for `num_tokens` x `top_k` slots (`routing_alignment`); None
        with an expert map or DP, whose alignment differs."""
        if self.num_experts != self.global_num_experts:
            return None
        if get_forward_context().dp_metadata is not None:
            return None
        return self._w13_block_size(num_tokens * top_k)

    def prepare_humming_moe_kwargs(
        self,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
    ) -> tuple[dict[str, Any], dict[str, Any], torch.Tensor | None]:
        valid_shape_m = self.estimate_local_valid_shape_m(topk_ids)
        moe_block_size = self._w13_block_size(valid_shape_m)
        # A fused routing kernel's alignment of these very ids, used once.
        given: RoutingAlignment | None = self.routing_alignment
        self.routing_alignment = None

        w2_block_size = 64
        for lower, upper, config in self.w2_tuning_config:
            if lower < valid_shape_m <= upper:
                w2_block_size = config["block_shape"][0]
                break

        use_scatter = False
        if expert_map is not None and w2_block_size == moe_block_size:
            num_sms = num_compute_units(topk_ids.get_device())
            use_scatter = topk_ids.numel() > 2 * num_sms

        # When DeepEP-v2 deferred globalization, fuse globalize + align + sort
        # into one launch (topk_ids globalized in place); else align only.
        rank_expert_offset = (
            expert_tokens_meta.rank_expert_offset
            if expert_tokens_meta is not None
            else None
        )
        psum = (
            expert_tokens_meta.psum_recv_per_rank
            if expert_tokens_meta is not None
            else None
        )
        if (
            given is not None
            and given.topk_ids is topk_ids
            and given.block_size == moe_block_size
            and expert_map is None
            and not use_scatter
        ):
            sorted_ids, expert_ids, num_tokens_padded = (
                given.sorted_ids,
                given.expert_ids,
                given.num_tokens_post_padded,
            )
            scatter_idx = None
        elif (
            current_platform.is_cuda()
            and rank_expert_offset is not None
            and psum is not None
        ):
            alignment = fused_globalize_align_block_size(
                recv_topk_idx=topk_ids,
                psum_recv_per_rank=psum,
                rank_expert_offset=rank_expert_offset,
                global_num_experts=self.global_num_experts,
                local_num_experts=self.num_experts,
                block_size=moe_block_size,
                return_scatter_idx=use_scatter,
            )
            _, sorted_ids, expert_ids, num_tokens_padded = alignment[:4]
            scatter_idx = alignment[4] if use_scatter else None
        else:
            alignment = moe_align_block_size(
                topk_ids=topk_ids,
                block_size=moe_block_size,
                num_experts=self.global_num_experts,
                expert_map=expert_map,
                ignore_invalid_experts=True,
                return_scatter_idx=use_scatter,
            )
            sorted_ids, expert_ids, num_tokens_padded = alignment[:3]
            scatter_idx = alignment[3] if len(alignment) == 4 else None

        moe_common_kwargs = {
            "sorted_ids": sorted_ids,
            "expert_ids": expert_ids,
            "num_tokens_padded": num_tokens_padded,
            "compute_config": self.compute_config_str,
            "valid_shape_m": valid_shape_m,
        }

        top_k = topk_ids.size(1)
        moe_kwargs1 = {"top_k": top_k, "tuning_config": self.w13_tuning_config_str}
        moe_kwargs2 = {"top_k": 1, "tuning_config": self.w2_tuning_config_str}
        moe_kwargs1.update(moe_common_kwargs)
        moe_kwargs2.update(moe_common_kwargs)

        if w2_block_size != moe_block_size:
            sorted_ids2, expert_ids2, num_tokens_padded2 = moe_align_block_size(
                topk_ids=topk_ids,
                block_size=w2_block_size,
                num_experts=self.global_num_experts,
                expert_map=expert_map,
                ignore_invalid_experts=True,
            )
            moe_kwargs2.update(
                sorted_ids=sorted_ids2,
                expert_ids=expert_ids2,
                num_tokens_padded=num_tokens_padded2,
            )

        return moe_kwargs1, moe_kwargs2, scatter_idx

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
        a1q_scale2: torch.Tensor | None = None,
    ) -> UnfinalizedMoEOutput | None:
        """Standard apply implementation for Humming indexed experts.

        Note: Humming kernels handle weights internally through the layer
        object, so w1, w2, a2_scale are unused. a1q_scale is None on the usual
        path (Humming quantizes the w13 input itself); for pre-quantized inputs
        (block-FP8, MXFP8, or DynamicGroupToken NVFP4) it carries the primary
        scale (and a1q_scale2 the optional per-token secondary scale) computed
        before dispatch, which is forwarded to process_input so Humming skips
        the redundant w13 quantization. The output is written into the `output`
        tensor the modular kernel supplies.
        """
        routes = self.routes(
            hidden_states,
            w1,
            w2,
            topk_ids,
            activation,
            expert_map,
            a1q_scale,
            workspace13,
            workspace2,
            expert_tokens_meta,
            apply_router_weight_on_input,
            a1q_scale2=a1q_scale2,
        )
        # expert_map masks any non-local id; num_valid_tokens bounds the
        # persistent kernel to the real token rows [0, num_recv) so the padding
        # tail is never iterated (CUDA-graph-safe device scalar).
        valid_tokens = None
        if expert_tokens_meta and expert_tokens_meta.psum_recv_per_rank is not None:
            valid_tokens = expert_tokens_meta.psum_recv_per_rank[-1:]

        moe_fused_mul_sum(
            inputs=routes,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expert_map=expert_map,
            outputs=output,
            num_valid_tokens=valid_tokens,
        )
        return None

    def routes(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
        a1q_scale2: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """GEMM1 and GEMM2 of `apply`: the unweighted GEMM2 rows
        `[num_tokens, top_k, hidden]`, route `(t, k)` at `[t, k]`; a skipped
        route's row is left unwritten."""
        assert not apply_router_weight_on_input

        hidden_states = hidden_states.view(-1, hidden_states.size(-1))
        buffers = self.prepare_buffers(
            workspace13,
            workspace2,
            topk_ids.size(0),
            topk_ids.size(1),
            activation,
        )

        moe_kwargs1, moe_kwargs2, scatter_idx = self.prepare_humming_moe_kwargs(
            topk_ids=topk_ids,
            expert_map=expert_map,
            expert_tokens_meta=expert_tokens_meta,
        )

        if a1q_scale is not None and a1q_scale.element_size() == 1:
            # 1-byte group scales (MXFP8 uint8 UE8M0 or NVFP4 float8_e4m3fn)
            # pack four groups per int32 low byte first for Humming.
            a1q_scale = a1q_scale.view(torch.uint8).view(torch.int32)
        inputs, input_scale, input_scale_2 = self.process_input(
            "w13",
            inputs=hidden_states,
            input_scale=a1q_scale,
            input_scale_2=a1q_scale2,
            quanted_input=buffers.get("quanted_gate_up_input", None),
            group_scales=buffers.get("w13_group_scales", None),
        )

        valid_shape_m = int(moe_kwargs1["valid_shape_m"])
        use_fused_w13 = self._should_use_w13_fused_silu_mxfp8(valid_shape_m)
        if use_fused_w13:
            assert activation == self._w13_fused_activation
            fused_kwargs1 = {
                **moe_kwargs1,
                "compute_config": self._w13_fused_compute_config_str,
                "tuning_config": self.w13_fused_tuning_config_str,
            }
            w2_scales = buffers["w2_group_scales"]
            self.humming_forward(
                "w13",
                inputs=inputs,
                weight=w1,
                input_scale=input_scale,
                input_scale_2=input_scale_2,
                outputs=buffers["quanted_down_input"],
                output_scale=w2_scales,
                **fused_kwargs1,
            )
            inputs = buffers["quanted_down_input"]
            input_scale = w2_scales
            input_scale_2 = None
        else:
            unfused_kwargs1 = {
                **moe_kwargs1,
                "tuning_config": self.w13_unfused_tuning_config_str,
            }
            self.humming_forward(
                "w13",
                inputs=inputs,
                weight=w1,
                input_scale=input_scale,
                input_scale_2=input_scale_2,
                outputs=buffers["gate_up_output"],
                **unfused_kwargs1,
            )
            if self._w13_fused_silu_mxfp8:
                # Only reachable if EP>1 forces INDEXED bypass; deinterleave [g0,u0,...] -> [g|u].
                gu = buffers["gate_up_output"]
                gu.copy_(
                    gu.view(gu.shape[0], -1, 2).transpose(1, 2).contiguous().view_as(gu)
                )

            from vllm.model_executor.layers.quantization.utils.humming.indexed_activation_quant import (  # noqa: E501
                indexed_gated_activation_quant,
                resolve_indexed_activation_quant,
            )

            w2_plan = resolve_indexed_activation_quant(
                self.humming_configs["w2"],
                activation,
                self.activation_config,
                hadamard_block_size=self.quant_config.w2_hadamard_block_size,
                scatter_idx=scatter_idx,
                num_valid_tokens=None,
                hidden_dim=buffers["quanted_down_input"].size(-1),
            )
            if w2_plan is not None:
                inputs, input_scale = indexed_gated_activation_quant(
                    buffers["gate_up_output"],
                    buffers["quanted_down_input"],
                    topk_ids,
                    w2_plan,
                    group_scales=buffers.get("w2_group_scales", None),
                    expert_map=expert_map,
                )
                input_scale_2 = None
            else:
                inputs, input_scale, input_scale_2 = self.process_input(
                    "w2",
                    inputs=buffers["gate_up_output"],
                    quanted_input=buffers["quanted_down_input"],
                    group_scales=buffers.get("w2_group_scales", None),
                    activation=activation,
                    scatter_idx=scatter_idx,
                )

        self.humming_forward(
            "w2",
            inputs=inputs,
            weight=w2,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=buffers["down_output"].view(-1, self._hidden_dim),
            **moe_kwargs2,
        )
        return buffers["down_output"].view(*topk_ids.shape, -1)

    def warm_tuning_buckets(
        self,
        w13: torch.Tensor,
        w2: torch.Tensor,
        activation: MoEActivation,
        expert_map: torch.Tensor | None,
        buckets_by_sublayer: dict[str, tuple[tuple[Any, ...], list[tuple[int, int]]]],
        seen: set[tuple[Any, ...]],
    ) -> int:
        """Touch each pending `(valid_shape_m, block_m)` tuning bucket with an
        `M=1` launch so CUDA loads every reachable Humming fatbin at startup."""
        from vllm.model_executor.layers.quantization.utils.humming.indexed_activation_quant import (  # noqa: E501
            indexed_gated_activation_quant,
            resolve_indexed_activation_quant,
        )

        device = w13.device
        top_k = int(self.moe_config.experts_per_token)
        eid = 0
        if isinstance(expert_map, torch.Tensor) and expert_map.numel() > 0:
            valid = (expert_map >= 0).nonzero(as_tuple=False)
            if valid.numel() > 0:
                eid = int(valid[0].item())
        topk_ids = torch.full((1, top_k), eid, dtype=torch.int32, device=device)
        ws1_s, ws2_s, _ = self._workspace_shapes(1, top_k, activation)
        bufs = self.prepare_buffers(
            torch.zeros(ws1_s, dtype=self.moe_config.in_dtype, device=device),
            torch.zeros(ws2_s, dtype=self.moe_config.in_dtype, device=device),
            1,
            top_k,
            activation,
        )
        launched = 0

        def _launch(
            sub: str,
            weight: torch.Tensor,
            inp: torch.Tensor,
            sc1: torch.Tensor | None,
            sc2: torch.Tensor | None,
            out: torch.Tensor,
        ) -> int:
            key, buckets = buckets_by_sublayer[sub]
            tuning_str = (
                self.w13_tuning_config_str
                if sub == "w13"
                else self.w2_tuning_config_str
            )
            for rep_m, block_m in buckets:
                seen.add((*key, (rep_m, block_m)))
                s_ids, e_ids, n_pad = moe_align_block_size(
                    topk_ids=topk_ids,
                    block_size=block_m,
                    num_experts=self.global_num_experts,
                    expert_map=expert_map,
                    ignore_invalid_experts=True,
                )[:3]
                use_fused_w13 = sub == "w13" and self._should_use_w13_fused_silu_mxfp8(
                    rep_m
                )
                if sub == "w13":
                    bucket_out = (
                        bufs["quanted_down_input"]
                        if use_fused_w13
                        else bufs["gate_up_output"]
                    )
                    bucket_tuning_str = (
                        self.w13_fused_tuning_config_str
                        if use_fused_w13
                        else self.w13_unfused_tuning_config_str
                    )
                else:
                    bucket_out = out
                    bucket_tuning_str = tuning_str
                self.humming_forward(
                    sub,
                    inputs=inp,
                    weight=weight,
                    input_scale=sc1,
                    input_scale_2=sc2,
                    outputs=bucket_out,
                    output_scale=bufs["w2_group_scales"] if use_fused_w13 else None,
                    sorted_ids=s_ids,
                    expert_ids=e_ids,
                    num_tokens_padded=n_pad,
                    top_k=top_k if sub == "w13" else 1,
                    compute_config=(
                        self._w13_fused_compute_config_str
                        if use_fused_w13
                        else self.compute_config_str
                    ),
                    tuning_config=bucket_tuning_str,
                    valid_shape_m=rep_m,
                )
            return len(buckets)

        if "w13" in buckets_by_sublayer:
            hidden = torch.zeros(
                (1, self.moe_config.hidden_dim),
                dtype=self.moe_config.in_dtype,
                device=device,
            )
            i1, s1, s1_2 = self.process_input(
                "w13",
                inputs=hidden,
                quanted_input=bufs.get("quanted_gate_up_input"),
                group_scales=bufs.get("w13_group_scales"),
            )
            out1 = (
                bufs["quanted_down_input"]
                if self._w13_fused_silu_mxfp8
                else bufs["gate_up_output"]
            )
            launched += _launch("w13", w13, i1, s1, s1_2, out1)

        if "w2" in buckets_by_sublayer:
            s2: torch.Tensor | None
            s2_2: torch.Tensor | None
            if self._w13_fused_silu_mxfp8:
                i2 = bufs["quanted_down_input"]
                s2 = bufs["w2_group_scales"]
                s2_2 = None
            else:
                plan = resolve_indexed_activation_quant(
                    self.humming_configs["w2"],
                    activation,
                    self.activation_config,
                    hadamard_block_size=self.quant_config.w2_hadamard_block_size,
                    scatter_idx=None,
                    num_valid_tokens=None,
                    hidden_dim=bufs["quanted_down_input"].size(-1),
                )
                if plan is not None:
                    i2, s2 = indexed_gated_activation_quant(
                        bufs["gate_up_output"],
                        bufs["quanted_down_input"],
                        topk_ids,
                        plan,
                        group_scales=bufs.get("w2_group_scales"),
                        expert_map=expert_map,
                    )
                    s2_2 = None
                else:
                    i2, s2, s2_2 = self.process_input(
                        "w2",
                        inputs=bufs["gate_up_output"],
                        quanted_input=bufs["quanted_down_input"],
                        group_scales=bufs.get("w2_group_scales"),
                        activation=activation,
                    )
            out2 = bufs["down_output"].view(-1, self.moe_config.hidden_dim)
            launched += _launch("w2", w2, i2, s2, s2_2, out2)

        return launched


class HummingGroupedExperts(HummingExpertsBase):
    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def input_quant_key(self) -> QuantKey | None:
        """The pre-quantized row format GEMM1 accepts directly via `moe_permute`:
        - `kMxfp8Dynamic`: E4M3 codes + UE8M0 group-32 scales (four groups
          packed per int32 low byte first).
        - `kNvfp4DynamicToken`: packed E2M1 codes (`[T, H/2]` uint8) + E4M3
          group-16 scales (packed per int32) + float32 per-token scales."""
        from vllm.utils.humming import InputQuantizationMode, dtypes

        # Packed 1-byte group scales (group 32 -> 4 groups/int32 = 128 elems)
        # and moe_permute's 16-byte row alignment both require hidden_dim % 128.
        if self._hidden_dim % 128 != 0 or not moe_permute_unpermute_supported():
            return None
        config = self.humming_configs["w13"]
        hadamard = self.quant_config.w1_hadamard_block_size
        if (hadamard is not None and hadamard > 1) or self.compute_config.get(
            "use_m_major_input_scale", False
        ):
            return None
        if (
            config.input_quant_mode == InputQuantizationMode.DynamicGroup
            and config.a_dtype == dtypes.float8e4m3
            and config.as_dtype == dtypes.float8e8m0
            and config.input_scale_group_size == 32
        ):
            return kMxfp8Dynamic
        if (
            config.input_quant_mode == InputQuantizationMode.DynamicGroupToken
            and config.a_dtype == dtypes.float4e2m1
            and config.as_dtype == dtypes.float8e4m3
            and config.input_scale_group_size == 16
        ):
            return kNvfp4DynamicToken
        return None

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.PaddedStandard

    @staticmethod
    def humming_gemm_type() -> "HummingGemmType":
        from vllm.utils.humming import GemmType as HummingGemmType

        return HummingGemmType.GROUPED_CONTIGUOUS

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
        a1q_scale2: torch.Tensor | None = None,
    ) -> None:
        """Standard apply implementation for Humming grouped experts.

        Note: Humming kernels handle weights internally through the layer
        object, so w1, w2, a2_scale are unused. a1q_scale is None on the usual
        path (Humming quantizes the w13 input itself); for pre-quantized inputs
        (block-FP8, MXFP8, or DynamicGroupToken NVFP4) it carries the primary
        scale (and a1q_scale2 the optional per-token secondary scale) computed
        before dispatch. Scales are permuted alongside the tokens by moe_permute
        and forwarded to process_input so Humming skips the redundant w13
        quantization. The output is written into the `output` tensor the modular
        kernel supplies.
        """
        assert not apply_router_weight_on_input

        hidden_states = hidden_states.view(-1, hidden_states.size(-1))
        valid_shape_m = self.estimate_local_valid_shape_m(topk_ids)

        buffers = self.prepare_buffers(
            workspace13,
            workspace2,
            topk_ids.size(0),
            topk_ids.size(1),
            activation,
        )

        scratch = self._get_permute_scratch()
        if a1q_scale is None:
            assert scratch is not None
            scatter_metadata = moe_prepare_scatter(topk_ids, expert_map, scratch)
            expert_offsets, scatter_idx = scatter_metadata
            inv_perm = scatter_idx.flatten()
            # Bound the dynamic input quantization to the valid routes. Rows
            # past expert_offsets[-1] belong to non-local experts or to invalid
            # routes (e.g. -1 for padding tokens), with or without expert_map.
            num_valid_tokens = expert_offsets[-1:]
        else:
            # Prequantized inputs skip w13 quantization, so its buffer is free
            # to hold the permuted hidden states.
            permuted_hidden_states = buffers["quanted_gate_up_input"]
            assert permuted_hidden_states.dtype == hidden_states.dtype
            if a1q_scale.element_size() == 1:
                # 1-byte group scales (MXFP8 uint8 UE8M0 or NVFP4 float8_e4m3fn)
                # pack four groups per int32 low byte first for Humming.
                a1q_scale = a1q_scale.view(torch.uint8).view(torch.int32)
            hidden_states, a1q_scale, expert_offsets, inv_perm, permuted_idx = (
                moe_permute(
                    hidden_states=hidden_states,
                    a1q_scale=a1q_scale,
                    topk_ids=topk_ids,
                    n_expert=global_num_experts,
                    n_local_expert=self.num_experts,
                    expert_map=expert_map,
                    permuted_hidden_states=permuted_hidden_states,
                    scratch=scratch,
                )
            )
            if a1q_scale2 is not None and a1q_scale2.dim() > 1:
                a1q_scale2 = a1q_scale2[
                    permuted_idx.clamp(max=topk_ids.numel() - 1) // topk_ids.size(1)
                ]
            scatter_idx = None
            num_valid_tokens = None

        masked_pdl = envs.VLLM_HUMMING_MASKED_PDL
        inputs, input_scale, input_scale_2 = self.process_input(
            "w13",
            inputs=hidden_states,
            input_scale=a1q_scale,
            input_scale_2=a1q_scale2,
            quanted_input=buffers.get("quanted_gate_up_input", None),
            group_scales=buffers.get("w13_group_scales", None),
            scatter_idx=scatter_idx,
            num_valid_tokens=num_valid_tokens,
            use_pdl=True if masked_pdl else None,
        )

        use_fused_w13 = self._should_use_w13_fused_silu_mxfp8(valid_shape_m)
        if use_fused_w13:
            assert activation == self._w13_fused_activation
            w2_scales = buffers["w2_group_scales"]
            fused_w13_extra: dict[str, Any] = (
                {"use_pdl": False} if masked_pdl else {}
            )
            self.humming_forward(
                "w13",
                inputs=inputs,
                weight=w1,
                input_scale=input_scale,
                input_scale_2=input_scale_2,
                outputs=buffers["quanted_down_input"],
                output_scale=w2_scales,
                valid_shape_m=valid_shape_m,
                expert_layout=expert_offsets,
                compute_config=self._w13_fused_compute_config_str,
                tuning_config=self.w13_fused_tuning_config_str,
                **fused_w13_extra,
            )
            inputs = buffers["quanted_down_input"]
            input_scale = w2_scales
            input_scale_2 = None
        else:
            unfused_w13_extra: dict[str, Any] = (
                {
                    "use_pdl": _tuning_interval_allows_pdl(
                        self.w13_unfused_tuning_config, valid_shape_m
                    )
                }
                if masked_pdl
                else {}
            )
            w13_tuning_str = (
                self._get_tuning_config_str(
                    "w13", disable_pdl_tma_c=True, fused=False
                )
                if masked_pdl
                else self.w13_unfused_tuning_config_str
            )
            self.humming_forward(
                "w13",
                inputs=inputs,
                weight=w1,
                input_scale=input_scale,
                input_scale_2=input_scale_2,
                outputs=buffers["gate_up_output"],
                valid_shape_m=valid_shape_m,
                expert_layout=expert_offsets,
                compute_config=self.compute_config_str,
                tuning_config=w13_tuning_str,
                **unfused_w13_extra,
            )

            inputs, input_scale, input_scale_2 = self.process_input(
                "w2",
                inputs=buffers["gate_up_output"],
                quanted_input=buffers["quanted_down_input"],
                group_scales=buffers.get("w2_group_scales", None),
                activation=activation,
                num_valid_tokens=expert_offsets[-1:],
                paired_gate_up=self._w13_fused_silu_mxfp8,
                use_pdl=True if masked_pdl else None,
            )

        w2_extra: dict[str, Any] = (
            {"use_pdl": self._resolve_masked_w2_pdl(valid_shape_m)}
            if masked_pdl
            else {}
        )
        w2_tuning_str = (
            self._get_tuning_config_str("w2", disable_pdl_tma_c=True)
            if masked_pdl
            else self.w2_tuning_config_str
        )
        self.humming_forward(
            "w2",
            inputs=inputs,
            weight=w2,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=buffers["down_output"],
            valid_shape_m=valid_shape_m,
            expert_layout=expert_offsets,
            compute_config=self.compute_config_str,
            tuning_config=w2_tuning_str,
            **w2_extra,
        )

        moe_unpermute(
            out=output,
            permuted_hidden_states=buffers["down_output"].view(*topk_ids.shape, -1),
            topk_weights=topk_weights,
            inv_permuted_idx=inv_perm,
            expert_first_token_offset=expert_offsets,
        )

    def warm_tuning_buckets(
        self,
        w13: torch.Tensor,
        w2: torch.Tensor,
        activation: MoEActivation,
        expert_map: torch.Tensor | None,
        buckets_by_sublayer: dict[str, tuple[tuple[Any, ...], list[tuple[int, int]]]],
        seen: set[tuple[Any, ...]],
    ) -> int:
        """Touch each pending `(valid_shape_m, block_m)` grouped tuning bucket
        with an `M=1` launch so CUDA loads every reachable Humming fatbin at
        startup."""
        device = w13.device
        top_k = int(self.moe_config.experts_per_token)
        local_eid = 0
        if isinstance(expert_map, torch.Tensor) and expert_map.numel() > 0:
            valid = (expert_map >= 0).nonzero(as_tuple=False)
            if valid.numel() > 0:
                local_eid = int(expert_map[int(valid[0].item())].item())
        expert_offsets = torch.zeros(
            self.num_experts + 1, dtype=torch.int64, device=device
        )
        expert_offsets[local_eid + 1 :] = top_k
        scatter_idx = torch.arange(top_k, dtype=torch.int32, device=device).view(
            1, top_k
        )
        ws1_s, ws2_s, _ = self._workspace_shapes(1, top_k, activation)
        bufs = self.prepare_buffers(
            torch.zeros(ws1_s, dtype=self.moe_config.in_dtype, device=device),
            torch.zeros(ws2_s, dtype=self.moe_config.in_dtype, device=device),
            1,
            top_k,
            activation,
        )
        launched = 0

        def _launch(
            sub: str,
            weight: torch.Tensor,
            inp: torch.Tensor,
            sc1: torch.Tensor | None,
            sc2: torch.Tensor | None,
            out: torch.Tensor,
        ) -> int:
            key, buckets = buckets_by_sublayer[sub]
            for rep_m, block_m in buckets:
                seen.add((*key, (rep_m, block_m)))
                use_fused_w13 = sub == "w13" and self._should_use_w13_fused_silu_mxfp8(
                    rep_m
                )
                if sub == "w13":
                    bucket_out = (
                        bufs["quanted_down_input"]
                        if use_fused_w13
                        else bufs["gate_up_output"]
                    )
                    bucket_tuning_str = (
                        self.w13_fused_tuning_config_str
                        if use_fused_w13
                        else self.w13_unfused_tuning_config_str
                    )
                else:
                    bucket_out = out
                    bucket_tuning_str = self.w2_tuning_config_str
                self.humming_forward(
                    sub,
                    inputs=inp,
                    weight=weight,
                    input_scale=sc1,
                    input_scale_2=sc2,
                    outputs=bucket_out,
                    output_scale=bufs["w2_group_scales"] if use_fused_w13 else None,
                    valid_shape_m=rep_m,
                    expert_layout=expert_offsets,
                    compute_config=(
                        self._w13_fused_compute_config_str
                        if use_fused_w13
                        else self.compute_config_str
                    ),
                    tuning_config=bucket_tuning_str,
                )
            return len(buckets)

        if "w13" in buckets_by_sublayer:
            hidden = torch.zeros(
                (1, self.moe_config.hidden_dim),
                dtype=self.moe_config.in_dtype,
                device=device,
            )
            i1, s1, s1_2 = self.process_input(
                "w13",
                inputs=hidden,
                quanted_input=bufs.get("quanted_gate_up_input"),
                group_scales=bufs.get("w13_group_scales"),
                scatter_idx=scatter_idx,
                num_valid_tokens=expert_offsets[-1:],
            )
            out1 = (
                bufs["quanted_down_input"]
                if self._w13_fused_silu_mxfp8
                else bufs["gate_up_output"]
            )
            launched += _launch("w13", w13, i1, s1, s1_2, out1)

        if "w2" in buckets_by_sublayer:
            s2: torch.Tensor | None
            s2_2: torch.Tensor | None
            if self._w13_fused_silu_mxfp8:
                i2 = bufs["quanted_down_input"]
                s2 = bufs["w2_group_scales"]
                s2_2 = None
            else:
                i2, s2, s2_2 = self.process_input(
                    "w2",
                    inputs=bufs["gate_up_output"],
                    quanted_input=bufs["quanted_down_input"],
                    group_scales=bufs.get("w2_group_scales"),
                    activation=activation,
                    num_valid_tokens=expert_offsets[-1:],
                )
            launched += _launch("w2", w2, i2, s2, s2_2, bufs["down_output"])

        return launched


class BatchedHummingGroupedExperts(HummingExpertsBase):
    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceDelegate()

    def input_quant_key(self) -> QuantKey | None:
        """The pre-quantized row format GEMM1 accepts directly (`kMxfp8Dynamic`:
        E4M3 codes + UE8M0 group-32 scales, row-major, packed four groups per
        int32 low byte first for Humming)."""
        from vllm.utils.humming import InputQuantizationMode, dtypes

        config = self.humming_configs["w13"]
        hadamard = self.quant_config.w1_hadamard_block_size
        if (hadamard is not None and hadamard > 1) or self.compute_config.get(
            "use_m_major_input_scale", False
        ):
            return None
        if (
            config.input_quant_mode == InputQuantizationMode.DynamicGroup
            and config.a_dtype == dtypes.float8e4m3
            and config.as_dtype == dtypes.float8e8m0
            and config.input_scale_group_size == 32
        ):
            return kMxfp8Dynamic
        return None

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.BatchedExperts

    @staticmethod
    def humming_gemm_type() -> "HummingGemmType":
        from vllm.utils.humming import GemmType as HummingGemmType

        return HummingGemmType.GROUPED_MASKED

    def effective_humming_gemm_type(self) -> "HummingGemmType":
        from vllm.utils.humming import GemmType as HummingGemmType

        if self._compact_grouped_contiguous:
            return HummingGemmType.GROUPED_CONTIGUOUS
        return HummingGemmType.GROUPED_MASKED

    def enable_compact_grouped_contiguous(self, compact_max_rows: int) -> None:
        """Switch batched grouped experts from 3D `GROUPED_MASKED` to compact 2D
        `GROUPED_CONTIGUOUS` consuming `[compact_max_rows, K]` and int32
        `expert_offsets[num_local_experts + 1]`.

        When opt-in `VLLM_HUMMING_COMPACT_ROW_CAP > 0`, persistent Humming
        workspaces and `down_output` are capped at
        `min(compact_max_rows, VLLM_HUMMING_COMPACT_ROW_CAP)` while runtime
        batches exceeding the cap dynamically allocate standalone fallback
        buffers without violating `WorkspaceManager.lock()`.
        """
        if compact_max_rows <= 0:
            raise ValueError(
                f"compact_max_rows must be positive, got {compact_max_rows}."
            )
        row_cap = int(envs.VLLM_HUMMING_COMPACT_ROW_CAP)
        if row_cap < 0:
            raise ValueError(
                f"VLLM_HUMMING_COMPACT_ROW_CAP must be >= 0, got {row_cap}."
            )
        full_rows = int(compact_max_rows)
        effective_rows = min(full_rows, row_cap) if row_cap > 0 else full_rows
        if (
            self._compact_grouped_contiguous
            and getattr(self, "_compact_full_max_rows", None) == full_rows
            and self._compact_max_rows == effective_rows
        ):
            return
        self._compact_grouped_contiguous = True
        self._compact_full_max_rows = full_rows
        self._compact_max_rows = effective_rows
        self.init_humming_moe()
        if effective_rows < full_rows:
            logger.info_once(
                "Enabled D28 compact GROUPED_CONTIGUOUS mode on "
                "BatchedHummingGroupedExperts (compact_max_rows=%d, capped from "
                "full_compact_max_rows=%d via VLLM_HUMMING_COMPACT_ROW_CAP=%d, "
                "local_experts=%d).",
                self._compact_max_rows,
                full_rows,
                row_cap,
                self.num_experts,
            )
        else:
            logger.info_once(
                "Enabled D28 compact GROUPED_CONTIGUOUS mode on "
                "BatchedHummingGroupedExperts (compact_max_rows=%d, local_experts=%d).",
                self._compact_max_rows,
                self.num_experts,
            )

    def compact_row_cap_is_active(self) -> bool:
        """Whether compact GROUPED_CONTIGUOUS workspaces are capped below the
        RDMA buffer's worst-case compact row capacity."""
        full_rows = getattr(self, "_compact_full_max_rows", None)
        return bool(
            self._compact_grouped_contiguous
            and self._compact_max_rows is not None
            and full_rows is not None
            and self._compact_max_rows < full_rows
        )

    @contextlib.contextmanager
    def _compact_exec_rows_override(self, compact_rows: int | None):
        """Scope a caller-resolved compact row capacity across apply calls to
        avoid duplicate overflow checks within the same chunk."""
        prev = getattr(self, "_active_compact_exec_rows", None)
        self._active_compact_exec_rows = compact_rows
        try:
            yield
        finally:
            self._active_compact_exec_rows = prev

    def _compact_rows_upper_bound(self, topk_ids: torch.Tensor) -> int | None:
        """Strict CPU upper bound on received compact rows (`expert_offsets[-1]`)
        requiring zero GPU synchronization, or None when peer rank token counts
        are unavailable."""
        top_k = int(topk_ids.size(1))
        global_tokens: int | None = None
        if self._active_chunk_global_num_tokens is not None:
            global_tokens = int(self._active_chunk_global_num_tokens)
        else:
            if is_forward_context_available():
                dp_meta = get_forward_context().dp_metadata
                if dp_meta is not None:
                    if dp_meta.local_sizes is not None:
                        global_tokens = int(sum(dp_meta.local_sizes))
                    elif dp_meta.num_tokens_across_dp_cpu is not None:
                        global_tokens = int(
                            dp_meta.num_tokens_across_dp_cpu.sum().item()
                        )
            if (
                global_tokens is None
                and (getattr(self, "num_dispatchers", 1) or 1) <= 1
            ):
                global_tokens = int(topk_ids.size(0))
        if global_tokens is None:
            return None
        bound = global_tokens * top_k
        full_rows = getattr(self, "_compact_full_max_rows", None)
        if full_rows is not None:
            bound = min(bound, full_rows)
        return bound

    def resolve_compact_exec_rows(
        self,
        *,
        expert_offsets: torch.Tensor,
        topk_ids: torch.Tensor,
        full_input_rows: int,
    ) -> int:
        """Resolve the safe compact row capacity for the current chunk/batch.

        - Returns `self._compact_max_rows` with zero D2H sync whenever the cap
          is inactive or the strict CPU token upper bound fits within the cap.
        - Skips host sync and dynamic reallocation during CUDA Graph capture or
          warmup (`in_cudagraph_capture_or_warmup()`).
        - When opt-in `VLLM_HUMMING_COMPACT_ROW_CAP_DEVICE_GUARD=1` is enabled
          on CUDA, launches a 1-thread GPU device-side assert on
          `expert_offsets[-1]` and returns `cap` with zero host synchronization.
        - Otherwise inspects `expert_offsets[-1]` in eager mode and returns a
          rounded fallback row count `<= full_input_rows` when actual rows
          exceed `self._compact_max_rows`.
        """
        assert self._compact_max_rows is not None
        cap = int(self._compact_max_rows)
        full_rows = getattr(self, "_compact_full_max_rows", None)
        if full_rows is None:
            full_rows = int(full_input_rows)
        else:
            full_rows = min(int(full_rows), int(full_input_rows))
        if cap >= full_rows:
            return cap

        upper = self._compact_rows_upper_bound(topk_ids)
        if upper is not None and upper <= cap:
            return cap

        if in_cudagraph_capture_or_warmup():
            logger.warning_once(
                "Skipping dynamic compact row cap check during CUDA Graph "
                "capture/warmup (compact_max_rows=%d, full_compact_max_rows=%d).",
                cap,
                full_rows,
            )
            return cap

        if (
            envs.VLLM_HUMMING_COMPACT_ROW_CAP_DEVICE_GUARD
            and expert_offsets.is_cuda
            and HAS_TRITON
            and not torch.compiler.is_compiling()
        ):
            logger.info_once(
                "Using zero-sync GPU device guard for "
                "VLLM_HUMMING_COMPACT_ROW_CAP=%d (full_compact_max_rows=%d); "
                "host .item() sync and dynamic fallback buffers are bypassed.",
                cap,
                full_rows,
            )
            _launch_compact_row_cap_device_guard(expert_offsets, cap)
            return cap

        actual_rows = int(expert_offsets[-1].item())
        if actual_rows > full_rows:
            raise RuntimeError(
                f"Compact GROUPED_CONTIGUOUS received {actual_rows} rows, "
                f"exceeding dispatch compact capacity ({full_rows})."
            )
        if actual_rows <= cap:
            return cap

        granularity = min(4096, max(1, cap))
        fallback_rows = min(
            full_rows,
            ((actual_rows + granularity - 1) // granularity) * granularity,
        )
        logger.warning_once(
            "Compact GROUPED_CONTIGUOUS batch received %d rows (> "
            "VLLM_HUMMING_COMPACT_ROW_CAP=%d); using dynamic fallback buffers "
            "for %d rows (full_compact_max_rows=%d).",
            actual_rows,
            cap,
            fallback_rows,
            full_rows,
        )
        return fallback_rows

    def allocate_compact_fallback_buffers(
        self,
        *,
        compact_rows: int,
        in_dtype: torch.dtype,
        device: torch.device,
        M: int,
        topk: int,
        activation: MoEActivation,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Allocate standalone `(workspace13, workspace2, expert_out)` for an
        overflow compact chunk without growing or violating a locked
        `WorkspaceManager`."""
        ws13_shape, ws2_shape, expert_out_shape = self._workspace_shapes(
            M,
            topk,
            activation,
            compact_rows=compact_rows,
        )
        ws_dtype = self.workspace_dtype(in_dtype)
        ws13_numel = math.prod(ws13_shape)
        out_numel = math.prod(expert_out_shape)
        common_size = max(1, ws13_numel, out_numel)
        common = torch.empty((common_size,), dtype=ws_dtype, device=device)
        workspace2 = torch.empty(ws2_shape, dtype=ws_dtype, device=device)
        workspace13 = common[:ws13_numel].view(ws13_shape)
        expert_out = common[:out_numel].view(expert_out_shape)
        return workspace13, workspace2, expert_out

    def supports_expert_slice(self) -> bool:
        return True

    def workspace_shapes_for_expert_slice(
        self,
        M: int,
        topk: int,
        activation: MoEActivation,
        num_slice_experts: int,
        *,
        max_tokens_per_expert: int | None = None,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        return self._workspace_shapes(
            M,
            topk,
            activation,
            num_experts=num_slice_experts,
            max_tokens_per_expert=max_tokens_per_expert,
        )

    def _apply_experts(
        self,
        *,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        a1q_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
        expert_slice: tuple[int, int] | None = None,
        num_sms: int | None = None,
        w2_num_sms: int | None = None,
    ) -> None:
        assert not apply_router_weight_on_input
        assert expert_tokens_meta is not None

        slice_experts: int | None = None
        if expert_slice is not None:
            start, end = expert_slice
            if not (0 <= start < end <= self.num_experts):
                raise ValueError(
                    f"Invalid expert slice [{start}:{end}) for "
                    f"num_experts={self.num_experts}."
                )
            slice_experts = end - start
            w1 = w1[start:end]
            w2 = w2[start:end]

        stride_m: int | None = (
            hidden_states.size(1)
            if (
                self.is_batched()
                and not self._compact_grouped_contiguous
                and hidden_states.dim() == 3
            )
            else None
        )
        hidden_states = hidden_states.view(-1, hidden_states.size(-1))
        # Keep the (batched) block-FP8 scale row-aligned with the flattened
        # [num_experts * max_tokens, K] hidden states above.
        if a1q_scale is not None and a1q_scale.dim() == 3:
            a1q_scale = a1q_scale.view(-1, a1q_scale.size(-1))
        if a1q_scale is not None and a1q_scale.element_size() == 1:
            # 1-byte group scales (MXFP8 uint8 UE8M0) pack four groups per
            # int32 low byte first for Humming.
            a1q_scale = a1q_scale.contiguous().view(torch.uint8).view(torch.int32)
        valid_shape_m = self.estimate_local_valid_shape_m(
            topk_ids, num_experts=slice_experts
        )
        compact_exec_rows: int | None = None
        if self._compact_grouped_contiguous:
            if expert_slice is not None:
                raise ValueError(
                    "expert_slice is not supported in compact GROUPED_CONTIGUOUS mode."
                )
            expert_layout = expert_tokens_meta.expert_offsets
            assert expert_layout is not None, (
                "BatchedHummingGroupedExperts compact GROUPED_CONTIGUOUS mode "
                "requires expert_tokens_meta.expert_offsets."
            )
            proc_expert_tokens = None
            proc_num_valid_tokens = expert_layout[-1:]
            override_rows = getattr(self, "_active_compact_exec_rows", None)
            if override_rows is not None:
                required_rows: int | None = int(override_rows)
            elif self.compact_row_cap_is_active():
                required_rows = self.resolve_compact_exec_rows(
                    expert_offsets=expert_layout,
                    topk_ids=topk_ids,
                    full_input_rows=hidden_states.size(0),
                )
            else:
                required_rows = None
            if required_rows is not None:
                out_rows = int(output.size(0))
                if out_rows < required_rows:
                    raise RuntimeError(
                        f"Compact GROUPED_CONTIGUOUS output tensor has {out_rows} "
                        f"rows, fewer than required {required_rows} rows; allocate "
                        "dynamic fallback buffers before invoking experts."
                    )
                compact_exec_rows = out_rows
                if hidden_states.size(0) > compact_exec_rows:
                    hidden_states = hidden_states[:compact_exec_rows]
                if a1q_scale is not None and a1q_scale.size(0) > compact_exec_rows:
                    a1q_scale = a1q_scale[:compact_exec_rows]
                ws13_req, ws2_req, _ = self._workspace_shapes(
                    topk_ids.size(0),
                    topk_ids.size(1),
                    activation,
                    compact_rows=compact_exec_rows,
                )
                if workspace13.numel() < math.prod(ws13_req):
                    workspace13 = torch.empty(
                        ws13_req, dtype=workspace13.dtype, device=workspace13.device
                    )
                if workspace2.numel() < math.prod(ws2_req):
                    workspace2 = torch.empty(
                        ws2_req, dtype=workspace2.dtype, device=workspace2.device
                    )
        else:
            expert_layout = expert_tokens_meta.expert_num_tokens
            proc_expert_tokens = expert_layout
            proc_num_valid_tokens = None

        buffers = self.prepare_buffers(
            workspace13,
            workspace2,
            topk_ids.size(0),
            topk_ids.size(1),
            activation,
            num_experts=slice_experts,
            max_tokens_per_expert=stride_m,
            compact_rows=compact_exec_rows,
        )

        inputs, input_scale, input_scale_2 = self.process_input(
            "w13",
            inputs=hidden_states,
            input_scale=a1q_scale,
            quanted_input=buffers.get("quanted_gate_up_input", None),
            group_scales=buffers.get("w13_group_scales", None),
            expert_tokens=proc_expert_tokens,
            num_valid_tokens=proc_num_valid_tokens,
            expert_slice=expert_slice,
        )

        masked_pdl = envs.VLLM_HUMMING_MASKED_PDL and expert_slice is None
        use_fused_w13 = self._should_use_w13_fused_silu_mxfp8(valid_shape_m)
        if use_fused_w13:
            assert activation == self._w13_fused_activation
            w2_scales = buffers["w2_group_scales"]
            fused_w13_extra: dict[str, Any] = (
                {"use_pdl": False} if masked_pdl else {}
            )
            self.humming_forward(
                "w13",
                inputs=inputs,
                weight=w1,
                input_scale=input_scale,
                input_scale_2=input_scale_2,
                outputs=buffers["quanted_down_input"],
                output_scale=w2_scales,
                valid_shape_m=valid_shape_m,
                expert_layout=expert_layout,
                compute_config=self._w13_fused_compute_config_str,
                tuning_config=self._get_tuning_config_str(
                    "w13",
                    slice_experts,
                    disable_pdl=True,
                    num_sms=num_sms,
                    fused=True,
                ),
                expert_slice=expert_slice,
                **fused_w13_extra,
            )
            inputs = buffers["quanted_down_input"]
            input_scale = w2_scales
            input_scale_2 = None
        else:
            self.humming_forward(
                "w13",
                inputs=inputs,
                weight=w1,
                input_scale=input_scale,
                input_scale_2=input_scale_2,
                outputs=buffers["gate_up_output"],
                valid_shape_m=valid_shape_m,
                expert_layout=expert_layout,
                compute_config=self.compute_config_str,
                tuning_config=self._get_tuning_config_str(
                    "w13",
                    slice_experts,
                    disable_pdl=expert_slice is not None,
                    disable_pdl_tma_c=True,
                    num_sms=num_sms,
                    fused=False,
                ),
                expert_slice=expert_slice,
            )

            inputs, input_scale, input_scale_2 = self.process_input(
                "w2",
                inputs=buffers["gate_up_output"],
                quanted_input=buffers["quanted_down_input"],
                group_scales=buffers.get("w2_group_scales", None),
                expert_tokens=proc_expert_tokens,
                num_valid_tokens=proc_num_valid_tokens,
                activation=activation,
                expert_slice=expert_slice,
                paired_gate_up=self._w13_fused_silu_mxfp8,
                use_pdl=True if masked_pdl else None,
            )

        w2_pdl_extra: dict[str, Any] = (
            {"use_pdl": self._resolve_masked_w2_pdl(valid_shape_m, expert_slice)}
            if masked_pdl
            else {}
        )
        self.humming_forward(
            "w2",
            inputs=inputs,
            weight=w2,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=output.view(-1, hidden_states.size(-1)),
            valid_shape_m=valid_shape_m,
            expert_layout=expert_layout,
            compute_config=self.compute_config_str,
            tuning_config=self._get_tuning_config_str(
                "w2",
                slice_experts,
                disable_pdl=expert_slice is not None,
                disable_pdl_tma_c=True,
                num_sms=w2_num_sms if w2_num_sms is not None else num_sms,
            ),
            expert_slice=expert_slice,
            **w2_pdl_extra,
        )

    def apply_expert_slice(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
        *,
        expert_start: int,
        expert_end: int,
        num_sms: int | None = None,
    ) -> None:
        self._apply_experts(
            output=output,
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_ids=topk_ids,
            activation=activation,
            a1q_scale=a1q_scale,
            workspace13=workspace13,
            workspace2=workspace2,
            expert_tokens_meta=expert_tokens_meta,
            apply_router_weight_on_input=apply_router_weight_on_input,
            expert_slice=(expert_start, expert_end),
            num_sms=num_sms,
        )

    def apply_w13_and_prepare_w2(
        self,
        *,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        a1q_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
        num_sms: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, int, int]:
        """Run w13 + w2 input activation/quant on the caller stream (e.g.
        156-SM moe_green_stream) and return the prepared w2 inputs so unoverlapped
        first/last chunk w2 can execute on full 188-SM compute_stream."""
        assert not apply_router_weight_on_input
        assert expert_tokens_meta is not None
        hidden_dim = hidden_states.size(-1)
        hidden_2d = hidden_states.view(-1, hidden_dim)
        if a1q_scale is not None and a1q_scale.dim() == 3:
            a1q_scale = a1q_scale.view(-1, a1q_scale.size(-1))
        if a1q_scale is not None and a1q_scale.element_size() == 1:
            a1q_scale = a1q_scale.contiguous().view(torch.uint8).view(torch.int32)
        valid_shape_m = self.estimate_local_valid_shape_m(topk_ids)
        compact_exec_rows: int | None = None
        if self._compact_grouped_contiguous:
            expert_layout = expert_tokens_meta.expert_offsets
            assert expert_layout is not None, (
                "BatchedHummingGroupedExperts compact GROUPED_CONTIGUOUS mode "
                "requires expert_tokens_meta.expert_offsets."
            )
            proc_expert_tokens = None
            proc_num_valid_tokens = expert_layout[-1:]
            override_rows = getattr(self, "_active_compact_exec_rows", None)
            if override_rows is not None:
                compact_exec_rows = int(override_rows)
            elif self.compact_row_cap_is_active():
                compact_exec_rows = self.resolve_compact_exec_rows(
                    expert_offsets=expert_layout,
                    topk_ids=topk_ids,
                    full_input_rows=hidden_2d.size(0),
                )
            if compact_exec_rows is not None:
                if hidden_2d.size(0) > compact_exec_rows:
                    hidden_2d = hidden_2d[:compact_exec_rows]
                if a1q_scale is not None and a1q_scale.size(0) > compact_exec_rows:
                    a1q_scale = a1q_scale[:compact_exec_rows]
                ws13_req, ws2_req, _ = self._workspace_shapes(
                    topk_ids.size(0),
                    topk_ids.size(1),
                    activation,
                    compact_rows=compact_exec_rows,
                )
                if workspace13.numel() < math.prod(ws13_req):
                    workspace13 = torch.empty(
                        ws13_req, dtype=workspace13.dtype, device=workspace13.device
                    )
                if workspace2.numel() < math.prod(ws2_req):
                    workspace2 = torch.empty(
                        ws2_req, dtype=workspace2.dtype, device=workspace2.device
                    )
        else:
            expert_layout = expert_tokens_meta.expert_num_tokens
            proc_expert_tokens = expert_layout
            proc_num_valid_tokens = None
        buffers = self.prepare_buffers(
            workspace13,
            workspace2,
            topk_ids.size(0),
            topk_ids.size(1),
            activation,
            compact_rows=compact_exec_rows,
        )
        inputs, input_scale, input_scale_2 = self.process_input(
            "w13",
            inputs=hidden_2d,
            input_scale=a1q_scale,
            quanted_input=buffers.get("quanted_gate_up_input", None),
            group_scales=buffers.get("w13_group_scales", None),
            expert_tokens=proc_expert_tokens,
            num_valid_tokens=proc_num_valid_tokens,
        )
        masked_pdl = envs.VLLM_HUMMING_MASKED_PDL
        use_fused_w13 = self._should_use_w13_fused_silu_mxfp8(valid_shape_m)
        w2_scale: torch.Tensor | None
        w2_scale_2: torch.Tensor | None
        if use_fused_w13:
            assert activation == self._w13_fused_activation
            w2_in = buffers["quanted_down_input"]
            w2_scale = buffers["w2_group_scales"]
            w2_scale_2 = None
            fused_w13_extra: dict[str, Any] = (
                {"use_pdl": False} if masked_pdl else {}
            )
            self.humming_forward(
                "w13",
                inputs=inputs,
                weight=w1,
                input_scale=input_scale,
                input_scale_2=input_scale_2,
                outputs=w2_in,
                output_scale=w2_scale,
                valid_shape_m=valid_shape_m,
                expert_layout=expert_layout,
                compute_config=self._w13_fused_compute_config_str,
                tuning_config=self._get_tuning_config_str(
                    "w13",
                    None,
                    disable_pdl=True,
                    num_sms=num_sms,
                    fused=True,
                ),
                **fused_w13_extra,
            )
        else:
            self.humming_forward(
                "w13",
                inputs=inputs,
                weight=w1,
                input_scale=input_scale,
                input_scale_2=input_scale_2,
                outputs=buffers["gate_up_output"],
                valid_shape_m=valid_shape_m,
                expert_layout=expert_layout,
                compute_config=self.compute_config_str,
                tuning_config=self._get_tuning_config_str(
                    "w13",
                    None,
                    disable_pdl=False,
                    disable_pdl_tma_c=True,
                    num_sms=num_sms,
                    fused=False,
                ),
            )
            w2_in, w2_scale, w2_scale_2 = self.process_input(
                "w2",
                inputs=buffers["gate_up_output"],
                quanted_input=buffers["quanted_down_input"],
                group_scales=buffers.get("w2_group_scales", None),
                expert_tokens=proc_expert_tokens,
                num_valid_tokens=proc_num_valid_tokens,
                activation=activation,
                paired_gate_up=self._w13_fused_silu_mxfp8,
                use_pdl=True if masked_pdl else None,
            )
        return w2_in, w2_scale, w2_scale_2, valid_shape_m, hidden_dim

    def apply_w2(
        self,
        *,
        output: torch.Tensor,
        w2_inputs: torch.Tensor,
        w2: torch.Tensor,
        w2_input_scale: torch.Tensor | None,
        w2_input_scale_2: torch.Tensor | None,
        valid_shape_m: int,
        hidden_dim: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        num_sms: int | None = None,
    ) -> None:
        assert expert_tokens_meta is not None
        if self._compact_grouped_contiguous:
            expert_layout = expert_tokens_meta.expert_offsets
            assert expert_layout is not None, (
                "BatchedHummingGroupedExperts compact GROUPED_CONTIGUOUS mode "
                "requires expert_tokens_meta.expert_offsets."
            )
        else:
            expert_layout = expert_tokens_meta.expert_num_tokens
        w2_pdl_extra: dict[str, Any] = (
            {"use_pdl": self._resolve_masked_w2_pdl(valid_shape_m)}
            if envs.VLLM_HUMMING_MASKED_PDL
            else {}
        )
        self.humming_forward(
            "w2",
            inputs=w2_inputs,
            weight=w2,
            input_scale=w2_input_scale,
            input_scale_2=w2_input_scale_2,
            outputs=output.view(-1, hidden_dim),
            valid_shape_m=valid_shape_m,
            expert_layout=expert_layout,
            compute_config=self.compute_config_str,
            tuning_config=self._get_tuning_config_str(
                "w2",
                None,
                disable_pdl=False,
                disable_pdl_tma_c=True,
                num_sms=num_sms,
            ),
            **w2_pdl_extra,
        )

    def apply_with_num_sms(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
        *,
        num_sms: int | None = None,
        w2_num_sms: int | None = None,
    ) -> None:
        """Apply batched grouped experts with optional split w13/w2 runtime SM caps."""
        self._apply_experts(
            output=output,
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_ids=topk_ids,
            activation=activation,
            a1q_scale=a1q_scale,
            workspace13=workspace13,
            workspace2=workspace2,
            expert_tokens_meta=expert_tokens_meta,
            apply_router_weight_on_input=apply_router_weight_on_input,
            num_sms=num_sms,
            w2_num_sms=w2_num_sms,
        )

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        """Standard apply implementation for Humming batched grouped experts.

        Note: Humming kernels handle weights internally through the layer
        object, so w1, w2, a2_scale are unused. a1q_scale is None on the usual
        path (Humming quantizes the w13 input itself); for block-FP8 activations
        it carries the scale computed before dispatch, which is forwarded to
        process_input so Humming skips the redundant w13 quantization. The
        output is written into the `output` tensor the modular kernel supplies.
        """
        self._apply_experts(
            output=output,
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_ids=topk_ids,
            activation=activation,
            a1q_scale=a1q_scale,
            workspace13=workspace13,
            workspace2=workspace2,
            expert_tokens_meta=expert_tokens_meta,
            apply_router_weight_on_input=apply_router_weight_on_input,
        )
