# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dispatch DSV4.1 mHC operations and overlap coefficient generation."""

import inspect
import weakref
import sys
from collections.abc import Callable
from contextlib import suppress
from functools import cache, partial
from typing import TYPE_CHECKING, Any, cast

import torch

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import get_tp_group
from vllm.forward_context import in_piecewise_cudagraph
from vllm.logger import init_logger
from vllm.model_executor.kernels.mhc.tilelang import (
    mhc_fused_post_pre_delayed_tilelang,
    mhc_post_tilelang,
    mhc_pre_delayed_tilelang,
)
from vllm.model_executor.layers.fused_moe.moe_output import (
    MoEOutput,
    UnfinalizedMoEOutput,
    finalize_moe_output,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
    flush_pending_chunk_combine,
    has_pending_chunk_combine,
    pop_pending_chunk_combine,
    wait_pending_chunk_combine,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.deep_gemm import is_deep_gemm_supported
from vllm.utils.import_utils import has_cutedsl

from .mega_mhc import (
    can_use_mega_mhc,
    mhc_shifted_post_pre_deep_gemm,
)

if TYPE_CHECKING:
    from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator

    from ..specialized_decode.ampere.all_reduce import AmpereAllReduce
    from .cute_dsl import AllReduceMHC

logger = init_logger(__name__)

# GB200 TP4/FlashInfer improves through 16 tokens; larger screens tie or regress.
MHC_OVERLAP_MAX_TOKENS = 16

# The fused all-reduce + mHC kernel of the overlap path, built once by
# init_mhc_all_reduce.
_all_reduce_mhc: "AllReduceMHC | None" = None
# The SM80 boundaries' two-shot Lamport all-reduce, built once by
# init_ampere_all_reduce.
_ampere_all_reduce: "AmpereAllReduce | None" = None


def supports_mhc_overlap(vllm_config: VllmConfig) -> bool:
    """Check kernel requirements and safety of sharing the coefficient stream."""
    config = vllm_config.model_config.hf_config
    # DeepGEMM's prenorm kernel requires K % 64 == 0, N % 8 == 0, and N <= 32.
    mix_size = config.hc_mult * (config.hc_mult + 2)
    return (
        current_platform.is_device_capability_family(100)
        and is_deep_gemm_supported()
        and config.hidden_size % 64 == 0
        and 0 < mix_size <= 32
        and mix_size % 8 == 0
        and not vllm_config.parallel_config.use_ubatching
    )


# The SM80 mHC kernels (specialized_decode/ampere/mhc/) take boundaries of
# up to this many rows; larger ones keep the TileLang kernels.
AMPERE_MHC_MAX_TOKENS = 256
# SM90 runs the same kernels up to this many rows, with the coefficients on
# CUDA cores (see ``_uses_mma``): on H100 at TP8 with five draft tokens they
# beat the stock boundary, whose projection runs on DeepGEMM's tensor-core
# kernel, at 48 rows and lost from 96.
SM90_MHC_MAX_TOKENS = 48
# SM12x runs them up to this many rows (matching `MAX_ROWS`), with the
# coefficients on tensor cores (`_uses_mma`) on the side stream in FULL decode
# graphs: on RTX PRO 6000 (188 SMs, hidden=5120) this cuts exposed mHC latency
# by 39-70% across M=1..256 over the serialized DeepGEMM + TileLang fallback
# with zero runtime JIT after `prepare_ampere_mhc`.
SM12X_MHC_MAX_TOKENS = 1024
# The fused all-reduce is one-shot, as FlashInfer's MNNVL one-shot kernel,
# which vLLM's all-reduce leaves for its two-shot one above 1 MiB of all
# ranks' rows (MNNVL_ONE_SHOT_THRESHOLD): 12 rows of DSV4.1 at TP8. On H100 at
# TP8 with five draft tokens the fused boundary takes 2.5% off a decode step
# at 6 rows, and is 1.2% and 3.0% slower than the two-shot one at 24 and 48.
SM90_MHC_ALL_REDUCE_MAX_TOKENS = 12
# The most rows whose open MoE output the SM12x boundaries all-reduce
# (`moe_all_reduce`): RTX PRO 6000 TP8 saves 1.6-4.6 us a boundary from 6 to
# 48 rows over the separate top-k sum, shared add and all-reduce; decode
# steps of 16 requests with five drafts each.
MOE_ALL_REDUCE_MAX_TOKENS = 96


@cache
def ampere_mhc_max_tokens() -> int:
    """The most rows an mHC boundary takes the SM80 CuTe DSL kernels for:
    up to `AMPERE_MHC_MAX_TOKENS` on SM80, `SM12X_MHC_MAX_TOKENS` on SM12x,
    small decode batches on SM90, none elsewhere."""
    # Imported here: the specialized_decode package imports this module.
    from ..specialized_decode.ampere import is_ampere

    if is_ampere():
        return AMPERE_MHC_MAX_TOKENS
    if current_platform.is_cuda() and current_platform.is_device_capability(90):
        return SM90_MHC_MAX_TOKENS
    if current_platform.is_cuda() and current_platform.is_device_capability_family(120):
        return SM12X_MHC_MAX_TOKENS
    return 0


def use_ampere_mhc() -> bool:
    """Whether any mHC boundary takes the SM80 CuTe DSL kernels."""
    return ampere_mhc_max_tokens() > 0


def supports_ampere_mhc_overlap(vllm_config: VllmConfig) -> bool:
    """Whether FULL graphs on SM80, SM90 and SM12x compute the mHC coefficients on
    a side stream: only for a hidden size the SM80 kernels take (otherwise
    the TileLang kernels run in order), and not with micro-batching, which
    the single ticket workspace rules out."""
    if not use_ampere_mhc() or vllm_config.parallel_config.use_ubatching:
        return False
    from ..specialized_decode.ampere.mhc.common import HC
    from ..specialized_decode.ampere.mhc.ops import supports

    return supports(1, vllm_config.model_config.hf_text_config.hidden_size, HC)


def prepare_ampere_mhc(hidden_size: int) -> None:
    """Allocate the SM80 mHC kernels' persistent buffers on the current
    device and compile them, before any capture."""
    from ..specialized_decode.ampere.mhc.common import HC, MAX_ROWS
    from ..specialized_decode.ampere.mhc.ops import prepare, supports

    assert AMPERE_MHC_MAX_TOKENS <= MAX_ROWS
    assert SM12X_MHC_MAX_TOKENS <= MAX_ROWS
    if supports(1, hidden_size, HC):
        prepare(torch.accelerator.current_device_index(), hidden_size)


def supports_sm120_mhc_post_cute(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
) -> bool:
    """Whether standalone `mhc_post` should take SM120 CuTe DSL
    `PostOnlyV2Prefetch` (opt-in via `VLLM_DSV41_MHC_POST_CUTE=1`) instead of
    TileLang `mhc_post_tilelang`."""
    if (
        not envs.VLLM_DSV41_MHC_POST_CUTE
        or not current_platform.is_cuda()
        or not current_platform.is_device_capability_family(120)
        or torch.compiler.is_compiling()
    ):
        return False
    if (
        not residual.is_cuda
        or not x.is_cuda
        or residual.ndim != 3
        or x.ndim != 2
        or residual.dtype != torch.bfloat16
        or x.dtype != torch.bfloat16
        or post_layer_mix.dtype != torch.float32
        or comb_res_mix.dtype != torch.float32
    ):
        return False
    rows = residual.shape[0]
    return (
        rows > 0
        and residual.shape[1] == 4
        and rows == x.shape[0]
        and residual.shape[2] == x.shape[1]
        and residual.shape[2] % 512 == 0
        and post_layer_mix.shape in ((rows, 4), (rows, 4, 1))
        and comb_res_mix.shape == (rows, 4, 4)
    )


_RDMA_PF_MOD = "vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma"


def claim_pending_wave_combine_for_mhc(
    x: torch.Tensor, *, max_extras: int = 2
) -> tuple[tuple[torch.Tensor, ...], tuple[Any, ...]] | None:
    """Claim a pending whole-tensor RDMA wave/shared-expert combine for fused
    consumption by an SM120 CuTe DSL mHC kernel (`VLLM_DSV41_FUSE_WAVE_COMBINE_MHC`)."""
    if not envs.VLLM_DSV41_FUSE_WAVE_COMBINE_MHC:
        return None
    _rdma_pf = sys.modules.get(_RDMA_PF_MOD)
    if _rdma_pf is None:
        from vllm.model_executor.layers.fused_moe.prepare_finalize import (
            flashinfer_rdma as _rdma_pf,
        )

    claim_fn = getattr(_rdma_pf, "claim_pending_wave_combine", None)
    if claim_fn is None:
        return None
    return claim_fn(x, max_extras=max_extras)


def claim_pending_split_wave_combine_for_mhc(
    x: torch.Tensor, *, max_extras: int = 2
) -> tuple[tuple[torch.Tensor, ...], Any, tuple[Any, ...]] | None:
    """Claim a pending split-overlap (`ready_rows > 0`) whole-tensor extra add
    for fused SM120 prefill mHC execution (`VLLM_DSV41_FUSE_AGRS_SHARED_MHC`)."""
    if not envs.VLLM_DSV41_FUSE_WAVE_COMBINE_MHC:
        return None
    _rdma_pf = sys.modules.get(_RDMA_PF_MOD)
    if _rdma_pf is None:
        from vllm.model_executor.layers.fused_moe.prepare_finalize import (
            flashinfer_rdma as _rdma_pf,
        )

    claim_fn = getattr(_rdma_pf, "claim_pending_split_wave_combine", None)
    if claim_fn is None:
        return None
    return claim_fn(x, max_extras=max_extras)


def claim_or_flush_pending_wave_combine_for_mhc(
    x: torch.Tensor, *, allow_fuse: bool, max_extras: int = 2
) -> tuple[tuple[torch.Tensor, ...], tuple[Any, ...]]:
    """Claim a pending wave combine for fused mHC execution when `allow_fuse`
    is True, otherwise flush any pending combine normally."""
    if allow_fuse:
        claimed = claim_pending_wave_combine_for_mhc(x, max_extras=max_extras)
        if claimed is not None:
            return claimed
    flush_pending_chunk_combine()
    return (), ()


def _can_fuse_wave_combine_into_ampere_mhc(
    x: torch.Tensor | MoEOutput,
    residual: torch.Tensor,
    norm_weight: torch.Tensor | None,
    stream: torch.cuda.Stream | None,
    reduce_results: bool,
    defer_coefficients_out: (
        list[Callable[[torch.cuda.Event | None], None]] | None
    ) = None,
) -> bool:
    """Whether `mhc_shifted_post_pre` will route `x` into SM120 `mhc_post_pre`
    with `use_post_first=True` so a pending wave/shared-expert combine can be
    fused directly into `PostCollapseV2PrefetchExtras` / `PostPrenormFusedMmaExtras`."""
    if (
        not envs.VLLM_DSV41_FUSE_WAVE_COMBINE_MHC
        or not isinstance(x, torch.Tensor)
        or reduce_results
        or _all_reduce_mhc is not None
        or _ampere_all_reduce is not None
        or not current_platform.is_cuda()
        or not current_platform.is_device_capability_family(120)
        or not _ampere_mhc(residual, norm_weight)
        or residual.ndim != 3
        or residual.shape[1] != 4
        or residual.shape[2] % 512 != 0
        or residual.dtype != torch.bfloat16
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
    ):
        return False
    rows = residual.shape[0]
    if rows <= 0 or x.shape != (rows, residual.shape[2]):
        return False
    return stream is None or (
        envs.VLLM_DSV41_MHC_ASYNC_POST_FIRST
        and (
            defer_coefficients_out is not None
            or rows >= envs.VLLM_DSV41_MHC_ASYNC_POST_FIRST_MIN_ROWS
        )
    )


def mhc_post_cute(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    *,
    write_aux: bool = False,
    residual_out: torch.Tensor | None = None,
    x_extras: tuple[torch.Tensor, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run SM120 CuTe DSL `PostOnlyV2Prefetch` for standalone `mhc_post`."""
    from ..specialized_decode.ampere.mhc.ops import mhc_post_only

    extra_kw: dict[str, tuple[torch.Tensor, ...]] = (
        {"x_extras": x_extras} if x_extras else {}
    )
    return mhc_post_only(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        write_aux=write_aux,
        residual_out=residual_out,
        **extra_kw,
    )


def supports_sm120_mhc_post_collapse_norm_final(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    pre_mix: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
) -> bool:
    """Whether final-layer `mhc_post + hc_collapse + RMSNorm` should run in a
    single SM120 CuTe DSL `PostCollapseV2Prefetch(write_residual=False)` kernel
    (opt-in via `VLLM_DSV41_FUSED_FINAL_MHC_NORM=1`)."""
    if (
        not envs.VLLM_DSV41_FUSED_FINAL_MHC_NORM
        or not current_platform.is_cuda()
        or not current_platform.is_device_capability_family(120)
        or torch.compiler.is_compiling()
    ):
        return False
    if (
        pre_mix is None
        or norm_weight is None
        or not residual.is_cuda
        or not x.is_cuda
        or not norm_weight.is_cuda
        or residual.ndim != 3
        or x.ndim != 2
        or norm_weight.ndim != 1
        or residual.dtype != torch.bfloat16
        or x.dtype != torch.bfloat16
        or norm_weight.dtype != torch.bfloat16
        or post_layer_mix.dtype != torch.float32
        or comb_res_mix.dtype != torch.float32
        or pre_mix.dtype != torch.float32
    ):
        return False
    rows = residual.shape[0]
    hidden = residual.shape[2]
    return (
        rows > 0
        and residual.shape[1] == 4
        and rows == x.shape[0]
        and hidden == x.shape[1]
        and hidden == norm_weight.shape[0]
        and hidden % 512 == 0
        and post_layer_mix.shape in ((rows, 4), (rows, 4, 1))
        and comb_res_mix.shape == (rows, 4, 4)
        and pre_mix.shape in ((rows, 4), (rows, 4, 1))
    )


def mhc_post_collapse_norm_final_cute(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    *,
    write_aux: bool = False,
    x_extras: tuple[torch.Tensor, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run SM120 CuTe DSL fused final `mhc_post + hc_collapse + RMSNorm`
    without writing the dead `[rows, 4, hidden]` residual stream tensor."""
    from ..specialized_decode.ampere.mhc.ops import mhc_post_collapse_norm_final

    extra_kw: dict[str, tuple[torch.Tensor, ...]] = (
        {"x_extras": x_extras} if x_extras else {}
    )
    return mhc_post_collapse_norm_final(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        pre_mix,
        norm_weight,
        norm_eps,
        write_aux=write_aux,
        **extra_kw,
    )


def _ampere_mhc(residual: torch.Tensor, norm_weight: torch.Tensor | None) -> bool:
    """Whether a boundary over `residual` takes the SM80 CuTe DSL kernels."""
    if norm_weight is None or not 0 < residual.shape[0] <= ampere_mhc_max_tokens():
        return False
    from ..specialized_decode.ampere.mhc.ops import supports

    return supports(residual.shape[0], residual.shape[-1], residual.shape[1])


def ampere_projection_splits() -> tuple[int, ...]:
    """The split counts of the SM80 prefill projection (`_mhc_pre_split`),
    for the stock epilogue's warmup: none off SM80."""
    from ..specialized_decode.ampere import is_ampere

    if not is_ampere():
        return ()
    from ..specialized_decode.ampere.mhc_projection import SPLITS

    return (SPLITS,)


# Minimum token count where SM12x fused CuTe DSL `PostCollapse` + DeepGEMM +
# `StatsFinish` beats TileLang on RTX PRO 6000 (measured: TileLang leads at
# M=512; fused CuTe DSL wins -4%..-12% at M=1024..2048 and -35% at M=4096 when
# chunked to stay L2-resident). 1408 rows (11x128) launches 176 CTAs (1 full
# wave on 188 SMs vs 128 CTAs at 1024 or 2-wave spill at 1536), stays within
# L2, and evenly divides 2816-row MoE pipeline chunks.
SM12X_PREFILL_MHC_MIN_TOKENS = 1024
SM12X_PREFILL_MHC_CHUNK_THRESHOLD = 2048
SM12X_PREFILL_MHC_CHUNK_ROWS = 1408
SM12X_PREFILL_MHC_POST_V2_CHUNK_THRESHOLD = 1536
SM12X_PREFILL_MHC_POST_V2_CHUNK_ROWS = 1024


def _balanced_fused_mhc_chunk(
    seg_rows: int,
    *,
    default_chunk: int = SM12X_PREFILL_MHC_POST_V2_CHUNK_ROWS,
    max_chunk: int = SM12X_PREFILL_MHC_POST_V2_CHUNK_THRESHOLD,
) -> int:
    """Pick a 128-row-aligned balanced chunk size up to `max_chunk` (1536) for
    `PostPrenormFusedMma` + `CollapseNormStatsFinish`
    (`VLLM_DSV41_PREFILL_MHC_BALANCED_CHUNK`).

    Unlike `PostCollapse + DeepGEMM` (where `residual_out` = 40 KiB/row must
    stay in L2 between kernels), `PostPrenormFusedMma` never re-reads
    `residual_out` and only passes `collapsed_scratch` (10 KiB/row -> 15 MiB at
    M=1536, 11.7% of SM120's 128 MiB L2). Balancing chunks cuts M=3072 from
    3x1024 (6 kernels) to 2x1536 (4 kernels) and M=4096 from 4x1024 to 3 chunks
    while keeping M=2048 at balanced 2x1024.
    """
    if seg_rows <= default_chunk or max_chunk <= default_chunk:
        return default_chunk
    n_chunks = (seg_rows + max_chunk - 1) // max_chunk
    raw = (seg_rows + n_chunks - 1) // n_chunks
    aligned = ((raw + 127) // 128) * 128
    return min(max_chunk, max(128, aligned))


def _sm12x_prefill_mhc(
    residual: torch.Tensor, norm_weight: torch.Tensor | None
) -> bool:
    """Whether a large (>= `SM12X_PREFILL_MHC_MIN_TOKENS`) SM12x boundary runs
    the fused CuTe DSL `PostCollapse` + DeepGEMM split-K projection +
    `StatsFinish` path instead of separate TileLang post + TileLang
    collapse/norm."""
    if (
        norm_weight is None
        or residual.shape[0] < SM12X_PREFILL_MHC_MIN_TOKENS
        or not current_platform.is_cuda()
        or not current_platform.is_device_capability_family(120)
        or not is_deep_gemm_supported()
    ):
        return False
    from ..specialized_decode.ampere.mhc.ops import supports_post_collapse

    return supports_post_collapse(residual.shape[-1], residual.shape[1])


def _sm12x_prefill_shifted_post_pre_chunk(
    x_c: torch.Tensor,
    residual_c: torch.Tensor,
    post_c: torch.Tensor,
    comb_c: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_c: torch.Tensor | None,
    norm_w: torch.Tensor,
    norm_eps: float,
    capture_aux: bool,
    *,
    residual_out: torch.Tensor | None = None,
    post_out: torch.Tensor | None = None,
    comb_out: torch.Tensor | None = None,
    layer_out: torch.Tensor | None = None,
    pre_out: torch.Tensor | None = None,
    aux_out: torch.Tensor | None = None,
    mixes_buf: torch.Tensor | None = None,
    sqrsum_buf: torch.Tensor | None = None,
    skip_next_mix: bool = False,
    mxfp8_mode: int = 0,
    mxfp8_out: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]]
    | None = None,
    mxfp8_codes_out: torch.Tensor | None = None,
    mxfp8_scales_compact_out: torch.Tensor | None = None,
    mxfp8_scales_swizzled_out: torch.Tensor | None = None,
    mxfp8_pad_rows: int = 0,
    x_extras: tuple[torch.Tensor, ...] = (),
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    # VLLM_PREFILL_QUANT_FUSION
    from vllm.model_executor.kernels.mhc.warmup import compute_mhc_pre_num_splits
    from vllm.utils.deep_gemm import tf32_hc_prenorm_gemm

    from ..specialized_decode.ampere.mhc.common import HC, MMA_SLICE, VEC
    from ..specialized_decode.ampere.mhc.kernels import (
        TAIL_P2_MAX_ROWS,
        _fused_max_rows,
        _mhc_post_v2_prefetch_enabled,
        _mhc_post_v2_prefetch_full_m_enabled,
        _dbo_enabled,
        _prefill_mhc_prenorm_mode,
    )
    from ..specialized_decode.ampere.mhc.ops import mhc_post_collapse, mhc_stats_finish
    from ..specialized_decode.ampere.mhc.prefill_ops import (
        mhc_post_pre_fused,
        mhc_prenorm_mma_pdl,
    )

    num_tokens, hc_mult, hidden_size = residual_c.shape
    input_size = hc_mult * hidden_size
    mix_size = hc_mult * (hc_mult + 2)
    prenorm_mode = "off" if _dbo_enabled() else _prefill_mhc_prenorm_mode()
    x_extras_kw: dict[str, tuple[torch.Tensor, ...]] = (
        {"x_extras": x_extras} if x_extras else {}
    )
    if (
        not skip_next_mix
        and prenorm_mode in ("fused", "fused_hilo")
        and 0 < num_tokens <= _fused_max_rows()
        and hc_mult == HC
        and hidden_size % (2 * VEC * 32) == 0
    ):
        fused_res = mhc_post_pre_fused(
            x_c,
            residual_c,
            post_c,
            comb_c,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            pre_c,
            norm_w,
            norm_eps,
            capture_aux,
            bf16_1x=(prenorm_mode == "fused"),
            residual_out=residual_out,
            post_out=post_out,
            comb_out=comb_out,
            layer_out=layer_out,
            pre_out=pre_out,
            aux_out=aux_out,
            mxfp8_mode=mxfp8_mode,
            mxfp8_out=mxfp8_out,
            mxfp8_codes_out=mxfp8_codes_out,
            mxfp8_scales_compact_out=mxfp8_scales_compact_out,
            mxfp8_scales_swizzled_out=mxfp8_scales_swizzled_out,
            mxfp8_pad_rows=mxfp8_pad_rows,
            **x_extras_kw,
        )
        if fused_res is not None:
            return fused_res

    safe_residual_out = residual_out
    needs_alias_copy = (
        residual_out is not None
        and residual_out.data_ptr() == residual_c.data_ptr()
        and not (
            _mhc_post_v2_prefetch_enabled()
            or _mhc_post_v2_prefetch_full_m_enabled()
            or bool(x_extras)
        )
    )
    if needs_alias_copy:
        safe_residual_out = None
    residual_cur, layer_input, aux = mhc_post_collapse(
        x_c,
        residual_c,
        post_c,
        comb_c,
        pre_c,
        norm_w,
        norm_eps,
        write_aux=capture_aux,
        vecs_per_thread=2,
        residual_out=safe_residual_out,
        layer_input=layer_out,
        aux=aux_out,
        mxfp8_mode=mxfp8_mode,
        mxfp8_out=mxfp8_out,
        mxfp8_codes_out=mxfp8_codes_out,
        mxfp8_scales_compact_out=mxfp8_scales_compact_out,
        mxfp8_scales_swizzled_out=mxfp8_scales_swizzled_out,
        mxfp8_pad_rows=mxfp8_pad_rows,
        **x_extras_kw,
    )
    if needs_alias_copy:
        assert residual_out is not None
        residual_out.copy_(residual_cur)
        residual_cur = residual_out
    if skip_next_mix:
        empty_post = residual_c.new_empty((0, hc_mult, 1), dtype=torch.float32)
        empty_comb = residual_c.new_empty((0, hc_mult, hc_mult), dtype=torch.float32)
        empty_pre = residual_c.new_empty((0, hc_mult), dtype=torch.float32)
        return residual_cur, empty_post, empty_comb, layer_input, empty_pre, aux
    if (
        prenorm_mode == "tail_p2"
        and hc_mult == HC
        and hidden_size % MMA_SLICE == 0
        and 0 < num_tokens <= TAIL_P2_MAX_ROWS
    ):
        pdl_res = mhc_prenorm_mma_pdl(
            residual_cur,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            post=post_out,
            comb=comb_out,
            pre=pre_out,
        )
        if pdl_res is not None:
            post, comb, next_pre = pdl_res
            return residual_cur, post.unsqueeze(-1), comb, layer_input, next_pre, aux
    n_splits = compute_mhc_pre_num_splits(input_size, num_tokens)
    mixes = (
        mixes_buf
        if mixes_buf is not None and mixes_buf.shape == (n_splits, num_tokens, mix_size)
        else torch.empty(
            (n_splits, num_tokens, mix_size),
            dtype=torch.float32,
            device=residual_c.device,
        )
    )
    sqrsum = (
        sqrsum_buf
        if sqrsum_buf is not None and sqrsum_buf.shape == (n_splits, num_tokens)
        else torch.empty(
            (n_splits, num_tokens),
            dtype=torch.float32,
            device=residual_c.device,
        )
    )
    tf32_hc_prenorm_gemm(
        residual_cur.view(num_tokens, input_size), fn, mixes, sqrsum, n_splits
    )
    post, comb, next_pre = mhc_stats_finish(
        mixes,
        sqrsum,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        rms_numel=input_size,
        post=post_out,
        comb=comb_out,
        pre=pre_out,
    )
    return residual_cur, post.unsqueeze(-1), comb, layer_input, next_pre, aux


def _sm12x_prefill_shifted_post_pre(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor | None,
    norm_weight: torch.Tensor,
    norm_eps: float,
    capture_aux: bool = False,
    defer_tail_out: list[tuple[int, Callable[[], None]]] | None = None,
    skip_next_mix: bool = False,
    inplace_residual: bool = False,
    mxfp8_mode: int = 0,
    mxfp8_out: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]]
    | None = None,
    mxfp8_tail_out: (
        list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]] | None
    ) = None,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """SM12x prefill shifted post/pre: fuse post-mix, collapse, aux mean, and
    RMSNorm into CuTe DSL `PostCollapse` (`vecs_per_thread=2`), then run
    DeepGEMM's split-K projection and CuTe DSL `StatsFinish`. Above
    `chunk_threshold`, processes `chunk` slices directly into contiguous output
    slices (zero DtoD copies) so `residual_cur` stays L2-resident between
    `PostCollapse` and DeepGEMM, and overlaps leading chunks with any deferred
    final-chunk RDMA combine."""
    from vllm.model_executor.kernels.mhc.warmup import compute_mhc_pre_num_splits

    from ..specialized_decode.ampere.mhc.common import (
        HC,
        QUANT_HUMMING_COMPACT,
        QUANT_NONE,
        VEC,
        _mxfp8_scale_bytes,
    )
    from ..specialized_decode.ampere.mhc.kernels import (
        _dbo_enabled,
        _fused_max_rows,
        _prefill_mhc_prenorm_mode,
    )
    from ..specialized_decode.ampere.mhc.prefill_ops import mhc_post_pre_fused_range

    post_v2_prefetch = envs.VLLM_DSV41_MHC_POST_V2_PREFETCH
    prenorm_mode = "off" if _dbo_enabled() else _prefill_mhc_prenorm_mode()
    fused_max = _fused_max_rows()
    if post_v2_prefetch or prenorm_mode != "off":
        # Respect KB VETO against chunk >= 1408 for legacy PostCollapse+DeepGEMM
        # (chunk = 1024, threshold = 1536). Fused `PostPrenormFusedMma` never
        # re-reads `residual_out` from L2, so an explicit
        # `VLLM_DSV41_PREFILL_MHC_FUSED_MAX_ROWS` (up to 2048) raises only the
        # fused single-chunk threshold.
        chunk_threshold = (
            max(SM12X_PREFILL_MHC_POST_V2_CHUNK_THRESHOLD, fused_max)
            if prenorm_mode in ("fused", "fused_hilo")
            else SM12X_PREFILL_MHC_POST_V2_CHUNK_THRESHOLD
        )
        chunk = SM12X_PREFILL_MHC_POST_V2_CHUNK_ROWS
    else:
        chunk_threshold = SM12X_PREFILL_MHC_CHUNK_THRESHOLD
        chunk = SM12X_PREFILL_MHC_CHUNK_ROWS

    num_tokens, hc_mult, hidden_size = residual.shape
    x_extras: tuple[torch.Tensor, ...] = ()
    x_extras_keepalive: tuple[Any, ...] = ()
    pending: Any = None
    if (
        envs.VLLM_DSV41_FUSE_WAVE_COMBINE_MHC
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
        and num_tokens > 0
        and hc_mult == HC
        and hidden_size % (2 * VEC * 32) == 0
        and residual.dtype == torch.bfloat16
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
    ):
        claimed = claim_pending_wave_combine_for_mhc(x, max_extras=2)
        if claimed is not None:
            x_extras, x_extras_keepalive = claimed
        else:
            split_claimed = claim_pending_split_wave_combine_for_mhc(x, max_extras=2)
            if split_claimed is not None:
                x_extras, pending, x_extras_keepalive = split_claimed
    if pending is None and not x_extras:
        pending = pop_pending_chunk_combine(x)
    can_defer_split = (
        defer_tail_out is not None
        and pending is not None
        and x.is_contiguous()
        and 0 < pending.ready_rows < num_tokens
    )
    if pending is not None and (
        not x.is_contiguous() or (num_tokens <= chunk_threshold and not can_defer_split)
    ):
        wait_pending_chunk_combine(pending)
        pending = None

    x_c = x.contiguous()
    can_inplace = (
        prenorm_mode in ("fused", "fused_hilo")
        and not skip_next_mix
        and hc_mult == HC
        and hidden_size % (2 * VEC * 32) == 0
        and (not residual.is_cuda or not torch.cuda.is_current_stream_capturing())
        and not in_piecewise_cudagraph()
    )
    use_inplace_residual = (
        inplace_residual
        and (post_v2_prefetch or can_inplace)
        and envs.VLLM_DSV41_MHC_INPLACE_RESIDUAL
        and residual.is_contiguous()
        and not torch.compiler.is_compiling()
    )
    residual_c = residual if use_inplace_residual else residual.contiguous()
    post_c = post_layer_mix.reshape(num_tokens, hc_mult).contiguous()
    comb_c = comb_res_mix.contiguous()
    pre_c = pre_mix.contiguous() if pre_mix is not None else None
    norm_w = norm_weight.contiguous()

    emit_mxfp8 = (
        mxfp8_mode != QUANT_NONE
        and mxfp8_out is not None
        and hidden_size % 128 == 0
        and (num_tokens <= chunk_threshold or (chunk % 128) == 0)
        and envs.VLLM_PREFILL_QUANT_FUSION
        and envs.VLLM_DSV41_PREFILL_MHC_MXFP8
    )
    if num_tokens <= chunk_threshold and not can_defer_split:
        extra_kw: dict[str, tuple[torch.Tensor, ...]] = (
            {"x_extras": x_extras} if x_extras else {}
        )
        res = _sm12x_prefill_shifted_post_pre_chunk(
            x_c,
            residual_c,
            post_c,
            comb_c,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            pre_c,
            norm_w,
            norm_eps,
            capture_aux,
            residual_out=residual_c if use_inplace_residual else None,
            skip_next_mix=skip_next_mix,
            mxfp8_mode=mxfp8_mode if emit_mxfp8 else 0,
            mxfp8_out=mxfp8_out if emit_mxfp8 else None,
            **extra_kw,
        )
        del x_extras_keepalive
        return res

    residual_out = residual_c if use_inplace_residual else torch.empty_like(residual_c)
    layer_out = torch.empty(
        (num_tokens, hidden_size), dtype=residual_c.dtype, device=residual.device
    )
    aux_out = (
        torch.empty(
            (num_tokens, hidden_size), dtype=residual_c.dtype, device=residual.device
        )
        if capture_aux
        else residual_c.new_empty(0, hidden_size)
    )
    if skip_next_mix:
        post_out = residual_c.new_empty((0, hc_mult, 1), dtype=torch.float32)
        comb_out = residual_c.new_empty((0, hc_mult, hc_mult), dtype=torch.float32)
        pre_out = residual_c.new_empty((0, hc_mult), dtype=torch.float32)
        mixes_buf = None
        sqrsum_buf = None
    else:
        post_out = torch.empty(
            (num_tokens, hc_mult, 1), dtype=torch.float32, device=residual.device
        )
        comb_out = torch.empty(
            (num_tokens, hc_mult, hc_mult), dtype=torch.float32, device=residual.device
        )
        pre_out = torch.empty(
            (num_tokens, hc_mult), dtype=torch.float32, device=residual.device
        )
        input_size = hc_mult * hidden_size
        mix_size = hc_mult * (hc_mult + 2)
        if prenorm_mode in ("fused", "fused_hilo"):
            mixes_buf = None
            sqrsum_buf = None
        else:
            full_chunk_splits = compute_mhc_pre_num_splits(input_size, chunk)
            mixes_buf = torch.empty(
                (full_chunk_splits, chunk, mix_size),
                dtype=torch.float32,
                device=residual.device,
            )
            sqrsum_buf = torch.empty(
                (full_chunk_splits, chunk),
                dtype=torch.float32,
                device=residual.device,
            )

    def _alloc_mxfp8_segment(
        seg_rows: int,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
        int,
    ]:
        use_pad = (
            seg_rows >= 4096
            and (seg_rows % 16) != 0
            and residual.is_cuda
            and not torch.cuda.is_current_stream_capturing()
        )
        m_pad = seg_rows
        if use_pad:
            from vllm.model_executor.kernels.linear.mxfp8.b12x import (
                _m16_zeropad_enabled,
            )

            if _m16_zeropad_enabled():
                m_pad = (seg_rows + 15) & ~15
        codes_buf = torch.empty(
            (m_pad, hidden_size), dtype=torch.float8_e4m3fn, device=residual.device
        )
        codes_view = codes_buf[:seg_rows]
        if m_pad > seg_rows:
            from vllm.model_executor.kernels.linear.mxfp8.b12x import (
                _attach_m16_padded_2d,
            )

            _attach_m16_padded_2d(codes_view, codes_buf, scales_clean=True)
        scales_compact = (
            torch.empty(
                (seg_rows, hidden_size // 32), dtype=torch.uint8, device=residual.device
            )
            if mxfp8_mode == QUANT_HUMMING_COMPACT
            else None
        )
        scales_swiz = torch.empty(
            (_mxfp8_scale_bytes(seg_rows, hidden_size),),
            dtype=torch.uint8,
            device=residual.device,
        )
        return codes_buf, codes_view, scales_compact, scales_swiz, m_pad

    k_tiles = (hidden_size // 32 + 3) // 4
    swiz_tile_bytes = k_tiles * 512

    def _run_range(
        r_start: int,
        r_end: int,
        seg_base: int = 0,
        seg_codes_buf: torch.Tensor | None = None,
        seg_compact: torch.Tensor | None = None,
        seg_swiz: torch.Tensor | None = None,
        seg_rows: int = 0,
        seg_m_pad: int = 0,
    ) -> None:
        if skip_next_mix:
            if r_start >= r_end:
                return
            slice_kw: dict[str, tuple[torch.Tensor, ...]] = (
                {"x_extras": tuple(t[r_start:r_end] for t in x_extras)}
                if x_extras
                else {}
            )
            _sm12x_prefill_shifted_post_pre_chunk(
                x_c[r_start:r_end],
                residual_c[r_start:r_end],
                post_c[r_start:r_end],
                comb_c[r_start:r_end],
                fn,
                hc_scale,
                hc_base,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
                pre_c[r_start:r_end] if pre_c is not None else None,
                norm_w,
                norm_eps,
                capture_aux,
                residual_out=residual_out[r_start:r_end],
                layer_out=layer_out[r_start:r_end],
                aux_out=aux_out[r_start:r_end] if capture_aux else None,
                skip_next_mix=True,
                **slice_kw,
            )
            return
        fused_range_kw: dict[str, tuple[torch.Tensor, ...]] = (
            {"x_extras": x_extras} if x_extras else {}
        )
        fused_chunk = (
            _balanced_fused_mhc_chunk(
                r_end - r_start, default_chunk=chunk, max_chunk=fused_max
            )
            if envs.VLLM_DSV41_PREFILL_MHC_BALANCED_CHUNK
            else min(chunk, fused_max)
        )
        if (
            prenorm_mode in ("fused", "fused_hilo")
            and hc_mult == HC
            and hidden_size % (2 * VEC * 32) == 0
            and mhc_post_pre_fused_range(
                x_c,
                residual_c,
                post_c,
                comb_c,
                fn,
                hc_scale,
                hc_base,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
                pre_c,
                norm_w,
                norm_eps,
                capture_aux,
                r_start=r_start,
                r_end=r_end,
                chunk=fused_chunk,
                bf16_1x=(prenorm_mode == "fused"),
                residual_out=residual_out,
                post_out=post_out,
                comb_out=comb_out,
                layer_out=layer_out,
                pre_out=pre_out,
                aux_out=aux_out if capture_aux else None,
                mxfp8_mode=mxfp8_mode,
                seg_base=seg_base,
                seg_codes_buf=seg_codes_buf,
                seg_compact=seg_compact,
                seg_swiz=seg_swiz,
                seg_rows=seg_rows,
                seg_m_pad=seg_m_pad,
                **fused_range_kw,
            )
        ):
            return
        for start in range(r_start, r_end, chunk):
            end = min(start + chunk, r_end)
            chunk_rows = end - start
            use_scratch = chunk_rows == chunk
            c_mxfp8_mode = 0
            c_codes_out = None
            c_compact_out = None
            c_swiz_out = None
            c_pad_rows = 0
            if seg_codes_buf is not None and seg_swiz is not None:
                rel_start = start - seg_base
                rel_end = end - seg_base
                assert rel_start % 128 == 0
                c_mxfp8_mode = mxfp8_mode
                is_seg_tail = rel_end == seg_rows
                c_pad_rows = (
                    (seg_m_pad - rel_start)
                    if is_seg_tail and seg_m_pad > seg_rows
                    else chunk_rows
                )
                c_codes_out = seg_codes_buf[rel_start : rel_start + c_pad_rows]
                c_compact_out = (
                    seg_compact[rel_start:rel_end] if seg_compact is not None else None
                )
                tile_start = rel_start // 128
                tile_end = (rel_end + 127) // 128
                c_swiz_out = seg_swiz[
                    tile_start * swiz_tile_bytes : tile_end * swiz_tile_bytes
                ]
            chunk_extra_kw: dict[str, tuple[torch.Tensor, ...]] = (
                {"x_extras": tuple(t[start:end] for t in x_extras)} if x_extras else {}
            )
            _sm12x_prefill_shifted_post_pre_chunk(
                x_c[start:end],
                residual_c[start:end],
                post_c[start:end],
                comb_c[start:end],
                fn,
                hc_scale,
                hc_base,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
                pre_c[start:end] if pre_c is not None else None,
                norm_w,
                norm_eps,
                capture_aux,
                residual_out=residual_out[start:end],
                post_out=post_out[start:end].squeeze(-1),
                comb_out=comb_out[start:end],
                layer_out=layer_out[start:end],
                pre_out=pre_out[start:end],
                aux_out=aux_out[start:end] if capture_aux else None,
                mixes_buf=mixes_buf if use_scratch else None,
                sqrsum_buf=sqrsum_buf if use_scratch else None,
                mxfp8_mode=c_mxfp8_mode,
                mxfp8_codes_out=c_codes_out,
                mxfp8_scales_compact_out=c_compact_out,
                mxfp8_scales_swizzled_out=c_swiz_out,
                mxfp8_pad_rows=c_pad_rows,
                **chunk_extra_kw,
            )

    if (
        defer_tail_out is not None
        and pending is not None
        and 0 < pending.ready_rows < num_tokens
    ):
        ready_rows = pending.ready_rows
        head_seg: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, int]
            | None
        ) = None
        if emit_mxfp8 and not skip_next_mix:
            head_seg = _alloc_mxfp8_segment(ready_rows)
        try:
            if head_seg is not None:
                _run_range(
                    0,
                    ready_rows,
                    seg_base=0,
                    seg_codes_buf=head_seg[0],
                    seg_compact=head_seg[2],
                    seg_swiz=head_seg[3],
                    seg_rows=ready_rows,
                    seg_m_pad=head_seg[4],
                )
                assert mxfp8_out is not None
                mxfp8_out.append((head_seg[1], head_seg[2], head_seg[3]))
            else:
                _run_range(0, ready_rows)
        except Exception:
            wait_pending_chunk_combine(pending)
            raise
        _tail_state: list[Any] = [pending, _run_range, x_extras_keepalive]

        def _finish_tail() -> None:
            if not _tail_state:
                return
            pend, run_fn, _extras_ka = _tail_state
            _tail_state.clear()
            wait_pending_chunk_combine(pend)
            tail_rows = num_tokens - ready_rows
            if emit_mxfp8 and not skip_next_mix and mxfp8_tail_out is not None:
                tail_seg = _alloc_mxfp8_segment(tail_rows)
                run_fn(
                    ready_rows,
                    num_tokens,
                    seg_base=ready_rows,
                    seg_codes_buf=tail_seg[0],
                    seg_compact=tail_seg[2],
                    seg_swiz=tail_seg[3],
                    seg_rows=tail_rows,
                    seg_m_pad=tail_seg[4],
                )
                mxfp8_tail_out.append((tail_seg[1], tail_seg[2], tail_seg[3]))
            else:
                run_fn(ready_rows, num_tokens)
            del _extras_ka

        defer_tail_out.append((ready_rows, _finish_tail))
        return residual_out, post_out, comb_out, layer_out, pre_out, aux_out

    full_seg: (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, int] | None
    ) = None
    if emit_mxfp8 and not skip_next_mix:
        full_seg = _alloc_mxfp8_segment(num_tokens)

    pending_waited = pending is None
    try:
        if (
            pending is None
            and prenorm_mode in ("fused", "fused_hilo")
            and not skip_next_mix
        ):
            if full_seg is not None:
                _run_range(
                    0,
                    num_tokens,
                    seg_base=0,
                    seg_codes_buf=full_seg[0],
                    seg_compact=full_seg[2],
                    seg_swiz=full_seg[3],
                    seg_rows=num_tokens,
                    seg_m_pad=full_seg[4],
                )
            else:
                _run_range(0, num_tokens)
        else:
            for start in range(0, num_tokens, chunk):
                end = min(start + chunk, num_tokens)
                if (
                    not pending_waited
                    and pending is not None
                    and end > pending.ready_rows
                ):
                    wait_pending_chunk_combine(pending)
                    pending_waited = True
                if full_seg is not None:
                    _run_range(
                        start,
                        end,
                        seg_base=0,
                        seg_codes_buf=full_seg[0],
                        seg_compact=full_seg[2],
                        seg_swiz=full_seg[3],
                        seg_rows=num_tokens,
                        seg_m_pad=full_seg[4],
                    )
                else:
                    _run_range(start, end)
    finally:
        if not pending_waited and pending is not None:
            wait_pending_chunk_combine(pending)
    if full_seg is not None:
        assert mxfp8_out is not None
        mxfp8_out.append((full_seg[1], full_seg[2], full_seg[3]))
    del x_extras_keepalive
    return residual_out, post_out, comb_out, layer_out, pre_out, aux_out


def _engram_mhc_chunk_rows() -> int:
    rows = envs.VLLM_DSV41_ENGRAM_MHC_CHUNK_ROWS
    return max(128, SM12X_PREFILL_MHC_CHUNK_ROWS if rows is None else rows)


def can_use_engram_fused_mhc(
    residual: torch.Tensor,
    norm_weight: torch.Tensor | None,
    pre_mix: torch.Tensor | None,
) -> bool:
    """Opt13A eligibility check: SM120 large-M prefill boundary with `hc_mult=4`."""
    return (
        pre_mix is not None
        and residual.dtype == torch.bfloat16
        and _sm12x_prefill_mhc(residual, norm_weight)
    )


def mhc_engram_fused_post_pre(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    engram: Any,
    kv_head: torch.Tensor | list[torch.Tensor],
    compute_tail_kv: Callable[[], torch.Tensor] | None,
    token_mask: torch.Tensor | None = None,
    capture_aux: bool = False,
    mxfp8_out: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]]
    | None = None,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """Opt13A: L2-chunked fused Engram boundary (`mhc_post` + `engram_post_wkv`
    + mHC collapse + RMSNorm + DeepGEMM `tf32_hc_prenorm_gemm` + CuTe
    `mhc_stats_finish`).

    Processes `[0 : kv_head.shape[0]]` first and frees `kv_head` before invoking
    `compute_tail_kv()` (13B hybrid b12x tail), giving zero extra copies and
    lower peak VRAM.
    """
    from vllm.model_executor.kernels.mhc.warmup import compute_mhc_pre_num_splits
    from vllm.utils.deep_gemm import tf32_hc_prenorm_gemm

    from vllm.models.deepseek_v41.common.engram import (
        fused_mhc_post_engram_collapse_norm,
    )
    from ..specialized_decode.ampere.mhc.common import (
        MMA_SLICE,
        _mxfp8_scale_bytes,
    )
    from ..specialized_decode.ampere.mhc.kernels import (
        TAIL_P2_MAX_ROWS,
        _mhc_post_v2_prefetch_full_m_enabled,
        _dbo_enabled,
        _prefill_mhc_prenorm_mode,
    )
    from ..specialized_decode.ampere.mhc.ops import mhc_stats_finish
    from ..specialized_decode.ampere.mhc.prefill_ops import mhc_prenorm_mma_pdl

    prenorm_mode = "off" if _dbo_enabled() else _prefill_mhc_prenorm_mode()

    num_tokens, hc_mult, hidden_size = residual.shape
    assert hc_mult == 4
    x_c = x.contiguous()
    # D23-W1: In-place residual update in fused post+Engram+collapse+norm
    # (race-free per row/tile, 0-ULP bit-exact, -457 MB peak VRAM, +30 pp L2 hit).
    use_inplace_residual = (
        _mhc_post_v2_prefetch_full_m_enabled()
        and envs.VLLM_DSV41_MHC_INPLACE_RESIDUAL
        and residual.is_contiguous()
        and not torch.compiler.is_compiling()
        and not torch.cuda.is_current_stream_capturing()
        and not in_piecewise_cudagraph()
    )
    residual_c = residual if use_inplace_residual else residual.contiguous()
    post_c = post_layer_mix.reshape(num_tokens, hc_mult).contiguous()
    comb_c = comb_res_mix.contiguous()
    pre_c = pre_mix.contiguous()
    norm_w = norm_weight.contiguous()
    q_w = engram.q_weight.contiguous()
    k_w = engram.k_weight.contiguous()
    mask_c = token_mask.contiguous() if token_mask is not None else None

    residual_out = residual_c if use_inplace_residual else torch.empty_like(residual_c)
    post_out = torch.empty(
        (num_tokens, hc_mult, 1), dtype=torch.float32, device=residual.device
    )
    comb_out = torch.empty(
        (num_tokens, hc_mult, hc_mult), dtype=torch.float32, device=residual.device
    )
    layer_out = torch.empty(
        (num_tokens, hidden_size), dtype=residual_c.dtype, device=residual.device
    )
    pre_out = torch.empty(
        (num_tokens, hc_mult), dtype=torch.float32, device=residual.device
    )
    aux_out = (
        torch.empty(
            (num_tokens, hidden_size), dtype=residual_c.dtype, device=residual.device
        )
        if capture_aux
        else residual_c.new_empty(0, hidden_size)
    )

    chunk = _engram_mhc_chunk_rows()
    emit_mxfp8 = (
        mxfp8_out is not None
        and hidden_size % 128 == 0
        and num_tokens > 0
        and envs.VLLM_PREFILL_QUANT_FUSION
        and envs.VLLM_DSV41_PREFILL_MHC_MXFP8
    )
    mxfp8_codes_buf: torch.Tensor | None = None
    mxfp8_codes_view: torch.Tensor | None = None
    mxfp8_scales_swiz: torch.Tensor | None = None
    mxfp8_m_pad = num_tokens
    if emit_mxfp8:
        if (
            num_tokens >= 4096
            and (num_tokens % 16) != 0
            and residual.is_cuda
            and not torch.cuda.is_current_stream_capturing()
        ):
            from vllm.model_executor.kernels.linear.mxfp8.b12x import (
                _m16_zeropad_enabled,
            )

            if _m16_zeropad_enabled():
                mxfp8_m_pad = (num_tokens + 15) & ~15
        mxfp8_codes_buf = torch.empty(
            (mxfp8_m_pad, hidden_size),
            dtype=torch.float8_e4m3fn,
            device=residual.device,
        )
        mxfp8_codes_view = mxfp8_codes_buf[:num_tokens]
        if mxfp8_m_pad > num_tokens:
            from vllm.model_executor.kernels.linear.mxfp8.b12x import (
                _attach_m16_padded_2d,
            )

            _attach_m16_padded_2d(mxfp8_codes_view, mxfp8_codes_buf, scales_clean=True)
        mxfp8_scales_swiz = torch.empty(
            (_mxfp8_scale_bytes(num_tokens, hidden_size),),
            dtype=torch.uint8,
            device=residual.device,
        )
    input_size = hc_mult * hidden_size
    mix_size = hc_mult * (hc_mult + 2)
    full_chunk_splits = compute_mhc_pre_num_splits(input_size, chunk)
    mixes_buf = torch.empty(
        (full_chunk_splits, chunk, mix_size),
        dtype=torch.float32,
        device=residual.device,
    )
    sqrsum_buf = torch.empty(
        (full_chunk_splits, chunk),
        dtype=torch.float32,
        device=residual.device,
    )

    def _run_segment(seg_start: int, kv_seg: torch.Tensor) -> None:
        kv_c = kv_seg if kv_seg.is_contiguous() else kv_seg.contiguous()
        seg_len = int(kv_c.shape[0])
        for rel_start in range(0, seg_len, chunk):
            rel_end = min(rel_start + chunk, seg_len)
            start = seg_start + rel_start
            end = seg_start + rel_end
            chunk_rows = end - start
            fused_mhc_post_engram_collapse_norm(
                x_c[start:end],
                residual_c[start:end],
                post_c[start:end],
                comb_c[start:end],
                pre_c[start:end],
                kv_c[rel_start:rel_end],
                q_w,
                k_w,
                norm_w,
                mask_c[start:end] if mask_c is not None else None,
                residual_out[start:end],
                layer_out[start:end],
                engram_eps=engram.eps,
                clamp_value=engram.clamp_value,
                norm_eps=norm_eps,
                aux_out=aux_out[start:end] if capture_aux else None,
                mxfp8_codes_out=mxfp8_codes_buf,
                mxfp8_scales_out=mxfp8_scales_swiz,
                mxfp8_row_offset=start,
                mxfp8_total_rows=num_tokens,
                mxfp8_pad_rows=mxfp8_m_pad if end == num_tokens else 0,
            )
            if (
                prenorm_mode != "off"
                and hidden_size % MMA_SLICE == 0
                and 0 < chunk_rows <= TAIL_P2_MAX_ROWS
            ):
                pdl_res = mhc_prenorm_mma_pdl(
                    residual_out[start:end],
                    fn,
                    hc_scale,
                    hc_base,
                    rms_eps,
                    hc_pre_eps,
                    hc_sinkhorn_eps,
                    hc_post_mult_value,
                    sinkhorn_repeat,
                    post=post_out[start:end].squeeze(-1),
                    comb=comb_out[start:end],
                    pre=pre_out[start:end],
                )
                if pdl_res is not None:
                    continue
            n_splits = compute_mhc_pre_num_splits(input_size, chunk_rows)
            if chunk_rows == chunk and n_splits == full_chunk_splits:
                mixes = mixes_buf
                sqrsum = sqrsum_buf
            else:
                mixes = torch.empty(
                    (n_splits, chunk_rows, mix_size),
                    dtype=torch.float32,
                    device=residual.device,
                )
                sqrsum = torch.empty(
                    (n_splits, chunk_rows),
                    dtype=torch.float32,
                    device=residual.device,
                )
            tf32_hc_prenorm_gemm(
                residual_out[start:end].view(chunk_rows, input_size),
                fn,
                mixes,
                sqrsum,
                n_splits,
            )
            mhc_stats_finish(
                mixes,
                sqrsum,
                hc_scale,
                hc_base,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
                rms_numel=input_size,
                post=post_out[start:end].squeeze(-1),
                comb=comb_out[start:end],
                pre=pre_out[start:end],
            )

    kv_first = kv_head.pop() if isinstance(kv_head, list) else kv_head
    head_rows = int(kv_first.shape[0])
    _run_segment(0, kv_first)
    del kv_first, kv_head
    if head_rows < num_tokens:
        assert compute_tail_kv is not None
        kv_tail = compute_tail_kv()
        assert int(kv_tail.shape[0]) == num_tokens - head_rows
        _run_segment(head_rows, kv_tail)
        del kv_tail
    if emit_mxfp8 and mxfp8_out is not None:
        assert mxfp8_codes_view is not None and mxfp8_scales_swiz is not None
        mxfp8_out.append((mxfp8_codes_view, None, mxfp8_scales_swiz))
    return residual_out, post_out, comb_out, layer_out, pre_out, aux_out


def _split_projection(
    residual: torch.Tensor, width: int, norm_weight: torch.Tensor | None
) -> bool:
    """Whether a boundary over `residual` projects its `width`-wide rows
    on the SM80 split-k kernel: on SM80, above the rows the SM80 boundary
    kernels take."""
    if norm_weight is None or residual.shape[0] <= AMPERE_MHC_MAX_TOKENS:
        return False
    if not ampere_projection_splits():
        return False
    from ..specialized_decode.ampere.mhc_projection import supports

    return supports(width)


def _mhc_pre_split(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor | None,
    x: torch.Tensor | None,
    norm_weight: torch.Tensor,
    norm_eps: float,
    capture_aux: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`mhc_pre_delayed_tilelang` with a norm weight on SM80 prefill: the
    projection on the split-k tensor-core kernel (mhc_projection.py), then
    the stock epilogue. Returns the post-, comb-mix, layer input, next
    pre-mix and the stream mean (empty unless `capture_aux`)."""
    from vllm.model_executor.kernels.mhc.warmup import MHC_PRE_NORM_KERNEL

    from ..specialized_decode.ampere.mhc_projection import mhc_projection

    num_tokens, hc_mult, hidden_size = residual.shape
    if x is None:
        x = residual.view(num_tokens, hc_mult * hidden_size)
    mixes, sqrsum = mhc_projection(x, fn)
    next_pre_mix = torch.empty(
        num_tokens, hc_mult, dtype=torch.float32, device=residual.device
    )
    post = torch.empty_like(next_pre_mix)
    comb = torch.empty(
        num_tokens, hc_mult * hc_mult, dtype=torch.float32, device=residual.device
    )
    layer_input = torch.empty(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=residual.device
    )
    aux = torch.empty(
        num_tokens if capture_aux else 0,
        hidden_size,
        dtype=torch.bfloat16,
        device=residual.device,
    )
    MHC_PRE_NORM_KERNEL(
        mixes,
        sqrsum,
        hc_scale,
        hc_base,
        residual,
        post,
        comb,
        layer_input,
        norm_weight,
        pre_mix if pre_mix is not None else post,
        next_pre_mix,
        aux if capture_aux else layer_input,
        hidden_size=hidden_size,
        rms_eps=rms_eps,
        hc_pre_eps=hc_pre_eps,
        hc_sinkhorn_eps=hc_sinkhorn_eps,
        hc_post_mult_value=hc_post_mult_value,
        sinkhorn_repeat=sinkhorn_repeat,
        norm_eps=norm_eps,
        hc_mult=hc_mult,
        use_pre_mix_in=pre_mix is not None,
        save_pre_mix=True,
        rms_numel=x.shape[1],
        write_aux=capture_aux,
    )
    return (
        post.unsqueeze(-1),
        comb.view(num_tokens, hc_mult, hc_mult),
        layer_input,
        next_pre_mix,
        aux,
    )


def mhc_pre_delayed_ampere(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor | None = None,
    x: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    *,
    stream: torch.cuda.Stream | None = None,
    mxfp8_mode: int = 0,
    mxfp8_out: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]]
    | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`mhc_pre_delayed_tilelang` on SM80: the CuTe DSL kernels, with the
    coefficients on `stream` when given (join it before reading them)."""
    if not _ampere_mhc(residual, norm_weight):
        from ..specialized_decode.ampere.mhc.common import (
            QUANT_NONE,
            _mxfp8_scale_bytes,
        )
        from ..specialized_decode.ampere.mhc.ops import (
            mhc_post_collapse,
            mhc_stats_finish,
        )

        if (
            mxfp8_mode != QUANT_NONE
            and mxfp8_out is not None
            and stream is None
            and pre_mix is None
            and x is not None
            and residual.shape[0] > 0
            and _sm12x_prefill_mhc(residual, norm_weight)
            and residual.shape[-1] % 128 == 0
            and envs.VLLM_PREFILL_QUANT_FUSION
            and envs.VLLM_DSV41_PREFILL_MHC_MXFP8
        ):
            from vllm.model_executor.kernels.mhc.warmup import (
                compute_mhc_pre_num_splits,
            )
            from vllm.utils.deep_gemm import tf32_hc_prenorm_gemm

            assert norm_weight is not None
            num_tokens, hc_mult, hidden_size = residual.shape
            x_c = x.contiguous()
            residual_c = residual.contiguous()
            norm_w = norm_weight.contiguous()
            input_size = int(x_c.shape[1])
            mix_size = hc_mult * (hc_mult + 2)
            m_pad = num_tokens
            if (
                num_tokens >= 4096
                and (num_tokens % 16) != 0
                and residual.is_cuda
                and not torch.cuda.is_current_stream_capturing()
            ):
                from vllm.model_executor.kernels.linear.mxfp8.b12x import (
                    _m16_zeropad_enabled,
                )

                if _m16_zeropad_enabled():
                    m_pad = (num_tokens + 15) & ~15
            codes_buf = torch.empty(
                (m_pad, hidden_size),
                dtype=torch.float8_e4m3fn,
                device=residual.device,
            )
            codes_view = codes_buf[:num_tokens]
            if m_pad > num_tokens:
                from vllm.model_executor.kernels.linear.mxfp8.b12x import (
                    _attach_m16_padded_2d,
                )

                _attach_m16_padded_2d(codes_view, codes_buf, scales_clean=True)
            scales_swiz = torch.empty(
                (_mxfp8_scale_bytes(num_tokens, hidden_size),),
                dtype=torch.uint8,
                device=residual.device,
            )
            _, layer_input, _ = mhc_post_collapse(
                None,
                residual_c,
                None,
                None,
                None,
                norm_w,
                norm_eps,
                vecs_per_thread=2,
                mxfp8_mode=mxfp8_mode,
                mxfp8_codes_out=codes_buf,
                mxfp8_scales_swizzled_out=scales_swiz,
                mxfp8_pad_rows=m_pad,
            )
            mxfp8_out.append((codes_view, None, scales_swiz))
            n_splits = compute_mhc_pre_num_splits(input_size, num_tokens)
            mixes = torch.empty(
                (n_splits, num_tokens, mix_size),
                dtype=torch.float32,
                device=residual.device,
            )
            sqrsum = torch.empty(
                (n_splits, num_tokens),
                dtype=torch.float32,
                device=residual.device,
            )
            tf32_hc_prenorm_gemm(x_c, fn, mixes, sqrsum, n_splits)
            post, comb, next_pre = mhc_stats_finish(
                mixes,
                sqrsum,
                hc_scale,
                hc_base,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
                rms_numel=input_size,
            )
            return post.unsqueeze(-1), comb, layer_input, next_pre
        width = residual.shape[1] * residual.shape[2] if x is None else x.shape[1]
        if _split_projection(residual, width, norm_weight):
            assert norm_weight is not None
            return _mhc_pre_split(
                residual,
                fn,
                hc_scale,
                hc_base,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
                pre_mix,
                x,
                norm_weight,
                norm_eps,
            )[:4]
        return mhc_pre_delayed_tilelang(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            pre_mix=pre_mix,
            x=x,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
        )
    from ..specialized_decode.ampere.mhc.ops import mhc_pre

    assert norm_weight is not None
    return mhc_pre(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        pre_mix,
        x,
        norm_weight,
        norm_eps,
        stream=stream,
        mxfp8_mode=mxfp8_mode,
        mxfp8_out=mxfp8_out,
    )


def supports_mhc_all_reduce(vllm_config: VllmConfig) -> bool:
    """Whether the mHC boundaries fuse the TP all-reduce (`AllReduceMHC`):
    at TP4 on SM100, whose overlap path it serves, and at TP8 on SM90, where
    the boundaries of the SM80 kernels' path take it; both need NVLink
    multicast."""
    parallel = vllm_config.parallel_config
    config = vllm_config.model_config.hf_config
    if current_platform.is_device_capability(90):
        tp_size = 8
    elif current_platform.is_device_capability_family(100):
        tp_size = 4
    else:
        return False
    if (
        parallel.tensor_parallel_size != tp_size
        or parallel.enable_expert_parallel
        or config.hidden_size != 5120
        or config.hc_mult != 4
    ):
        return False
    # The custom all-reduce's MNNVL buffers succeed exactly when NVLink
    # multicast does, which the fused kernel's own mailbox needs too.
    comm = cast("CudaCommunicator", get_tp_group().device_communicator).ca_comm
    return comm is not None and bool(comm.mnnvl_lamport_ag_multicast_ptr)


def mhc_all_reduce_max_tokens() -> int:
    """The most rows the fused all-reduce takes, and so the most a MoE may
    leave its top-k reduction to it for: `SM90_MHC_ALL_REDUCE_MAX_TOKENS`
    on SM90 (its boundaries up to `SM90_MHC_MAX_TOKENS` rows all-reduce
    first), the two-shot kernel's on SM80, `MHC_OVERLAP_MAX_TOKENS` on SM100.
    SM12x boundaries take any rows (`defers_every_moe_finalize`)."""
    if _ampere_all_reduce is not None:
        return min(ampere_mhc_max_tokens(), _ampere_all_reduce.capacity)
    if use_ampere_mhc():
        return min(ampere_mhc_max_tokens(), SM90_MHC_ALL_REDUCE_MAX_TOKENS)
    return MHC_OVERLAP_MAX_TOKENS


def init_mhc_all_reduce(vllm_config: VllmConfig) -> None:
    """Build the fused all-reduce + mHC kernel the overlap path reduces with.

    Collective over the TP group, so every rank must call it, and only when
    `supports_mhc_all_reduce` holds.
    """
    global _all_reduce_mhc
    from .cute_dsl import AllReduceMHC

    config = vllm_config.model_config.hf_config
    max_num_tokens = mhc_all_reduce_max_tokens()
    _all_reduce_mhc = AllReduceMHC(
        hidden_size=config.hidden_size,
        hc_mult=config.hc_mult,
        max_num_tokens=max_num_tokens,
        top_k=config.num_experts_per_tok,
        device=current_platform.current_device(),
    )
    logger.info_once(
        "DSV4.1 mHC: CuTe DSL Lamport all-reduce fused with mHC for up to %d tokens.",
        max_num_tokens,
    )


def supports_ampere_all_reduce(vllm_config: VllmConfig) -> bool:
    """Whether the SM80 mHC boundaries take the TP all-reduce with their own
    kernel (`AmpereAllReduce`, a two-shot all-reduce that stores through
    peer mappings): on SM80, which has no NVLink multicast, at TP 2, 4 or 8
    where vLLM's custom all-reduce runs, so the GPUs are fully connected
    with peer access."""
    parallel = vllm_config.parallel_config
    config = vllm_config.model_config.hf_config
    tp_size = parallel.tensor_parallel_size
    if (
        not current_platform.is_device_capability(80)
        or tp_size not in (2, 4, 8)
        or parallel.enable_expert_parallel
        or config.hidden_size % (8 * tp_size)
    ):
        return False
    comm = cast("CudaCommunicator", get_tp_group().device_communicator).ca_comm
    return comm is not None and not comm.disabled and comm.fully_connected


def init_ampere_all_reduce(vllm_config: VllmConfig) -> None:
    """Build the SM80 boundaries' all-reduce. Collective over the TP group,
    so every rank must call it, and only when `supports_ampere_all_reduce`
    holds."""
    global _ampere_all_reduce
    from ..specialized_decode.ampere.all_reduce import AmpereAllReduce

    group = get_tp_group()
    config = vllm_config.model_config.hf_config
    _ampere_all_reduce = AmpereAllReduce(
        group.device_group,
        config.hidden_size,
        group.device,
        top_k=config.num_experts_per_tok,
    )
    logger.info_once(
        "DSV4.1 mHC: CuTe DSL two-shot Lamport all-reduce for up to %d tokens.",
        _ampere_all_reduce.capacity,
    )


def mhc_all_reduce_ready() -> bool:
    """Whether `init_mhc_all_reduce` has built the fused all-reduce (the
    target model does; its DSpark draft model reuses it)."""
    return _all_reduce_mhc is not None


def ampere_all_reduce_ready() -> bool:
    """Whether `init_ampere_all_reduce` has built the SM80 two-shot kernel
    (the target model does; its DSpark draft model reuses it)."""
    return _ampere_all_reduce is not None


def defers_every_moe_finalize() -> bool:
    """Whether every MoE layer leaves its routed top-k reduction and shared add
    open, for any number of rows: on SM12x, where the next boundary or the
    layer's own tail finalizes them (`moe_all_reduce`)."""
    return current_platform.is_cuda() and (
        current_platform.is_device_capability_family(120)
    )


def moe_all_reduce(x: MoEOutput) -> torch.Tensor:
    """The TP all-reduce of a MoE output with its top-k reduction open: up to
    `MOE_ALL_REDUCE_MAX_TOKENS` rows on FlashInfer's PCIe IPC workspace, which
    forms each rank's partial (the route rows' FP32 weighted sum, rounded to
    BF16, plus the shared row) in the kernel; else that partial in one kernel
    (`finalize_moe_output`) and the TP group's all-reduce."""
    routed = x.routed
    assert isinstance(routed, UnfinalizedMoEOutput) and routed.route_major
    shared = x.shared_output
    assert shared is not None
    comm = getattr(get_tp_group().device_communicator, "fi_pcie_ipc_ar_comm", None)
    if comm is not None and routed.route_ids is not None:
        resolve_moe = getattr(comm, "resolve_moe_codec", None)
        if callable(resolve_moe):
            moe_codec = resolve_moe(shared, max_bf16_tokens=MOE_ALL_REDUCE_MAX_TOKENS)
            if moe_codec is not None:
                return comm.all_reduce_moe(
                    routed.gemm2_permuted,
                    routed.expert_weights,
                    routed.route_ids,
                    shared,
                    codec=moe_codec,
                )
        elif (
            shared.shape[0] <= MOE_ALL_REDUCE_MAX_TOKENS
            and comm.should_use(shared)
            and hasattr(comm.workspace, "all_reduce_moe")
        ):
            supports_moe = getattr(comm.workspace, "supports_all_reduce_moe", None)
            if not callable(supports_moe) or supports_moe(shared):
                return comm.workspace.all_reduce_moe(
                    routed.gemm2_permuted,
                    routed.expert_weights,
                    routed.route_ids,
                    shared,
                )
    return get_tp_group().all_reduce(finalize_moe_output(x))


def boundary_all_reduce(x: torch.Tensor) -> torch.Tensor:
    """The TP all-reduce of a partial sum the model reduces itself (a
    sublayer output, the embedding's vocabulary shards): the SM80 two-shot
    Lamport kernel for the rows it takes, else the TP group's."""
    if _ampere_all_reduce is not None and _ampere_all_reduce.supports(x):
        return _ampere_all_reduce(x)
    return get_tp_group().all_reduce(x)


def _pcie_ipc_post_collapse_tensors_valid(
    rows: int,
    hidden: int,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    pre_mix: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
) -> bool:
    """Validate shapes, dtypes, and contiguity required by FlashInfer's fused
    Lamport 4+4 AllReduce + mHC PostCollapse + RMSNorm kernel (FI!26)."""
    if (
        norm_weight is None
        or rows <= 0
        or hidden < 256
        or hidden > 8192
        or hidden % 256 != 0
    ):
        return False
    if (
        not residual.is_cuda
        or not residual.is_contiguous()
        or residual.dim() != 3
        or residual.shape != (rows, 4, hidden)
        or residual.dtype != torch.bfloat16
    ):
        return False
    if (
        not norm_weight.is_cuda
        or not norm_weight.is_contiguous()
        or norm_weight.dim() != 1
        or norm_weight.shape != (hidden,)
        or norm_weight.dtype != torch.bfloat16
    ):
        return False
    if (
        not post_layer_mix.is_cuda
        or post_layer_mix.dtype != torch.float32
        or post_layer_mix.shape not in ((rows, 4), (rows, 4, 1))
    ):
        return False
    if (
        not comb_res_mix.is_cuda
        or comb_res_mix.dtype != torch.float32
        or comb_res_mix.shape != (rows, 4, 4)
    ):
        return False
    return pre_mix is None or (
        pre_mix.is_cuda
        and pre_mix.dtype == torch.float32
        and pre_mix.shape in ((rows, 4), (rows, 4, 1))
    )


def _callable_accepts_kwarg(fn: Any, kwarg: str) -> bool:
    if not callable(fn):
        return False
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return kwarg in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


_TP_GROUP_POST_COLLAPSE_MXFP8_SUPPORT: weakref.WeakKeyDictionary[
    Any, dict[str, bool]
] = weakref.WeakKeyDictionary()


def _tp_group_accepts_post_collapse_mxfp8(
    tp_group: Any, supports_fn: Any, op_name: str
) -> bool:
    cached_map: dict[str, bool] | None = None
    with suppress(TypeError):
        cached_map = _TP_GROUP_POST_COLLAPSE_MXFP8_SUPPORT.get(tp_group)
        if cached_map is not None and op_name in cached_map:
            return cached_map[op_name]
    op_fn = getattr(tp_group, op_name, None)
    supported = (
        _callable_accepts_kwarg(supports_fn, "mxfp8_mode")
        and _callable_accepts_kwarg(op_fn, "mxfp8_mode")
        and _callable_accepts_kwarg(op_fn, "mxfp8_pad_rows")
        and _callable_accepts_kwarg(op_fn, "mxfp8_out")
    )
    with suppress(TypeError):
        if cached_map is None:
            cached_map = {}
            _TP_GROUP_POST_COLLAPSE_MXFP8_SUPPORT[tp_group] = cached_map
        cached_map[op_name] = supported
    return supported


def try_pcie_ipc_fused_post_collapse(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    pre_mix: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    *,
    write_aux: bool = False,
    inplace_residual: bool = False,
    mxfp8_mode: int = 0,
    mxfp8_pad_rows: int = 0,
    mxfp8_out: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]]
    | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Run FlashInfer TP8 2D multi-CTA fused `AllReduce + PostCollapse +
    RMSNorm` (+ optional FI!28 MXFP8 quantization) when
    `VLLM_DSV41_FUSED_AR_POST_COLLAPSE=1` and all invariants hold."""
    if (
        not envs.VLLM_DSV41_FUSED_AR_POST_COLLAPSE
        or torch.compiler.is_compiling()
        or not current_platform.is_cuda()
        or mxfp8_mode not in (0, 1, 2)
    ):
        return None
    if not x.is_cuda or x.dim() != 2 or x.dtype != torch.bfloat16:
        return None
    x_c = x.contiguous()
    rows, hidden = x_c.shape
    if not _pcie_ipc_post_collapse_tensors_valid(
        rows,
        hidden,
        residual,
        post_layer_mix,
        comb_res_mix,
        pre_mix,
        norm_weight,
    ):
        return None
    assert norm_weight is not None
    tp_group = get_tp_group()
    supports_fn = getattr(tp_group, "supports_all_reduce_post_collapse", None)
    if not callable(supports_fn):
        return None
    if mxfp8_mode != 0:
        if not _tp_group_accepts_post_collapse_mxfp8(
            tp_group, supports_fn, "all_reduce_post_collapse"
        ):
            return None
        if not supports_fn(x_c, mxfp8_mode=mxfp8_mode):
            return None
    elif not supports_fn(x_c):
        return None
    pre_t = None if pre_mix is None else pre_mix.reshape(rows, 4)
    extra_kwargs: dict[str, Any] = {}
    if mxfp8_mode != 0:
        extra_kwargs["mxfp8_mode"] = mxfp8_mode
        extra_kwargs["mxfp8_pad_rows"] = mxfp8_pad_rows
        extra_kwargs["mxfp8_out"] = mxfp8_out
    return tp_group.all_reduce_post_collapse(
        x_c,
        residual,
        post_layer_mix,
        comb_res_mix,
        pre_t,
        norm_weight,
        norm_eps,
        write_aux=write_aux,
        inplace_residual=inplace_residual,
        **extra_kwargs,
    )


def try_pcie_ipc_fused_moe_post_collapse(
    x: MoEOutput,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    pre_mix: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    *,
    write_aux: bool = False,
    inplace_residual: bool = False,
    mxfp8_mode: int = 0,
    mxfp8_pad_rows: int = 0,
    mxfp8_out: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]]
    | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Run FlashInfer TP8 2D multi-CTA fused `MoE AllReduce + PostCollapse +
    RMSNorm` (TopK=3/6, + optional FI!28 MXFP8 quantization) when
    `VLLM_DSV41_FUSED_AR_POST_COLLAPSE=1` and all invariants hold."""
    if (
        not envs.VLLM_DSV41_FUSED_AR_POST_COLLAPSE
        or torch.compiler.is_compiling()
        or not current_platform.is_cuda()
        or mxfp8_mode not in (0, 1, 2)
    ):
        return None
    routed = x.routed
    shared = x.shared_output
    if (
        not isinstance(routed, UnfinalizedMoEOutput)
        or not routed.route_major
        or routed.route_ids is None
        or shared is None
        or not shared.is_cuda
        or not shared.is_contiguous()
        or shared.dim() != 2
        or shared.dtype != torch.bfloat16
    ):
        return None
    rows, hidden = shared.shape
    routes = routed.gemm2_permuted
    route_weights = routed.expert_weights
    route_ids = routed.route_ids
    if (
        not routes.is_cuda
        or not routes.is_contiguous()
        or routes.dtype != torch.bfloat16
        or not route_weights.is_cuda
        or not route_weights.is_contiguous()
        or route_weights.dtype != torch.float32
        or route_weights.dim() != 2
        or route_weights.shape[0] != rows
        or route_weights.shape[1] not in (3, 6)
        or not route_ids.is_cuda
        or not route_ids.is_contiguous()
        or route_ids.dtype != torch.int32
        or route_ids.numel() != rows * route_weights.shape[1]
        or routes.numel() < rows * route_weights.shape[1] * hidden
    ):
        return None
    if not _pcie_ipc_post_collapse_tensors_valid(
        rows,
        hidden,
        residual,
        post_layer_mix,
        comb_res_mix,
        pre_mix,
        norm_weight,
    ):
        return None
    assert norm_weight is not None
    tp_group = get_tp_group()
    supports_fn = getattr(tp_group, "supports_all_reduce_moe_post_collapse", None)
    if not callable(supports_fn):
        return None
    if mxfp8_mode != 0:
        if not _tp_group_accepts_post_collapse_mxfp8(
            tp_group, supports_fn, "all_reduce_moe_post_collapse"
        ):
            return None
        if not supports_fn(shared, route_weights, mxfp8_mode=mxfp8_mode):
            return None
    elif not supports_fn(shared, route_weights):
        return None
    pre_t = None if pre_mix is None else pre_mix.reshape(rows, 4)
    extra_kwargs: dict[str, Any] = {}
    if mxfp8_mode != 0:
        extra_kwargs["mxfp8_mode"] = mxfp8_mode
        extra_kwargs["mxfp8_pad_rows"] = mxfp8_pad_rows
        extra_kwargs["mxfp8_out"] = mxfp8_out
    return tp_group.all_reduce_moe_post_collapse(
        routes,
        route_weights,
        route_ids,
        shared,
        residual,
        post_layer_mix,
        comb_res_mix,
        pre_t,
        norm_weight,
        norm_eps,
        write_aux=write_aux,
        inplace_residual=inplace_residual,
        **extra_kwargs,
    )


def mhc_pre_delayed_overlap(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor | None = None,
    x: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    *,
    stream: torch.cuda.Stream,
    layer_input: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare the input on the caller stream and coefficients on another stream.

    Returns post mix, residual mix, normalized input, and next pre-mix. Only the
    input is ready on the caller stream; join stream before using coefficients.
    The caller must retain the weights and coefficient outputs until the join.
    """
    from vllm.model_executor.kernels.mhc.warmup import (
        MHC_PRE_NORM_KERNEL,
        compute_mhc_pre_num_splits,
    )
    from vllm.utils.deep_gemm import tf32_hc_prenorm_gemm

    n, hc, hidden = residual.shape
    assert residual.is_contiguous() and residual.dtype == torch.bfloat16
    assert norm_weight is not None
    if x is None:
        x = residual.view(n, hc * hidden)
    assert x.is_contiguous()
    post = torch.empty((n, hc), device=residual.device, dtype=torch.float32)
    comb = torch.empty((n, hc * hc), device=residual.device, dtype=torch.float32)
    next_pre = torch.empty_like(post)
    compute_input = layer_input is None
    if layer_input is None:
        layer_input = torch.empty(
            (n, hidden), device=residual.device, dtype=torch.bfloat16
        )
    outputs = post.unsqueeze(-1), comb.view(n, hc, hc), layer_input, next_pre
    if n == 0:
        return outputs
    splits = compute_mhc_pre_num_splits(x.shape[1], n)
    mix = torch.empty(
        (splits, n, hc * (hc + 2)), device=residual.device, dtype=torch.float32
    )
    sqr = torch.empty((splits, n), device=residual.device, dtype=torch.float32)
    epilogue = partial(
        MHC_PRE_NORM_KERNEL,
        mix,
        sqr,
        hc_scale,
        hc_base,
        residual,
        post,
        comb,
        layer_input,
        norm_weight,
        pre_mix if pre_mix is not None else post,
        next_pre,
        layer_input,  # Unused aux output in split modes.
        hidden_size=hidden,
        rms_eps=rms_eps,
        hc_pre_eps=hc_pre_eps,
        hc_sinkhorn_eps=hc_sinkhorn_eps,
        hc_post_mult_value=hc_post_mult_value,
        sinkhorn_repeat=sinkhorn_repeat,
        norm_eps=norm_eps,
        hc_mult=hc,
        use_pre_mix_in=pre_mix is not None,
        save_pre_mix=True,
        rms_numel=x.shape[1],
    )
    main = torch.cuda.current_stream()
    # Prioritize input readiness for small batches before releasing statistics.
    if compute_input and n <= 8:
        epilogue(split_mode="input")
    stream.wait_stream(main)
    with torch.cuda.stream(stream):
        tf32_hc_prenorm_gemm(x, fn, mix, sqr, splits)
        epilogue(split_mode="stats")
    for tensor in (x, mix, sqr):
        tensor.record_stream(stream)
    if compute_input and n > 8:
        epilogue(split_mode="input")
    return outputs


def mhc_boundary_weight(
    hidden_size: int, hc_mult: int, device: torch.device
) -> torch.Tensor | None:
    """An empty `prepare_boundary_weight` buffer, or None where the CuTe DSL mHC
    boundary (`mhc_boundary.py`) cannot run."""
    if not (current_platform.is_device_capability_family(100) and has_cutedsl()):
        return None
    from .mhc_boundary import MhcBoundaryKernel, boundary_weight_shape

    if not MhcBoundaryKernel.supports(hidden_size, hc_mult):
        return None
    return torch.empty(
        boundary_weight_shape(hidden_size), dtype=torch.int32, device=device
    )


@cache
def _mhc_shifted_post_pre_boundary():
    from .mhc_boundary import mhc_shifted_post_pre_boundary

    return mhc_shifted_post_pre_boundary


def mhc_shifted_post_pre(
    x: torch.Tensor | MoEOutput,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    capture_aux: bool = False,
    *,
    stream: torch.cuda.Stream | None = None,
    reduce_results: bool = False,
    boundary_weight: torch.Tensor | None = None,
    defer_tail_out: list[tuple[int, Callable[[], None]]] | None = None,
    defer_coefficients_out: (
        list[Callable[[torch.cuda.Event | None], None]] | None
    ) = None,
    inplace_residual: bool = False,
    mxfp8_mode: int = 0,
    mxfp8_pad_rows: int = 0,
    mxfp8_out: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]]
    | None = None,
    mxfp8_tail_out: (
        list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]] | None
    ) = None,
    skip_next_mix: bool = False,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """Dispatch shifted post/pre to overlap, Mega-mHC, or fused TileLang.

    `boundary_weight` (`fn` laid out by `prepare_boundary_weight`, see
    `mhc_boundary_weight`) runs decode-size Mega-mHC batches on the CuTe DSL kernel.

    A MoE output left unfinalized is finalized inside the fused all-reduce.
    When stream is supplied, join it before consuming the returned coefficients.
    """
    x_extras: tuple[torch.Tensor, ...] = ()
    x_extras_keepalive: tuple[Any, ...] = ()
    if has_pending_chunk_combine():
        if _can_fuse_wave_combine_into_ampere_mhc(
            x,
            residual,
            norm_weight,
            stream,
            reduce_results,
            defer_coefficients_out,
        ):
            assert isinstance(x, torch.Tensor)
            claimed = claim_pending_wave_combine_for_mhc(x, max_extras=2)
            if claimed is not None:
                x_extras, x_extras_keepalive = claimed
            else:
                flush_pending_chunk_combine()
        elif not (
            isinstance(x, torch.Tensor)
            and stream is None
            and not reduce_results
            and not _ampere_mhc(residual, norm_weight)
            and _sm12x_prefill_mhc(residual, norm_weight)
            and not _split_projection(
                residual, residual.shape[1] * residual.shape[2], norm_weight
            )
            and not can_use_mega_mhc(x, residual, pre_mix, norm_weight, capture_aux)
        ):
            flush_pending_chunk_combine()
    if (
        envs.VLLM_DSV41_FUSED_AR_POST_COLLAPSE
        and _all_reduce_mhc is None
        and _ampere_all_reduce is None
        and _ampere_mhc(residual, norm_weight)
        and mxfp8_mode in (0, 1, 2)
        and defer_tail_out is None
        and mxfp8_tail_out is None
        and defer_coefficients_out is None
        and not skip_next_mix
        and (
            isinstance(x, MoEOutput) or (isinstance(x, torch.Tensor) and reduce_results)
        )
    ):
        assert norm_weight is not None
        use_inplace = (
            inplace_residual
            and envs.VLLM_DSV41_MHC_INPLACE_RESIDUAL
            and residual.is_contiguous()
            and not torch.compiler.is_compiling()
        )
        fused = (
            try_pcie_ipc_fused_moe_post_collapse(
                x,
                residual,
                post_layer_mix,
                comb_res_mix,
                pre_mix,
                norm_weight,
                norm_eps,
                write_aux=capture_aux,
                inplace_residual=use_inplace,
                mxfp8_mode=mxfp8_mode,
                mxfp8_pad_rows=mxfp8_pad_rows,
                mxfp8_out=mxfp8_out,
            )
            if isinstance(x, MoEOutput)
            else try_pcie_ipc_fused_post_collapse(
                x,
                residual,
                post_layer_mix,
                comb_res_mix,
                pre_mix,
                norm_weight,
                norm_eps,
                write_aux=capture_aux,
                inplace_residual=use_inplace,
                mxfp8_mode=mxfp8_mode,
                mxfp8_pad_rows=mxfp8_pad_rows,
                mxfp8_out=mxfp8_out,
            )
        )
        if fused is not None:
            from ..specialized_decode.ampere.mhc.ops import mhc_coefficients

            residual, layer_input, aux = fused
            # `fused` writes `residual`, `layer_input`, `aux`, and any
            # `mxfp8_out` tensors on `current_stream()`. `mhc_coefficients`
            # only reads `residual` (never `layer_input` or `mxfp8_out`) and
            # issues `stream.wait_stream(current_stream())` + `record_stream`
            # when `stream` is given, keeping CUDA-graph capture safe and
            # overlapping coefficient generation with downstream Attn/FFN.
            post, comb, pre = mhc_coefficients(
                None,
                residual,
                None,
                None,
                fn,
                hc_scale,
                hc_base,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
                stream=stream,
            )
            return residual, post.unsqueeze(-1), comb, layer_input, pre, aux
    if (
        isinstance(x, MoEOutput)
        and _all_reduce_mhc is None
        and _ampere_all_reduce is None
    ):
        # SM12x: the boundary all-reduces the open MoE output, then mixes the
        # sum as any reduced sublayer output.
        x = moe_all_reduce(x)
        reduce_results = False
    if (
        _ampere_mhc(residual, norm_weight)
        and _all_reduce_mhc is not None
        and (
            isinstance(x, MoEOutput)
            or (
                reduce_results
                and stream is not None
                and residual.shape[0] <= mhc_all_reduce_max_tokens()
            )
        )
    ):
        # SM90 in FULL graphs up to the fused kernel's rows (and wherever a
        # MoE left its top-k reduction open, which it does only for those):
        # the all-reduce, post-mix, collapse and RMSNorm in the fused kernel,
        # then the next coefficients from its streams on the side stream, or
        # inline without one.
        from ..specialized_decode.ampere.mhc.ops import mhc_coefficients

        assert pre_mix is not None and norm_weight is not None
        if isinstance(x, MoEOutput):
            routed = x.routed
            assert isinstance(routed, UnfinalizedMoEOutput)
            assert x.shared_output is not None
            residual, layer_input = _all_reduce_mhc.finalize(
                routed.gemm2_permuted,
                routed.expert_weights,
                routed.expanded_idx_to_permuted_idx,
                x.shared_output,
                residual,
                post_layer_mix,
                comb_res_mix,
                pre_mix,
                norm_weight,
                norm_eps,
            )
        else:
            residual, layer_input = _all_reduce_mhc(
                x.contiguous(),
                residual,
                post_layer_mix,
                comb_res_mix,
                pre_mix,
                norm_weight,
                norm_eps,
            )
        assert layer_input is not None
        post, comb, pre = mhc_coefficients(
            None,
            residual,
            None,
            None,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            stream=stream,
        )
        aux = (
            residual.mean(dim=1)
            if capture_aux
            else residual.new_empty(0, residual.shape[-1])
        )
        return residual, post.unsqueeze(-1), comb, layer_input, pre, aux
    if _ampere_mhc(residual, norm_weight) and (
        isinstance(x, torch.Tensor) or _ampere_all_reduce is not None
    ):
        from ..specialized_decode.ampere.mhc.ops import mhc_coefficients, mhc_post_pre

        assert norm_weight is not None
        if isinstance(x, MoEOutput) or (
            reduce_results
            and _ampere_all_reduce is not None
            and _ampere_all_reduce.supports(x)
        ):
            # The two-shot all-reduce, post-mix, collapse and RMSNorm in one
            # kernel (with the MoE's top-k sum and shared-expert add where
            # the MoE left them open), then the next coefficients from its
            # streams.
            assert _ampere_all_reduce is not None
            if isinstance(x, MoEOutput):
                routed = x.routed
                assert isinstance(routed, UnfinalizedMoEOutput) and routed.route_major
                assert x.shared_output is not None
                residual, layer_input, aux = _ampere_all_reduce.finalize_post_collapse(
                    routed.gemm2_permuted,
                    routed.expert_weights,
                    x.shared_output,
                    residual,
                    post_layer_mix,
                    comb_res_mix,
                    pre_mix,
                    norm_weight,
                    norm_eps,
                    capture_aux,
                )
            else:
                residual, layer_input, aux = _ampere_all_reduce.post_collapse(
                    x.contiguous(),
                    residual,
                    post_layer_mix,
                    comb_res_mix,
                    pre_mix,
                    norm_weight,
                    norm_eps,
                    capture_aux,
                )
            post, comb, pre = mhc_coefficients(
                None,
                residual,
                None,
                None,
                fn,
                hc_scale,
                hc_base,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
                stream=stream,
            )
            return residual, post.unsqueeze(-1), comb, layer_input, pre, aux
        if reduce_results:
            x = boundary_all_reduce(x)
            if envs.VLLM_DSV41_TP_MHC_FFN_MXFP8:
                reduce_results = False
        ampere_extra_kw: dict[str, tuple[torch.Tensor, ...]] = (
            {"x_extras": x_extras} if x_extras else {}
        )
        res = mhc_post_pre(
            x,
            residual,
            post_layer_mix,
            comb_res_mix,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            pre_mix,
            norm_weight,
            norm_eps,
            capture_aux,
            stream=stream,
            defer_coefficients_out=(None if reduce_results else defer_coefficients_out),
            inplace_residual=inplace_residual and not reduce_results,
            mxfp8_mode=0 if reduce_results else mxfp8_mode,
            mxfp8_out=None if reduce_results else mxfp8_out,
            **ampere_extra_kw,
        )
        del x_extras_keepalive
        return res
    layer_input = None
    if isinstance(x, MoEOutput):
        assert _all_reduce_mhc is not None, "init_mhc_all_reduce was not called"
        assert pre_mix is not None and norm_weight is not None
        routed = x.routed
        assert isinstance(routed, UnfinalizedMoEOutput)
        assert x.shared_output is not None
        residual, layer_input = _all_reduce_mhc.finalize(
            routed.gemm2_permuted,
            routed.expert_weights,
            routed.expanded_idx_to_permuted_idx,
            x.shared_output,
            residual,
            post_layer_mix,
            comb_res_mix,
            pre_mix,
            norm_weight,
            norm_eps,
        )
        if stream is None:
            # Outside FULL graphs, compute the next mixes inline.
            stream = torch.cuda.current_stream()
    elif reduce_results:
        if (
            stream is not None
            and _all_reduce_mhc is not None
            and 0 < x.shape[0] <= MHC_OVERLAP_MAX_TOKENS
        ):
            assert _all_reduce_mhc is not None, "init_mhc_all_reduce was not called"
            assert pre_mix is not None and norm_weight is not None
            residual, layer_input = _all_reduce_mhc(
                x,
                residual,
                post_layer_mix,
                comb_res_mix,
                pre_mix,
                norm_weight,
                norm_eps,
            )
        else:
            x = get_tp_group().all_reduce(x)
            if (
                envs.VLLM_DSV41_TP_MHC_FFN_MXFP8
                and envs.VLLM_DSV41_TP_PREFILL_MHC_FFN_MXFP8
            ):
                reduce_results = False
    if stream is not None:
        stream_aux: torch.Tensor | None = None
        if layer_input is None:
            assert isinstance(x, torch.Tensor)
            if supports_sm120_mhc_post_cute(x, residual, post_layer_mix, comb_res_mix):
                residual, stream_aux = mhc_post_cute(
                    x,
                    residual,
                    post_layer_mix,
                    comb_res_mix,
                    write_aux=capture_aux,
                )
            else:
                residual = mhc_post_tilelang(x, residual, post_layer_mix, comb_res_mix)
        if stream_aux is None:
            stream_aux = (
                residual.mean(dim=1)
                if capture_aux
                else residual.new_empty(0, residual.shape[-1])
            )
        pre_outputs = mhc_pre_delayed_overlap(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            pre_mix=pre_mix,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            stream=stream,
            layer_input=layer_input,
        )
        return residual, *pre_outputs, stream_aux

    assert isinstance(x, torch.Tensor)
    if _split_projection(residual, residual.shape[1] * residual.shape[2], norm_weight):
        # SM80 prefill: the stock post kernel, then the split-k projection
        # and the stock epilogue.
        assert norm_weight is not None
        residual = mhc_post_tilelang(x, residual, post_layer_mix, comb_res_mix)
        return residual, *_mhc_pre_split(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            pre_mix,
            None,
            norm_weight,
            norm_eps,
            capture_aux,
        )
    if can_use_mega_mhc(x, residual, pre_mix, norm_weight, capture_aux):
        assert pre_mix is not None and norm_weight is not None
        args = (
            x,
            residual,
            pre_mix,
            post_layer_mix,
            comb_res_mix,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_post_mult_value,
            hc_sinkhorn_eps,
            sinkhorn_repeat,
            norm_weight,
            norm_eps,
        )
        outputs = None
        if boundary_weight is not None:
            # Decode-size batches: one CuTe DSL kernel, the same TF32 products.
            outputs = _mhc_shifted_post_pre_boundary()(
                *args[:5], boundary_weight, *args[6:]
            )
        if outputs is None:
            outputs = mhc_shifted_post_pre_deep_gemm(*args)
        return *outputs, x.new_empty(0, x.shape[1])

    if _sm12x_prefill_mhc(residual, norm_weight):
        assert norm_weight is not None
        return _sm12x_prefill_shifted_post_pre(
            x,
            residual,
            post_layer_mix,
            comb_res_mix,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            pre_mix,
            norm_weight,
            norm_eps,
            capture_aux,
            defer_tail_out=defer_tail_out,
            skip_next_mix=skip_next_mix,
            inplace_residual=inplace_residual and not reduce_results,
            mxfp8_mode=0 if reduce_results else mxfp8_mode,
            mxfp8_out=None if reduce_results else mxfp8_out,
            mxfp8_tail_out=None if reduce_results else mxfp8_tail_out,
        )

    return mhc_fused_post_pre_delayed_tilelang(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        pre_mix=pre_mix,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        capture_aux=capture_aux,
    )


@triton.jit
def _hc_expand_kernel(
    x,
    out,
    numel,
    H: tl.constexpr,
    N: tl.constexpr,
    STRIDE_M: tl.constexpr,
    STRIDE_H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = index < numel
    row = index // H
    col = index % H
    value = tl.load(x + row * STRIDE_M + col * STRIDE_H, mask=mask, other=0)
    for stream in tl.static_range(N):
        tl.store(out + (row * N + stream) * H + col, value, mask=mask)


def hc_expand(x: torch.Tensor, hc_mult: int) -> torch.Tensor:
    """`x.unsqueeze(1).expand(-1, hc_mult, -1).contiguous()`, reading
    `x` once instead of once per copy."""
    m, h = x.shape
    out = x.new_empty(m, hc_mult, h)
    if out.numel():
        _hc_expand_kernel[(triton.cdiv(m * h, 1024),)](
            x, out, m * h, h, hc_mult, *x.stride(), BLOCK=1024, num_warps=4
        )
    return out
