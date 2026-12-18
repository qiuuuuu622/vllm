# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
"""Entry points of the mHC boundary on SM80/SM12x."""

from collections.abc import Callable
import cuda.bindings.driver as cuda
import torch
from cutlass import Float32, Int32, Int64
import vllm.envs as envs
from vllm.models.common.ops.moe_tail_fusion.primitives import current_cu_stream
from vllm.platforms import current_platform
from .. import is_ampere
from .common import (
    HC,
    MAX_ROWS,
    MIXES,
    MMA_SLICE,
    MMA_SLICE_SM12X,
    MMA_SM12X_CTAS_PER_SM,
    MMA_SM12X_LARGE_GROUPS,
    MMA_SM12X_LARGE_MAX_M_TILES,
    MMA_SM12X_MAX_M_TILES,
    QUANT_B12X_SWIZZLED,
    QUANT_HUMMING_COMPACT,
    QUANT_NONE,
    ROW_GROUP,
    SLICE,
    SM12X_SIDE_OVERLAP_ROWS,
    STATS,
    VEC,
    _post_v2_unquant_min_rows,
    _mxfp8_scale_bytes,
)
from .kernels import (
    FUSED_MIN_ROWS_SINGLE_CHUNK,
    TAIL_P2_MAX_ROWS,
    _accum_buf,
    _fused_max_rows,
    _prenorm_accum_buf,
    _accum_buf_p2,
    _address,
    _coefficients_kernel,
    _coefficients_mma_atomic_kernel,
    _coefficients_mma_kernel,
    _coefficients_mma_p2_kernel,
    _coefficients_mma_p2_pdl_launcher,
    _collapse_norm_stats_finish_launcher,
    _collapsed_scratch_buf,
    _counters,
    _counters_p2,
    _mhc_coeff_mode,
    _mhc_coeff_p2_bf16_1x,
    _mhc_coeff_p2_flags,
    _mhc_coeff_p2_is_auto,
    _mhc_coeff_p2_slices,
    _mhc_coeff_plan,
    _mhc_post_v2_prefetch_enabled,
    _mhc_post_v2_prefetch_full_m_enabled,
    _mhc_post_cute_enabled,
    _dbo_enabled,
    _prefill_mhc_collapse_opt_enabled,
    _prefill_mhc_prenorm_mode,
    _post_collapse_kernel,
    _post_collapse_v2_prefetch_extras_kernel,
    _post_collapse_v2_prefetch_kernel,
    _post_only_v2_prefetch_extras_kernel,
    _post_only_v2_prefetch_kernel,
    _post_prenorm_fused_mma_extras_launcher,
    _post_prenorm_fused_mma_launcher,
    _select_first_stream,
    _sm_count,
    _stats_finish_kernel,
    _stats_finish_v2_kernel,
    _validate_x_extras,
)
from .packing import (
    _get_or_pack_mhc_fn,
    _get_or_pack_mhc_fn_bf16,
)
from .prefill_ops import (
    mhc_post_pre_fused,
    mhc_prenorm_mma_pdl,
)


def _mma_slice(device_index: int, hidden: int) -> int:
    """Hidden columns per CTA for `CoefficientsMma`.

    High-SM SM12x GPUs (such as RTX PRO 6000 with 188 SMs and RTX PRO 6000D
    with 156 SMs) use 64-column slices (80 CTAs at hidden=5120) when
    `hidden // 64 + SM12X_SIDE_OVERLAP_ROWS <= sm_count`, keeping headroom
    beside a 48-row `PostCollapse` while halving per-CTA work and registers.
    SM80 (108 SMs) and smaller SM12x GPUs keep 128-column slices (40 CTAs).
    """
    if (
        hidden % MMA_SLICE_SM12X == 0
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
        and (hidden // MMA_SLICE_SM12X) + SM12X_SIDE_OVERLAP_ROWS
        <= _sm_count(device_index)
    ):
        return MMA_SLICE_SM12X
    return MMA_SLICE


def _mma_m_tiles(device_index: int, hidden: int, slice_cols: int, groups: int) -> int:
    """Row-group parallelism (`grid.y`) for `CoefficientsMma`.

    On SM12x, spreads `groups` across enough row-tiles to reach up to
    `MMA_SM12X_CTAS_PER_SM * sm_count` CTAs (capped at `MMA_SM12X_MAX_M_TILES`
    for `groups <= MMA_SM12X_LARGE_GROUPS`, expanding to
    `MMA_SM12X_LARGE_MAX_M_TILES` above when `slice_cols >= 128` keeps total
    CTAs within 2/SM) and trims redundant tiles that would not reduce the
    maximum groups per CTA. SM80 keeps `m_tiles = 1`.
    """
    if (
        groups <= 1
        or not current_platform.is_cuda()
        or not current_platform.is_device_capability_family(120)
    ):
        return 1
    k_ctas = hidden // slice_cols
    max_tiles = (
        MMA_SM12X_LARGE_MAX_M_TILES
        if groups > MMA_SM12X_LARGE_GROUPS and slice_cols >= 128
        else MMA_SM12X_MAX_M_TILES
    )
    target = min(
        max_tiles,
        max(1, (MMA_SM12X_CTAS_PER_SM * _sm_count(device_index)) // k_ctas),
    )
    max_per_tile = (groups + target - 1) // target
    return (groups + max_per_tile - 1) // max_per_tile


def _uses_mma(streams: int, hidden: int) -> bool:
    """Whether `CoefficientsMma` projects these streams: the four residual
    streams in 64- or 128-column slices, on SM80 and SM12x. One hidden-wide row
    (the first layer's broadcast embedding) and SM90 project on CUDA cores:
    on H100 at TP8 with five draft tokens the tensor-core kernel made the
    decode step 1.7% slower at 6 rows and 0.5-0.7% faster at 24 and 48."""
    return (
        streams == HC
        and hidden % MMA_SLICE == 0
        and (
            is_ampere()
            or (
                current_platform.is_cuda()
                and current_platform.is_device_capability_family(120)
            )
        )
    )


def supports_post_collapse(hidden: int, hc_mult: int) -> bool:
    """Whether `PostCollapse` takes rows of `(hc_mult, hidden)` (any count)."""
    return hc_mult == HC and hidden % (VEC * 32) == 0 and hidden // VEC <= 1024


def supports(rows: int, hidden: int, hc_mult: int) -> bool:
    """Whether these kernels take a boundary of `rows` rows."""
    return (
        0 < rows <= MAX_ROWS
        and hidden % SLICE == 0
        and supports_post_collapse(hidden, hc_mult)
    )


def prepare(device_index: int, hidden: int) -> None:
    """Allocate the ticket counters and the stream-zero pre-mix, and compile
    every kernel variant the model uses, before any CUDA-graph capture."""
    _counters(device_index)
    _select_first_stream(device_index)
    for has_post, write_aux in ((True, False), (True, True), (False, False)):
        _post_collapse_kernel(device_index, hidden, has_post, write_aux)
    coeff_mode = _mhc_coeff_mode()
    coeff_is_p2, coeff_prepack = _mhc_coeff_p2_flags(coeff_mode)
    coeff_bf16_1x = _mhc_coeff_p2_bf16_1x(coeff_mode)
    coeff_atomic, coeff_slice, _ = _mhc_coeff_plan(device_index, hidden, 1)
    if coeff_atomic:
        if coeff_is_p2:
            _accum_buf_p2(device_index)
            _counters_p2(device_index)
        else:
            _accum_buf(device_index)
    pdl_flags = (False, True) if envs.VLLM_DSV41_MHC_COEFF_PDL else (False,)
    p2_slices = (
        tuple(s for s in _mhc_coeff_p2_slices(coeff_mode) if hidden % s == 0)
        if coeff_atomic and coeff_is_p2
        else ()
    )
    for has_post in (True, False):
        if _uses_mma(HC, hidden):
            if coeff_atomic and coeff_is_p2:
                for p2_slice in p2_slices:
                    for use_pdl in pdl_flags:
                        _coefficients_mma_p2_kernel(
                            device_index,
                            hidden,
                            has_post,
                            p2_slice,
                            coeff_prepack,
                            use_pdl,
                            coeff_bf16_1x,
                        )
                        if coeff_prepack:
                            # Unpacked fallback kernel for capture-time cache misses.
                            fb_slice = MMA_SLICE if p2_slice == 256 else p2_slice
                            _coefficients_mma_p2_kernel(
                                device_index,
                                hidden,
                                has_post,
                                fb_slice,
                                False,
                                use_pdl,
                                False,
                            )
            elif coeff_atomic:
                _coefficients_mma_atomic_kernel(
                    device_index, hidden, has_post, coeff_slice
                )
            else:
                _coefficients_mma_kernel(
                    device_index, hidden, has_post, _mma_slice(device_index, hidden)
                )
        else:
            _coefficients_kernel(device_index, hidden, HC, has_post)
    _coefficients_kernel(device_index, hidden, 1, False)
    if current_platform.is_cuda() and current_platform.is_device_capability_family(120):
        for has_post, write_aux in ((True, False), (True, True), (False, False)):
            _post_collapse_kernel(
                device_index, hidden, has_post, write_aux, vecs_per_thread=2
            )
        if envs.VLLM_DSV41_MHC_FUSE_MXFP8:
            for has_post, write_aux, qmode in (
                (True, False, QUANT_B12X_SWIZZLED),
                (True, True, QUANT_B12X_SWIZZLED),
                (False, False, QUANT_B12X_SWIZZLED),
                (True, False, QUANT_HUMMING_COMPACT),
            ):
                _post_collapse_kernel(
                    device_index,
                    hidden,
                    has_post,
                    write_aux,
                    quant_mode=qmode,
                )
                if envs.VLLM_PREFILL_QUANT_FUSION and (
                    envs.VLLM_DSV41_PREFILL_MHC_MXFP8
                    or envs.VLLM_DSV41_DECODE_MHC_POST_V2_MXFP8
                ):
                    _post_collapse_kernel(
                        device_index,
                        hidden,
                        has_post,
                        write_aux,
                        vecs_per_thread=2,
                        quant_mode=qmode,
                    )
        _stats_finish_kernel(device_index)
        if _mhc_post_v2_prefetch_enabled() or _mhc_post_v2_prefetch_full_m_enabled():
            if hidden % (2 * VEC * 32) == 0:
                write_aux_modes = (
                    (False, True)
                    if _mhc_post_v2_prefetch_full_m_enabled()
                    else (False,)
                )
                for wa in write_aux_modes:
                    _post_collapse_v2_prefetch_kernel(
                        device_index, hidden, QUANT_NONE, wa
                    )
                    if envs.VLLM_DSV41_MHC_FUSE_MXFP8:
                        _post_collapse_v2_prefetch_kernel(
                            device_index, hidden, QUANT_B12X_SWIZZLED, wa
                        )
                        _post_collapse_v2_prefetch_kernel(
                            device_index, hidden, QUANT_HUMMING_COMPACT, wa
                        )
            if _mhc_post_v2_prefetch_enabled():
                _stats_finish_v2_kernel(device_index)
        if _mhc_post_cute_enabled() and hidden % (2 * VEC * 32) == 0:
            for wa in (False, True):
                _post_only_v2_prefetch_kernel(device_index, hidden, wa)
        if envs.VLLM_DSV41_FUSED_FINAL_MHC_NORM and hidden % (2 * VEC * 32) == 0:
            for wa in (False, True):
                _post_collapse_v2_prefetch_kernel(
                    device_index,
                    hidden,
                    QUANT_NONE,
                    wa,
                    write_residual=False,
                )
        prenorm_mode = _prefill_mhc_prenorm_mode()
        if prenorm_mode != "off" and hidden % (2 * VEC * 32) == 0:
            if prenorm_mode in ("fused", "fused_hilo"):
                _prenorm_accum_buf(device_index)
                _collapsed_scratch_buf(device_index, hidden)
                bf16_1x = prenorm_mode == "fused"
                collapse_opt = _prefill_mhc_collapse_opt_enabled()
                for wa in (False, True):
                    _post_prenorm_fused_mma_launcher(
                        device_index, hidden, wa, MMA_SLICE, bf16_1x, collapse_opt
                    )
                _collapse_norm_stats_finish_launcher(
                    device_index, hidden, QUANT_NONE, collapse_opt
                )
                if envs.VLLM_DSV41_MHC_FUSE_MXFP8:
                    _collapse_norm_stats_finish_launcher(
                        device_index, hidden, QUANT_B12X_SWIZZLED, collapse_opt
                    )
                    _collapse_norm_stats_finish_launcher(
                        device_index, hidden, QUANT_HUMMING_COMPACT, collapse_opt
                    )
            _accum_buf_p2(device_index)
            _counters_p2(device_index)
            _coefficients_mma_p2_pdl_launcher(device_index, hidden, MMA_SLICE)
        if envs.VLLM_DSV41_FUSE_WAVE_COMBINE_MHC and hidden % (2 * VEC * 32) == 0:
            unchain_raw = envs.VLLM_FLASHINFER_RDMA_UNCHAIN_COMBINE.strip().lower()
            extras_counts = (
                (1, 2)
                if unchain_raw not in ("", "0", "false", "no", "off")
                else (1,)
            )
            collapse_opt = _prefill_mhc_collapse_opt_enabled()
            for n_ex in extras_counts:
                for wa in (False, True):
                    _post_collapse_v2_prefetch_extras_kernel(
                        device_index, hidden, n_ex, QUANT_NONE, wa
                    )
                    if envs.VLLM_DSV41_MHC_FUSE_MXFP8:
                        _post_collapse_v2_prefetch_extras_kernel(
                            device_index, hidden, n_ex, QUANT_B12X_SWIZZLED, wa
                        )
                    if _mhc_post_cute_enabled():
                        _post_only_v2_prefetch_extras_kernel(
                            device_index, hidden, n_ex, wa
                        )
                    if envs.VLLM_DSV41_FUSED_FINAL_MHC_NORM:
                        _post_collapse_v2_prefetch_extras_kernel(
                            device_index,
                            hidden,
                            n_ex,
                            QUANT_NONE,
                            wa,
                            write_residual=False,
                        )
                    if prenorm_mode in ("fused", "fused_hilo"):
                        _post_prenorm_fused_mma_extras_launcher(
                            device_index,
                            hidden,
                            n_ex,
                            wa,
                            MMA_SLICE,
                            prenorm_mode == "fused",
                            collapse_opt,
                        )


def mhc_stats_finish(
    mixes: torch.Tensor,
    sqrsum: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    rms_numel: int,
    *,
    post: torch.Tensor | None = None,
    comb: torch.Tensor | None = None,
    pre: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduce `[n_splits, rows, 24]` projection partials and `[n_splits, rows]`
    sums of squares into `(post, comb, pre)` mixes (`[rows, 4]`,
    `[rows, 4, 4]`, `[rows, 4]`, FP32)."""
    n_splits, rows, mix_dim = mixes.shape
    assert mix_dim == MIXES and mixes.dtype == torch.float32 and mixes.is_contiguous()
    assert sqrsum.shape == (n_splits, rows) and sqrsum.dtype == torch.float32
    assert sqrsum.is_contiguous()
    assert hc_scale.is_contiguous() and hc_base.is_contiguous()
    device = mixes.device
    if post is None:
        post = torch.empty((rows, HC), dtype=torch.float32, device=device)
    else:
        assert (
            post.shape == (rows, HC)
            and post.dtype == torch.float32
            and post.device == device
            and post.is_contiguous()
        )
    if comb is None:
        comb = torch.empty((rows, HC, HC), dtype=torch.float32, device=device)
    else:
        assert (
            comb.shape == (rows, HC, HC)
            and comb.dtype == torch.float32
            and comb.device == device
            and comb.is_contiguous()
        )
    if pre is None:
        pre = torch.empty((rows, HC), dtype=torch.float32, device=device)
    else:
        assert (
            pre.shape == (rows, HC)
            and pre.dtype == torch.float32
            and pre.device == device
            and pre.is_contiguous()
        )
    if rows == 0:
        return post, comb, pre
    sf_kernel = (
        _stats_finish_v2_kernel(device.index)
        if _mhc_post_v2_prefetch_enabled()
        else _stats_finish_kernel(device.index)
    )
    sf_kernel(
        Int64(mixes.data_ptr()),
        Int64(sqrsum.data_ptr()),
        Int64(hc_scale.data_ptr()),
        Int64(hc_base.data_ptr()),
        Int64(post.data_ptr()),
        Int64(comb.data_ptr()),
        Int64(pre.data_ptr()),
        Int32(rows),
        Int32(n_splits),
        Int32(rms_numel),
        Float32(rms_eps),
        Float32(hc_pre_eps),
        Float32(hc_sinkhorn_eps),
        Float32(hc_post_mult_value),
        Int32(sinkhorn_repeat),
        current_cu_stream(),
    )
    return post, comb, pre


def mhc_post_collapse(
    x: torch.Tensor | None,
    residual: torch.Tensor,
    post_mix: torch.Tensor | None,
    comb_mix: torch.Tensor | None,
    pre_mix: torch.Tensor | None,
    norm_weight: torch.Tensor,
    norm_eps: float,
    write_aux: bool = False,
    *,
    vecs_per_thread: int | None = None,
    residual_out: torch.Tensor | None = None,
    layer_input: torch.Tensor | None = None,
    aux: torch.Tensor | None = None,
    mxfp8_mode: int = QUANT_NONE,
    mxfp8_out: (
        list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]] | None
    ) = None,
    mxfp8_codes_out: torch.Tensor | None = None,
    mxfp8_scales_compact_out: torch.Tensor | None = None,
    mxfp8_scales_swizzled_out: torch.Tensor | None = None,
    mxfp8_pad_rows: int = 0,
    x_extras: tuple[torch.Tensor, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`reference.mhc_post_collapse` on the GPU.

    With `x` the streams are first post-mixed (`post_mix` `[rows, 4]`,
    `comb_mix` `[rows, 4, 4]`); `pre_mix` None selects stream zero.
    Returns the streams (new, or `residual` itself without `x`), the
    normalized layer input and the stream mean (empty without
    `write_aux`).
    """
    rows, hc, hidden = residual.shape
    assert hc == HC and residual.dtype == torch.bfloat16 and residual.is_contiguous()
    assert norm_weight.dtype == torch.bfloat16 and norm_weight.is_contiguous()
    device = residual.device
    has_post = x is not None
    out = residual
    if x is not None:
        assert post_mix is not None and comb_mix is not None
        assert x.shape == (rows, hidden) and x.dtype == torch.bfloat16
        assert (
            x.is_contiguous() and post_mix.is_contiguous() and comb_mix.is_contiguous()
        )
        assert post_mix.dtype == comb_mix.dtype == torch.float32
        if residual_out is None:
            out = torch.empty_like(residual)
        else:
            assert (
                residual_out.shape == residual.shape
                and residual_out.dtype == torch.bfloat16
                and residual_out.device == device
                and residual_out.is_contiguous()
            )
            out = residual_out
    if pre_mix is None:
        pre, pre_stride = _select_first_stream(device.index), 0
    else:
        assert pre_mix.shape == (rows, HC) and pre_mix.dtype == torch.float32
        assert pre_mix.is_contiguous()
        pre, pre_stride = pre_mix, HC
    if layer_input is None:
        layer_input = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    else:
        assert (
            layer_input.shape == (rows, hidden)
            and layer_input.dtype == torch.bfloat16
            and layer_input.device == device
            and layer_input.is_contiguous()
        )
    if aux is None:
        aux = torch.empty(
            (rows if write_aux else 0, hidden), dtype=torch.bfloat16, device=device
        )
    else:
        assert (
            aux.shape == (rows if write_aux else 0, hidden)
            and aux.dtype == torch.bfloat16
            and aux.device == device
            and aux.is_contiguous()
        )
    # D21-2: Gate PostCollapseV2Prefetch (REG:78, 2 CTA/SM, 0 spill) for
    # M <= 256 and M >= 1024 (keeping v1 at 256 < M < 1024 to avoid M=384
    # cold delta) and for explicit vecs_per_thread=2 Prefill calls.
    use_v2_pf_edge_m = (
        _mhc_post_v2_prefetch_enabled()
        and has_post
        and not write_aux
        and hidden % (2 * VEC * 32) == 0
        and (
            vecs_per_thread == 2
            or (vecs_per_thread is None and (rows <= 256 or rows >= 1024))
        )
    )
    # D23-W1: Close the 256 < M < 1024 V1 fallback hole on 156-SM GreenCtx
    # (3D EP24 Decode) and enable register-mean write_aux=True for
    # M <= 64 or M >= 160 (avoiding the 1-wave M=128 warm regression).
    use_v2_pf_full_m = (
        _mhc_post_v2_prefetch_full_m_enabled()
        and has_post
        and hidden % (2 * VEC * 32) == 0
        and (
            vecs_per_thread == 2
            or (
                vecs_per_thread is None and (not write_aux or rows <= 64 or rows >= 160)
            )
        )
    )
    use_v2_pf = use_v2_pf_edge_m or use_v2_pf_full_m
    if x_extras:
        assert has_post and x is not None and hidden % (2 * VEC * 32) == 0
        use_v2_pf = True
        vecs_per_thread = 2
    if vecs_per_thread is None:
        if use_v2_pf:
            vecs_per_thread = 2
        else:
            use_v2_sm120 = (
                current_platform.is_cuda()
                and current_platform.is_device_capability_family(120)
                and hidden % (2 * VEC * 32) == 0
                and rows >= _post_v2_unquant_min_rows()
                and envs.VLLM_PREFILL_QUANT_FUSION
                and (
                    envs.VLLM_DSV41_MHC_POST_V2_UNQUANT_2CTA
                    if mxfp8_mode == QUANT_NONE
                    else envs.VLLM_DSV41_DECODE_MHC_POST_V2_MXFP8
                )
            )
            vecs_per_thread = 2 if use_v2_sm120 else 1
    mxfp8_codes: torch.Tensor | None = None
    mxfp8_scales_compact: torch.Tensor | None = None
    mxfp8_scales_swizzled: torch.Tensor | None = None
    resolved_pad_rows = rows
    if mxfp8_mode != QUANT_NONE:
        assert vecs_per_thread in (1, 2) and hidden % 128 == 0
        resolved_pad_rows = max(rows, int(mxfp8_pad_rows))
        if mxfp8_codes_out is None:
            mxfp8_codes = torch.empty(
                (resolved_pad_rows, hidden), dtype=torch.float8_e4m3fn, device=device
            )
        else:
            assert (
                mxfp8_codes_out.ndim == 2
                and mxfp8_codes_out.shape[0] >= resolved_pad_rows
                and mxfp8_codes_out.shape[1] == hidden
                and mxfp8_codes_out.dtype == torch.float8_e4m3fn
                and mxfp8_codes_out.device == device
                and mxfp8_codes_out.is_contiguous()
            )
            mxfp8_codes = mxfp8_codes_out
        if mxfp8_mode == QUANT_HUMMING_COMPACT:
            if mxfp8_scales_compact_out is None:
                mxfp8_scales_compact = torch.empty(
                    (rows, hidden // 32), dtype=torch.uint8, device=device
                )
            else:
                assert (
                    mxfp8_scales_compact_out.shape == (rows, hidden // 32)
                    and mxfp8_scales_compact_out.dtype == torch.uint8
                    and mxfp8_scales_compact_out.device == device
                    and mxfp8_scales_compact_out.is_contiguous()
                )
                mxfp8_scales_compact = mxfp8_scales_compact_out
        req_swiz_bytes = _mxfp8_scale_bytes(rows, hidden) if rows > 0 else 0
        if mxfp8_scales_swizzled_out is None:
            mxfp8_scales_swizzled = torch.empty(
                (req_swiz_bytes,), dtype=torch.uint8, device=device
            )
        else:
            assert (
                mxfp8_scales_swizzled_out.ndim == 1
                and mxfp8_scales_swizzled_out.numel() >= req_swiz_bytes
                and mxfp8_scales_swizzled_out.dtype == torch.uint8
                and mxfp8_scales_swizzled_out.device == device
                and mxfp8_scales_swizzled_out.is_contiguous()
            )
            mxfp8_scales_swizzled = mxfp8_scales_swizzled_out
        if mxfp8_out is not None:
            mxfp8_out.append(
                (
                    mxfp8_codes[:rows],
                    mxfp8_scales_compact,
                    mxfp8_scales_swizzled,
                )
            )
    if rows == 0:
        return out, layer_input, aux
    if x_extras:
        assert x is not None
        n_ex, x1_ptr, x2_ptr = _validate_x_extras(x, x_extras)
        _post_collapse_v2_prefetch_extras_kernel(
            device.index, hidden, n_ex, mxfp8_mode, write_aux
        )(
            _address(x),
            Int64(x1_ptr),
            Int64(x2_ptr),
            Int64(residual.data_ptr()),
            _address(post_mix),
            _address(comb_mix),
            Int64(pre.data_ptr()),
            Int32(pre_stride),
            Int64(norm_weight.data_ptr()),
            Int64(out.data_ptr()),
            Int64(layer_input.data_ptr()),
            Int64(aux.data_ptr()),
            _address(mxfp8_codes),
            _address(mxfp8_scales_compact),
            _address(mxfp8_scales_swizzled),
            Int32(rows),
            Int32(resolved_pad_rows),
            Float32(norm_eps),
            current_cu_stream(),
        )
    elif use_v2_pf:
        _post_collapse_v2_prefetch_kernel(device.index, hidden, mxfp8_mode, write_aux)(
            _address(x),
            Int64(residual.data_ptr()),
            _address(post_mix),
            _address(comb_mix),
            Int64(pre.data_ptr()),
            Int32(pre_stride),
            Int64(norm_weight.data_ptr()),
            Int64(out.data_ptr()),
            Int64(layer_input.data_ptr()),
            Int64(aux.data_ptr()),
            _address(mxfp8_codes),
            _address(mxfp8_scales_compact),
            _address(mxfp8_scales_swizzled),
            Int32(rows),
            Int32(resolved_pad_rows),
            Float32(norm_eps),
            current_cu_stream(),
        )
    else:
        _post_collapse_kernel(
            device.index, hidden, has_post, write_aux, vecs_per_thread, mxfp8_mode
        )(
            _address(x),
            Int64(residual.data_ptr()),
            _address(post_mix),
            _address(comb_mix),
            Int64(pre.data_ptr()),
            Int32(pre_stride),
            Int64(norm_weight.data_ptr()),
            Int64(out.data_ptr()),
            Int64(layer_input.data_ptr()),
            Int64(aux.data_ptr()),
            _address(mxfp8_codes),
            _address(mxfp8_scales_compact),
            _address(mxfp8_scales_swizzled),
            Int32(rows),
            Int32(resolved_pad_rows),
            Float32(norm_eps),
            current_cu_stream(),
        )
    return out, layer_input, aux


def mhc_post_only(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    *,
    write_aux: bool = False,
    residual_out: torch.Tensor | None = None,
    aux: torch.Tensor | None = None,
    x_extras: tuple[torch.Tensor, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standalone CuTe DSL mHC post-mix
    (`r'[j] = post[j] * x + sum_k comb[k, j] * r[k]`), optionally fusing the
    `r'.mean(dim=1)` aux stream output on SM120."""
    rows, hc, hidden = residual.shape
    assert hc == HC and residual.dtype == torch.bfloat16 and x.dtype == torch.bfloat16
    assert hidden % (2 * VEC * 32) == 0
    x_c = x.contiguous()
    res_c = residual.contiguous()
    post_c = post_mix.reshape(rows, HC).contiguous()
    comb_c = comb_mix.contiguous()
    assert x_c.shape == (rows, hidden)
    assert post_c.dtype == comb_c.dtype == torch.float32
    device = res_c.device
    if residual_out is None:
        out = torch.empty_like(res_c)
    else:
        assert (
            residual_out.shape == res_c.shape
            and residual_out.dtype == torch.bfloat16
            and residual_out.device == device
            and residual_out.is_contiguous()
        )
        out = residual_out
    if aux is None:
        aux = torch.empty(
            (rows if write_aux else 0, hidden), dtype=torch.bfloat16, device=device
        )
    else:
        assert (
            aux.shape == (rows if write_aux else 0, hidden)
            and aux.dtype == torch.bfloat16
            and aux.device == device
            and aux.is_contiguous()
        )
    if rows == 0:
        return out, aux
    if x_extras:
        n_ex, x1_ptr, x2_ptr = _validate_x_extras(x_c, x_extras)
        _post_only_v2_prefetch_extras_kernel(device.index, hidden, n_ex, write_aux)(
            Int64(x_c.data_ptr()),
            Int64(x1_ptr),
            Int64(x2_ptr),
            Int64(res_c.data_ptr()),
            Int64(post_c.data_ptr()),
            Int64(comb_c.data_ptr()),
            Int64(out.data_ptr()),
            _address(aux),
            Int32(rows),
            current_cu_stream(),
        )
    else:
        _post_only_v2_prefetch_kernel(device.index, hidden, write_aux)(
            Int64(x_c.data_ptr()),
            Int64(res_c.data_ptr()),
            Int64(post_c.data_ptr()),
            Int64(comb_c.data_ptr()),
            Int64(out.data_ptr()),
            _address(aux),
            Int32(rows),
            current_cu_stream(),
        )
    return out, aux


def mhc_post_collapse_norm_final(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    *,
    write_aux: bool = False,
    out: torch.Tensor | None = None,
    aux: torch.Tensor | None = None,
    x_extras: tuple[torch.Tensor, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    """D28-B SM120 single-kernel final `mhc_post + hc_collapse + RMSNorm`
    (`PostCollapseV2Prefetch(write_residual=False)`).

    Skips allocating and writing the dead `[rows, 4, hidden]` post-mixed
    residual tensor and eliminates the separate `hc_collapse_triton` and
    `RMSNorm` launches (~100 KiB/token DRAM saved). Optionally emits the
    `r'.mean(dim=1)` aux stream in the same pass when `write_aux=True`.
    """
    rows, hc, hidden = residual.shape
    assert hc == HC and residual.dtype == torch.bfloat16 and x.dtype == torch.bfloat16
    assert norm_weight.dtype == torch.bfloat16 and norm_weight.shape == (hidden,)
    assert hidden % (2 * VEC * 32) == 0
    x_c = x.contiguous()
    res_c = residual.contiguous()
    post_c = post_mix.reshape(rows, HC).contiguous()
    comb_c = comb_mix.contiguous()
    pre_c = pre_mix.reshape(rows, HC).contiguous()
    w_c = norm_weight.contiguous()
    assert x_c.shape == (rows, hidden)
    assert post_c.dtype == comb_c.dtype == pre_c.dtype == torch.float32
    device = res_c.device
    if out is None:
        out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    else:
        assert (
            out.shape == (rows, hidden)
            and out.dtype == torch.bfloat16
            and out.device == device
            and out.is_contiguous()
        )
    if aux is None:
        aux = torch.empty(
            (rows if write_aux else 0, hidden), dtype=torch.bfloat16, device=device
        )
    else:
        assert (
            aux.shape == (rows if write_aux else 0, hidden)
            and aux.dtype == torch.bfloat16
            and aux.device == device
            and aux.is_contiguous()
        )
    if rows == 0:
        return out, aux
    if x_extras:
        n_ex, x1_ptr, x2_ptr = _validate_x_extras(x_c, x_extras)
        _post_collapse_v2_prefetch_extras_kernel(
            device.index,
            hidden,
            n_ex,
            QUANT_NONE,
            write_aux,
            write_residual=False,
        )(
            Int64(x_c.data_ptr()),
            Int64(x1_ptr),
            Int64(x2_ptr),
            Int64(res_c.data_ptr()),
            Int64(post_c.data_ptr()),
            Int64(comb_c.data_ptr()),
            Int64(pre_c.data_ptr()),
            Int32(HC),
            Int64(w_c.data_ptr()),
            Int64(0),
            Int64(out.data_ptr()),
            _address(aux),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(rows),
            Int32(rows),
            Float32(norm_eps),
            current_cu_stream(),
        )
    else:
        _post_collapse_v2_prefetch_kernel(
            device.index,
            hidden,
            QUANT_NONE,
            write_aux,
            write_residual=False,
        )(
            Int64(x_c.data_ptr()),
            Int64(res_c.data_ptr()),
            Int64(post_c.data_ptr()),
            Int64(comb_c.data_ptr()),
            Int64(pre_c.data_ptr()),
            Int32(HC),
            Int64(w_c.data_ptr()),
            Int64(0),
            Int64(out.data_ptr()),
            _address(aux),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(rows),
            Int32(rows),
            Float32(norm_eps),
            current_cu_stream(),
        )
    return out, aux


def mhc_coefficients(
    x: torch.Tensor | None,
    residual: torch.Tensor,
    post_mix: torch.Tensor | None,
    comb_mix: torch.Tensor | None,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    *,
    stream: torch.cuda.Stream | None = None,
    max_m_tiles: int | None = None,
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    partials: torch.Tensor | None = None,
    wait_event: torch.cuda.Event | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`reference.mhc_coefficients` on the GPU: the post-, comb- and
    pre-mix `[rows, 4]`, `[rows, 4, 4]`, `[rows, 4]` (FP32).

    `residual` is `[rows, 4, hidden]` or, for a projection of one
    hidden-wide row, `[rows, hidden]`; with `x` the streams are first
    post-mixed as in `mhc_post_collapse`. With `stream` the kernel runs
    there after the work queued so far on the current stream (or after
    `wait_event` when supplied); the outputs are allocated on the current
    stream, which must wait for `stream` before reading them.
    """
    rows = residual.shape[0]
    hidden = residual.shape[-1]
    streams = residual.shape[1] if residual.dim() == 3 else 1
    width = streams * hidden
    device = residual.device
    has_post = x is not None
    assert residual.dtype == torch.bfloat16 and residual.is_contiguous()
    assert fn.shape == (MIXES, width) and fn.dtype == torch.float32
    assert fn.is_contiguous()
    assert hc_scale.is_contiguous() and hc_base.is_contiguous()
    if x is not None:
        assert post_mix is not None and comb_mix is not None
        assert x.shape == (rows, hidden) and x.is_contiguous()
        assert post_mix.is_contiguous() and comb_mix.is_contiguous()
    if out is None:
        post = torch.empty((rows, HC), dtype=torch.float32, device=device)
        comb = torch.empty((rows, HC, HC), dtype=torch.float32, device=device)
        pre = torch.empty((rows, HC), dtype=torch.float32, device=device)
    else:
        post, comb, pre = out
        assert (
            post.shape == (rows, HC)
            and comb.shape == (rows, HC, HC)
            and pre.shape == (rows, HC)
            and post.dtype == comb.dtype == pre.dtype == torch.float32
            and post.device == comb.device == pre.device == device
            and post.is_contiguous()
            and comb.is_contiguous()
            and pre.is_contiguous()
        )
    if rows == 0:
        return post, comb, pre
    assert rows <= MAX_ROWS
    groups = (rows + ROW_GROUP - 1) // ROW_GROUP
    mma = _uses_mma(streams, hidden)
    coeff_mode = _mhc_coeff_mode() if mma else "off"
    coeff_is_p2, coeff_prepack = _mhc_coeff_p2_flags(coeff_mode)
    coeff_bf16_1x = _mhc_coeff_p2_bf16_1x(coeff_mode)
    coeff_atomic, coeff_slice, coeff_m_tiles = (
        _mhc_coeff_plan(
            device.index,
            hidden,
            groups,
            max_m_tiles_override=max_m_tiles,
        )
        if mma
        else (False, 0, 0)
    )
    fn_packed: torch.Tensor | None = None
    fn_newly_packed = False
    if coeff_atomic and coeff_is_p2 and coeff_prepack:
        packer = _get_or_pack_mhc_fn_bf16 if coeff_bf16_1x else _get_or_pack_mhc_fn
        fn_packed, fn_newly_packed = packer(fn, coeff_slice)
        if fn_newly_packed and _mhc_coeff_p2_is_auto(coeff_mode):
            # Populate all dynamic slice widths eagerly on the first eager call
            # so subsequent CUDA-graph captures across every bucket hit cache.
            for other_slice in _mhc_coeff_p2_slices(coeff_mode):
                if other_slice != coeff_slice and hidden % other_slice == 0:
                    packer(fn, other_slice)
        if fn_packed is None:
            # Capture-time cache miss: fall back to unpacked P2 without allocating.
            coeff_prepack = False
            coeff_bf16_1x = False
            if coeff_slice == 256:
                coeff_slice = MMA_SLICE
                fb_target = max(1, min(4, groups))
                fb_per_tile = (groups + fb_target - 1) // fb_target
                coeff_m_tiles = (groups + fb_per_tile - 1) // fb_per_tile
    slice_cols = (
        coeff_slice
        if coeff_slice > 0
        else (_mma_slice(device.index, hidden) if mma else SLICE)
    )
    ctas = hidden // slice_cols
    if not coeff_atomic:
        if partials is None:
            partials = torch.empty(
                (groups, ctas, ROW_GROUP, STATS), dtype=torch.float32, device=device
            )
        else:
            assert (
                partials.shape == (groups, ctas, ROW_GROUP, STATS)
                and partials.dtype == torch.float32
                and partials.device == device
                and partials.is_contiguous()
            )
    cu_stream = current_cu_stream()
    if stream is not None:
        if wait_event is not None:
            stream.wait_event(wait_event)
            if fn_newly_packed:
                stream.wait_stream(torch.cuda.current_stream())
        else:
            stream.wait_stream(torch.cuda.current_stream())
        cu_stream = cuda.CUstream(stream.cuda_stream)
        # The caching allocator must not hand these to the current stream
        # before the side stream is done with them.
        for tensor in (x, residual, post_mix, comb_mix, partials, fn_packed):
            if tensor is not None:
                tensor.record_stream(stream)
    if mma:
        if coeff_slice > 0:
            m_tiles = coeff_m_tiles
        else:
            m_tiles = _mma_m_tiles(device.index, hidden, slice_cols, groups)
            if stream is not None:
                side_cap = (
                    max_m_tiles
                    if max_m_tiles is not None
                    else envs.VLLM_DSV41_MHC_SIDE_MAX_M_TILES
                )
                if side_cap > 0 and m_tiles > side_cap:
                    max_per_tile = (groups + side_cap - 1) // side_cap
                    m_tiles = (groups + max_per_tile - 1) // max_per_tile
        if coeff_atomic and coeff_is_p2:
            fn_arg = fn_packed if (coeff_prepack and fn_packed is not None) else fn
            use_pdl = stream is None and envs.VLLM_DSV41_MHC_COEFF_PDL
            _coefficients_mma_p2_kernel(
                device.index,
                hidden,
                has_post,
                slice_cols,
                coeff_prepack,
                use_pdl,
                coeff_bf16_1x,
            )(
                _address(x),
                Int64(residual.data_ptr()),
                _address(post_mix),
                _address(comb_mix),
                Int64(fn_arg.data_ptr()),
                Int64(hc_scale.data_ptr()),
                Int64(hc_base.data_ptr()),
                Int64(post.data_ptr()),
                Int64(comb.data_ptr()),
                Int64(pre.data_ptr()),
                Int64(_accum_buf_p2(device.index).data_ptr()),
                Int64(_counters_p2(device.index).data_ptr()),
                Int32(rows),
                Int32(m_tiles),
                Float32(rms_eps),
                Float32(hc_pre_eps),
                Float32(hc_sinkhorn_eps),
                Float32(hc_post_mult_value),
                Int32(sinkhorn_repeat),
                cu_stream,
            )
        elif coeff_atomic:
            _coefficients_mma_atomic_kernel(device.index, hidden, has_post, slice_cols)(
                _address(x),
                Int64(residual.data_ptr()),
                _address(post_mix),
                _address(comb_mix),
                Int64(fn.data_ptr()),
                Int64(hc_scale.data_ptr()),
                Int64(hc_base.data_ptr()),
                Int64(post.data_ptr()),
                Int64(comb.data_ptr()),
                Int64(pre.data_ptr()),
                Int64(_accum_buf(device.index).data_ptr()),
                Int64(_counters(device.index).data_ptr()),
                Int32(rows),
                Int32(m_tiles),
                Float32(rms_eps),
                Float32(hc_pre_eps),
                Float32(hc_sinkhorn_eps),
                Float32(hc_post_mult_value),
                Int32(sinkhorn_repeat),
                cu_stream,
            )
        else:
            _coefficients_mma_kernel(device.index, hidden, has_post, slice_cols)(
                _address(x),
                Int64(residual.data_ptr()),
                _address(post_mix),
                _address(comb_mix),
                Int64(fn.data_ptr()),
                Int64(hc_scale.data_ptr()),
                Int64(hc_base.data_ptr()),
                Int64(post.data_ptr()),
                Int64(comb.data_ptr()),
                Int64(pre.data_ptr()),
                Int64(partials.data_ptr()),
                Int64(_counters(device.index).data_ptr()),
                Int32(rows),
                Int32(m_tiles),
                Float32(rms_eps),
                Float32(hc_pre_eps),
                Float32(hc_sinkhorn_eps),
                Float32(hc_post_mult_value),
                Int32(sinkhorn_repeat),
                cu_stream,
            )
    else:
        _coefficients_kernel(device.index, hidden, streams, has_post)(
            _address(x),
            Int64(residual.data_ptr()),
            _address(post_mix),
            _address(comb_mix),
            Int64(fn.data_ptr()),
            Int64(hc_scale.data_ptr()),
            Int64(hc_base.data_ptr()),
            Int64(post.data_ptr()),
            Int64(comb.data_ptr()),
            Int64(pre.data_ptr()),
            Int64(partials.data_ptr()),
            Int64(_counters(device.index).data_ptr()),
            Int32(rows),
            Float32(rms_eps),
            Float32(hc_pre_eps),
            Float32(hc_sinkhorn_eps),
            Float32(hc_post_mult_value),
            Int32(sinkhorn_repeat),
            cu_stream,
        )
    return post, comb, pre


def mhc_post_pre(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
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
    *,
    stream: torch.cuda.Stream | None = None,
    defer_coefficients_out: (
        list[Callable[[torch.cuda.Event | None], None]] | None
    ) = None,
    inplace_residual: bool = False,
    mxfp8_mode: int = QUANT_NONE,
    mxfp8_out: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]]
    | None = None,
    x_extras: tuple[torch.Tensor, ...] = (),
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """A boundary between sublayers: `mhc_post_collapse` and
    `mhc_coefficients` of the sublayer output `x`.

    Returns, as the stock fused post + pre op does, the new streams, the
    post-, comb-mix `[rows, 4, 1]`, `[rows, 4, 4]`, the layer input, the
    next pre-mix and the stream mean (empty without `capture_aux`). With
    `stream` the coefficients run there, concurrently with whatever follows
    `PostCollapse`; join `stream` before reading them.
    """
    rows = x.shape[0]
    x = x.contiguous()
    post_mix = post_mix.reshape(rows, HC).contiguous()
    use_post_first = stream is None or (
        envs.VLLM_DSV41_MHC_ASYNC_POST_FIRST
        and (
            defer_coefficients_out is not None
            or rows >= envs.VLLM_DSV41_MHC_ASYNC_POST_FIRST_MIN_ROWS
        )
    )
    if use_post_first:
        # Run PostCollapse first on the caller stream (uncontended, preserving
        # PDL), then let mhc_coefficients(has_post=False) read the L2-hot
        # post-mixed `streams` without recomputing the 4x4 post-mix.
        x_extras_kw: dict[str, tuple[torch.Tensor, ...]] = (
            {"x_extras": x_extras} if x_extras else {}
        )
        use_inplace = (
            inplace_residual
            and envs.VLLM_DSV41_MHC_INPLACE_RESIDUAL
            and residual.is_contiguous()
            and not torch.compiler.is_compiling()
        )
        prenorm_mode = (
            _prefill_mhc_prenorm_mode()
            if (
                stream is None
                and defer_coefficients_out is None
                and rows > 0
                and not _dbo_enabled()
                and current_platform.is_cuda()
                and current_platform.is_device_capability_family(120)
            )
            else "off"
        )
        if (
            prenorm_mode in ("fused", "fused_hilo")
            and FUSED_MIN_ROWS_SINGLE_CHUNK <= rows <= _fused_max_rows()
            and residual.ndim == 3
            and residual.shape[1] == HC
            and residual.shape[-1] % (2 * VEC * 32) == 0
        ):
            fused_res = mhc_post_pre_fused(
                x,
                residual,
                post_mix,
                comb_mix,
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
                bf16_1x=(prenorm_mode == "fused"),
                residual_out=residual if use_inplace else None,
                mxfp8_mode=mxfp8_mode,
                mxfp8_out=mxfp8_out,
                **x_extras_kw,
            )
            if fused_res is not None:
                return fused_res
        fallback_inplace = use_inplace and (
            stream is not None
            or _mhc_post_v2_prefetch_enabled()
            or _mhc_post_v2_prefetch_full_m_enabled()
            or bool(x_extras)
        )
        streams, layer_input, aux = mhc_post_collapse(
            x,
            residual,
            post_mix,
            comb_mix,
            pre_mix,
            norm_weight,
            norm_eps,
            capture_aux,
            residual_out=residual if fallback_inplace else None,
            mxfp8_mode=mxfp8_mode,
            mxfp8_out=mxfp8_out,
            **x_extras_kw,
        )
        if (
            prenorm_mode == "tail_p2"
            and rows <= TAIL_P2_MAX_ROWS
            and streams.ndim == 3
            and streams.shape[1] == HC
            and streams.shape[-1] % MMA_SLICE == 0
        ):
            pdl_res = mhc_prenorm_mma_pdl(
                streams,
                fn,
                hc_scale,
                hc_base,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
            )
            if pdl_res is not None:
                post, comb, pre = pdl_res
                return streams, post.unsqueeze(-1), comb, layer_input, pre, aux
        if stream is not None and defer_coefficients_out is not None and rows > 0:
            hidden = streams.shape[-1]
            device = streams.device
            post = torch.empty((rows, HC), dtype=torch.float32, device=device)
            comb = torch.empty((rows, HC, HC), dtype=torch.float32, device=device)
            pre = torch.empty((rows, HC), dtype=torch.float32, device=device)
            groups = (rows + ROW_GROUP - 1) // ROW_GROUP
            mma = _uses_mma(HC, hidden)
            coeff_atomic, coeff_slice, _ = (
                _mhc_coeff_plan(device.index, hidden, groups) if mma else (False, 0, 0)
            )
            if coeff_atomic:
                partials = None
            else:
                slice_cols = (
                    coeff_slice
                    if coeff_slice > 0
                    else (_mma_slice(device.index, hidden) if mma else SLICE)
                )
                ctas = hidden // slice_cols
                partials = torch.empty(
                    (groups, ctas, ROW_GROUP, STATS), dtype=torch.float32, device=device
                )
            launched = [False]

            def _launch_deferred(wait_event: torch.cuda.Event | None = None) -> None:
                if launched[0]:
                    return
                launched[0] = True
                mhc_coefficients(
                    None,
                    streams,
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
                    out=(post, comb, pre),
                    partials=partials,
                    wait_event=wait_event,
                )

            defer_coefficients_out.append(_launch_deferred)
            return streams, post.unsqueeze(-1), comb, layer_input, pre, aux
        post, comb, pre = mhc_coefficients(
            None,
            streams,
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
        return streams, post.unsqueeze(-1), comb, layer_input, pre, aux
    # Legacy order (VLLM_DSV41_MHC_ASYNC_POST_FIRST=0): queue coefficients
    # before PostCollapse so the side stream waits only for sublayer output.
    assert not x_extras, "x_extras requires use_post_first=True"
    post, comb, pre = mhc_coefficients(
        x,
        residual,
        post_mix,
        comb_mix,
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
    streams, layer_input, aux = mhc_post_collapse(
        x,
        residual,
        post_mix,
        comb_mix,
        pre_mix,
        norm_weight,
        norm_eps,
        capture_aux,
        mxfp8_mode=mxfp8_mode,
        mxfp8_out=mxfp8_out,
    )
    return streams, post.unsqueeze(-1), comb, layer_input, pre, aux


def mhc_pre(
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
    *,
    stream: torch.cuda.Stream | None = None,
    mxfp8_mode: int = QUANT_NONE,
    mxfp8_out: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]]
    | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """A boundary without a sublayer output to add: the coefficients of
    `residual` (or of the one-row projection input `x`) and its collapse
    with `pre_mix` (stream zero when None), as the stock delayed mHC pre
    op returns them: post-, comb-mix, layer input and next pre-mix."""
    if (
        stream is not None
        and envs.VLLM_DSV41_MHC_ASYNC_POST_FIRST
        and residual.shape[0] >= envs.VLLM_DSV41_MHC_ASYNC_POST_FIRST_MIN_ROWS
    ):
        _, layer_input, _ = mhc_post_collapse(
            None,
            residual,
            None,
            None,
            pre_mix,
            norm_weight,
            norm_eps,
            mxfp8_mode=mxfp8_mode,
            mxfp8_out=mxfp8_out,
        )
        post, comb, pre = mhc_coefficients(
            None,
            residual if x is None else x,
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
        return post.unsqueeze(-1), comb, layer_input, pre
    post, comb, pre = mhc_coefficients(
        None,
        residual if x is None else x,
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
    _, layer_input, _ = mhc_post_collapse(
        None,
        residual,
        None,
        None,
        pre_mix,
        norm_weight,
        norm_eps,
        mxfp8_mode=mxfp8_mode,
        mxfp8_out=mxfp8_out,
    )
    return post.unsqueeze(-1), comb, layer_input, pre
