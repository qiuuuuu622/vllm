# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
"""Entry points of the fused prefill mHC path."""

import torch
from .common import (
    HC,
    MAX_ROWS,
    MIXES,
    MMA_SLICE,
    QUANT_HUMMING_COMPACT,
    QUANT_NONE,
    ROW_GROUP,
    VEC,
    _mxfp8_scale_bytes,
)
from .kernels import (
    _fused_max_rows,
    _prenorm_accum_buf,
    _accum_buf_p2,
    _coefficients_mma_p2_pdl_launcher,
    _collapse_norm_stats_finish_launcher,
    _collapsed_scratch_buf,
    _counters_p2,
    _dbo_enabled,
    _prefill_m_tiles,
    _prefill_mhc_collapse_opt_enabled,
    _post_prenorm_fused_mma_extras_launcher,
    _post_prenorm_fused_mma_launcher,
    _select_first_stream,
    _validate_x_extras,
)
from .packing import (
    _get_or_pack_mhc_fn,
    _get_or_pack_mhc_fn_bf16,
)


def mhc_prenorm_mma_pdl(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    *,
    post: torch.Tensor | None = None,
    comb: torch.Tensor | None = None,
    pre: torch.Tensor | None = None,
    max_m_tiles: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """D26-A standalone PDL `CoefficientsMmaP2(has_post=False, prepacked=True)`.

    Returns `(post, comb, pre)` (`[rows, 4]`, `[rows, 4, 4]`, `[rows, 4]`), or
    `None` on a CUDA-graph capture-time cache miss (or under DBO) so the caller
    falls back without allocating or racing on shared scratch buffers.
    """
    if _dbo_enabled():
        return None
    rows, streams, hidden = residual.shape
    assert (
        streams == HC and residual.dtype == torch.bfloat16 and residual.is_contiguous()
    )
    assert hidden % MMA_SLICE == 0 and rows <= MAX_ROWS
    assert fn.shape == (MIXES, HC * hidden) and fn.dtype == torch.float32
    assert fn.is_contiguous() and hc_scale.is_contiguous() and hc_base.is_contiguous()
    device = residual.device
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
    fn_packed, _ = _get_or_pack_mhc_fn(fn, MMA_SLICE)
    if fn_packed is None:
        return None
    groups = (rows + ROW_GROUP - 1) // ROW_GROUP
    m_tiles = _prefill_m_tiles(
        device.index,
        hidden,
        groups,
        standalone_pdl=True,
        max_m_tiles_override=max_m_tiles,
    )
    _coefficients_mma_p2_pdl_launcher(device.index, hidden, MMA_SLICE).launch(
        0,
        residual.data_ptr(),
        0,
        0,
        fn_packed.data_ptr(),
        hc_scale.data_ptr(),
        hc_base.data_ptr(),
        post.data_ptr(),
        comb.data_ptr(),
        pre.data_ptr(),
        _accum_buf_p2(device.index).data_ptr(),
        _counters_p2(device.index).data_ptr(),
        rows,
        m_tiles,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        torch.cuda.current_stream(device).cuda_stream,
    )
    return post, comb, pre


def mhc_post_pre_fused(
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
    bf16_1x: bool = True,
    residual_out: torch.Tensor | None = None,
    post_out: torch.Tensor | None = None,
    comb_out: torch.Tensor | None = None,
    layer_out: torch.Tensor | None = None,
    pre_out: torch.Tensor | None = None,
    aux_out: torch.Tensor | None = None,
    mxfp8_mode: int = QUANT_NONE,
    mxfp8_out: (
        list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]] | None
    ) = None,
    mxfp8_codes_out: torch.Tensor | None = None,
    mxfp8_scales_compact_out: torch.Tensor | None = None,
    mxfp8_scales_swizzled_out: torch.Tensor | None = None,
    mxfp8_pad_rows: int = 0,
    max_m_tiles: int | None = None,
    x_extras: tuple[torch.Tensor, ...] = (),
) -> (
    tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]
    | None
):
    """D26-A 2-kernel SM120 Prefill mHC boundary (`PostPrenormFusedMma` +
    `CollapseNormStatsFinish`, up to `FUSED_MAX_ROWS = 1536`).

    Returns `(residual_cur, post.unsqueeze(-1), comb, layer_input, next_pre, aux)`,
    or `None` on a capture-time weight-pack miss (or under DBO) so the caller
    falls back cleanly.
    """
    if _dbo_enabled():
        return None
    rows, hc, hidden = residual.shape
    max_rows = _fused_max_rows()
    assert hc == HC and residual.dtype == torch.bfloat16 and residual.is_contiguous()
    assert hidden % (2 * VEC * 32) == 0 and rows <= max_rows
    assert x.shape == (rows, hidden) and x.dtype == torch.bfloat16 and x.is_contiguous()
    assert post_mix.dtype == comb_mix.dtype == torch.float32
    post_in = post_mix.reshape(rows, HC).contiguous()
    comb_in = comb_mix.contiguous()
    assert fn.shape == (MIXES, HC * hidden) and fn.dtype == torch.float32
    assert fn.is_contiguous() and hc_scale.is_contiguous() and hc_base.is_contiguous()
    assert norm_weight.dtype == torch.bfloat16 and norm_weight.is_contiguous()
    device = residual.device

    if rows > 0:
        if bf16_1x:
            fn_packed, _ = _get_or_pack_mhc_fn_bf16(fn, MMA_SLICE)
        else:
            fn_packed, _ = _get_or_pack_mhc_fn(fn, MMA_SLICE)
        if fn_packed is None:
            return None
    else:
        fn_packed = None

    out = residual_out if residual_out is not None else torch.empty_like(residual)
    if residual_out is not None:
        assert (
            residual_out.shape == residual.shape
            and residual_out.dtype == torch.bfloat16
            and residual_out.device == device
            and residual_out.is_contiguous()
        )
    if pre_mix is None:
        pre_in, pre_stride = _select_first_stream(device.index), 0
    else:
        assert (
            pre_mix.shape == (rows, HC)
            and pre_mix.dtype == torch.float32
            and pre_mix.is_contiguous()
        )
        pre_in, pre_stride = pre_mix, HC

    layer_input = (
        layer_out
        if layer_out is not None
        else torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    )
    if layer_out is not None:
        assert (
            layer_out.shape == (rows, hidden)
            and layer_out.dtype == torch.bfloat16
            and layer_out.device == device
            and layer_out.is_contiguous()
        )
    aux = (
        aux_out
        if aux_out is not None
        else torch.empty(
            (rows if capture_aux else 0, hidden), dtype=torch.bfloat16, device=device
        )
    )
    if aux_out is not None:
        assert (
            aux_out.shape == (rows if capture_aux else 0, hidden)
            and aux_out.dtype == torch.bfloat16
            and aux_out.device == device
            and aux_out.is_contiguous()
        )
    post = (
        post_out
        if post_out is not None
        else torch.empty((rows, HC), dtype=torch.float32, device=device)
    )
    comb = (
        comb_out
        if comb_out is not None
        else torch.empty((rows, HC, HC), dtype=torch.float32, device=device)
    )
    next_pre = (
        pre_out
        if pre_out is not None
        else torch.empty((rows, HC), dtype=torch.float32, device=device)
    )
    assert (
        post.shape == (rows, HC)
        and comb.shape == (rows, HC, HC)
        and next_pre.shape == (rows, HC)
        and post.dtype == comb.dtype == next_pre.dtype == torch.float32
        and post.is_contiguous()
        and comb.is_contiguous()
        and next_pre.is_contiguous()
    )

    mxfp8_codes: torch.Tensor | None = None
    mxfp8_scales_compact: torch.Tensor | None = None
    mxfp8_scales_swizzled: torch.Tensor | None = None
    resolved_pad_rows = rows
    if mxfp8_mode != QUANT_NONE:
        assert hidden % 128 == 0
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
                (mxfp8_codes[:rows], mxfp8_scales_compact, mxfp8_scales_swizzled)
            )
    if rows == 0:
        return out, post.unsqueeze(-1), comb, layer_input, next_pre, aux

    assert fn_packed is not None
    groups = (rows + ROW_GROUP - 1) // ROW_GROUP
    m_tiles = _prefill_m_tiles(
        device.index,
        hidden,
        groups,
        bf16_1x=bf16_1x,
        max_m_tiles_override=max_m_tiles,
    )
    collapsed = _collapsed_scratch_buf(device.index, hidden)
    accum = _prenorm_accum_buf(device.index)
    st_ptr = torch.cuda.current_stream(device).cuda_stream
    collapse_opt = _prefill_mhc_collapse_opt_enabled()
    if x_extras:
        n_ex, x1_ptr, x2_ptr = _validate_x_extras(x, x_extras)
        _post_prenorm_fused_mma_extras_launcher(
            device.index, hidden, n_ex, capture_aux, MMA_SLICE, bf16_1x, collapse_opt
        ).launch(
            x.data_ptr(),
            x1_ptr,
            x2_ptr,
            residual.data_ptr(),
            post_in.data_ptr(),
            comb_in.data_ptr(),
            pre_in.data_ptr(),
            pre_stride,
            fn_packed.data_ptr(),
            out.data_ptr(),
            collapsed.data_ptr(),
            0 if not capture_aux else aux.data_ptr(),
            accum.data_ptr(),
            rows,
            m_tiles,
            st_ptr,
        )
    else:
        _post_prenorm_fused_mma_launcher(
            device.index, hidden, capture_aux, MMA_SLICE, bf16_1x, collapse_opt
        ).launch(
            x.data_ptr(),
            residual.data_ptr(),
            post_in.data_ptr(),
            comb_in.data_ptr(),
            pre_in.data_ptr(),
            pre_stride,
            fn_packed.data_ptr(),
            out.data_ptr(),
            collapsed.data_ptr(),
            0 if not capture_aux else aux.data_ptr(),
            accum.data_ptr(),
            rows,
            m_tiles,
            st_ptr,
        )
    _collapse_norm_stats_finish_launcher(
        device.index, hidden, mxfp8_mode, collapse_opt
    ).launch(
        collapsed.data_ptr(),
        norm_weight.data_ptr(),
        accum.data_ptr(),
        hc_scale.data_ptr(),
        hc_base.data_ptr(),
        layer_input.data_ptr(),
        post.data_ptr(),
        comb.data_ptr(),
        next_pre.data_ptr(),
        0 if mxfp8_codes is None else mxfp8_codes.data_ptr(),
        0 if mxfp8_scales_compact is None else mxfp8_scales_compact.data_ptr(),
        0 if mxfp8_scales_swizzled is None else mxfp8_scales_swizzled.data_ptr(),
        rows,
        resolved_pad_rows,
        norm_eps,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        st_ptr,
    )
    return out, post.unsqueeze(-1), comb, layer_input, next_pre, aux


def mhc_post_pre_fused_range(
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
    capture_aux: bool,
    *,
    r_start: int,
    r_end: int,
    chunk: int,
    bf16_1x: bool,
    residual_out: torch.Tensor,
    post_out: torch.Tensor,
    comb_out: torch.Tensor,
    layer_out: torch.Tensor,
    pre_out: torch.Tensor,
    aux_out: torch.Tensor | None,
    mxfp8_mode: int = QUANT_NONE,
    seg_base: int = 0,
    seg_codes_buf: torch.Tensor | None = None,
    seg_compact: torch.Tensor | None = None,
    seg_swiz: torch.Tensor | None = None,
    seg_rows: int = 0,
    seg_m_pad: int = 0,
    x_extras: tuple[torch.Tensor, ...] = (),
) -> bool:
    """Zero-allocation hoisted multi-chunk launcher for D26-A Prefill ranges.

    Avoids per-chunk Python tensor slicing, env lookups, and CuTe arg boxing
    across `chunk`-sized (`1024`-row) L2 chunks. Returns `False` on a capture-
    time weight-pack miss so the caller falls back cleanly.
    """
    if r_start >= r_end:
        return True
    if _dbo_enabled():
        return False
    _, hc, hidden = residual.shape
    max_rows = _fused_max_rows()
    assert hc == HC and hidden % (2 * VEC * 32) == 0 and chunk <= max_rows
    device = residual.device
    if bf16_1x:
        fn_packed, _ = _get_or_pack_mhc_fn_bf16(fn, MMA_SLICE)
    else:
        fn_packed, _ = _get_or_pack_mhc_fn(fn, MMA_SLICE)
    if fn_packed is None:
        return False

    dev_idx = device.index
    emit_mx = (
        seg_codes_buf is not None and seg_swiz is not None and mxfp8_mode != QUANT_NONE
    )
    eff_qmode = mxfp8_mode if emit_mx else QUANT_NONE
    collapse_opt = _prefill_mhc_collapse_opt_enabled()
    if x_extras:
        n_ex, x1_base, x2_base = _validate_x_extras(x, x_extras)
        l1 = _post_prenorm_fused_mma_extras_launcher(
            dev_idx, hidden, n_ex, capture_aux, MMA_SLICE, bf16_1x, collapse_opt
        )
    else:
        x1_base = 0
        x2_base = 0
        l1 = _post_prenorm_fused_mma_launcher(
            dev_idx, hidden, capture_aux, MMA_SLICE, bf16_1x, collapse_opt
        )
    l2 = _collapse_norm_stats_finish_launcher(dev_idx, hidden, eff_qmode, collapse_opt)
    collapsed_ptr = _collapsed_scratch_buf(dev_idx, hidden).data_ptr()
    accum_ptr = _prenorm_accum_buf(dev_idx).data_ptr()
    st_ptr = torch.cuda.current_stream(device).cuda_stream

    x_base = x.data_ptr()
    res_in_base = residual.data_ptr()
    res_out_base = residual_out.data_ptr()
    post_in_base = post_mix.data_ptr()
    comb_in_base = comb_mix.data_ptr()
    if pre_mix is None:
        pre_in_base = _select_first_stream(dev_idx).data_ptr()
        pre_stride = 0
        pre_row_bytes = 0
    else:
        pre_in_base = pre_mix.data_ptr()
        pre_stride = HC
        pre_row_bytes = HC * 4
    fn_ptr = fn_packed.data_ptr()
    nw_ptr = norm_weight.data_ptr()
    sc_ptr = hc_scale.data_ptr()
    bs_ptr = hc_base.data_ptr()
    li_base = layer_out.data_ptr()
    po_base = post_out.data_ptr()
    co_base = comb_out.data_ptr()
    preo_base = pre_out.data_ptr()
    aux_base = aux_out.data_ptr() if (capture_aux and aux_out is not None) else 0

    codes_base = (
        seg_codes_buf.data_ptr() if (emit_mx and seg_codes_buf is not None) else 0
    )
    compact_base = (
        seg_compact.data_ptr() if (emit_mx and seg_compact is not None) else 0
    )
    swiz_base = seg_swiz.data_ptr() if emit_mx and seg_swiz is not None else 0
    k_tiles = (hidden // 32 + 3) // 4
    swiz_tile_bytes = k_tiles * 512
    compact_row_bytes = hidden // 32

    x_row_bytes = hidden * 2
    res_row_bytes = HC * hidden * 2
    post_row_bytes = HC * 4
    comb_row_bytes = HC * HC * 4

    for start in range(r_start, r_end, chunk):
        end = min(start + chunk, r_end)
        cr = end - start
        groups = (cr + ROW_GROUP - 1) // ROW_GROUP
        m_tiles = _prefill_m_tiles(dev_idx, hidden, groups, bf16_1x=bf16_1x)
        if emit_mx:
            rel_start = start - seg_base
            rel_end = end - seg_base
            assert rel_start % 128 == 0
            c_pad_rows = (
                (seg_m_pad - rel_start)
                if (rel_end == seg_rows and seg_m_pad > seg_rows)
                else cr
            )
            c_codes_ptr = codes_base + rel_start * hidden
            c_compact_ptr = (
                compact_base + rel_start * compact_row_bytes if compact_base else 0
            )
            c_swiz_ptr = swiz_base + (rel_start // 128) * swiz_tile_bytes
        else:
            c_pad_rows = cr
            c_codes_ptr = 0
            c_compact_ptr = 0
            c_swiz_ptr = 0

        if x_extras:
            l1.launch(
                x_base + start * x_row_bytes,
                x1_base + start * x_row_bytes,
                x2_base + start * x_row_bytes if x2_base else 0,
                res_in_base + start * res_row_bytes,
                post_in_base + start * post_row_bytes,
                comb_in_base + start * comb_row_bytes,
                pre_in_base + start * pre_row_bytes,
                pre_stride,
                fn_ptr,
                res_out_base + start * res_row_bytes,
                collapsed_ptr,
                aux_base + start * x_row_bytes if aux_base else 0,
                accum_ptr,
                cr,
                m_tiles,
                st_ptr,
            )
        else:
            l1.launch(
                x_base + start * x_row_bytes,
                res_in_base + start * res_row_bytes,
                post_in_base + start * post_row_bytes,
                comb_in_base + start * comb_row_bytes,
                pre_in_base + start * pre_row_bytes,
                pre_stride,
                fn_ptr,
                res_out_base + start * res_row_bytes,
                collapsed_ptr,
                aux_base + start * x_row_bytes if aux_base else 0,
                accum_ptr,
                cr,
                m_tiles,
                st_ptr,
            )
        l2.launch(
            collapsed_ptr,
            nw_ptr,
            accum_ptr,
            sc_ptr,
            bs_ptr,
            li_base + start * x_row_bytes,
            po_base + start * post_row_bytes,
            co_base + start * comb_row_bytes,
            preo_base + start * post_row_bytes,
            c_codes_ptr,
            c_compact_ptr,
            c_swiz_ptr,
            cr,
            c_pad_rows,
            norm_eps,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            st_ptr,
        )
    return True
