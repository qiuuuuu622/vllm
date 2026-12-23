# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warm up Kimi-K3 Triton kernels."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.warmup.scheduler import (
    estimate_shape_compile_weight,
    schedule_warmup_items_for_rank,
)
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.models.kimi_k3.nvidia.kda import KimiK3DeltaAttention
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)


def _get_kda_layer(
    worker: Worker, module: str = "vllm.models.kimi_k3.nvidia.kda"
) -> KimiK3DeltaAttention | None:
    # Kimi model construction already imports kda. Avoid importing it here.
    kda = sys.modules.get(module)
    if kda is None:
        return None

    compilation_config = getattr(
        worker.model_runner,
        "compilation_config",
        None,
    )
    static_context = getattr(compilation_config, "static_forward_context", None)
    if not isinstance(static_context, dict):
        return None
    return next(
        (
            layer
            for layer in static_context.values()
            if isinstance(layer, kda.KimiK3DeltaAttention)
        ),
        None,
    )


def _warm_attn_res(worker: Worker) -> None:
    from vllm.models.kimi_k3.nvidia.ops.attn_res import (
        attn_res,
        get_attn_res_triton_warmup_profiles,
    )

    config = worker.model_config.hf_text_config
    block_size = getattr(config, "attn_res_block_size", None)
    if block_size is None:
        return

    hidden_size = int(config.hidden_size)
    max_blocks = (int(config.num_hidden_layers) + block_size - 1) // block_size
    if max_blocks < 2:
        return

    dtype = worker.model_config.dtype
    device = torch.device("cuda")
    eps = float(config.rms_norm_eps)
    norm_weight = torch.zeros(hidden_size, dtype=dtype, device=device)
    qk_weight = torch.zeros_like(norm_weight)
    output_norm_weight = torch.zeros_like(norm_weight)

    # Warm M=1, non-pow2 unaligned tail M=33 (decode/chunked tail), and M=257
    # (prefill BLOCK_L=1, num_warps=4 regime without %16 alignment).
    for warm_m in (1, 33, 257):
        prefix = torch.zeros((warm_m, hidden_size), dtype=dtype, device=device)
        delta = torch.zeros_like(prefix)
        blocks = torch.zeros(
            (warm_m, max_blocks, hidden_size),
            dtype=dtype,
            device=device,
        )
        for (
            num_blocks,
            has_delta,
            block_write_idx,
            apply_output_norm,
        ) in schedule_warmup_items_for_rank(
            get_attn_res_triton_warmup_profiles(max_blocks),
            weight_fn=estimate_shape_compile_weight,
        ):
            attn_res(
                prefix,
                delta if has_delta else None,
                blocks,
                norm_weight,
                qk_weight,
                output_norm_weight if apply_output_norm else None,
                num_blocks=num_blocks,
                block_write_idx=block_write_idx,
                eps=eps,
                output_norm_eps=eps if apply_output_norm else 0.0,
            )

    if (
        (
            envs.VLLM_KIMI_K3_ATTN_RES_7168
            or envs.VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE
            or envs.VLLM_KIMI_K3_ATTN_RES_FUSE_MOE_ADD
        )
        and dtype == torch.bfloat16
        and hidden_size % 128 == 0
        and current_platform.is_cuda()
        and current_platform.is_device_capability(120)
    ):
        from vllm.models.kimi_k3.nvidia.ops.attn_res import (
            _ATTN_RES_SM120_MIN_TOKENS,
            attn_res_with_mxfp8,
        )

        # Warm the SM120 prefill specializations (M >= 256) so the first large
        # prefill step does not pay staggered per-rank Triton JIT across TP/EP.
        prefill_m = _ATTN_RES_SM120_MIN_TOKENS
        p_pre = torch.zeros((prefill_m, hidden_size), dtype=dtype, device=device)
        d_pre = torch.zeros_like(p_pre)
        d2_pre = (
            torch.zeros_like(p_pre) if envs.VLLM_KIMI_K3_ATTN_RES_FUSE_MOE_ADD else None
        )
        b_pre = torch.zeros(
            (prefill_m, max_blocks, hidden_size),
            dtype=dtype,
            device=device,
        )
        sm120_profiles: list[tuple[int, bool, int, bool, bool]] = []
        if envs.VLLM_KIMI_K3_ATTN_RES_7168 and hidden_size == 7168:
            # Layer 0 pre-attn starts with hidden_states=None (has_delta=False)
            # and writes block 0.
            sm120_profiles.append((0, False, 0, True, False))
            for nb in range(0, max_blocks + 1):
                sm120_profiles.append((nb, True, -1, True, False))
                sm120_profiles.append((nb, False, -1, True, False))
                if 0 < nb < max_blocks:
                    sm120_profiles.append((nb, True, nb, True, False))
            sm120_profiles.append((max_blocks, True, -1, False, False))
        elif envs.VLLM_KIMI_K3_ATTN_RES_FUSE_MOE_ADD:
            for nb in range(1, max_blocks + 1):
                sm120_profiles.append((nb, True, -1, True, False))
                if nb < max_blocks:
                    sm120_profiles.append((nb, True, nb, True, False))
            sm120_profiles.append((max_blocks, True, -1, False, False))
        if envs.VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE:
            for nb in range(1, max_blocks + 1):
                sm120_profiles.append((nb, True, -1, True, True))
                sm120_profiles.append((nb, False, -1, True, True))
        for (
            num_blocks,
            has_delta,
            block_write_idx,
            apply_output_norm,
            fuse_mxfp8,
        ) in schedule_warmup_items_for_rank(
            tuple(sm120_profiles),
            weight_fn=estimate_shape_compile_weight,
        ):
            if fuse_mxfp8:
                attn_res_with_mxfp8(
                    p_pre,
                    d_pre if has_delta else None,
                    b_pre,
                    norm_weight,
                    qk_weight,
                    output_norm_weight if apply_output_norm else None,
                    num_blocks=num_blocks,
                    block_write_idx=block_write_idx,
                    eps=eps,
                    output_norm_eps=eps if apply_output_norm else 0.0,
                )
                attn_res_with_mxfp8(
                    p_pre,
                    d_pre if has_delta else None,
                    b_pre,
                    norm_weight,
                    qk_weight,
                    output_norm_weight if apply_output_norm else None,
                    num_blocks=num_blocks,
                    block_write_idx=block_write_idx,
                    eps=eps,
                    output_norm_eps=eps if apply_output_norm else 0.0,
                    emit_humming_scales=True,
                )
                if d2_pre is not None and has_delta:
                    attn_res_with_mxfp8(
                        p_pre,
                        d_pre,
                        b_pre,
                        norm_weight,
                        qk_weight,
                        output_norm_weight if apply_output_norm else None,
                        num_blocks=num_blocks,
                        block_write_idx=block_write_idx,
                        eps=eps,
                        output_norm_eps=eps if apply_output_norm else 0.0,
                        delta2=d2_pre,
                    )
            else:
                attn_res(
                    p_pre,
                    d_pre if has_delta else None,
                    b_pre,
                    norm_weight,
                    qk_weight,
                    output_norm_weight if apply_output_norm else None,
                    num_blocks=num_blocks,
                    block_write_idx=block_write_idx,
                    eps=eps,
                    output_norm_eps=eps if apply_output_norm else 0.0,
                )
                if d2_pre is not None and has_delta:
                    attn_res(
                        p_pre,
                        d_pre,
                        b_pre,
                        norm_weight,
                        qk_weight,
                        output_norm_weight if apply_output_norm else None,
                        num_blocks=num_blocks,
                        block_write_idx=block_write_idx,
                        eps=eps,
                        output_norm_eps=eps if apply_output_norm else 0.0,
                        delta2=d2_pre,
                    )

    if (
        envs.VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE
        and dtype == torch.bfloat16
        and hidden_size == 7168
        and current_platform.is_cuda()
        and current_platform.is_device_capability(120)
    ):
        from vllm.models.kimi_k3.nvidia.ops.attn_res import (
            _ATTN_RES_SM120_DECODE_MAX_BLOCKS,
            attn_res_with_mxfp8,
        )

        # Warm the SM120 CUDA-Graph-safe decode regimes:
        #   - Split-D S=28 (M=1, nb in {0, 2}) and S=14 (M=8, nb in {0, 2}):
        #     `num_blocks` and `block_write_idx` are runtime ints, so a small
        #     set of profiles covers every Split-D specialization.
        #   - Fused S=1 (`_attn_res_7168_kernel`, M=128) for nb in {0, 1}.
        #   - Stock `_attn_res_kernel` fallback profiles (M=64, nb >= 2) since
        #     the M=1 warmup loop above dispatches to Split-D S=28 when enabled.
        decode_max_blocks = min(max_blocks, _ATTN_RES_SM120_DECODE_MAX_BLOCKS)
        max_warm_m = 128
        p_dec = torch.zeros((max_warm_m, hidden_size), dtype=dtype, device=device)
        d_dec = torch.zeros_like(p_dec)
        b_dec = torch.zeros(
            (max_warm_m, max_blocks, hidden_size),
            dtype=dtype,
            device=device,
        )
        # (m, num_blocks, has_delta, block_write_idx,
        #  apply_output_norm, fuse_mxfp8, humming)
        dec_profiles: list[tuple[int, int, bool, int, bool, bool, bool]] = []
        split_specs: tuple[tuple[int, int], ...] = ((1, 2), (8, 2))
        for m_rep, rep_nb in split_specs:
            split_core = [
                (0, False, 0, True),
                (0, True, -1, True),
            ]
            if rep_nb <= decode_max_blocks:
                split_core.extend(
                    [
                        (rep_nb, True, -1, True),
                        (rep_nb, False, -1, True),
                        (rep_nb, True, -1, False),
                    ]
                )
                if rep_nb < decode_max_blocks:
                    split_core.append((rep_nb, True, rep_nb, True))
            for nb, has_delta, write_idx, apply_norm in dict.fromkeys(split_core):
                dec_profiles.append(
                    (m_rep, nb, has_delta, write_idx, apply_norm, False, False)
                )
                if apply_norm:
                    dec_profiles.append(
                        (m_rep, nb, has_delta, write_idx, True, True, False)
                    )
                    if nb > 0 and write_idx == -1:
                        dec_profiles.append(
                            (m_rep, nb, has_delta, write_idx, True, True, True)
                        )
        # Fused S=1 (`_attn_res_7168_kernel`, M=128) is only selected for nb in {0, 1}.
        dec_profiles.append((128, 0, False, 0, True, True, False))
        dec_profiles.append((128, 0, True, -1, True, True, False))
        if decode_max_blocks >= 1:
            dec_profiles.append((128, 1, True, -1, True, True, False))
            dec_profiles.append((128, 1, False, -1, True, True, False))
            dec_profiles.append((128, 1, True, -1, True, True, True))
            dec_profiles.append((128, 1, False, -1, True, True, True))
            if decode_max_blocks > 1:
                dec_profiles.append((128, 1, True, 1, True, True, False))
        # Warm stock `_attn_res_kernel` fallback profiles for B > 13 / nb >= 2.
        for nb, has_delta, write_idx, apply_norm in get_attn_res_triton_warmup_profiles(
            decode_max_blocks
        ):
            dec_profiles.append(
                (64, nb, has_delta, write_idx, apply_norm, False, False)
            )

        for (
            m_rep,
            num_blocks,
            has_delta,
            block_write_idx,
            apply_output_norm,
            fuse_mxfp8,
            humming,
        ) in schedule_warmup_items_for_rank(
            tuple(dict.fromkeys(dec_profiles)),
            weight_fn=estimate_shape_compile_weight,
        ):
            p_slice = p_dec[:m_rep]
            d_slice = d_dec[:m_rep] if has_delta else None
            b_slice = b_dec[:m_rep]
            if fuse_mxfp8:
                attn_res_with_mxfp8(
                    p_slice,
                    d_slice,
                    b_slice,
                    norm_weight,
                    qk_weight,
                    output_norm_weight if apply_output_norm else None,
                    num_blocks=num_blocks,
                    block_write_idx=block_write_idx,
                    eps=eps,
                    output_norm_eps=eps if apply_output_norm else 0.0,
                    emit_humming_scales=humming,
                )
            else:
                attn_res(
                    p_slice,
                    d_slice,
                    b_slice,
                    norm_weight,
                    qk_weight,
                    output_norm_weight if apply_output_norm else None,
                    num_blocks=num_blocks,
                    block_write_idx=block_write_idx,
                    eps=eps,
                    output_norm_eps=eps if apply_output_norm else 0.0,
                )

    if (
        envs.VLLM_KIMI_K3_SM120_SP_AG_MXFP8
        and dtype == torch.bfloat16
        and hidden_size == 7168
        and current_platform.is_cuda()
        and current_platform.is_device_capability(120)
        and not envs.VLLM_BATCH_INVARIANT
    ):
        from vllm.models.kimi_k3.nvidia.ops.attn_res import (
            _ATTN_RES_SM120_DECODE_MAX_BLOCKS,
            attn_res_packed_mxfp8,
        )
        from vllm.models.kimi_k3.nvidia.ops.sp_ag_mxfp8 import (
            pack_mxfp8_rows_i32,
            packed_mxfp8_i32_cols,
            unpack_sp_mxfp8_swizzled,
        )

        decode_max_blocks = min(max_blocks, _ATTN_RES_SM120_DECODE_MAX_BLOCKS)
        max_warm_m = 128
        p_sp = torch.zeros((max_warm_m, hidden_size), dtype=dtype, device=device)
        d_sp = torch.zeros_like(p_sp)
        b_sp = torch.zeros(
            (max_warm_m, max_blocks, hidden_size),
            dtype=dtype,
            device=device,
        )

        extra_modes: list[tuple[int, bool]] = [(0, False)]
        dsa_cfg = getattr(config, "dsa_config", None)
        if dsa_cfg is not None:
            wkv_dim = int(dsa_cfg.index_head_dim) + int(dsa_cfg.index_num_heads)
            if wkv_dim > 0 and wkv_dim % 8 == 0:
                extra_modes.append((wkv_dim, True))

        # (m, num_blocks, has_delta, block_write_idx, extra_cols, emit_bf16)
        sp_profiles: list[tuple[int, int, bool, int, int, bool]] = []
        for extra_cols, emit_bf16 in extra_modes:
            for m_rep in (1, 8):
                sp_profiles.append((m_rep, 0, False, 0, extra_cols, emit_bf16))
                sp_profiles.append((m_rep, 0, True, -1, extra_cols, emit_bf16))
                if decode_max_blocks >= 2:
                    sp_profiles.append((m_rep, 2, True, -1, extra_cols, emit_bf16))
                    if decode_max_blocks > 2:
                        sp_profiles.append((m_rep, 2, True, 2, extra_cols, emit_bf16))
            # Fused S=1 (`_attn_res_7168_kernel`): nb=0 (m>64) and nb=1 (m>=6).
            sp_profiles.append((128, 0, False, 0, extra_cols, emit_bf16))
            sp_profiles.append((128, 0, True, -1, extra_cols, emit_bf16))
            if decode_max_blocks >= 1:
                sp_profiles.append((8, 1, True, -1, extra_cols, emit_bf16))
                if decode_max_blocks > 1:
                    sp_profiles.append((8, 1, True, 1, extra_cols, emit_bf16))
            # Generic `_attn_res_kernel` packed fallback for nb>=2, m>32.
            for nb in range(2, decode_max_blocks + 1):
                sp_profiles.append((64, nb, True, -1, extra_cols, emit_bf16))
                if nb < decode_max_blocks:
                    sp_profiles.append((64, nb, True, nb, extra_cols, emit_bf16))

        for (
            m_rep,
            num_blocks,
            has_delta,
            block_write_idx,
            extra_cols,
            emit_bf16,
        ) in schedule_warmup_items_for_rank(
            tuple(dict.fromkeys(sp_profiles)),
            weight_fn=estimate_shape_compile_weight,
        ):
            attn_res_packed_mxfp8(
                p_sp[:m_rep],
                d_sp[:m_rep] if has_delta else None,
                b_sp[:m_rep],
                norm_weight,
                qk_weight,
                output_norm_weight,
                num_blocks=num_blocks,
                block_write_idx=block_write_idx,
                eps=eps,
                output_norm_eps=eps,
                extra_bf16_cols=extra_cols,
                emit_bf16_out=emit_bf16,
            )

        # Warm unpack + F8_128x4 swizzle kernel for each active packed width.
        for extra_cols, _ in extra_modes:
            cols_i32 = packed_mxfp8_i32_cols(hidden_size, extra_cols)
            gathered_dummy = torch.zeros(
                (16, cols_i32), dtype=torch.int32, device=device
            )
            unpack_sp_mxfp8_swizzled(
                gathered_dummy,
                8,
                hidden_size,
                dtype,
                extra_bf16_cols=extra_cols,
            )
        if envs.VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT:
            pack_mxfp8_rows_i32(p_sp[:8])


def _warm_routed_norm_mxfp8(worker: Worker) -> None:
    """Warm `_rms_norm_mxfp8_swizzled_kernel` for SM120 latent MoE
    (`routed_expert_norm` + `routed_expert_up_proj`, e.g. K=3584) so the first
    large prefill does not pay staggered Triton JIT across TP/EP ranks."""
    if (
        not envs.VLLM_PREFILL_QUANT_FUSION
        or envs.VLLM_BATCH_INVARIANT
        or not current_platform.is_cuda()
        or not current_platform.is_device_capability(120)
    ):
        return
    dtype = worker.model_config.dtype
    if dtype != torch.bfloat16:
        return
    config = worker.model_config.hf_text_config
    if not getattr(config, "latent_moe_use_norm", False):
        return
    routed_hidden = getattr(config, "routed_expert_hidden_size", None)
    if routed_hidden is None:
        return
    k = int(routed_hidden)
    if k <= 0 or k % 128 != 0 or k > 16384:
        return

    from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
        rms_norm_mxfp8_swizzled,
    )

    device = torch.device("cuda")
    eps = float(getattr(config, "rms_norm_eps", 1e-6))
    x = torch.zeros((128, k), dtype=dtype, device=device)
    w = torch.ones((k,), dtype=dtype, device=device)
    rms_norm_mxfp8_swizzled(x, w, eps)


def _warm_situ_and_mul_mxfp8_swizzled(worker: Worker) -> None:
    """Warm `_situ_and_mul_mxfp8_swizzled_kernel` (and shared
    `_quantize_mxfp8_rows_swizzled_kernel`) for eligible SM12x Kimi-K3 layers
    so `_SITU_SWIZZLED_WARMED_KEYS` and `_SWIZZLED_QUANT_WARMED_KEYS` are
    populated ahead of CUDA Graph warmup and capture (`#67` Rule #3)."""
    if (
        not envs.VLLM_PREFILL_QUANT_FUSION
        or envs.VLLM_BATCH_INVARIANT
        or not current_platform.is_cuda()
        or not current_platform.is_device_capability_family(120)
    ):
        return
    dtype = worker.model_config.dtype
    if dtype != torch.bfloat16:
        return
    get_model = getattr(worker, "get_model", None)
    model = get_model() if callable(get_model) else None
    if model is None:
        return

    from vllm.model_executor.layers.activation import SituAndMul

    warm_situ = bool(envs.VLLM_SHARED_EXPERTS_SILU_MXFP8)
    pad_k_enabled = bool(envs.VLLM_SHARED_EXPERTS_SILU_MXFP8_PAD_K)
    situ_profiles: list[tuple[int, int, float, float | None]] = []
    quant_ks: list[int] = []

    for mod in model.modules():
        if (
            warm_situ
            and getattr(mod, "_can_fuse_down_proj_mxfp8", False)
            and getattr(mod, "gemm_rs_ar", None) is None
            and isinstance(getattr(mod, "act_fn", None), SituAndMul)
        ):
            down_proj = getattr(mod, "down_proj", None)
            n_val = getattr(down_proj, "input_size_per_partition", None)
            if n_val is None:
                gate_up = getattr(mod, "gate_up_proj", None)
                gu_out = getattr(gate_up, "output_size_per_partition", None)
                if gu_out is not None and int(gu_out) % 2 == 0:
                    n_val = int(gu_out) // 2
            if n_val is None:
                weight = getattr(down_proj, "weight", None)
                if isinstance(weight, torch.Tensor) and weight.ndim == 2:
                    n_val = int(weight.shape[1])
            if n_val is not None:
                n = int(n_val)
                raw_padded_k = int(getattr(mod, "_down_proj_padded_k", 0) or 0)
                padded_k_mxfp8 = raw_padded_k > 0 and pad_k_enabled
                if raw_padded_k == 0 or padded_k_mxfp8:
                    fused_padded_w = raw_padded_k if padded_k_mxfp8 else 0
                    padded_n = fused_padded_w if fused_padded_w > 0 else n
                    if (
                        n > 0
                        and n % 32 == 0
                        and padded_n >= n
                        and padded_n % 128 == 0
                        and (padded_k_mxfp8 or n % 128 == 0)
                    ):
                        act_fn = mod.act_fn
                        beta = float(act_fn.beta)
                        lin_beta = (
                            None
                            if act_fn.linear_beta is None
                            else float(act_fn.linear_beta)
                        )
                        situ_profiles.append((n, fused_padded_w, beta, lin_beta))
        if getattr(mod, "_can_share_mxfp8_input", False):
            down_proj = getattr(mod, "routed_expert_down_proj", None)
            k_val = getattr(down_proj, "input_size_per_partition", None)
            if k_val is None:
                weight = getattr(down_proj, "weight", None)
                if isinstance(weight, torch.Tensor) and weight.ndim == 2:
                    k_val = int(weight.shape[1])
            if k_val is None:
                k_val = getattr(worker.model_config.hf_text_config, "hidden_size", None)
            if k_val is not None:
                k = int(k_val)
                if k > 0 and k % 128 == 0:
                    quant_ks.append(k)

    if (
        getattr(envs, "VLLM_KIMI_K3_SM120_IPC_ATTN_RES_FUSE", False)
        and dtype == torch.bfloat16
        and current_platform.is_cuda()
        and current_platform.is_device_capability(120)
    ):
        hidden_cfg = getattr(worker.model_config.hf_text_config, "hidden_size", None)
        if hidden_cfg == 7168:
            quant_ks.append(7168)

    unique_situ = tuple(dict.fromkeys(situ_profiles))
    unique_ks = tuple(dict.fromkeys(quant_ks))
    if not unique_situ and not unique_ks:
        return

    from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
        quantize_mxfp8_rows_swizzled,
        situ_and_mul_mxfp8_swizzled,
    )

    device = getattr(worker, "device", None) or torch.device("cuda")
    for n, fused_padded_w, beta, lin_beta in schedule_warmup_items_for_rank(
        unique_situ,
        weight_fn=estimate_shape_compile_weight,
    ):
        x = torch.zeros((8, 2 * n), dtype=dtype, device=device)
        situ_and_mul_mxfp8_swizzled(
            x,
            beta=beta,
            linear_beta=lin_beta,
            padded_width=fused_padded_w,
        )

    for k in unique_ks:
        x = torch.zeros((8, k), dtype=dtype, device=device)
        quantize_mxfp8_rows_swizzled(x)


def _warm_recurrent_kda(
    layer: KimiK3DeltaAttention,
    input_dtype: torch.dtype,
) -> None:
    from vllm.models.kimi_k3.nvidia.ops.third_party.kda.fused_recurrent import (
        fused_recurrent_kda,
        get_fused_recurrent_kda_fwd_warmup_profiles,
    )

    num_speculative_tokens = int(layer.num_spec)
    # fused_recurrent_kda_fwd_kernel is only used by speculative decode.
    if num_speculative_tokens <= 0:
        return

    kv_cache = layer.kv_cache
    if not isinstance(kv_cache, (list, tuple)) or len(kv_cache) < 2:
        return
    state = kv_cache[1]
    if not isinstance(state, torch.Tensor) or not state.numel():
        return

    logger.info("Warming up Kimi-K3 speculative KDA kernels.")
    h = int(layer.local_num_heads)
    d = int(layer.head_dim)
    tokens_per_sequence = num_speculative_tokens + 1
    for num_sequences in schedule_warmup_items_for_rank(
        get_fused_recurrent_kda_fwd_warmup_profiles(h),
        weight_fn=estimate_shape_compile_weight,
    ):
        num_tokens = num_sequences * tokens_per_sequence
        packed_qkv = torch.empty(
            (num_tokens, 3 * h * d),
            dtype=input_dtype,
            device=state.device,
        )
        q, k, v = (
            tensor.view(1, num_tokens, h, d)
            for tensor in packed_qkv.split(h * d, dim=-1)
        )
        fused_recurrent_kda(
            q=q,
            k=k,
            v=v,
            raw_g=torch.empty(
                (1, num_tokens, h, d),
                dtype=input_dtype,
                device=state.device,
            ),
            raw_beta=torch.empty(
                (1, num_tokens, h),
                dtype=input_dtype,
                device=state.device,
            ),
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            lower_bound=layer.gate_lower_bound,
            initial_state=state[:1],
            cu_seqlens=torch.arange(
                0,
                num_tokens + 1,
                tokens_per_sequence,
                dtype=torch.int32,
                device=state.device,
            ),
            ssm_state_indices=torch.zeros(
                (num_sequences, tokens_per_sequence),
                dtype=torch.int32,
                device=state.device,
            ),
            num_accepted_tokens=torch.ones(
                num_sequences,
                dtype=torch.int32,
                device=state.device,
            ),
            out=torch.empty(
                (1, num_tokens, h, d),
                dtype=input_dtype,
                device=state.device,
            ),
        )


def _warm_gluon_chunk_kda(layer, input_dtype: torch.dtype) -> None:
    from vllm.models.kimi_k3.amd.ops.kda_prefill import (
        chunk_kda_prefill,
        get_gluon_chunk_kda_warmup_profiles,
    )

    if layer.kda_prefill_backend != "gluon":
        return
    kv_cache = layer.kv_cache
    if not isinstance(kv_cache, (list, tuple)) or len(kv_cache) < 2:
        return
    state = kv_cache[1]
    if not isinstance(state, torch.Tensor) or not state.numel():
        return

    logger.info("Warming up Kimi-K3 Gluon chunk KDA prefill kernels.")
    h, d = int(layer.local_num_heads), int(layer.head_dim)
    for num_seqs, seq_len in schedule_warmup_items_for_rank(
        get_gluon_chunk_kda_warmup_profiles(),
        weight_fn=estimate_shape_compile_weight,
    ):
        num_tokens = num_seqs * seq_len
        shape = (1, num_tokens, h, d)
        chunk_kda_prefill(
            q=torch.zeros(shape, dtype=input_dtype, device=state.device),
            k=torch.zeros(shape, dtype=input_dtype, device=state.device),
            v=torch.zeros(shape, dtype=input_dtype, device=state.device),
            raw_g=torch.zeros(shape, dtype=input_dtype, device=state.device),
            raw_beta=torch.zeros(
                (1, num_tokens, h), dtype=input_dtype, device=state.device
            ),
            A_log=layer.A_log,
            g_bias=layer.dt_bias,
            lower_bound=layer.gate_lower_bound,
            state_cache=state,
            state_indices=torch.zeros(num_seqs, dtype=torch.int32, device=state.device),
            has_initial_state=torch.zeros(
                num_seqs, dtype=torch.bool, device=state.device
            ),
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=torch.arange(
                0, num_tokens + 1, seq_len, dtype=torch.int32, device=state.device
            ),
            backend="gluon",
            out=torch.empty(shape, dtype=input_dtype, device=state.device),
        )


def _warm_rocm_fp4_indexer_norm_quantize(worker: Worker) -> None:
    """Warm `_norm_quantize_key` against the bound MXFP4 indexer KV cache.

    Decode FULL graphs with `akr_dsa` prologue skip `store_keys_and_reset`,
    leaving `_norm_quantize_key` cold until the first live prefill. Using a
    negative slot (-1) compiles every `NORM` variant with the real cache block
    stride without mutating a single cache byte.
    """
    dsa_mod = sys.modules.get("vllm.models.kimi_k3.amd.dsa")
    if dsa_mod is None:
        return
    get_model = getattr(worker, "get_model", None)
    model = get_model() if callable(get_model) else None
    if model is None:
        return

    indexer_cls = getattr(dsa_mod, "KimiK3DSAIndexer", None)
    knorm_cls = getattr(dsa_mod, "KimiK3DSAIndexerKNorm", None)
    if indexer_cls is None:
        return

    indexer = next(
        (
            m
            for m in model.modules()
            if isinstance(m, indexer_cls)
            and getattr(m, "use_fp4", False)
            and getattr(m, "fused_prep", False)
        ),
        None,
    )
    if indexer is None:
        return
    cache = getattr(getattr(indexer, "k_cache", None), "kv_cache", None)
    if (
        not isinstance(cache, torch.Tensor)
        or not cache.is_cuda
        or cache.numel() == 0
        or cache.ndim != 3
        or cache.shape[1:] != (64, 68)
    ):
        return

    from vllm.models.kimi_k3.amd.ops.fp4_indexer import store_keys_and_reset

    dev = cache.device
    dtype = worker.model_config.dtype
    if not isinstance(dtype, torch.dtype):
        return
    topk = int(getattr(indexer, "topk_tokens", 2048))
    keys = torch.zeros((1, 128), dtype=dtype, device=dev)
    slots = torch.full((1,), -1, dtype=torch.int32, device=dev)
    out = torch.empty((1, topk), dtype=torch.int32, device=dev)

    # Merged-4proj path passes pre-normalized keys (NORM=False); separate
    # wk_index / DSA_MULTISTREAM path fuses LayerNorm (NORM=True).
    store_keys_and_reset(keys, cache, slots, out)
    k_norm = getattr(indexer, "k_index_norm", None)
    if knorm_cls is not None and isinstance(k_norm, knorm_cls):
        store_keys_and_reset(
            keys,
            cache,
            slots,
            out,
            norm_weight=k_norm.weight,
            norm_bias=k_norm.bias,
            norm_eps=float(k_norm.eps),
        )


def _warm_rocm_sparse_mla_triton(worker: Worker) -> None:
    """Warm ROCm sparse MLA `_pack_valid_rows` and `_wuv_bmm_kernel`."""
    compilation_config = getattr(worker.model_runner, "compilation_config", None)
    static_context = getattr(compilation_config, "static_forward_context", None)
    if not isinstance(static_context, dict):
        return

    vllm_config = worker.vllm_config
    dcp_size = int(vllm_config.parallel_config.decode_context_parallel_size)
    hf_text_config = worker.model_config.hf_text_config

    has_rocm_sparse_mla = any(
        getattr(getattr(layer, "attn_backend", None), "get_name", lambda: "")()
        == "ROCM_AITER_MLA_SPARSE"
        for layer in static_context.values()
    )
    if (
        dcp_size > 1
        and has_rocm_sparse_mla
        and worker.device is not None
        and "vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse" in sys.modules
    ):
        topk = int(getattr(hf_text_config, "index_topk", 0) or 0)
        if topk > 0:
            from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
                warm_pack_valid_rows,
            )

            warm_pack_valid_rows(topk, worker.device)

    has_gate = bool(getattr(hf_text_config, "mla_use_output_gate", False))
    for layer in static_context.values():
        w_uv = getattr(layer, "W_UV", None)
        if (
            isinstance(w_uv, torch.Tensor)
            and w_uv.is_cuda
            and w_uv.dtype == torch.bfloat16
        ):
            from vllm.v1.attention.ops.rocm_mla_bmm import warm_rocm_mla_wuv_bmm

            warm_rocm_mla_wuv_bmm(
                w_uv,
                dcp_world_size=dcp_size,
                has_gate=has_gate,
            )
            break


def _warm_packed_kda_conv(
    layer: KimiK3DeltaAttention, input_dtype: torch.dtype
) -> None:
    kv_cache = getattr(layer, "kv_cache", None)
    part_dim = int(getattr(layer, "local_projection_size", 0) or 0)
    if (
        part_dim <= 0
        or not isinstance(kv_cache, (list, tuple))
        or len(kv_cache) < 1
        or not isinstance(kv_cache[0], torch.Tensor)
        or kv_cache[0].ndim != 3
        or kv_cache[0].numel() == 0
    ):
        return
    conv_cache = kv_cache[0]
    width = int(conv_cache.shape[1])
    state_len = int(conv_cache.shape[2])
    if width != 3 * part_dim:
        return

    from vllm.models.kimi_k3.nvidia.ops.kda_conv import (
        packed_causal_conv1d_fn,
        packed_causal_conv1d_supported,
    )
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    dev = conv_cache.device
    scratch_conv = torch.zeros(
        (2, width, state_len), dtype=conv_cache.dtype, device=dev
    )
    w_fp32 = torch.zeros((width, 4), dtype=torch.float32, device=dev)
    x_probe = torch.zeros((5, width), dtype=input_dtype, device=dev)
    if not packed_causal_conv1d_supported(x_probe, w_fp32, scratch_conv, part_dim):
        return
    qsl = torch.tensor([0, 2, 5], dtype=torch.int32, device=dev)
    c_idx = torch.tensor([NULL_BLOCK_ID, 0], dtype=torch.int32, device=dev)
    has_init = torch.tensor([False, True], dtype=torch.bool, device=dev)
    packed_causal_conv1d_fn(
        x_probe, w_fp32, None, scratch_conv, qsl, c_idx, has_init, part_dim
    )


@torch.inference_mode()
def kimi_k3_triton_warmup(worker: Worker) -> None:
    """Warm Kimi-K3 Triton kernels reachable by this server."""
    if current_platform.is_rocm():
        layer = _get_kda_layer(worker, "vllm.models.kimi_k3.amd.kda")
        if layer is not None:
            _warm_gluon_chunk_kda(layer, worker.model_config.dtype)
        _warm_rocm_fp4_indexer_norm_quantize(worker)
        _warm_rocm_sparse_mla_triton(worker)
        return
    if not current_platform.is_cuda():
        return

    layer = _get_kda_layer(worker)
    if layer is None:
        return

    _warm_attn_res(worker)
    _warm_routed_norm_mxfp8(worker)
    _warm_situ_and_mul_mxfp8_swizzled(worker)
    _warm_recurrent_kda(layer, worker.model_config.dtype)
    _warm_packed_kda_conv(layer, worker.model_config.dtype)
