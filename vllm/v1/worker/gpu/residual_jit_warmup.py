# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Startup warmup for residual serving Triton kernels across CUDA and ROCm."""

from __future__ import annotations

import sys
from typing import Any

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.v1.worker.gpu.sampler_jit_warmup import (
    warm_vocab_sharded_and_stochastic_samplers,
)


def _warm_mamba_checkpoints_and_kda_conv(model_runner: Any) -> int:
    vllm_cfg = getattr(model_runner, "vllm_config", None)
    comp_cfg = getattr(model_runner, "compilation_config", None) or getattr(
        vllm_cfg, "compilation_config", None
    )
    static_ctx = getattr(comp_cfg, "static_forward_context", None)
    if not isinstance(static_ctx, dict) or not static_ctx:
        return 0

    device = model_runner.device
    model_dtype = getattr(
        getattr(model_runner, "model_config", None), "dtype", torch.bfloat16
    )
    enable_pc = bool(
        getattr(getattr(vllm_cfg, "cache_config", None), "enable_prefix_caching", False)
    )
    compiled = 0
    seen_ckpt_keys: set[tuple[Any, ...]] = set()
    seen_conv_dims: set[tuple[int, int, torch.dtype]] = set()

    from vllm.model_executor.layers.mamba.checkpoint import (
        MambaPrefillCheckpointExporter,
        MambaPrefillCheckpointMetadata,
    )
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    kda_nv_mod = sys.modules.get("vllm.models.kimi_k3.nvidia.kda")
    kda_nv_cls = getattr(kda_nv_mod, "KimiK3DeltaAttention", None)

    for layer in static_ctx.values():
        caches = getattr(layer, "kv_cache", None)
        if (
            isinstance(caches, (list, tuple))
            and len(caches) >= 2
            and isinstance(caches[0], torch.Tensor)
            and isinstance(caches[1], torch.Tensor)
            and caches[0].ndim == 3
            and caches[0].numel() > 0
        ):
            conv_cache, ssm_cache = caches[0], caches[1]
            width = int(conv_cache.shape[1])
            state_len = int(conv_cache.shape[2])
            rec_row_size = int(ssm_cache[0].numel()) if ssm_cache.numel() > 0 else 0
            ckpt_key = (
                width,
                state_len,
                rec_row_size,
                conv_cache.dtype,
                ssm_cache.dtype,
                conv_cache.stride(),
                ssm_cache.stride(0) if ssm_cache.ndim >= 1 else 0,
            )
            if enable_pc and ckpt_key not in seen_ckpt_keys:
                seen_ckpt_keys.add(ckpt_key)
                exporter = getattr(
                    layer, "checkpoint_exporter", None
                ) or MambaPrefillCheckpointExporter(state_len=state_len)
                # Use NULL_BLOCK_ID so the kernel executes every instruction path
                # up to masked stores without mutating live KV/SSM cache memory.
                meta = MambaPrefillCheckpointMetadata(
                    checkpoint_offsets=torch.tensor(
                        [state_len], dtype=torch.int32, device=device
                    ),
                    state_indices=torch.tensor(
                        [NULL_BLOCK_ID], dtype=torch.int32, device=device
                    ),
                    offsets=[state_len],
                    query_lens=[state_len],
                )
                raw_qkv = torch.zeros(
                    (state_len, width), dtype=model_dtype, device=device
                )
                cu = torch.tensor([0, state_len], dtype=torch.int32, device=device)
                rec_ckpt = torch.zeros_like(ssm_cache[:1]) if rec_row_size > 0 else None
                for tok_idx in (
                    None,
                    torch.arange(state_len, dtype=torch.int64, device=device),
                ):
                    for rec_rows in (
                        None,
                        torch.zeros(1, dtype=torch.int32, device=device),
                    ):
                        if rec_ckpt is None and rec_rows is not None:
                            continue
                        exporter.export(
                            meta,
                            raw_qkv=raw_qkv,
                            conv_state=conv_cache,
                            cu_seqlens=cu,
                            recurrent_checkpoint=rec_ckpt,
                            recurrent_state=ssm_cache if rec_ckpt is not None else None,
                            recurrent_rows=rec_rows,
                            token_indices=tok_idx,
                        )
                        compiled += 1

            if (
                current_platform.is_cuda()
                and kda_nv_cls is not None
                and isinstance(layer, kda_nv_cls)
            ):
                part_dim = int(getattr(layer, "local_projection_size", 0) or 0)
                if part_dim > 0 and width == 3 * part_dim:
                    conv_key = (width, part_dim, conv_cache.dtype)
                    if conv_key not in seen_conv_dims:
                        seen_conv_dims.add(conv_key)
                        from vllm.models.kimi_k3.nvidia.ops.kda_conv import (
                            packed_causal_conv1d_fn,
                            packed_causal_conv1d_supported,
                        )

                        scratch_conv = torch.zeros(
                            (2, width, state_len),
                            dtype=conv_cache.dtype,
                            device=device,
                        )
                        w_fp32 = torch.zeros(
                            (width, 4), dtype=torch.float32, device=device
                        )
                        x_probe = torch.zeros(
                            (5, width), dtype=model_dtype, device=device
                        )
                        if packed_causal_conv1d_supported(
                            x_probe, w_fp32, scratch_conv, part_dim
                        ):
                            qsl = torch.tensor(
                                [0, 2, 5], dtype=torch.int32, device=device
                            )
                            c_idx = torch.tensor(
                                [NULL_BLOCK_ID, 0], dtype=torch.int32, device=device
                            )
                            has_init = torch.tensor(
                                [False, True], dtype=torch.bool, device=device
                            )
                            packed_causal_conv1d_fn(
                                x_probe,
                                w_fp32,
                                None,
                                scratch_conv,
                                qsl,
                                c_idx,
                                has_init,
                                part_dim,
                            )
                            compiled += 1

    return compiled


def _warm_unaligned_attn_res_and_rocm_dcp(model_runner: Any) -> int:
    model_cfg = getattr(model_runner, "model_config", None)
    hf_text = getattr(model_cfg, "hf_text_config", None)
    if hf_text is None:
        return 0
    device = model_runner.device
    dtype = getattr(model_cfg, "dtype", torch.bfloat16)
    if not isinstance(dtype, torch.dtype):
        return 0
    compiled = 0

    # 1. Unaligned non-pow2 `_attn_res_kernel` tail rows (e.g. M=33, M=257).
    block_size = getattr(hf_text, "attn_res_block_size", None)
    if block_size is not None:
        hidden_size = int(getattr(hf_text, "hidden_size", 0) or 0)
        num_layers = int(getattr(hf_text, "num_hidden_layers", 0) or 0)
        max_blocks = (num_layers + int(block_size) - 1) // int(block_size)
        eps = float(getattr(hf_text, "rms_norm_eps", 1e-6))
        if hidden_size > 0 and max_blocks >= 2:
            attn_fn = None
            profiles: Any = ()
            if (
                current_platform.is_cuda()
                and "vllm.models.kimi_k3.nvidia.ops.attn_res" in sys.modules
            ):
                from vllm.models.kimi_k3.nvidia.ops.attn_res import (
                    attn_res,
                    get_attn_res_triton_warmup_profiles,
                )

                attn_fn = attn_res
                profiles = get_attn_res_triton_warmup_profiles(max_blocks)
            elif (
                current_platform.is_rocm()
                and "vllm.models.kimi_k3.amd.ops.attn_res" in sys.modules
            ):
                from vllm.models.kimi_k3.amd.ops.attn_res import attn_res

                attn_fn = attn_res
                profiles = [
                    (0, False, 0, True),
                    *(
                        (nb, hd, -1, True)
                        for nb in range(1, max_blocks + 1)
                        for hd in (True, False)
                    ),
                    *((nb, True, nb, True) for nb in range(1, max_blocks)),
                    (max_blocks, True, -1, False),
                ]
            if attn_fn is not None:
                norm_w = torch.zeros(hidden_size, dtype=dtype, device=device)
                qk_w = torch.zeros_like(norm_w)
                out_w = torch.zeros_like(norm_w)
                for m_unaligned in (33, 257):
                    p_buf = torch.zeros(
                        (m_unaligned, hidden_size), dtype=dtype, device=device
                    )
                    d_buf = torch.zeros_like(p_buf)
                    b_buf = torch.zeros(
                        (m_unaligned, max_blocks, hidden_size),
                        dtype=dtype,
                        device=device,
                    )
                    for nb, has_delta, write_idx, apply_out in profiles:
                        attn_fn(
                            p_buf,
                            d_buf if has_delta else None,
                            b_buf,
                            norm_w,
                            qk_w,
                            out_w if apply_out else None,
                            num_blocks=nb,
                            block_write_idx=write_idx,
                            eps=eps,
                            output_norm_eps=eps if apply_out else 0.0,
                        )
                        compiled += 1

    # 2. ROCm DCP sparse-indexer candidate pack/select/gather Triton kernels.
    vllm_cfg = getattr(model_runner, "vllm_config", None)
    par_cfg = getattr(vllm_cfg, "parallel_config", None)
    dcp_size = int(getattr(par_cfg, "decode_context_parallel_size", 1) or 1)
    topk = int(getattr(hf_text, "index_topk", 0) or 0)
    if current_platform.is_rocm() and dcp_size > 1 and topk > 0:
        from vllm.model_executor.kernels.attention.dsa.dcp_indexer_rocm import (
            gather_local_dcp_scores,
            pack_dcp_candidates,
            select_dcp_candidates,
        )

        interleave = int(getattr(par_cfg, "cp_kv_cache_interleave_size", 1) or 1)
        scores = torch.zeros((3, topk + 17), dtype=torch.float32, device=device)
        indices = torch.zeros((3, topk), dtype=torch.int32, device=device)
        row_starts = torch.zeros((3,), dtype=torch.int32, device=device)
        out_scores = torch.empty_like(indices, dtype=torch.float32)
        out_sel = torch.empty((3, topk), dtype=torch.int32, device=device)
        for rs_arg in (None, row_starts):
            packed = pack_dcp_candidates(
                scores, indices, 0, dcp_size, max(1, interleave), row_starts=rs_arg
            )
            gather_local_dcp_scores(scores, indices, out_scores, row_starts=rs_arg)
            compiled += 2
        gathered = packed.repeat(1, dcp_size)
        select_dcp_candidates(gathered, out_sel)
        compiled += 1

    return compiled


def warm_residual_serving_triton_kernels(model_runner: Any) -> int:
    """Compile residual runtime-reachable Triton kernels on `model_runner`."""
    if not HAS_TRITON:
        return 0
    device = getattr(model_runner, "device", None)
    if not isinstance(device, torch.device) or device.type != "cuda":
        return 0
    vllm_cfg = getattr(model_runner, "vllm_config", None)
    if not bool(
        getattr(getattr(vllm_cfg, "kernel_config", None), "enable_jit_warmup", False)
    ):
        return 0

    compiled = 0
    compiled += warm_vocab_sharded_and_stochastic_samplers(model_runner)
    compiled += _warm_mamba_checkpoints_and_kda_conv(model_runner)
    compiled += _warm_unaligned_attn_res_and_rocm_dcp(model_runner)
    return compiled
