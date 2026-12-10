# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse-indexer peak workspace accounting."""

import math

import torch

import vllm.envs as envs
from vllm.config import (
    get_current_vllm_config_or_none,
)
from vllm.model_executor.kernels.attention.dsa.fused_mqa_topk import (
    get_fused_mqa_topk_workspaces,
)
from vllm.model_executor.kernels.attention.dsa.indexer_layout import (
    _gather_workspace_shapes,
    dcp_decode_logits_width,
)
from vllm.model_executor.kernels.attention.dsa.sm120_dsa_indexer import (
    warmup_sm120_dsa_indexer_decode,
)
from vllm.model_executor.layers.indexer_topk import (
    RADIX_TOPK_WORKSPACE_SIZE,
)
from vllm.model_executor.layers.sparse_indexer.sm120_decode import (
    _fused_sm120_indexer,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up
from vllm.v1.worker.workspace import current_workspace_manager


def reserve_workspace(
    hidden_states: torch.Tensor,
    q_quant: torch.Tensor,
    *,
    total_seq_lens: int,
    head_dim: int,
    use_fp4_cache: bool,
    use_pcp: bool,
    dcp_world_size: int,
    cp_kv_cache_interleave_size: int,
    fused_mqa_topk: bool,
    fp32_decode_logits: bool,
    chunk_decode: bool,
    decode_budget: int,
    max_model_len: int,
    logits_dtype: torch.dtype,
    candidate_write: bool = False,
) -> None:
    """Reserve the peak scoring and collective scratch for memory profiling."""
    fp8_dtype = current_platform.fp8_dtype()
    # Reserve workspace for indexer during profiling run
    values_spec, scales_spec = _gather_workspace_shapes(
        total_seq_lens, head_dim, fp8_dtype, use_fp4_cache
    )
    profile_specs: list[tuple[tuple[int, ...], torch.dtype]] = [
        values_spec,
        scales_spec,
        ((RADIX_TOPK_WORKSPACE_SIZE,), torch.uint8),
    ]
    if use_pcp and dcp_world_size > 1:
        # The PCP+DCP path takes an all-gather destination and a
        # de-interleaved result.
        gather_spec = _gather_workspace_shapes(
            total_seq_lens, head_dim, fp8_dtype, use_fp4_cache
        )
        profile_specs.extend(gather_spec * 2)
    current_workspace_manager().get_simultaneous(*profile_specs)
    if fused_mqa_topk:
        # Allocate the largest fused_mqa_topk workspaces so they are
        # accounted for (freed again, they overlap the dense logits below).
        get_fused_mqa_topk_workspaces(q_quant.device, q_quant.shape[0])

    # Decode rows per step: each decode is padded to 1 + speculative tokens.
    # The profiling run sets the vLLM config; other dummy runs may not.
    max_decode_tokens = 0
    if (cfg := get_current_vllm_config_or_none()) is not None:
        max_decode_tokens = min(
            cfg.scheduler_config.max_num_seqs,
            cfg.scheduler_config.max_num_batched_tokens,
        ) * (1 + cfg.num_speculative_tokens)
    if dcp_world_size == 1 and _fused_sm120_indexer():
        warmup_sm120_dsa_indexer_decode(
            hidden_states.device,
            max_decode_tokens or q_quant.shape[0],
            has_candidate_source=candidate_write,
        )

    # Needed with the fused kernel too: chunks fused_mqa_topk_chunk keeps
    # dense take this path (row-split to stay within the budget).
    # Dummy allocation for the peak logits memory during inference: a
    # prefill chunk's, or the decode logits, which eager and piecewise
    # steps allocate outside the CUDA graph pools. DeepGEMM emits them in
    # `logits_dtype`, each row holding whole KV splits at a 1024-byte
    # stride; an FP32 copy of BF16 logits keeps that stride. The chunk
    # splitter caps prefill logits at the budget in FP32. DeepSelect ranks
    # BF16 logits without the copy, but the bound keeps it for chunks that
    # DeepSelect does not take (e.g. under DCP).
    split_kv = 384 if current_platform.is_device_capability_family(100) else 256
    row_align = math.lcm(split_kv, 1024 // logits_dtype.itemsize)
    copy_bytes = 0 if logits_dtype == torch.float32 else torch.float32.itemsize
    decode_copy_bytes = copy_bytes if fp32_decode_logits else 0
    if chunk_decode:
        # A decode chunk holds at most the budget, read in place by top-k.
        max_decode_tokens = min(
            max_decode_tokens,
            decode_budget // (logits_dtype.itemsize * max_model_len),
        )
        decode_copy_bytes = 0
    decode_width = max_model_len
    if not use_pcp:
        # Decode rows score only this rank's KV shard, as below.
        decode_width = dcp_decode_logits_width(
            max_model_len, dcp_world_size, cp_kv_cache_interleave_size
        )
    prefill_budget = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
    max_logits_bytes = max(
        prefill_budget // torch.float32.itemsize * (logits_dtype.itemsize + copy_bytes),
        max_decode_tokens
        * round_up(decode_width, row_align)
        * (logits_dtype.itemsize + decode_copy_bytes),
    )
    _ = torch.empty(max_logits_bytes, dtype=torch.uint8, device=hidden_states.device)
