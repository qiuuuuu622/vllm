# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse-indexer custom-op execution."""


import torch

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.distributed import (
    get_pcp_group,
)
from vllm.distributed.parallel_state import get_group_by_name
from vllm.forward_context import get_forward_context
from vllm.model_executor.kernels.attention.dsa.fused_mqa_topk import (
    use_fused_mqa_topk,
)
from vllm.model_executor.layers.sparse_indexer.batch import (
    should_skip_indexer_scoring,
)
from vllm.model_executor.layers.sparse_indexer.decode import (
    finish_decode_indexer_local,
    run_decode_indexer_local,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import (
    mqa_logits_use_mx_scales,
)
from vllm.utils.torch_utils import (
    LayerNameType,
    _resolve_layer_name,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadata,
)
from vllm.v1.attention.ops.pcp import maybe_gather_indexer_k

from .prefill import run_prefill
from .profile import reserve_workspace


@eager_break_during_capture
def sparse_attn_indexer(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor | None,
    k: torch.Tensor | None,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor,
    skip_k_cache_insert: bool,
    use_pcp: bool,
    pcp_shard_decode_requests: bool,
    dense_mha_metadata_layer_name: LayerNameType,
    use_fp4_cache: bool = False,
    dcp_rank: int = 0,
    dcp_world_size: int = 1,
    cp_kv_cache_interleave_size: int = 1,
    skip_topk_buffer_clear: bool = False,
    candidate_blocks: torch.Tensor | None = None,
    candidate_block_size: int = 0,
    candidate_write: bool = False,
    topk_backend: str = "auto",
    logits_dtype: torch.dtype = torch.float32,
    dcp_direct_topk_max_rows: int = 0,
    cp_group_name: str | None = None,
    compress_ratio: int = 1,
) -> torch.Tensor:
    # careful! this will be None in dummy run
    forward_context = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    k_cache_prefix = _resolve_layer_name(k_cache_prefix)
    cp_group = (
        get_group_by_name(cp_group_name)
        if cp_group_name
        else (get_pcp_group() if use_pcp else None)
    )

    if candidate_blocks is not None:
        # Candidate blocks are request-local; the DCP-sharded logits layout
        # would need per-rank translation that is not implemented.
        assert dcp_world_size == 1, (
            "v4.1 two-level candidate filtering is not supported with DCP."
        )
        assert candidate_block_size > 0

    fused_mqa_topk = use_fused_mqa_topk(
        query_shape=q_quant.shape[1:],
        topk=topk_tokens,
        fp4_cache=use_fp4_cache,
        full_context=use_pcp or dcp_world_size == 1,
        candidate_selection=candidate_blocks is not None,
    )

    # DeepSelect ranks BF16 decode logits directly; other top-k backends and
    # the DCP merge read an FP32 copy.
    fp32_decode_logits = topk_backend != "deep_select" or dcp_world_size != 1

    decode_budget = envs.VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB * 1024 * 1024
    chunk_decode = (
        decode_budget > 0
        and current_platform.is_device_capability_family(100)
        and not use_pcp
        and dcp_world_size == 1
        and topk_backend in ("auto", "persistent")
        and topk_tokens in (512, 1024, 2048)
    )

    # assert isinstance(attn_metadata, dict)
    if not isinstance(attn_metadata, dict):
        reserve_workspace(
            hidden_states,
            q_quant,
            total_seq_lens=total_seq_lens,
            head_dim=head_dim,
            use_fp4_cache=use_fp4_cache,
            use_pcp=use_pcp,
            dcp_world_size=dcp_world_size,
            cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
            fused_mqa_topk=fused_mqa_topk,
            fp32_decode_logits=fp32_decode_logits,
            chunk_decode=chunk_decode,
            decode_budget=decode_budget,
            max_model_len=max_model_len,
            logits_dtype=logits_dtype,
            candidate_write=candidate_write,
        )
        return sparse_attn_indexer_fake(
            hidden_states,
            k_cache_prefix,
            kv_cache,
            q_quant,
            q_scale,
            k,
            weights,
            quant_block_size,
            scale_fmt,
            topk_tokens,
            head_dim,
            max_model_len,
            total_seq_lens,
            topk_indices_buffer,
            skip_k_cache_insert,
            use_pcp,
            pcp_shard_decode_requests,
            dense_mha_metadata_layer_name,
            use_fp4_cache,
            candidate_blocks=candidate_blocks,
            candidate_block_size=candidate_block_size,
            candidate_write=candidate_write,
        )
    attn_metadata_narrowed = attn_metadata[k_cache_prefix]
    assert isinstance(attn_metadata_narrowed, DeepseekV32IndexerMetadata)
    slot_mapping = attn_metadata_narrowed.slot_mapping
    has_decode = attn_metadata_narrowed.num_decodes > 0
    prefill_metadata = attn_metadata_narrowed.prefill
    # If all prefills are shorter than the compression ratio, chunks are empty:
    # there are no compressed KV entries to score or select with top-k.
    # Skip prefill workspace setup, which calls max() on the chunks and would
    # raise ValueError for an empty list.
    has_prefill = prefill_metadata is not None and bool(prefill_metadata.chunks)
    num_decode_tokens = attn_metadata_narrowed.num_decode_tokens

    # q_scale is required iff the FP4 cache path is enabled; the FP8 path
    # folds the Q scale into `weights` inside fused_indexer_q_rope_quant.
    if use_fp4_cache:
        assert q_scale is not None, "use_fp4_cache=True requires q_scale"
    else:
        assert q_scale is None, "q_scale must be None when use_fp4_cache=False"

    # During speculative decoding, k may be padded to the CUDA graph batch
    # size while slot_mapping only covers actual tokens. Truncate k to avoid
    # out-of-bounds reads in the kernel.
    # Keep PCP padding so every rank contributes the same all-gather shape.
    num_tokens = slot_mapping.shape[0]
    if k is not None:
        # MTP draft decodes are replicated and use an unexpanded slot mapping.
        if use_pcp and num_tokens > k.shape[0]:
            assert cp_group is not None
            num_tokens //= cp_group.world_size
        k = k[:num_tokens]

    if not skip_k_cache_insert:
        assert k is not None
        k, slot_mapping_for_cache = maybe_gather_indexer_k(
            k,
            slot_mapping,
            num_decode_tokens,
            use_pcp,
            pcp_shard_decode_requests=pcp_shard_decode_requests,
            group=cp_group,
        )
        # scale_fmt can be None, but the function expects str
        assert scale_fmt is not None
        assert not use_fp4_cache, "Unfused FP4 Insert is not supported yet"
        ops.indexer_k_quant_and_cache(
            k,
            kv_cache,
            slot_mapping_for_cache,
            quant_block_size,
            "mxfp8" if mqa_logits_use_mx_scales() else scale_fmt,
        )
    dense_mha_layer = _resolve_layer_name(dense_mha_metadata_layer_name)
    if dense_mha_layer and should_skip_indexer_scoring(
        attn_metadata.get(dense_mha_layer), forward_context.cudagraph_runtime_mode
    ):
        # Deliberately leave the buffer untouched; clearing it would be
        # unnecessary work.
        return topk_indices_buffer

    # The buffer must be pre-filled with -1 (the "no token" sentinel) before the
    # top-k kernels scatter valid indices into it. On the fused deepseek_v32
    # nvidia path, _fused_norm_rope_kernel already cleared the same
    # [:num_tokens, :topk] region earlier in this forward, so skip the redundant
    # fill.
    # D16_INDEXER_OVERLAP_V1: SM120 fused decode and ragged prefill write every
    # [0, top_k) slot of every row (including -1 padding for visible < top_k or
    # visible == 0), so pre-filling -1 is redundant on pure SM120 decode or
    # pure SM120 prefill steps whose chunks contiguously cover all rows and
    # columns of topk_indices_buffer[: hidden_states.shape[0]].
    _skip_fill = False
    if (
        not skip_topk_buffer_clear
        and dcp_world_size == 1
        and envs.VLLM_SPARSE_INDEXER_SKIP_REDUNDANT_TOPK_FILL
    ):
        if has_decode and not has_prefill:
            _dm = attn_metadata_narrowed.decode
            if (
                _dm is not None
                and _dm.indices is None
                and not _dm.requires_padding
                and attn_metadata_narrowed.num_decode_tokens == hidden_states.shape[0]
                and attn_metadata_narrowed.num_decode_tokens > 0
                and attn_metadata_narrowed.num_decode_tokens % _dm.decode_lens.shape[0]
                == 0
            ):
                from vllm.model_executor.layers.sparse_indexer.sm120_decode import (
                    _fused_sm120_indexer,
                )

                _next_n_eff = (
                    attn_metadata_narrowed.num_decode_tokens // _dm.decode_lens.shape[0]
                )
                if _dm.seq_lens.shape[1] == _next_n_eff and _fused_sm120_indexer():
                    _skip_fill = True
        elif (
            has_prefill
            and not has_decode
            and prefill_metadata is not None
            and prefill_metadata.shardq_gather_indices is None
            and topk_indices_buffer.shape[1] == topk_tokens
            and q_quant.shape[0] >= hidden_states.shape[0]
        ):
            from vllm.model_executor.kernels.attention.dsa.sm120_dsa_indexer import (
                use_sm120_dsa_indexer,
            )

            if use_sm120_dsa_indexer(
                topk_backend,
                num_heads=q_quant.shape[1],
                head_dim=head_dim,
                topk=topk_tokens,
                full_context=True,
                use_mx_scales=not use_fp4_cache and mqa_logits_use_mx_scales(),
                use_fp4_cache=use_fp4_cache,
            ):
                _covered = 0
                _all_chunks_full_write = True
                for _chunk in prefill_metadata.chunks:
                    if _chunk.token_start != _covered or _chunk.token_end < _covered:
                        _all_chunks_full_write = False
                        break
                    _is_empty_chunk = (
                        _chunk.local_total_seq_lens == 0
                        or _chunk.token_end == _chunk.token_start
                    )
                    _is_sm120_chunk = (
                        _chunk.cu_seqlens_q is not None
                        and _chunk.q_causal_offsets is not None
                        and _chunk.pcp_deinterleave_idx is None
                    )
                    if not (_is_empty_chunk or _is_sm120_chunk):
                        _all_chunks_full_write = False
                        break
                    _covered = _chunk.token_end
                if _all_chunks_full_write and _covered == hidden_states.shape[0]:
                    _skip_fill = True
    if not skip_topk_buffer_clear and not _skip_fill:
        topk_indices_buffer[: hidden_states.shape[0]] = -1
    if has_prefill:
        run_prefill(
            attn_metadata_narrowed,
            forward_context,
            k_cache_prefix,
            kv_cache,
            q_quant,
            q_scale,
            weights,
            topk_indices_buffer,
            head_dim=head_dim,
            quant_block_size=quant_block_size,
            topk_tokens=topk_tokens,
            max_model_len=max_model_len,
            use_fp4_cache=use_fp4_cache,
            dcp_rank=dcp_rank,
            dcp_world_size=dcp_world_size,
            cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
            dcp_direct_topk_max_rows=dcp_direct_topk_max_rows,
            candidate_blocks=candidate_blocks,
            candidate_block_size=candidate_block_size,
            candidate_write=candidate_write,
            topk_backend=topk_backend,
            logits_dtype=logits_dtype,
            fused_mqa_topk=fused_mqa_topk,
            compress_ratio=compress_ratio,
        )

    if has_decode:
        decode_state = run_decode_indexer_local(
            attn_metadata_narrowed,
            kv_cache,
            q_quant,
            q_scale,
            weights,
            topk_tokens=topk_tokens,
            head_dim=head_dim,
            max_model_len=max_model_len,
            topk_indices_buffer=topk_indices_buffer,
            use_fp4_cache=use_fp4_cache,
            dcp_world_size=dcp_world_size,
            cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
            candidate_blocks=candidate_blocks,
            candidate_block_size=candidate_block_size,
            candidate_write=candidate_write,
            topk_backend=topk_backend,
            logits_dtype=logits_dtype,
            chunk_decode=chunk_decode,
            decode_budget=decode_budget,
        )
        finish_decode_indexer_local(
            decode_state,
            dcp_rank=dcp_rank,
            dcp_world_size=dcp_world_size,
            cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
            dcp_direct_topk_max_rows=dcp_direct_topk_max_rows,
        )

    return topk_indices_buffer


def sparse_attn_indexer_fake(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor | None,
    k: torch.Tensor | None,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor | None,
    skip_k_cache_insert: bool,
    use_pcp: bool,
    pcp_shard_decode_requests: bool,
    dense_mha_metadata_layer_name: LayerNameType,
    use_fp4_cache: bool = False,
    dcp_rank: int = 0,
    dcp_world_size: int = 1,
    cp_kv_cache_interleave_size: int = 1,
    skip_topk_buffer_clear: bool = False,
    candidate_blocks: torch.Tensor | None = None,
    candidate_block_size: int = 0,
    candidate_write: bool = False,
    topk_backend: str = "auto",
    logits_dtype: torch.dtype = torch.float32,
    dcp_direct_topk_max_rows: int = 0,
    cp_group_name: str | None = None,
    compress_ratio: int = 1,
) -> torch.Tensor:
    return topk_indices_buffer


# The upstream module registers `vllm::sparse_attn_indexer` with this
# implementation; importing it last makes either module register the op.
import vllm.model_executor.layers.sparse_attn_indexer  # noqa: E402, F401
