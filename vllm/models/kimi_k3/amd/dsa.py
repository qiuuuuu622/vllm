# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3.1 DSA (DeepSeek Sparse Attention) for the kimi_k3 stack on ROCm.

Ports `nvidia/dsa.py`: the indexer runs through
`SparseAttnIndexer.forward_hip` (the DeepSeek V3.2 ROCm pattern) and the
sparse MLA layers are served by ROCM_AITER_MLA_SPARSE over the fp8_ds_mla
cache. The DeepGEMM-only 32/64 index-head zero padding is dropped: the ROCm
indexer kernels take the native head count.
"""

import functools
import math
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import nn

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CacheConfig, VllmConfig, get_current_vllm_config
from vllm.distributed import get_dcp_group, get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.mla import (
    MLAModules,
    MultiHeadLatentAttentionWrapper,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
from vllm.model_executor.layers.sparse_indexer.dcp_aggregate import DcpTopkAggregator
from vllm.model_executor.utils import refill_derived
from vllm.models.kimi_k3.common.dsa_cache import KimiK3IndexerCache
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backends.mla import indexer as v32_indexer
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata
from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
    _rocm_aiter_sparse_attn_indexer_impl,
    indexer_k_quant_and_cache_triton,
    rocm_fp8_paged_mqa_logits,
)
from vllm.v1.worker.ubatching import (
    dbo_current_ubatch_id,
    dbo_handoff_slot,
    dbo_token_rows,
)

from .ops.fp4_indexer import decode_layout, decode_tile_size, score_paged, store_keys
from .ops.fp4_indexer_prefill import prefill_chunks, prefill_workspace_bytes

logger = init_logger(__name__)


@triton.jit
def _index_weights_kernel(
    values,
    scales,
    output,
    value_stride,
    weight_scale,
    softmax_scale,
    NUM_HEADS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.arange(0, BLOCK)
    value = tl.load(values + row * value_stride + head, head < NUM_HEADS, 0)
    # Preserve the projection dtype's rounding before the FP32 scale products.
    value = (value.to(tl.float32) * weight_scale).to(values.dtype.element_ty)
    scale = tl.load(scales + row * NUM_HEADS + head, head < NUM_HEADS, 0)
    weight = value.to(tl.float32) * scale * softmax_scale
    tl.store(output + row * NUM_HEADS + head, weight, head < NUM_HEADS)


@triton.jit
def _strided_layer_norm_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    x_stride0,
    out_stride0,
    eps,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    x = tl.load(x_ptr + row * x_stride0 + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / D
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / D
    inv_std = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = (diff * inv_std) * w + b
    tl.store(
        out_ptr + row * out_stride0 + cols,
        y.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def _dsa_indexer_prep_kernel(
    q_ptr,
    q_stride0,
    q_stride1,
    v_ptr,
    v_stride0,
    k_ptr,
    k_stride0,
    kw_ptr,
    kb_ptr,
    q_fp8_ptr,
    q_fp8_stride0,
    q_fp8_stride1,
    w_out_ptr,
    w_out_stride0,
    k_out_ptr,
    k_out_stride0,
    weight_scale,
    softmax_scale,
    eps,
    fp8_min: tl.constexpr,
    fp8_max: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
):
    """Fuse DSA indexer K LayerNorm, Q per-head UE8M0 FP8 quant, and weight
    scaling into one launch (grid = (M, NUM_HEADS + 1))."""
    row = tl.program_id(0)
    pid_h = tl.program_id(1)
    if pid_h < NUM_HEADS:
        q_cols = tl.arange(0, HEAD_BLOCK)
        q_mask = q_cols < HEAD_DIM
        q_vals = tl.load(
            q_ptr + row * q_stride0 + pid_h * q_stride1 + q_cols,
            mask=q_mask,
            other=0.0,
        ).to(tl.float32)
        absmax = tl.max(tl.abs(q_vals), axis=0)
        scale_raw = tl.maximum(absmax * (1.0 / fp8_max), 1e-10)
        scale = tl.math.exp2(tl.ceil(tl.log2(scale_raw)))
        q_scaled = tl.clamp(q_vals / scale, fp8_min, fp8_max).to(
            q_fp8_ptr.dtype.element_ty
        )
        tl.store(
            q_fp8_ptr + row * q_fp8_stride0 + pid_h * q_fp8_stride1 + q_cols,
            q_scaled,
            mask=q_mask,
        )
        v_raw = tl.load(v_ptr + row * v_stride0 + pid_h)
        # Match _index_weights_kernel: round weight_scale in projection dtype.
        v_rounded = (v_raw.to(tl.float32) * weight_scale).to(v_ptr.dtype.element_ty)
        weight = v_rounded.to(tl.float32) * scale * softmax_scale
        tl.store(w_out_ptr + row * w_out_stride0 + pid_h, weight)
    else:
        k_cols = tl.arange(0, HEAD_BLOCK)
        k_mask = k_cols < HEAD_DIM
        k_vals = tl.load(
            k_ptr + row * k_stride0 + k_cols, mask=k_mask, other=0.0
        ).to(tl.float32)
        mean = tl.sum(k_vals, axis=0) / HEAD_DIM
        diff = tl.where(k_mask, k_vals - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / HEAD_DIM
        inv_std = tl.rsqrt(var + eps)
        kw = tl.load(kw_ptr + k_cols, mask=k_mask, other=1.0).to(tl.float32)
        kb = tl.load(kb_ptr + k_cols, mask=k_mask, other=0.0).to(tl.float32)
        k_normed = (diff * inv_std) * kw + kb
        tl.store(
            k_out_ptr + row * k_out_stride0 + k_cols,
            k_normed.to(k_out_ptr.dtype.element_ty),
            mask=k_mask,
        )


@triton.jit
def _apply_sigmoid_gate_kernel(
    x_ptr,
    g_ptr,
    out_ptr,
    x_stride0,
    g_stride0,
    out_stride0,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * x_stride0 + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + row * g_stride0 + cols, mask=mask, other=0.0).to(tl.float32)
    y = x * tl.sigmoid(g)
    tl.store(
        out_ptr + row * out_stride0 + cols,
        y.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def _apply_sigmoid_gate(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Compute `x * sigmoid(g)` without materializing a contiguous copy of `g`."""
    if (
        x.is_cuda
        and x.ndim == 2
        and g.ndim == 2
        and x.shape == g.shape
        and x.stride(-1) == 1
        and g.stride(-1) == 1
        and x.shape[0] > 0
    ):
        out = torch.empty_like(x)
        n = x.shape[1]
        block_n = 256
        _apply_sigmoid_gate_kernel[(x.shape[0], triton.cdiv(n, block_n))](
            x,
            g,
            out,
            x.stride(0),
            g.stride(0),
            out.stride(0),
            N=n,
            BLOCK_N=block_n,
            num_warps=4,
        )
        return out
    return x * g.sigmoid()


def yarn_get_mscale(scale: float = 1, mscale: float = 1) -> float:
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


class KimiK3DSAIndexerKNorm(nn.Module):
    """Bias-full fp32 LayerNorm for the DSA indexer shared key.

    weight/bias load and stay in fp32; a copy in the activation dtype is cached
    so the fp32 round trip does not cost two casts per call. F.layer_norm still
    accumulates in fp32 for a bf16 input, so the only numeric change is that
    weight/bias multiply in the activation dtype.
    """

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.normalized_shape = (dim,)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(dim, dtype=torch.float32))

        # Not persistent: derived from weight/bias rather than loaded from a
        # checkpoint, so state_dict() keeps exporting fp32.
        self.weight_bf16: torch.Tensor | None
        self.bias_bf16: torch.Tensor | None
        self.register_buffer("weight_bf16", None, persistent=False)
        self.register_buffer("bias_bf16", None, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            x.is_cuda
            and x.ndim == 2
            and not x.is_contiguous()
            and x.stride(-1) == 1
            and x.shape[0] > 0
        ):
            d = self.normalized_shape[0]
            out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
            _strided_layer_norm_kernel[(x.shape[0],)](
                x,
                self.weight,
                self.bias,
                out,
                x.stride(0),
                out.stride(0),
                self.eps,
                D=d,
                BLOCK=triton.next_power_of_2(d),
                num_warps=4,
            )
            return out
        weight, bias = self.weight_bf16, self.bias_bf16
        if weight is None or weight.dtype != x.dtype:
            weight = self.weight.to(x.dtype)
            bias = self.bias.to(x.dtype)
            # nn.Module.__setattr__ is expensive, and mutating a buffer during
            # tracing would bake this branch into the captured graph.
            if not torch.compiler.is_compiling():
                self.weight_bf16, self.bias_bf16 = weight, bias
        return F.layer_norm(x, self.normalized_shape, weight, bias, self.eps)


def _can_use_dcp_prefill_scores(
    m: DeepseekV32IndexerMetadata | None,
    num_tokens: int,
    scores: torch.Tensor | None,
    mla_metadata: object = None,
) -> bool:
    if m is None or scores is None or not m.num_prefills:
        return False
    if getattr(m, "use_pcp", False) or num_tokens > scores.shape[0]:
        return False
    if getattr(mla_metadata, "dcp_prefill_gather", None) is not None:
        return False
    if m.prefill is not None and (
        m.prefill.shardq_gather_indices is not None
        or any(chunk.dcp_kv_gather is not None for chunk in m.prefill.chunks)
    ):
        return False
    return True


@eager_break_during_capture
def _indexer(
    hidden: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    cache: torch.Tensor,
    out: torch.Tensor,
    scores: torch.Tensor,
    prefix: str,
    max_model_len: int,
    max_keys: int,
    rank: int,
    world: int,
    interleave: int,
    mla_prefix: str = "",
) -> None:
    metadata = get_forward_context().attn_metadata
    m = (
        cast(DeepseekV32IndexerMetadata, metadata[prefix])
        if isinstance(metadata, dict)
        else None
    )
    mla_m = (
        metadata.get(mla_prefix)
        if mla_prefix and isinstance(metadata, dict)
        else None
    )
    if m is None or m.num_prefills:
        _rocm_aiter_sparse_attn_indexer_impl(
            hidden,
            prefix,
            cache,
            q,
            k,
            weights,
            128,
            "ue8m0",
            out.shape[1],
            128,
            max_model_len,
            max_keys,
            out,
            cache_layout="NORMAL",
            dcp_rank=rank,
            dcp_world_size=world,
            cp_interleave=interleave,
            dcp_scores_buffer=scores
            if _can_use_dcp_prefill_scores(m, hidden.shape[0], scores, mla_m)
            else None,
        )
        return

    rows = m.num_decode_tokens
    assert rows <= scores.shape[0]
    indexer_k_quant_and_cache_triton(
        k[: m.slot_mapping.numel()],
        cache,
        m.slot_mapping,
        128,
        "ue8m0",
        cache_layout="NORMAL",
    )
    # Tracking already prepares causal token rows once in the shared builder.
    decode = m.decode
    assert decode is not None and not decode.requires_padding
    assert decode.seq_lens.numel() == rows
    assert decode.block_table.shape[0] == rows
    ends = decode.seq_lens.reshape(-1)
    width = (
        (max_model_len + world * interleave - 1) // (world * interleave)
    ) * interleave
    logits = rocm_fp8_paged_mqa_logits(
        q[:rows, None],
        cache.unsqueeze(-2),
        weights[:rows],
        decode.seq_lens,
        decode.block_table,
        decode.schedule_metadata,
        max_model_len=width,
        cache_layout="NORMAL",
    )
    rocm_aiter_ops.indexer_top_k_decode(
        logits,
        1,
        ends,
        out[:rows],
        out.shape[1],
        stable=True,
        values=scores[:rows],
    )
    out[rows : q.shape[0]].fill_(-1)


def _fake(
    hidden: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    cache: torch.Tensor,
    out: torch.Tensor,
    scores: torch.Tensor,
    prefix: str,
    max_model_len: int,
    max_keys: int,
    rank: int,
    world: int,
    interleave: int,
    mla_prefix: str = "",
) -> None:
    pass


direct_register_custom_op(
    op_name="kimi_dcp_score_indexer",
    op_func=_indexer,
    mutates_args=["cache", "out", "scores"],
    fake_impl=_fake,
)


def _select(logits, lengths, out, values=None):
    rows, width = logits.shape
    k = out.shape[1]
    if values is not None:
        from aiter.ops.topk import top_k_per_row_decode

        top_k_per_row_decode(
            logits, 1, lengths, out, rows, *logits.stride(), k, values=values
        )
    elif rocm_aiter_ops.is_indexer_top_k_supported(
        is_prefill=False,
        compress_ratio=1,
        num_rows=rows,
        max_valid_seq_len=width,
        topk_tokens=k,
    ):
        rocm_aiter_ops.indexer_top_k_decode(logits, 1, lengths, out, k)
    else:
        torch.ops._C.top_k_per_row_decode(
            logits, 1, lengths, out, rows, logits.stride(0), logits.stride(1), k
        )


@eager_break_during_capture
def _fp4_indexer(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    cache: torch.Tensor,
    out: torch.Tensor,
    prefix: str,
    max_model_len: int,
    dcp_rank: int = 0,
    dcp_world_size: int = 1,
    interleave: int = 1,
    weight_scale: float = 1.0,
    scores: torch.Tensor | None = None,
) -> None:
    metadata = get_forward_context().attn_metadata
    if not isinstance(metadata, dict):
        from vllm.config import get_current_vllm_config
        from vllm.v1.attention.backends.mla.indexer import (
            get_max_prefill_buffer_size,
        )

        config = get_current_vllm_config()
        _workspace = torch.empty(
            prefill_workspace_bytes(
                get_max_prefill_buffer_size(config),
                config.scheduler_config.max_num_seqs,
                dcp_world_size,
                interleave,
            ),
            device=q.device,
            dtype=torch.uint8,
        )
        return
    m = metadata[prefix]
    assert isinstance(m, DeepseekV32IndexerMetadata)
    store_keys(k[: m.slot_mapping.numel()], cache, m.slot_mapping)
    out[: q.shape[0]].fill_(-1)
    if m.num_prefills:
        assert m.prefill is not None
        prefill_chunks(
            q,
            weights,
            cache,
            out,
            m.prefill,
            dcp_world_size,
            interleave,
            weight_scale,
        )
    if m.num_decodes:
        decode = m.decode
        block_table = m.block_table
        assert decode is not None and block_table is not None
        if (
            decode.query_start_loc is not None
            and not decode.requires_padding
            and decode.seq_lens.numel() == m.num_decode_tokens
        ):
            # The builder already expands and DCP-localizes each causal bound.
            starts = decode.query_start_loc
            ends = decode.seq_lens.reshape(-1)
        else:
            starts, ends = decode_layout(
                m.seq_lens,
                decode.per_req_decode_lens,
                m.num_decode_tokens,
                dcp_rank,
                dcp_world_size,
                interleave,
            )
        tile_rows = decode_tile_size(
            max_model_len, block_table.shape[1] * 64, out.shape[1], q.shape[1]
        )
        score_rows = scores if not m.num_prefills else None
        for start in range(0, m.num_decode_tokens, tile_rows):
            end = min(start + tile_rows, m.num_decode_tokens)
            row_ends = ends[start:end]
            rel_starts = starts if start == 0 else starts - start
            logits = score_paged(
                q[start:end],
                cache,
                weights[start:end].float() * weight_scale,
                block_table[: starts.numel() - 1],
                rel_starts.clamp(0, end - start),
                row_ends,
                min(end - start, decode.write_max_decode_len or end - start),
            )
            selected = out[start:end]
            if score_rows is not None:
                # The sparse backend merges scores directly into local CSR slots.
                _select(logits, row_ends, selected, score_rows[start:end])
            else:
                _select(logits, row_ends, selected)
                DcpTopkAggregator(dcp_rank, dcp_world_size, interleave).merge(
                    logits, selected, out.shape[1]
                )


def _fp4_indexer_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    cache: torch.Tensor,
    out: torch.Tensor,
    prefix: str,
    max_model_len: int,
    dcp_rank: int = 0,
    dcp_world_size: int = 1,
    interleave: int = 1,
    weight_scale: float = 1.0,
    scores: torch.Tensor | None = None,
) -> None:
    return


direct_register_custom_op(
    op_name="kimi_fp4_indexer",
    op_func=_fp4_indexer,
    mutates_args=["cache", "out", "scores"],
    fake_impl=_fp4_indexer_fake,
)


class KimiK3DSAIndexer(nn.Module):
    """wq/wk/wv indexer projections with FP8 or MXFP4 scoring on ROCm.

    Forward quantizes the indexer query, folds the scales into the per-head
    weights and drives `torch.ops.vllm.rocm_aiter_sparse_attn_indexer` via
    `SparseAttnIndexer.forward_hip` with `cache_layout="NORMAL"`: the
    indexer pages are block-flat, which the Triton insert wrapper cannot infer
    from the cache shape alone. MXFP4 uses group scales and dedicated FlyDSL
    scoring with the same global token-index output contract.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        hidden_size: int,
        index_q_input_size: int,
        index_head_dim: int,
        index_num_heads: int,
        index_topk: int,
        rms_norm_eps: float,
        index_k_norm_type: str = "rmsnorm",
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        topk_indices_buffer: torch.Tensor | None = None,
        dcp_scores_buffer: torch.Tensor | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.index_head_dim = index_head_dim
        self.index_num_heads = index_num_heads
        self.indexer_weight_scale = self.index_num_heads**-0.5
        self.use_fp4 = v32_indexer.dsa_indexer_uses_fp4(vllm_config)
        if self.use_fp4 and (
            index_head_dim != 128 or index_num_heads not in (16, 32, 64)
        ):
            raise ValueError("Kimi MXFP4 requires head_dim=128 and 16/32/64 heads")
        self._parallel_config = vllm_config.parallel_config
        # MLAModules contract: MultiHeadLatentAttention asserts the indexer
        # exposes topk_tokens.
        self.topk_tokens = index_topk
        self.wq_index = ReplicatedLinear(
            index_q_input_size,
            self.index_num_heads * self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wq_index",
        )
        # The indexer query projection (wq_index) may be quantized in fp8
        # checkpoints, while the shared-key (wk_index) and per-head weights
        # (wv_index) projections are stored in bf16.
        self.wk_index = ReplicatedLinear(
            hidden_size,
            self.index_head_dim,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.wk_index",
        )
        self.wv_index = ReplicatedLinear(
            hidden_size,
            self.index_num_heads,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.wv_index",
        )
        self.k_index_norm: nn.Module
        if index_k_norm_type == "layernorm":
            self.k_index_norm = KimiK3DSAIndexerKNorm(
                self.index_head_dim, eps=rms_norm_eps
            )
        elif index_k_norm_type == "rmsnorm":
            self.k_index_norm = RMSNorm(self.index_head_dim, eps=rms_norm_eps)
        else:
            raise ValueError(
                f"dsa_config.index_k_norm_type must be 'rmsnorm' or "
                f"'layernorm', got {index_k_norm_type!r}"
            )

        # Index cache scales use ue8m0 (power-of-2 rounding at write), the
        # convention of upstream DeepSeek V3.2; the scoring kernels read the
        # scales as full fp32, which is exact for power-of-2 values.
        self.scale_fmt = "ue8m0"
        self.quant_block_size = self.index_head_dim
        self.index_softmax_scale = self.index_head_dim**-0.5
        # FP8: 128 values + one FP32 scale. MXFP4: 64 packed value bytes
        # + four UE8M0 group scales. Both formats add four scale bytes.
        self.k_cache = KimiK3IndexerCache(
            head_dim=(self.index_head_dim // 2 if self.use_fp4 else self.index_head_dim)
            + 4,
            dtype=torch.uint8,
            prefix=f"{prefix}.k_cache",
            cache_config=cast(CacheConfig, cache_config),
        )
        self.max_model_len = vllm_config.model_config.max_model_len
        self.max_total_seq_len = v32_indexer.get_max_prefill_buffer_size(vllm_config)
        self.topk_indices_buffer = topk_indices_buffer
        self._mla_layer_name: str = ""
        self.dcp_scores = None
        self.dcp_scores_prefill_state: list[bool] = [False] * (
            2 if vllm_config.parallel_config.use_ubatching else 1
        )
        if vllm_config.parallel_config.decode_context_parallel_size > 1:
            assert topk_indices_buffer is not None
            if dcp_scores_buffer is not None:
                self.dcp_scores = dcp_scores_buffer
            else:
                spec = vllm_config.speculative_config
                rows = max(
                    vllm_config.scheduler_config.max_num_seqs
                    * (1 + (spec.num_speculative_tokens if spec else 0)),
                    vllm_config.compilation_config.max_cudagraph_capture_size or 0,
                )
                self.dcp_scores = torch.empty(
                    (rows, self.topk_tokens),
                    dtype=torch.float32,
                    device=topk_indices_buffer.device,
                )
        self.indexer_op = (
            None
            if self.use_fp4
            else SparseAttnIndexer(
                self.k_cache,
                self.quant_block_size,
                self.scale_fmt,
                self.topk_tokens,
                self.index_head_dim,
                self.max_model_len,
                self.max_total_seq_len,
                topk_indices_buffer,
                cache_layout="NORMAL",
            )
        )

    @property
    def cp_interleave(self) -> int:
        return self._parallel_config.cp_kv_cache_interleave_size

    def _quantize_index_q_and_weights(
        self,
        index_q: torch.Tensor,
        index_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """FP8-quantize the indexer query and fold scales into the weights.

        Fold the query, head-count and softmax scales into FP32 weights,
        preserving the projection dtype's intermediate rounding.
        """
        q_flat = index_q.reshape(-1, self.index_head_dim).contiguous()
        q_fp8, q_scale = per_token_group_quant_fp8(
            q_flat,
            self.quant_block_size,
            column_major_scales=False,
            use_ue8m0=True,
        )
        q_fp8 = q_fp8.view(index_q.shape)
        weights = torch.empty(
            (index_q.shape[0], self.index_num_heads),
            dtype=torch.float32,
            device=index_q.device,
        )
        if index_q.shape[0]:
            _index_weights_kernel[(index_q.shape[0],)](
                index_weights,
                q_scale,
                weights,
                index_weights.stride(0),
                self.indexer_weight_scale,
                self.index_softmax_scale,
                NUM_HEADS=self.index_num_heads,
                BLOCK=triton.next_power_of_2(self.index_num_heads),
            )
        return q_fp8, weights

    def forward(
        self,
        hidden_states: torch.Tensor,
        index_q_input: torch.Tensor | None,
        positions: torch.Tensor | None = None,
        rotary_emb: nn.Module | None = None,
        precomputed_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if index_q_input is None:
            # q_lora_rank is None: MultiHeadLatentAttention.forward_native
            # passes q_c=None, so the indexer query reads hidden_states.
            index_q_input = hidden_states
        index_q = self.wq_index(index_q_input)[0].view(
            -1, self.index_num_heads, self.index_head_dim
        )
        if precomputed_kv is not None:
            index_k_raw, index_v = precomputed_kv
            if (
                not self.use_fp4
                and isinstance(self.k_index_norm, KimiK3DSAIndexerKNorm)
                and self.quant_block_size == self.index_head_dim
                and self.scale_fmt == "ue8m0"
                and index_q.is_cuda
                and index_k_raw.is_cuda
                and index_v.is_cuda
                and index_q.shape[0] > 0
                and index_q.stride(-1) == 1
                and index_k_raw.stride(-1) == 1
                and index_v.stride(-1) == 1
                and not envs.VLLM_BATCH_INVARIANT
            ):
                m = index_q.shape[0]
                fp8_dtype = current_platform.fp8_dtype()
                finfo = torch.finfo(fp8_dtype)
                q_fp8 = torch.empty(
                    index_q.shape, dtype=fp8_dtype, device=index_q.device
                )
                weights = torch.empty(
                    (m, self.index_num_heads),
                    dtype=torch.float32,
                    device=index_q.device,
                )
                index_k = torch.empty(
                    index_k_raw.shape,
                    dtype=index_k_raw.dtype,
                    device=index_k_raw.device,
                )
                _dsa_indexer_prep_kernel[(m, self.index_num_heads + 1)](
                    index_q,
                    index_q.stride(0),
                    index_q.stride(1),
                    index_v,
                    index_v.stride(0),
                    index_k_raw,
                    index_k_raw.stride(0),
                    self.k_index_norm.weight,
                    self.k_index_norm.bias,
                    q_fp8,
                    q_fp8.stride(0),
                    q_fp8.stride(1),
                    weights,
                    weights.stride(0),
                    index_k,
                    index_k.stride(0),
                    self.indexer_weight_scale,
                    self.index_softmax_scale,
                    self.k_index_norm.eps,
                    fp8_min=finfo.min,
                    fp8_max=finfo.max,
                    NUM_HEADS=self.index_num_heads,
                    HEAD_DIM=self.index_head_dim,
                    HEAD_BLOCK=triton.next_power_of_2(self.index_head_dim),
                    num_warps=2,
                )
                return self._dispatch_fp8_indexer(
                    hidden_states, q_fp8, index_k, weights
                )
            if not isinstance(self.k_index_norm, KimiK3DSAIndexerKNorm):
                index_k_raw = index_k_raw.contiguous()
            index_k = self.k_index_norm(index_k_raw)
        else:
            index_k = self.k_index_norm(self.wk_index(hidden_states)[0])
            index_v = self.wv_index(hidden_states)[0]
        if self.use_fp4:
            self.dcp_scores_prefill_state[dbo_current_ubatch_id()] = False
            dcp = get_dcp_group()
            assert self.topk_indices_buffer is not None
            with dbo_handoff_slot(dcp.world_size > 1):
                torch.ops.vllm.kimi_fp4_indexer(
                    index_q,
                    index_k,
                    index_v,
                    self.k_cache.kv_cache,
                    dbo_token_rows(self.topk_indices_buffer),
                    self.k_cache.prefix,
                    self.max_model_len,
                    dcp.rank_in_group,
                    dcp.world_size,
                    self.cp_interleave,
                    self.indexer_weight_scale * self.index_softmax_scale,
                    dbo_token_rows(self.dcp_scores)
                    if self.dcp_scores is not None
                    else None,
                )
            return self.topk_indices_buffer
        q_fp8, weights = self._quantize_index_q_and_weights(index_q, index_v)
        return self._dispatch_fp8_indexer(hidden_states, q_fp8, index_k, weights)

    def _dispatch_fp8_indexer(
        self,
        hidden_states: torch.Tensor,
        q_fp8: torch.Tensor,
        index_k: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        # Under a dummy run kv_cache is an empty placeholder and the op takes
        # its workspace-reservation path.
        indexer_op = self.indexer_op
        assert indexer_op is not None
        if self.dcp_scores is not None:
            assert self.topk_indices_buffer is not None
            metadata = get_forward_context().attn_metadata
            layer_m = (
                cast(DeepseekV32IndexerMetadata, metadata.get(self.k_cache.prefix))
                if isinstance(metadata, dict)
                else None
            )
            mla_m = (
                metadata.get(self._mla_layer_name)
                if self._mla_layer_name and isinstance(metadata, dict)
                else None
            )
            scores = dbo_token_rows(self.dcp_scores)
            self.dcp_scores_prefill_state[dbo_current_ubatch_id()] = (
                _can_use_dcp_prefill_scores(
                    layer_m, hidden_states.shape[0], scores, mla_m
                )
            )
            with dbo_handoff_slot(indexer_op.dcp_world_size > 1):
                torch.ops.vllm.kimi_dcp_score_indexer(
                    hidden_states,
                    q_fp8,
                    index_k,
                    weights,
                    self.k_cache.kv_cache,
                    dbo_token_rows(self.topk_indices_buffer),
                    scores,
                    self.k_cache.prefix,
                    self.max_model_len,
                    self.max_total_seq_len,
                    indexer_op.dcp_rank,
                    indexer_op.dcp_world_size,
                    indexer_op._parallel_config.cp_kv_cache_interleave_size,
                    self._mla_layer_name,
                )
            return self.topk_indices_buffer
        return indexer_op.forward_hip(hidden_states, q_fp8, index_k, weights)


# Kimi K3.1 DSA fused 4-proj shape: 2112 + 1536 + 128 + 32 = 3808, K = 7168.
# 3808 is only 32-aligned; padding +32 zero rows to 3840 (64/96/128/256-aligned)
# enables wave-quantized gfx950 FlyDSL HGEMM tiles with zero N-tail.
_DSA_FUSED_4PROJ_UNPADDED_N = 3808
_DSA_FUSED_4PROJ_PADDED_N = 3840
_DSA_FUSED_4PROJ_K = 7168
_DSA_FUSED_4PROJ_FLYDSL_TILES: tuple[
    tuple[int, int, int, int, int, int, int, int, int], ...
] = (
    # (max_m, block_m, block_n, block_k, stages, split_k, m_waves, n_waves, k_waves)
    (4, 16, 64, 64, 8, 7, 1, 2, 1),
    (8, 16, 16, 256, 4, 1, 1, 1, 2),
    (16, 16, 64, 64, 8, 4, 1, 2, 1),
    (32, 32, 64, 128, 4, 4, 1, 4, 1),
    (64, 64, 64, 64, 8, 4, 4, 2, 1),
    (96, 96, 64, 64, 4, 4, 2, 2, 1),
    (128, 128, 64, 64, 4, 4, 4, 2, 1),
    (192, 96, 64, 64, 4, 2, 2, 2, 1),
    (256, 128, 128, 64, 4, 4, 4, 2, 1),
)


@functools.cache
def _get_flydsl_hgemm() -> Any:
    try:
        from aiter.ops.flydsl.gemm_kernels import flydsl_hgemm

        return flydsl_hgemm
    except Exception:
        return None


def _select_dsa_fused_4proj_flydsl_tile(
    m: int,
) -> tuple[int, int, int, int, int, int, int, int] | None:
    if m <= 0:
        return None
    for max_m, bm, bn, bk, stages, split_k, mw, nw, kw in _DSA_FUSED_4PROJ_FLYDSL_TILES:
        if m <= max_m:
            return (bm, bn, bk, stages, split_k, mw, nw, kw)
    return None


def _kimi_dsa_fused_4proj_gemm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    if (
        hidden_states.is_cuda
        and hidden_states.ndim == 2
        and weight.ndim == 2
        and hidden_states.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.shape == (_DSA_FUSED_4PROJ_PADDED_N, _DSA_FUSED_4PROJ_K)
        and hidden_states.shape[1] == _DSA_FUSED_4PROJ_K
        and weight.is_contiguous()
        and not envs.VLLM_BATCH_INVARIANT
        and rocm_aiter_ops.is_enabled()
    ):
        tile = _select_dsa_fused_4proj_flydsl_tile(hidden_states.shape[0])
        if tile is not None:
            from vllm.platforms.rocm import on_gfx950

            if on_gfx950():
                flydsl_hgemm = _get_flydsl_hgemm()
                if flydsl_hgemm is not None:
                    bm, bn, bk, stages, split_k, mw, nw, kw = tile
                    x = (
                        hidden_states
                        if hidden_states.is_contiguous()
                        else hidden_states.contiguous()
                    )
                    return flydsl_hgemm(
                        x,
                        weight,
                        block_m=bm,
                        block_n=bn,
                        block_k=bk,
                        stages=stages,
                        split_k=split_k,
                        m_waves=mw,
                        n_waves=nw,
                        k_waves=kw,
                        group_m=0,
                        policy="ft",
                    )
    return F.linear(hidden_states, weight)


def _kimi_dsa_fused_4proj_gemm_fake(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    return hidden_states.new_empty((hidden_states.shape[0], weight.shape[0]))


direct_register_custom_op(
    op_name="kimi_dsa_fused_4proj_gemm",
    op_func=_kimi_dsa_fused_4proj_gemm,
    fake_impl=_kimi_dsa_fused_4proj_gemm_fake,
)


class _KimiK3DSAMLAWrapper(MultiHeadLatentAttentionWrapper):
    """DSA MLA wrapper that fuses the four BF16 `hidden_states` projections
    (`fused_qkv_a_proj`, `g_proj`, `wk_index`, `wv_index`) into one GEMM on
    gfx950, sharing the concatenated weight storage in place via
    `refill_derived` so IPC preload and weight reloads remain intact."""

    _merged_input_weight: torch.Tensor | None = None
    _merged_input_splits: tuple[int, ...] = ()
    _merged_input_unpadded_rows: int = 0

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._merged_input_weight = None
        self._merged_input_splits = ()
        self._merged_input_unpadded_rows = 0

    @torch.no_grad()
    def process_weights_after_loading(self) -> None:
        from vllm.platforms.rocm import on_gfx950

        if (
            not on_gfx950()
            or not rocm_aiter_ops.is_enabled()
            or envs.VLLM_BATCH_INVARIANT
            or self.q_lora_rank is None
            or self.fused_qkv_a_proj is None
            or self.g_proj is None
            or self.skip_topk
            or not isinstance(self.indexer, KimiK3DSAIndexer)
        ):
            self._merged_input_weight = None
            self._merged_input_splits = ()
            self._merged_input_unpadded_rows = 0
            return
        layers: tuple[nn.Module, ...] = (
            self.fused_qkv_a_proj,
            self.g_proj,
            self.indexer.wk_index,
            self.indexer.wv_index,
        )
        weights: list[torch.Tensor] = []
        for layer in layers:
            weight = getattr(layer, "weight", None)
            if (
                not isinstance(
                    getattr(layer, "quant_method", None), UnquantizedLinearMethod
                )
                or not isinstance(weight, torch.Tensor)
                or weight.dtype != torch.bfloat16
                or getattr(layer, "bias", None) is not None
                or weight.ndim != 2
                or weight.shape[1] != self.hidden_size
            ):
                self._merged_input_weight = None
                self._merged_input_splits = ()
                self._merged_input_unpadded_rows = 0
                return
            weights.append(weight)
        cat_weights = torch.cat(weights, dim=0)
        unpadded_rows = int(cat_weights.shape[0])
        if (
            unpadded_rows == _DSA_FUSED_4PROJ_UNPADDED_N
            and self.hidden_size == _DSA_FUSED_4PROJ_K
        ):
            pad_rows = _DSA_FUSED_4PROJ_PADDED_N - unpadded_rows
            cat_weights = torch.cat(
                (
                    cat_weights,
                    cat_weights.new_zeros((pad_rows, self.hidden_size)),
                ),
                dim=0,
            )
        merged = refill_derived(
            self,
            "_merged_input_weight",
            cat_weights,
        )
        start = 0
        splits: list[int] = []
        for weight in weights:
            rows = int(weight.shape[0])
            weight.data = merged[start : start + rows]
            splits.append(rows)
            start += rows
        self._merged_input_splits = tuple(splits)
        self._merged_input_unpadded_rows = unpadded_rows

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        llama_4_scaling: torch.Tensor | None = None,
        skip_o_proj: bool = False,
    ) -> torch.Tensor:
        if (
            self._merged_input_weight is None
            or hidden_states.dtype != torch.bfloat16
            or self.q_lora_rank is None
            or self.q_a_layernorm is None
            or self.q_b_proj is None
            or not isinstance(self.indexer, KimiK3DSAIndexer)
        ):
            return super().forward(
                positions,
                hidden_states,
                llama_4_scaling=llama_4_scaling,
                skip_o_proj=skip_o_proj,
            )

        merged_out = (
            torch.ops.vllm.kimi_dsa_fused_4proj_gemm(
                hidden_states, self._merged_input_weight
            )
            if hidden_states.is_cuda
            else F.linear(hidden_states, self._merged_input_weight)
        )
        unpadded_rows = self._merged_input_unpadded_rows
        if unpadded_rows and merged_out.shape[-1] != unpadded_rows:
            merged_out = merged_out[:, :unpadded_rows]
        qkv_lora, g_out, index_k_raw, index_v = merged_out.split(
            self._merged_input_splits, dim=-1
        )
        q_c, kv_lora = qkv_lora.split(
            [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
            dim=-1,
        )
        q_c = self.q_a_layernorm(q_c)
        kv_c, k_pe = kv_lora.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_c_normed = self.kv_a_layernorm(kv_c)
        k_pe = k_pe.unsqueeze(1)

        q = self.q_b_proj(q_c)[0]
        heads = self.num_heads
        if self.dcp_q_replicate:
            heads *= int(cast(Any, self.q_b_proj).group_size)
        q = q.view(-1, heads, self.qk_head_dim)

        if self.rotary_emb is not None:
            q[..., self.qk_nope_head_dim :], k_pe = self.rotary_emb(
                positions, q[..., self.qk_nope_head_dim :], k_pe
            )

        self.indexer(
            hidden_states,
            q_c,
            positions,
            self.indexer_rope_emb,
            precomputed_kv=(index_k_raw, index_v),
        )
        self.mla_attn.impl.record_logical_topk_ready()  # type: ignore[attr-defined]

        if llama_4_scaling is not None:
            q *= llama_4_scaling

        q_dcp_replicated = None
        if self.dcp_q_replicate:
            q_dcp_replicated, q = q, cast(Any, self.q_b_proj)._local_view(q)

        attn_out = self.mla_attn(
            q,
            kv_c_normed,
            k_pe,
            output_shape=(hidden_states.shape[0], self.num_heads * self.v_head_dim),
            q_dcp_replicated=q_dcp_replicated,
        )
        attn_out = _apply_sigmoid_gate(attn_out, g_out)
        if skip_o_proj:
            return attn_out
        return self.o_proj(attn_out)[0]


class KimiK3DSAAttention(nn.Module):
    """Kimi K3.1 DSA (DeepSeek Sparse Attention) inference path on ROCm.

    Same MLA projections as the dense Kimi-K3 MLA path, plus the DSA indexer
    wired through `MLAModules(is_sparse=True)` so the ROCM_AITER_MLA_SPARSE
    backend consumes the top-k indices.
    """

    def __init__(
        self,
        config: KimiLinearConfig,
        hidden_size: int,
        num_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int | None,
        kv_lora_rank: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        reduce_results: bool = True,
        topk_indices_buffer: torch.Tensor | None = None,
        dcp_scores_buffer: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if config.dsa_config is None:
            raise ValueError("dsa_config is required for KimiK3DSAAttention")
        vllm_config = get_current_vllm_config()
        parallel_config = vllm_config.parallel_config
        if parallel_config.prefill_context_parallel_size > 1:
            raise NotImplementedError(
                "Kimi-K3.1 DSA on ROCm does not support prefill context parallelism."
            )
        self.hidden_size = hidden_size
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim

        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank

        self.num_heads = num_heads
        tp_size = get_tensor_model_parallel_world_size()
        if num_heads % tp_size > 0:
            num_padded_heads = (num_heads + tp_size - 1) // tp_size * tp_size
            logger.warning_once(
                f"DSA num_heads {num_heads} is not divisible by tp_size "
                f"{tp_size}, will pad to {num_padded_heads} heads"
            )
            self.num_heads = num_padded_heads
        self.num_local_heads = self.num_heads // tp_size

        self.scaling = self.qk_head_dim**-0.5

        if self.q_lora_rank is not None:
            self.fused_qkv_a_proj = MergedColumnParallelLinear(
                self.hidden_size,
                [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.fused_qkv_a_proj",
                disable_tp=True,
            )
            self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
            self.q_b_proj = ColumnParallelLinear(
                self.q_lora_rank,
                self.num_heads * self.qk_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.q_b_proj",
            )
        else:
            self.kv_a_proj_with_mqa = ReplicatedLinear(
                self.hidden_size,
                self.kv_lora_rank + self.qk_rope_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.kv_a_proj_with_mqa",
            )
            self.q_proj = ColumnParallelLinear(
                self.hidden_size,
                self.num_heads * self.qk_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.q_proj",
            )
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_b_proj",
        )
        self.o_proj = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            self.hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        # NoPE-only: the production caller asserts mla_use_nope before
        # building this class; re-assert for direct construction.
        if not config.mla_use_nope:
            raise NotImplementedError(
                "Kimi-K3.1 DSA on ROCm is NoPE-only (requires mla_use_nope)"
            )
        self.rotary_emb = None
        # The YaRN mscale adjustment also runs under NoPE (it rescales the
        # attention softmax, independent of rotary application); nvidia/dsa.py
        # applies it identically.
        rope_parameters: dict = dict(getattr(config, "rope_parameters", None) or {})
        if rope_parameters.get("rope_type") not in (None, "default"):
            mscale_all_dim = rope_parameters.get("mscale_all_dim", False)
            scaling_factor = rope_parameters["factor"]
            mscale = yarn_get_mscale(scaling_factor, float(mscale_all_dim))
            self.scaling = self.scaling * mscale * mscale

        if config.mla_use_output_gate:
            self.g_proj = ColumnParallelLinear(
                self.hidden_size,
                self.v_head_dim * self.num_heads,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.g_proj",
            )

        dsa_config = config.dsa_config
        self.index_topk = dsa_config.index_topk
        self.index_head_dim = dsa_config.index_head_dim
        self.index_num_heads = dsa_config.index_num_heads
        if dsa_config.index_rope_dim != 0:
            raise NotImplementedError(
                "Kimi-K3.1 DSA on ROCm requires index_rope_dim == 0 "
                f"(got {dsa_config.index_rope_dim}); the index_rope path is not "
                "ported yet."
            )

        if topk_indices_buffer is None:
            raise ValueError(
                "KimiK3DSAAttention requires the model-level "
                "topk_indices_buffer created by KimiLinearModel"
            )
        self.topk_indices_buffer = topk_indices_buffer

        # Kimi-K3.1 has no index-share mechanism: every DSA layer builds
        # its own indexer; fail loudly on configs that ask for it.
        if getattr(dsa_config, "index_topk_freq", 1) not in (None, 1):
            raise NotImplementedError(
                "Kimi-K3.1 DSA does not support index_topk_freq != 1 "
                f"(index share), got {dsa_config.index_topk_freq}."
            )

        index_q_input_size = (
            self.q_lora_rank if self.q_lora_rank is not None else self.hidden_size
        )
        self.dsa_indexer = KimiK3DSAIndexer(
            vllm_config=vllm_config,
            hidden_size=self.hidden_size,
            index_q_input_size=index_q_input_size,
            index_head_dim=self.index_head_dim,
            index_num_heads=self.index_num_heads,
            index_topk=self.index_topk,
            rms_norm_eps=config.rms_norm_eps,
            index_k_norm_type=dsa_config.index_k_norm_type,
            cache_config=cache_config,
            quant_config=quant_config,
            topk_indices_buffer=self.topk_indices_buffer,
            dcp_scores_buffer=dcp_scores_buffer,
            prefix=f"{prefix}.dsa_indexer",
        )

        # The fp8_ds_mla normalization happens at config-verification time
        # (see the KimiK3 verifier in vllm/model_executor/models/config.py):
        # the runner resolves kv_cache_dtype from cache_config.cache_dtype
        # before the model is built; changing it inside the model would make
        # the spec dtype (bf16) inconsistent with the fp8_ds_mla page size.

        mla_modules = MLAModules(
            kv_a_layernorm=self.kv_a_layernorm,
            kv_b_proj=self.kv_b_proj,
            rotary_emb=self.rotary_emb,
            o_proj=self.o_proj,
            fused_qkv_a_proj=self.fused_qkv_a_proj
            if self.q_lora_rank is not None
            else None,
            kv_a_proj_with_mqa=self.kv_a_proj_with_mqa
            if self.q_lora_rank is None
            else None,
            q_a_layernorm=self.q_a_layernorm if self.q_lora_rank is not None else None,
            q_b_proj=self.q_b_proj if self.q_lora_rank is not None else None,
            q_proj=self.q_proj if self.q_lora_rank is None else None,
            g_proj=self.g_proj if (hasattr(self, "g_proj")) else None,
            indexer=self.dsa_indexer,
            indexer_rotary_emb=self.rotary_emb,
            is_sparse=True,
            topk_indices_buffer=self.topk_indices_buffer,
        )
        # Thin wrapper subclass (not KimiK3MultiHeadLatentAttentionWrapper,
        # whose fused decode Q-prep writes dense 576-wide rows incompatible
        # with 656-byte fp8_ds_mla records) that fuses the 4 BF16 input GEMMs.
        self.mla_attn = _KimiK3DSAMLAWrapper(
            self.hidden_size,
            self.num_local_heads,
            self.scaling,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.v_head_dim,
            self.q_lora_rank,
            self.kv_lora_rank,
            mla_modules,
            cache_config,
            quant_config,
            prefix,
        )
        self.dsa_indexer._mla_layer_name = self.mla_attn.mla_attn.layer_name

    def get_input_quant_key(self) -> None:
        # The generic MLA wrapper also feeds these activations to the gate.
        return None

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.mla_attn(positions, hidden_states)
