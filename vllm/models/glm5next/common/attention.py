# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Glm5NextTextConfig

import vllm.envs as envs
from vllm.config import (
    CacheConfig,
    VllmConfig,
    get_current_vllm_config,
)
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import (
    low_batch_bf16_gemm,
    register_low_batch_shape,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import LayerNorm, RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.mla import MLAModules, MultiHeadLatentAttentionWrapper
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.dequant_linear import bf16_linear
from vllm.model_executor.layers.quantization.online.base import (
    OnlineQuantizationConfig,
)
from vllm.model_executor.layers.quantization.online.fp8 import OnlineLinearBase
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding, get_rope
from vllm.model_executor.layers.sparse_attn_indexer import (
    fuse_indexer_wk_weights_proj,
    init_indexer_wk_weights_proj,
)
from vllm.model_executor.models.deepseek_v2 import (
    DeepSeekV2FusedQkvAProjLinear,
    DeepseekV32IndexerCache,
    yarn_get_mscale,
)
from vllm.model_executor.utils import maybe_disable_graph_partition, refill_derived
from vllm.models.common.ops import (
    fused_q_kv_rmsnorm,
    fused_q_kv_rmsnorm_fp8_quant,
)
from vllm.models.common.ops.fp8_token_quant import (
    can_pdl_fp8_token_quant,
    per_token_fp8_quant_pdl,
)
from vllm.models.common.ops.sequence_parallel import sp_all_gather
from vllm.models.glm5next.common.sparse_indexer import (
    MXFP4_BLOCK_SIZE,
    _gather_kpool_prefill_kernel,
)
from vllm.models.glm5next.nvidia.ops.kpool_compress import (
    fwht128_quant_fp8,
    fwht128_quant_mxfp4,
)
from vllm.models.glm5next.sparse_indexer import SparseAttnIndexerKpool
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv, next_power_of_2
from vllm.v1.attention.backends.mla.indexer import (
    Glm5NextIndexerBackend,
    dsa_indexer_uses_fp4,
)
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayerConfig,
    MLAAttentionSpec,
)

logger = init_logger(__name__)

# Shared torch.compile config for the indexer's small-kernel leaves. The MLA
# indexer runs under breakable-CG (CompilationMode.NONE), which blocks FX-graph
# fusion of the surrounding eager ops; carving each cluster into its own
# @torch.compile leaf (backend==inductor) still fuses them. Matches the
# grouped_topk / _cast_sigmoid leaf pattern.
_INDEXER_COMPILE = dict(
    dynamic=True,
    backend=current_platform.simple_compile_backend,
    options=maybe_disable_graph_partition(current_platform.simple_compile_backend),
)


@torch.compile(**_INDEXER_COMPILE)
def _fused_indexer_k_norm(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, dim: int, eps: float
) -> torch.Tensor:
    # Fuse fp32 cast + layer_norm + cast-back (was 3 kernels) into one.
    return F.layer_norm(x.float(), (dim,), weight, bias, eps).type_as(x)


@torch.compile(**_INDEXER_COMPILE)
def _fused_indexer_weight_scale(
    weights: torch.Tensor, q_scale: torch.Tensor, scale: float
) -> torch.Tensor:
    # Fuse the weight-scaling muls (was 2 kernels) into one. `scale` folds
    # softmax_scale (head_dim**-0.5) and n_head**-0.5 into a single constant.
    return (weights.unsqueeze(-1) * q_scale * scale).squeeze(-1)


@torch.compile(**_INDEXER_COMPILE)
def _fused_indexer_weight_scale_fp4(
    weights: torch.Tensor, scale: float
) -> torch.Tensor:
    # MXFP4 applies per-32 UE8M0 Q/K scales inside the MMA, so weights carry
    # only softmax_scale * n_head**-0.5.
    return weights * scale


@torch.compile(**_INDEXER_COMPILE)
def _pad_indexer_heads(x: torch.Tensor, pad: int) -> torch.Tensor:
    # DeepGEMM MQA-logits needs num_heads in {32,64}; zero-pad the head dim.
    # Fuse new_zeros + cat (was 2 kernels) into one. Pad values are zero (exact
    # in fp8 e4m3 and zero-weight in the logits sum), so numerically a no-op.
    return torch.cat([x, x.new_zeros(x.shape[0], pad, *x.shape[2:])], dim=1)


class Glm5NextIndexerCache(DeepseekV32IndexerCache):
    """Indexer K cache that stores kpool-compressed entries.

    Setting `tokens_per_state = index_kpool` on the KV cache spec makes vLLM's
    indexer metadata builder emit pool-granular `slot_mapping` /
    `seq_lens` / `cu_seq_lens` / `page_table` for free, and shrinks the
    cache allocation store one state per `index_kpool` tokens. The pool
    *content* (softmax-weighted sum vs keep-every-Nth) is computed by the
    kpool compress kernel inside the indexer op — the cache only provides the
    addressing, which is identical for both schemes.

    The indexer shares one block with the co-located MLA (a single
    `MLAAttentionSpec` / block_table), so `block_size` is the model-wide
    `cache_config.block_size`. DeepGEMM's paged-MQA kernel takes 32- or
    64-state pages. The indexer backend declares the sizes its reader supports.
    """

    def __init__(
        self,
        *,
        head_dim: int,
        dtype: torch.dtype,
        prefix: str,
        cache_config,
        index_kpool: int,
    ):
        super().__init__(
            head_dim=head_dim, dtype=dtype, prefix=prefix, cache_config=cache_config
        )
        assert index_kpool > 1, "Glm5NextIndexerCache expects index_kpool > 1"
        self._index_kpool = index_kpool
        self._backend = Glm5NextIndexerBackend.for_config(get_current_vllm_config())

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        from dataclasses import replace

        layer_config = super().get_kv_cache_config(vllm_config)
        # ``tokens_per_state`` is the KV-spec representation of kpool
        # compression in the current cache-layout API.
        assert isinstance(layer_config.spec, MLAAttentionSpec)
        return replace(
            layer_config,
            spec=replace(layer_config.spec, tokens_per_state=self._index_kpool),
        )

    def get_attn_backend(self):
        return self._backend


class Glm5NextTailCache(DeepseekV32IndexerCache):
    """Paged circular buffer for the kpool indexer's in-progress (tail) pool.

    Holds the trailing incomplete pool's raw K + gate score: one block of
    `ring` slots per request, overwritten in place by `pos % ring`
    as decode/spec-decode advances. Prefill seeds it (instead of discarding the
    tail raw K+gate); the connector transfers it across PD; decode reads it to
    compress the boundary pool correctly. `CircularBufferManager` provides the
    no-prune, 1-block/req allocation that lets the in-progress pool survive
    across steps and across transfer.

    Stores raw bf16 K (`head_dim`) as the "K" half of each block and the
    bf16 gate score (`head_dim`) as the "V" half -- not the fp8-compressed
    entry, which lives in `Glm5NextIndexerCache`.
    """

    def __init__(
        self,
        *,
        head_dim: int,
        dtype: torch.dtype,
        prefix: str,
        cache_config,
        index_kpool: int,
    ):
        super().__init__(
            head_dim=head_dim, dtype=dtype, prefix=prefix, cache_config=cache_config
        )
        assert index_kpool > 1, "Glm5NextTailCache expects index_kpool > 1"
        self._index_kpool = index_kpool

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        # The two head slots form [K, gate score] in the generic
        # [block, head, state, content] cache view.
        # Drafts are stashed before acceptance. With a one-pool ring, the
        # drafts behind a rejected pool-completing draft overwrite the keys
        # read by its redo.
        span = self._index_kpool + vllm_config.num_speculative_tokens
        ring = self._index_kpool * next_power_of_2(cdiv(span, self._index_kpool))
        # ring must divide the attention block size (a multiple of 128).
        assert self.cache_config.block_size % ring == 0, (
            f"Glm5NextTailCache: cache_config.block_size "
            f"({self.cache_config.block_size}) must be a multiple of the "
            f"tail ring ({ring})"
        )
        spec = AttentionSpec(
            block_size=ring,
            num_kv_heads=2,
            head_size=self.head_dim,
            head_size_v=0,
            dtype=torch.bfloat16,
            # Tiny per-request ring; every DCP rank keeps the full tail so the
            # rank owning a pool can compress it.
            dcp_sharded=False,
        )
        return CircularBufferManager.layer_config(spec)

    def get_attn_backend(self):
        from vllm.v1.attention.backends.mla.indexer import KpoolTailBackend

        return KpoolTailBackend


class Glm5NextIndexerWkWeightsLinear(MergedColumnParallelLinear):
    """Fused `wk`/`weights_proj`: returns `k` and the FP32 head gate.

    BF16 error in the gate can change near-tie pool rankings on long-context
    tasks, so the gate accumulates and outputs in FP32 (`low_batch_bf16_gemm`
    with FP32 accumulation on SM12x decode batches, or `torch.mm` against an
    FP32 weight copy built after loading). For the standard unquantized BF16
    path, `wk` projects only its own rows instead of computing and discarding
    the BF16 gate columns.
    """

    _gate_weight_fp32: torch.Tensor | None = None

    def __init__(self, input_size: int, output_sizes: list[int], **kwargs) -> None:
        super().__init__(input_size, output_sizes, **kwargs)
        if (
            len(output_sizes) == 2
            and isinstance(self.quant_method, UnquantizedLinearMethod)
            and self.bias is None
            and self.tp_size == 1
        ):
            register_low_batch_shape(input_size, output_sizes[0], torch.bfloat16)
            register_low_batch_shape(input_size, output_sizes[1], torch.float32)

    def process_weights_after_loading(self) -> None:
        """Build the FP32 gate weight from the loaded weights; reloads refill it
        in place."""
        head_dim = self.output_sizes[0]
        gate = self.weight.data[head_dim:, :].t().contiguous().float()
        refill_derived(self, "_gate_weight_fp32", gate)

    def forward(self, input_: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        head_dim = self.output_sizes[0]
        if (
            isinstance(self.quant_method, UnquantizedLinearMethod)
            and self.bias is None
            and self.tp_size == 1
        ):
            wk_weight = self.weight[:head_dim]
            gate_weight = self.weight[head_dim:]
            k = low_batch_bf16_gemm(input_, wk_weight, input_.dtype)
            if k is None:
                k = F.linear(input_, wk_weight)
            weights = low_batch_bf16_gemm(input_, gate_weight, torch.float32)
            if weights is None:
                assert self._gate_weight_fp32 is not None
                weights = torch.mm(input_.float(), self._gate_weight_fp32)
            return k, weights
        kw, _ = super().forward(input_)
        assert self._gate_weight_fp32 is not None
        return kw[:, :head_dim], torch.mm(input_.float(), self._gate_weight_fp32)


class Indexer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        config: Glm5NextTextConfig,
        hidden_size: int,
        q_lora_rank: int,
        quant_config: QuantizationConfig | None,
        cache_config: CacheConfig | None,
        topk_indices_buffer: torch.Tensor | None,
        prefix: str = "",
    ):
        super().__init__()
        self.vllm_config = vllm_config
        self.config = config
        self.quant_config = quant_config
        # self.indexer_cfg = config.attn_module_list_cfg[0]["attn_index"]
        # Indexer is only constructed for v32 configs, where these sparse-indexer
        # fields are guaranteed populated; narrow away the `int | None` declared
        # on Glm5NextTextConfig for the optional-indexer case.
        assert config.index_topk is not None
        assert config.index_n_heads is not None
        assert config.index_head_dim is not None
        assert config.index_kpool is not None
        self.topk_tokens = config.index_topk
        self.n_head = config.index_n_heads  # 64
        self.head_dim = config.index_head_dim  # 128
        self.rope_dim = config.qk_rope_head_dim  # 64
        self.index_kpool = config.index_kpool
        self.q_lora_rank = q_lora_rank  # 1536

        # kpool
        self.index_kpool_compress_ape = nn.Parameter(
            torch.zeros(self.index_kpool, self.head_dim, dtype=torch.float32)
        )
        # Keep the checkpoint name ``index_kpool_compress_gate`` without a
        # ``.weight`` suffix. F.linear consumes its [head_dim, hidden_size] shape.
        self.index_kpool_compress_gate = nn.Parameter(
            torch.empty(self.head_dim, hidden_size, dtype=torch.bfloat16)
        )
        register_low_batch_shape(hidden_size, self.head_dim, torch.bfloat16)

        # No tensor parallel, replicated. Forward online quantization targets
        # when the MLA layer suppresses the checkpoint quant_config (FP8/Quark).
        wq_b_prefix = f"{prefix}.wq_b"
        wq_b_quant_config = quant_config
        if wq_b_quant_config is None and vllm_config.quant_config is not None:
            online_cfg = (
                vllm_config.quant_config
                if isinstance(vllm_config.quant_config, OnlineQuantizationConfig)
                else vllm_config.quant_config.online_quantization_config
            )
            if (
                online_cfg is not None
                and online_cfg.resolve_quant_method_cls(ReplicatedLinear, wq_b_prefix)
                is not None
            ):
                wq_b_quant_config = vllm_config.quant_config
        self.wq_b = ReplicatedLinear(
            self.q_lora_rank,
            self.head_dim * self.n_head,
            bias=False,
            quant_config=wq_b_quant_config,
            prefix=wq_b_prefix,
        )
        # wk + weights_proj run as one BF16 GEMM (wk_weights_proj); unlike the
        # rest of the indexer, wk may be block-FP8 in the checkpoint
        init_indexer_wk_weights_proj(
            self,
            hidden_size,
            vllm_config.quant_config,
            prefix,
            fused_linear_cls=Glm5NextIndexerWkWeightsLinear,
        )
        self.k_norm = LayerNorm(self.head_dim, eps=1e-6, dtype=torch.float32)
        self.softmax_scale = self.head_dim**-0.5

        # Hadamard-128 rotation of the indexer query is fused with the FP8
        # quant (see forward: fwht128_quant_fp8) -- no precomputed matrix.

        self.scale_fmt = "ue8m0"
        self.use_fp4_cache = dsa_indexer_uses_fp4(vllm_config)
        if self.use_fp4_cache:
            self.quant_block_size = MXFP4_BLOCK_SIZE
            k_cache_head_dim = self.head_dim // 2 + self.head_dim // MXFP4_BLOCK_SIZE
        else:
            self.quant_block_size = 128  # TODO: get from config
            k_cache_head_dim = (
                self.head_dim + self.head_dim // self.quant_block_size * 4
            )
        self.topk_indices_buffer = topk_indices_buffer

        # FP8: head_dim bytes e4m3 + 4 bytes fp32 scale = 132 B/pool.
        # MXFP4: head_dim/2 bytes e2m1 + head_dim/32 bytes ue8m0 = 68 B/pool.
        self.k_cache = Glm5NextIndexerCache(
            head_dim=k_cache_head_dim,
            dtype=torch.uint8,
            prefix=f"{prefix}.k_cache",
            cache_config=cache_config,
            index_kpool=self.index_kpool,
        )
        # Paged tail cache (in-progress pool's raw K + gate score). Written by
        # prefill (seeds the boundary pool) and decode (per-step stash); read by
        # the decode kernel to compress the boundary pool. Transferred across PD
        # so the decode side sees the prefill tail. See CircularBufferManager.
        self.tail_cache = Glm5NextTailCache(
            head_dim=self.head_dim,
            dtype=torch.bfloat16,
            prefix=f"{prefix}.tail_cache",
            cache_config=cache_config,
            index_kpool=self.index_kpool,
        )
        self.max_pool_len = vllm_config.model_config.max_model_len // self.index_kpool
        self.prefix = prefix
        from vllm.v1.attention.backends.mla.indexer import get_max_prefill_buffer_size

        self.max_total_seq_len = (
            get_max_prefill_buffer_size(vllm_config) // self.index_kpool
        )
        self.indexer_op = SparseAttnIndexerKpool(
            self.k_cache,
            self.quant_block_size,
            self.scale_fmt,
            self.topk_tokens,
            self.head_dim,
            self.max_pool_len,
            self.max_total_seq_len,
            self.topk_indices_buffer,
            use_fp4_cache=self.use_fp4_cache,
            tail_cache=self.tail_cache,
        )
        parallel_config = vllm_config.parallel_config
        if (
            envs.VLLM_SPARSE_INDEXER_TP_SPLIT
            and parallel_config.tensor_parallel_size > 1
            and parallel_config.decode_context_parallel_size == 1
        ):
            # The TP-split decode all-gathers each rank's int32 pool top-k
            # rows; declare them so the PCIe IPC all-gather tunes their width.
            kpool = self.index_kpool
            self.tp_all_gather_width = (
                self.topk_tokens // kpool if kpool > 1 else self.topk_tokens
            )
            self.tp_all_gather_dtype = torch.int32
        elif parallel_config.decode_context_parallel_size > 1:
            kpool = self.index_kpool
            select_k = self.topk_tokens // kpool if kpool > 1 else self.topk_tokens
            self.dcp_all_gather_widths: tuple[tuple[int, torch.dtype], ...] = (
                (select_k * 2, torch.float32),
                (select_k, torch.int32),
            )
            self.dcp_prefill_all_gather_widths: tuple[tuple[int, torch.dtype], ...] = (
                (select_k, torch.bfloat16),
                (select_k, torch.int32),
            )
        _gather_kpool_prefill_kernel.register_warmup(
            tail_cache=self.tail_cache,
            head_dim=self.head_dim,
            kpool=self.index_kpool,
            dtype=torch.bfloat16,
        )

    def process_weights_after_loading(self) -> None:
        """Refresh the fused projection and FP32 gate after loading."""
        fuse_indexer_wk_weights_proj(self)
        self.wk_weights_proj.process_weights_after_loading()

    def project_inputs(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k, weights = self.wk_weights_proj(hidden_states)
        gate_score = low_batch_bf16_gemm(
            hidden_states, self.index_kpool_compress_gate, hidden_states.dtype
        )
        if gate_score is None:
            gate_score = F.linear(hidden_states, self.index_kpool_compress_gate)
        return k, weights, gate_score

    accepts_quantized_qr = True

    def forward(
        self,
        hidden_states: torch.Tensor,
        qr: torch.Tensor | QuantizedActivation,
        positions,
        rotary_emb,
        projected_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        q, _ = self.wq_b(qr)
        q = q.view(-1, self.n_head, self.head_dim)
        k, weights, gate_score = (
            self.project_inputs(hidden_states)
            if projected_inputs is None
            else projected_inputs
        )

        k = _fused_indexer_k_norm(
            k, self.k_norm.weight, self.k_norm.bias, self.head_dim, self.k_norm.eps
        )

        if self.rope_dim > 0:
            q_pe, q_nope = torch.split(
                q, [self.rope_dim, self.head_dim - self.rope_dim], dim=-1
            )
            k_pe, k_nope = torch.split(
                k, [self.rope_dim, self.head_dim - self.rope_dim], dim=-1
            )

            q_pe, k_pe = rotary_emb(positions, q_pe, k_pe.unsqueeze(1))
            # Note: RoPE (NeoX) can introduce extra leading dimensions during
            # compilation so we need to reshape back to token-flattened shapes
            q_pe = q_pe.reshape(-1, self.n_head, self.rope_dim)
            k_pe = k_pe.reshape(-1, 1, self.rope_dim)

            # `rotary_emb` is shape-preserving; `q_pe` is already
            # [num_tokens, n_head, rope_dim].
            q = torch.cat([q_pe, q_nope], dim=-1)
            # `k_pe` is [num_tokens, 1, rope_dim] (MQA).
            k = torch.cat([k_pe.squeeze(-2), k_nope], dim=-1)
        # else: qk_rope_head_dim=0 — no rope component. q is already
        # [num_tokens, n_head, head_dim] and k is [num_tokens, head_dim] (all
        # nope), so skip the rope split / rotary / cat entirely; otherwise the
        # split/reshape would build 0-element tensors (breaks dynamo tracing).

        # Rotate Q into the cached K basis before computing MQA logits.
        # Fusing the fp32 FWHT and quantization avoids an intermediate HBM
        # round-trip and bf16 matrix-rounding bias.
        assert self.head_dim == 128
        assert self.scale_fmt == "ue8m0"
        q = q.view(-1, self.head_dim)
        if self.use_fp4_cache:
            assert self.quant_block_size == MXFP4_BLOCK_SIZE
            q_fp4, q_scale = fwht128_quant_mxfp4(q)
            q_fp4 = q_fp4.view(-1, self.n_head, self.head_dim // 2)
            q_scale = q_scale.view(-1, self.n_head, self.head_dim // MXFP4_BLOCK_SIZE)
            weights = _fused_indexer_weight_scale_fp4(
                weights, self.softmax_scale * self.n_head**-0.5
            )
            if self.n_head < 32:
                pad = 32 - self.n_head
                q_fp4 = _pad_indexer_heads(q_fp4, pad)
                q_scale = _pad_indexer_heads(q_scale, pad)
                weights = _pad_indexer_heads(weights, pad)
            q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor] = (
                q_fp4,
                q_scale,
            )
        else:
            assert self.quant_block_size == 128
            q_fp8, q_scale = fwht128_quant_fp8(q)
            q_fp8 = q_fp8.view(-1, self.n_head, self.head_dim)
            q_scale = q_scale.view(-1, self.n_head, 1)

            weights = _fused_indexer_weight_scale(
                weights, q_scale, self.softmax_scale * self.n_head**-0.5
            )

            # DeepGEMM's MQA-logits kernels (fp8_mqa_logits /
            # fp8_fp4_paged_mqa_logits) require num_heads in {32, 64}; this
            # checkpoint uses index_n_heads=16. Zero-pad q and the per-head
            # weights: logits are a weights-weighted sum over heads, so
            # zero-weight padded heads contribute exactly nothing.
            if self.n_head < 32:
                pad = 32 - self.n_head
                q_fp8 = _pad_indexer_heads(q_fp8, pad)
                weights = _pad_indexer_heads(weights, pad)
            q_quant = q_fp8

        return self.indexer_op(
            hidden_states,
            q_quant,
            k,
            weights,
            gate_score=gate_score,
            compress_ape=self.index_kpool_compress_ape,
            index_kpool=self.index_kpool,
            positions=positions,
        )

    def write_k_cache_only(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        rotary_emb: RotaryEmbedding | None,
    ) -> None:
        """Project K/gate and update indexer K + tail caches without scoring."""
        k, _, gate_score = self.project_inputs(hidden_states)
        k = _fused_indexer_k_norm(
            k, self.k_norm.weight, self.k_norm.bias, self.head_dim, self.k_norm.eps
        )
        if self.rope_dim > 0:
            assert rotary_emb is not None
            k_pe, k_nope = torch.split(
                k, [self.rope_dim, self.head_dim - self.rope_dim], dim=-1
            )
            k_pe_3d = k_pe.unsqueeze(1)
            # Dummy query tensor prevents in-place RoPE from rotating k_pe twice.
            _, k_pe_rot = rotary_emb(positions, torch.empty_like(k_pe_3d), k_pe_3d)
            k = torch.cat([k_pe_rot.reshape(-1, self.rope_dim), k_nope], dim=-1)
        self.indexer_op.write_k_cache_only(
            k,
            gate_score=gate_score,
            compress_ape=self.index_kpool_compress_ape,
            index_kpool=self.index_kpool,
            positions=positions,
        )


class Glm5NextMLAAttention(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        config: Glm5NextTextConfig,
        hidden_size: int,
        num_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int | None,
        kv_lora_rank: int,
        max_position_embeddings: int = 8192,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        topk_indices_buffer: torch.Tensor | None = None,
        input_size: int | None = None,
        skip_rope: bool | None = False,
        shardq_eligible: bool = False,
        sequence_parallel_input: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.sequence_parallel_input = sequence_parallel_input

        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank

        self.num_heads = num_heads
        tp_size = get_tensor_model_parallel_world_size()
        assert num_heads % tp_size == 0
        self.num_local_heads = num_heads // tp_size

        self.scaling = self.qk_head_dim**-0.5
        self.max_position_embeddings = max_position_embeddings

        # Use input_size for projection input dimensions if provided,
        # otherwise default to hidden_size (used in Eagle3 Deepseek with MLA)
        proj_input_size = input_size if input_size is not None else self.hidden_size

        def proj(build: Callable[..., LinearBase]) -> LinearBase:
            # Without a quant_config, the model runs these projections in
            # BF16; a quantized checkpoint may store them in FP8. A layer that
            # online quantization targets explicitly keeps that method.
            if quant_config is not None:
                return build(quant_config=quant_config)
            layer = build(quant_config=vllm_config.quant_config)
            if isinstance(layer.quant_method, OnlineLinearBase):
                return layer
            return bf16_linear(build, vllm_config.quant_config)

        if self.q_lora_rank is not None:
            self.fused_qkv_a_proj = proj(
                partial(
                    DeepSeekV2FusedQkvAProjLinear,
                    proj_input_size,
                    [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                    prefix=f"{prefix}.fused_qkv_a_proj",
                )
            )
        else:
            self.kv_a_proj_with_mqa = proj(
                partial(
                    ReplicatedLinear,
                    proj_input_size,
                    self.kv_lora_rank + self.qk_rope_head_dim,
                    bias=False,
                    prefix=f"{prefix}.kv_a_proj_with_mqa",
                )
            )

        if self.q_lora_rank is not None:
            self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
            self.q_b_proj = proj(
                partial(
                    ColumnParallelLinear,
                    self.q_lora_rank,
                    self.num_heads * self.qk_head_dim,
                    bias=False,
                    prefix=f"{prefix}.q_b_proj",
                )
            )
        else:
            self.q_proj = ColumnParallelLinear(
                proj_input_size,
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
        self.o_proj = proj(
            partial(
                RowParallelLinear,
                self.num_heads * self.v_head_dim,
                self.hidden_size,
                bias=False,
                prefix=f"{prefix}.o_proj",
            )
        )

        # `Glm5NextTextConfig` is NoPE-only and so declares no `rope_parameters`;
        # a checkpoint may still ship one.
        rope_parameters = getattr(config, "rope_parameters", None)

        if not skip_rope:
            assert rope_parameters is not None
            if rope_parameters["rope_type"] != "default":
                rope_parameters["rope_type"] = (
                    "deepseek_llama_scaling"
                    if rope_parameters.get("attention_factor") == 1.0
                    else "deepseek_yarn"
                )

            self.rotary_emb: RotaryEmbedding | None = get_rope(
                qk_rope_head_dim,
                max_position=max_position_embeddings,
                rope_parameters=rope_parameters,
                is_neox_style=False,
            )

            if (
                rope_parameters["rope_type"] != "default"
                and rope_parameters["rope_type"] == "deepseek_yarn"
            ):
                mscale_all_dim = rope_parameters.get("mscale_all_dim", False)
                scaling_factor = rope_parameters["factor"]
                mscale = yarn_get_mscale(scaling_factor, float(mscale_all_dim))
                self.scaling = self.scaling * mscale * mscale
        else:
            self.rotary_emb = None

        self.is_v32 = config.index_topk is not None

        if self.is_v32:
            self.indexer_rope_emb: RotaryEmbedding | None = get_rope(
                qk_rope_head_dim,
                max_position=max_position_embeddings,
                rope_parameters=rope_parameters,
                is_neox_style=not config.indexer_rope_interleave,
            )
            # The sparse indexer projects from the MLA q-lora rank, which is
            # always set for v32 MLA configs; narrow away the `int | None`.
            assert q_lora_rank is not None
            self.indexer: Indexer | None = Indexer(
                vllm_config,
                config,
                hidden_size,
                q_lora_rank,
                quant_config,
                cache_config,
                topk_indices_buffer,
                f"{prefix}.indexer",
            )

        else:
            self.indexer_rope_emb = None
            self.indexer = None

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
            indexer=self.indexer,
            indexer_rotary_emb=self.indexer_rope_emb,
            is_sparse=self.is_v32,
            topk_indices_buffer=topk_indices_buffer,
        )

        self.mla_attn = MultiHeadLatentAttentionWrapper(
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
            skip_topk=False,
            fuse_qkv_rmsnorm=True,
            shardq_eligible=shardq_eligible,
        )
        if (
            self.sequence_parallel_input
            and tp_size > 1
            and self.q_lora_rank is not None
            and self.indexer is not None
        ):
            self.tp_all_gather_width = (
                self.q_lora_rank
                + self.kv_lora_rank
                + self.qk_rope_head_dim
                + 2 * self.indexer.head_dim
                + 2 * self.indexer.n_head
            )

    def forward_kv_cache_only(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> None:
        """Populate indexer and MLA KV caches without Q projections or attention."""
        if self.q_lora_rank is not None:
            qkv_lora = self.fused_qkv_a_proj(hidden_states)[0]
            kv_lora = qkv_lora[:, self.q_lora_rank :]
        else:
            kv_lora = self.kv_a_proj_with_mqa(hidden_states)[0]
        kv_c, k_pe = kv_lora.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_c_normed = self.kv_a_layernorm(kv_c.contiguous())
        k_pe = k_pe.unsqueeze(1)
        if self.rotary_emb is not None:
            # Dummy query tensor prevents in-place RoPE from rotating k_pe twice.
            _, k_pe = self.rotary_emb(positions, torch.empty_like(k_pe), k_pe)
        if self.indexer is not None and self.is_v32:
            self.indexer.write_k_cache_only(
                hidden_states, positions, self.indexer_rope_emb
            )
        self.mla_attn.mla_attn.update_kv_cache_only(kv_c_normed, k_pe)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        output_rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.sequence_parallel_input:
            if positions.shape[0] >= 512:
                return self.forward_sequence_parallel(hidden_states, positions)
            hidden_states = sp_all_gather(hidden_states)[: positions.shape[0]]
        if output_rows is not None:
            attn_out = self.mla_attn(positions, hidden_states, skip_o_proj=True)
            return self.o_proj(attn_out[output_rows])[0]
        # The wrapper also runs the sparse indexer before MLA attention.
        return self.mla_attn(positions, hidden_states)

    def forward_sequence_parallel(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        assert self.q_lora_rank is not None and self.indexer is not None
        qkv_in = (
            per_token_fp8_quant_pdl(hidden_states)
            if hidden_states.ndim == 2
            and hidden_states.stride(1) == 1
            and can_pdl_fp8_token_quant(self.fused_qkv_a_proj, hidden_states.shape[1])
            else hidden_states
        )
        qkv, _ = self.fused_qkv_a_proj(qkv_in)
        k, weights, gate_score = self.indexer.project_inputs(hidden_states)
        # Reinterpret the FP32 head gates to preserve their precision in BF16 storage.
        projections = (qkv, k, gate_score, weights.view(torch.bfloat16))
        gathered = sp_all_gather(torch.cat(projections, dim=-1))[: positions.shape[0]]
        qkv, k, gate_score, weights_bits = gathered.split(
            [x.shape[-1] for x in projections], dim=-1
        )
        q_c, kv_c, k_pe = qkv.split(
            [self.q_lora_rank, self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        if can_pdl_fp8_token_quant(
            self.q_b_proj, q_c.shape[1]
        ) and can_pdl_fp8_token_quant(self.indexer.wq_b, q_c.shape[1]):
            q_c_in, kv_c = fused_q_kv_rmsnorm_fp8_quant(
                q_c,
                kv_c,
                self.q_a_layernorm.weight.data,
                self.kv_a_layernorm.weight.data,
                self.q_a_layernorm.variance_epsilon,
            )
        else:
            q_c_in, kv_c = fused_q_kv_rmsnorm(
                q_c,
                kv_c,
                self.q_a_layernorm.weight.data,
                self.kv_a_layernorm.weight.data,
                self.q_a_layernorm.variance_epsilon,
            )
        q = self.q_b_proj(q_c_in)[0].view(-1, self.num_local_heads, self.qk_head_dim)
        k_pe = k_pe.unsqueeze(1)
        if self.rotary_emb is not None:
            q[..., self.qk_nope_head_dim :], k_pe = self.rotary_emb(
                positions, q[..., self.qk_nope_head_dim :], k_pe
            )
        # The indexer op only needs a full-length tensor for its shape/device.
        self.indexer(
            qkv,
            q_c_in,
            positions,
            self.indexer_rope_emb,
            projected_inputs=(k, weights_bits.view(torch.float32), gate_score),
        )
        attn = self.mla_attn.mla_attn
        attn.impl.record_logical_topk_ready()  # type: ignore[attr-defined]
        attn_out = attn(
            q,
            kv_c,
            k_pe,
            output_shape=(positions.shape[0], self.num_local_heads * self.v_head_dim),
        )
        o_in = (
            per_token_fp8_quant_pdl(attn_out)
            if attn_out.ndim == 2
            and attn_out.stride(1) == 1
            and getattr(self.o_proj, "input_is_parallel", True)
            and can_pdl_fp8_token_quant(self.o_proj, attn_out.shape[1])
            else attn_out
        )
        return self.o_proj(o_in)[0]
