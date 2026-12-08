# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING, Any, ClassVar, cast

import torch
import torch.nn as nn
from transformers import DeepseekV2Config, DeepseekV3Config

import vllm.envs as envs
from vllm.compilation.breakable_cudagraph import (
    BreakableCUDAGraphCapture,
    eager_break_during_capture,
)
from vllm.config import CacheConfig, CUDAGraphMode, VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.distributed.parallel_state import get_tp_group
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.attention.b12x_mla_bmm import mla_bmm
from vllm.model_executor.layers.attention.kv_transfer_utils import (
    maybe_transfer_kv_layer,
)
from vllm.model_executor.layers.fusion.quant_activation import (
    FP8_E4M3_MIN_SCALE,
    QuantizedActivation,
)
from vllm.model_executor.layers.layernorm import LayerNorm, RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    DCPGroupColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.sparse_attn_indexer import (
    SparseAttnIndexer,
    fuse_indexer_wk_weights_proj,
    init_indexer_wk_weights_proj,
)
from vllm.model_executor.layers.sparse_indexer.batch import should_skip_indexer_scoring
from vllm.model_executor.layers.sparse_indexer.decode import (
    DecodeIndexerMergeState,
    finish_decode_indexer_local,
    run_decode_indexer_local,
)
from vllm.model_executor.layers.sparse_indexer.runtime import sparse_attn_indexer
from vllm.model_executor.models.deepseek_v2 import (
    DeepSeekV2FusedQkvAProjLinear,
    DeepseekV32IndexerCache,
    yarn_get_mscale,
)
from vllm.model_executor.models.utils import (
    compute_skip_topk_layers,
    extract_layer_index,
)
from vllm.model_executor.utils import replace_parameter
from vllm.models.common.ops.fp8_token_quant import (
    can_pdl_fp8_token_quant,
    per_token_fp8_quant_pdl,
)
from vllm.models.common.ops.sequence_parallel import sp_all_gather
from vllm.models.deepseek_v32.common.kernels import (
    fused_indexer_q,
    fused_norm_rope,
    fused_q,
)
from vllm.models.deepseek_v32.common.sp_pack import (
    PACK_KV_FP8_DS_MLA,
    PACK_KV_NONE,
    PACK_KV_NVFP4_SM120,
    compute_sp_qkv_pack_spec,
    pack_sp_qkv_rows,
    unpack_sp_qkv_and_cache,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata
from vllm.v1.attention.ops.dcp_v_first_int8_rs import MAX_FP8_REDUCE_ROW_DIM
from vllm.v1.attention.ops.pcp import (
    finalize_mla_pcp_decode,
    maybe_gather_mla_latent_cache_inputs,
)
from vllm.v1.attention.ops.shardq import shard_q, unshard_out
from vllm.v1.kv_cache_interface import is_quantized_kv_cache
from vllm.v1.worker.ubatching import dbo_enabled, dbo_handoff_slot, dbo_token_rows

if TYPE_CHECKING:
    from vllm.model_executor.layers.attention.mla_attention import MLACommonMetadata
    from vllm.v1.attention.backends.mla.index_group import (
        SparseMLAIndexGroupBuilder,
    )

_INDEXER_OVERLAP_STATES: dict[
    int,
    tuple[
        torch.cuda.Stream,
        torch.cuda.Stream,
        torch.cuda.Event,
        torch.cuda.Event,
    ],
] = {}


def _get_indexer_overlap_state(
    device: torch.device,
    main_stream: torch.cuda.Stream,
) -> tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event]:
    """Return a cached high-priority side stream distinct from `main_stream`."""
    dev_idx = (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index()
    )
    state = _INDEXER_OVERLAP_STATES.get(dev_idx)
    if state is None:
        # Two streams guarantee a distinct side stream even during capture.
        stream_a = torch.cuda.Stream(device=device, priority=-1)
        stream_b = torch.cuda.Stream(device=device, priority=-1)
        ev_fork = torch.cuda.Event()
        ev_join = torch.cuda.Event()
        state = (stream_a, stream_b, ev_fork, ev_join)
        _INDEXER_OVERLAP_STATES[dev_idx] = state
    stream_a, stream_b, ev_fork, ev_join = state
    side_stream = (
        stream_a if stream_a.cuda_stream != main_stream.cuda_stream else stream_b
    )
    return side_stream, ev_fork, ev_join


class DeepseekV32Indexer(nn.Module):
    indexer_cache_cls = DeepseekV32IndexerCache

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: DeepseekV2Config | DeepseekV3Config,
        hidden_size: int,
        q_lora_rank: int,
        quant_config: QuantizationConfig | None,
        cache_config: CacheConfig | None,
        topk_indices_buffer: torch.Tensor | None,
        prefix: str = "",
    ):
        super().__init__()
        self.topk_tokens = config.index_topk
        self.n_head = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.rope_dim = config.qk_rope_head_dim
        self.q_lora_rank = q_lora_rank

        self.wq_b = ReplicatedLinear(
            self.q_lora_rank,
            self.head_dim * self.n_head,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wq_b",
        )

        # wk + weights_proj run as one BF16 GEMM (wk_weights_proj)
        init_indexer_wk_weights_proj(self, hidden_size, quant_config, prefix)
        self.k_norm = LayerNorm(self.head_dim, eps=1e-6, dtype=torch.float32)
        self.softmax_scale = self.head_dim**-0.5

        self.scale_fmt = "ue8m0"
        self.quant_block_size = 128
        self.topk_indices_buffer = topk_indices_buffer

        assert cache_config is not None, "DeepSeek V3.2 indexer requires cache_config"
        self.k_cache = type(self).indexer_cache_cls(
            head_dim=self.head_dim + self.head_dim // self.quant_block_size * 4,
            dtype=torch.uint8,
            prefix=f"{prefix}.k_cache",
            cache_config=cache_config,
        )
        self.max_model_len = vllm_config.model_config.max_model_len
        self.prefix = prefix

        from vllm.v1.attention.backends.mla.indexer import (
            get_max_prefill_buffer_size,
        )

        self.max_total_seq_len = get_max_prefill_buffer_size(vllm_config)
        self.indexer_op = SparseAttnIndexer(
            self.k_cache,
            self.quant_block_size,
            self.scale_fmt,
            self.topk_tokens,
            self.head_dim,
            self.max_model_len,
            self.max_total_seq_len,
            self.topk_indices_buffer,
        )

    def process_weights_after_loading(self) -> None:
        fuse_indexer_wk_weights_proj(self)


class DeepseekV32Attention(MLAAttention):
    indexer: "DeepseekV32Indexer | None"
    indexer_cls: "type[DeepseekV32Indexer]" = DeepseekV32Indexer
    supports_pcp_dcp: ClassVar[bool] = True
    supports_sparse_pcp_cudagraph: bool = True
    supports_dcp_q_replicate: ClassVar[bool] = True

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: DeepseekV2Config | DeepseekV3Config,
        prefix: str,
        topk_indices_buffer: torch.Tensor | None = None,
        attn_backend: "type | None" = None,
        index_group_builder: "SparseMLAIndexGroupBuilder | None" = None,
    ) -> None:
        quant_config = vllm_config.quant_config
        cache_config = vllm_config.cache_config

        hidden_size = config.hidden_size
        qk_nope_head_dim = config.qk_nope_head_dim
        qk_rope_head_dim = config.qk_rope_head_dim
        v_head_dim = config.v_head_dim
        q_lora_rank = config.q_lora_rank
        kv_lora_rank = config.kv_lora_rank
        num_heads = config.num_attention_heads

        tp_size = get_tensor_model_parallel_world_size()
        assert num_heads % tp_size == 0
        num_local_heads = num_heads // tp_size
        qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        scaling = qk_head_dim**-0.5
        max_position_embeddings = getattr(config, "max_position_embeddings", 8192)

        # DSA checkpoints may use plain ("default") or yarn-scaled RoPE.
        if config.rope_parameters["rope_type"] != "default":
            config.rope_parameters["rope_type"] = (
                "deepseek_llama_scaling"
                if config.rope_parameters.get("attention_factor") == 1.0
                else "deepseek_yarn"
            )
        if config.rope_parameters["rope_type"] == "deepseek_yarn":
            mscale_all_dim = config.rope_parameters.get("mscale_all_dim", False)
            scaling_factor = config.rope_parameters["factor"]
            mscale = yarn_get_mscale(scaling_factor, float(mscale_all_dim))
            scaling = scaling * mscale * mscale

        layer_id = extract_layer_index(prefix)
        skip_topk = layer_id in compute_skip_topk_layers(config)

        num_hidden_layers = getattr(config, "num_hidden_layers", None)
        is_mtp_layer = num_hidden_layers is not None and layer_id >= num_hidden_layers

        kv_b_proj = ColumnParallelLinear(
            kv_lora_rank,
            num_heads * (qk_nope_head_dim + v_head_dim),
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_b_proj",
        )
        indexer = None
        if not skip_topk or is_mtp_layer:
            indexer = type(self).indexer_cls(
                vllm_config,
                config,
                hidden_size,
                q_lora_rank,
                quant_config,
                cache_config,
                topk_indices_buffer,
                prefix=f"{prefix}.indexer",
            )

        # The env var predates the config field and still wins if set explicitly.
        qrep_requested = (
            envs.VLLM_DCP_Q_REPLICATE
            if envs.is_set("VLLM_DCP_Q_REPLICATE")
            else bool(vllm_config.parallel_config.dcp_q_replicate)
        )
        qrep_enabled = (
            self.supports_dcp_q_replicate
            and qrep_requested
            and vllm_config.parallel_config.decode_context_parallel_size > 1
            and vllm_config.parallel_config.prefill_context_parallel_size <= 1
        )

        super().__init__(
            num_heads=num_local_heads,
            scale=scaling,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            kv_b_proj=kv_b_proj,
            dcp_q_replicate=qrep_enabled,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            use_sparse=True,
            indexer=indexer,
            topk_indices_buffer=topk_indices_buffer,
            index_group_builder=index_group_builder,
            attn_backend=attn_backend,
            # MTP draft steps reuse each token slot's top-k, which ShardQ's
            # compact per-rank layout would break.
            shardq_eligible=not is_mtp_layer,
        )

        parallel_config = vllm_config.parallel_config
        self.sequence_parallel_moe = (
            current_platform.is_cuda() and parallel_config.use_sequence_parallel_moe
        )
        self.num_local_heads = num_local_heads
        self.use_sp_shardq = (
            self.use_shardq
            and vllm_config.attention_config.sparse_mla_shard_q_mode == "fuse_sp"
            and self.sequence_parallel_moe
            and parallel_config.pipeline_parallel_size == 1
            and parallel_config.decode_context_parallel_size == 1
            and vllm_config.attention_config.hisparse_config is None
        )
        if self.use_sp_shardq:
            raise NotImplementedError(
                "sparse_mla_shard_q_mode='fuse_sp' is not supported with packed "
                "SP QKV rows"
            )
        self.num_query_heads = num_heads if self.use_sp_shardq else num_local_heads
        if indexer is not None:
            indexer.k_cache.use_sp_shardq = self.use_sp_shardq
        self.qk_head_dim = qk_head_dim
        self.indexer = indexer
        self.topk_indices_buffer = topk_indices_buffer
        self._tp_size = tp_size
        self._is_mtp_layer = is_mtp_layer

        self.skip_topk = False
        enable_short_prefill_scoring_skip = (
            not is_mtp_layer
            and not skip_topk
            and not self.use_pcp
            and current_platform.is_cuda_alike()
            and self.supports_dense_mha_prefill
        )
        self._dense_mha_metadata_layer_name = (
            self.layer_name if enable_short_prefill_scoring_skip else ""
        )

        fp8_attention = is_quantized_kv_cache(self.kv_cache_dtype)
        self._fp8_query = fp8_attention and self.impl.supports_quant_query_input
        self._fp8_kv_needs_view = fp8_attention and not self.kv_cache_dtype.endswith(
            "_ds_mla"
        )
        self._fuse_mla_cache_write = (
            self.hisparse_cache is None
            and self.attn_backend.uses_standard_mla_cache_layout(self.kv_cache_dtype)
        )

        self._index_rope_interleave = getattr(config, "indexer_rope_interleave", False)

        # Remaining MLA projections (registered on this module).
        self.fused_qkv_a_proj = DeepSeekV2FusedQkvAProjLinear(
            hidden_size,
            [q_lora_rank, kv_lora_rank + qk_rope_head_dim],
            quant_config=quant_config,
            prefix=f"{prefix}.fused_qkv_a_proj",
        )
        self.q_a_layernorm = RMSNorm(q_lora_rank, eps=config.rms_norm_eps)
        q_proj_cls = (
            DCPGroupColumnParallelLinear if qrep_enabled else ColumnParallelLinear
        )
        self.q_b_proj = q_proj_cls(
            q_lora_rank,
            num_heads * qk_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_b_proj",
            disable_tp=self.use_sp_shardq,
        )
        self.dcp_q_replicate = getattr(self.q_b_proj, "qrep_active", False)
        assert self.dcp_q_replicate == qrep_enabled
        self.kv_a_layernorm = RMSNorm(kv_lora_rank, eps=config.rms_norm_eps)

        self.o_proj = RowParallelLinear(
            num_heads * v_head_dim,
            hidden_size,
            bias=False,
            reduce_results=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        self.rotary_emb = get_rope(
            qk_rope_head_dim,
            max_position=max_position_embeddings,
            rope_parameters=config.rope_parameters,
            is_neox_style=False,
        )
        # Lightning indexer uses its own RoPE; interleave maps to non-NeoX.
        self.indexer_rope_emb = get_rope(
            qk_rope_head_dim,
            max_position=max_position_embeddings,
            rope_parameters=config.rope_parameters,
            is_neox_style=not getattr(config, "indexer_rope_interleave", False),
        )

    @classmethod
    def _get_overlap_decode_indexer_metadata(
        cls,
        indexer_prefix: str | None,
        prepare_mqa_query: bool,
        layer_attn_metadata: "MLACommonMetadata | None",
        forward_context: ForwardContext,
        dense_mha_layer: str = "",
    ) -> DeepseekV32IndexerMetadata | None:
        """Return decode indexer metadata when local indexer work can overlap
        on a side stream with `q_b_proj + W_UK + query_gather`."""
        if indexer_prefix is None or not prepare_mqa_query:
            return None
        attn_metadata_dict = forward_context.attn_metadata
        if layer_attn_metadata is None or not isinstance(attn_metadata_dict, dict):
            return None
        idx_meta = attn_metadata_dict.get(indexer_prefix)
        if (
            not isinstance(idx_meta, DeepseekV32IndexerMetadata)
            or idx_meta.decode is None
            or (idx_meta.prefill is not None and bool(idx_meta.prefill.chunks))
        ):
            return None
        capture = BreakableCUDAGraphCapture.current()
        if not idx_meta.overlap_plan.permits_execution(
            dbo_active=dbo_enabled(),
            compiling=torch.compiler.is_compiling(),
            piecewise_capture=(
                capture is not None
                and capture._capturing
                and forward_context.cudagraph_runtime_mode != CUDAGraphMode.FULL
            ),
            attention_reads_sparse_indices=not cls._use_sparse_mha(layer_attn_metadata),
            attention_has_tokens=layer_attn_metadata.num_actual_tokens > 0,
            attention_gathers_context=(
                layer_attn_metadata.shardq is not None
                or getattr(layer_attn_metadata, "dcp_prefill_gather", None) is not None
            ),
        ):
            return None
        if dense_mha_layer and should_skip_indexer_scoring(
            attn_metadata_dict.get(dense_mha_layer),
            forward_context.cudagraph_runtime_mode,
        ):
            return None
        return idx_meta

    def _project_mqa_query(
        self,
        q_b_in: torch.Tensor | QuantizedActivation,
        q_heads: int,
        prepare_mqa_query: bool,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        q = self.q_b_proj(q_b_in)[0].view(-1, q_heads, self.qk_head_dim)
        q_nope, q_pe = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        mqa_q_buf: torch.Tensor | None = None
        q_pe_out: torch.Tensor | None = None
        if prepare_mqa_query:
            w_uk_t = (
                (self.W_UK_T_dcp_qrep_mxfp8 or self.W_UK_T_dcp_qrep)
                if self.dcp_q_replicate
                else (self.W_UK_T_mxfp8 or self.W_UK_T)
            )
            assert w_uk_t is not None
            if not self._fp8_query:
                # Pre-allocate the contiguous [T, H, L + R] MQA query so the
                # W_UK_T BMM writes ql_nope in place and fused_q writes RoPE'd
                # q_pe into the tail, avoiding a downstream torch.cat copy.
                mqa_q_buf = torch.empty(
                    (
                        q_nope.shape[0],
                        q_heads,
                        self.kv_lora_rank + self.qk_rope_head_dim,
                    ),
                    dtype=q_nope.dtype,
                    device=q_nope.device,
                )
                ql_nope = mqa_q_buf[..., : self.kv_lora_rank]
                mla_bmm(q_nope.transpose(0, 1), w_uk_t, out=ql_nope.transpose(0, 1))
                q_pe_out = mqa_q_buf[..., self.kv_lora_rank :]
            else:
                ql_nope = mla_bmm(q_nope.transpose(0, 1), w_uk_t).transpose(0, 1)
        else:
            ql_nope = q_nope
        return q_nope, q_pe, ql_nope, mqa_q_buf, q_pe_out

    def _sp_pack_kv_mode(
        self,
        layer_attn_metadata: "MLACommonMetadata | None",
    ) -> int:
        if (
            not HAS_TRITON
            or not current_platform.is_cuda()
            or envs.VLLM_BATCH_INVARIANT
            or self.use_pcp
            or getattr(self, "hisparse_cache", None) is not None
            or self.kv_lora_rank != 512
            or self.qk_rope_head_dim != 64
            or self.kv_a_layernorm.variance_size_override is not None
            or not self.kv_a_layernorm.weight.is_contiguous()
            or self.rotary_emb.cos_sin_cache.stride(-1) != 1
        ):
            return PACK_KV_NONE
        if layer_attn_metadata is not None and self._use_sparse_mha(
            layer_attn_metadata
        ):
            return PACK_KV_NONE
        if self.kv_cache_dtype == "nvfp4_ds_mla" and not self._fuse_mla_cache_write:
            attn_backend = getattr(self, "attn_backend", None)
            if (
                attn_backend is not None
                and attn_backend.get_name() == "FLASHINFER_MLA_SPARSE_SM120"
            ):
                return PACK_KV_NVFP4_SM120
        if self.kv_cache_dtype == "fp8_ds_mla" and self._fuse_mla_cache_write:
            return PACK_KV_FP8_DS_MLA
        return PACK_KV_NONE

    def _can_pack_sp_q_fp8(self, has_indexer: bool) -> bool:
        q_lora_rank = self.q_lora_rank
        if not (
            HAS_TRITON
            and current_platform.is_cuda()
            and current_platform.has_device_capability(90)
            and not envs.VLLM_BATCH_INVARIANT
            and q_lora_rank is not None
            and q_lora_rank % 16 == 0
            and self.q_a_layernorm.variance_size_override is None
            and self.q_a_layernorm.weight.is_contiguous()
            and can_pdl_fp8_token_quant(self.q_b_proj, q_lora_rank)
        ):
            return False
        if not has_indexer:
            return True
        return self.indexer is not None and can_pdl_fp8_token_quant(
            self.indexer.wq_b, q_lora_rank
        )

    @property
    def tp_all_gather_widths(self) -> tuple[int | tuple[int, torch.dtype], ...]:
        """Shard widths of this layer's SP all-gather for PCIe IPC setup."""
        q_lora_rank = self.q_lora_rank
        if not (
            q_lora_rank is not None
            and getattr(self, "_tp_size", 1) > 1
            and (self.sequence_parallel_moe or envs.VLLM_RESIDUAL_SP_MIN_TOKENS > 0)
        ):
            return ()
        qkv_lora_width = q_lora_rank + self.kv_lora_rank + self.qk_rope_head_dim
        if self.indexer is None:
            idx_modes: tuple[bool, ...] = (False,)
        elif getattr(self, "_is_mtp_layer", False):
            idx_modes = (False, True)
        else:
            idx_modes = (True,)
        pack_kv_mode = self._sp_pack_kv_mode(None)
        widths: list[int | tuple[int, torch.dtype]] = []
        for has_idx in idx_modes:
            kw_dim = (
                self.indexer.head_dim + self.indexer.n_head
                if (has_idx and self.indexer is not None)
                else 0
            )
            pack_q_fp8 = self._can_pack_sp_q_fp8(has_idx)
            if pack_q_fp8 or pack_kv_mode != PACK_KV_NONE:
                spec = compute_sp_qkv_pack_spec(
                    q_dim=q_lora_rank,
                    kv_dim=self.kv_lora_rank,
                    pe_dim=self.qk_rope_head_dim,
                    kw_dim=kw_dim,
                    elem_bytes=2,
                    pack_q_fp8=pack_q_fp8,
                    pack_kv_mode=pack_kv_mode,
                )
                widths.append((spec.row_bytes, torch.uint8))
                if pack_kv_mode != PACK_KV_NONE and getattr(
                    self, "supports_dense_mha_prefill", False
                ):
                    if pack_q_fp8:
                        no_kv_spec = compute_sp_qkv_pack_spec(
                            q_dim=q_lora_rank,
                            kv_dim=self.kv_lora_rank,
                            pe_dim=self.qk_rope_head_dim,
                            kw_dim=kw_dim,
                            elem_bytes=2,
                            pack_q_fp8=True,
                            pack_kv_mode=PACK_KV_NONE,
                        )
                        widths.append((no_kv_spec.row_bytes, torch.uint8))
                    else:
                        widths.append(qkv_lora_width + kw_dim)
            else:
                widths.append(qkv_lora_width + kw_dim)
        return tuple(dict.fromkeys(widths))

    def _should_prepare_mqa_query(
        self,
        attn_metadata: "MLACommonMetadata | None",
        cudagraph_runtime_mode: CUDAGraphMode,
    ) -> bool:
        return (
            attn_metadata is None
            or not self._use_sparse_mha(attn_metadata)
            or cudagraph_runtime_mode == CUDAGraphMode.FULL
            or torch.cuda.is_current_stream_capturing()
        )

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        if self.use_sp_shardq:
            replace_parameter(
                self,
                "W_UK_T_sp",
                get_tp_group().all_gather(self.W_UK_T.contiguous(), dim=0),
            )
        # `finalize_model_weights` skips the children of a layer with a quant
        # method (here a KV-cache one, e.g. ModelOpt), so fuse the indexer here
        if self.indexer is not None:
            self.indexer.process_weights_after_loading()

    def _use_fused_dcp_o_proj_fp8(self, num_tokens: int, dtype: torch.dtype) -> bool:
        if (
            self.impl.dcp_world_size <= 1
            or self.use_pcp
            or dtype not in (torch.bfloat16, torch.float16)
            or (
                getattr(self, "W_UV_dcp_mxfp8", None) is None
                and getattr(self, "W_UV_dcp", None) is None
            )
            or hasattr(getattr(self, "kv_b_proj", None), "apply_mla_absorbed_kv_b_lora")
            or not getattr(self.o_proj, "input_is_parallel", True)
            or not current_platform.has_device_capability(90)
        ):
            return False
        dcp_mgr = getattr(self, "dcp_manager", None)
        int8_ws = getattr(dcp_mgr, "v_first_int8_rs", None)
        if (
            dcp_mgr is None
            or getattr(dcp_mgr, "v_up_proj_combine", None) is None
            or int8_ws is None
            or num_tokens > int8_ws.max_tokens
        ):
            return False
        row_dim = self.num_local_heads * self.v_head_dim
        if row_dim > MAX_FP8_REDUCE_ROW_DIM:
            return False
        return can_pdl_fp8_token_quant(self.o_proj, row_dim)

    def forward(  # type: ignore[override]
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | QuantizedActivation,
        hidden_states_quant: QuantizedActivation | None = None,
    ) -> torch.Tensor:
        # Captured: A-projections (+ indexer A-GEMM on indexer layers).
        qkv_in = (
            hidden_states_quant if hidden_states_quant is not None else hidden_states
        )
        qkv_lora = self.fused_qkv_a_proj(qkv_in)[0]
        has_indexer = self.indexer is not None and not self.skip_topk
        if has_indexer:
            assert self.indexer is not None
            assert isinstance(hidden_states, torch.Tensor)
            kw = self.indexer.wk_weights_proj(hidden_states)[0]
        else:
            kw = None

        if isinstance(hidden_states, QuantizedActivation):
            in_num_tokens = hidden_states.orig_shape[0]
            in_dtype = hidden_states.orig_dtype
            in_device = hidden_states.data.device
        else:
            in_num_tokens = hidden_states.shape[0]
            in_dtype = hidden_states.dtype
            in_device = hidden_states.device

        forward_context = get_forward_context()
        slot_mapping = forward_context.slot_mapping
        assert isinstance(slot_mapping, dict)
        mla_slot = slot_mapping.get(self.layer_name)
        indexer_slot = (
            slot_mapping.get(self.indexer.k_cache.prefix)
            if self.indexer is not None
            else None
        )
        layer_attn_metadata, _, _, _ = get_attention_context(self.layer_name)
        self.impl.prepare_for_batch(layer_attn_metadata)
        prepare_mqa_query = self._should_prepare_mqa_query(
            layer_attn_metadata, forward_context.cudagraph_runtime_mode
        )

        # SP-MoE also shards one-token batches, whose row counts are equal.
        sp_active = self.sequence_parallel_moe or in_num_tokens < positions.shape[0]
        q_lora_rank = self.q_lora_rank
        assert q_lora_rank is not None
        q_c_can_fp8 = (
            qkv_lora.is_cuda
            and qkv_lora.dtype in (torch.bfloat16, torch.float16)
            and current_platform.has_device_capability(90)
        )
        q_b_fp8 = q_c_can_fp8 and can_pdl_fp8_token_quant(self.q_b_proj, q_lora_rank)
        wq_b_fp8 = (
            q_c_can_fp8
            and has_indexer
            and self.indexer is not None
            and can_pdl_fp8_token_quant(self.indexer.wq_b, q_lora_rank)
        )
        sp_pack_eligible = (
            sp_active
            and qkv_lora.is_cuda
            and qkv_lora.dtype in (torch.bfloat16, torch.float16)
            and qkv_lora.stride(-1) == 1
            and (kw is None or kw.stride(-1) == 1)
        )
        pack_q_fp8 = (
            sp_pack_eligible
            and HAS_TRITON
            and not envs.VLLM_BATCH_INVARIANT
            and q_lora_rank % 16 == 0
            and self.q_a_layernorm.variance_size_override is None
            and self.q_a_layernorm.weight.is_contiguous()
            and q_b_fp8
            and (not has_indexer or wq_b_fp8)
        )
        pack_kv_mode = (
            self._sp_pack_kv_mode(layer_attn_metadata)
            if sp_pack_eligible
            else PACK_KV_NONE
        )

        gathered_packed: torch.Tensor | None = None
        pack_spec = None
        q_c: torch.Tensor | None
        kv_c: torch.Tensor | None
        k_pe: torch.Tensor | None
        index_k: torch.Tensor | None
        index_weights: torch.Tensor | None
        if sp_active and (pack_q_fp8 or pack_kv_mode != PACK_KV_NONE):
            kw_dim = kw.shape[-1] if kw is not None else 0
            pack_spec = compute_sp_qkv_pack_spec(
                q_dim=q_lora_rank,
                kv_dim=self.kv_lora_rank,
                pe_dim=self.qk_rope_head_dim,
                kw_dim=kw_dim,
                elem_bytes=qkv_lora.element_size(),
                pack_q_fp8=pack_q_fp8,
                pack_kv_mode=pack_kv_mode,
            )
            packed = pack_sp_qkv_rows(
                qkv_lora,
                kw,
                positions,
                self.q_a_layernorm.weight,
                self.q_a_layernorm.variance_epsilon,
                self.kv_a_layernorm.weight,
                self.kv_a_layernorm.variance_epsilon,
                self.rotary_emb.cos_sin_cache,
                get_tensor_model_parallel_rank(),
                pack_spec,
            )
            gathered_packed = sp_all_gather(packed)[: positions.shape[0]]
            num_tokens = gathered_packed.shape[0]
            gathered_act = gathered_packed.view(qkv_lora.dtype)
            q_c = None if pack_q_fp8 else gathered_act[:, : self.q_lora_rank]
            if pack_kv_mode != PACK_KV_NONE:
                kv_c = None
                k_pe = None
            else:
                kv_base = pack_spec.kv_off // pack_spec.elem_bytes
                kv_c = gathered_act[:, kv_base : kv_base + self.kv_lora_rank]
                k_pe = gathered_act[
                    :,
                    kv_base + self.kv_lora_rank : kv_base
                    + self.kv_lora_rank
                    + self.qk_rope_head_dim,
                ]
            if has_indexer:
                assert self.indexer is not None
                kw_base = pack_spec.kw_off // pack_spec.elem_bytes
                kw_view = gathered_act[:, kw_base : kw_base + pack_spec.kw_dim]
                index_k = kw_view[:, : self.indexer.head_dim]
                index_weights = kw_view[:, self.indexer.head_dim :]
            else:
                index_k = None
                index_weights = None
        else:
            if sp_active:
                # Gather the smaller replicated projections, keeping TP weights intact.
                projected = (
                    qkv_lora if kw is None else torch.cat((qkv_lora, kw), dim=-1)
                )
                projected = sp_all_gather(projected.contiguous())[: positions.shape[0]]
                if kw is None:
                    qkv_lora = projected
                else:
                    qkv_lora, kw = projected.split(
                        [qkv_lora.shape[-1], kw.shape[-1]], dim=-1
                    )
            q_c, kv_c, k_pe = qkv_lora.split(
                [self.q_lora_rank, self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
            )
            if kw is not None:
                assert self.indexer is not None
                index_k = kw[:, : self.indexer.head_dim]
                index_weights = kw[:, self.indexer.head_dim :]
            else:
                index_k = None
                index_weights = None
            num_tokens = qkv_lora.shape[0]

        o_proj_dim = self.num_local_heads * self.v_head_dim
        output: torch.Tensor | None
        output_qa: QuantizedActivation | None
        if self._use_fused_dcp_o_proj_fp8(num_tokens, in_dtype):
            output = None
            output_qa = QuantizedActivation(
                data=torch.empty(
                    (num_tokens, o_proj_dim),
                    dtype=torch.float8_e4m3fn,
                    device=in_device,
                ),
                scale=torch.empty(
                    (num_tokens, 1), dtype=torch.float32, device=in_device
                ),
                orig_dtype=in_dtype,
                orig_shape=torch.Size((num_tokens, o_proj_dim)),
                quant_key=kFp8DynamicTokenSym,
            )
        else:
            output = torch.empty(
                (num_tokens, o_proj_dim),
                dtype=in_dtype,
                device=in_device,
            )
            output_qa = None

        if has_indexer:
            assert self.indexer is not None
            indexer_k_norm_w = self.indexer.k_norm.weight
            indexer_k_norm_bias = self.indexer.k_norm.bias
            indexer_k_norm_eps = self.indexer.k_norm.eps
            indexer_k_rope_cos_sin_cache = self.indexer_rope_emb.cos_sin_cache
            indexer_cache_shuffled = self.indexer.k_cache.uses_shuffled_layout
            indexer_k_cache = None if self.use_pcp else self.indexer.k_cache.kv_cache
            index_k_out = (
                torch.empty(
                    (num_tokens, self.indexer.head_dim),
                    dtype=qkv_lora.dtype,
                    device=in_device,
                )
                if self.use_pcp
                else None
            )
            indexer_softmax_scale = self.indexer.softmax_scale
            indexer_n_head_scale = self.indexer.n_head**-0.5
        else:
            indexer_k_norm_w = None
            indexer_k_norm_bias = None
            indexer_k_norm_eps = 1e-6
            indexer_k_rope_cos_sin_cache = None
            indexer_k_cache = None
            indexer_cache_shuffled = False
            index_k_out = None
            indexer_softmax_scale = 0.0
            indexer_n_head_scale = 0.0

        if forward_context.attn_metadata is None or self.use_pcp:
            mla_kv_cache = None
            mla_k_scale = None
            indexer_k_cache = None
            mla_slot = None
            indexer_slot = None
        else:
            mla_kv_cache = (
                self.kv_cache
                if (self._fuse_mla_cache_write or pack_kv_mode != PACK_KV_NONE)
                else None
            )
            mla_k_scale = self._k_scale

        q_c_fp8: torch.Tensor | None = None
        q_c_qa: QuantizedActivation | None = None
        q_c_bf16: torch.Tensor | None = None
        kv_c_out: torch.Tensor | None = None
        k_pe_out: torch.Tensor | None = None
        wrote_mla_cache = pack_kv_mode != PACK_KV_NONE

        if (
            gathered_packed is not None
            and pack_spec is not None
            and not has_indexer
            and pack_q_fp8
            and pack_kv_mode != PACK_KV_NONE
        ):
            q_c_qa = unpack_sp_qkv_and_cache(
                gathered_packed,
                pack_spec,
                qkv_lora.dtype,
                mla_kv_cache,
                mla_slot,
            )
            q_c_fp8 = q_c_qa.data
        else:
            quantize_q_c = q_b_fp8 or wq_b_fp8
            write_q_c_bf16 = (not q_b_fp8) or (has_indexer and not wq_b_fp8)
            norm_rope_extra: dict[str, Any] = {}
            if quantize_q_c:
                q_c_fp8 = torch.empty(
                    (num_tokens, self.q_lora_rank),
                    dtype=torch.float8_e4m3fn,
                    device=in_device,
                )
                q_c_scale = torch.empty(
                    (num_tokens, 1), dtype=torch.float32, device=in_device
                )
                q_c_qa = QuantizedActivation(
                    data=q_c_fp8,
                    scale=q_c_scale,
                    orig_dtype=qkv_lora.dtype,
                    orig_shape=torch.Size((num_tokens, self.q_lora_rank)),
                    quant_key=kFp8DynamicTokenSym,
                )
                norm_rope_extra["q_c_fp8_out"] = q_c_fp8
                norm_rope_extra["q_c_scale_out"] = q_c_scale
                norm_rope_extra["write_q_c_out"] = write_q_c_bf16
            if gathered_packed is not None and pack_spec is not None:
                if pack_q_fp8:
                    norm_rope_extra["prepacked_q_u8"] = gathered_packed
                    norm_rope_extra["prepacked_q_scale_off"] = pack_spec.scale_off
                if pack_kv_mode != PACK_KV_NONE:
                    norm_rope_extra["prepacked_kv_u8"] = gathered_packed[
                        :, pack_spec.kv_off : pack_spec.kv_off + pack_spec.kv_bytes
                    ]
            if pack_kv_mode == PACK_KV_NONE:
                kv_c_out = torch.empty(
                    (num_tokens, self.kv_lora_rank),
                    dtype=qkv_lora.dtype,
                    device=in_device,
                )
                k_pe_out = torch.empty(
                    (num_tokens, self.qk_rope_head_dim),
                    dtype=qkv_lora.dtype,
                    device=in_device,
                )
            assert self.topk_indices_buffer is not None
            q_c_bf16 = fused_norm_rope(
                positions,
                q_c,
                self.q_a_layernorm.weight,
                self.q_a_layernorm.variance_epsilon,
                kv_c,
                self.kv_a_layernorm.weight,
                self.kv_a_layernorm.variance_epsilon,
                k_pe,
                self.rotary_emb.cos_sin_cache,
                index_k,
                indexer_k_norm_w,
                indexer_k_norm_bias,
                indexer_k_norm_eps,
                indexer_k_rope_cos_sin_cache,
                dbo_token_rows(self.topk_indices_buffer),
                slot_mapping=mla_slot,
                indexer_slot_mapping=indexer_slot,
                indexer_k_cache=indexer_k_cache,
                indexer_cache_shuffled=indexer_cache_shuffled,
                mla_kv_cache=mla_kv_cache,
                mla_kv_cache_dtype=self.kv_cache_dtype,
                mla_k_scale=mla_k_scale,
                skip_scale=self._k_scale_float == 1.0,
                has_indexer=has_indexer,
                index_rope_interleave=self._index_rope_interleave,
                kv_c_out=kv_c_out,
                k_pe_out=k_pe_out,
                index_k_out=index_k_out,
                **norm_rope_extra,
            )

        if (
            not wrote_mla_cache
            and not self._fuse_mla_cache_write
            and mla_slot is not None
        ):
            assert kv_c_out is not None and k_pe_out is not None
            self.update_kv_cache(
                kv_c_out,
                k_pe_out,
                self.kv_cache,
                mla_slot,
                layer_attn_metadata,
                self.kv_cache_dtype,
                self._k_scale,
            )

        q_heads = (
            self.num_local_heads
            * cast(DCPGroupColumnParallelLinear, self.q_b_proj).group_size
            if self.dcp_q_replicate
            else self.num_local_heads
        )
        q_b_in: torch.Tensor | QuantizedActivation = (
            q_c_qa if (q_b_fp8 and q_c_qa is not None) else cast(torch.Tensor, q_c_bf16)
        )
        overlap_idx_meta = self._get_overlap_decode_indexer_metadata(
            self.indexer.k_cache.prefix
            if has_indexer and self.indexer is not None
            else None,
            prepare_mqa_query,
            layer_attn_metadata,
            forward_context,
            self._dense_mha_metadata_layer_name,
        )
        decode_indexer_state: DecodeIndexerMergeState | None = None
        precomputed_decode_indexer = False
        pregathered_mqa_q: torch.Tensor | None = None
        if overlap_idx_meta is not None:
            assert self.indexer is not None and index_weights is not None
            wq_b_in: torch.Tensor | QuantizedActivation = (
                q_c_qa
                if (wq_b_fp8 and q_c_qa is not None)
                else cast(torch.Tensor, q_c_bf16)
            )
            main_stream = torch.cuda.current_stream(in_device)
            side_stream, ev_fork, ev_join = _get_indexer_overlap_state(
                in_device, main_stream
            )
            decode_budget = envs.VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB * 1024 * 1024
            chunk_decode = (
                decode_budget > 0
                and current_platform.is_device_capability_family(100)
                and self.impl.dcp_world_size == 1
                and self.indexer.indexer_op.topk_backend in ("auto", "persistent")
                and self.indexer.topk_tokens in (512, 1024, 2048)
            )
            ev_fork.record(main_stream)
            side_stream.wait_event(ev_fork)
            # Enqueue local indexer work on the high-priority side stream first
            # so it overlaps with main-stream q_b_proj + W_UK + query_gather.
            with torch.cuda.stream(side_stream):
                index_q = self.indexer.wq_b(wq_b_in)[0].view(
                    -1, self.indexer.n_head, self.indexer.head_dim
                )
                index_q_fp8, index_weights_out = fused_indexer_q(
                    positions,
                    index_q,
                    self.indexer_rope_emb.cos_sin_cache,
                    index_weights,
                    indexer_softmax_scale,
                    indexer_n_head_scale,
                    index_rope_interleave=self._index_rope_interleave,
                )
                decode_indexer_state = run_decode_indexer_local(
                    overlap_idx_meta,
                    self.indexer.k_cache.kv_cache,
                    index_q_fp8,
                    None,
                    index_weights_out,
                    topk_tokens=self.indexer.topk_tokens,
                    head_dim=self.indexer.head_dim,
                    max_model_len=self.indexer.max_model_len,
                    topk_indices_buffer=dbo_token_rows(self.topk_indices_buffer),
                    dcp_world_size=(
                        self._vllm_config.parallel_config.decode_context_parallel_size
                    ),
                    cp_kv_cache_interleave_size=(
                        self._vllm_config.parallel_config.cp_kv_cache_interleave_size
                    ),
                    topk_backend=self.indexer.indexer_op.topk_backend,
                    logits_dtype=self.indexer.indexer_op.logits_dtype,
                    chunk_decode=chunk_decode,
                    decode_budget=decode_budget,
                )
                ev_join.record(side_stream)

            q_nope, q_pe, ql_nope, mqa_q_buf, q_pe_out = self._project_mqa_query(
                q_b_in, q_heads, True
            )

            _, _, mqa_q = fused_q(
                positions,
                q_pe,
                self.rotary_emb.cos_sin_cache,
                None,
                None,
                ql_nope,
                self._q_scale,
                None,
                0.0,
                0.0,
                has_indexer=False,
                index_rope_interleave=self._index_rope_interleave,
                quantize_mqa=self._fp8_query,
                q_pe_out=q_pe_out,
            )
            if mqa_q_buf is not None:
                mqa_q = mqa_q_buf

            if (
                self.impl.dcp_world_size > 1
                and not self.dcp_q_replicate
                and self.dcp_manager is not None
                and self.dcp_manager.query_gather is not None
            ):
                num_actual = layer_attn_metadata.num_actual_tokens  # type: ignore[union-attr]
                mqa_q_for_gather = (
                    mqa_q[:num_actual]
                    if self._fp8_query
                    or mqa_q.shape[-1] == ql_nope.shape[-1] + q_pe.shape[-1]
                    else torch.cat((ql_nope[:num_actual], mqa_q[:num_actual]), dim=-1)
                )
                pregathered_mqa_q = self.dcp_manager.query_gather(mqa_q_for_gather)

            main_stream.wait_event(ev_join)
            if not torch.cuda.is_current_stream_capturing():
                positions.record_stream(side_stream)
                index_weights.record_stream(side_stream)
                if isinstance(wq_b_in, QuantizedActivation):
                    wq_b_in.data.record_stream(side_stream)
                    wq_b_in.scale.record_stream(side_stream)
                else:
                    wq_b_in.record_stream(side_stream)
                if decode_indexer_state is not None:
                    decode_indexer_state.logits.record_stream(main_stream)
                    decode_indexer_state.topk_rows.record_stream(main_stream)
                    if decode_indexer_state.padded_rows is not None:
                        decode_indexer_state.padded_rows.record_stream(main_stream)
            precomputed_decode_indexer = True
        else:
            q_nope, q_pe, ql_nope, mqa_q_buf, q_pe_out = self._project_mqa_query(
                q_b_in, q_heads, prepare_mqa_query
            )

            if self.indexer is not None and not self.skip_topk:
                wq_b_in = (
                    q_c_qa
                    if (wq_b_fp8 and q_c_qa is not None)
                    else cast(torch.Tensor, q_c_bf16)
                )
                index_q = self.indexer.wq_b(wq_b_in)[0]
                index_q = index_q.view(-1, self.indexer.n_head, self.indexer.head_dim)
            else:
                index_q = None

            index_q_fp8, index_weights_out, mqa_q = fused_q(
                positions,
                q_pe,
                self.rotary_emb.cos_sin_cache,
                index_q,
                self.indexer_rope_emb.cos_sin_cache if has_indexer else None,
                ql_nope,
                self._q_scale,
                index_weights,
                indexer_softmax_scale,
                indexer_n_head_scale,
                has_indexer=has_indexer,
                index_rope_interleave=self._index_rope_interleave,
                quantize_mqa=self._fp8_query and prepare_mqa_query,
                q_pe_out=q_pe_out,
            )
            if mqa_q_buf is not None:
                mqa_q = mqa_q_buf

        indexer_shape_tensor = (
            q_c_bf16 if q_c_bf16 is not None else cast(torch.Tensor, q_c_fp8)
        )
        self._sparse_indexer_and_attn(
            positions,
            indexer_shape_tensor,
            q_nope,
            q_pe,
            index_q_fp8,
            index_k_out,
            index_weights_out,
            kv_c_out,
            k_pe_out,
            ql_nope,
            mqa_q,
            output,
            self.layer_name,
            output_qa,
            decode_indexer_state=decode_indexer_state,
            precomputed_decode_indexer=precomputed_decode_indexer,
            pregathered_mqa_q=pregathered_mqa_q,
        )
        o_in: torch.Tensor | QuantizedActivation = (
            output_qa if output_qa is not None else cast(torch.Tensor, output)
        )
        return self.o_proj(o_in)[0]

    @eager_break_during_capture
    @maybe_transfer_kv_layer
    def _sparse_indexer_and_attn(
        self,
        positions: torch.Tensor,
        q_c: torch.Tensor,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        index_q_fp8: torch.Tensor | None,
        index_k: torch.Tensor | None,
        index_weights_out: torch.Tensor | None,
        kv_c: torch.Tensor | None,
        k_pe: torch.Tensor | None,
        ql_nope: torch.Tensor,
        mqa_q: torch.Tensor,
        output: torch.Tensor | None,
        layer_name: str,
        output_qa: QuantizedActivation | None = None,
        *,
        decode_indexer_state: DecodeIndexerMergeState | None = None,
        precomputed_decode_indexer: bool = False,
        pregathered_mqa_q: torch.Tensor | None = None,
    ) -> None:
        if self.indexer is not None and not self.skip_topk:
            if precomputed_decode_indexer:
                finish_decode_indexer_local(
                    decode_indexer_state,
                    dcp_rank=(
                        self.dcp_manager.group.rank_in_group
                        if self.dcp_manager is not None
                        else 0
                    ),
                    dcp_world_size=(
                        self._vllm_config.parallel_config.decode_context_parallel_size
                    ),
                    cp_kv_cache_interleave_size=(
                        self._vllm_config.parallel_config.cp_kv_cache_interleave_size
                    ),
                    dcp_direct_topk_max_rows=(
                        self.indexer.indexer_op.dcp_direct_topk_max_rows
                    ),
                    use_pcp=self.use_pcp,
                )
            else:
                assert index_q_fp8 is not None
                assert index_weights_out is not None
                assert self.topk_indices_buffer is not None
                if self.use_pcp:
                    assert index_k is not None
                with dbo_handoff_slot(self.impl.dcp_world_size > 1):
                    sparse_attn_indexer(
                        q_c,
                        self.indexer.k_cache.prefix,
                        self.indexer.k_cache.kv_cache,
                        index_q_fp8,
                        None,
                        index_k,
                        index_weights_out,
                        self.indexer.quant_block_size,
                        self.indexer.scale_fmt,
                        self.indexer.topk_tokens,
                        self.indexer.head_dim,
                        self.indexer.max_model_len,
                        self.indexer.max_total_seq_len,
                        dbo_token_rows(self.topk_indices_buffer),
                        skip_k_cache_insert=not self.use_pcp,
                        use_pcp=self.use_pcp,
                        pcp_shard_decode_requests=self.pcp_shard_decode_requests,
                        dense_mha_metadata_layer_name=self._dense_mha_metadata_layer_name,
                        dcp_rank=(
                            self.dcp_manager.group.rank_in_group
                            if self.dcp_manager is not None
                            else 0
                        ),
                        dcp_world_size=(
                            self._vllm_config.parallel_config.decode_context_parallel_size
                        ),
                        cp_kv_cache_interleave_size=(
                            self._vllm_config.parallel_config.cp_kv_cache_interleave_size
                        ),
                        skip_topk_buffer_clear=True,
                        topk_backend=self.indexer.indexer_op.topk_backend,
                        logits_dtype=self.indexer.indexer_op.logits_dtype,
                    )
        self.impl.record_logical_topk_ready()  # type: ignore[attr-defined]

        attn_metadata, _, kv_cache, layer_slot_mapping = get_attention_context(
            layer_name
        )
        if attn_metadata is None:
            if output_qa is not None:
                output_qa.data.zero_()
                output_qa.scale.fill_(FP8_E4M3_MIN_SCALE)
            else:
                assert output is not None
                output.zero_()
            return
        attn_metadata = cast("MLACommonMetadata", attn_metadata)
        self.impl.prepare_for_batch(attn_metadata)

        if self.use_pcp:
            assert kv_c is not None and k_pe is not None
            kv_for_cache, kpe_for_cache, cache_slot_mapping = (
                maybe_gather_mla_latent_cache_inputs(
                    kv_c,
                    k_pe.unsqueeze(1),
                    layer_slot_mapping,
                    attn_metadata.num_decode_tokens,
                    True,
                    pcp_shard_decode_requests=self.pcp_shard_decode_requests,
                )
            )
            self.impl.do_kv_cache_update(  # type: ignore[attr-defined]
                kv_for_cache,
                kpe_for_cache,
                kv_cache,
                cache_slot_mapping,
                self.kv_cache_dtype,
                self._k_scale,
                self._k_scale_float == 1.0
                and self.kv_cache_dtype in ("fp8", "fp8_e4m3", "fp8_e5m2"),
            )

        num_actual = attn_metadata.num_actual_tokens  # type: ignore[attr-defined]
        dcp_q_replicate = getattr(self, "dcp_q_replicate", False)
        if num_actual > 0 and self._use_sparse_mha(attn_metadata):
            assert kv_c is not None and k_pe is not None
            rope_dim = q_pe.shape[-1]
            mqa_q_pe = (
                mqa_q[..., mqa_q.shape[-1] - rope_dim :]
                if mqa_q.shape[-1] > rope_dim
                else mqa_q
            )
            mha_q_nope = q_nope
            if dcp_q_replicate:
                q_b_proj = cast(DCPGroupColumnParallelLinear, self.q_b_proj)
                mha_q_nope = q_b_proj._local_view(mha_q_nope)
                mha_q_pe = (
                    self.rotary_emb(positions, q_b_proj._local_view(q_pe))[0]
                    if mqa_q.dtype != q_pe.dtype
                    else q_b_proj._local_view(mqa_q_pe)
                )
            else:
                mha_q_pe = (
                    self.rotary_emb(positions, q_pe)[0]
                    if mqa_q.dtype != q_pe.dtype
                    else mqa_q_pe
                )
            mha_q = torch.cat((mha_q_nope, mha_q_pe), dim=-1)
            mha_out = (
                torch.empty(
                    output_qa.orig_shape,
                    dtype=output_qa.orig_dtype,
                    device=output_qa.data.device,
                )
                if output is None and output_qa is not None
                else cast(torch.Tensor, output)
            )
            self.forward_impl(
                mha_q,
                kv_c,
                k_pe.unsqueeze(1),
                kv_cache,
                attn_metadata,
                mha_out,
            )
            if output_qa is not None:
                per_token_fp8_quant_pdl(
                    mha_out[:num_actual],
                    out=(output_qa.data[:num_actual], output_qa.scale[:num_actual]),
                )
            return

        with dbo_handoff_slot(self.impl.dcp_world_size > 1 and not self.use_pcp):
            if num_actual == 0:
                if output_qa is not None:
                    output_qa.data.zero_()
                    output_qa.scale.fill_(FP8_E4M3_MIN_SCALE)
                else:
                    assert output is not None
                    output.zero_()
                return

            if self._fp8_kv_needs_view:
                kv_cache = kv_cache.view(current_platform.fp8_dtype())
            if self._fp8_query or mqa_q.shape[-1] == ql_nope.shape[-1] + q_pe.shape[-1]:
                # Packed [ql_nope; q_pe] (fp8 or pre-allocated zero-copy bf16).
                mqa_q_arg: torch.Tensor | tuple[torch.Tensor, torch.Tensor] = mqa_q[
                    :num_actual
                ]
            else:
                mqa_q_arg = (ql_nope[:num_actual], mqa_q[:num_actual])

            shardq = attn_metadata.shardq
            mqa_metadata = attn_metadata
            # Pure-prefill DCP steps attend the all-gathered KV context with
            # this rank's local heads, bypassing query gather and LSE combine.
            dcp_gather = (
                getattr(attn_metadata, "dcp_prefill_gather", None)
                if self.impl.dcp_world_size > 1
                and not self.use_pcp
                and not dcp_q_replicate
                and shardq is None
                and hasattr(self.impl, "forward_mqa_dcp_gathered")
                else None
            )
            if self.use_pcp and self.impl.dcp_world_size > self.impl.pcp_world_size:
                if isinstance(mqa_q_arg, tuple):
                    mqa_q_arg = torch.cat(mqa_q_arg, dim=-1)
                mqa_q_arg = get_tp_group().all_gather(mqa_q_arg, dim=1)
            elif (
                not self.use_pcp and self.impl.dcp_world_size > 1 and dcp_gather is None
            ):
                assert self.dcp_manager is not None
                if pregathered_mqa_q is not None:
                    mqa_q_arg = pregathered_mqa_q
                else:
                    if isinstance(mqa_q_arg, tuple):
                        mqa_q_arg = torch.cat(mqa_q_arg, dim=-1)
                    if not dcp_q_replicate:
                        assert self.dcp_manager.query_gather is not None
                        mqa_q_arg = self.dcp_manager.query_gather(mqa_q_arg)
            if shardq is not None:
                decode_q, mqa_q_arg = shard_q(mqa_q_arg, shardq)
                decode_out = None
                if decode_q.shape[0]:
                    # Decode tokens attend head-sharded.
                    decode_out, _ = self.impl.forward_mqa(  # type: ignore[attr-defined]
                        decode_q, kv_cache, attn_metadata, self
                    )
                mqa_metadata = shardq.attn_metadata
            impl = cast(Any, self.impl)
            if dcp_gather is not None:
                attn_out = impl.forward_mqa_dcp_gathered(
                    mqa_q_arg, kv_cache, mqa_metadata, dcp_gather, self
                )
                lse = None
            else:
                attn_out, lse = impl.forward_mqa(
                    mqa_q_arg, kv_cache, mqa_metadata, self
                )
            if shardq is not None:
                attn_out = unshard_out(attn_out, shardq, decode_out)

            used_fused_v_up_proj = False
            if self.impl.dcp_world_size > 1 and dcp_gather is None:
                assert lse is not None and self.dcp_manager is not None
                seq_lens: torch.Tensor | None
                query_start_loc: torch.Tensor | None
                if self.use_pcp:
                    decode_metadata = getattr(attn_metadata, "decode", None)
                    if decode_metadata is not None:
                        seq_lens = decode_metadata.seq_lens
                    else:
                        all_seq_lens = cast(
                            torch.Tensor,
                            attn_metadata.seq_lens,  # type: ignore[attr-defined]
                        )
                        seq_lens = all_seq_lens[: attn_metadata.num_decodes]
                    query_start_loc = attn_metadata.query_start_loc[
                        : attn_metadata.num_decodes + 1
                    ]
                else:
                    # The backend emits (0, -inf) for empty local shards, so
                    # PCP-only empty-shard metadata is omitted here.
                    seq_lens = None
                    query_start_loc = None
                # Under PCP+DCP the prefill rows attended over the gathered KV,
                # so only the decode rows carry an LSE and take part in the
                # merge.
                num_merge_rows = lse.shape[0]
                w_uv_dcp = getattr(self, "W_UV_dcp_mxfp8", None) or getattr(
                    self, "W_UV_dcp", None
                )
                v_up_proj_combine = getattr(self.dcp_manager, "v_up_proj_combine", None)
                if (
                    not self.use_pcp
                    and w_uv_dcp is not None
                    and v_up_proj_combine is not None
                    and num_merge_rows == attn_out.shape[0]
                    and not hasattr(
                        getattr(self, "kv_b_proj", None),
                        "apply_mla_absorbed_kv_b_lora",
                    )
                ):
                    if output_qa is not None:
                        fp8_dst = (
                            output_qa.data[:num_actual],
                            output_qa.scale[:num_actual],
                        )
                        fallback_bf16 = v_up_proj_combine(
                            attn_out,
                            lse,
                            w_uv_dcp,
                            None,
                            seq_lens=seq_lens,
                            query_start_loc=query_start_loc,
                            out_fp8=fp8_dst,
                        )
                        if fallback_bf16 is not None:
                            per_token_fp8_quant_pdl(fallback_bf16, out=fp8_dst)
                    else:
                        assert output is not None
                        v_up_proj_combine(
                            attn_out,
                            lse,
                            w_uv_dcp,
                            output[:num_actual],
                            seq_lens=seq_lens,
                            query_start_loc=query_start_loc,
                        )
                    used_fused_v_up_proj = True
                elif num_merge_rows == attn_out.shape[0]:
                    attn_out = self.dcp_manager.combine(
                        attn_out,
                        lse,
                        seq_lens=seq_lens,  # type: ignore[arg-type]
                        query_start_loc=query_start_loc,  # type: ignore[arg-type]
                    )
                elif num_merge_rows > 0:
                    attn_out[:num_merge_rows] = self.dcp_manager.combine(
                        attn_out[:num_merge_rows],
                        lse,
                        seq_lens=seq_lens,  # type: ignore[arg-type]
                        query_start_loc=query_start_loc,  # type: ignore[arg-type]
                    )
                if self.use_pcp:
                    attn_out = finalize_mla_pcp_decode(attn_out, self.num_heads)

            if not used_fused_v_up_proj:
                bmm_out = (
                    torch.empty(
                        (num_actual, self.num_local_heads * self.v_head_dim),
                        dtype=output_qa.orig_dtype,
                        device=output_qa.data.device,
                    )
                    if output is None and output_qa is not None
                    else cast(torch.Tensor, output)[:num_actual]
                )
                x = attn_out.view(
                    num_actual, self.num_local_heads, self.kv_lora_rank
                ).transpose(0, 1)
                out = bmm_out.view(
                    num_actual, self.num_local_heads, self.v_head_dim
                ).transpose(0, 1)
                w_uv = self.W_UV_mxfp8 if self.W_UV_mxfp8 is not None else self.W_UV
                mla_bmm(x, w_uv, out=out)
                if output_qa is not None:
                    per_token_fp8_quant_pdl(
                        bmm_out,
                        out=(output_qa.data[:num_actual], output_qa.scale[:num_actual]),
                    )
            if self.use_pcp and output is not None and num_actual < output.shape[0]:
                output[num_actual:].zero_()
