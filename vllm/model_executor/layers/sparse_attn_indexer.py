# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Custom Sparse Attention Indexer layers."""

from functools import partial

import torch
from torch import nn

import vllm.envs as envs
import vllm.model_executor.layers.sparse_indexer.runtime  # noqa: F401
from vllm import _cpu_ops as cpu_ops
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import (
    VllmConfig,
    get_current_vllm_config,
)
from vllm.distributed import (
    get_dcp_group,
)
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.kernels.attention.dsa.dcp_indexer_kv_gather import (
    DCP_INDEXER_GATHER_ROW_GROUP,
    dcp_indexer_gather_shard_rows,
    get_indexer_dcp_gather_workspace,
    indexer_kv_row_layout,
    register_dcp_indexer_kv_gather_warmup,
)
from vllm.model_executor.kernels.attention.dsa.dcp_topk_plan import (
    dcp_topk_compact_wire_spec,
)
from vllm.model_executor.kernels.attention.dsa.dcp_topk_wire import (
    dcp_topk_u20_packed_cols,
    register_dcp_topk_wire_warmup,
)
from vllm.model_executor.kernels.attention.dsa.indexer_layout import (
    dcp_decode_logits_width,
)
from vllm.model_executor.kernels.attention.dsa.sm120_dsa_indexer import (
    can_use_sm120_dcp_kv_gather,
)
from vllm.model_executor.layers.indexer_topk import (
    get_indexer_topk,
)
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.dequant_linear import bf16_linear
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_and_maybe_dequant_weights,
)
from vllm.model_executor.layers.sparse_indexer.dcp_workspace import (
    _get_direct_dcp_topk_workspace,
    _maybe_init_dcp_pairwise_exchanges,
    _maybe_init_dcp_pcie_sharded_workspace,
)
from vllm.model_executor.utils import storage_view
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import (
    has_deep_gemm,
    mqa_logits_use_mx_scales,
)
from vllm.utils.import_utils import has_cutedsl
from vllm.utils.torch_utils import (
    STR_DTYPE_TO_TORCH_DTYPE,
    _encode_layer_name,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadata,
)
from vllm.v1.worker.ubatching import (
    dbo_handoff_slot,
    dbo_token_rows,
)

logger = init_logger(__name__)


@CustomOp.register("sparse_attn_indexer")
class SparseAttnIndexer(CustomOp):
    """Sparse Attention Indexer Custom Op Layer. This layer is extracted as a
    separate custom op since it involves heavy custom kernels like `mqa_logits`,
    `paged_mqa_logits` and `top_k_per_row`, etc. Those kernels maybe requires
    specific memory layout or implementation for different hardware backends to
    achieve optimal performance.

    For now, the default native path will use CUDA backend path. Other platform
    may requires add the corresponding Custom Op name `sparse_attn_indexer` to
    `custom_ops` in `CompilationConfig` to enable the platform specific path.
    """

    def __init__(
        self,
        k_cache,
        quant_block_size: int,
        scale_fmt: str,
        topk_tokens: int,
        head_dim: int,
        max_model_len: int,
        max_total_seq_len: int,
        topk_indices_buffer: torch.Tensor,
        skip_k_cache_insert: bool = False,
        use_fp4_cache: bool = False,
        compress_ratio: int = 1,
        candidate_blocks: torch.Tensor | None = None,
        candidate_block_size: int = 0,
        candidate_write: bool = False,
        cache_layout: str | None = None,
        skip_topk_buffer_clear: bool = False,
    ):
        super().__init__()
        self.k_cache = k_cache
        self.quant_block_size = quant_block_size
        self.scale_fmt = scale_fmt
        self.topk_tokens = topk_tokens
        self.head_dim = head_dim
        self.max_model_len = max_model_len
        self.max_total_seq_len = max_total_seq_len
        self.topk_indices_buffer = topk_indices_buffer
        self.skip_k_cache_insert = skip_k_cache_insert
        # Set when the caller already filled topk_indices_buffer[:num_tokens]
        # with -1 earlier in the forward.
        self.skip_topk_buffer_clear = skip_topk_buffer_clear
        self.use_fp4_cache = use_fp4_cache
        self.compress_ratio = compress_ratio
        # Physical layout override for the insert/gather kernels ("NORMAL" =
        # block-flat), for caches whose layout cannot be inferred from the
        # tensor alone, e.g. a strided section view of a larger allocation.
        # None keeps the wrappers' block-size-based auto-selection.
        self.cache_layout = cache_layout
        # v4.1 two-level selection: the candidate source indexer writes the
        # top candidate blocks here; later indexers mask their scores with it.
        self.candidate_blocks = candidate_blocks
        self.candidate_block_size = candidate_block_size
        self.candidate_write = candidate_write
        self.dense_mha_metadata_layer_name = ""
        # DCP scalars are constant for the run; resolve them here (config is set
        # during model construction) and pass them into the custom op, rather
        # than threading them through per-step metadata.
        vllm_config = get_current_vllm_config()
        parallel_config = vllm_config.parallel_config
        self.topk_backend = vllm_config.kernel_config.sparse_indexer_topk_backend
        get_indexer_topk(self.topk_backend)
        self.logits_dtype = STR_DTYPE_TO_TORCH_DTYPE[
            vllm_config.attention_config.resolve_indexer_logits_dtype("float32")
        ]
        self._parallel_config = parallel_config
        self.dcp_world_size = parallel_config.decode_context_parallel_size
        self.dcp_rank = get_dcp_group().rank_in_group if self.dcp_world_size > 1 else 0
        if (
            envs.VLLM_SPARSE_INDEXER_TP_SPLIT
            and parallel_config.tensor_parallel_size > 1
            and self.dcp_world_size == 1
        ):
            # The TP-split decode all-gathers each rank's int32 top-k rows;
            # declare them so the PCIe IPC all-gather tunes their width.
            self.tp_all_gather_width = topk_tokens
            self.tp_all_gather_dtype = torch.int32
        self.use_pcp = parallel_config.prefill_context_parallel_size > 1
        self.pcp_shard_decode_requests = parallel_config.pcp_shard_decode_requests
        self.cp_group_name: str | None = None
        self.dcp_direct_topk_max_rows = 0
        if (
            self.dcp_world_size > 1
            and not self.use_pcp
            and parallel_config.dcp_comm_backend == "a2a"
            and not parallel_config.use_ubatching
            and current_platform.is_cuda()
            and has_cutedsl()
        ):
            from vllm.v1.attention.ops.dcp import get_dcp_workspace_max_num_tokens

            # Rendezvous now, while every rank is constructing the model.
            max_rows = get_dcp_workspace_max_num_tokens(vllm_config)
            workspace = _get_direct_dcp_topk_workspace(
                topk_indices_buffer.device, max_rows, topk_tokens
            )
            if workspace is not None:
                self.dcp_direct_topk_max_rows = max_rows
        compact_spec = None
        if self.dcp_world_size > 1 and self.dcp_direct_topk_max_rows == 0:
            # Declare the DCP merge all-gather row widths: compact 4B
            # candidates viewed as BF16 when eligible (else 8B fp32 pairs) and
            # int32 winning-id shards for owner-sharded PCIe IPC decode merge,
            # plus sharded-prefill bf16/int32 winning-id shards.
            compact_spec = (
                dcp_topk_compact_wire_spec(
                    self.max_model_len,
                    self.dcp_world_size,
                    VllmConfig.estimated_cp_kv_cache_interleave_size(vllm_config),
                    self.logits_dtype,
                )
                if current_platform.is_cuda() and has_cutedsl()
                else None
            )
            candidate_width = (
                (topk_tokens * 2, torch.bfloat16)
                if compact_spec is not None
                else (topk_tokens * 2, torch.float32)
            )
            self.dcp_all_gather_widths: tuple[tuple[int, torch.dtype], ...] = (
                candidate_width,
                (topk_tokens, torch.int32),
            )
            _, _, kv_row_bytes = indexer_kv_row_layout(
                head_dim, quant_block_size, use_fp4_cache
            )
            self.dcp_prefill_all_gather_widths: tuple[tuple[int, torch.dtype], ...] = (
                (topk_tokens, torch.bfloat16),
                (dcp_topk_u20_packed_cols(topk_tokens), torch.int32),
                (topk_tokens, torch.int32),
                (DCP_INDEXER_GATHER_ROW_GROUP * kv_row_bytes, torch.uint8),
            )
        if (
            self.dcp_world_size > 1
            and not self.use_pcp
            and current_platform.is_cuda()
            and topk_indices_buffer.device.type == "cuda"
            and getattr(vllm_config, "model_config", None) is not None
        ):
            _, _, kv_row_bytes = indexer_kv_row_layout(
                head_dim, quant_block_size, use_fp4_cache
            )
            get_indexer_dcp_gather_workspace(
                get_dcp_group(),
                dcp_indexer_gather_shard_rows(vllm_config, self.compress_ratio),
                kv_row_bytes,
                2 if parallel_config.use_ubatching else 1,
                topk_indices_buffer.device,
            )
            cfg = vllm_config.model_config.hf_text_config
            if can_use_sm120_dcp_kv_gather(
                self.topk_backend,
                num_heads=getattr(cfg, "index_n_heads", 0),
                head_dim=head_dim,
                topk=topk_tokens,
                use_mx_scales=(not use_fp4_cache and mqa_logits_use_mx_scales()),
                use_fp4_cache=use_fp4_cache,
            ):
                try:
                    from flashinfer.experimental.sm120_dsa_indexer._api import _module

                    _module()
                except Exception:
                    logger.debug(
                        "Skipping eager SM120 DSA indexer module load.", exc_info=True
                    )
        if not self.use_pcp and self.dcp_direct_topk_max_rows == 0:
            _maybe_init_dcp_pairwise_exchanges(
                vllm_config, topk_indices_buffer.device, self.dcp_world_size
            )
            _maybe_init_dcp_pcie_sharded_workspace(
                vllm_config,
                topk_indices_buffer.device,
                self.dcp_world_size,
                topk_tokens,
                compact_spec is not None,
            )
        if current_platform.is_cuda() and not has_deep_gemm():
            raise RuntimeError(
                "Sparse Attention Indexer CUDA op requires DeepGEMM support in "
                "the current vLLM environment."
            )

        if vllm_config.kernel_config.enable_jit_warmup:
            from vllm.v1.attention.ops.common import (
                _PACK_SEQ_TRITON_KERNEL,
                _UNPACK_SEQ_TRITON_KERNEL,
            )

            pack_dtype = torch.uint8 if use_fp4_cache else current_platform.fp8_dtype()
            _PACK_SEQ_TRITON_KERNEL.register_warmup(
                dtype=pack_dtype,
                pad_value=0 if use_fp4_cache else -float("inf"),
            )
            _UNPACK_SEQ_TRITON_KERNEL.register_warmup()

            if current_platform.is_rocm():
                from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
                    _GFX942_FLYDSL_DECODE_TOP_K_KERNEL,
                    _max_decode_logits_rows,
                )

                _GFX942_FLYDSL_DECODE_TOP_K_KERNEL.register_warmup(
                    topk_tokens=topk_tokens,
                    compress_ratio=compress_ratio,
                    width=dcp_decode_logits_width(
                        max_model_len,
                        self.dcp_world_size,
                        parallel_config.cp_kv_cache_interleave_size,
                    ),
                    max_rows=_max_decode_logits_rows(
                        vllm_config.scheduler_config.max_num_batched_tokens
                    ),
                )

            if self.dcp_world_size > 1 and (
                current_platform.is_cuda() or current_platform.is_rocm()
            ):
                register_dcp_topk_wire_warmup()
                register_dcp_indexer_kv_gather_warmup()

            if self.dcp_world_size > 1 and current_platform.is_cuda() and has_cutedsl():
                from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (  # noqa: E501
                    _PACK_DCP_TOPK_CANDIDATES_COMPACT_KERNEL,
                    _PACK_DCP_TOPK_CANDIDATES_KERNEL,
                    _STABLE_TOPK_FROM_GATHERED_CANDIDATES_KERNEL,
                    _STABLE_TOPK_FROM_PAIR_CANDIDATES_KERNEL,
                )
                from vllm.model_executor.kernels.attention.dsa.dcp_topk_pcie_barrier import (  # noqa: E501
                    _PCIE_PUBLISH_AND_WAIT_KERNEL,
                )
                from vllm.model_executor.kernels.attention.dsa.dcp_topk_pcie_kernels import (  # noqa: E501
                    _PACK_SCATTER_DCP_TOPK_KERNEL,
                )
                from vllm.model_executor.kernels.attention.dsa.dcp_topk_pcie_owner_scatter import (  # noqa: E501
                    _SCATTER_OWNER_FILTERED_DCP_TOPK_KERNEL,
                    _UNPACK_OWNER_FILTERED_DCP_TOPK_KERNEL,
                )
                from vllm.model_executor.kernels.attention.dsa.dcp_topk_pingpong_cutedsl import (  # noqa: E501
                    _STABLE_TOPK_FROM_PINGPONG_RANK_MAJOR_KERNEL,
                )

                _PACK_DCP_TOPK_CANDIDATES_KERNEL.register_warmup()
                _PACK_DCP_TOPK_CANDIDATES_COMPACT_KERNEL.register_warmup()
                _STABLE_TOPK_FROM_GATHERED_CANDIDATES_KERNEL.register_warmup()
                _STABLE_TOPK_FROM_PAIR_CANDIDATES_KERNEL.register_warmup()
                _PACK_SCATTER_DCP_TOPK_KERNEL.register_warmup()
                _SCATTER_OWNER_FILTERED_DCP_TOPK_KERNEL.register_warmup()
                _UNPACK_OWNER_FILTERED_DCP_TOPK_KERNEL.register_warmup()
                _PCIE_PUBLISH_AND_WAIT_KERNEL.register_warmup()
                _STABLE_TOPK_FROM_PINGPONG_RANK_MAJOR_KERNEL.register_warmup()

    def forward_native(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
    ):
        if current_platform.is_cuda() or current_platform.is_xpu():
            return self.forward_cuda(hidden_states, q_quant, k, weights)
        elif current_platform.is_rocm():
            if self.use_pcp and self.dcp_world_size > 1:
                raise NotImplementedError(
                    "The ROCm sparse-indexer path does not support PCP+DCP."
                )
            return self.forward_hip(hidden_states, q_quant, k, weights)
        elif current_platform.is_cpu():
            return self.forward_cpu(hidden_states, q_quant, k, weights)
        else:
            raise NotImplementedError(
                "SparseAttnIndexer native forward is only implemented for "
                "CUDA, ROCm, XPU and CPU platforms."
            )

    def set_token_parallel_group(self, group: GroupCoordinator | None) -> None:
        """Index this rank's token shard against keys gathered over `group`, or
        every row with None (token parallelism rules out prefill context
        parallelism)."""
        self.use_pcp = group is not None
        self.pcp_shard_decode_requests = (
            True
            if group is not None
            else self._parallel_config.pcp_shard_decode_requests
        )
        self.cp_group_name = None if group is None else group.unique_name

    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
    ):
        # FP8 path: single tensor (per-token scale is folded into `weights`).
        # FP4 path: (values, scales) tuple with scales required by the kernel.
        if isinstance(q_quant, tuple):
            q_values, q_scale = q_quant
        else:
            q_values, q_scale = q_quant, None
        with dbo_handoff_slot(self.dcp_world_size > 1):
            return torch.ops.vllm.sparse_attn_indexer(
                hidden_states,
                _encode_layer_name(self.k_cache.prefix),
                self.k_cache.kv_cache,
                q_values,
                q_scale,
                k,
                weights,
                self.quant_block_size,
                self.scale_fmt,
                self.topk_tokens,
                self.head_dim,
                self.max_model_len,
                self.max_total_seq_len,
                dbo_token_rows(self.topk_indices_buffer),
                self.skip_k_cache_insert,
                self.use_pcp,
                self.pcp_shard_decode_requests,
                _encode_layer_name(self.dense_mha_metadata_layer_name),
                self.use_fp4_cache,
                self.dcp_rank,
                self.dcp_world_size,
                self._parallel_config.cp_kv_cache_interleave_size,
                self.skip_topk_buffer_clear,
                candidate_blocks=(
                    None
                    if self.candidate_blocks is None
                    else dbo_token_rows(self.candidate_blocks)
                ),
                candidate_block_size=self.candidate_block_size,
                candidate_write=self.candidate_write,
                topk_backend=self.topk_backend,
                logits_dtype=self.logits_dtype,
                dcp_direct_topk_max_rows=self.dcp_direct_topk_max_rows,
                cp_group_name=self.cp_group_name,
                compress_ratio=self.compress_ratio,
            )

    def forward_xpu(
        self,
        hidden_states: torch.Tensor,
        q_fp8: torch.Tensor,
        k: torch.Tensor | None,
        weights: torch.Tensor,
    ):
        return self.forward_cuda(hidden_states, q_fp8, k, weights)

    def forward_hip(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
    ):
        assert not self.use_fp4_cache, "AMD platform doesn't support fp4 cache yet"
        assert isinstance(q_quant, torch.Tensor), (
            "AMD sparse_attn_indexer expects a single FP8 q_quant tensor"
        )
        from vllm.platforms.rocm import on_gfx950

        if (
            rocm_aiter_ops.is_enabled()
            or rocm_aiter_ops.is_rdna_aiter_enabled()
            # The so-called AITER sparse indexer op has a native gfx950 path:
            # its cache insert, MQA logits, and top-k fallbacks are implemented
            # by local Triton/C++ kernels and do not require the aiter package.
            or on_gfx950()
        ):
            with dbo_handoff_slot(self.dcp_world_size > 1):
                return torch.ops.vllm.rocm_aiter_sparse_attn_indexer(
                    hidden_states,
                    _encode_layer_name(self.k_cache.prefix),
                    self.k_cache.kv_cache,
                    q_quant,
                    k,
                    weights,
                    self.quant_block_size,
                    self.scale_fmt,
                    self.topk_tokens,
                    self.head_dim,
                    self.max_model_len,
                    self.max_total_seq_len,
                    dbo_token_rows(self.topk_indices_buffer),
                    skip_k_cache_insert=self.skip_k_cache_insert,
                    compress_ratio=self.compress_ratio,
                    candidate_blocks=(
                        None
                        if self.candidate_blocks is None
                        else dbo_token_rows(self.candidate_blocks)
                    ),
                    candidate_block_size=self.candidate_block_size,
                    candidate_write=self.candidate_write,
                    use_pcp=self.use_pcp,
                    pcp_shard_decode_requests=self.pcp_shard_decode_requests,
                    cache_layout=self.cache_layout,
                    dcp_rank=self.dcp_rank,
                    dcp_world_size=self.dcp_world_size,
                    cp_interleave=self._parallel_config.cp_kv_cache_interleave_size,
                )
        raise RuntimeError(
            "Sparse attention indexer ROCm path requires AITER or a supported "
            "native architecture (gfx950)."
        )

    def forward_cpu(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
    ):
        """CPU sparse attention indexer: cache write stays eager Python glue
        (own K-cache layout, not shared with the main attention cache
        write). PREFILL and DECODE both call the ported
        `fp8_paged_mqa_logits_cpu`/`topk_transform_512_cpu` kernels,
        which read the paged K-cache directly via `page_table` -- no
        eager gather step, no per-request Python loop.

        `prefill_metadata.chunks` always has exactly one entry here:
        `DeepseekV4CPUIndexerMetadataBuilder` overrides the base chunk
        split to always return the whole step's prefill batch as one
        chunk, since the base chunking only bounds CUDA/XPU's dense M*N
        logits tensor and flat K-gather workspace, neither of which this
        paged kernel allocates.
        """
        assert not self.use_fp4_cache, (
            "CPU sparse indexer doesn't support fp4 cache yet"
        )
        assert isinstance(q_quant, torch.Tensor), (
            "CPU sparse_attn_indexer expects a single FP8 q_quant tensor"
        )
        assert self.dcp_world_size <= 1 and not self.use_pcp, (
            "CPU sparse indexer doesn't support decode/prefill context parallelism yet."
        )

        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        attn_metadata_narrowed: DeepseekV32IndexerMetadata | None = None
        if isinstance(attn_metadata, dict):
            metadata = attn_metadata[self.k_cache.prefix]
            assert isinstance(metadata, DeepseekV32IndexerMetadata)
            attn_metadata_narrowed = metadata
        if attn_metadata_narrowed is None:
            # Profiling/dummy run: no real metadata to act on.
            return self.topk_indices_buffer

        kv_cache = self.k_cache.kv_cache
        topk_tokens = self.topk_tokens
        topk_indices_buffer = dbo_token_rows(self.topk_indices_buffer)
        slot_mapping = attn_metadata_narrowed.slot_mapping
        has_decode = attn_metadata_narrowed.num_decodes > 0
        has_prefill = attn_metadata_narrowed.num_prefills > 0
        num_decode_tokens = attn_metadata_narrowed.num_decode_tokens

        num_tokens = slot_mapping.shape[0]
        if k is not None:
            k = k[:num_tokens]

        if not self.skip_k_cache_insert:
            # Only reachable via DeepseekV32Attention with
            # prefill_context_parallel_size > 1 on CPU -- set_k_cpu/set_s_cpu
            # (the kernels this used to call) have been removed as unused/
            # untested (csrc/cpu/sgl-kernels/store_cache.cpp).
            raise NotImplementedError(
                "SparseAttnIndexer.forward_cpu: skip_k_cache_insert=False "
                "(prefill context parallel on CPU) is not supported."
            )

        topk_indices_buffer[: hidden_states.shape[0]] = -1

        if has_prefill:
            assert topk_tokens == 512, (
                "topk_transform_512_cpu only supports index_topk == 512."
            )
            prefill_metadata = attn_metadata_narrowed.prefill
            assert prefill_metadata is not None
            assert len(prefill_metadata.chunks) == 1, (
                "forward_cpu expects the prefill metadata builder to always "
                "produce a single chunk -- see "
                "DeepseekV4CPUIndexerMetadataBuilder._split_indexer_prefill_chunks."
            )
            chunk = prefill_metadata.chunks[0]
            # kv_cache is a per-layer view into vLLM's shared multi-layer
            # cache allocation, so its block stride generally exceeds
            # block_size * page_width; fp8_paged_mqa_logits_cpu reads
            # kv_view.stride(0) explicitly, so no copy is needed here.
            kv_view = kv_cache.view(kv_cache.shape[0], -1)
            block_size = kv_cache.shape[1]
            q_slice = q_quant[chunk.token_start : chunk.token_end]
            topk_indices = topk_indices_buffer[
                chunk.token_start : chunk.token_end, :topk_tokens
            ]
            if chunk.local_total_seq_lens == 0:
                topk_indices.fill_(-1)
            else:
                assert chunk.local_cu_seq_lens is not None
                # Each token's own (per-request, DCP-local) causal length.
                local_seq_lens = chunk.cu_seqlen_ke - chunk.cu_seqlen_ks
                # Recover each token's owning request from its row-start
                # tag. Ties (from zero-length requests) are harmless: those
                # tokens have local length 0 and never dereference
                # page_table.
                req_idx = (
                    torch.searchsorted(
                        chunk.local_cu_seq_lens, chunk.cu_seqlen_ks, right=True
                    )
                    - 1
                )
                page_table = chunk.block_table[req_idx]
                # The true max over this chunk's own rows, NOT
                # chunk.max_local_total_seq_lens (that field sums every
                # request's length in the chunk, bounding the old
                # flat-gather buffer this paged path no longer allocates).
                max_seq_len = int(local_seq_lens.max().item())

                logits = cpu_ops.fp8_paged_mqa_logits_cpu(
                    q_slice,
                    kv_view,
                    weights[chunk.token_start : chunk.token_end],
                    local_seq_lens,
                    page_table,
                    block_size,
                    max_seq_len,
                )
                out_page_scratch = torch.empty(
                    (q_slice.shape[0], topk_tokens),
                    dtype=torch.int32,
                    device=kv_cache.device,
                )
                cpu_ops.topk_transform_512_cpu(
                    logits,
                    local_seq_lens,
                    page_table,
                    out_page_scratch,
                    block_size,
                    topk_indices,
                )

        if has_decode:
            decode_metadata = attn_metadata_narrowed.decode
            assert decode_metadata is not None
            assert not decode_metadata.requires_padding, (
                "CPU sparse indexer decode path does not support speculative "
                "decoding (native MTP) yet."
            )
            batch_size = decode_metadata.decode_lens.shape[0]
            if batch_size > 0:
                # No native MTP on CPU (asserted above) => exactly one
                # query token per decode request, so the flat slice below
                # is already the batch-major layout
                # fp8_paged_mqa_logits_cpu wants.
                assert num_decode_tokens == batch_size, (
                    "CPU sparse indexer decode path expects exactly one query "
                    "token per decode request."
                )
                assert topk_tokens == 512, (
                    "topk_transform_512_cpu only supports index_topk == 512."
                )
                seq_lens = decode_metadata.seq_lens
                seq_lens = (
                    seq_lens[:, -1].contiguous() if seq_lens.ndim == 2 else seq_lens
                )
                block_table = decode_metadata.block_table[:batch_size]
                block_size = kv_cache.shape[1]
                kv_view = kv_cache.view(kv_cache.shape[0], -1)

                logits = cpu_ops.fp8_paged_mqa_logits_cpu(
                    q_quant[:num_decode_tokens],
                    kv_view,
                    weights[:num_decode_tokens],
                    seq_lens,
                    block_table,
                    block_size,
                    attn_metadata_narrowed.max_seq_len,
                )

                # out_page_indices is a required kernel output but unused:
                # the indexer's topk output must stay local/compressed-
                # context positions (resolved later by
                # DeepseekV4CPUAttention.forward_mqa via
                # map_local_to_global_slots_cpu).
                out_page_scratch = torch.empty(
                    (batch_size, topk_tokens),
                    dtype=torch.int32,
                    device=kv_cache.device,
                )
                cpu_ops.topk_transform_512_cpu(
                    logits,
                    seq_lens,
                    block_table,
                    out_page_scratch,
                    block_size,
                    topk_indices_buffer[:num_decode_tokens, :topk_tokens],
                )

        return topk_indices_buffer


def init_indexer_wk_weights_proj(
    indexer: nn.Module,
    hidden_size: int,
    quant_config: QuantizationConfig | None,
    prefix: str,
    *,
    fused_linear_cls: type[MergedColumnParallelLinear] = MergedColumnParallelLinear,
) -> None:
    """Build the indexer's checkpoint layers `wk` (BF16, or FP8 as the
    checkpoint stores it and run in BF16: `bf16_linear`) and
    `weights_proj` (BF16), and `wk_weights_proj`, the BF16 linear that runs
    both as one GEMM. Its weight is not a parameter: it holds `wk` and
    `weights_proj`'s rows and is refilled after every load and every in-place
    reload of the runtime weights (`fuse_indexer_wk_weights_proj` from the
    indexer's post-load hook)."""
    # wk stays exact (e.g. under online quantization): the fused GEMM is BF16
    indexer.wk = bf16_linear(
        partial(
            ReplicatedLinear,
            hidden_size,
            indexer.head_dim,
            bias=False,
            prefix=f"{prefix}.wk",
        ),
        quant_config,
    )
    indexer.refresh_derived_weights = indexer.process_weights_after_loading
    indexer.weights_proj = ReplicatedLinear(
        hidden_size, indexer.n_head, bias=False, prefix=f"{prefix}.weights_proj"
    )
    fused = fused_linear_cls(
        hidden_size,
        [indexer.head_dim, indexer.n_head],
        bias=False,
        disable_tp=True,
        prefix=f"{prefix}.wk_weights_proj",
    )
    weight = fused.weight.data
    del fused.weight
    fused.weight = weight  # a plain attribute: loaders and reloads skip it
    indexer.wk_weights_proj = fused
    # wk and weights_proj own no storage: their weights are views of the fused
    # one. weights_proj's is its rows after wk's. wk's starts at offset 0 in
    # the dtype it loads: FP8 bytes occupy the first half of wk's rows until
    # post-load processing dequantizes them (through a temporary) into those
    # rows; a direct reload views them back to FP8 at the same address.
    indexer.weights_proj.weight.data = weight[indexer.head_dim :]
    wk_weight = indexer.wk.weight
    indexer.wk.weight.data = storage_view(
        weight.untyped_storage(),
        0,
        wk_weight.shape,
        wk_weight.stride(),
        wk_weight.dtype,
    )


def fuse_indexer_wk_weights_proj(indexer: nn.Module) -> None:
    """Fill the fused BF16 `wk_weights_proj` weight in place (captured CUDA
    graphs keep its address) from `wk` and `weights_proj`, copying only a
    part that is not already a view of its rows (e.g. dots3's own
    `weights_proj`)."""
    proj = indexer.wk_weights_proj
    if proj.weight.is_meta:  # weight cache IPC load: only parameters arrive
        proj.weight = torch.empty_like(proj.weight, device=indexer.wk.weight.device)
    row = 0
    for layer in (indexer.wk, indexer.weights_proj):
        part = get_and_maybe_dequant_weights(layer, out_dtype=proj.weight.dtype)
        rows = proj.weight[row : row + part.shape[0]]
        row += part.shape[0]
        if part.data_ptr() != rows.data_ptr() or part.stride() != rows.stride():
            rows.copy_(part)
