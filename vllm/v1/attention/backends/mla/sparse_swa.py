# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import torch
import vllm.envs as envs
from transformers import DeepseekV4Config

from vllm.config import (
    CacheConfig,
    VllmConfig,
    get_current_vllm_config,
    get_layers_from_vllm_config,
)
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.warmup.jit_warmup import (
    WarmupIntRange,
    kernel_launcher,
    zip_inputs,
)
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    LaunchSpec,
    TritonWarmupTensor,
    VllmTritonJitKernel,
)
from vllm.platforms import current_platform
from vllm.transformers_utils.deepseek_v4_utils import get_compress_ratios
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv, next_power_of_2
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
    MultipleOf,
    max_decode_query_len,
)
from vllm.v1.attention.backends.mla.compressor_utils import (
    get_dspark_swa_index_width,
)
from vllm.v1.attention.backends.mla.sparse_utils import block_stride_rows
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.attention.ops.flashmla import FlashMLASchedMeta, get_mla_metadata
from vllm.v1.attention.ops.metadata import compute_token_to_req_indices
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    KVCacheLayerConfig,
    MLAAttentionSpec,
    get_kv_quant_mode,
)
from vllm.v1.worker.gpu.buffer_utils import UvaBufferPool

# DeepseekV4 decode layer types, keyed by compress_ratio. Each type has a distinct
# (topk, extra_topk, extra_page_block_size) config, so they cannot share a
# FlashMLA tile-scheduler plan. Within a type, all ~60 DeepseekV4 layers share one
# plan per step because b / s_q / h_q / page_block_sizes / topks are identical.
_LAYER_TYPE_SWAONLY = "swaonly"
_LAYER_TYPE_C4A = "c4a"
_LAYER_TYPE_C128A = "c128a"
# v4.1 ratio-1 / ratio-2 indexer layers: same indexer-path shape as C4A, but
# their compressed page block is block_size // ratio, so each gets its own plan.
# v4.1 builders classify layer types themselves (ratio 0 is SWA-only there); see
# deepseek_v41/sparse_mla.py.
_LAYER_TYPE_C1A = "c1a"
_LAYER_TYPE_C2A = "c2a"


def _layer_type_for(compress_ratio: int) -> str:
    if compress_ratio <= 1:
        return _LAYER_TYPE_SWAONLY
    if compress_ratio == 2:
        return _LAYER_TYPE_C2A
    if compress_ratio == 4:
        return _LAYER_TYPE_C4A
    if compress_ratio == 128:
        return _LAYER_TYPE_C128A
    raise ValueError(
        f"Unsupported DeepseekV4 compress_ratio={compress_ratio}; "
        "expected 1, 2, 4, or 128."
    )


class DeepseekV4SWACache(torch.nn.Module, AttentionLayerBase):
    def __init__(
        self,
        head_dim: int,
        window_size: int,
        dtype: torch.dtype,
        prefix: str,
        cache_config: CacheConfig,
        backend_cls: "type[AttentionBackend] | None" = None,
        block_size: int = 64,
        packed_bytes_per_token: int = 584,
        packed_page_alignment: int = 576,
        packed_block_stride_alignment: int | None = None,
        bounded_replay: bool = False,
    ):
        super().__init__()
        self.backend_cls = backend_cls or DeepseekSparseSWABackend
        # DeepseekV4.1 SWA bounded replay.
        self.bounded_replay = bounded_replay
        self.kv_cache = torch.tensor([])
        self.head_dim = head_dim
        self.window_size = window_size
        self.prefix = prefix
        self.cache_config = cache_config
        self.dtype = dtype
        self.packed_bytes_per_token = packed_bytes_per_token
        self.packed_page_alignment = packed_page_alignment
        self.packed_block_stride_alignment = packed_block_stride_alignment
        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

        # Any multiple of 32; the sparse decode kernels take the page size at
        # runtime.
        self.block_size = block_size
        # uint8: fp8_ds_mla UE8M0 paged layout. bfloat16 / float8_e4m3fn:
        # contiguous full-cache layout.
        assert self.dtype in (torch.uint8, torch.bfloat16, torch.float8_e4m3fn)
        # Set by readers that address the records as rows of the whole cache.
        self.index_rows = False

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        # [B, H=1, N, C] -> [B, N, C]
        self.kv_cache = kv_cache.squeeze(1)

    def index_block_stride(self, block_size: int) -> int:
        """Units between blocks in this cache's SWA indices: slots, or rows of
        the bound cache when its reader addresses rows."""
        return block_stride_rows(self.kv_cache) if self.index_rows else block_size

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        # fp8_ds_mla's UE8M0 paged layout rounds its page up to the decode
        # kernel's TMA stride; contiguous bf16/fp8 cache uses the natural
        # element-size page.
        uses_fp8_ds_mla_layout = self.cache_config.cache_dtype in (
            "fp8_ds_mla",
            "nvfp4_ds_mla",
        )
        spec = MLAAttentionSpec(
            block_size=self.block_size,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=self.head_dim,
            dtype=self.dtype,
            cache_dtype_str=self.cache_config.cache_dtype,
            state_content_bytes=(
                self.packed_bytes_per_token if uses_fp8_ds_mla_layout else None
            ),
            # Packed page alignment; 512B for FlashInfer sparse (#44577).
            alignment=self.packed_page_alignment if uses_fp8_ds_mla_layout else 512,
            block_stride_alignment=(
                self.packed_block_stride_alignment if uses_fp8_ds_mla_layout else None
            ),
            model_version="deepseek_v4",
            kv_quant_mode=get_kv_quant_mode(self.cache_config.cache_dtype),
        )
        transfer_partition = ""
        extra_retained_tokens = 0
        if getattr(vllm_config, "uses_dsv41_encoder_only_handoff", False) is True:
            from vllm.config.kv_transfer import dsv41_encoder_only_boundary_layer
            from vllm.model_executor.models.utils import extract_layer_index

            boundary = dsv41_encoder_only_boundary_layer(
                vllm_config.model_config.hf_text_config
            )
            layer_id = extract_layer_index(self.prefix)
            transfer_partition = (
                "decoder_swa"
                if self.is_draft_layer or layer_id >= boundary
                else "encoder_swa"
            )
            # Retain the full `window_size` tokens (reach = window_size) so an
            # unaligned prompt length `H` never retires block `(H - window) // bs`
            # during P->D handoff or chunked L20..39 replay.
            extra_retained_tokens = 1
        elif getattr(vllm_config, "uses_dsv41_exact_yoco_handoff", False) is True:
            from vllm.model_executor.models.utils import extract_layer_index

            # Keep all 40 target SWA layers (L0..39) in one partition and
            # DSpark draft SWA layers (L40..42, named `model.layers.40..` or
            # `draft_model.*`) in their own windowed draft bucket.
            num_target_layers = getattr(
                vllm_config.model_config.hf_text_config, "num_hidden_layers", None
            )
            layer_id = extract_layer_index(self.prefix)
            is_draft_swa = self.is_draft_layer or (
                num_target_layers is not None and layer_id >= num_target_layers
            )
            transfer_partition = "draft_swa" if is_draft_swa else "target_swa"
        return SlidingWindowManager.layer_config(
            spec,
            sliding_window=self.window_size,
            extra_retained_tokens=extra_retained_tokens,
            bounded_replay=self.bounded_replay,
            transfer_partition=transfer_partition,
        )

    def forward(self): ...

    def get_attn_backend(self) -> type[AttentionBackend]:
        return self.backend_cls


class DeepseekSparseSWABackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "DEEPSEEK_SPARSE_SWA"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [MultipleOf(32)]

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        return 256

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [512]

    @staticmethod
    def get_builder_cls() -> type["DeepseekSparseSWAMetadataBuilder"]:
        if current_platform.is_xpu():
            from vllm.models.deepseek_v4.xpu.xpu_sparse import (
                DeepseekV4XPUSparseSWAMetadataBuilder,
            )

            return DeepseekV4XPUSparseSWAMetadataBuilder
        if current_platform.is_rocm():
            from vllm.models.deepseek_v4.amd.rocm import (
                DeepseekV4ROCMAiterSparseSWAMetadataBuilder,
            )

            return DeepseekV4ROCMAiterSparseSWAMetadataBuilder
        if current_platform.is_cpu():
            from vllm.models.deepseek_v4.cpu.cpu_mla import (
                DeepseekV4CPUSparseSWAMetadataBuilder,
            )

            return DeepseekV4CPUSparseSWAMetadataBuilder
        return DeepseekSparseSWAMetadataBuilder


@dataclass
class DeepseekSparseSWAMetadata:
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    block_size: int
    seq_lens: torch.Tensor | None = None  # [num_seqs]
    query_start_loc: torch.Tensor | None = None  # [num_seqs + 1]
    query_start_loc_cpu: torch.Tensor | None = None  # [num_seqs + 1]

    is_valid_token: torch.Tensor | None = None  # [num_tokens]
    token_to_req_indices: torch.Tensor | None = None  # [num_tokens]
    decode_swa_indices: torch.Tensor | None = None  # [num_decode_tokens, width]
    decode_swa_lens: torch.Tensor | None = None  # [num_decode_tokens]
    # window_size (causal) or noncausal_index_width (DSpark non-causal).
    decode_swa_width: int = 0
    # Paged-coordinate prefill SWA indices/lens (FP8 paged-direct prefill).
    prefill_swa_indices: torch.Tensor | None = (
        None  # [num_prefill_tokens, 1, prefill_index_width]
    )
    prefill_swa_lens: torch.Tensor | None = None  # [num_prefill_tokens]
    # In-image bidirectional visibility (vision variant): per-token counts of
    # extra visible tokens to the left/right inside an image span. Indexed by
    # absolute (decode-first) token position; only prefill rows are written.
    # None when the model is text-only or the batch has no image spans.
    prefill_left_visible: torch.Tensor | None = None
    prefill_right_visible: torch.Tensor | None = None
    # SWA bounded replay: [num_reqs] lower bound of the positions a request's
    # window attention may read (SWA bounded replay);
    # zeros when nothing replays.
    replay_start: torch.Tensor | None = None
    # PCP cache writes use the gathered slots; queries use rank-local slots.
    cache_slot_mapping: torch.Tensor | None = None
    cache_positions: torch.Tensor | None = None
    # Token parallel: the rank-local rows other ranks' windows read, and the
    # slots and positions of the rows the ranks send (this rank's own padded).
    token_parallel_rows: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    # Number of decode/prefill requests/tokens (batch is reordered: decodes first)
    num_decodes: int = 0
    num_prefills: int = 0
    num_decode_tokens: int = 0
    num_prefill_tokens: int = 0
    max_decode_query_len: int = 1
    flashinfer_decode_topk_lens: torch.Tensor | None = None
    flashinfer_decode_seq_lens: torch.Tensor | None = None

    # Pre-computed prefill metadata shared across all DeepseekV4 attention layers.
    prefill_seq_lens: torch.Tensor | None = None
    prefill_seq_lens_cpu: torch.Tensor | None = None
    prefill_gather_lens: torch.Tensor | None = None
    prefill_query_lens_cpu: torch.Tensor | None = None
    prefill_window_size: int = 0
    prefill_max_model_len: int = 0
    prefill_max_num_batched_tokens: int = 0

    # Per-layer-type FlashMLA tile-scheduler metadata. One FlashMLASchedMeta
    # per present DeepseekV4 layer type, shared across all ~60 layers of that type
    # within a decode step. The first forward call of a given type triggers
    # the in-kernel planner (which also allocates tile_scheduler_metadata and
    # num_splits via PyTorch's graph-aware allocator); subsequent same-type
    # calls skip planning and reuse the plan. Fresh instance per build(), so
    # have_initialized is always False at the start of a step and the plan
    # is re-derived from current seq_lens / topk_length on replay.
    # None for layer types the model does not use (or when num_decode_tokens
    # is zero).
    tile_sched_swaonly: "FlashMLASchedMeta | None" = None
    tile_sched_c4a: "FlashMLASchedMeta | None" = None
    tile_sched_c128a: "FlashMLASchedMeta | None" = None
    tile_sched_c1a: "FlashMLASchedMeta | None" = None
    tile_sched_c2a: "FlashMLASchedMeta | None" = None
    flashinfer_sparse_index_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = field(
        default_factory=dict
    )

    def get_prefill_chunk_plan(
        self,
        compress_ratio: int,
        prefill_chunk_size: int,
        has_compressed: bool | None = None,
    ) -> list[tuple[int, int, int, int]]:
        if self.num_prefills == 0:
            return []

        assert self.prefill_seq_lens_cpu is not None
        assert self.prefill_query_lens_cpu is not None

        # Whether the layer gathers a compressed-KV region into the prefill
        # workspace. v4.0 callers keep the legacy default (ratio <= 1 means
        # SWA-only); v4.1 passes has_compressed explicitly because its
        # compress_ratio==1 layers DO have a full-length compressed cache.
        if has_compressed is None:
            has_compressed = compress_ratio > 1

        # query_len <= max_num_batched_tokens and
        # gather_len <= query_len + min(prefix_len, window_size - 1) (a replay
        # boundary only shrinks it), so the worst-case gathered width is
        # bounded by max_num_batched_tokens + window_size - 1. The compressed
        # prefix pool is bounded by ceil(max_model_len / compress_ratio). The
        # CPU gather lengths below are this upper bound, for chunk planning
        # only; the kernels use the exact per-request values.
        max_workspace_area = prefill_chunk_size * (
            (cdiv(self.prefill_max_model_len, compress_ratio) if has_compressed else 0)
            + self.prefill_window_size
            + self.prefill_max_num_batched_tokens
        )
        prefix_lens_cpu = self.prefill_seq_lens_cpu - self.prefill_query_lens_cpu
        gather_lens_cpu = self.prefill_query_lens_cpu + torch.clamp(
            prefix_lens_cpu, min=0, max=self.prefill_window_size - 1
        )
        compressed_lens_cpu = (
            torch.div(
                self.prefill_seq_lens_cpu,
                compress_ratio,
                rounding_mode="floor",
            )
            if has_compressed
            else torch.zeros_like(self.prefill_seq_lens_cpu)
        )

        chunk_plan: list[tuple[int, int, int, int]] = []
        chunk_start = 0
        while chunk_start < self.num_prefills:
            chunk_max_compressed = int(compressed_lens_cpu[chunk_start].item())
            chunk_max_gather = int(gather_lens_cpu[chunk_start].item())
            chunk_end = chunk_start + 1

            while chunk_end < self.num_prefills:
                candidate_max_compressed = max(
                    chunk_max_compressed,
                    int(compressed_lens_cpu[chunk_end].item()),
                )
                candidate_max_gather = max(
                    chunk_max_gather,
                    int(gather_lens_cpu[chunk_end].item()),
                )
                candidate_width = candidate_max_compressed + candidate_max_gather
                candidate_area = (chunk_end - chunk_start + 1) * candidate_width
                if candidate_area > max_workspace_area:
                    break
                chunk_max_compressed = candidate_max_compressed
                chunk_max_gather = candidate_max_gather
                chunk_end += 1

            chunk_plan.append(
                (
                    chunk_start,
                    chunk_end,
                    chunk_max_compressed,
                    chunk_max_compressed + chunk_max_gather,
                )
            )
            chunk_start = chunk_end

        return chunk_plan


class ComputePrefillMetadataKernel(
    VllmTritonJitKernel["ComputePrefillMetadataKernel.CompileKey"]
):
    @dataclass(frozen=True, slots=True)
    class CompileKey:
        block_size: int

    @staticmethod
    @triton.jit(do_not_specialize=["num_prefills", "num_decodes", "window_size"])
    def kernel(
        # Outputs
        prefill_gather_lens_ptr,
        # Inputs
        seq_lens_ptr,
        query_start_loc_ptr,
        replay_start_ptr,
        num_prefills,
        num_decodes,
        window_size,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Compute prefill gather_lens in a single pass."""
        offset = tl.arange(0, BLOCK_SIZE)
        mask = offset < num_prefills
        # SM12x + Triton 3.6 raises IMA on out-of-bounds address arithmetic for
        # masked-off lanes even though the load mask gates the actual read, so
        # clamp the offset. Caller guarantees num_prefills > 0.
        safe_offset = tl.minimum(offset, num_prefills - 1)

        seq_len = tl.load(seq_lens_ptr + num_decodes + safe_offset, mask=mask)
        qsl_start = tl.load(query_start_loc_ptr + num_decodes + safe_offset, mask=mask)
        qsl_end = tl.load(
            query_start_loc_ptr + num_decodes + safe_offset + 1, mask=mask
        )

        query_len = qsl_end - qsl_start
        prefix_len = seq_len - query_len
        # Context below replay_start has no window KV (SWA bounded replay).
        replay_start = tl.load(replay_start_ptr + num_decodes + safe_offset, mask=mask)
        visible_prefix = tl.maximum(prefix_len - replay_start, 0)
        gather_len = query_len + tl.minimum(visible_prefix, window_size - 1)

        tl.store(prefill_gather_lens_ptr + offset, gather_len, mask=mask)

    def dispatch(
        self,
        *,
        num_prefills: int,
    ) -> CompileKey:
        return self.CompileKey(
            block_size=next_power_of_2(num_prefills),
        )

    def get_warmup_keys(self, vllm_config: VllmConfig) -> list[CompileKey]:
        scheduler_config = vllm_config.scheduler_config
        max_prefills = max(
            1,
            min(
                scheduler_config.max_num_seqs,
                scheduler_config.max_num_batched_tokens,
            ),
        )
        return self._trace_dispatch(self.dispatch)(
            num_prefills=WarmupIntRange(1, max_prefills + 1),
        )

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        int32_ptr = TritonWarmupTensor(torch.int32)
        return dict(
            prefill_gather_lens=int32_ptr,
            seq_lens=int32_ptr,
            query_start_loc=int32_ptr,
            replay_start=int32_ptr,
            num_prefills=compile_key.block_size,
            num_decodes=0,
            window_size=1,
        )

    @kernel_launcher
    def __call__(
        self,
        prefill_gather_lens: torch.Tensor,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        replay_start: torch.Tensor,
        num_prefills: int,
        num_decodes: int,
        window_size: int,
    ) -> LaunchSpec:
        compile_key = self.dispatch(num_prefills=num_prefills)
        return (1,), dict(
            BLOCK_SIZE=compile_key.block_size,
        )


class DeepseekSparseSWAMetadataBuilder(AttentionMetadataBuilder):
    """Builds metadata for DeepseekV4 SWA cache.

    Similar to the indexer, this handles mixed batches by:
    1. Using split_decodes_and_prefills() to determine the boundary
    2. Building separate metadata for decode and prefill portions

    Supports:
    - Mixed decode/prefill batches
    - MTP (Multi-Token Prediction) where decode has query_len > 1
    - Chunked prefill (aligns with the indexer's chunking)
    """

    reorder_batch_threshold: int | None = None
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    supports_draft_decode_metadata_update = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert isinstance(self.kv_cache_spec, MLAAttentionSpec)
        mla_spec = self.kv_cache_spec
        self.head_size = mla_spec.head_size  # Already considered quantization.
        assert isinstance(mla_spec.tokens_per_state, int)
        self.compress_ratio = mla_spec.tokens_per_state
        self.block_size = mla_spec.block_size
        self.max_model_len = self.vllm_config.model_config.max_model_len
        self.max_num_batched_tokens = (
            self.vllm_config.scheduler_config.max_num_batched_tokens
        )

        # Handle MTP: adjust decode_threshold like the indexer does
        spec_config = self.vllm_config.speculative_config
        self.num_speculative_tokens = (
            spec_config.num_speculative_tokens if spec_config else 0
        )
        # sparse_swa has no MQA-vs-dense-MHA routing, so multi-token queries take
        # the prefill path and the decode/prefill split stays at the widest
        # decode.
        self.decode_threshold = max_decode_query_len(self.vllm_config)
        # Context parallelism (and token parallelism) cuts prefills at rank
        # boundaries, leaving short extends that must keep the prefill path
        # (bidirectional image spans), as the indexer's split does.
        self.treat_short_extends_as_decodes = True
        self.reorder_batch_threshold = None

        hf_config = self.vllm_config.model_config.hf_config
        assert hasattr(hf_config, "sliding_window")
        self.window_size = hf_config.sliding_window

        # V4 vision variant: image spans (up to vision_max_n_token tokens) are
        # visible bidirectionally, so prefill index rows widen from
        # window_size to window_size + max_image_tokens. V4.1 image tokens use
        # the plain causal window, and text-only models keep
        # max_image_tokens == 0 everywhere.
        self.max_image_tokens = (
            getattr(hf_config, "vision_max_n_token", 0)
            if isinstance(hf_config, DeepseekV4Config)
            and getattr(hf_config, "vision_n_layers", 0) > 0
            else 0
        )
        self.prefill_index_width = self.window_size + self.max_image_tokens

        # Detect which DeepseekV4 layer types this model uses so we only build a
        # FlashMLA tile-scheduler plan for types that will actually be called.
        # Models without compress_ratios (pure SWA) fall back to swaonly.
        compress_ratios = get_compress_ratios(hf_config) or [1]
        self._layer_types: set[str] = set()
        for ratio in compress_ratios:
            self._layer_types.add(_layer_type_for(int(ratio)))

        max_tokens = self.vllm_config.scheduler_config.max_num_batched_tokens
        self.token_to_req_indices = torch.zeros(
            max_tokens,
            dtype=torch.int32,
            device=self.device,
        )
        self.decode_swa_indices = torch.zeros(
            max_tokens,
            1,
            self.window_size,
            dtype=torch.int32,
            device=self.device,
        )
        self.decode_swa_lens = torch.zeros(
            max_tokens,
            dtype=torch.int32,
            device=self.device,
        )
        # Allocated unconditionally — consumer picks paged-direct vs dequant
        # at call time.
        self.prefill_swa_indices = torch.zeros(
            max_tokens,
            1,
            self.prefill_index_width,
            dtype=torch.int32,
            device=self.device,
        )
        self.prefill_swa_lens = torch.zeros(
            max_tokens,
            dtype=torch.int32,
            device=self.device,
        )
        # In-image visibility side buffers (vision variant only). The span
        # CSR is uploaded per step from mm_req_doc_ranges; span capacity is
        # bounded by max_tokens since each span holds at least one token.
        self._span_indptr_staging: UvaBufferPool | None = None
        self._span_starts_staging: UvaBufferPool | None = None
        self._span_ends_staging: UvaBufferPool | None = None
        if self.max_image_tokens > 0:
            self.left_visible = torch.zeros(
                max_tokens, dtype=torch.int32, device=self.device
            )
            self.right_visible = torch.zeros(
                max_tokens, dtype=torch.int32, device=self.device
            )
            self.span_indptr = torch.zeros(
                self.vllm_config.scheduler_config.max_num_seqs + 1,
                dtype=torch.int32,
                device=self.device,
            )
            self.span_starts = torch.zeros(
                max_tokens, dtype=torch.int32, device=self.device
            )
            self.span_ends = torch.zeros(
                max_tokens, dtype=torch.int32, device=self.device
            )
            if self.device.type == current_platform.device_type:
                self._span_indptr_staging = UvaBufferPool(
                    self.vllm_config.scheduler_config.max_num_seqs + 1,
                    torch.int32,
                )
                self._span_starts_staging = UvaBufferPool(max_tokens, torch.int32)
                self._span_ends_staging = UvaBufferPool(max_tokens, torch.int32)
        self.is_valid_token = torch.zeros(
            max_tokens,
            dtype=torch.bool,
            device=self.device,
        )

        # DSpark draft: the block is non-causal (every query attends to the
        # trailing window of context PLUS all query tokens, including future ones),
        # so its per-token index list is wider than `window_size`. The kernel pads
        # the q-head count to B_TOPK. Pad to a kernel-supported width; the logical
        # SWA window remains unchanged when the padded matrix is built.
        self.is_dspark = spec_config is not None and spec_config.use_dspark()
        self.noncausal_index_width = (
            get_dspark_swa_index_width(
                self.window_size,
                self.num_speculative_tokens,
            )
            if self.is_dspark
            else 0
        )
        self.decode_swa_indices_noncausal: torch.Tensor | None = None
        self._max_tokens = max_tokens
        # replay_start when no group replays: no lower bound.
        self.no_replay_start = torch.zeros(
            self.vllm_config.scheduler_config.max_num_seqs + 1,
            dtype=torch.int32,
            device=self.device,
        )
        self._index_block_stride: int | None = None

    @property
    def index_block_stride(self) -> int:
        """Units between blocks in the SWA indices, as the group's bound caches
        are read: slots (`block_size`) or rows of the whole cache."""
        if self._index_block_stride is None:
            layers = get_layers_from_vllm_config(
                self.vllm_config, DeepseekV4SWACache, self.layer_names
            )
            strides = {
                layer.index_block_stride(self.block_size) for layer in layers.values()
            } or {self.block_size}
            if len(strides) > 1:
                raise ValueError(f"SWA caches of one group index {strides} apart")
            (self._index_block_stride,) = strides
        return self._index_block_stride

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
        replay_start: torch.Tensor | None = None,
    ) -> DeepseekSparseSWAMetadata:
        """Build SWA metadata for mixed decode/prefill batches.

        The batch is assumed to be reordered with decodes first (by vLLM scheduler).
        We use split_decodes_and_prefills() to find the boundary, then build
        separate window_topk_idxs for each portion.

        For prefill, we use chunked prefill to align with the indexer's chunking.

        `replay_start` ([num_reqs], SWA bounded replay): the position from
        which each request holds window KV; the model state passes it for every
        batch of a replaying group, graph captures pass nothing.
        """
        seq_lens = common_attn_metadata.seq_lens
        seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
        query_start_loc = common_attn_metadata.query_start_loc
        query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu
        block_table = common_attn_metadata.block_table_tensor
        slot_mapping = common_attn_metadata.slot_mapping

        # Split into decode and prefill portions using configurable threshold
        (num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens) = (
            split_decodes_and_prefills(
                common_attn_metadata,
                decode_threshold=self.decode_threshold,
                treat_short_extends_as_decodes=self.treat_short_extends_as_decodes,
            )
        )

        # NOTE: Ensure all metadata tensors maintain fixed memory addresses
        # for CUDA graph compatibility.
        token_to_req_indices = common_attn_metadata.token_to_req_indices(
            self.token_to_req_indices
        )

        is_valid_token = self.is_valid_token[: slot_mapping.shape[0]]
        torch.ge(slot_mapping, 0, out=is_valid_token)
        if replay_start is None:
            # Graph captures build without it; their dummy batches replay nothing.
            replay_start = self.no_replay_start

        non_causal = not common_attn_metadata.causal
        decode_swa_width = (
            self.noncausal_index_width if non_causal else self.window_size
        )
        decode_swa_indices = self.decode_swa_indices
        if num_decode_tokens > 0:
            self.decode_swa_lens[num_decode_tokens:] = 0
            if non_causal:
                assert self.is_dspark, (
                    "Non-causal DeepseekV4 SWA is only supported for the DSpark "
                    "speculation mode, but causal=False was set without DSpark."
                )
                if self.decode_swa_indices_noncausal is None:
                    self.decode_swa_indices_noncausal = torch.zeros(
                        self._max_tokens,
                        1,
                        self.noncausal_index_width,
                        dtype=torch.int32,
                        device=self.device,
                    )
                decode_swa_indices = self.decode_swa_indices_noncausal
                # No replay_start: decode rows sit above the hit, so a
                # request's replayed window never reaches them.
                _COMPUTE_DSPARK_NONCAUSAL_SWA_INDICES_KERNEL(
                    decode_swa_indices,
                    self.decode_swa_lens,
                    self.window_size,
                    self.noncausal_index_width,
                    query_start_loc,
                    seq_lens,
                    token_to_req_indices,
                    is_valid_token,
                    block_table,
                    self.block_size,
                    self.index_block_stride,
                    num_tokens=num_decode_tokens,
                    token_offset=0,
                )
            else:
                _COMPUTE_SWA_INDICES_AND_LENS_KERNEL(
                    decode_swa_indices,
                    self.decode_swa_lens,
                    self.window_size,
                    decode_swa_indices.shape[-1],
                    self.decode_swa_lens,  # unused (HAS_IMAGE=False)
                    self.decode_swa_lens,  # unused (HAS_IMAGE=False)
                    query_start_loc,
                    seq_lens,
                    token_to_req_indices,
                    is_valid_token,
                    block_table,
                    self.block_size,
                    self.index_block_stride,
                    replay_start,
                    num_tokens=num_decode_tokens,
                    token_offset=0,
                )

        # Vision variant: per-token in-image visibility for prefill tokens.
        # Decode tokens are always past the image spans (spans are prefilled
        # atomically), so the decode path above never needs them.
        prefill_left_visible: torch.Tensor | None = None
        prefill_right_visible: torch.Tensor | None = None
        mm_ranges = common_attn_metadata.mm_req_doc_ranges
        if (
            self.max_image_tokens > 0
            and num_prefill_tokens > 0
            and mm_ranges
            and any(mm_ranges.values())
        ):
            prefill_left_visible, prefill_right_visible = self._build_image_visibility(
                common_attn_metadata.num_reqs,
                mm_ranges,
                num_decode_tokens,
                num_prefill_tokens,
                seq_lens,
                query_start_loc,
                token_to_req_indices,
            )

        # Prefill SWA indices live in paged coordinates. `token_offset` lets
        # the kernel read is_valid_token / token_to_req_indices at absolute
        # prefill positions while writing output starting at index 0.
        if num_prefill_tokens > 0:
            has_image = prefill_left_visible is not None
            prefill_swa_indices = self.prefill_swa_indices[:num_prefill_tokens]
            prefill_swa_lens = self.prefill_swa_lens[:num_prefill_tokens]
            _COMPUTE_SWA_INDICES_AND_LENS_KERNEL(
                prefill_swa_indices,
                prefill_swa_lens,
                self.window_size,
                self.prefill_index_width,
                prefill_left_visible if has_image else prefill_swa_lens,
                prefill_right_visible if has_image else prefill_swa_lens,
                query_start_loc,
                seq_lens,
                token_to_req_indices,
                is_valid_token,
                block_table,
                self.block_size,
                self.index_block_stride,
                replay_start,
                num_tokens=num_prefill_tokens,
                token_offset=num_decode_tokens,
                has_image=has_image,
            )

        # Pre-compute DeepseekV4 prefill metadata shared across all attention layers.
        deepseek_v4_fields = self._build_deepseek_v4_metadata(
            num_decodes,
            num_prefills,
            seq_lens,
            seq_lens_cpu,
            query_start_loc,
            query_start_loc_cpu,
            replay_start,
        )

        # Per-layer-type tile-scheduler plan holders. Empty FlashMLASchedMeta
        # per present DeepseekV4 layer type; the first flash_mla_with_kvcache call of
        # each type triggers the planner and all same-type layers reuse the
        # resulting plan for the rest of the step.
        tile_sched = self.build_tile_scheduler(num_decode_tokens)

        return DeepseekSparseSWAMetadata(
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            query_start_loc_cpu=query_start_loc_cpu,
            block_table=block_table,
            slot_mapping=slot_mapping,
            is_valid_token=is_valid_token,
            token_to_req_indices=token_to_req_indices,
            decode_swa_indices=decode_swa_indices[:num_decode_tokens],
            decode_swa_lens=self.decode_swa_lens[:num_decode_tokens],
            decode_swa_width=decode_swa_width,
            prefill_swa_indices=(
                self.prefill_swa_indices[:num_prefill_tokens]
                if num_prefill_tokens > 0
                else None
            ),
            prefill_swa_lens=(
                self.prefill_swa_lens[:num_prefill_tokens]
                if num_prefill_tokens > 0
                else None
            ),
            prefill_left_visible=prefill_left_visible,
            prefill_right_visible=prefill_right_visible,
            replay_start=replay_start,
            block_size=self.block_size,
            num_decodes=num_decodes,
            num_prefills=num_prefills,
            num_decode_tokens=num_decode_tokens,
            num_prefill_tokens=num_prefill_tokens,
            # Upper bound on decode-split rows for the kernel's max_q_len
            # hint. common max_query_len bounds every row (scheduled max under
            # adaptive verification), clamped to what the split can admit so a
            # mixed batch's prefill max does not inflate decode scheduling.
            max_decode_query_len=min(
                common_attn_metadata.max_query_len, self.decode_threshold
            ),
            tile_sched_swaonly=tile_sched[_LAYER_TYPE_SWAONLY],
            tile_sched_c4a=tile_sched[_LAYER_TYPE_C4A],
            tile_sched_c128a=tile_sched[_LAYER_TYPE_C128A],
            tile_sched_c1a=tile_sched[_LAYER_TYPE_C1A],
            tile_sched_c2a=tile_sched[_LAYER_TYPE_C2A],
            **deepseek_v4_fields,  # type: ignore[arg-type]
        )

    def _build_image_visibility(
        self,
        num_reqs: int,
        mm_ranges: dict[int, list[tuple[int, int]]],
        num_decode_tokens: int,
        num_prefill_tokens: int,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        token_to_req_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Upload image spans and compute per-token in-image visibility.

        Returns (left, right) int32 tensors indexed by absolute (decode-first)
        token position; only prefill rows are meaningful.
        """
        indptr = [0] * (num_reqs + 1)
        starts: list[int] = []
        ends: list[int] = []
        for req_idx in range(num_reqs):
            for span_start, span_end in mm_ranges.get(req_idx, ()):
                starts.append(span_start)
                ends.append(span_end)
            indptr[req_idx + 1] = len(starts)
        num_spans = len(starts)
        assert num_spans <= self.span_starts.shape[0]
        indptr_staging = getattr(self, "_span_indptr_staging", None)
        if (
            indptr_staging is not None
            and self.span_indptr.device.type == current_platform.device_type
        ):
            indptr_staging.copy_to_gpu(
                np.asarray(indptr, dtype=np.int32),
                out=self.span_indptr[: num_reqs + 1],
            )
            if num_spans > 0:
                starts_staging = self._span_starts_staging
                ends_staging = self._span_ends_staging
                assert starts_staging is not None and ends_staging is not None
                starts_staging.copy_to_gpu(
                    np.asarray(starts, dtype=np.int32),
                    out=self.span_starts[:num_spans],
                )
                ends_staging.copy_to_gpu(
                    np.asarray(ends, dtype=np.int32),
                    out=self.span_ends[:num_spans],
                )
        else:
            self.span_indptr[: num_reqs + 1].copy_(
                torch.tensor(indptr, dtype=torch.int32)
            )
            if num_spans > 0:
                self.span_starts[:num_spans].copy_(
                    torch.tensor(starts, dtype=torch.int32)
                )
                self.span_ends[:num_spans].copy_(torch.tensor(ends, dtype=torch.int32))
        _compute_image_visibility_kernel[(num_prefill_tokens,)](
            self.left_visible,
            self.right_visible,
            self.span_indptr,
            self.span_starts,
            self.span_ends,
            query_start_loc,
            seq_lens,
            token_to_req_indices,
            self.max_image_tokens,
            token_offset=num_decode_tokens,
        )
        end = num_decode_tokens + num_prefill_tokens
        return self.left_visible[:end], self.right_visible[:end]

    def update_draft_decode_metadata(
        self,
        metadata: DeepseekSparseSWAMetadata,
    ) -> None:
        num_tokens = metadata.num_decode_tokens
        if num_tokens == 0:
            return
        assert metadata.query_start_loc is not None
        assert metadata.seq_lens is not None
        assert metadata.token_to_req_indices is not None
        assert metadata.is_valid_token is not None
        assert metadata.decode_swa_indices is not None
        assert metadata.decode_swa_lens is not None
        assert metadata.replay_start is not None

        # Recompute the validity mask and token->request map from the device
        # buffers. Their padding differs from the dummy batch the graph was
        # captured with.
        torch.ge(metadata.slot_mapping, 0, out=metadata.is_valid_token)
        compute_token_to_req_indices(
            metadata.query_start_loc,
            metadata.token_to_req_indices,
            num_tokens,
            num_tokens,
        )

        # build() points non-causal (DSpark draft) metadata at its own buffer.
        noncausal = self.decode_swa_indices_noncausal
        if (
            noncausal is not None
            and metadata.decode_swa_indices.data_ptr() == noncausal.data_ptr()
        ):
            _COMPUTE_DSPARK_NONCAUSAL_SWA_INDICES_KERNEL(
                metadata.decode_swa_indices,
                metadata.decode_swa_lens,
                self.window_size,
                self.noncausal_index_width,
                metadata.query_start_loc,
                metadata.seq_lens,
                metadata.token_to_req_indices,
                metadata.is_valid_token,
                metadata.block_table,
                self.block_size,
                self.index_block_stride,
                num_tokens=num_tokens,
                token_offset=0,
            )
        else:
            _COMPUTE_SWA_INDICES_AND_LENS_KERNEL(
                metadata.decode_swa_indices,
                metadata.decode_swa_lens,
                metadata.decode_swa_indices.shape[-1],
                metadata.decode_swa_indices.shape[-1],
                metadata.decode_swa_lens,  # unused (HAS_IMAGE=False)
                metadata.decode_swa_lens,  # unused (HAS_IMAGE=False)
                metadata.query_start_loc,
                metadata.seq_lens,
                metadata.token_to_req_indices,
                metadata.is_valid_token,
                metadata.block_table,
                self.block_size,
                self.index_block_stride,
                metadata.replay_start,
                num_tokens=metadata.num_decode_tokens,
                token_offset=0,
            )
        tile_sched = self.build_tile_scheduler(metadata.num_decode_tokens)
        metadata.tile_sched_swaonly = tile_sched[_LAYER_TYPE_SWAONLY]
        metadata.tile_sched_c4a = tile_sched[_LAYER_TYPE_C4A]
        metadata.tile_sched_c128a = tile_sched[_LAYER_TYPE_C128A]
        metadata.tile_sched_c1a = tile_sched[_LAYER_TYPE_C1A]
        metadata.tile_sched_c2a = tile_sched[_LAYER_TYPE_C2A]
        metadata.flashinfer_sparse_index_cache.clear()

    def build_tile_scheduler(
        self, num_decode_tokens: int
    ) -> dict[str, FlashMLASchedMeta | None]:
        """Allocate one empty `FlashMLASchedMeta` per present DeepseekV4 layer type.

        Returned instances have `tile_scheduler_metadata` / `num_splits`
        set to `None`; the FlashMLA C++ decode path will allocate them and
        run the tile-scheduler planner on the first `flash_mla_with_kvcache`
        call of each type. Subsequent same-type calls reuse the plan because
        the tensors (and `have_initialized`) are populated on the struct.

        Returns all-`None` when there are no decode tokens this step, so
        `_forward_decode` sees a clean sentinel.
        """
        out: dict[str, FlashMLASchedMeta | None] = {
            _LAYER_TYPE_SWAONLY: None,
            _LAYER_TYPE_C4A: None,
            _LAYER_TYPE_C128A: None,
            _LAYER_TYPE_C1A: None,
            _LAYER_TYPE_C2A: None,
        }
        if (
            num_decode_tokens == 0
            or current_platform.is_rocm()
            or current_platform.is_xpu()
            or current_platform.is_device_capability_family(120)
        ):
            return out
        for layer_type in self._layer_types:
            # get_mla_metadata() is the official FlashMLA entry point that
            # returns a fresh empty FlashMLASchedMeta; using it keeps this
            # call site aligned with the rest of the vLLM FlashMLA backends
            # that already go through the same stub.
            out[layer_type] = get_mla_metadata()[0]
        return out

    def _build_deepseek_v4_metadata(
        self,
        num_decodes: int,
        num_prefills: int,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor | None,
        query_start_loc: torch.Tensor,
        query_start_loc_cpu: torch.Tensor,
        replay_start: torch.Tensor,
    ) -> dict[str, torch.Tensor | int | None]:
        """Pre-compute DeepseekV4 prefill metadata during the metadata build phase.

        Returns a dict of keyword arguments to pass to the
        DeepseekSparseSWAMetadata constructor.

        Note: C128A sparse metadata is computed by the FlashMLASparse builder
        (which owns the C128A block_table), not here.
        """
        result: dict[str, torch.Tensor | int | None] = {}

        # --- Prefill query metadata (single Triton kernel + CPU slicing) ---
        if num_prefills > 0:
            assert seq_lens_cpu is not None
            pfx_gather_lens = torch.empty(
                num_prefills, dtype=torch.int32, device=seq_lens.device
            )
            _COMPUTE_PREFILL_METADATA_KERNEL(
                pfx_gather_lens,
                seq_lens,
                query_start_loc,
                replay_start,
                num_prefills,
                num_decodes,
                self.window_size,
            )

            result["prefill_seq_lens"] = seq_lens[num_decodes:]
            result["prefill_seq_lens_cpu"] = seq_lens_cpu[num_decodes:]
            result["prefill_gather_lens"] = pfx_gather_lens
            result["prefill_query_lens_cpu"] = (
                query_start_loc_cpu[num_decodes + 1 : num_decodes + num_prefills + 1]
                - query_start_loc_cpu[num_decodes : num_decodes + num_prefills]
            ).to(dtype=torch.int32)
            result["prefill_window_size"] = self.window_size
            result["prefill_max_model_len"] = self.max_model_len
            result["prefill_max_num_batched_tokens"] = self.max_num_batched_tokens

        return result


@triton.jit(do_not_specialize=["token_offset"])
def _compute_image_visibility_kernel(
    left_visible_ptr,
    right_visible_ptr,
    span_indptr_ptr,
    span_starts_ptr,
    span_ends_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    token_to_req_indices_ptr,
    max_image_tokens,
    token_offset,
):
    """Per-token in-image visible counts (port of `get_image_visible`).

    One program per prefill token. A token at position pos inside a span
    [span_start, span_end] sees min(pos - span_start, max_image_tokens - 1)
    extra tokens to its left and min(span_end - pos, max_image_tokens) to its
    right; tokens outside every span get 0/0 (plain causal window).
    """
    pid = tl.program_id(0)
    token_idx = pid + token_offset
    req_idx = tl.load(token_to_req_indices_ptr + token_idx)

    query_start = tl.load(query_start_loc_ptr + req_idx)
    query_end = tl.load(query_start_loc_ptr + req_idx + 1)
    seq_len = tl.load(seq_lens_ptr + req_idx)
    pos = seq_len - (query_end - query_start) + token_idx - query_start

    span_lo = tl.load(span_indptr_ptr + req_idx)
    span_hi = tl.load(span_indptr_ptr + req_idx + 1)
    left = tl.zeros((), dtype=tl.int32)
    right = tl.zeros((), dtype=tl.int32)
    for i in range(span_lo, span_hi):
        span_start = tl.load(span_starts_ptr + i)
        span_end = tl.load(span_ends_ptr + i)
        in_span = (pos >= span_start) & (pos <= span_end)
        left = tl.where(
            in_span, tl.minimum(pos - span_start, max_image_tokens - 1), left
        )
        right = tl.where(in_span, tl.minimum(span_end - pos, max_image_tokens), right)
    tl.store(left_visible_ptr + token_idx, left)
    tl.store(right_visible_ptr + token_idx, right)


# TODO(ben): unify this kernel to reduce duplication


@triton.jit(
    do_not_specialize=[
        "swa_indices_stride",
        "block_table_stride",
        "block_stride",
        "token_offset",
    ]
)
def _compute_swa_indices_and_lens_kernel(
    swa_indices_ptr,
    swa_indices_stride,
    swa_lens_ptr,
    window_size,
    index_width,
    left_visible_ptr,
    right_visible_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    token_to_req_indices_ptr,
    is_valid_token_ptr,
    block_table_ptr,
    block_table_stride,
    block_size,
    block_stride,
    replay_start_ptr,
    token_offset,
    HAS_IMAGE: tl.constexpr,
    TRITON_BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    token_idx = pid + token_offset
    is_valid = tl.load(is_valid_token_ptr + token_idx)
    if not is_valid:
        tl.store(swa_lens_ptr + pid, 0)
        # Clear the row so a padded token cannot gather through stale indices.
        for i in range(0, index_width, TRITON_BLOCK_SIZE):
            offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
            tl.store(
                swa_indices_ptr + pid * swa_indices_stride + offset,
                -1,
                mask=offset < index_width,
            )
        return

    req_idx = tl.load(token_to_req_indices_ptr + token_idx)

    query_start = tl.load(query_start_loc_ptr + req_idx)
    query_end = tl.load(query_start_loc_ptr + req_idx + 1)
    query_len = query_end - query_start

    seq_len = tl.load(seq_lens_ptr + req_idx)
    prefix_len = seq_len - query_len

    pos = prefix_len + token_idx - query_start
    if HAS_IMAGE:
        # In-image bidirectional visibility widens the window: the window
        # starts up to max(left - (window - 1), 0) positions earlier and
        # extends `right` positions past the query token.
        left = tl.load(left_visible_ptr + token_idx)
        right = tl.load(right_visible_ptr + token_idx)
    else:
        left = 0
        right = 0
    left_add = tl.maximum(left - (window_size - 1), 0)
    start_pos = tl.maximum(pos - (window_size - 1) - left_add, 0)
    # SWA bounded replay: no window KV exists below the request's replay start.
    start_pos = tl.maximum(start_pos, tl.load(replay_start_ptr + req_idx))
    end_pos = pos + right + 1

    swa_len = end_pos - start_pos
    tl.store(swa_lens_ptr + pid, swa_len)

    for i in range(0, index_width, TRITON_BLOCK_SIZE):
        offset = i + tl.arange(0, TRITON_BLOCK_SIZE)

        pos_offset = start_pos + offset
        block_indices = pos_offset // block_size
        block_numbers = tl.load(
            block_table_ptr + req_idx * block_table_stride + block_indices,
            mask=pos_offset < end_pos,
        )
        block_offsets = pos_offset % block_size
        slot_ids = block_numbers * block_stride + block_offsets

        slot_ids = tl.where(offset < swa_len, slot_ids, -1)
        tl.store(
            swa_indices_ptr + pid * swa_indices_stride + offset,
            slot_ids,
            mask=offset < index_width,
        )


class ComputeSWAIndicesAndLensKernel(
    VllmTritonJitKernel["ComputeSWAIndicesAndLensKernel.CompileKey"]
):
    @dataclass(frozen=True, slots=True)
    class CompileKey:
        window_size: int
        index_width: int
        has_image: int
        block_size: int
        triton_block_size: int

    kernel = staticmethod(_compute_swa_indices_and_lens_kernel)

    def dispatch(
        self,
        **compile_key_fields: int,
    ) -> CompileKey:
        return self.CompileKey(
            **compile_key_fields,
            triton_block_size=1024,
        )

    def get_warmup_keys(
        self,
        *,
        window_size: int,
        block_size: int,
        max_image_tokens: int = 0,
    ) -> list[CompileKey]:
        # Decode rows always use the plain causal window. Vision models widen
        # prefill rows by max_image_tokens and additionally need the in-image
        # bidirectional variant for batches that contain image spans.
        width_has_image = [(window_size, 0)]
        if max_image_tokens > 0:
            width_has_image += [
                (window_size + max_image_tokens, 0),
                (window_size + max_image_tokens, 1),
            ]
        return self._trace_dispatch(self.dispatch)(
            zip_inputs(
                *(
                    dict(index_width=index_width, has_image=has_image)
                    for index_width, has_image in width_has_image
                )
            ),
            window_size=window_size,
            block_size=block_size,
        )

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        int32_ptr = TritonWarmupTensor(torch.int32)
        return dict(
            swa_indices=TritonWarmupTensor(torch.int32, shape=(1, 1), strides=(1, 1)),
            swa_lens=int32_ptr,
            window_size=compile_key.window_size,
            index_width=compile_key.index_width,
            left_visible=int32_ptr,
            right_visible=int32_ptr,
            query_start_loc=int32_ptr,
            seq_lens=int32_ptr,
            token_to_req_indices=int32_ptr,
            is_valid_token=TritonWarmupTensor(torch.bool),
            block_table=TritonWarmupTensor(torch.int32, shape=(1, 1), strides=(1, 1)),
            block_size=compile_key.block_size,
            block_stride=compile_key.block_size,
            replay_start=int32_ptr,
            num_tokens=1,
            token_offset=0,
            has_image=bool(compile_key.has_image),
        )

    @kernel_launcher
    def __call__(
        self,
        swa_indices: torch.Tensor,
        swa_lens: torch.Tensor,
        window_size: int,
        index_width: int,
        left_visible: torch.Tensor,
        right_visible: torch.Tensor,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        token_to_req_indices: torch.Tensor,
        is_valid_token: torch.Tensor,
        block_table: torch.Tensor,
        block_size: int,
        block_stride: int,
        replay_start: torch.Tensor,
        *,
        num_tokens: int,
        token_offset: int,
        has_image: bool = False,
    ) -> LaunchSpec:
        return (num_tokens,), dict(
            swa_indices_stride=swa_indices.stride(0),
            block_table_stride=block_table.stride(0),
            HAS_IMAGE=has_image,
            TRITON_BLOCK_SIZE=1024,
        )


class ComputeDSparkNoncausalSWAIndicesKernel(
    VllmTritonJitKernel["ComputeDSparkNoncausalSWAIndicesKernel.CompileKey"]
):
    @dataclass(frozen=True, slots=True)
    class CompileKey:
        window_size: int
        index_width: int
        block_size: int
        triton_block_size: int

    @staticmethod
    @triton.jit(
        do_not_specialize=[
            "swa_indices_stride",
            "block_table_stride",
            "block_stride",
            "token_offset",
        ]
    )
    def kernel(
        swa_indices_ptr,
        swa_indices_stride,
        swa_lens_ptr,
        window_size,
        index_width,
        query_start_loc_ptr,
        seq_lens_ptr,
        token_to_req_indices_ptr,
        is_valid_token_ptr,
        block_table_ptr,
        block_table_stride,
        block_size,
        block_stride,
        token_offset,
        TRITON_BLOCK_SIZE: tl.constexpr,
    ):
        """Non-causal per-token indices for the DSpark draft block.

        Here, we populate the topk indices with the trailing window of context tokens,
        plus all query tokens (including future ones).
        """
        pid = tl.program_id(0)
        token_idx = pid + token_offset
        is_valid = tl.load(is_valid_token_ptr + token_idx)
        if not is_valid:
            tl.store(swa_lens_ptr + pid, 0)
            # Clear the row so a padded token cannot gather through stale indices.
            for i in range(0, index_width, TRITON_BLOCK_SIZE):
                offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
                tl.store(
                    swa_indices_ptr + pid * swa_indices_stride + offset,
                    -1,
                    mask=offset < index_width,
                )
            return

        req_idx = tl.load(token_to_req_indices_ptr + token_idx)

        query_start = tl.load(query_start_loc_ptr + req_idx)
        query_end = tl.load(query_start_loc_ptr + req_idx + 1)
        query_len = query_end - query_start

        seq_len = tl.load(seq_lens_ptr + req_idx)
        prefix_len = seq_len - query_len

        # Block-anchored window (shared by every token in the block) + full block.
        start_pos = tl.maximum(prefix_len - window_size, 0)
        end_pos = seq_len

        swa_len = end_pos - start_pos
        tl.store(swa_lens_ptr + pid, swa_len)

        for i in range(0, index_width, TRITON_BLOCK_SIZE):
            offset = i + tl.arange(0, TRITON_BLOCK_SIZE)

            pos_offset = start_pos + offset
            block_indices = pos_offset // block_size
            block_numbers = tl.load(
                block_table_ptr + req_idx * block_table_stride + block_indices,
                mask=pos_offset < end_pos,
            )
            block_offsets = pos_offset % block_size
            slot_ids = block_numbers * block_stride + block_offsets

            slot_ids = tl.where(offset < swa_len, slot_ids, -1)
            tl.store(
                swa_indices_ptr + pid * swa_indices_stride + offset,
                slot_ids,
                mask=offset < index_width,
            )

    def dispatch(
        self,
        *,
        window_size: int,
        num_speculative_tokens: int,
        block_size: int,
    ) -> CompileKey:
        return self.CompileKey(
            window_size=window_size,
            index_width=get_dspark_swa_index_width(window_size, num_speculative_tokens),
            block_size=block_size,
            triton_block_size=1024,
        )

    def get_warmup_keys(
        self,
        *,
        window_size: int,
        num_speculative_tokens: int,
        block_size: int,
    ) -> list[CompileKey]:
        return self._trace_dispatch(self.dispatch)(
            window_size=window_size,
            num_speculative_tokens=num_speculative_tokens,
            block_size=block_size,
        )

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        int32_ptr = TritonWarmupTensor(torch.int32)
        return dict(
            swa_indices=TritonWarmupTensor(torch.int32, shape=(1, 1), strides=(1, 1)),
            swa_lens=int32_ptr,
            window_size=compile_key.window_size,
            index_width=compile_key.index_width,
            query_start_loc=int32_ptr,
            seq_lens=int32_ptr,
            token_to_req_indices=int32_ptr,
            is_valid_token=TritonWarmupTensor(torch.bool),
            block_table=TritonWarmupTensor(torch.int32, shape=(1, 1), strides=(1, 1)),
            block_size=compile_key.block_size,
            block_stride=compile_key.block_size,
            num_tokens=1,
            token_offset=0,
        )

    @kernel_launcher
    def __call__(
        self,
        swa_indices: torch.Tensor,
        swa_lens: torch.Tensor,
        window_size: int,
        index_width: int,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        token_to_req_indices: torch.Tensor,
        is_valid_token: torch.Tensor,
        block_table: torch.Tensor,
        block_size: int,
        block_stride: int,
        *,
        num_tokens: int,
        token_offset: int,
    ) -> LaunchSpec:
        return (num_tokens,), dict(
            swa_indices_stride=swa_indices.stride(0),
            block_table_stride=block_table.stride(0),
            TRITON_BLOCK_SIZE=1024,
        )


_COMPUTE_PREFILL_METADATA_KERNEL = ComputePrefillMetadataKernel()
_COMPUTE_SWA_INDICES_AND_LENS_KERNEL = ComputeSWAIndicesAndLensKernel()
_COMPUTE_DSPARK_NONCAUSAL_SWA_INDICES_KERNEL = ComputeDSparkNoncausalSWAIndicesKernel()


# ---------------------------------------------------------------------------
# D15-HeavyOpt Target #10-C: Batched 2D Triton SWA Metadata Kernels
# ---------------------------------------------------------------------------

import threading

_SWA_PTR_CACHE: dict[tuple[Any, ...], tuple[torch.Tensor, ...]] = {}
_SHARED_T2R_TLS = threading.local()


def batch_swa_metadata_enabled() -> bool:
    return envs.VLLM_SPARSE_SWA_BATCH_METADATA


_SHARED_T2R_EMPTY = object()
_SHARED_T2R_FROZEN_EMPTY = object()


def enter_shared_token_to_req() -> Any:
    prev = getattr(_SHARED_T2R_TLS, "state", None)
    _SHARED_T2R_TLS.state = _SHARED_T2R_EMPTY
    return prev


def exit_shared_token_to_req(prev: Any) -> None:
    _SHARED_T2R_TLS.state = prev


def has_shared_token_to_req() -> bool:
    state = getattr(_SHARED_T2R_TLS, "state", None)
    return isinstance(state, tuple)


def freeze_shared_token_to_req() -> None:
    """Freeze the active shared token_to_req_indices scope to read-only before
    forking side streams so no side stream can publish a tensor that sibling
    side streams would read without cross-stream synchronization."""
    state = getattr(_SHARED_T2R_TLS, "state", None)
    if state is _SHARED_T2R_EMPTY:
        _SHARED_T2R_TLS.state = _SHARED_T2R_FROZEN_EMPTY
    elif isinstance(state, tuple):
        _mode, qsl_ptr, tensor = state
        _SHARED_T2R_TLS.state = ("ro", qsl_ptr, tensor)


def get_shared_token_to_req(
    qsl_ptr: int | None = None,
    min_tokens: int = 0,
) -> torch.Tensor | None:
    state = getattr(_SHARED_T2R_TLS, "state", None)
    if not isinstance(state, tuple):
        return None
    _mode, cached_qsl_ptr, tensor = state
    if qsl_ptr is not None and cached_qsl_ptr != qsl_ptr:
        return None
    if tensor.shape[0] < min_tokens:
        return None
    return tensor


def set_shared_token_to_req(
    tensor: torch.Tensor | None,
    qsl_ptr: int | None = None,
) -> None:
    # Only publish inside an active, unfrozen `enter_shared_token_to_req`
    # scope (main_stream prefix before side-stream fork) so eager / warmup /
    # draft / side-stream calls never leak or race `token_to_req_indices`.
    state = getattr(_SHARED_T2R_TLS, "state", None)
    if state is None or state is _SHARED_T2R_FROZEN_EMPTY:
        return
    if isinstance(state, tuple) and state[0] == "ro":
        return
    if tensor is None:
        _SHARED_T2R_TLS.state = _SHARED_T2R_EMPTY
    else:
        _SHARED_T2R_TLS.state = ("rw", qsl_ptr, tensor)


@triton.jit(
    do_not_specialize=[
        "num_decode_tokens",
        "window_size",
        "index_width",
        "block_size",
        "block_stride",
    ]
)
def _batched_compute_swa_meta_kernel(
    slot_mapping_ptrs,
    slot_mapping_lens,
    block_table_ptrs,
    block_table_strides,
    replay_start_ptrs,
    is_valid_ptrs,
    swa_indices_ptrs,
    swa_indices_strides,
    swa_lens_ptrs,
    swa_lens_sizes,
    query_start_loc_ptr,
    seq_lens_ptr,
    token_to_req_indices_ptr,
    num_decode_tokens,
    window_size,
    index_width,
    block_size,
    block_stride,
    TRITON_BLOCK_SIZE: tl.constexpr,
):
    """Batched 2D decode SWA metadata kernel across all SWA KV-cache groups.

    Grid: `(num_decode_tokens, num_groups)`.
    Fuses per-group `torch.ge(slot_mapping, 0, out=is_valid_token)`,
    `decode_swa_lens[num_decode_tokens:] = 0`, and
    `_compute_swa_indices_and_lens_kernel` (causal, `HAS_IMAGE=False`,
    `token_offset=0`) into ONE launch. 100.000% bitwise identical.
    """
    pid_tok = tl.program_id(0)
    pid_g = tl.program_id(1)

    slot_ptr = tl.load(slot_mapping_ptrs + pid_g).to(tl.pointer_type(tl.int64))
    is_valid_ptr = tl.load(is_valid_ptrs + pid_g).to(tl.pointer_type(tl.uint8))
    swa_indices_ptr = tl.load(swa_indices_ptrs + pid_g).to(tl.pointer_type(tl.int32))
    swa_indices_stride = tl.load(swa_indices_strides + pid_g)
    swa_lens_ptr = tl.load(swa_lens_ptrs + pid_g).to(tl.pointer_type(tl.int32))

    # CTA pid_tok == 0 zeroes trailing decode_swa_lens[num_decode_tokens:] and
    # populates any trailing is_valid_token[num_decode_tokens:slot_mapping_len].
    if pid_tok == 0:
        lens_size = tl.load(swa_lens_sizes + pid_g)
        for j in range(num_decode_tokens, lens_size, TRITON_BLOCK_SIZE):
            offs = j + tl.arange(0, TRITON_BLOCK_SIZE)
            tl.store(swa_lens_ptr + offs, 0, mask=offs < lens_size)
        slot_len = tl.load(slot_mapping_lens + pid_g)
        for j in range(num_decode_tokens, slot_len, TRITON_BLOCK_SIZE):
            offs = j + tl.arange(0, TRITON_BLOCK_SIZE)
            s_extra = tl.load(slot_ptr + offs, mask=offs < slot_len, other=-1)
            tl.store(
                is_valid_ptr + offs,
                tl.where(s_extra >= 0, 1, 0).to(tl.uint8),
                mask=offs < slot_len,
            )

    slot = tl.load(slot_ptr + pid_tok)
    is_valid = slot >= 0
    tl.store(is_valid_ptr + pid_tok, tl.where(is_valid, 1, 0).to(tl.uint8))

    if not is_valid:
        tl.store(swa_lens_ptr + pid_tok, 0)
        for i in range(0, index_width, TRITON_BLOCK_SIZE):
            offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
            tl.store(
                swa_indices_ptr + pid_tok.to(tl.int64) * swa_indices_stride + offset,
                -1,
                mask=offset < index_width,
            )
        return

    req_idx = tl.load(token_to_req_indices_ptr + pid_tok)
    query_start = tl.load(query_start_loc_ptr + req_idx)
    query_end = tl.load(query_start_loc_ptr + req_idx + 1)
    query_len = query_end - query_start
    seq_len = tl.load(seq_lens_ptr + req_idx)
    prefix_len = seq_len - query_len
    pos = prefix_len + pid_tok - query_start

    replay_ptr = tl.load(replay_start_ptrs + pid_g).to(tl.pointer_type(tl.int32))
    start_pos = tl.maximum(pos - (window_size - 1), 0)
    start_pos = tl.maximum(start_pos, tl.load(replay_ptr + req_idx))
    end_pos = pos + 1

    swa_len = end_pos - start_pos
    tl.store(swa_lens_ptr + pid_tok, swa_len)

    block_table_ptr = tl.load(block_table_ptrs + pid_g).to(tl.pointer_type(tl.int32))
    block_table_stride = tl.load(block_table_strides + pid_g)
    bt_row_ptr = block_table_ptr + req_idx.to(tl.int64) * block_table_stride
    out_row_ptr = swa_indices_ptr + pid_tok.to(tl.int64) * swa_indices_stride

    for i in range(0, index_width, TRITON_BLOCK_SIZE):
        offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
        pos_offset = start_pos + offset
        block_indices = pos_offset // block_size
        block_numbers = tl.load(bt_row_ptr + block_indices, mask=pos_offset < end_pos)
        block_offsets = pos_offset % block_size
        slot_ids = block_numbers * block_stride + block_offsets
        slot_ids = tl.where(offset < swa_len, slot_ids, -1)
        tl.store(out_row_ptr + offset, slot_ids, mask=offset < index_width)


@triton.jit(
    do_not_specialize=[
        "window_size",
        "index_width",
        "block_size",
        "block_stride",
    ]
)
def _batched_compute_dspark_noncausal_swa_meta_kernel(
    slot_mapping_ptrs,
    block_table_ptrs,
    block_table_strides,
    is_valid_ptrs,
    swa_indices_ptrs,
    swa_indices_strides,
    swa_lens_ptrs,
    topk_lens_ptrs,
    out_seq_lens_ptrs,
    query_start_loc_ptr,
    seq_lens_ptr,
    token_to_req_indices_ptr,
    window_size,
    index_width,
    block_size,
    block_stride,
    HAS_FLASHINFER_LENS: tl.constexpr,
    TRITON_BLOCK_SIZE: tl.constexpr,
):
    """Batched 2D non-causal DSpark draft SWA metadata update across all draft
    SWA layers (`update_draft_decode_metadata`)."""
    pid_tok = tl.program_id(0)
    pid_g = tl.program_id(1)

    slot_ptr = tl.load(slot_mapping_ptrs + pid_g).to(tl.pointer_type(tl.int64))
    is_valid_ptr = tl.load(is_valid_ptrs + pid_g).to(tl.pointer_type(tl.uint8))
    swa_indices_ptr = tl.load(swa_indices_ptrs + pid_g).to(tl.pointer_type(tl.int32))
    swa_indices_stride = tl.load(swa_indices_strides + pid_g)
    swa_lens_ptr = tl.load(swa_lens_ptrs + pid_g).to(tl.pointer_type(tl.int32))

    slot = tl.load(slot_ptr + pid_tok)
    is_valid = slot >= 0
    tl.store(is_valid_ptr + pid_tok, tl.where(is_valid, 1, 0).to(tl.uint8))
    req_idx = tl.load(token_to_req_indices_ptr + pid_tok)
    seq_len = tl.load(seq_lens_ptr + req_idx)

    if not is_valid:
        tl.store(swa_lens_ptr + pid_tok, 0)
        if HAS_FLASHINFER_LENS:
            topk_ptr = tl.load(topk_lens_ptrs + pid_g).to(tl.pointer_type(tl.int32))
            oseq_ptr = tl.load(out_seq_lens_ptrs + pid_g).to(tl.pointer_type(tl.int32))
            tl.store(topk_ptr + pid_tok, window_size)
            tl.store(oseq_ptr + pid_tok, seq_len)
        for i in range(0, index_width, TRITON_BLOCK_SIZE):
            offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
            tl.store(
                swa_indices_ptr + pid_tok.to(tl.int64) * swa_indices_stride + offset,
                -1,
                mask=offset < index_width,
            )
        return

    query_start = tl.load(query_start_loc_ptr + req_idx)
    query_end = tl.load(query_start_loc_ptr + req_idx + 1)
    query_len = query_end - query_start
    prefix_len = seq_len - query_len
    start_pos = tl.maximum(prefix_len - window_size, 0)
    end_pos = seq_len
    swa_len = end_pos - start_pos
    tl.store(swa_lens_ptr + pid_tok, swa_len)
    if HAS_FLASHINFER_LENS:
        topk_ptr = tl.load(topk_lens_ptrs + pid_g).to(tl.pointer_type(tl.int32))
        oseq_ptr = tl.load(out_seq_lens_ptrs + pid_g).to(tl.pointer_type(tl.int32))
        tl.store(topk_ptr + pid_tok, tl.maximum(swa_len, window_size))
        tl.store(oseq_ptr + pid_tok, seq_len)

    block_table_ptr = tl.load(block_table_ptrs + pid_g).to(tl.pointer_type(tl.int32))
    block_table_stride = tl.load(block_table_strides + pid_g)
    bt_row_ptr = block_table_ptr + req_idx.to(tl.int64) * block_table_stride
    out_row_ptr = swa_indices_ptr + pid_tok.to(tl.int64) * swa_indices_stride

    for i in range(0, index_width, TRITON_BLOCK_SIZE):
        offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
        pos_offset = start_pos + offset
        block_indices = pos_offset // block_size
        block_numbers = tl.load(bt_row_ptr + block_indices, mask=pos_offset < end_pos)
        block_offsets = pos_offset % block_size
        slot_ids = block_numbers * block_stride + block_offsets
        slot_ids = tl.where(offset < swa_len, slot_ids, -1)
        tl.store(out_row_ptr + offset, slot_ids, mask=offset < index_width)


_SWA_I64_UPLOAD_POOLS: dict[int | None, Any] = {}


def _get_cached_i64_tables(
    device: torch.device,
    key: tuple[Any, ...],
    rows: list[list[int]],
) -> tuple[torch.Tensor, ...] | None:
    cached = _SWA_PTR_CACHE.get(key)
    if cached is not None:
        return cached
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        # Never allocate / HtoD-copy inside CUDA graph capture; warmup ran first.
        return None
    if rows and device.type == "cuda":
        # Pack all pointer/stride rows into ONE pinned async H2D transfer
        # instead of 10 sequential pageable `torch.tensor(..., device=device)`
        # calls that drain the CUDA stream on every cache miss.
        from vllm.v1.worker.gpu.buffer_utils import PinnedH2DBufferPool

        packed = np.asarray(rows, dtype=np.int64)
        pool = _SWA_I64_UPLOAD_POOLS.get(device.index)
        if pool is None:
            pool = PinnedH2DBufferPool(max(256, int(packed.size)), dtype=torch.int64)
            _SWA_I64_UPLOAD_POOLS[device.index] = pool
        tables = tuple(pool.copy_to_device(packed, device=device).unbind(0))
    else:
        tables = tuple(torch.tensor(r, dtype=torch.int64, device=device) for r in rows)
    if len(_SWA_PTR_CACHE) > 2048:
        _SWA_PTR_CACHE.clear()
    _SWA_PTR_CACHE[key] = tables
    return tables


def batch_build_decode_swa_metadata(
    entries: list[
        tuple[
            DeepseekSparseSWAMetadataBuilder,
            CommonAttentionMetadata,
            torch.Tensor | None,
        ]
    ],
) -> list[DeepseekSparseSWAMetadata] | None:
    """Batch-build causal decode `DeepseekSparseSWAMetadata` for `len(entries) >= 2`
    compatible SWA builders in ONE `_batched_compute_swa_meta_kernel` launch."""
    if len(entries) < 2:
        return None
    first_b, first_common, _ = entries[0]
    if (
        not first_common.seq_lens.is_cuda
        or not isinstance(first_common.causal, bool)
        or not first_common.causal
    ):
        return None
    (num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens) = (
        split_decodes_and_prefills(
            first_common,
            decode_threshold=first_b.decode_threshold,
            treat_short_extends_as_decodes=first_b.treat_short_extends_as_decodes,
        )
    )
    if num_prefills > 0 or num_prefill_tokens > 0 or num_decode_tokens <= 0:
        return None

    window_size = first_b.window_size
    block_size = first_b.block_size
    index_block_stride = first_b.index_block_stride
    index_width = int(first_b.decode_swa_indices.shape[-1])
    qsl = first_common.query_start_loc
    seq_lens = first_common.seq_lens
    qsl_ptr = qsl.data_ptr()
    seq_ptr = seq_lens.data_ptr()

    slot_ptrs: list[int] = []
    slot_lens: list[int] = []
    bt_ptrs: list[int] = []
    bt_strides: list[int] = []
    rep_ptrs: list[int] = []
    valid_ptrs: list[int] = []
    idx_ptrs: list[int] = []
    idx_strides: list[int] = []
    lens_ptrs: list[int] = []
    lens_sizes: list[int] = []
    resolved_replays: list[torch.Tensor] = []

    for builder, common, replay_start in entries:
        if (
            not isinstance(builder, DeepseekSparseSWAMetadataBuilder)
            or getattr(builder, "pcp_size", 1) != 1
            or builder.window_size != window_size
            or builder.block_size != block_size
            or builder.index_block_stride != index_block_stride
            or int(builder.decode_swa_indices.shape[-1]) != index_width
            or builder.decode_threshold != first_b.decode_threshold
            or builder.treat_short_extends_as_decodes
            != first_b.treat_short_extends_as_decodes
            or not isinstance(common.causal, bool)
            or not common.causal
            or common.query_start_loc.data_ptr() != qsl_ptr
            or common.seq_lens.data_ptr() != seq_ptr
            or common.slot_mapping.dtype != torch.int64
            or not common.slot_mapping.is_contiguous()
            or common.block_table_tensor.dtype != torch.int32
            or common.block_table_tensor.stride(-1) != 1
            or builder.is_valid_token.dtype != torch.bool
            or not builder.is_valid_token.is_contiguous()
            or builder.decode_swa_indices.dtype != torch.int32
            or builder.decode_swa_indices.stride(-1) != 1
            or builder.decode_swa_lens.dtype != torch.int32
            or not builder.decode_swa_lens.is_contiguous()
        ):
            return None
        rep = builder.no_replay_start if replay_start is None else replay_start
        if rep.dtype != torch.int32 or not rep.is_contiguous():
            return None
        resolved_replays.append(rep)
        slot_ptrs.append(common.slot_mapping.data_ptr())
        slot_lens.append(int(common.slot_mapping.shape[0]))
        bt_ptrs.append(common.block_table_tensor.data_ptr())
        bt_strides.append(int(common.block_table_tensor.stride(0)))
        rep_ptrs.append(rep.data_ptr())
        valid_ptrs.append(builder.is_valid_token.data_ptr())
        idx_ptrs.append(builder.decode_swa_indices.data_ptr())
        idx_strides.append(int(builder.decode_swa_indices.stride(0)))
        lens_ptrs.append(builder.decode_swa_lens.data_ptr())
        lens_sizes.append(int(builder.decode_swa_lens.shape[0]))

    cache_key = (
        "decode_swa",
        first_b.device.index,
        tuple(slot_ptrs),
        tuple(slot_lens),
        tuple(bt_ptrs),
        tuple(bt_strides),
        tuple(rep_ptrs),
        tuple(valid_ptrs),
        tuple(idx_ptrs),
        tuple(idx_strides),
        tuple(lens_ptrs),
        tuple(lens_sizes),
    )
    tables = _get_cached_i64_tables(
        first_b.device,
        cache_key,
        [
            slot_ptrs,
            slot_lens,
            bt_ptrs,
            bt_strides,
            rep_ptrs,
            valid_ptrs,
            idx_ptrs,
            idx_strides,
            lens_ptrs,
            lens_sizes,
        ],
    )
    if tables is None:
        return None

    # Compute token_to_req_indices ONCE into the first builder's persistent buffer
    # (or reuse the already-cached tensor across all builders).
    token_to_req_indices = first_common.token_to_req_indices(
        first_b.token_to_req_indices
    )
    for _, common, _ in entries[1:]:
        common._token_to_req_indices_cache = first_common._token_to_req_indices_cache

    (
        t_slot_ptrs,
        t_slot_lens,
        t_bt_ptrs,
        t_bt_strides,
        t_rep_ptrs,
        t_valid_ptrs,
        t_idx_ptrs,
        t_idx_strides,
        t_lens_ptrs,
        t_lens_sizes,
    ) = tables

    _batched_compute_swa_meta_kernel[(num_decode_tokens, len(entries))](
        t_slot_ptrs,
        t_slot_lens,
        t_bt_ptrs,
        t_bt_strides,
        t_rep_ptrs,
        t_valid_ptrs,
        t_idx_ptrs,
        t_idx_strides,
        t_lens_ptrs,
        t_lens_sizes,
        qsl,
        seq_lens,
        token_to_req_indices,
        num_decode_tokens,
        window_size,
        index_width,
        block_size,
        index_block_stride,
        TRITON_BLOCK_SIZE=1024,
    )

    results: list[DeepseekSparseSWAMetadata] = []
    for (builder, common, _), rep in zip(entries, resolved_replays):
        tile_sched = builder.build_tile_scheduler(num_decode_tokens)
        results.append(
            DeepseekSparseSWAMetadata(
                seq_lens=common.seq_lens,
                query_start_loc=common.query_start_loc,
                query_start_loc_cpu=common.query_start_loc_cpu,
                block_table=common.block_table_tensor,
                slot_mapping=common.slot_mapping,
                is_valid_token=builder.is_valid_token[: common.slot_mapping.shape[0]],
                token_to_req_indices=token_to_req_indices,
                decode_swa_indices=builder.decode_swa_indices[:num_decode_tokens],
                decode_swa_lens=builder.decode_swa_lens[:num_decode_tokens],
                decode_swa_width=window_size,
                prefill_swa_indices=None,
                prefill_swa_lens=None,
                prefill_left_visible=None,
                prefill_right_visible=None,
                replay_start=rep,
                block_size=block_size,
                num_decodes=num_decodes,
                num_prefills=0,
                num_decode_tokens=num_decode_tokens,
                num_prefill_tokens=0,
                max_decode_query_len=min(
                    common.max_query_len, builder.decode_threshold
                ),
                tile_sched_swaonly=tile_sched[_LAYER_TYPE_SWAONLY],
                tile_sched_c4a=tile_sched[_LAYER_TYPE_C4A],
                tile_sched_c128a=tile_sched[_LAYER_TYPE_C128A],
                tile_sched_c1a=tile_sched[_LAYER_TYPE_C1A],
                tile_sched_c2a=tile_sched[_LAYER_TYPE_C2A],
            )
        )
    return results


def batch_update_draft_decode_swa_metadata(
    entries: list[tuple[DeepseekSparseSWAMetadataBuilder, DeepseekSparseSWAMetadata]],
) -> bool:
    """Batch-update DSpark non-causal draft SWA metadata across multiple draft
    layers in 1 `_token_request_mapping_kernel` + 1 2D Triton kernel."""
    if len(entries) < 2:
        return False
    first_b, first_md = entries[0]
    num_tokens = first_md.num_decode_tokens
    if num_tokens <= 0:
        return True
    if (
        first_md.query_start_loc is None
        or first_md.seq_lens is None
        or first_md.token_to_req_indices is None
        or first_md.is_valid_token is None
        or first_md.decode_swa_indices is None
        or first_md.decode_swa_lens is None
        or not first_md.query_start_loc.is_cuda
    ):
        return False
    noncausal0 = first_b.decode_swa_indices_noncausal
    if (
        noncausal0 is None
        or first_md.decode_swa_indices.data_ptr() != noncausal0.data_ptr()
    ):
        return False

    qsl = first_md.query_start_loc
    seq_lens = first_md.seq_lens
    window_size = first_b.window_size
    index_width = first_b.noncausal_index_width
    block_size = first_b.block_size
    block_stride = first_b.index_block_stride
    has_fi_lens = first_md.flashinfer_decode_topk_lens is not None

    slot_ptrs: list[int] = []
    bt_ptrs: list[int] = []
    bt_strides: list[int] = []
    valid_ptrs: list[int] = []
    idx_ptrs: list[int] = []
    idx_strides: list[int] = []
    lens_ptrs: list[int] = []
    topk_ptrs: list[int] = []
    oseq_ptrs: list[int] = []

    for b, md in entries:
        nc = b.decode_swa_indices_noncausal
        if (
            nc is None
            or md.num_decode_tokens != num_tokens
            or md.query_start_loc is None
            or md.seq_lens is None
            or md.token_to_req_indices is None
            or md.is_valid_token is None
            or md.decode_swa_indices is None
            or md.decode_swa_lens is None
            or md.decode_swa_indices.data_ptr() != nc.data_ptr()
            or md.query_start_loc.data_ptr() != qsl.data_ptr()
            or md.seq_lens.data_ptr() != seq_lens.data_ptr()
            or b.window_size != window_size
            or b.noncausal_index_width != index_width
            or b.block_size != block_size
            or b.index_block_stride != block_stride
            or (md.flashinfer_decode_topk_lens is not None) != has_fi_lens
            or md.slot_mapping.shape[0] != num_tokens
            or md.slot_mapping.dtype != torch.int64
            or not md.slot_mapping.is_contiguous()
            or md.block_table.dtype != torch.int32
            or md.block_table.stride(-1) != 1
            or md.is_valid_token.dtype != torch.bool
            or not md.is_valid_token.is_contiguous()
            or md.decode_swa_indices.dtype != torch.int32
            or md.decode_swa_indices.stride(-1) != 1
            or md.decode_swa_lens.dtype != torch.int32
            or not md.decode_swa_lens.is_contiguous()
        ):
            return False
        slot_ptrs.append(md.slot_mapping.data_ptr())
        bt_ptrs.append(md.block_table.data_ptr())
        bt_strides.append(int(md.block_table.stride(0)))
        valid_ptrs.append(md.is_valid_token.data_ptr())
        idx_ptrs.append(md.decode_swa_indices.data_ptr())
        idx_strides.append(int(md.decode_swa_indices.stride(0)))
        lens_ptrs.append(md.decode_swa_lens.data_ptr())
        if has_fi_lens:
            tk = getattr(b, "_decode_topk_lens", None)
            sq = getattr(b, "_decode_seq_lens", None)
            if (
                tk is None
                or sq is None
                or not tk.is_contiguous()
                or not sq.is_contiguous()
                or md.flashinfer_decode_topk_lens is None
                or md.flashinfer_decode_seq_lens is None
                or md.flashinfer_decode_topk_lens.data_ptr() != tk.data_ptr()
                or md.flashinfer_decode_seq_lens.data_ptr() != sq.data_ptr()
            ):
                return False
            topk_ptrs.append(tk.data_ptr())
            oseq_ptrs.append(sq.data_ptr())
        else:
            topk_ptrs.append(0)
            oseq_ptrs.append(0)

    cache_key = (
        "draft_noncausal_swa",
        first_b.device.index,
        has_fi_lens,
        tuple(slot_ptrs),
        tuple(bt_ptrs),
        tuple(bt_strides),
        tuple(valid_ptrs),
        tuple(idx_ptrs),
        tuple(idx_strides),
        tuple(lens_ptrs),
        tuple(topk_ptrs),
        tuple(oseq_ptrs),
    )
    tables = _get_cached_i64_tables(
        first_b.device,
        cache_key,
        [
            slot_ptrs,
            bt_ptrs,
            bt_strides,
            valid_ptrs,
            idx_ptrs,
            idx_strides,
            lens_ptrs,
            topk_ptrs,
            oseq_ptrs,
        ],
    )
    if tables is None:
        return False

    # Recompute shared token_to_req_indices into every distinct persistent
    # buffer referenced by the captured draft metadata (1 launch in the normal
    # shared-buffer case; zero stale captured pointers if any draft group holds
    # a separate buffer).
    t2r = first_md.token_to_req_indices
    assert t2r is not None
    compute_token_to_req_indices(qsl, t2r, num_tokens, num_tokens)
    seen_t2r_ptrs = {t2r.data_ptr()}
    for _, md in entries[1:]:
        md_t2r = md.token_to_req_indices
        assert md_t2r is not None
        ptr = md_t2r.data_ptr()
        if ptr not in seen_t2r_ptrs:
            compute_token_to_req_indices(qsl, md_t2r, num_tokens, num_tokens)
            seen_t2r_ptrs.add(ptr)
    (
        t_slot_ptrs,
        t_bt_ptrs,
        t_bt_strides,
        t_valid_ptrs,
        t_idx_ptrs,
        t_idx_strides,
        t_lens_ptrs,
        t_topk_ptrs,
        t_oseq_ptrs,
    ) = tables

    _batched_compute_dspark_noncausal_swa_meta_kernel[(num_tokens, len(entries))](
        t_slot_ptrs,
        t_bt_ptrs,
        t_bt_strides,
        t_valid_ptrs,
        t_idx_ptrs,
        t_idx_strides,
        t_lens_ptrs,
        t_topk_ptrs,
        t_oseq_ptrs,
        qsl,
        seq_lens,
        t2r,
        window_size,
        index_width,
        block_size,
        block_stride,
        HAS_FLASHINFER_LENS=has_fi_lens,
        TRITON_BLOCK_SIZE=1024,
    )

    for b, md in entries:
        if has_fi_lens:
            tk = getattr(b, "_decode_topk_lens", None)
            sq = getattr(b, "_decode_seq_lens", None)
            assert tk is not None and sq is not None
            md.flashinfer_decode_topk_lens = tk[:num_tokens]
            md.flashinfer_decode_seq_lens = sq[:num_tokens]
        tile_sched = b.build_tile_scheduler(num_tokens)
        md.tile_sched_swaonly = tile_sched[_LAYER_TYPE_SWAONLY]
        md.tile_sched_c4a = tile_sched[_LAYER_TYPE_C4A]
        md.tile_sched_c128a = tile_sched[_LAYER_TYPE_C128A]
        md.tile_sched_c1a = tile_sched[_LAYER_TYPE_C1A]
        md.tile_sched_c2a = tile_sched[_LAYER_TYPE_C2A]
        md.flashinfer_sparse_index_cache.clear()
    return True
