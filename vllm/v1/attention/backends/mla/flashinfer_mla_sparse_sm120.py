# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 implementation variant for `FLASHINFER_MLA_SPARSE_SM120`."""

import functools
from collections.abc import Hashable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, cast

import torch

import vllm.envs as envs
from vllm.config import CUDAGraphMode, get_current_vllm_config
from vllm.distributed import get_dcp_group
from vllm.distributed.device_communicators.pcie_transport import (
    TransportContext,
    _is_dma_aligned_bytes,
)
from vllm.distributed.kv_transfer import (
    get_kv_transfer_group,
    has_kv_transfer_group,
    is_v1_kv_transfer_group,
)
from vllm.forward_context import (
    get_forward_context,
    in_cudagraph_capture_or_warmup,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    DCP_GATHER_PAGE_ROWS,
    DCPPrefillGather,
    SparseMLACommonImpl,
    dcp_prefill_gather_shard_rows,
)
from vllm.v1.attention.backend import AttentionLayer, AttentionType
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
    SM120_PACKED_KV_FORMATS,
    FlashInferMLASparseMetadata,
    FlashInferMLASparseSM120Backend,
    _finish_dcp_partials,
    _get_workspace_buffer,
)
from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup
from vllm.v1.attention.backends.mla.sparse_utils import (
    flat_kv_row_view,
    sm120_decode_row_chunks,
    triton_convert_req_index_to_global_index,
)
from vllm.v1.attention.ops.packed_mla_cache import (
    latent_rotation,
    write_mxfp6_mla_cache,
    write_nvfp4_mla_cache,
)
from vllm.v1.worker.ubatching import (
    dbo_comm_handoff,
    dbo_current_ubatch_id,
    dbo_enabled,
    dbo_token_rows,
)

if TYPE_CHECKING:
    from vllm.model_executor.models.deepseek_v2 import Indexer


logger = init_logger(__name__)

_DEFAULT_SM120_FP8_PREFILL_HEADS: tuple[int, ...] = (8, 16, 32, 64, 128)
_ACTIVE_PENDING_MLA_KV_GATHER: "_PendingDcpKvGather | None" = None


@dataclass(slots=True)
class _PendingDcpKvGather:
    """Eager SM120 PcieDmaRing MLA KV all_gather_into overlapped with SM work."""

    impl: "FlashInferMLASparseSM120Impl"
    gather: DCPPrefillGather
    shard: torch.Tensor
    gathered: torch.Tensor
    ring: Any
    router: Any
    ev_start: torch.cuda.Event
    ev_done: torch.cuda.Event
    started: bool = False
    joined: bool = False
    ok: bool = False

    def start(self) -> None:
        if self.started:
            return
        self.ev_start.record(torch.cuda.current_stream(self.shard.device))
        rs = self.ring.stream
        rs.wait_event(self.ev_start)
        with torch.cuda.stream(rs):
            res = self.router._dma_gather_unchecked(self.shard, self.gathered)
            self.shard.record_stream(rs)
            self.gathered.record_stream(rs)
            self.ev_done.record(rs)
        self.started, self.ok = True, res is not None

    def join(self) -> None:
        if self.started and not self.joined:
            ms = torch.cuda.current_stream(self.gathered.device)
            ms.wait_event(self.ev_done)
            self.gathered.record_stream(ms)
            self.joined = True

    def finish(self, dcp_group: Any) -> None:
        self.join()
        if not self.started or not self.ok:
            dbo_comm_handoff(dcp_group.all_gather_into, self.gathered, self.shard)
            self.started = self.joined = self.ok = True

    def cleanup(self) -> None:
        self.join()
        if getattr(self.impl, "_pending_dcp_gather", None) is self:
            self.impl._pending_dcp_gather = None


def get_active_pending_mla_kv_gather() -> _PendingDcpKvGather | None:
    return _ACTIVE_PENDING_MLA_KV_GATHER


@contextmanager
def sm120_mla_kv_gather_scope(
    pending: _PendingDcpKvGather | None,
) -> Iterator[None]:
    global _ACTIVE_PENDING_MLA_KV_GATHER
    prev, _ACTIVE_PENDING_MLA_KV_GATHER = _ACTIVE_PENDING_MLA_KV_GATHER, pending
    try:
        yield
    finally:
        _ACTIVE_PENDING_MLA_KV_GATHER = prev


@functools.cache
def _sm120_fp8_prefill_supports_heads(
    d_qk: int,
    kv_scale_format: str,
    num_heads: int,
    topk: int,
    page_block_size: int,
) -> bool:
    """Query the loaded FlashInfer SM120 sparse-MLA module for native FP8
    prefill support at `num_heads` (e.g. `12` or `96` with JIT).

    Queries the compiled C++ planner (`_policy.prefill_variant`) rather than
    the decode-only static envelope so prebuilt AOT `.so` builds without
    non-power-of-two heads safely fall back to head padding while JIT/upgraded
    `.so` builds bypass `F.pad` and output `.contiguous()` copy automatically.
    """
    if num_heads in _DEFAULT_SM120_FP8_PREFILL_HEADS:
        return True
    try:
        from flashinfer.mla._sparse_mla_sm120 import _execution, _policy

        model_type = _execution.resolve_model_type(d_qk, kv_scale_format)
        variant = _policy.prefill_variant(
            model_type,
            num_heads,
            topk,
            page_block_size,
            False,
            getattr(_policy, "_PREFILL_IMPL_AUTO", 0),
        )
        supported = variant is not None
        logger.info_once(
            "SM120 FP8 sparse MLA prefill native head probe: "
            "d_qk=%d kv_scale_format=%s num_heads=%d topk=%d page=%d -> variant=%s",
            d_qk,
            kv_scale_format,
            num_heads,
            topk,
            page_block_size,
            variant,
        )
        return supported
    except Exception as exc:
        logger.warning_once(
            "SM120 FP8 sparse MLA prefill native head probe failed "
            "(d_qk=%d kv_scale_format=%s num_heads=%d topk=%d page=%d): %r",
            d_qk,
            kv_scale_format,
            num_heads,
            topk,
            page_block_size,
            exc,
        )
        return False


class _DCPGatherWorkspace:
    """Per-microbatch (shard, gathered) row buffers shared by every layer.

    Allocated with the model so KV cache profiling accounts for them, and grown
    in place per microbatch slot if a later interleave update increases the
    required shard row count.
    """

    _exclude_from_weight_snapshot = True

    def __init__(
        self,
        shard_rows: int,
        world_size: int,
        row_bytes: int,
        slots: int,
        device: int | torch.device,
    ) -> None:
        self.world_size = world_size
        self.row_bytes = row_bytes
        self.device = device
        self.slots: list[tuple[torch.Tensor, torch.Tensor]] = [
            self._alloc(shard_rows) for _ in range(slots)
        ]

    def _alloc(self, shard_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.empty(
                (shard_rows, self.row_bytes), dtype=torch.uint8, device=self.device
            ),
            torch.empty(
                (self.world_size * shard_rows, self.row_bytes),
                dtype=torch.uint8,
                device=self.device,
            ),
        )

    def __len__(self) -> int:
        return len(self.slots)

    def __getitem__(self, slot: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.slots[slot]

    def ensure_capacity(self, shard_rows: int) -> None:
        """Ensure every microbatch slot holds at least `shard_rows` rows."""
        for slot, (shard, _) in enumerate(self.slots):
            if shard_rows > shard.shape[0]:
                self.slots[slot] = self._alloc(shard_rows)

    def get_slot(self, slot: int, shard_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(shard, gathered)` views for `slot`, growing that slot when
        `shard_rows` exceeds its allocated rows."""
        shard, gathered = self.slots[slot]
        if shard_rows > shard.shape[0]:
            shard, gathered = self._alloc(shard_rows)
            self.slots[slot] = (shard, gathered)
        return (
            shard[:shard_rows],
            gathered[: self.world_size * shard_rows],
        )


_DCP_GATHER_WORKSPACES: dict[
    tuple[int, int, int, int | torch.device], _DCPGatherWorkspace
] = {}


def _dcp_gather_workspace(
    shard_rows: int,
    world_size: int,
    row_bytes: int,
    slots: int,
    device: int | torch.device,
) -> _DCPGatherWorkspace:
    """Return the shared per-microbatch gather workspace with capacity for at
    least `shard_rows` rows per rank."""
    key = (world_size, row_bytes, slots, device)
    workspace = _DCP_GATHER_WORKSPACES.get(key)
    if workspace is None:
        workspace = _DCPGatherWorkspace(
            shard_rows, world_size, row_bytes, slots, device
        )
        _DCP_GATHER_WORKSPACES[key] = workspace
    else:
        workspace.ensure_capacity(shard_rows)
    return workspace


# FlashInfer's packed-row decode kernels serve calls of at most this many rows;
# larger calls take its single-group prefill kernel.
_PACKED_DECODE_ROWS = 64


@functools.cache
def _packed_kv_wrapper(device: int):
    from flashinfer.mla._sparse_mla_glm_nvfp4_sm120 import (
        SparseMLAGlmNvfp4Sm120Wrapper,
    )

    return SparseMLAGlmNvfp4Sm120Wrapper(device=device)


@functools.cache
def _packed_kv_global_scale(device: int) -> torch.Tensor:
    """The per-layer FP32 global scale of packed rows; the writers use 1."""
    return torch.ones(1, dtype=torch.float32, device=device)


@functools.cache
def _packed_decode_scratch(
    numel: int, slots: int, device: int
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    """FP32 split outputs and LSEs of the packed-row decode route, one pair per DBO
    microbatch, shared by every layer and sized for the largest decode call."""
    return tuple(
        (
            torch.empty(numel * 512, dtype=torch.float32, device=device),
            torch.empty(numel, dtype=torch.float32, device=device),
        )
        for _ in range(slots)
    )


def _packed_decode_scratch_numel(
    num_heads_candidates: tuple[int, ...],
    topk: int,
    sm_count: int,
    automatic_decode_cpb,
    max_cluster_splits: int = 0,
) -> int:
    """Worst-case `rows * heads * splits` requiring external FP32 merge scratch.

    When FlashInfer provides in-kernel `Merge::Direct` / SM120 cluster DSMEM
    merge (`_MAX_CLUSTER_SPLITS`, e.g. 8), launches with `splits <= max_cluster_splits`
    need no scratch buffer; returning 0 skips scratch allocation completely.
    """
    numel = 0
    for heads in dict.fromkeys(num_heads_candidates):
        tile = 32 if heads == 8 else 64
        chunks = -(-topk // tile)
        for t in range(1, _PACKED_DECODE_ROWS + 1):
            cpb = automatic_decode_cpb(t, heads, chunks, sm_count)
            splits = -(-chunks // cpb)
            if splits > max_cluster_splits:
                numel = max(numel, t * heads * splits)
    return numel


def _kv_scale_format_for_model(model_type: str | None) -> str:
    if model_type is not None and model_type.startswith("glm"):
        return "arbitrary_fp32"
    return "pow2_fp32"


class FlashInferMLASparseSM120Impl(SparseMLACommonImpl[FlashInferMLASparseMetadata]):
    """SM120 FlashInfer sparse-MLA implementation."""

    is_sparse = True
    # Opt in only when the model's sparse indices enforce the window.
    supports_indexed_sliding_window = False
    # ShardQ prefill steps attend this rank's token slice with every TP rank's
    # heads; the SM120 kernel takes the head count from the query.
    supports_shardq: ClassVar[bool] = True
    can_return_lse_for_decode = True
    supports_dcp = True
    # Pure-prefill and mixed DCP steps attend the all-gathered prefill context
    # (`forward_mqa_dcp_gathered`).
    supports_dcp_prefill_gather: ClassVar[bool] = True
    supports_dcp_mixed_prefill_gather: ClassVar[bool] = True
    # FlashInfer SM120 sparse MLA returns base-2 softmax LSE.
    lse_base_on_e = False
    # The kernel reads explicit top-k rows; the DCP index conversion maps them
    # through any KV interleave, as for FLASHMLA_SPARSE (#56722).
    supports_mtp_with_cp_non_trivial_interleave_size = True

    def latent_rotation(self, device: torch.device) -> torch.Tensor | None:
        if self.kv_cache_dtype not in SM120_PACKED_KV_FORMATS:
            return None
        return latent_rotation(self.kv_lora_rank, device)

    def get_ds_mla_row_bytes(self, kv_cache_dtype: str) -> int:
        row_bytes = FlashInferMLASparseSM120Backend.get_ds_mla_row_bytes(
            kv_cache_dtype, self.kv_lora_rank, self.qk_rope_head_dim
        )
        if row_bytes is not None:
            return row_bytes
        return super().get_ds_mla_row_bytes(kv_cache_dtype)

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None,
        attn_type: str,
        kv_sharing_target_layer_name: str | None,
        indexer: "Indexer | None" = None,
        **mla_args,
    ) -> None:
        if any(
            [
                alibi_slopes,
                sliding_window and not self.supports_indexed_sliding_window,
                logits_soft_cap,
            ]
        ):
            raise NotImplementedError(
                "FLASHINFER_MLA_SPARSE_SM120 does not support alibi_slopes / "
                "sliding_window / logits_soft_cap"
            )
        if attn_type != AttentionType.DECODER:
            raise NotImplementedError(
                "FLASHINFER_MLA_SPARSE_SM120 only supports decoder self-attention"
            )

        if (
            kv_cache_dtype != "fp8_ds_mla"
            and kv_cache_dtype not in SM120_PACKED_KV_FORMATS
        ):
            raise NotImplementedError(
                "FLASHINFER_MLA_SPARSE_SM120 requires a packed fp8_ds_mla, "
                "nvfp4_ds_mla or mxfp6_ds_mla KV cache; got "
                f"kv_cache_dtype={kv_cache_dtype!r}."
            )

        topk_indices_buffer = mla_args.pop("topk_indices_buffer", None)
        super().__init__(
            num_heads,
            head_size,
            scale,
            num_kv_heads,
            alibi_slopes,
            sliding_window,
            kv_cache_dtype,
            logits_soft_cap,
            attn_type,
            kv_sharing_target_layer_name,
            indexer=indexer,
            topk_indices_buffer=topk_indices_buffer,
            **mla_args,
        )
        self.supports_dense_mha_prefill = self.qk_rope_head_dim > 0
        vllm_config = get_current_vllm_config()
        # CUDA graph capture runs outside the config context: keep what it reads.
        self._static_forward_context = (
            vllm_config.compilation_config.static_forward_context
        )
        self._model_dtype = (
            vllm_config.model_config.dtype if vllm_config.model_config else None
        )
        model_type = None
        if vllm_config.model_config is not None:
            model_type = getattr(
                vllm_config.model_config.hf_text_config, "model_type", None
            )
        self.kv_scale_format = _kv_scale_format_for_model(model_type)
        packed_rope_dims = {"nvfp4_ds_mla": (0, 64), "mxfp6_ds_mla": (0,)}
        if kv_cache_dtype in packed_rope_dims and not (
            self.kv_lora_rank == 512
            and self.qk_rope_head_dim in packed_rope_dims[kv_cache_dtype]
        ):
            raise NotImplementedError(
                f"FLASHINFER_MLA_SPARSE_SM120 stores {kv_cache_dtype} rows for a "
                "512-wide latent with RoPE dims "
                f"{packed_rope_dims[kv_cache_dtype]}."
            )

        from vllm.utils.flashinfer import has_flashinfer_sparse_mla_sm120

        if not has_flashinfer_sparse_mla_sm120():
            raise RuntimeError(
                "FLASHINFER_MLA_SPARSE_SM120 requires FlashInfer's "
                "sparse MLA decode API."
            )
        assert self.topk_indices_buffer is not None

        self.supports_quant_query_input = False
        # The HiSparse path reads its top-k from row 0, not from a ShardQ
        # step's token-sharded rows.
        if vllm_config.attention_config.hisparse_config is not None:
            self.use_shardq = False
            # HiSparse forward_mqa returns lse=None, incompatible with mixed DCP
            # decode combine + prefill gather.
            self.supports_dcp_mixed_prefill_gather = False
        parallel_config = vllm_config.parallel_config
        self.dcp_gather_workspace: _DCPGatherWorkspace | None = None
        self._pending_dcp_gather: _PendingDcpKvGather | None = None
        self._dcp_overlap_events: tuple[torch.cuda.Event, torch.cuda.Event] | None = (
            None
        )
        if (
            self.dcp_world_size > 1
            and parallel_config.prefill_context_parallel_size == 1
        ):
            self.dcp_gather_workspace = _dcp_gather_workspace(
                dcp_prefill_gather_shard_rows(vllm_config),
                self.dcp_world_size,
                self.get_ds_mla_row_bytes(kv_cache_dtype),
                2 if parallel_config.use_ubatching else 1,
                torch.accelerator.current_device_index(),
            )
        self.packed_decode_scratch: tuple[tuple[torch.Tensor, torch.Tensor], ...] = ()
        self._packed_decode_heads = (
            self.num_heads,
            self.num_heads * self.dcp_world_size,
        )
        if kv_cache_dtype in SM120_PACKED_KV_FORMATS:
            from flashinfer.mla import _sparse_mla_glm_nvfp4_sm120 as glm_nvfp4_mod

            device = torch.accelerator.current_device_index()
            sm_count = torch.cuda.get_device_properties(device).multi_processor_count
            max_cluster_splits = int(getattr(glm_nvfp4_mod, "_MAX_CLUSTER_SPLITS", 0))
            numel = _packed_decode_scratch_numel(
                self._packed_decode_heads,
                self.topk_indices_buffer.shape[1],
                sm_count,
                glm_nvfp4_mod._automatic_decode_cpb,
                max_cluster_splits=max_cluster_splits,
            )
            if numel > 0:
                self.packed_decode_scratch = _packed_decode_scratch(
                    numel, 2 if parallel_config.use_ubatching else 1, device
                )

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: FlashInferMLASparseMetadata,
        layer: AttentionLayer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not isinstance(self.index_group, HiSparseMLAIndexGroup):
            return super().forward_mqa(q, kv_c_and_k_pe_cache, attn_metadata, layer)

        if isinstance(q, tuple):
            q = torch.cat(q, dim=-1)

        num_actual_toks = q.shape[0]

        assert self.topk_indices_buffer is not None
        topk_indices = dbo_token_rows(self.topk_indices_buffer)[:num_actual_toks]
        index_group = self.index_group
        if isinstance(index_group, HiSparseMLAIndexGroup):
            num_decode_tokens = attn_metadata.num_decode_tokens
            physical_kv_cache = index_group.physical_kv_cache(self.index_group_index)
            if (
                num_decode_tokens == num_actual_toks
                or index_group.cache(self.index_group_index).all_context_pages_resident
            ):
                topk_indices_physical = cast(
                    torch.Tensor,
                    index_group.convert_logical_to_physical_topk(
                        self.index_group_index,
                        topk_indices,
                        attn_metadata,
                        block_stride_rows=None,
                        return_valid_counts=False,
                    ),
                )
                return (
                    self._run_mqa_kernel(
                        q,
                        physical_kv_cache,
                        topk_indices_physical,
                        is_decode=(num_decode_tokens == num_actual_toks),
                    ),
                    None,
                )

            outputs = []
            if num_decode_tokens:
                topk_indices_physical = cast(
                    torch.Tensor,
                    index_group.convert_logical_to_physical_topk(
                        self.index_group_index,
                        topk_indices[:num_decode_tokens],
                        attn_metadata,
                        block_stride_rows=None,
                        return_valid_counts=False,
                    ),
                )
                outputs.append(
                    self._run_mqa_kernel(
                        q[:num_decode_tokens],
                        physical_kv_cache,
                        topk_indices_physical,
                    )
                )
            prefill_cache, block_table, req_ids = index_group.stage_prefill_rows(
                self.index_group_index,
                kv_c_and_k_pe_cache,
                attn_metadata,
            )
            topk_indices_physical = cast(
                torch.Tensor,
                triton_convert_req_index_to_global_index(
                    req_ids,
                    block_table,
                    topk_indices[num_decode_tokens:],
                    BLOCK_SIZE=attn_metadata.block_size,
                    NUM_TOPK_TOKENS=topk_indices.shape[1],
                ),
            )
            outputs.append(
                self._run_mqa_kernel(
                    q[num_decode_tokens:],
                    prefill_cache,
                    topk_indices_physical,
                    is_decode=False,
                )
            )
            output = torch.cat(outputs) if len(outputs) > 1 else outputs[0]
            return output, None

    def ensure_dcp_gather_workspace(self, shard_rows: int) -> None:
        if self.dcp_gather_workspace is not None:
            self.dcp_gather_workspace.ensure_capacity(shard_rows)

    def _resolve_overlapped_dcp_kv_gather(self, layer: Any) -> tuple[Any, ...] | None:
        if (
            not envs.VLLM_SM120_DSA_OVERLAP_MLA_KV_GATHER
            or self.dcp_world_size <= 1
            or self.dcp_gather_workspace is None
            or getattr(layer, "use_pcp", False)
            or getattr(layer, "hisparse_cache", None) is not None
            or not getattr(layer, "writes_kv_cache", True)
            or dbo_enabled()
            or envs.VLLM_BATCH_INVARIANT
            or torch.compiler.is_compiling()
            or in_cudagraph_capture_or_warmup()
            or not current_platform.is_cuda()
            or not current_platform.is_device_capability_family(120)
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        fc = get_forward_context()
        if (
            fc.cudagraph_runtime_mode != CUDAGraphMode.NONE
            or not isinstance(fc.attn_metadata, dict)
            or not isinstance(fc.slot_mapping, dict)
        ):
            return None
        meta = fc.attn_metadata.get(layer.layer_name)
        slots = fc.slot_mapping.get(layer.layer_name)
        gather = getattr(meta, "dcp_prefill_gather", None)
        kv_cache = getattr(layer, "kv_cache", None)
        if (
            meta is None
            or gather is None
            or gather.num_decode_tokens != 0
            or gather.num_rows <= 0
            or getattr(meta, "shardq", None) is not None
            or layer._use_sparse_mha(meta)
            or slots is None
            or not isinstance(kv_cache, torch.Tensor)
            or kv_cache.numel() == 0
            or layer.projection.kv_cache_written()
        ):
            return None
        if (
            has_kv_transfer_group()
            and is_v1_kv_transfer_group()
            and get_kv_transfer_group().has_connector_metadata()
            and getattr(
                getattr(layer._vllm_config, "kv_transfer_config", None),
                "kv_role",
                None,
            )
            != "kv_producer"
        ):
            return None
        dcp_comm = getattr(get_dcp_group(), "device_communicator", None)
        ring = getattr(dcp_comm, "pcie_dma_ring", None)
        router = getattr(dcp_comm, "pcie", None)
        if ring is None or getattr(ring, "disabled", True) or router is None:
            return None
        shard, gathered = self.dcp_gather_workspace.get_slot(0, gather.shard_rows)
        ctx = TransportContext.SM_FREE
        ar = getattr(router, "ipc_all_reduce", None)
        ag = getattr(router, "ipc_all_gather", None)
        prefers_ipc = getattr(router, "has_ipc", False) and (
            (ar is not None and ar.should_use_all_gather(shard, gathered, context=ctx))
            or (ag is not None and ag.should_use(shard, gathered, context=ctx))
        )
        if (
            prefers_ipc
            or not router.can_dma_gather(shard, ctx, allow_subfloor=True)
            or not _is_dma_aligned_bytes(gathered)
        ):
            return None
        return meta, gather, kv_cache, slots, shard, gathered, ring, router

    def can_overlap_dcp_kv_gather(self, layer: Any) -> bool:
        return self._resolve_overlapped_dcp_kv_gather(layer) is not None

    def prepare_overlapped_dcp_kv_gather(
        self, layer: Any, kv_c_normed: torch.Tensor, k_pe: torch.Tensor
    ) -> _PendingDcpKvGather | None:
        resolved = self._resolve_overlapped_dcp_kv_gather(layer)
        if resolved is None:
            return None
        meta, gather, kv_cache, slots, shard, gathered, ring, router = resolved
        layer.update_kv_cache(
            kv_c_normed, k_pe, kv_cache, slots, meta, layer.kv_cache_dtype,
            layer._k_scale,
        )
        kv_rows, block_stride_rows = flat_kv_row_view(kv_cache, meta.block_size)
        torch.index_select(
            kv_rows.view(torch.uint8),
            0,
            gather.local_row_indices(block_stride_rows),
            out=shard[: gather.num_rows],
        )
        if self._dcp_overlap_events is None:
            self._dcp_overlap_events = (torch.cuda.Event(), torch.cuda.Event())
        pending = _PendingDcpKvGather(
            self, gather, shard, gathered, ring, router, *self._dcp_overlap_events
        )
        self._pending_dcp_gather = pending
        return pending

    def _pop_pending_dcp_gather(
        self, gather: DCPPrefillGather
    ) -> _PendingDcpKvGather | None:
        pending, self._pending_dcp_gather = self._pending_dcp_gather, None
        if pending is not None and pending.gather is not gather:
            pending.join()
            return None
        return pending

    def forward_mqa_dcp_gathered(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: FlashInferMLASparseMetadata,
        gather: DCPPrefillGather,
        layer: AttentionLayer,
    ) -> torch.Tensor:
        """Attend a pure-prefill DCP step's queries, this rank's heads, over the
        whole context: every rank's shard of it all-gathered rank-major."""
        if isinstance(q, tuple):
            q = torch.cat(q, dim=-1)
        num_tokens = q.shape[0]
        block_size = attn_metadata.block_size
        kv_rows, block_stride_rows = flat_kv_row_view(kv_c_and_k_pe_cache, block_size)
        assert self.dcp_gather_workspace is not None
        pending = self._pop_pending_dcp_gather(gather)
        if pending is not None:
            gathered = pending.gathered
        else:
            shard, gathered = self.dcp_gather_workspace.get_slot(
                dbo_current_ubatch_id(), gather.shard_rows
            )
            local_rows = gather.local_row_indices(block_stride_rows)
            torch.index_select(
                kv_rows.view(torch.uint8), 0, local_rows, out=shard[: gather.num_rows]
            )
            # Per-microbatch buffers: the other microbatch computes during the gather.
            dbo_comm_handoff(get_dcp_group().all_gather_into, gathered, shard)

        assert self.topk_indices_buffer is not None
        token_offset = gather.num_decode_tokens
        topk_start = attn_metadata.topk_start + token_offset
        topk = dbo_token_rows(self.topk_indices_buffer)[
            topk_start : topk_start + num_tokens
        ]
        req_ids = attn_metadata.req_id_per_token[
            token_offset : token_offset + num_tokens
        ]
        index_group = getattr(self, "index_group", None)
        if index_group is not None and not topk_start:
            gathered_topk = index_group.convert_dcp_gathered_topk(
                getattr(self, "index_group_index", 0),
                req_ids,
                attn_metadata.block_table,
                topk,
                block_size=block_size,
                block_stride_rows=block_stride_rows,
                workspace_starts=gather.workspace_starts,
                workspace_rank_stride=gather.shard_rows,
                dcp_size=self.dcp_world_size,
                dcp_rank=self.dcp_rank,
                cp_kv_cache_interleave_size=attn_metadata.cp_kv_cache_interleave_size,
            )
        else:
            gathered_topk = cast(
                torch.Tensor,
                triton_convert_req_index_to_global_index(
                    req_ids,
                    attn_metadata.block_table,
                    topk,
                    BLOCK_SIZE=block_size,
                    BLOCK_STRIDE_ROWS=block_stride_rows,
                    NUM_TOPK_TOKENS=topk.shape[1],
                    HAS_PREFILL_WORKSPACE=True,
                    prefill_workspace_request_ids=req_ids,
                    prefill_workspace_starts=gather.workspace_starts,
                    prefill_workspace_rank_stride=gather.shard_rows,
                    dcp_size=self.dcp_world_size,
                    dcp_rank=self.dcp_rank,
                    cp_kv_cache_interleave_size=attn_metadata.cp_kv_cache_interleave_size,
                ),
            )
        if pending is not None:
            pending.finish(get_dcp_group())
        output, _ = self._run_sparse_kernel(
            q,
            gathered.view(-1, DCP_GATHER_PAGE_ROWS, gathered.shape[-1]),
            gathered_topk,
            return_lse=False,
            is_decode=False,
        )
        return output

    def _forward_mqa_kernel(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        valid_counts: torch.Tensor,
        *,
        layer: AttentionLayer,
        block_size: int,
        is_decode: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if isinstance(q, tuple):
            q = torch.cat(q, dim=-1)
        kv_rows, _ = flat_kv_row_view(kv_cache, block_size)
        return self._run_sparse_kernel(
            q,
            # The SM120 kernels are built for 64-row pages only.
            kv_rows.view(-1, 64, kv_rows.shape[-1]),
            topk_indices,
            valid_counts if self.dcp_world_size > 1 else None,
            is_decode=is_decode,
        )

    def _run_mqa_kernel(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_indices_physical: torch.Tensor,
        *,
        is_decode: bool = True,
    ) -> torch.Tensor:
        output, _ = self._run_sparse_kernel(
            q, kv_cache, topk_indices_physical, is_decode=is_decode
        )
        return output

    def do_kv_cache_update(
        self,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        kv_cache_dtype: str,
        k_scale: torch.Tensor,
        skip_scale: bool = False,
    ) -> None:
        if kv_cache_dtype not in SM120_PACKED_KV_FORMATS:
            super().do_kv_cache_update(
                kv_c_normed,
                k_pe,
                kv_cache,
                slot_mapping,
                kv_cache_dtype,
                k_scale,
                skip_scale,
            )
            return
        if not kv_cache.numel():
            return
        if kv_cache_dtype == "mxfp6_ds_mla":
            write_mxfp6_mla_cache(
                kv_c_normed, kv_cache, slot_mapping.flatten(), rotate=True
            )
        else:
            write_nvfp4_mla_cache(
                kv_c_normed,
                k_pe.flatten(1),
                kv_cache,
                slot_mapping.flatten(),
                rotate=True,
            )

    def _run_packed_kernel(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_indices_physical: torch.Tensor,
        valid_counts: torch.Tensor | None,
        return_lse: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        q = q.contiguous()
        num_actual_toks, num_heads = q.shape[0], q.shape[1]
        output = q.new_empty((num_actual_toks, num_heads, self.kv_lora_rank))
        # The kernels always write the base-2 LSE.
        lse = q.new_empty((num_actual_toks, num_heads), dtype=torch.float32)
        if self.packed_decode_scratch:
            mid_out, mid_lse = self.packed_decode_scratch[
                dbo_current_ubatch_id() if len(self.packed_decode_scratch) > 1 else 0
            ]
        else:
            mid_out = mid_lse = None
        wrapper = _packed_kv_wrapper(q.device.index)
        kv_pages = kv_cache.view(torch.uint8).view(
            -1, 64, self.get_ds_mla_row_bytes(self.kv_cache_dtype)
        )
        topk = topk_indices_physical.shape[1]
        effective_topk = (
            -(-topk // self.dcp_world_size)
            if self.dcp_world_size > 1 and valid_counts is not None
            else None
        )
        chunk = envs.VLLM_SPARSE_MLA_SM120_DECODE_CHUNK
        if (
            topk % 64 != 0
            and num_heads in self._packed_decode_heads
            and (chunk <= 0 or chunk > _PACKED_DECODE_ROWS)
        ):
            chunk = _PACKED_DECODE_ROWS
        if chunk > 0 and num_actual_toks > chunk and topk % 64 == 0:
            prefers_sg = getattr(wrapper, "prefers_sg", None)
            if callable(prefers_sg) and (
                prefers_sg(chunk, num_heads, topk, effective_topk=effective_topk)
                or (
                    effective_topk is not None
                    and prefers_sg(
                        num_actual_toks,
                        num_heads,
                        topk,
                        effective_topk=effective_topk,
                    )
                )
            ):
                chunk = max(num_actual_toks, 1)
        for rows in sm120_decode_row_chunks(num_actual_toks, chunk):
            can_decode = (
                rows.stop - rows.start <= _PACKED_DECODE_ROWS
                and num_heads in self._packed_decode_heads
            )
            indices_slice = topk_indices_physical[rows]
            if not can_decode:
                indices_slice = indices_slice.contiguous()
            wrapper.run(
                q[rows],
                kv_pages,
                indices_slice,
                output[rows],
                self.scale,
                kv_global_scale=_packed_kv_global_scale(q.device.index),
                topk_length=None if valid_counts is None else valid_counts[rows],
                effective_topk=effective_topk,
                out_lse=lse[rows],
                mid_out=mid_out if can_decode else None,
                mid_lse=mid_lse if can_decode else None,
                kernel_variant="auto" if can_decode else "sg",
                kv_format=SM120_PACKED_KV_FORMATS[self.kv_cache_dtype],
            )
        if return_lse and self.need_to_return_lse_for_decode:
            assert valid_counts is not None
            _finish_dcp_partials(output, lse, valid_counts)
            return output, lse
        return output, None

    def _find_owner_layer(self) -> tuple[str, Any] | None:
        for name, layer in self._static_forward_context.items():
            if getattr(layer, "impl", None) is self:
                return name, layer
        return None

    def cudagraph_pre_capture_key(self) -> Hashable:
        owner = self._find_owner_layer()
        kv_sig = None
        root = ""
        if owner is not None:
            name, layer = owner
            root = name.partition(".")[0]
            kv_cache = getattr(layer, "kv_cache", None)
            if isinstance(kv_cache, torch.Tensor):
                kv_sig = (
                    tuple(kv_cache.shape),
                    tuple(kv_cache.stride()),
                    kv_cache.dtype,
                )
        return (
            type(self),
            root,
            self.num_heads,
            self.kv_lora_rank,
            self.qk_rope_head_dim,
            self.kv_cache_dtype,
            self.kv_scale_format,
            self.dcp_world_size,
            None
            if self.topk_indices_buffer is None
            else tuple(self.topk_indices_buffer.shape[1:]),
            kv_sig,
        )

    def prepare_for_cudagraph_capture(
        self,
        num_tokens: int,
        attn_metadata: Mapping[str, Any] | None,
    ) -> None:
        """Populate FlashInfer SM120 per-shape functional attention plans
        outside CUDA graph capture when full-model eager warmup is skipped."""
        if attn_metadata is None or num_tokens <= 0:
            return
        owner = self._find_owner_layer()
        if owner is None:
            return
        layer_name, layer = owner
        meta = attn_metadata.get(layer_name)
        if meta is None:
            return
        kv_cache = getattr(layer, "kv_cache", None)
        if not isinstance(kv_cache, torch.Tensor) or kv_cache.numel() == 0:
            return
        assert self.topk_indices_buffer is not None
        device = kv_cache.device
        q_dtype = self._model_dtype
        # The decode query arrives DCP-gathered in the head dim (`_gather_query`).
        q = torch.empty(
            (
                num_tokens,
                self.num_heads * self.dcp_world_size,
                self.kv_lora_rank + self.qk_rope_head_dim,
            ),
            dtype=q_dtype,
            device=device,
        )
        topk = torch.zeros(
            (num_tokens, self.topk_indices_buffer.shape[1]),
            dtype=torch.int32,
            device=device,
        )
        valid_counts = (
            torch.ones((num_tokens,), dtype=torch.int32, device=device)
            if self.dcp_world_size > 1
            else None
        )
        block_size = getattr(meta, "block_size", 64)
        kv_rows, _ = flat_kv_row_view(kv_cache, block_size)
        # Plan the call decode makes: with DCP it also returns the LSE.
        self._run_sparse_kernel(
            q,
            kv_rows.view(-1, 64, kv_rows.shape[-1]),
            topk,
            valid_counts,
        )

    def _run_sparse_kernel(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_indices_physical: torch.Tensor,
        valid_counts: torch.Tensor | None = None,
        return_lse: bool = True,
        *,
        is_decode: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.kv_cache_dtype in SM120_PACKED_KV_FORMATS:
            return self._run_packed_kernel(
                q, kv_cache, topk_indices_physical, valid_counts, return_lse
            )
        num_actual_toks = q.shape[0]
        orig_heads = q.shape[1]
        if num_actual_toks == 0:
            return q.new_empty((0, orig_heads, self.kv_lora_rank), dtype=q.dtype), None
        sparse_capacity = topk_indices_physical.shape[1]
        page_block_size = max(1, int(kv_cache.shape[1])) if kv_cache.ndim >= 2 else 64
        # SM120 FP8 sparse MLA prefill kernels instantiate `{8, 16, 32, 64, 128}`
        # heads by default and may also instantiate native non-power-of-two head
        # counts (such as `12`); query the loaded FlashInfer C++ planner before
        # paying for `F.pad` and output `.contiguous()` copies when >64 tokens.
        run_heads = orig_heads
        q_in = q
        if num_actual_toks > 64 and not _sm120_fp8_prefill_supports_heads(
            self.kv_lora_rank + self.qk_rope_head_dim,
            self.kv_scale_format,
            orig_heads,
            sparse_capacity,
            page_block_size,
        ):
            for _dh in _DEFAULT_SM120_FP8_PREFILL_HEADS:
                if _dh >= orig_heads:
                    run_heads = _dh
                    break
            if run_heads != orig_heads:
                q_in = torch.nn.functional.pad(q, (0, 0, 0, run_heads - orig_heads))

        output = q.new_empty(
            (num_actual_toks, run_heads, self.kv_lora_rank),
            dtype=q.dtype,
        )

        lse = None
        if return_lse and self.need_to_return_lse_for_decode:
            # Outputs must outlive scratch reuse by another layer or launch.
            lse = q.new_empty((num_actual_toks, run_heads), dtype=torch.float32)

        from vllm.utils.flashinfer import (
            flashinfer_trtllm_batch_decode_with_kv_cache_mla,
        )
        # FlashInfer offers its split-K decode kernels only to calls of at most
        # 64 rows and serves larger calls with the prefill kernel; a positive
        # chunk size keeps large decode batches (e.g. MTP verify rows) on the
        # decode kernels, while pure prefill runs in a single launch.
        kv_view = kv_cache.view(torch.uint8).unsqueeze(1)
        workspace = _get_workspace_buffer(q.device)
        row_chunks = (
            sm120_decode_row_chunks(num_actual_toks)
            if is_decode
            else (slice(0, num_actual_toks),)
        )
        for rows in row_chunks:
            flashinfer_trtllm_batch_decode_with_kv_cache_mla(
                query=q_in[rows].unsqueeze(1),
                kv_cache=kv_view,
                workspace_buffer=workspace,
                qk_nope_head_dim=self.qk_nope_head_dim,
                kv_lora_rank=self.kv_lora_rank,
                qk_rope_head_dim=self.qk_rope_head_dim,
                block_tables=topk_indices_physical[rows].unsqueeze(1),
                seq_lens=None if valid_counts is None else valid_counts[rows],
                max_seq_len=sparse_capacity,
                out=output[rows].unsqueeze(1),
                bmm1_scale=self.scale,
                bmm2_scale=1.0,
                sparse_mla_top_k=sparse_capacity,
                kv_scale_format=self.kv_scale_format,
                return_lse=lse is not None,
                lse=None if lse is None else lse[rows],
            )
        # Release padded query (up to ~2.4 GiB at 16K tokens x 128 heads) before
        # allocating the contiguous unpadded output slice so the caching
        # allocator can reuse its memory instead of peaking at q_in + out + slice.
        del q_in, kv_view
        if run_heads != orig_heads:
            output = output[:, :orig_heads, :].contiguous()
            if lse is not None:
                lse = lse[:, :orig_heads].contiguous()
        if lse is not None:
            assert valid_counts is not None
            _finish_dcp_partials(output, lse, valid_counts)
        return output, lse
