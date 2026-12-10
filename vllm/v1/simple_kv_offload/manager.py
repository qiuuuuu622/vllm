# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side manager for SimpleCPUOffloadConnector."""

import contextlib
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field, fields, replace
from enum import Enum, auto
from typing import TYPE_CHECKING, Any, Final

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed.kv_events import (
    MEDIUM_CPU,
    MEDIUM_STORAGE,
    BlockRemoved,
    BlockStored,
    KVCacheEvent,
)
from vllm.distributed.kv_transfer.kv_connector.utils import yield_req_data
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import (
    HybridKVCacheCoordinator,
    KVCacheCoordinator,
    get_kv_cache_coordinator,
)
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    ExternalBlockHash,
    get_block_hash,
    get_group_id,
    is_mamba_group,
    make_block_hash_with_group_id,
    maybe_convert_block_hash,
    resolve_block_hashes,
    resolve_dcp_kv_block_size,
    to_event_extra_keys,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
    get_kv_cache_kind,
)
from vllm.v1.kv_cache_interface import get_reusable_prefix_length
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.simple_kv_offload.metadata import (
    LoadSpec,
    SimpleCPUOffloadMetadata,
    SimpleCPUOffloadWorkerMetadata,
)
from vllm.v1.simple_kv_offload.metrics import (
    OUTCOME_TO_FIELD,
    MetricName,
    SimpleCPUOffloadStats,
)
from vllm.v1.simple_kv_offload.sizing import (
    gpu_total_bytes,
    num_offload_blocks,
    resolve_decoupled_offload_blocks,
)

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import BlockHashList, KVCacheBlock
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)

# Sentinel value in `SimpleCPUOffloadScheduler._ssm_tips` marking a cached SSM
# tip that has already been extended once (kept in normal LRU as a 1-turn
# fallback and fork detector; a second extension or hit pops it as a shared
# branch point so it stays permanently in normal LRU).
_FALLBACK_TIP: Final = BlockHash(b"")

# Floor lazy eviction windows to a fraction of the GPU pool so burst CPU hits
# (e.g. 446K-token sessions consuming 871 blocks in one allocate_slots call)
# land on already-offloaded blocks instead of evicting hot GPU-only entries.
_LAZY_POOL_FLOOR_RATIO: Final = 0.05
_LAZY_POOL_FLOOR_MAX_BLOCKS: Final = 2048
_LAZY_SSM_POOL_FLOOR_RATIO: Final = 0.08
_LAZY_SSM_POOL_FLOOR_MAX_BLOCKS: Final = 32


@dataclass(slots=True)
class _SSMStoreTip:
    """Tip-chain transition captured when scheduling a Mamba boundary store."""

    group_id: int
    hit_hash: BlockHash | None
    tip_hash: BlockHash
    junction_hash: BlockHash | None


@dataclass(slots=True)
class BlockStoreMeta:
    """Per-block metadata snapshot for BlockStored event emission.

    Captured at store-prep time (when the Request is available) and carried
    through TransferMeta to async completion, where the Request is gone.
    """

    token_ids: list[int]
    parent_block_hash: ExternalBlockHash | None
    lora_id: int | None
    lora_name: str | None
    extra_keys: tuple[Any, ...] | None
    block_size: int | None = None
    lookahead_token_ids: list[int] | None = None


@dataclass(slots=True)
class TransferMeta:
    gpu_block_ids: list[int]
    cpu_block_ids: list[int]
    block_meta: list[dict[BlockHashWithGroupId, BlockStoreMeta]] | None = None
    ssm_gpu_block_ids: list[int] = field(default_factory=list)
    ssm_cpu_block_ids: list[int] = field(default_factory=list)
    ssm_block_meta: list[dict[BlockHashWithGroupId, BlockStoreMeta]] | None = None
    ssm_store_tips: list[_SSMStoreTip] = field(default_factory=list)
    ssm_lazy_gpu_block_ids: frozenset[int] = field(default_factory=frozenset)


@dataclass(slots=True)
class LoadRequestState:
    request: "Request"
    transfer_meta: TransferMeta
    load_event: int | None = None
    finished: bool = False


# NOTE: This per-request state is only used in eager mode.
@dataclass(slots=True)
class StoreRequestState:
    request: "Request"
    # Accumulated block IDs from scheduler_output via yield_req_data.
    block_ids: tuple[list[int], ...]
    # Per-group cursors tracking how many blocks have been stored/skipped.
    num_stored_blocks: list[int]
    store_events: set[int] = field(default_factory=set)
    finished: bool = False


class _StoreAdmission(Enum):
    READY = auto()
    NULL_BLOCK = auto()
    NOT_HASHED = auto()
    IN_FLIGHT = auto()
    ALREADY_CACHED = auto()


@dataclass(slots=True)
class BoundaryStoreStats:
    """Cumulative counters for boundary hand-off stores.

    Every branch that declines a hand-off is silent by design: the boundary is
    simply not offloaded and a later request misses. Without counters the only
    symptom is a lower cache hit rate with nothing in the logs, so each decline
    reason is counted and exposed through
    `SimpleCPUOffloadConnector.get_boundary_store_stats()`. Reset by
    `reset()`, which carries any not-yet-drained deltas; not otherwise
    cleared.
    """

    published: int = 0
    stored: int = 0
    dropped_cpu_full: int = 0
    dropped_request_gone: int = 0
    skipped_already_cached: int = 0
    skipped_in_flight: int = 0
    dropped_null_block: int = 0
    dropped_not_hashed: int = 0


@dataclass(slots=True)
class _BlockStoredBatch:
    """Accumulator for coalescing a parent-child chain of BlockStored events."""

    block_hashes: list[ExternalBlockHash]
    seen_hashes: set[ExternalBlockHash]
    parent_block_hash: ExternalBlockHash | None
    token_ids: list[int]
    block_size: int
    lora_id: int | None
    lora_name: str | None
    extra_keys: tuple[Any, ...] | None
    group_idx: int
    kv_cache_spec_kind: str
    kv_cache_spec_sliding_window: int | None
    lookahead_token_ids: list[list[int]] | None

    @classmethod
    def start(
        cls,
        *,
        event_hash: ExternalBlockHash,
        parent_block_hash: ExternalBlockHash | None,
        token_ids: list[int],
        block_size: int,
        lora_id: int | None,
        lora_name: str | None,
        extra_keys: tuple[Any, ...] | None,
        group_idx: int,
        kv_cache_spec_kind: str,
        kv_cache_spec_sliding_window: int | None,
        lookahead: list[int] | None,
    ) -> "_BlockStoredBatch":
        seen: set[ExternalBlockHash] = {event_hash}
        if parent_block_hash is not None:
            seen.add(parent_block_hash)
        return cls(
            block_hashes=[event_hash],
            seen_hashes=seen,
            parent_block_hash=parent_block_hash,
            token_ids=list(token_ids),
            block_size=block_size,
            lora_id=lora_id,
            lora_name=lora_name,
            extra_keys=extra_keys,
            group_idx=group_idx,
            kv_cache_spec_kind=kv_cache_spec_kind,
            kv_cache_spec_sliding_window=kv_cache_spec_sliding_window,
            lookahead_token_ids=[lookahead] if lookahead is not None else None,
        )

    def can_append(
        self,
        *,
        event_hash: ExternalBlockHash,
        parent_block_hash: ExternalBlockHash | None,
        token_ids: list[int],
        block_size: int,
        lora_id: int | None,
        lora_name: str | None,
        extra_keys: tuple[Any, ...] | None,
        group_idx: int,
        kv_cache_spec_kind: str,
        kv_cache_spec_sliding_window: int | None,
        lookahead: list[int] | None,
    ) -> bool:
        return (
            self.block_size > 0
            and len(self.token_ids) == len(self.block_hashes) * self.block_size
            and block_size == self.block_size
            and len(token_ids) == block_size
            and parent_block_hash is not None
            and parent_block_hash == self.block_hashes[-1]
            and event_hash not in self.seen_hashes
            and group_idx == self.group_idx
            and kv_cache_spec_kind == self.kv_cache_spec_kind
            and kv_cache_spec_sliding_window == self.kv_cache_spec_sliding_window
            and lora_id == self.lora_id
            and lora_name == self.lora_name
            and extra_keys == self.extra_keys
            and (lookahead is not None) == (self.lookahead_token_ids is not None)
        )

    def append(
        self,
        event_hash: ExternalBlockHash,
        token_ids: list[int],
        lookahead: list[int] | None,
    ) -> None:
        self.block_hashes.append(event_hash)
        self.seen_hashes.add(event_hash)
        self.token_ids.extend(token_ids)
        if self.lookahead_token_ids is not None:
            assert lookahead is not None
            self.lookahead_token_ids.append(lookahead)

    def build(self, medium: str) -> BlockStored:
        return BlockStored(
            block_hashes=self.block_hashes,
            parent_block_hash=self.parent_block_hash,
            token_ids=self.token_ids,
            block_size=self.block_size,
            lora_id=self.lora_id,
            medium=medium,
            lora_name=self.lora_name,
            extra_keys=(
                to_event_extra_keys([self.extra_keys] * len(self.block_hashes))
                if self.extra_keys
                else None
            ),
            group_idx=self.group_idx,
            kv_cache_spec_kind=self.kv_cache_spec_kind,
            kv_cache_spec_sliding_window=self.kv_cache_spec_sliding_window,
            locality="LOCAL",
            lookahead_token_ids=self.lookahead_token_ids,
        )


class SimpleCPUOffloadScheduler:
    """Scheduler-side manager for CPU offloading."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: "KVCacheConfig | None",
        cpu_capacity_bytes: int,
        scheduler_block_size: int,
        hash_block_size: int,
        lazy_offload: bool = False,
        disk_capacity_bytes: int = 0,
        use_page_cache: bool = False,
        num_cpu_blocks: int | None = None,
    ):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        # When disk mode is active, the offload pool size is disk-based.
        offload_capacity = (
            disk_capacity_bytes if disk_capacity_bytes > 0 else cpu_capacity_bytes
        )
        self.enable_kv_cache_events = (
            vllm_config.kv_events_config is not None
            and vllm_config.kv_events_config.enable_kv_cache_events
        )
        dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        self.cp_world_size = dcp_world_size
        self.block_size = scheduler_block_size
        self.hash_block_size = hash_block_size
        self._sparse_retention = (
            vllm_config.cache_config.prefix_cache_retention_interval is not None
        )
        assert self.block_size % self.hash_block_size == 0
        # Derive a CPU KVCacheConfig from the GPU config and build a coordinator
        assert kv_cache_config is not None
        self.cpu_kv_cache_config = self._derive_cpu_config(
            kv_cache_config, offload_capacity, num_cpu_blocks
        )
        self.num_cpu_blocks = self.cpu_kv_cache_config.num_blocks
        self.num_ssm_cpu_blocks = self.cpu_kv_cache_config.ssm_num_blocks or 0
        self._ssm_group_ids: frozenset[int] = frozenset(
            self.cpu_kv_cache_config.ssm_pool_group_ids
        )
        self.prefix_cacheable_group_ids = (
            self.cpu_kv_cache_config.prefix_cacheable_group_ids
        )
        self._deprioritize_superseded_ssm = (
            envs.VLLM_CPU_OFFLOAD_DEPRIORITIZE_SUPERSEDED_SSM
        )
        self._mamba_group_ids: frozenset[int] = frozenset(
            g_idx
            for g_idx, g in enumerate(self.cpu_kv_cache_config.kv_cache_groups)
            if is_mamba_group(g) and g_idx in self.prefix_cacheable_group_ids
        )
        self._ssm_tips: dict[int, dict[BlockHash, BlockHash | None]] = {}
        self._in_flight_ssm_store_hashes: dict[int, dict[BlockHash, int]] = {}
        self.kv_event_medium = MEDIUM_STORAGE if disk_capacity_bytes > 0 else MEDIUM_CPU
        # Must track kv_event_medium.
        self._info_labelvalues: tuple[str, ...] = (
            "disk" if disk_capacity_bytes > 0 else "cpu",
            str(use_page_cache).lower(),
            str(lazy_offload).lower(),
            str(self.num_cpu_blocks),
        )
        # Find the full attention kv group for prefix cache matching.
        self.fa_gidx = -1
        for g_idx, g in enumerate(self.cpu_kv_cache_config.kv_cache_groups):
            if issubclass(g.manager_cls, FullAttentionManager):
                self.fa_gidx = g_idx
                break
        assert 0 <= self.fa_gidx < len(self.cpu_kv_cache_config.kv_cache_groups)
        logger.info(
            "SimpleCPUOffloadScheduler: Allocating %d offload blocks "
            "(%.2f GB, mode=%s, backend=%s)",
            self.num_cpu_blocks,
            offload_capacity / (1024**3),
            "lazy" if lazy_offload else "eager",
            "disk" if disk_capacity_bytes > 0 else "cpu",
        )

        num_hash_lookahead_tokens = vllm_config.num_hash_lookahead_tokens
        self.cpu_coordinator: KVCacheCoordinator = get_kv_cache_coordinator(
            kv_cache_config=self.cpu_kv_cache_config,
            max_model_len=vllm_config.model_config.max_model_len,
            max_in_flight_tokens=vllm_config.max_in_flight_tokens,
            enable_caching=True,
            enable_kv_cache_events=self.enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=self.block_size,
            hash_block_size=self.hash_block_size,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
        self.group_block_sizes = self.cpu_coordinator.group_block_sizes
        # FA group's own resolved block_size; divides scheduler_block_size (the
        # LCM) but is NOT assumed to equal it.
        self.fa_block_size: int = self.group_block_sizes[self.fa_gidx]
        assert self.block_size % self.fa_block_size == 0
        self.cpu_block_pool: BlockPool = self.cpu_coordinator.block_pool
        self.cpu_ssm_block_pool: BlockPool | None = self.cpu_coordinator.ssm_block_pool
        # GPU block pool & coordinator references - bound after scheduler builds
        # kv_cache_manager.
        self._gpu_block_pool: BlockPool | None = None
        self._gpu_ssm_block_pool: BlockPool | None = None
        self._gpu_coordinator: KVCacheCoordinator | None = None

        # Load metadata
        self._reqs_to_load: dict[str, LoadRequestState] = {}
        # Inverse map: load_event_idx -> req_ids. Keyed by load_event_idx because
        # the worker reports completions by event index, not request id.
        self._load_event_to_reqs: dict[int, list[str]] = {}

        # Pending (cpu_hit_blocks, hit_length, num_computed_tokens) tuples from
        # find_longest_cache_hit, kept pinned via touch() while awaiting
        # update_state_after_alloc(). ``num_computed_tokens`` is the local
        # prefix the hit was resolved against; the load path needs it to place
        # external blocks and must not re-derive it from block metadata.
        self._pending_cpu_hits: dict[
            str, tuple[tuple[list[KVCacheBlock], ...], int, int]
        ] = {}
        # Pending ({mamba_group_id: cpu_ssm_block}, boundary_tokens) from
        # match_divergent_hybrid_state(), pinned until consumed or released.
        self._pending_ssm_state_hits: dict[
            str, tuple[dict[int, KVCacheBlock], int]
        ] = {}
        # Eager mode: local prefix length from get_num_new_matched_tokens(),
        # whose CPU copy update_state_after_alloc() refreshes.
        self._pending_local_hits: dict[str, int] = {}

        # Store metadata
        self._lazy_mode = lazy_offload
        # Under lazy_offload + decoupled SSM pool, primary blocks stay purely
        # lazy (0 eager primary D2H and 0 decode yield_req_data primary scans)
        # while decoupled SSM keeps boundary-state handoffs to cpu_ssm_block_pool.
        self._lazy_decoupled_ssm_boundary = bool(
            self._lazy_mode
            and self.cpu_ssm_block_pool is not None
            and self._ssm_group_ids
        )
        self._tracks_request_stores = (
            not self._lazy_mode or self._lazy_decoupled_ssm_boundary
        )
        self._lazy_walks = 0
        self._lazy_store_walk: dict[int, int] = {}
        self._lazy_store_lags: deque[int] = deque(maxlen=32)
        self._pending_lazy_burst_demand = 0
        self._pending_lazy_ssm_burst_demand = 0
        self._lazy_burst_defer_walks: dict[str, int] = {}
        if self._lazy_mode:
            self._lazy_step_blocks = self._estimate_lazy_step_blocks(
                kv_cache_config,
                vllm_config.scheduler_config.max_num_batched_tokens,
                self.cp_world_size,
            )
            self._base_target_free = self._lazy_step_blocks * 2
            self._target_free = self._estimate_lazy_target_blocks(
                kv_cache_config,
                vllm_config.scheduler_config.max_num_batched_tokens,
                self.cp_world_size,
            )
            self._ssm_step_blocks = (
                max(1, 2 * len(self._ssm_group_ids)) if self._ssm_group_ids else 0
            )
            self._base_ssm_target_free = (
                max(2, 4 * len(self._ssm_group_ids)) if self._ssm_group_ids else 0
            )
            self._ssm_target_free = self._estimate_lazy_ssm_target_blocks(
                kv_cache_config, self._ssm_group_ids
            )
        else:
            self._lazy_step_blocks = 0
            self._base_target_free = 0
            self._target_free = 0
            self._ssm_step_blocks = 0
            self._base_ssm_target_free = 0
            self._ssm_target_free = 0
        self._store_event_to_blocks: dict[int, TransferMeta] = {}
        self._abandoned_store_event_to_blocks: dict[int, TransferMeta] = {}
        # Eager mode only
        self._reqs_to_store: dict[str, StoreRequestState] = {}
        self._store_event_to_reqs: dict[int, list[str]] = {}
        self._in_flight_store_gpu_blocks: set[int] = set()
        self._in_flight_store_ssm_gpu_blocks: set[int] = set()
        self._pending_finished_stores: dict[str, TransferMeta] = {}
        self._abandoned_reqs_to_load: dict[str, LoadRequestState] = {}

        # Event counters
        self._load_event_counter: int = 0
        self._store_event_counter: int = 0
        self.hybrid_ssm_loads: int = 0
        self.boundary_store_stats = BoundaryStoreStats()
        # Interval stats state drained by get_stats()
        self._boundary_stats_snapshot = BoundaryStoreStats()
        self._interval_load_blocks_completed = 0

        # For TP/PP: track partial store completions across steps.
        # Events must be reported by all world_size workers before considered complete.
        self._expected_worker_count = vllm_config.parallel_config.world_size
        self._store_event_pending_counts: dict[int, int] = {}

        # Cache-only encoder-only prefill completes milliseconds after admission,
        # so skip the redundant admission-time CPU prefix LRU scan and refresh
        # once at request_finished() / store completion.
        self._is_dsv41_encoder_only_prefill: bool = (
            getattr(vllm_config, "is_dsv41_encoder_only_prefill", False) is True
        )
        # Per-version memoization for read-only peek_num_cached_tokens() probes.
        self._peek_cache_version: int = -1
        self._peek_cache: dict[str, tuple[int, int, int, bytes, int]] = {}

    @staticmethod
    def _derive_cpu_config(
        gpu_config: "KVCacheConfig",
        cpu_capacity_bytes: int,
        num_cpu_blocks: int | None = None,
    ) -> "KVCacheConfig":
        """Derive a CPU KVCacheConfig from the GPU config.
        Same kv_cache_groups, num_blocks scaled by CPU/GPU memory ratio.

        An explicit `num_cpu_blocks` is checked against local capacity."""
        # Import here to avoid potential circular imports
        from vllm.v1.kv_cache_interface import KVCacheTensor

        assert len(gpu_config.kv_cache_tensors) > 0

        if gpu_config.has_decoupled_ssm_pool:
            primary_blocks, ssm_blocks = resolve_decoupled_offload_blocks(
                gpu_config, cpu_capacity_bytes, num_cpu_blocks
            )
            cpu_tensors = [
                KVCacheTensor(
                    size=(
                        t.size
                        // gpu_config.num_blocks_of(t)
                        * (ssm_blocks if t.ssm_state_pool else primary_blocks)
                    ),
                    layers=list(t.layers),
                    layer_stride=t.layer_stride,
                    block_stride=t.block_stride,
                    offset=t.offset,
                    ssm_state_pool=t.ssm_state_pool,
                )
                for t in gpu_config.kv_cache_tensors
            ]
            return replace(
                gpu_config,
                num_blocks=primary_blocks,
                ssm_num_blocks=ssm_blocks,
                kv_cache_tensors=cpu_tensors,
            )

        num_gpu_blocks = gpu_config.num_blocks
        local_capacity = (
            num_gpu_blocks * cpu_capacity_bytes // gpu_total_bytes(gpu_config)
        )
        if num_cpu_blocks is None:
            num_cpu_blocks = num_offload_blocks(
                gpu_config,
                cpu_capacity_bytes,
                gpu_total_bytes(gpu_config) // num_gpu_blocks,
            )
        elif (
            type(num_cpu_blocks) is not int or not 0 < num_cpu_blocks <= local_capacity
        ):
            raise ValueError(
                f"num_cpu_blocks={num_cpu_blocks!r} must be between 1 and "
                f"local offload capacity {local_capacity}"
            )
        # Create CPU kv_cache_tensors mirroring GPU by scaling size proportionally.
        cpu_tensors = [
            KVCacheTensor(
                size=t.size // num_gpu_blocks * num_cpu_blocks,
                layers=list(t.layers),
                layer_stride=t.layer_stride,
                block_stride=t.block_stride,
                offset=t.offset,
            )
            for t in gpu_config.kv_cache_tensors
        ]

        return replace(
            gpu_config,
            num_blocks=num_cpu_blocks,
            kv_cache_tensors=cpu_tensors,
        )

    @staticmethod
    def _estimate_lazy_step_blocks(
        kv_cache_config: "KVCacheConfig",
        max_num_batched_tokens: int,
        cp_world_size: int = 1,
    ) -> int:
        """Estimated GPU blocks allocated per scheduler step."""
        step = 0
        for g in kv_cache_config.kv_cache_groups:
            block_size = resolve_dcp_kv_block_size(g, cp_world_size)
            if not g.prefix_cacheable:
                # Bounded-replay SWA (DSV4.1) is never offloaded, but its blocks for
                # each scheduled token come from the same free queue.
                if isinstance(g.manager_config.params, SlidingWindowManager.Params):
                    step += cdiv(max_num_batched_tokens, block_size)
            elif is_mamba_group(g):
                step += 2
            elif isinstance(p := g.manager_config.params, SlidingWindowManager.Params):
                step += cdiv(p.sliding_window, block_size) + 1
            else:
                step += cdiv(max_num_batched_tokens, block_size)
        return step

    @classmethod
    def _estimate_lazy_target_blocks(
        cls,
        kv_cache_config: "KVCacheConfig",
        max_num_batched_tokens: int,
        cp_world_size: int = 1,
    ) -> int:
        """GPU blocks to keep available (free/offloaded) per step in lazy mode."""
        WATERMARK_RATIO = 1.0  # Reserve larger space to avoid running out of GPU blocks
        step = cls._estimate_lazy_step_blocks(
            kv_cache_config, max_num_batched_tokens, cp_world_size
        )
        if step <= 0:
            return 0
        base_target = int(step * (1 + WATERMARK_RATIO))
        pool_floor = min(
            _LAZY_POOL_FLOOR_MAX_BLOCKS,
            int(_LAZY_POOL_FLOOR_RATIO * max(0, kv_cache_config.num_blocks)),
        )
        return max(base_target, pool_floor)

    @staticmethod
    def _estimate_lazy_ssm_target_blocks(
        kv_cache_config: "KVCacheConfig",
        ssm_group_ids: frozenset[int],
    ) -> int:
        """Decoupled GPU SSM blocks to keep available (free/offloaded) in lazy mode."""
        if not ssm_group_ids:
            return 0
        num_groups = len(ssm_group_ids)
        base_target = max(4, 4 * num_groups)
        ssm_num_blocks = max(0, kv_cache_config.ssm_num_blocks or 0)
        pool_floor = min(
            _LAZY_SSM_POOL_FLOOR_MAX_BLOCKS * num_groups,
            int(_LAZY_SSM_POOL_FLOOR_RATIO * ssm_num_blocks),
        )
        return max(base_target, pool_floor)

    def bind_gpu_block_pool(self, gpu_block_pool: BlockPool) -> None:
        """Bind GPU block pool so that we can touch blocks during stores.
        Called by Scheduler after kv_cache_manager is ready."""
        self._gpu_block_pool = gpu_block_pool

    def bind_gpu_ssm_block_pool(self, gpu_ssm_block_pool: BlockPool) -> None:
        """Bind decoupled GPU SSM block pool when decouple_ssm_kv_pages is active."""
        self._gpu_ssm_block_pool = gpu_ssm_block_pool

    def bind_gpu_coordinator(self, gpu_coordinator: KVCacheCoordinator) -> None:
        """Bind the GPU coordinator for read-only cross-tier hybrid probes."""
        self._gpu_coordinator = gpu_coordinator

    @property
    def supports_hybrid_state_assembly(self) -> bool:
        return bool(
            self._mamba_group_ids
            and isinstance(self.cpu_coordinator, HybridKVCacheCoordinator)
        )

    def set_encoder_only_prefill(self, enabled: bool) -> None:
        """Mark whether the owning engine runs cache-only encoder-only prefill."""
        self._is_dsv41_encoder_only_prefill = enabled

    @property
    def _cpu_prefix_cache_version(self) -> int:
        version = self.cpu_block_pool.cached_block_hash_to_block.version
        if self.cpu_ssm_block_pool is not None:
            version += self.cpu_ssm_block_pool.cached_block_hash_to_block.version
        return version

    @property
    def _peek_prefix_cache_version(self) -> int:
        version = self._cpu_prefix_cache_version
        if self._gpu_block_pool is not None:
            version += self._gpu_block_pool.cached_block_hash_to_block.version
        if self._gpu_ssm_block_pool is not None:
            version += self._gpu_ssm_block_pool.cached_block_hash_to_block.version
        return version

    def _is_chunked_local_aligned(self, num_tokens: int) -> bool:
        for group_id in self.prefix_cacheable_group_ids:
            config = self.cpu_kv_cache_config.kv_cache_groups[group_id].manager_config
            if (
                isinstance(config.params, ChunkedLocalAttentionManager.Params)
                and num_tokens % config.params.attention_chunk_size
            ):
                return False
        return True

    def _probe_cpu_mamba_state(
        self,
        request: "Request",
        max_local_tokens: int,
        min_local_tokens: int = 0,
    ) -> tuple[dict[int, "KVCacheBlock"], int]:
        """Read-only probe of CPU Mamba state in `(min_local_tokens, max_local_tokens]`.

        Intersects across all Mamba groups when there are multiple. Never pins
        blocks or mutates LRU state.
        """
        if max_local_tokens <= min_local_tokens or not self._mamba_group_ids:
            return {}, 0

        sorted_mamba_groups = sorted(self._mamba_group_ids)
        curr_max = max_local_tokens
        found: dict[int, KVCacheBlock] = {}
        while curr_max > min_local_tokens:
            prev_max = curr_max
            found.clear()
            for g in sorted_mamba_groups:
                mgr = self.cpu_coordinator.single_type_managers[g]
                hit_blocks, hit_len = MambaManager.find_longest_cache_hit(
                    block_hashes=request.block_hashes,
                    max_length=curr_max,
                    kv_cache_group_ids=[g],
                    block_pool=self._cpu_pool_for_group(g),
                    block_size=mgr.group_block_size,
                    manager_config=mgr.manager_config,
                    alignment_tokens=mgr.cache_hit_alignment_tokens,
                    dcp_world_size=mgr.dcp_world_size,
                    num_request_tokens=request.num_tokens,
                )
                if hit_len <= min_local_tokens or not hit_blocks[0]:
                    return {}, 0
                found[g] = hit_blocks[0][-1]
                curr_max = hit_len
            if curr_max == prev_max or len(sorted_mamba_groups) == 1:
                return found, curr_max
        return {}, 0

    def peek_num_cached_tokens(
        self, request: "Request", num_computed_tokens: int = 0
    ) -> int:
        """Read-only probe of CPU cache hits beyond `num_computed_tokens`,
        including GPU-Primary + CPU-SSM hybrid assembly when applicable.

        Never pins blocks, mutates LRU order, or updates pending state.
        """
        if request.skip_reading_external_kv:
            return 0
        num_skipped_hashes = num_computed_tokens // self.hash_block_size
        block_hashes = request.block_hashes
        if num_skipped_hashes >= len(block_hashes):
            return 0
        max_hit_len = request.num_tokens - 1 - num_computed_tokens
        if max_hit_len <= 0:
            return 0

        can_probe_cpu_suffix = (
            num_computed_tokens % self.block_size == 0
            and self._is_chunked_local_aligned(num_computed_tokens)
        )
        can_probe_hybrid = (
            self.supports_hybrid_state_assembly and self._gpu_coordinator is not None
        )
        if not can_probe_cpu_suffix and not can_probe_hybrid:
            return 0

        version = self._peek_prefix_cache_version
        if version != self._peek_cache_version:
            self._peek_cache_version = version
            self._peek_cache.clear()
        tail_hash = block_hashes[-1]
        req_id = request.request_id
        cached = self._peek_cache.get(req_id)
        if (
            cached is not None
            and cached[0] == num_computed_tokens
            and cached[1] == request.num_tokens
            and cached[2] == len(block_hashes)
            and cached[3] == tail_hash
        ):
            return cached[4]

        hit_length = 0
        if can_probe_cpu_suffix:
            remaining_hashes = block_hashes[num_skipped_hashes:]
            _, hit_length, _ = self.cpu_coordinator.find_longest_cache_hit(
                remaining_hashes, max_hit_len
            )

        if can_probe_hybrid:
            assert self._gpu_coordinator is not None
            non_mamba_len = (
                self._gpu_coordinator.find_longest_non_mamba_cache_hit_length(
                    block_hashes, request.num_tokens - 1, request.num_tokens
                )
            )
            if non_mamba_len > num_computed_tokens:
                # Region 2: CPU suffix extending past the GPU non-SSM prefix.
                aligned_non_mamba = non_mamba_len - (non_mamba_len % self.block_size)
                non_mamba_tail = non_mamba_len - aligned_non_mamba
                if aligned_non_mamba > num_computed_tokens and (
                    self._is_chunked_local_aligned(aligned_non_mamba)
                ):
                    r2_skip = aligned_non_mamba // self.hash_block_size
                    r2_max = request.num_tokens - 1 - aligned_non_mamba
                    if r2_max > 0 and r2_skip < len(block_hashes):
                        _, r2_hit, _ = self.cpu_coordinator.find_longest_cache_hit(
                            block_hashes[r2_skip:], r2_max
                        )
                        if r2_hit > non_mamba_tail:
                            hit_length = max(
                                hit_length,
                                aligned_non_mamba + r2_hit - num_computed_tokens,
                            )
                # Region 1: GPU non-SSM + CPU SSM state assembly.
                if num_computed_tokens + hit_length < non_mamba_len:
                    _, h_ssm = self._probe_cpu_mamba_state(
                        request,
                        max_local_tokens=non_mamba_len,
                        min_local_tokens=num_computed_tokens,
                    )
                    if h_ssm > num_computed_tokens:
                        hit_length = max(hit_length, h_ssm - num_computed_tokens)

        self._peek_cache[req_id] = (
            num_computed_tokens,
            request.num_tokens,
            len(block_hashes),
            tail_hash,
            hit_length,
        )
        return hit_length

    def _is_ssm_group(self, group_id: int) -> bool:
        return group_id in self._ssm_group_ids

    def _cpu_pool_for_group(self, group_id: int) -> BlockPool:
        if group_id in self._ssm_group_ids:
            assert self.cpu_ssm_block_pool is not None
            return self.cpu_ssm_block_pool
        return self.cpu_block_pool

    def _gpu_pool_for_group(self, group_id: int) -> BlockPool | None:
        if group_id in self._ssm_group_ids:
            return self._gpu_ssm_block_pool
        return self._gpu_block_pool

    def get_loaded_kv_cache_group_ids(
        self, request: "Request"
    ) -> tuple[int, ...] | None:
        if pending := self._pending_ssm_state_hits.get(request.request_id):
            return tuple(sorted(pending[0]))
        return None

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        """Return (num_new_tokens, is_async) from consecutive CPU cache hits."""
        # Pins found CPU blocks so they survive LRU eviction until
        # update_state_after_alloc() consumes them. Any pin from an earlier
        # call on the same request (e.g. retry after a failed allocate_slots)
        # is dropped first.
        if stale := self._pending_cpu_hits.pop(request.request_id, None):
            self._free_pending_cpu_hit(stale)
        self._release_pending_ssm_state_hit(request.request_id)
        self._pending_local_hits.pop(request.request_id, None)

        if request.skip_reading_external_kv:
            return 0, False

        local_tail = getattr(request, "local_prefix_tail_tokens", 0)
        local_hit = num_computed_tokens + local_tail
        if (
            local_hit
            and not self._lazy_mode
            and not self._is_dsv41_encoder_only_prefill
        ):
            # Refreshed at admission: a request waiting for blocks repeats
            # this lookup every step.
            self._pending_local_hits[request.request_id] = local_hit

        if num_computed_tokens % self.block_size != 0:
            # Transfers are whole-block copies, so an external suffix cannot
            # start in the middle of a destination block. When the GPU-side
            # coordinator also serves fine-grained hits, the local prefix can
            # land on a hash boundary that is not a scheduler-block boundary;
            # such a request keeps its local hit and skips the external one.
            logger.warning_once(
                "SimpleCPU external lookup requires scheduler-block-aligned "
                "local tokens, got %d tokens with scheduler block size %d.",
                num_computed_tokens,
                self.block_size,
            )
            return 0, False

        # Suffix-relative chunk boundaries must match absolute token positions.
        for group_id in self.prefix_cacheable_group_ids:
            config = self.cpu_kv_cache_config.kv_cache_groups[group_id].manager_config
            if (
                isinstance(config.params, ChunkedLocalAttentionManager.Params)
                and num_computed_tokens % config.params.attention_chunk_size
            ):
                return 0, False

        # The scheduler replaces a GPU sub-block only for a strictly longer
        # external hit. Skip the lookup when no later hash can be consumed.
        hash_size = self.hash_block_size
        last_hash = min(
            len(request.block_hashes), (request.num_tokens - 1) // hash_size
        )
        if last_hash * hash_size <= local_hit:
            return 0, False
        remaining_hashes = request.block_hashes[num_computed_tokens // hash_size :]
        # Must recompute at least the last token, matching the logic in
        # kv_cache_manager.get_computed_blocks().
        max_hit_len = request.num_tokens - 1 - num_computed_tokens
        cpu_hit_blocks, hit_length, num_uncached = (
            self.cpu_coordinator.find_longest_cache_hit(remaining_hashes, max_hit_len)
        )
        # Pin the junction where a sparse group cut the CPU hit, matching local
        # lookup so recomputation retains and offloads state at the fork point.
        junction = num_computed_tokens + hit_length + num_uncached
        if (
            num_uncached
            and self._sparse_retention
            and junction > request.shared_prefix_boundary
        ):
            request.shared_prefix_boundary = junction

        if hit_length > local_tail:
            if self._maybe_defer_for_lazy_burst(request, cpu_hit_blocks):
                return None, False
            if local_tail:
                if (
                    num_computed_tokens
                    and request.request_id in self._pending_local_hits
                ):
                    self._pending_local_hits[request.request_id] = num_computed_tokens
                else:
                    self._pending_local_hits.pop(request.request_id, None)
            for g, grp in enumerate(cpu_hit_blocks):
                pin_blocks = [blk for blk in grp if not blk.is_null]
                if pin_blocks:
                    self._cpu_pool_for_group(g).touch(pin_blocks)
            self._pending_cpu_hits[request.request_id] = (
                cpu_hit_blocks,
                hit_length,
                num_computed_tokens,
            )
            return hit_length, True
        return 0, False

    def match_divergent_hybrid_state(
        self,
        request: "Request",
        max_local_tokens: int,
        min_local_tokens: int = 0,
    ) -> tuple[int, bool]:
        """Probe CPU Mamba state in `(min_local_tokens, max_local_tokens]` and
        pin found block(s) for hybrid SSM-only assembly."""
        req_id = request.request_id
        self._release_pending_ssm_state_hit(req_id)

        if request.skip_reading_external_kv or not self.supports_hybrid_state_assembly:
            return 0, False

        ssm_blocks, hit_len = self._probe_cpu_mamba_state(
            request, max_local_tokens, min_local_tokens
        )
        if hit_len <= min_local_tokens or not ssm_blocks:
            if req_id in self._pending_local_hits:
                if min_local_tokens > 0:
                    self._pending_local_hits[req_id] = min_local_tokens
                else:
                    self._pending_local_hits.pop(req_id, None)
            return 0, False

        for g, blk in ssm_blocks.items():
            self._cpu_pool_for_group(g).touch([blk])
        self._pending_ssm_state_hits[req_id] = (ssm_blocks, hit_len)
        if req_id in self._pending_local_hits:
            self._pending_local_hits[req_id] = hit_len
        return hit_len, True

    def update_hybrid_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        boundary_tokens: int,
    ) -> None:
        """Schedule an SSM-only async H2D load for hybrid cross-tier assembly."""
        req_id = request.request_id
        self._lazy_burst_defer_walks.pop(req_id, None)
        block_ids_by_group = blocks.get_block_ids()
        num_groups = len(block_ids_by_group)

        if self._tracks_request_stores and req_id not in self._reqs_to_store:
            self._reqs_to_store[req_id] = StoreRequestState(
                request=request,
                block_ids=tuple([] for _ in range(num_groups)),
                num_stored_blocks=[0] * num_groups,
            )

        if (
            self._deprioritize_superseded_ssm
            and self._mamba_group_ids
            and request.shared_prefix_boundary > 0
        ):
            self._protect_ssm_junction(request)

        if num_local_tokens := self._pending_local_hits.pop(req_id, None):
            self._requeue_cpu_prefix(request, num_local_tokens, mark_ssm_hits=True)

        if stale_cpu := self._pending_cpu_hits.pop(req_id, None):
            self._free_pending_cpu_hit(stale_cpu)

        pending = self._pending_ssm_state_hits.pop(req_id, None)
        if pending is None:
            logger.warning(
                "SimpleCPUOffloadScheduler: update_hybrid_state_after_alloc "
                "called for req_id=%s with boundary_tokens=%d but no pending "
                "SSM state hit; skipping load.",
                req_id,
                boundary_tokens,
            )
            return

        ssm_blocks, matched_boundary = pending
        assert boundary_tokens == matched_boundary, (
            f"boundary_tokens={boundary_tokens} != matched={matched_boundary}"
        )

        gpu_block_ids: list[int] = []
        cpu_block_ids: list[int] = []
        cpu_blocks_to_touch: list[KVCacheBlock] = []
        ssm_gpu_block_ids: list[int] = []
        ssm_cpu_block_ids: list[int] = []
        ssm_cpu_blocks_to_touch: list[KVCacheBlock] = []

        for g in sorted(ssm_blocks):
            cpu_blk = ssm_blocks[g]
            if cpu_blk.is_null:
                continue
            self._mark_ssm_prefix_hit(g, cpu_blk)
            g_block_size = self.group_block_sizes[g]
            dst_idx = cdiv(boundary_tokens, g_block_size) - 1
            dst_gpu_bid = block_ids_by_group[g][dst_idx]
            if self._is_ssm_group(g):
                ssm_gpu_block_ids.append(dst_gpu_bid)
                ssm_cpu_block_ids.append(cpu_blk.block_id)
                ssm_cpu_blocks_to_touch.append(cpu_blk)
            else:
                gpu_block_ids.append(dst_gpu_bid)
                cpu_block_ids.append(cpu_blk.block_id)
                cpu_blocks_to_touch.append(cpu_blk)

        if cpu_blocks_to_touch:
            self.cpu_block_pool.touch(cpu_blocks_to_touch)
        if ssm_cpu_blocks_to_touch:
            assert self.cpu_ssm_block_pool is not None
            self.cpu_ssm_block_pool.touch(ssm_cpu_blocks_to_touch)
        self._free_pending_ssm_state_hit(pending)

        if gpu_block_ids:
            assert self._gpu_block_pool is not None
            self._gpu_block_pool.touch(
                [self._gpu_block_pool.blocks[bid] for bid in gpu_block_ids]
            )
        if ssm_gpu_block_ids:
            assert self._gpu_ssm_block_pool is not None
            self._gpu_ssm_block_pool.touch(
                [self._gpu_ssm_block_pool.blocks[bid] for bid in ssm_gpu_block_ids]
            )

        assert self._reqs_to_load.get(req_id) is None
        self._reqs_to_load[req_id] = LoadRequestState(
            request=request,
            transfer_meta=TransferMeta(
                gpu_block_ids,
                cpu_block_ids,
                ssm_gpu_block_ids=ssm_gpu_block_ids,
                ssm_cpu_block_ids=ssm_cpu_block_ids,
            ),
        )
        self.hybrid_ssm_loads += 1

    # TODO(yifan): this API now only matches the suffix part of the prefix cache. A more
    # general API should scan blocks in both GPU and CPU block pool in a single pass.
    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        req_id = request.request_id
        self._lazy_burst_defer_walks.pop(req_id, None)
        block_ids_by_group = blocks.get_block_ids()
        num_groups = len(block_ids_by_group)

        # Store tracking (eager mode, or lazy decoupled SSM boundary handoffs).
        if self._tracks_request_stores and req_id not in self._reqs_to_store:
            self._reqs_to_store[req_id] = StoreRequestState(
                request=request,
                block_ids=tuple([] for _ in range(num_groups)),
                num_stored_blocks=[0] * num_groups,
            )

        # Release any stale hybrid SSM match pin if the scheduler fell back.
        self._release_pending_ssm_state_hit(req_id)

        if (
            self._deprioritize_superseded_ssm
            and self._mamba_group_ids
            and request.shared_prefix_boundary > 0
        ):
            self._protect_ssm_junction(request)

        if num_local_tokens := self._pending_local_hits.pop(req_id, None):
            # Eager CPU is inclusive: a GPU prefix hit also uses the CPU copy,
            # but eager stores skip it, so move it to the MRU end here.
            self._requeue_cpu_prefix(request, num_local_tokens, mark_ssm_hits=True)

        # Pop the CPU hit cached by get_num_new_matched_tokens(). The
        # found blocks were pinned there to survive LRU eviction in the window
        # between get_num_new_matched_tokens() and this matching call.
        pending = self._pending_cpu_hits.pop(req_id, None)

        if num_external_tokens == 0:
            if pending is not None:
                logger.warning(
                    "SimpleCPUOffloadScheduler: update_state_after_alloc "
                    "called for req_id=%s with no external tokens but "
                    "get_num_new_matched_tokens() unexpectedly recorded "
                    "a pending CPU hit; releasing the stale pin.",
                    req_id,
                )
                self._free_pending_cpu_hit(pending)
            return

        if pending is None:
            logger.warning(
                "SimpleCPUOffloadScheduler: update_state_after_alloc called "
                "for req_id=%s with num_external_tokens=%d but no pending "
                "CPU hit from get_num_new_matched_tokens(); skipping load.",
                req_id,
                num_external_tokens,
            )
            return

        cpu_hit_blocks_full, _, num_computed_tokens = pending

        assert num_computed_tokens % self.block_size == 0, (
            "SimpleCPU external loads must start at a scheduler-block boundary"
        )
        # Fine-grained hits are hash-block aligned, not group-block aligned, so
        # the per-group block count below rounds up instead of dividing exactly.
        # Hash alignment is still required: it is what makes the accepted
        # external suffix start on a boundary every group can address.
        assert num_external_tokens % self.hash_block_size == 0, (
            f"num_external_tokens={num_external_tokens} is not aligned to "
            f"hash_block_size={self.hash_block_size}"
        )

        # The scheduler may have accepted fewer blocks than
        # get_num_new_matched_tokens() reported.
        # (e.g. due to token budget in test_partial_gpu_prefix_plus_cpu_load).
        # Take only the leading N blocks per group matching num_external_tokens;
        # the rest will be released along with the temp pin below.
        cpu_hit_blocks: list[list[KVCacheBlock]] = []
        for g in range(num_groups):
            if g not in self.prefix_cacheable_group_ids:
                cpu_hit_blocks.append([])
                continue
            g_block_size = self.group_block_sizes[g]
            n_take_g = cdiv(num_external_tokens, g_block_size)
            cpu_hit_blocks.append(cpu_hit_blocks_full[g][:n_take_g])

        gpu_block_ids: list[int] = []
        cpu_block_ids: list[int] = []
        cpu_blocks_to_touch: list[KVCacheBlock] = []
        ssm_gpu_block_ids: list[int] = []
        ssm_cpu_block_ids: list[int] = []
        ssm_cpu_blocks_to_touch: list[KVCacheBlock] = []

        for g in range(num_groups):
            cpu_blocks_g = cpu_hit_blocks[g]
            n_ext_g = len(cpu_blocks_g)
            if n_ext_g == 0:
                continue

            g_block_size = self.group_block_sizes[g]
            gpu_ext_start = num_computed_tokens // g_block_size
            group_gpu_ids = block_ids_by_group[g]
            is_ssm = self._is_ssm_group(g)

            for i, cpu_blk in enumerate(cpu_blocks_g):
                # Skip null blocks (e.g. sliding window or mamba padding).
                if cpu_blk.is_null:
                    continue
                if g in self._mamba_group_ids:
                    self._mark_ssm_prefix_hit(g, cpu_blk)
                if is_ssm:
                    ssm_gpu_block_ids.append(group_gpu_ids[gpu_ext_start + i])
                    ssm_cpu_block_ids.append(cpu_blk.block_id)
                    ssm_cpu_blocks_to_touch.append(cpu_blk)
                else:
                    gpu_block_ids.append(group_gpu_ids[gpu_ext_start + i])
                    cpu_block_ids.append(cpu_blk.block_id)
                    cpu_blocks_to_touch.append(cpu_blk)

        # Touch CPU blocks to prevent eviction during async load.
        if cpu_blocks_to_touch:
            self.cpu_block_pool.touch(cpu_blocks_to_touch)
        if ssm_cpu_blocks_to_touch:
            assert self.cpu_ssm_block_pool is not None
            self.cpu_ssm_block_pool.touch(ssm_cpu_blocks_to_touch)
        # Release the temporary pin held since get_num_new_matched_tokens().
        self._free_pending_cpu_hit(pending)

        # Touch GPU blocks to prevent freeing during async load
        if gpu_block_ids:
            assert self._gpu_block_pool is not None
            self._gpu_block_pool.touch(
                [self._gpu_block_pool.blocks[bid] for bid in gpu_block_ids]
            )
        if ssm_gpu_block_ids:
            assert self._gpu_ssm_block_pool is not None
            self._gpu_ssm_block_pool.touch(
                [self._gpu_ssm_block_pool.blocks[bid] for bid in ssm_gpu_block_ids]
            )

        assert self._reqs_to_load.get(req_id) is None
        self._reqs_to_load[req_id] = LoadRequestState(
            request=request,
            transfer_meta=TransferMeta(
                gpu_block_ids,
                cpu_block_ids,
                ssm_gpu_block_ids=ssm_gpu_block_ids,
                ssm_cpu_block_ids=ssm_cpu_block_ids,
            ),
        )

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> SimpleCPUOffloadMetadata:
        # --- Stores ---
        store_event = -1
        store_transfer, store_req_ids = self._prepare_store_transfer(scheduler_output)
        store_gpu = store_transfer.gpu_block_ids
        store_cpu = store_transfer.cpu_block_ids
        store_meta = store_transfer.block_meta
        store_ssm_gpu = store_transfer.ssm_gpu_block_ids
        store_ssm_cpu = store_transfer.ssm_cpu_block_ids
        store_ssm_meta = store_transfer.ssm_block_meta
        store_ssm_tips = store_transfer.ssm_store_tips
        for transfer in self._pending_finished_stores.values():
            store_gpu.extend(transfer.gpu_block_ids)
            store_cpu.extend(transfer.cpu_block_ids)
            store_ssm_gpu.extend(transfer.ssm_gpu_block_ids)
            store_ssm_cpu.extend(transfer.ssm_cpu_block_ids)
            if transfer.ssm_store_tips:
                store_ssm_tips.extend(transfer.ssm_store_tips)
            if store_meta is not None:
                assert transfer.block_meta is not None
                store_meta.extend(transfer.block_meta)
            if store_ssm_meta is not None and transfer.ssm_block_meta is not None:
                store_ssm_meta.extend(transfer.ssm_block_meta)
        store_req_ids.extend(self._pending_finished_stores)
        self._pending_finished_stores.clear()

        if store_gpu or store_ssm_gpu:
            store_event = self._store_event_counter
            self._store_event_counter += 1
            if self._lazy_mode:
                self._lazy_store_walk[store_event] = self._lazy_walks
            self._store_event_to_blocks[store_event] = TransferMeta(
                store_gpu,
                store_cpu,
                store_meta,
                ssm_gpu_block_ids=store_ssm_gpu,
                ssm_cpu_block_ids=store_ssm_cpu,
                ssm_block_meta=store_ssm_meta,
                ssm_store_tips=store_ssm_tips,
                ssm_lazy_gpu_block_ids=store_transfer.ssm_lazy_gpu_block_ids,
            )
            if store_req_ids:  # For eager mode only, track req->blocks mapping
                self._store_event_to_reqs[store_event] = store_req_ids
                for req_id in store_req_ids:
                    store_state = self._reqs_to_store.get(req_id)
                    if store_state is not None:
                        store_state.store_events.add(store_event)

        # --- Loads ---
        # Emit one LoadSpec per request sorted shortest-load-first so small
        # CPU hits complete and unblock without waiting behind huge loads.
        pending_loads: list[tuple[int, str, LoadRequestState]] = []
        for req_id, load_state in self._reqs_to_load.items():
            if load_state.load_event is not None:
                continue
            assert load_state.transfer_meta is not None
            num_blocks = len(load_state.transfer_meta.gpu_block_ids) + len(
                load_state.transfer_meta.ssm_gpu_block_ids
            )
            pending_loads.append((num_blocks, req_id, load_state))
        pending_loads.sort(key=lambda item: item[0])

        loads: list[LoadSpec] = []
        for _, req_id, load_state in pending_loads:
            load_event = self._load_event_counter
            self._load_event_counter += 1
            load_state.load_event = load_event
            self._load_event_to_reqs[load_event] = [req_id]
            transfer = load_state.transfer_meta
            loads.append(
                LoadSpec(
                    load_event=load_event,
                    gpu_blocks=list(transfer.gpu_block_ids),
                    cpu_blocks=list(transfer.cpu_block_ids),
                    ssm_gpu_blocks=list(transfer.ssm_gpu_block_ids),
                    ssm_cpu_blocks=list(transfer.ssm_cpu_block_ids),
                )
            )

        result = SimpleCPUOffloadMetadata(
            loads=loads,
            load_event_to_reqs={
                event_idx: list(req_ids)
                for event_idx, req_ids in self._load_event_to_reqs.items()
            },
            store_event=store_event,
            store_gpu_blocks=store_gpu,
            store_cpu_blocks=store_cpu,
            store_ssm_gpu_blocks=store_ssm_gpu,
            store_ssm_cpu_blocks=store_ssm_cpu,
            need_flush=bool(scheduler_output.preempted_req_ids),
        )
        return result

    def _prepare_store_transfer(
        self, scheduler_output: SchedulerOutput
    ) -> tuple[TransferMeta, list[str]]:
        if self._lazy_mode:
            return self._prepare_lazy_store_transfer(scheduler_output)
        return self._prepare_eager_store_transfer(scheduler_output)

    def prepare_store_specs(
        self, scheduler_output: SchedulerOutput
    ) -> tuple[
        list[int],
        list[int],
        list[str],
        list[dict[BlockHashWithGroupId, BlockStoreMeta]] | None,
    ]:
        """Prepare store specs for the store event."""
        transfer, req_ids = self._prepare_store_transfer(scheduler_output)
        return (
            transfer.gpu_block_ids,
            transfer.cpu_block_ids,
            req_ids,
            transfer.block_meta,
        )

    @staticmethod
    def _count_unoffloaded_at_head(
        gpu_pool: BlockPool,
        cpu_pool: BlockPool,
        window: int,
    ) -> int:
        """Count GPU-cached blocks in the leading `window` eviction candidates
        that are not yet cached in `cpu_pool`."""
        at_risk = 0
        for covered, node in enumerate(
            gpu_pool.free_block_queue.iter_blocks_after(None)
        ):
            if covered >= window:
                break
            bhash = node.block_hash
            if (
                bhash is not None
                and not node.is_null
                and cpu_pool.cached_block_hash_to_block.get_one_block(bhash) is None
            ):
                at_risk += 1
        return at_risk

    def _maybe_defer_for_lazy_burst(
        self,
        request: "Request",
        cpu_hit_blocks: tuple[list["KVCacheBlock"], ...],
    ) -> bool:
        """Defer a burst external CPU load by one or more steps when admitting
        it now would evict un-offloaded GPU-only blocks at the LRU head.

        Called from `get_num_new_matched_tokens()` BEFORE `allocate_slots()`
        pops from `free_block_queue`, so `_prepare_lazy_store_transfer()` can
        widen its scan window and offload the at-risk blocks first.
        """
        if not self._lazy_mode or self._gpu_block_pool is None:
            return False

        load_primary = 0
        unpinned_primary = 0
        load_ssm = 0
        unpinned_ssm = 0
        for g, grp in enumerate(cpu_hit_blocks):
            is_ssm = self._is_ssm_group(g)
            for blk in grp:
                if blk.is_null:
                    continue
                if is_ssm:
                    load_ssm += 1
                    if blk.ref_cnt == 0:
                        unpinned_ssm += 1
                else:
                    load_primary += 1
                    if blk.ref_cnt == 0:
                        unpinned_primary += 1

        need_primary_check = load_primary > self._lazy_step_blocks
        need_ssm_check = (
            load_ssm > self._ssm_step_blocks
            and self._gpu_ssm_block_pool is not None
            and self.cpu_ssm_block_pool is not None
        )
        if not need_primary_check and not need_ssm_check:
            self._lazy_burst_defer_walks.pop(request.request_id, None)
            return False

        primary_at_risk = 0
        if need_primary_check:
            in_flight_primary = sum(
                len(t.gpu_block_ids) for t in self._store_event_to_blocks.values()
            )
            if (
                self._gpu_block_pool.get_num_free_blocks() + in_flight_primary
                >= load_primary
            ):
                at_risk = self._count_unoffloaded_at_head(
                    self._gpu_block_pool, self.cpu_block_pool, load_primary
                )
                if (
                    at_risk > 0
                    and self.cpu_block_pool.get_num_free_blocks()
                    >= unpinned_primary + at_risk
                ):
                    primary_at_risk = at_risk

        ssm_at_risk = 0
        if need_ssm_check:
            assert self._gpu_ssm_block_pool is not None
            assert self.cpu_ssm_block_pool is not None
            in_flight_lazy_ssm = sum(
                len(t.ssm_lazy_gpu_block_ids)
                for t in self._store_event_to_blocks.values()
            )
            if (
                self._gpu_ssm_block_pool.get_num_free_blocks() + in_flight_lazy_ssm
                >= load_ssm
            ):
                at_risk = self._count_unoffloaded_at_head(
                    self._gpu_ssm_block_pool, self.cpu_ssm_block_pool, load_ssm
                )
                if (
                    at_risk > 0
                    and self.cpu_ssm_block_pool.get_num_free_blocks()
                    >= unpinned_ssm + at_risk
                ):
                    ssm_at_risk = at_risk

        if primary_at_risk == 0 and ssm_at_risk == 0:
            self._lazy_burst_defer_walks.pop(request.request_id, None)
            return False

        req_id = request.request_id
        first_walk = self._lazy_burst_defer_walks.get(req_id)
        lag = max(self._lazy_store_lags, default=1)
        max_defer_walks = min(8, max(3, lag + 2))
        if first_walk is None:
            self._lazy_burst_defer_walks[req_id] = self._lazy_walks
        elif self._lazy_walks - first_walk >= max_defer_walks:
            self._lazy_burst_defer_walks.pop(req_id, None)
            return False

        # Move this request's CPU hit blocks to the MRU tail so the widened
        # lazy store evicts colder CPU entries instead of this hit.
        for g, grp in enumerate(cpu_hit_blocks):
            blocks = [blk for blk in grp if not blk.is_null]
            if blocks:
                pool = self._cpu_pool_for_group(g)
                pool.touch(blocks)
                pool.free_blocks(reversed(blocks))

        if primary_at_risk > 0:
            self._pending_lazy_burst_demand = max(
                self._pending_lazy_burst_demand, load_primary
            )
        if ssm_at_risk > 0:
            self._pending_lazy_ssm_burst_demand = max(
                self._pending_lazy_ssm_burst_demand, load_ssm
            )
        return True

    @staticmethod
    def _compute_lazy_window(
        target_free: int,
        step_blocks: int,
        burst_demand: int,
        in_flight: int,
        lag: int,
    ) -> int:
        """Compute lazy LRU scan depth covering steady-state lag pipeline and
        burst eviction cushion without double-counting in-flight stores."""
        pipeline_window = (lag + 1) * step_blocks
        cushion_target = max(target_free, burst_demand)
        cushion_window = max(0, cushion_target - in_flight)
        return max(pipeline_window, cushion_window)

    @staticmethod
    def _scan_lazy_pool(
        gpu_pool: BlockPool,
        cpu_pool: BlockPool,
        window: int,
        skip_block_ids: set[int] | None = None,
        max_offload_blocks: int | None = None,
    ) -> tuple[list[int], list[int]]:
        num_cpu_free = cpu_pool.get_num_free_blocks()
        limit = (
            num_cpu_free
            if max_offload_blocks is None
            else min(num_cpu_free, max_offload_blocks)
        )
        gpu_ids: list[int] = []
        for covered, node in enumerate(
            gpu_pool.free_block_queue.iter_blocks_after(None)
        ):
            if covered >= window or len(gpu_ids) >= limit:
                break
            bhash = node.block_hash
            if (
                bhash is not None
                and not node.is_null
                and (skip_block_ids is None or node.block_id not in skip_block_ids)
                and cpu_pool.cached_block_hash_to_block.get_one_block(bhash) is None
            ):
                gpu_ids.append(node.block_id)
        if gpu_ids:
            cpu_blocks = cpu_pool.get_new_blocks(len(gpu_ids))
            cpu_ids = [blk.block_id for blk in cpu_blocks]
            gpu_pool.touch([gpu_pool.blocks[bid] for bid in gpu_ids])
        else:
            cpu_ids = []
        return gpu_ids, cpu_ids

    def _collect_boundary_state_offloads(
        self,
        scheduler_output: SchedulerOutput,
        *,
        ssm_only: bool = False,
        include_meta: bool = False,
    ) -> tuple[
        list[int],
        list[int],
        list[dict[BlockHashWithGroupId, BlockStoreMeta]] | None,
        list[int],
        list[int],
        list[dict[BlockHashWithGroupId, BlockStoreMeta]] | None,
        list[_SSMStoreTip],
        list[str],
    ]:
        """Collect committed Mamba boundary-state handoffs for this step."""
        merged_gpu_block_ids: list[int] = []
        merged_cpu_block_ids: list[int] = []
        merged_ssm_gpu_block_ids: list[int] = []
        merged_ssm_cpu_block_ids: list[int] = []
        merged_ssm_tips: list[_SSMStoreTip] = []
        req_ids: list[str] = []
        merged_block_meta: list[dict[BlockHashWithGroupId, BlockStoreMeta]] | None = (
            [] if include_meta else None
        )
        merged_ssm_block_meta: (
            list[dict[BlockHashWithGroupId, BlockStoreMeta]] | None
        ) = [] if include_meta else None

        gpu_block_pool = self._gpu_block_pool
        if gpu_block_pool is None:
            return (
                merged_gpu_block_ids,
                merged_cpu_block_ids,
                merged_block_meta,
                merged_ssm_gpu_block_ids,
                merged_ssm_cpu_block_ids,
                merged_ssm_block_meta,
                merged_ssm_tips,
                req_ids,
            )
        block_state = scheduler_output.kv_connector_block_state
        boundary_offloads = (
            block_state.boundary_state_offloads if block_state is not None else {}
        )
        if not boundary_offloads:
            return (
                merged_gpu_block_ids,
                merged_cpu_block_ids,
                merged_block_meta,
                merged_ssm_gpu_block_ids,
                merged_ssm_cpu_block_ids,
                merged_ssm_block_meta,
                merged_ssm_tips,
                req_ids,
            )

        cpu_block_pool = self.cpu_block_pool
        in_flight = self._in_flight_store_gpu_blocks
        ssm_in_flight = self._in_flight_store_ssm_gpu_blocks
        num_free = cpu_block_pool.get_num_free_blocks()
        ssm_num_free = (
            self.cpu_ssm_block_pool.get_num_free_blocks()
            if self.cpu_ssm_block_pool is not None
            else 0
        )
        stats = self.boundary_store_stats
        preempted_req_ids = scheduler_output.preempted_req_ids or ()

        for req_id, entries in boundary_offloads.items():
            # The scheduler drains handoffs without filtering by request
            # liveness. A request that finished or was preempted in this step
            # is giving up its blocks, which may already have been reallocated
            # to another request; reading them would publish unrelated KV under
            # a valid hash. Drop conservatively, as the mooncake store does.
            filtered_entries = (
                [e for e in entries if self._is_ssm_group(e[0])]
                if ssm_only
                else entries
            )
            if not filtered_entries:
                continue
            store_state = self._reqs_to_store.get(req_id)
            if (
                store_state is None
                or store_state.finished
                or req_id in preempted_req_ids
                or req_id in scheduler_output.finished_req_ids
            ):
                stats.published += len(filtered_entries)
                stats.dropped_request_gone += len(filtered_entries)
                continue
            scheduled_for_req = False
            for group_id, gpu_block_id, boundary_tokens in filtered_entries:
                stats.published += 1
                is_ssm = self._is_ssm_group(group_id)
                pool_gpu = self._gpu_ssm_block_pool if is_ssm else gpu_block_pool
                pool_cpu = self.cpu_ssm_block_pool if is_ssm else cpu_block_pool
                assert pool_gpu is not None and pool_cpu is not None
                gpu_block = pool_gpu.blocks[gpu_block_id]
                admission = self._classify_store_candidate(gpu_block, ssm=is_ssm)
                if admission is _StoreAdmission.NULL_BLOCK:
                    stats.dropped_null_block += 1
                    continue
                if admission is _StoreAdmission.NOT_HASHED:
                    stats.dropped_not_hashed += 1
                    continue
                if admission is _StoreAdmission.IN_FLIGHT:
                    stats.skipped_in_flight += 1
                    continue
                if admission is _StoreAdmission.ALREADY_CACHED:
                    stats.skipped_already_cached += 1
                    continue
                avail = ssm_num_free if is_ssm else num_free
                if avail <= 0:
                    stats.dropped_cpu_full += 1
                    logger.warning_once(
                        "SimpleCPU dropped a boundary-state handoff because "
                        "the CPU block pool is full; this boundary will not be retried."
                    )
                    continue
                cpu_block = pool_cpu.get_new_blocks(1)[0]
                if is_ssm:
                    merged_ssm_gpu_block_ids.append(gpu_block_id)
                    merged_ssm_cpu_block_ids.append(cpu_block.block_id)
                    if merged_ssm_block_meta is not None:
                        merged_ssm_block_meta.append({})
                    ssm_in_flight.add(gpu_block_id)
                    ssm_num_free -= 1
                else:
                    merged_gpu_block_ids.append(gpu_block_id)
                    merged_cpu_block_ids.append(cpu_block.block_id)
                    if merged_block_meta is not None:
                        merged_block_meta.append({})
                    in_flight.add(gpu_block_id)
                    num_free -= 1
                if (
                    self._deprioritize_superseded_ssm
                    and group_id in self._mamba_group_ids
                ):
                    assert gpu_block.block_hash is not None
                    tip_hash = get_block_hash(gpu_block.block_hash)
                    tip_tokens = gpu_block.block_hash_num_tokens or boundary_tokens
                    hit_hash = self._find_ssm_predecessor(
                        store_state.request, group_id, tip_tokens
                    )
                    junction_hash = self._get_ssm_junction_hash(
                        store_state.request, group_id
                    )
                    in_flight_hashes = self._in_flight_ssm_store_hashes.setdefault(
                        group_id, {}
                    )
                    in_flight_hashes[tip_hash] = in_flight_hashes.get(tip_hash, 0) + 1
                    merged_ssm_tips.append(
                        _SSMStoreTip(
                            group_id=group_id,
                            hit_hash=hit_hash,
                            tip_hash=tip_hash,
                            junction_hash=junction_hash,
                        )
                    )
                pool_gpu.touch([gpu_block])
                stats.stored += 1
                scheduled_for_req = True
            if scheduled_for_req:
                req_ids.append(req_id)

        return (
            merged_gpu_block_ids,
            merged_cpu_block_ids,
            merged_block_meta,
            merged_ssm_gpu_block_ids,
            merged_ssm_cpu_block_ids,
            merged_ssm_block_meta,
            merged_ssm_tips,
            req_ids,
        )

    def _prepare_lazy_store_transfer(
        self, scheduler_output: SchedulerOutput
    ) -> tuple[TransferMeta, list[str]]:
        """Offload cached GPU blocks near eviction across primary and SSM pools.

        When decouple_ssm_kv_pages is active, primary blocks remain purely lazy
        (zero eager primary D2H and zero decode yield_req_data scans), while
        decoupled SSM boundary checkpoints are offloaded eagerly via
        boundary_state_offloads to prevent burst eviction drops and preserve
        tip-chain deprioritization.
        """
        gpu_pool = self._gpu_block_pool
        if gpu_pool is None or self._target_free <= 0:
            return TransferMeta([], []), []

        self._lazy_walks += 1
        lag = max(self._lazy_store_lags, default=1)
        in_flight_primary = sum(
            len(t.gpu_block_ids) for t in self._store_event_to_blocks.values()
        )
        window = self._compute_lazy_window(
            self._target_free,
            self._lazy_step_blocks,
            self._pending_lazy_burst_demand,
            in_flight_primary,
            lag,
        )
        self._pending_lazy_burst_demand = 0
        max_pin = max(self._base_target_free, gpu_pool.get_num_free_blocks() // 2)
        gpu_ids, cpu_ids = self._scan_lazy_pool(
            gpu_pool, self.cpu_block_pool, window, max_offload_blocks=max_pin
        )

        ssm_gpu_ids: list[int] = []
        ssm_cpu_ids: list[int] = []
        ssm_store_tips: list[_SSMStoreTip] = []
        ssm_lazy_gpu_ids: frozenset[int] = frozenset()
        req_ids: list[str] = []
        ssm_burst_demand = self._pending_lazy_ssm_burst_demand
        self._pending_lazy_ssm_burst_demand = 0

        if self._lazy_decoupled_ssm_boundary:
            assert self.cpu_ssm_block_pool is not None
            if self._gpu_ssm_block_pool is not None:
                (
                    _,
                    _,
                    _,
                    boundary_ssm_gpu,
                    boundary_ssm_cpu,
                    _,
                    ssm_store_tips,
                    req_ids,
                ) = self._collect_boundary_state_offloads(
                    scheduler_output,
                    ssm_only=True,
                    include_meta=False,
                )
                ssm_gpu_ids.extend(boundary_ssm_gpu)
                ssm_cpu_ids.extend(boundary_ssm_cpu)
                if self._ssm_target_free > 0:
                    in_flight_lazy_ssm = sum(
                        len(t.ssm_lazy_gpu_block_ids)
                        for t in self._store_event_to_blocks.values()
                    )
                    ssm_window = self._compute_lazy_window(
                        self._ssm_target_free,
                        self._ssm_step_blocks,
                        ssm_burst_demand,
                        in_flight_lazy_ssm,
                        lag,
                    )
                    ssm_max_pin = max(
                        self._base_ssm_target_free,
                        self._gpu_ssm_block_pool.get_num_free_blocks() // 2,
                    )
                    lazy_ssm_gpu, lazy_ssm_cpu = self._scan_lazy_pool(
                        self._gpu_ssm_block_pool,
                        self.cpu_ssm_block_pool,
                        ssm_window,
                        skip_block_ids=self._in_flight_store_ssm_gpu_blocks,
                        max_offload_blocks=ssm_max_pin,
                    )
                    if lazy_ssm_gpu:
                        self._in_flight_store_ssm_gpu_blocks.update(lazy_ssm_gpu)
                        ssm_gpu_ids.extend(lazy_ssm_gpu)
                        ssm_cpu_ids.extend(lazy_ssm_cpu)
                        ssm_lazy_gpu_ids = frozenset(lazy_ssm_gpu)
        elif (
            self._gpu_ssm_block_pool is not None
            and self.cpu_ssm_block_pool is not None
            and self._ssm_target_free > 0
        ):
            in_flight_lazy_ssm = sum(
                len(t.ssm_lazy_gpu_block_ids)
                for t in self._store_event_to_blocks.values()
            )
            ssm_window = self._compute_lazy_window(
                self._ssm_target_free,
                self._ssm_step_blocks,
                ssm_burst_demand,
                in_flight_lazy_ssm,
                lag,
            )
            ssm_max_pin = max(
                self._base_ssm_target_free,
                self._gpu_ssm_block_pool.get_num_free_blocks() // 2,
            )
            ssm_gpu_ids, ssm_cpu_ids = self._scan_lazy_pool(
                self._gpu_ssm_block_pool,
                self.cpu_ssm_block_pool,
                ssm_window,
                max_offload_blocks=ssm_max_pin,
            )
            ssm_lazy_gpu_ids = frozenset(ssm_gpu_ids)

        return (
            TransferMeta(
                gpu_ids,
                cpu_ids,
                ssm_gpu_block_ids=ssm_gpu_ids,
                ssm_cpu_block_ids=ssm_cpu_ids,
                ssm_store_tips=ssm_store_tips,
                ssm_lazy_gpu_block_ids=ssm_lazy_gpu_ids,
            ),
            req_ids,
        )

    def _prepare_eager_store_transfer(
        self, scheduler_output: SchedulerOutput
    ) -> tuple[TransferMeta, list[str]]:
        """Identify newly computed blocks to offload from scheduler requests."""
        gpu_block_pool = self._gpu_block_pool
        if gpu_block_pool is None:
            empty_meta: list[dict[BlockHashWithGroupId, BlockStoreMeta]] | None = (
                [] if self.enable_kv_cache_events else None
            )
            empty_ssm_meta: list[dict[BlockHashWithGroupId, BlockStoreMeta]] | None = (
                [] if self.enable_kv_cache_events else None
            )
            return (
                TransferMeta([], [], empty_meta, ssm_block_meta=empty_ssm_meta),
                [],
            )

        (
            merged_gpu_block_ids,
            merged_cpu_block_ids,
            merged_block_meta,
            merged_ssm_gpu_block_ids,
            merged_ssm_cpu_block_ids,
            merged_ssm_block_meta,
            merged_ssm_tips,
            req_ids,
        ) = self._collect_boundary_state_offloads(
            scheduler_output,
            ssm_only=False,
            include_meta=self.enable_kv_cache_events,
        )

        cpu_block_pool = self.cpu_block_pool
        num_groups = len(self.cpu_kv_cache_config.kv_cache_groups)
        in_flight = self._in_flight_store_gpu_blocks
        preempted_req_ids = scheduler_output.preempted_req_ids or ()

        # Preemption frees the request's blocks. It resumes with a full new
        # block table in its NewRequestData.
        for req_id in preempted_req_ids:
            state = self._reqs_to_store.get(req_id)
            if state is not None:
                state.block_ids = tuple([] for _ in range(num_groups))
                state.num_stored_blocks = [0] * num_groups

        for req_id, block_id_groups, is_full_table in yield_req_data(scheduler_output):
            state = self._reqs_to_store.get(req_id)
            if state is None or state.finished:
                continue

            if is_full_table:
                state.block_ids = tuple([] for _ in range(num_groups))

            if block_id_groups:
                for g in range(min(num_groups, len(block_id_groups))):
                    if block_id_groups[g] is not None:
                        # Accumulate new block IDs.
                        state.block_ids[g].extend(block_id_groups[g])

            num_new_tokens = scheduler_output.num_scheduled_tokens.get(req_id, 0)
            if num_new_tokens == 0:
                continue

            block_ids_by_group = state.block_ids
            if not block_ids_by_group:
                continue

            gpu_block_ids, advanced_per_group, block_meta = (
                self._select_eager_blocks_to_store(state, block_ids_by_group)
            )

            # Batch allocate the CPU destinations.
            n_to_alloc = len(gpu_block_ids)
            if n_to_alloc > 0:
                cpu_blocks_alloc = cpu_block_pool.get_new_blocks(n_to_alloc)
                cpu_block_ids = [blk.block_id for blk in cpu_blocks_alloc]
            else:
                cpu_block_ids = []

            if cpu_block_ids:
                req_ids.append(req_id)
                merged_gpu_block_ids.extend(gpu_block_ids)
                merged_cpu_block_ids.extend(cpu_block_ids)
                in_flight.update(gpu_block_ids)
                if merged_block_meta is not None:
                    assert block_meta is not None
                    merged_block_meta.extend(block_meta)

                # Touch GPU blocks to prevent freeing during async copy
                gpu_block_pool.touch(
                    [gpu_block_pool.blocks[bid] for bid in gpu_block_ids]
                )

                logger.debug(
                    "Request %s: Scheduling store of %d blocks to CPU (%d groups)",
                    req_id,
                    len(cpu_block_ids),
                    num_groups,
                )

            # Advance per-group cursors (includes cached hits + newly stored)
            for g in range(num_groups):
                state.num_stored_blocks[g] += advanced_per_group[g]

        # A request can contribute both boundary and positional blocks to the
        # same event. Completion tracking is set-based, so keep one request ID.
        req_ids = list(dict.fromkeys(req_ids))
        return (
            TransferMeta(
                merged_gpu_block_ids,
                merged_cpu_block_ids,
                merged_block_meta,
                ssm_gpu_block_ids=merged_ssm_gpu_block_ids,
                ssm_cpu_block_ids=merged_ssm_cpu_block_ids,
                ssm_block_meta=merged_ssm_block_meta,
                ssm_store_tips=merged_ssm_tips,
            ),
            req_ids,
        )

    def _cached_gpu_block(
        self, resolved_hashes: "BlockHashList", block_idx: int, group_id: int
    ) -> "KVCacheBlock | None":
        """Return the GPU block still cached under this group's block hash."""
        if block_idx >= len(resolved_hashes):
            return None
        assert self._gpu_block_pool is not None
        blocks = self._gpu_block_pool.get_cached_block(
            resolved_hashes[block_idx], [group_id]
        )
        return blocks[0] if blocks else None

    def _select_eager_blocks_to_store(
        self,
        state: StoreRequestState,
        block_ids_by_group: tuple[list[int], ...],
    ) -> tuple[
        list[int],
        list[int],
        list[dict[BlockHashWithGroupId, BlockStoreMeta]] | None,
    ]:
        """Return confirmed eager blocks, cursor advances, and event metadata."""
        assert self._gpu_block_pool is not None
        gpu_block_ids: list[int] = []
        advanced_per_group = [0] * len(self.cpu_kv_cache_config.kv_cache_groups)
        block_meta: list[dict[BlockHashWithGroupId, BlockStoreMeta]] | None = (
            [] if self.enable_kv_cache_events else None
        )
        request = state.request
        confirmed_tokens = request.num_computed_tokens - request.num_output_placeholders
        # Mimic the GPU KV cache manager's cacheable prefix.
        cacheable_tokens = min(
            self.cpu_coordinator.get_num_cacheable_tokens(confirmed_tokens),
            len(request.block_hashes) * self.hash_block_size,
        )
        num_free = self.cpu_block_pool.get_num_free_blocks()

        for g, group_gpu_ids in enumerate(block_ids_by_group):
            if g not in self.prefix_cacheable_group_ids or self._is_ssm_group(g):
                continue
            if len(gpu_block_ids) >= num_free:
                break
            group_manager = self.cpu_coordinator.single_type_managers[g]
            if not group_manager.has_positionally_stable_blocks:
                continue
            # FIXME (yifan): handle CPU cache eviction, where
            # num_stored_blocks can be stale and omit evicted blocks in
            # the middle of the request.
            group_size = self.group_block_sizes[g]
            ready = min(len(group_gpu_ids), cacheable_tokens // group_size)
            resolved_hashes = resolve_block_hashes(
                request.block_hashes, self.hash_block_size, group_size
            )
            curr_mm_idx = 0
            secondary_mm_idx = 0
            start = state.num_stored_blocks[g]
            for i, gpu_block_id in enumerate(group_gpu_ids[start:ready], start=start):
                gpu_block = self._gpu_block_pool.blocks[gpu_block_id]
                if gpu_block.is_null:
                    # Sliding-window groups null pages that left the window
                    # before the connector sees the block table, but the
                    # retained prefix-cache tail stays hashed in the GPU free
                    # queue; store it from there.
                    recovered = self._cached_gpu_block(resolved_hashes, i, g)
                    if recovered is None:
                        advanced_per_group[g] += 1
                        continue
                    gpu_block = recovered
                    gpu_block_id = gpu_block.block_id
                if (
                    self._classify_store_candidate(gpu_block)
                    is not _StoreAdmission.READY
                ):
                    advanced_per_group[g] += 1
                    continue
                if len(gpu_block_ids) >= num_free:
                    break
                primary_block_hash = gpu_block.block_hash
                assert primary_block_hash is not None
                gpu_block_ids.append(gpu_block_id)
                advanced_per_group[g] += 1
                if block_meta is not None:
                    token_start = i * group_size
                    token_end = token_start + group_size
                    parent_hash = (
                        None
                        if i == 0
                        else maybe_convert_block_hash(resolved_hashes[i - 1])
                    )
                    lora_req = request.lora_request
                    extra_keys, curr_mm_idx = (
                        self.cpu_block_pool.generate_event_extra_keys(
                            request, token_start, token_end, curr_mm_idx
                        )
                    )
                    meta_by_hash = {
                        primary_block_hash: BlockStoreMeta(
                            token_ids=list(
                                request.all_token_ids[token_start:token_end]
                            ),
                            parent_block_hash=parent_hash,
                            lora_id=lora_req.adapter_id if lora_req else None,
                            lora_name=lora_req.name if lora_req else None,
                            extra_keys=extra_keys,
                            lookahead_token_ids=(
                                self.cpu_block_pool.get_lookahead_token_ids(
                                    request, token_end
                                )
                                if self.cpu_block_pool.num_hash_lookahead_tokens
                                else None
                            ),
                        )
                    }
                    first_hash_idx = token_start // self.hash_block_size
                    last_hash_idx = token_end // self.hash_block_size
                    for hash_idx in range(first_hash_idx, last_hash_idx):
                        block_hash = make_block_hash_with_group_id(
                            request.block_hashes[hash_idx], g
                        )
                        if block_hash is None or block_hash == primary_block_hash:
                            continue
                        hash_start = hash_idx * self.hash_block_size
                        hash_end = hash_start + self.hash_block_size
                        secondary_extra_keys, secondary_mm_idx = (
                            self.cpu_block_pool.generate_event_extra_keys(
                                request,
                                hash_start,
                                hash_end,
                                secondary_mm_idx,
                            )
                        )
                        meta_by_hash[block_hash] = BlockStoreMeta(
                            token_ids=request.all_token_ids[hash_start:hash_end],
                            parent_block_hash=(
                                None
                                if hash_idx == 0
                                else maybe_convert_block_hash(
                                    request.block_hashes[hash_idx - 1]
                                )
                            ),
                            lora_id=lora_req.adapter_id if lora_req else None,
                            lora_name=lora_req.name if lora_req else None,
                            extra_keys=secondary_extra_keys,
                            block_size=self.hash_block_size,
                            lookahead_token_ids=(
                                self.cpu_block_pool.get_lookahead_token_ids(
                                    request, hash_end
                                )
                                if self.cpu_block_pool.num_hash_lookahead_tokens
                                else None
                            ),
                        )
                    block_meta.append(meta_by_hash)

        return gpu_block_ids, advanced_per_group, block_meta

    def _classify_store_candidate(
        self, gpu_block: "KVCacheBlock", *, ssm: bool = False
    ) -> _StoreAdmission:
        if gpu_block.is_null:
            return _StoreAdmission.NULL_BLOCK
        if gpu_block.block_hash is None:
            return _StoreAdmission.NOT_HASHED
        in_flight = (
            self._in_flight_store_ssm_gpu_blocks
            if ssm
            else self._in_flight_store_gpu_blocks
        )
        if gpu_block.block_id in in_flight:
            return _StoreAdmission.IN_FLIGHT
        cpu_pool = self.cpu_ssm_block_pool if ssm else self.cpu_block_pool
        assert cpu_pool is not None
        if (
            cpu_pool.cached_block_hash_to_block.get_one_block(gpu_block.block_hash)
            is not None
        ):
            return _StoreAdmission.ALREADY_CACHED
        return _StoreAdmission.READY

    def get_boundary_store_stats(self) -> BoundaryStoreStats:
        return replace(self.boundary_store_stats)

    def get_stats(self) -> SimpleCPUOffloadStats:
        """Drain per-step stats for the connector's stats hooks."""
        stats = SimpleCPUOffloadStats()

        current = self.boundary_store_stats
        for outcome, field_name in OUTCOME_TO_FIELD.items():
            delta = getattr(current, field_name) - getattr(
                self._boundary_stats_snapshot, field_name
            )
            if delta > 0:
                stats.increase_counter(MetricName.SAVE_OUTCOMES, delta, (outcome,))
        self._boundary_stats_snapshot = replace(current)

        if self._interval_load_blocks_completed:
            stats.increase_counter(
                MetricName.LOAD_BLOCKS,
                self._interval_load_blocks_completed,
            )
            self._interval_load_blocks_completed = 0

        stats.set_gauge(
            MetricName.USED_BLOCKS,
            self.num_cpu_blocks - self.cpu_block_pool.get_num_free_blocks(),
        )
        pending = sum(
            len(t.cpu_block_ids) + len(t.ssm_cpu_block_ids)
            for t in (
                *self._store_event_to_blocks.values(),
                *self._pending_finished_stores.values(),
                *self._abandoned_store_event_to_blocks.values(),
            )
        )
        stats.set_gauge(MetricName.PENDING_STORE_BLOCKS, pending)
        stats.set_gauge(MetricName.INFO, 1, self._info_labelvalues)
        return stats

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        """Handle async transfer completions from worker.

        Load completions arrive via finished_recving (real req_ids).
        Store completions arrive via kv_connector_worker_meta as
        per-event worker counts. We accumulate across steps and process
        a store event only when all workers have reported completion.
        """
        # --- Load completions ---
        for req_id in list(connector_output.finished_recving or []):
            completed_blocks = self._cleanup_load_request(req_id)
            if completed_blocks:
                self._interval_load_blocks_completed += completed_blocks

        # --- Store completions ---
        meta = connector_output.kv_connector_worker_meta
        if not isinstance(meta, SimpleCPUOffloadWorkerMetadata):
            return
        for event_idx, count in meta.completed_store_events.items():
            total = self._store_event_pending_counts.get(event_idx, 0) + count
            if total >= self._expected_worker_count:
                self._store_event_pending_counts.pop(event_idx, None)
                self._process_store_event(event_idx)
            else:
                self._store_event_pending_counts[event_idx] = total

    def _process_store_event(self, event_idx: int) -> None:
        """Process a fully-completed store event."""
        transfer = self._store_event_to_blocks.pop(event_idx, None)
        if transfer is None:
            transfer = self._abandoned_store_event_to_blocks.pop(event_idx, None)
            if transfer is None:
                return  # guard stale events from before a reset() call
            self._release_transfer_refs(transfer)
            return

        if not self._lazy_mode:
            self._in_flight_store_gpu_blocks.difference_update(transfer.gpu_block_ids)
        if self._tracks_request_stores:
            self._in_flight_store_ssm_gpu_blocks.difference_update(
                transfer.ssm_gpu_block_ids
            )
        if (
            self._lazy_mode
            and (walk := self._lazy_store_walk.pop(event_idx, None)) is not None
        ):
            self._lazy_store_lags.append(self._lazy_walks - walk)

        if transfer.gpu_block_ids:
            self._process_store_completion(
                transfer.gpu_block_ids,
                transfer.cpu_block_ids,
                transfer.block_meta,
            )
        if transfer.ssm_gpu_block_ids:
            self._process_store_completion(
                transfer.ssm_gpu_block_ids,
                transfer.ssm_cpu_block_ids,
                transfer.ssm_block_meta,
                ssm=True,
                lazy_gpu_block_ids=transfer.ssm_lazy_gpu_block_ids,
            )
        if transfer.ssm_store_tips:
            self._on_ssm_store_completed(transfer.ssm_store_tips)
        logger.debug(
            "Store event %d completed: cached %d primary + %d ssm blocks to CPU",
            event_idx,
            len(transfer.cpu_block_ids),
            len(transfer.ssm_cpu_block_ids),
        )

        # Update per-req store tracking (eager mode and lazy decoupled SSM).
        if self._tracks_request_stores:
            for req_id in self._store_event_to_reqs.pop(event_idx, []):
                state = self._reqs_to_store.get(req_id)
                if state is None:
                    continue
                state.store_events.discard(event_idx)
                if (
                    state.finished
                    and not state.store_events
                    and req_id not in self._pending_finished_stores
                ):
                    if not self._lazy_mode:
                        self._requeue_cpu_prefix(state.request)
                    self._cleanup_store_request(req_id)

    def _process_store_completion(
        self,
        gpu_block_ids: list[int],
        cpu_block_ids: list[int],
        block_meta: list[dict[BlockHashWithGroupId, BlockStoreMeta]] | None = None,
        *,
        ssm: bool = False,
        lazy_gpu_block_ids: frozenset[int] = frozenset(),
    ) -> None:
        """Register copied blocks in the CPU prefix cache and release refs."""
        assert len(cpu_block_ids) == len(gpu_block_ids)
        assert block_meta is None or len(block_meta) == len(gpu_block_ids)

        cpu_pool = self.cpu_ssm_block_pool if ssm else self.cpu_block_pool
        gpu_pool = self._gpu_ssm_block_pool if ssm else self._gpu_block_pool
        assert cpu_pool is not None and gpu_pool is not None
        cpu_blocks = [cpu_pool.blocks[bid] for bid in cpu_block_ids]

        pending_event: _BlockStoredBatch | None = None
        for i, (gpu_block_id, cpu_block) in enumerate(zip(gpu_block_ids, cpu_blocks)):
            gpu_block = gpu_pool.blocks[gpu_block_id]
            primary_hash = gpu_block.block_hash
            assert primary_hash is not None
            cpu_pool._insert_block_hash(
                primary_hash,
                cpu_block,
                num_tokens=gpu_block.block_hash_num_tokens,
            )
            secondary_hashes = gpu_pool.cached_block_hashes_by_block.get(
                gpu_block_id, ()
            )
            for block_hash in secondary_hashes:
                cpu_pool._insert_block_hash(block_hash, cpu_block, num_tokens=None)
            if self.enable_kv_cache_events:
                meta_by_hash = block_meta[i] if block_meta is not None else {}
                primary_group_idx = get_group_id(primary_hash)
                primary_block_size = self.group_block_sizes[primary_group_idx]
                events_to_emit: list[
                    tuple[BlockHashWithGroupId, BlockStoreMeta | None, int]
                ] = [
                    (
                        primary_hash,
                        meta_by_hash.get(primary_hash),
                        primary_block_size,
                    )
                ]
                for secondary_hash in secondary_hashes:
                    secondary_meta = meta_by_hash.get(secondary_hash)
                    events_to_emit.append(
                        (
                            secondary_hash,
                            secondary_meta,
                            secondary_meta.block_size
                            if secondary_meta is not None
                            and secondary_meta.block_size is not None
                            else 0,
                        )
                    )

                for block_hash, meta, event_block_size in events_to_emit:
                    group_idx = get_group_id(block_hash)
                    group = self.cpu_kv_cache_config.kv_cache_groups[group_idx]
                    if meta is not None and len(meta.token_ids) != event_block_size:
                        # token_ids were sliced with a different g_block_size
                        # (e.g. Mamba+DCP where capture uses spec.block_size *
                        # cp_world_size but the event emits spec.block_size * 1).
                        # Emit empty metadata until #49962 fixes the sizing.
                        token_ids: list[int] = []
                        parent_block_hash: ExternalBlockHash | None = None
                        extra_keys: tuple[Any, ...] | None = None
                    else:
                        token_ids = meta.token_ids if meta else []
                        parent_block_hash = meta.parent_block_hash if meta else None
                        extra_keys = meta.extra_keys if meta else None
                    event_hash = maybe_convert_block_hash(get_block_hash(block_hash))
                    lora_id = meta.lora_id if meta else None
                    lora_name = meta.lora_name if meta else None
                    spec_kind = get_kv_cache_kind(
                        group.manager_config, group.distinct_specs
                    ).value
                    sliding_window = getattr(
                        group.manager_config.params, "sliding_window", None
                    )
                    lookahead = (
                        meta.lookahead_token_ids
                        if token_ids
                        and meta is not None
                        and meta.lookahead_token_ids is not None
                        else None
                    )
                    if pending_event is not None and pending_event.can_append(
                        event_hash=event_hash,
                        parent_block_hash=parent_block_hash,
                        token_ids=token_ids,
                        block_size=event_block_size,
                        lora_id=lora_id,
                        lora_name=lora_name,
                        extra_keys=extra_keys,
                        group_idx=group_idx,
                        kv_cache_spec_kind=spec_kind,
                        kv_cache_spec_sliding_window=sliding_window,
                        lookahead=lookahead,
                    ):
                        pending_event.append(event_hash, token_ids, lookahead)
                    else:
                        if pending_event is not None:
                            cpu_pool.kv_event_queue.append(
                                pending_event.build(self.kv_event_medium)
                            )
                        pending_event = _BlockStoredBatch.start(
                            event_hash=event_hash,
                            parent_block_hash=parent_block_hash,
                            token_ids=token_ids,
                            block_size=event_block_size,
                            lora_id=lora_id,
                            lora_name=lora_name,
                            extra_keys=extra_keys,
                            group_idx=group_idx,
                            kv_cache_spec_kind=spec_kind,
                            kv_cache_spec_sliding_window=sliding_window,
                            lookahead=lookahead,
                        )
        if pending_event is not None:
            cpu_pool.kv_event_queue.append(pending_event.build(self.kv_event_medium))

        # Free CPU and GPU blocks' ref counts to turn them into prefix cache.
        # Lazy-scanned stores came from the GPU eviction end; return them there.
        # Boundary-handoff SSM stores are fresh hot checkpoints: return them
        # normally so they stay MRU in GPU SSM.
        cpu_pool.free_blocks(cpu_blocks)
        if ssm and self._lazy_decoupled_ssm_boundary:
            lazy_blocks = [
                gpu_pool.blocks[bid]
                for bid in gpu_block_ids
                if bid in lazy_gpu_block_ids
            ]
            eager_blocks = [
                gpu_pool.blocks[bid]
                for bid in gpu_block_ids
                if bid not in lazy_gpu_block_ids
            ]
            if lazy_blocks:
                gpu_pool.free_blocks(lazy_blocks, evict_first=True)
            if eager_blocks:
                gpu_pool.free_blocks(eager_blocks, evict_first=False)
        else:
            gpu_pool.free_blocks(
                (gpu_pool.blocks[bid] for bid in gpu_block_ids),
                evict_first=self._lazy_mode,
            )

    def _release_transfer_refs(self, transfer: TransferMeta) -> None:
        """Release transfer refs without making copied data cacheable."""
        if transfer.cpu_block_ids:
            cpu_blocks = [
                self.cpu_block_pool.blocks[bid] for bid in transfer.cpu_block_ids
            ]
            self.cpu_block_pool.free_blocks(cpu_blocks)
        if transfer.gpu_block_ids:
            assert self._gpu_block_pool is not None
            self._gpu_block_pool.free_blocks(
                self._gpu_block_pool.blocks[bid] for bid in transfer.gpu_block_ids
            )
        if transfer.ssm_cpu_block_ids:
            assert self.cpu_ssm_block_pool is not None
            self.cpu_ssm_block_pool.free_blocks(
                self.cpu_ssm_block_pool.blocks[bid]
                for bid in transfer.ssm_cpu_block_ids
            )
        if transfer.ssm_gpu_block_ids:
            assert self._gpu_ssm_block_pool is not None
            self._gpu_ssm_block_pool.free_blocks(
                self._gpu_ssm_block_pool.blocks[bid]
                for bid in transfer.ssm_gpu_block_ids
            )

    def has_pending_stores(self) -> bool:
        """Return True if a store transfer is queued or in flight."""
        return bool(
            self._pending_finished_stores
            or self._store_event_to_blocks
            or self._abandoned_store_event_to_blocks
        )

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        """Always returns (False, None). GPU blocks are protected by ref_cnt,
        so the scheduler can free blocks immediately."""
        req_id = request.request_id

        # Release any temp CPU hit pin from get_num_new_matched_tokens() or
        # match_divergent_hybrid_state() if request is canceled or preempted
        # before update_state_after_alloc() / update_hybrid_state_after_alloc().
        pending = self._pending_cpu_hits.pop(req_id, None)
        if pending is not None:
            self._free_pending_cpu_hit(pending)
        self._release_pending_ssm_state_hit(req_id)
        self._pending_local_hits.pop(req_id, None)
        self._peek_cache.pop(req_id, None)
        self._lazy_burst_defer_walks.pop(req_id, None)

        # Handle load: defer cleanup if load is in-flight
        load_state = self._reqs_to_load.get(req_id)
        if load_state is not None:
            if load_state.load_event is not None:
                load_state.finished = True  # Defer: load in-flight
            else:
                self._cleanup_load_request(req_id)

        # Handle store tracking (eager mode and lazy decoupled SSM): defer
        # cleanup while stores are in-flight.
        if self._tracks_request_stores:
            store_state = self._reqs_to_store.get(req_id)
            if store_state is not None:
                if store_state.store_events or req_id in self._pending_finished_stores:
                    store_state.finished = True  # Defer: stores in-flight
                else:
                    if not self._lazy_mode:
                        self._requeue_cpu_prefix(request)
                    self._cleanup_store_request(req_id)

        return False, None

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        self._queue_finished_eager_store(request, block_ids)
        return self.request_finished(request, block_ids=[])

    def _queue_finished_eager_store(
        self, request: "Request", block_ids: tuple[list[int], ...]
    ) -> None:
        """Queue confirmed eager blocks omitted after a request enters decode."""
        if self._lazy_mode:
            return
        state = self._reqs_to_store.get(request.request_id)
        gpu_pool = self._gpu_block_pool
        if state is None or gpu_pool is None:
            return
        gpu_ids, _, block_meta = self._select_eager_blocks_to_store(state, block_ids)
        # A fine-grained hit needs the prompt tail of every group that keys
        # one. There can be several: e.g. under DCP a replicated draft group
        # sits next to the sharded target group, each with its own block size.
        for group_idx in self.prefix_cacheable_group_ids:
            partial_tail = self._find_partial_tail_source(request, block_ids, group_idx)
            if (
                partial_tail is not None
                # Decode tokens can fill the boundary block, in which case the
                # positional scan above already selected it. Appending again
                # would allocate two CPU blocks for one GPU block.
                and partial_tail not in gpu_ids
                and len(gpu_ids) < self.cpu_block_pool.get_num_free_blocks()
            ):
                gpu_ids.append(partial_tail)
                if block_meta is not None:
                    # The block's own hashes are registered at completion, so
                    # no capture is needed here; emit the event without a
                    # payload, as the size-mismatch fallback above already does.
                    block_meta.append({})
        if not gpu_ids:
            return
        cpu_blocks = self.cpu_block_pool.get_new_blocks(len(gpu_ids))
        self._pending_finished_stores[request.request_id] = TransferMeta(
            gpu_ids, [b.block_id for b in cpu_blocks], block_meta
        )
        self._in_flight_store_gpu_blocks.update(gpu_ids)
        gpu_pool.touch([gpu_pool.blocks[bid] for bid in gpu_ids])

    def _find_partial_tail_source(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
        group_idx: int,
    ) -> int | None:
        """Locate one group's prompt-tail block for a fine-grained hit.

        Mirrors `SingleTypeKVCacheManager._cache_partial_prompt_tail`: only the
        final prompt hash boundary is eligible, and boundaries that land on a
        physical block edge are already covered by the positional scan.

        Attention block tables are append-only, so the block is located
        positionally, as the mooncake store and offloading connector also do;
        no new core hand-off is required. The boundary key is registered at
        completion along with the block's other hashes, so nothing has to be
        captured here.

        Groups that never key a prompt tail are filtered by the registered-key
        check below. Prefix-cached Mamba tables are not positional; their tail
        arrives through the boundary-state hand-off instead.
        """
        if not self.cpu_coordinator.enable_partial_hash_hits or self._is_ssm_group(
            group_idx
        ):
            return None
        assert self._gpu_block_pool is not None
        manager = self.cpu_coordinator.single_type_managers[group_idx]
        if not manager.has_positionally_stable_blocks:
            return None
        group_block_size = self.group_block_sizes[group_idx]
        boundary_tokens = min(
            get_reusable_prefix_length(
                request.num_prompt_tokens,
                num_hash_lookahead_tokens=self.cpu_block_pool.num_hash_lookahead_tokens,
                alignment_tokens=self.hash_block_size,
            ),
            len(request.block_hashes) * self.hash_block_size,
        )
        if boundary_tokens == 0 or boundary_tokens > request.num_computed_tokens:
            return None
        if boundary_tokens % group_block_size == 0:
            return None
        block_idx = boundary_tokens // group_block_size
        group_block_ids = block_ids[group_idx]
        if block_idx >= len(group_block_ids):
            return None
        gpu_block_id = group_block_ids[block_idx]
        gpu_block = self._gpu_block_pool.blocks[gpu_block_id]
        if gpu_block.is_null or gpu_block_id in self._in_flight_store_gpu_blocks:
            return None
        hash_idx = boundary_tokens // self.hash_block_size - 1
        if hash_idx >= len(request.block_hashes):
            return None
        block_hash = make_block_hash_with_group_id(
            request.block_hashes[hash_idx], group_idx
        )
        # Only worth copying when the boundary key is actually registered on
        # the source block; completion replays the block's own hashes.
        if (
            gpu_block.block_hash != block_hash
            and block_hash
            not in self._gpu_block_pool.cached_block_hashes_by_block.get(
                gpu_block_id, ()
            )
        ):
            return None
        if self.cpu_block_pool.cached_block_hash_to_block.get_one_block(block_hash):
            return None
        return gpu_block_id

    def _free_pending_cpu_hit(
        self, pending: tuple[tuple[list["KVCacheBlock"], ...], int, int]
    ) -> None:
        """Release the temporary CPU block pin taken in get_num_new_matched_tokens()."""
        cpu_hit_blocks, _hit_length, _num_computed_tokens = pending
        for g, grp in enumerate(cpu_hit_blocks):
            blocks_to_free = [blk for blk in grp if not blk.is_null]
            if blocks_to_free:
                self._cpu_pool_for_group(g).free_blocks(
                    reversed(blocks_to_free)
                )  # tail first

    def _free_pending_ssm_state_hit(
        self, pending: tuple[dict[int, "KVCacheBlock"], int]
    ) -> None:
        """Release temporary CPU SSM pin taken in match_divergent_hybrid_state()."""
        ssm_blocks, _boundary_tokens = pending
        for g, blk in ssm_blocks.items():
            if not blk.is_null:
                self._cpu_pool_for_group(g).free_blocks([blk])

    def _release_pending_ssm_state_hit(self, req_id: str) -> None:
        if stale := self._pending_ssm_state_hits.pop(req_id, None):
            self._free_pending_ssm_state_hit(stale)

    def _cleanup_load_request(self, req_id: str) -> int:
        """Release all load resources for a request.

        Shared between request_finished() and update_connector_output() paths.
        Removes the request from _reqs_to_load, cleans up event mappings,
        and frees CPU/GPU touch refs.

        Returns the number of blocks in the load if it had been issued to
        the worker, else 0 (never-issued loads are not counted as completed
        by the caller).
        """
        state = self._reqs_to_load.pop(req_id, None)
        if state is None:
            state = self._abandoned_reqs_to_load.pop(req_id, None)
        if state is None:
            return 0
        # Remove from load event mapping (only this req, not whole event)
        if state.load_event is not None:
            reqs = self._load_event_to_reqs.get(state.load_event)
            if reqs is not None:
                with contextlib.suppress(ValueError):
                    reqs.remove(req_id)
                if not reqs:
                    self._load_event_to_reqs.pop(state.load_event, None)

        if state.transfer_meta is not None:
            # Free CPU touch refs, tail first
            if state.transfer_meta.cpu_block_ids:
                self.cpu_block_pool.free_blocks(
                    self.cpu_block_pool.blocks[bid]
                    for bid in reversed(state.transfer_meta.cpu_block_ids)
                )
            # Free GPU touch refs
            if state.transfer_meta.gpu_block_ids:
                assert self._gpu_block_pool is not None
                self._gpu_block_pool.free_blocks(
                    self._gpu_block_pool.blocks[bid]
                    for bid in state.transfer_meta.gpu_block_ids
                )
            if state.transfer_meta.ssm_cpu_block_ids:
                assert self.cpu_ssm_block_pool is not None
                self.cpu_ssm_block_pool.free_blocks(
                    self.cpu_ssm_block_pool.blocks[bid]
                    for bid in reversed(state.transfer_meta.ssm_cpu_block_ids)
                )
            if state.transfer_meta.ssm_gpu_block_ids:
                assert self._gpu_ssm_block_pool is not None
                self._gpu_ssm_block_pool.free_blocks(
                    self._gpu_ssm_block_pool.blocks[bid]
                    for bid in state.transfer_meta.ssm_gpu_block_ids
                )

        if state.load_event is None:
            return 0
        return len(state.transfer_meta.gpu_block_ids) + len(
            state.transfer_meta.ssm_gpu_block_ids
        )

    def _requeue_cpu_prefix(
        self,
        request: "Request",
        max_length: int | None = None,
        *,
        mark_ssm_hits: bool = False,
    ) -> None:
        """Requeue the CPU prefix a lookup of `request` would hit as most recent.

        Stores land in prefix order and an admission-time requeue ages while
        the request runs, but a lookup stops at the first missing block. Requeue
        the hit tail first, as the GPU KV cache manager frees blocks, so the
        eviction takes the end of a prefix before its start.
        """
        if max_length is None:
            max_length = len(request.block_hashes) * self.hash_block_size
        hit, _, _ = self.cpu_coordinator.find_longest_cache_hit(
            request.block_hashes, max_length
        )
        for g, grp in enumerate(hit):
            blocks = [blk for blk in grp if not blk.is_null]
            if blocks:
                if mark_ssm_hits and g in self._mamba_group_ids:
                    self._mark_ssm_prefix_hit(g, blocks[-1])
                pool = self._cpu_pool_for_group(g)
                pool.touch(blocks)
                pool.free_blocks(reversed(blocks))

    def _get_ssm_junction_hash(
        self, request: "Request", group_id: int
    ) -> BlockHash | None:
        if request.shared_prefix_boundary <= 0:
            return None
        mgr = self.cpu_coordinator.single_type_managers[group_id]
        align = mgr.cache_hit_alignment_tokens
        j_idx = (
            request.shared_prefix_boundary // align * align // self.hash_block_size - 1
        )
        if 0 <= j_idx < len(request.block_hashes):
            return request.block_hashes[j_idx]
        return None

    def _protect_ssm_junction(self, request: "Request") -> None:
        for group_id in self._mamba_group_ids:
            tips = self._ssm_tips.get(group_id)
            if not tips:
                continue
            junction_hash = self._get_ssm_junction_hash(request, group_id)
            if junction_hash is not None:
                tips.pop(junction_hash, None)

    def _mark_ssm_prefix_hit(self, group_id: int, block: "KVCacheBlock") -> None:
        if (
            not self._deprioritize_superseded_ssm
            or group_id not in self._mamba_group_ids
            or block.block_hash is None
        ):
            return
        tips = self._ssm_tips.get(group_id)
        if not tips:
            return
        block_hash = get_block_hash(block.block_hash)
        if tips.get(block_hash) == _FALLBACK_TIP:
            # Another session hit an already-extended tip: treat as a shared
            # fork so it stays in normal LRU even without storing a new state.
            tips.pop(block_hash, None)

    def _find_ssm_predecessor(
        self, request: "Request", group_id: int, tip_tokens: int
    ) -> BlockHash | None:
        if tip_tokens <= self.hash_block_size:
            return None
        pool_cpu = self._cpu_pool_for_group(group_id)
        in_flight = self._in_flight_ssm_store_hashes.get(group_id)
        if not pool_cpu.cached_block_hash_to_block and not in_flight:
            return None
        tip_idx = min(
            tip_tokens // self.hash_block_size - 1,
            len(request.block_hashes),
        )
        cached = pool_cpu.cached_block_hash_to_block
        for idx in range(tip_idx - 1, -1, -1):
            candidate = request.block_hashes[idx]
            if (in_flight and candidate in in_flight) or cached.get_one_block(
                make_block_hash_with_group_id(candidate, group_id)
            ) is not None:
                return candidate
        return None

    def _on_ssm_store_completed(self, ssm_tips: list[_SSMStoreTip]) -> None:
        for entry in ssm_tips:
            in_flight = self._in_flight_ssm_store_hashes.get(entry.group_id)
            if in_flight is not None:
                cnt = in_flight.get(entry.tip_hash, 0) - 1
                if cnt <= 0:
                    in_flight.pop(entry.tip_hash, None)
                else:
                    in_flight[entry.tip_hash] = cnt
            self._update_ssm_tip_chain(entry)

    def _update_ssm_tip_chain(self, entry: _SSMStoreTip) -> None:
        group_id = entry.group_id
        pool = self._cpu_pool_for_group(group_id)
        gids = [group_id]
        tips = self._ssm_tips.setdefault(group_id, {})

        junction_hash = entry.junction_hash
        if junction_hash is not None:
            tips.pop(junction_hash, None)

        hit_hash = entry.hit_hash
        tip_hash = entry.tip_hash
        if tip_hash in (hit_hash, junction_hash):
            return
        if tip_hash in tips:
            # Concurrent duplicate store of the same prefix: leave in normal LRU.
            tips.pop(tip_hash, None)
            return

        if hit_hash is None or hit_hash not in tips:
            tips[tip_hash] = None
        elif (prev := tips[hit_hash]) == _FALLBACK_TIP:
            # Shared fork point: stop tracking so it stays in normal LRU.
            tips.pop(hit_hash)
            tips[tip_hash] = None
        else:
            tips[hit_hash] = _FALLBACK_TIP
            tips[tip_hash] = hit_hash
            if (
                prev is not None
                and tips.pop(prev, None) is not None
                and (stale := pool.get_cached_block(prev, gids))
            ):
                pool.deprioritize_blocks(stale)

        if len(tips) > pool.num_gpu_blocks:
            self._ssm_tips[group_id] = {
                h: v
                for h, v in tips.items()
                if pool.get_cached_block(h, gids) is not None
            }

    def _cleanup_store_request(self, req_id: str) -> None:
        """Release store metadata for a request.

        Metadata-only cleanup but no block freeing. Job completion handles
        block caching and GPU ref freeing via _process_store_completion().
        """
        state = self._reqs_to_store.pop(req_id, None)
        if state is None:
            return
        for event_idx in list(state.store_events):
            if (reqs := self._store_event_to_reqs.get(event_idx)) is not None:
                with contextlib.suppress(ValueError):
                    reqs.remove(req_id)
                if not reqs:
                    self._store_event_to_reqs.pop(event_idx, None)
        state.store_events.clear()

    def take_events(self) -> Iterable[KVCacheEvent]:
        events = list(self.cpu_block_pool.take_events())
        if self.cpu_ssm_block_pool is not None:
            events.extend(self.cpu_ssm_block_pool.take_events())
        for event in events:
            if isinstance(event, BlockRemoved):
                event.medium = self.kv_event_medium
                event.locality = "LOCAL"
        return events

    def reset(self) -> bool:
        """Abandon pending transfers and reset the CPU cache when safe.

        Worker-side DMA may still be using blocks after reset is requested.
        Keep those block refs pinned until the existing completion path reports
        the transfer finished, then release refs without caching abandoned
        store results.
        """
        for pending in self._pending_cpu_hits.values():
            self._free_pending_cpu_hit(pending)
        self._pending_cpu_hits.clear()
        for pending_ssm in self._pending_ssm_state_hits.values():
            self._free_pending_ssm_state_hit(pending_ssm)
        self._pending_ssm_state_hits.clear()
        self._pending_local_hits.clear()
        self._peek_cache.clear()
        self.hybrid_ssm_loads = 0

        self._abandoned_store_event_to_blocks.update(self._store_event_to_blocks)
        for transfer in self._pending_finished_stores.values():
            self._release_transfer_refs(transfer)
        self._pending_finished_stores.clear()

        self._store_event_to_blocks.clear()
        self._lazy_store_walk.clear()
        self._pending_lazy_burst_demand = 0
        self._pending_lazy_ssm_burst_demand = 0
        self._lazy_burst_defer_walks.clear()
        self._in_flight_store_gpu_blocks.clear()
        self._in_flight_store_ssm_gpu_blocks.clear()
        self._ssm_tips.clear()
        self._in_flight_ssm_store_hashes.clear()

        # Loads that have not been sent to the worker cannot have running DMA.
        # In-flight loads stay pinned and are cleaned up on completion.
        for req_id in list(self._reqs_to_load):
            state = self._reqs_to_load.pop(req_id)
            if state.load_event is None:
                self._reqs_to_load[req_id] = state
                self._cleanup_load_request(req_id)
            else:
                self._abandoned_reqs_to_load[req_id] = state

        self._reqs_to_store.clear()
        self._store_event_to_reqs.clear()
        self._store_event_pending_counts = {
            event_idx: count
            for event_idx, count in self._store_event_pending_counts.items()
            if event_idx in self._abandoned_store_event_to_blocks
        }
        # Seed the fresh counters with outcomes since the last drain so a
        # mid-interval reset() does not drop them from the next report.
        undrained = BoundaryStoreStats(
            **{
                f.name: max(
                    0,
                    getattr(self.boundary_store_stats, f.name)
                    - getattr(self._boundary_stats_snapshot, f.name),
                )
                for f in fields(BoundaryStoreStats)
            }
        )
        self.boundary_store_stats = undrained
        self._boundary_stats_snapshot = BoundaryStoreStats()
        # NOTE: _load_event_counter / _store_event_counter are not
        # reset as they are monotonic and must stay ahead of the workers
        # high-water marks to avoid event index collisions

        if self._abandoned_store_event_to_blocks or self._abandoned_reqs_to_load:
            return False

        ok = self.cpu_block_pool.reset_prefix_cache()
        if self.cpu_ssm_block_pool is not None:
            ok = self.cpu_ssm_block_pool.reset_prefix_cache() and ok
        return ok
