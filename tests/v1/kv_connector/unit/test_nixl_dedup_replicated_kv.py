# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for NIXL TP-replicated KV striping and intra-node fanout."""

from __future__ import annotations

import ctypes
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast

import msgspec
import numpy as np
import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    make_kv_cache_group,
    make_kv_cache_group_from_specs,
)
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker as bw
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector import (
    NixlPullConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlAgentMetadata,
    NixlConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
    NixlPullConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.replicated_dedup import (
    ReplicatedFanoutBackend,
    stripe_block_pair,
    stripe_range,
)
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiddenStateCacheSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayout,
    KVCacheSpec,
    MLAAttentionSpec,
)


class _DummyAttnBackend:
    @staticmethod
    def get_name() -> str:
        return "DUMMY_MLA"

    @staticmethod
    def get_kv_transfer_name() -> str:
        return "DUMMY_MLA"

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        return [MultipleOf(1)]

    @classmethod
    def get_supported_kernel_block_sizes_for_layers(
        cls,
        kv_cache_spec: KVCacheSpec | None,
        layer_names: list[str],
    ) -> list[int | MultipleOf]:
        return cls.get_supported_kernel_block_sizes(kv_cache_spec)


@dataclass
class _FakeTelemetry:
    xferDuration: float
    postDuration: float
    totalBytes: int
    descCount: int


@dataclass
class _SimulatedXfer:
    local_dlist_handle: int
    local_desc_ids: np.ndarray
    remote_dlist_handle: int
    remote_desc_ids: np.ndarray
    total_bytes: int
    desc_count: int
    polls_remaining: int = 0
    fail_state: str | None = None
    executed: bool = False


class SimulatedNixlWrapper:
    """In-memory NIXL wrapper that copies real bytes from strided descriptor tables."""

    def __init__(self, agent_name: str, *_args: Any, **_kwargs: Any) -> None:
        self.agent_name = agent_name
        self._next_dlist_id = 1
        self._next_xfer_id = 1
        self._dlists: dict[int, np.ndarray] = {}
        self._xfers: dict[int, _SimulatedXfer] = {}
        self._remote_agents: dict[bytes, str] = {}
        self.submitted_local_descs: list[np.ndarray] = []
        self.submitted_remote_descs: list[np.ndarray] = []
        self.submitted_bytes: list[int] = []
        self.sent_notifs: list[tuple[str, bytes]] = []
        # Controllable per-handle poll delay / failure injection for tests.
        self.next_polls_before_done: int = 0
        self.next_fail_state: str | None = None

    def get_reg_descs(self, caches_data: Any, memory_type: str) -> list[Any]:
        return list(caches_data)

    def register_memory(self, descs: Any, backends: Any = None) -> None:
        pass

    def deregister_memory(self, descs: Any) -> None:
        pass

    def get_agent_metadata(self) -> bytes:
        return self.agent_name.encode("utf-8")

    def add_remote_agent(self, agent_metadata: bytes) -> str:
        name = agent_metadata.decode("utf-8")
        self._remote_agents[agent_metadata] = name
        return name

    def remove_remote_agent(self, agent_name: str) -> None:
        pass

    def prep_xfer_dlist(
        self, agent_name: str, descs: np.ndarray, mem_type: str | None = None
    ) -> int:
        handle = self._next_dlist_id
        self._next_dlist_id += 1
        self._dlists[handle] = np.array(descs, dtype=np.uint64, copy=True)
        return handle

    def release_dlist_handle(self, handle: int) -> None:
        self._dlists.pop(handle, None)

    @staticmethod
    def _resolve_desc(strided: np.ndarray, desc_id: int) -> tuple[int, int]:
        offset = 0
        for row in strided:
            addr, length, _dev, stride, count = (int(x) for x in row)
            if desc_id < offset + count:
                idx = desc_id - offset
                return addr + idx * stride, length
            offset += count
        raise IndexError(f"desc_id {desc_id} out of range (total={offset})")

    def make_prepped_xfer(
        self,
        op: str,
        local_handle: int,
        local_desc_ids: np.ndarray,
        remote_handle: int,
        remote_desc_ids: np.ndarray,
    ) -> int:
        assert op == "READ"
        local_arr = np.asarray(local_desc_ids, dtype=np.int64).copy()
        remote_arr = np.asarray(remote_desc_ids, dtype=np.int64).copy()
        assert len(local_arr) == len(remote_arr)
        local_strided = self._dlists[local_handle]
        total_bytes = 0
        for d in local_arr.tolist():
            _, length = self._resolve_desc(local_strided, d)
            total_bytes += length

        handle = self._next_xfer_id
        self._next_xfer_id += 1
        self._xfers[handle] = _SimulatedXfer(
            local_dlist_handle=local_handle,
            local_desc_ids=local_arr,
            remote_dlist_handle=remote_handle,
            remote_desc_ids=remote_arr,
            total_bytes=total_bytes,
            desc_count=len(local_arr),
            polls_remaining=self.next_polls_before_done,
            fail_state=self.next_fail_state,
        )
        self.submitted_local_descs.append(local_arr)
        self.submitted_remote_descs.append(remote_arr)
        self.submitted_bytes.append(total_bytes)
        return handle

    def transfer(self, handle: int) -> None:
        xfer = self._xfers[handle]
        if xfer.fail_state is not None:
            return
        local_strided = self._dlists[xfer.local_dlist_handle]
        remote_strided = self._dlists[xfer.remote_dlist_handle]
        for l_id, r_id in zip(
            xfer.local_desc_ids.tolist(), xfer.remote_desc_ids.tolist(), strict=True
        ):
            dst_addr, dst_len = self._resolve_desc(local_strided, l_id)
            src_addr, src_len = self._resolve_desc(remote_strided, r_id)
            assert dst_len == src_len, f"Length mismatch: {dst_len} != {src_len}"
            ctypes.memmove(dst_addr, src_addr, dst_len)
        xfer.executed = True

    def check_xfer_state(self, handle: int) -> str:
        xfer = self._xfers[handle]
        if xfer.polls_remaining > 0:
            xfer.polls_remaining -= 1
            return "PROC"
        if xfer.fail_state is not None:
            return xfer.fail_state
        return "DONE"

    def get_xfer_telemetry(self, handle: int) -> _FakeTelemetry:
        xfer = self._xfers[handle]
        return _FakeTelemetry(
            xferDuration=100.0,
            postDuration=10.0,
            totalBytes=xfer.total_bytes,
            descCount=xfer.desc_count,
        )

    def release_xfer_handle(self, handle: int) -> None:
        self._xfers.pop(handle, None)

    def send_notif(self, agent_name: str, notif_msg: bytes) -> None:
        self.sent_notifs.append((agent_name, notif_msg))

    def get_new_notifs(self) -> dict[str, list[bytes]]:
        return {}

    def check_remote_metadata(self, agent_name: str) -> bool:
        return True


class SimulatedTPFabric:
    """Thread-barrier-backed in-process TP collective fabric for deadlock testing."""

    def __init__(self, world_size: int, timeout_s: float = 5.0) -> None:
        self.world_size = world_size
        self.timeout_s = timeout_s
        self._barrier = threading.Barrier(world_size, timeout=timeout_s)
        self._state_slots: list[torch.Tensor | None] = [None] * world_size
        self._byte_slots: list[torch.Tensor | None] = [None] * world_size
        self._bcast_buf: torch.Tensor | None = None
        self.state_collectives = 0
        self.broadcast_calls = 0
        self.all_gather_calls = 0
        self._lock = threading.Lock()

    def backend_for(self, rank: int) -> ReplicatedFanoutBackend:
        return _SimulatedRankBackend(self, rank)

    def all_gather_states(self, rank: int, local_states: torch.Tensor) -> torch.Tensor:
        self._state_slots[rank] = local_states.clone()
        self._barrier.wait()
        if rank == 0:
            with self._lock:
                self.state_collectives += 1
        stacked = torch.stack(
            [cast(torch.Tensor, s) for s in self._state_slots], dim=0
        ).clone()
        self._barrier.wait()
        return stacked

    def broadcast_bytes(self, rank: int, buf: torch.Tensor, src_rank: int) -> None:
        if rank == src_rank:
            self._bcast_buf = buf.clone()
        self._barrier.wait()
        if rank == 0:
            with self._lock:
                self.broadcast_calls += 1
        assert self._bcast_buf is not None
        if rank != src_rank:
            buf.copy_(self._bcast_buf)
        self._barrier.wait()

    def all_gather_bytes(
        self, rank: int, recv_buf: torch.Tensor, send_buf: torch.Tensor
    ) -> None:
        self._byte_slots[rank] = send_buf.clone()
        self._barrier.wait()
        if rank == 0:
            with self._lock:
                self.all_gather_calls += 1
        for peer in range(self.world_size):
            recv_buf[peer].copy_(cast(torch.Tensor, self._byte_slots[peer]))
        self._barrier.wait()


class _SimulatedRankBackend:
    def __init__(self, fabric: SimulatedTPFabric, rank: int) -> None:
        self._fabric = fabric
        self._rank = rank

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._fabric.world_size

    def all_gather_states(self, local_states: torch.Tensor) -> torch.Tensor:
        return self._fabric.all_gather_states(self._rank, local_states)

    def broadcast_bytes(self, buf: torch.Tensor, src_rank: int) -> None:
        self._fabric.broadcast_bytes(self._rank, buf, src_rank)

    def all_gather_bytes(
        self, recv_buf: torch.Tensor, send_buf: torch.Tensor
    ) -> None:
        self._fabric.all_gather_bytes(self._rank, recv_buf, send_buf)


def _run_all_ranks(
    world_size: int, fn: Callable[[int], Any]
) -> list[Any]:
    with ThreadPoolExecutor(max_workers=world_size) as pool:
        futs = [pool.submit(fn, r) for r in range(world_size)]
        return [f.result(timeout=10.0) for f in futs]


def _make_vllm_config(
    *,
    tp_size: int,
    use_mla: bool = True,
    total_num_kv_heads: int = 1,
    block_size: int = 4,
    kv_role: str = "kv_consumer",
    dcp_size: int = 1,
    pcp_size: int = 1,
    pp_size: int = 1,
    kv_buffer_device: str = "cpu",
    extra_config: dict[str, Any] | None = None,
    uses_dsv41_encoder_only_handoff: bool = False,
) -> Any:
    kv_transfer_config = KVTransferConfig(
        kv_connector="NixlConnector",
        kv_role=kv_role,
        engine_id=f"eng-{kv_role}",
        kv_buffer_device=kv_buffer_device,
        kv_connector_extra_config=extra_config or {},
    )
    model_config = SimpleNamespace(
        model="dummy/dsv41-test",
        dtype=torch.bfloat16,
        use_mla=use_mla,
        enable_sleep_mode=False,
        checkpoint_prepare_on_startup=False,
        runner_type="generate",
        hf_config=SimpleNamespace(hidden_size=5120, hc_mult=4),
        hf_text_config=SimpleNamespace(hidden_size=5120, hc_mult=4),
        get_total_num_kv_heads=lambda: total_num_kv_heads,
        get_head_size=lambda: 64,
        get_total_num_hidden_layers=lambda: 40,
    )
    cache_config = SimpleNamespace(
        block_size=block_size,
        cache_dtype="auto",
        enable_prefix_caching=True,
        get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBHNC,
    )
    parallel_config = SimpleNamespace(
        tensor_parallel_size=tp_size,
        decode_context_parallel_size=dcp_size,
        prefill_context_parallel_size=pcp_size,
        pipeline_parallel_size=pp_size,
    )
    scheduler_config = SimpleNamespace(disable_hybrid_kv_cache_manager=False)
    return SimpleNamespace(
        kv_transfer_config=kv_transfer_config,
        model_config=model_config,
        cache_config=cache_config,
        parallel_config=parallel_config,
        scheduler_config=scheduler_config,
        speculative_config=None,
        num_speculative_tokens=0,
        uses_dsv41_encoder_only_handoff=uses_dsv41_encoder_only_handoff,
    )


def _make_mixed_dsv41_kv_config(
    *,
    num_blocks: int,
    tp_size: int,
    block_size: int = 4,
    main_head_size: int = 64,
    indexer_head_size: int = 16,
    swa_head_size: int = 32,
    comp_head_size: int = 24,
    boundary_canonical_shards: int = 8,
    boundary_row_bytes: int = 32,
) -> KVCacheConfig:
    """Build a 4-group HMA config matching DSv4.1 encoder-only P/D geometry.

    - Group 0 (replicated): Main-KV + Indexer-K (MLAAttentionSpec, max_tp_shards=1)
    - Group 1 (replicated): L0..19 SWA tail (MLAAttentionSpec, SlidingWindowManager)
    - Group 2 (replicated): Compressor ring (AttentionSpec, max_tp_shards=1)
    - Group 3 (TP-sharded): L20 boundary (HiddenStateCacheSpec, max_tp_shards=8)
    """
    main_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=main_head_size,
        dtype=torch.uint8,
    )
    indexer_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=indexer_head_size,
        dtype=torch.uint8,
    )
    swa_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=swa_head_size,
        dtype=torch.uint8,
    )
    comp_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=comp_head_size,
        head_size_v=0,
        dtype=torch.uint8,
    )
    local_shards = max(1, boundary_canonical_shards // tp_size)
    boundary_spec = HiddenStateCacheSpec(
        block_size=block_size,
        num_kv_heads=local_shards,
        max_tp_shards=boundary_canonical_shards,
        head_size=boundary_row_bytes,
        dtype=torch.uint8,
    )
    groups = [
        make_kv_cache_group_from_specs(
            {
                "layers.20.main_kv": main_spec,
                "layers.20.indexer_k": indexer_spec,
            },
            manager_cls=FullAttentionManager,
        ),
        KVCacheGroup.from_layers(
            {
                "layers.0.swa_kv": SlidingWindowManager.layer_config(
                    swa_spec, sliding_window=16
                )
            }
        ),
        make_kv_cache_group(
            ["layers.2.compressor"],
            comp_spec,
            manager_cls=FullAttentionManager,
        ),
        KVCacheGroup.from_layers(
            {
                "layers.20.boundary": SlidingWindowManager.layer_config(
                    boundary_spec, sliding_window=16
                )
            }
        ),
    ]
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )


def _alloc_kv_caches(
    kv_cache_config: KVCacheConfig,
    *,
    num_blocks: int,
    pad_bytes: int = 0,
    fill_seed: int | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Allocate per-layer KV tensors (optionally with inter-block stride padding).

    Returns ``(views, backing_storages)`` where ``views`` are registered with
    NIXL and ``backing_storages`` allow inspecting padding bytes.
    """
    rng = torch.Generator()
    if fill_seed is not None:
        rng.manual_seed(fill_seed)
    views: dict[str, torch.Tensor] = {}
    backings: dict[str, torch.Tensor] = {}
    for group in kv_cache_config.transfer_groups:
        for name, spec in group.kv_cache_specs.items():
            assert isinstance(spec, AttentionSpec)
            page_bytes = spec.page_size_bytes
            stride_bytes = page_bytes + pad_bytes
            raw = torch.zeros((num_blocks, stride_bytes), dtype=torch.uint8)
            if fill_seed is not None:
                raw[:, :page_bytes] = torch.randint(
                    1, 255, (num_blocks, page_bytes), dtype=torch.uint8, generator=rng
                )
            if pad_bytes > 0:
                # Sentinel in padding tail: fanout must never clobber it.
                raw[:, page_bytes:] = 0xAA
            view = torch.as_strided(
                raw,
                (
                    num_blocks,
                    spec.num_heads,
                    spec.block_size,
                    spec.state_content_size_bytes,
                ),
                (
                    stride_bytes,
                    spec.block_size * spec.state_content_size_bytes,
                    spec.state_content_size_bytes,
                    1,
                ),
            )
            views[name] = view
            backings[name] = raw
    return views, backings


def _patch_nixl_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    rank_getter: Callable[[], int],
    world_size_getter: Callable[[], int],
) -> None:
    monkeypatch.setattr(bw, "NixlWrapper", SimulatedNixlWrapper)
    monkeypatch.setattr(bw, "nixl_agent_config", None)
    monkeypatch.setattr(bw, "check_nixl_version", lambda _v: None)
    monkeypatch.setattr(
        bw, "get_current_attn_backends", lambda _cfg: [_DummyAttnBackend]
    )
    monkeypatch.setattr(
        bw,
        "get_current_attn_backends_and_specs",
        lambda _cfg, kv_cfg, _backends: (
            [_DummyAttnBackend],
            [next(iter(kv_cfg.transfer_groups[0].kv_cache_specs.values()))],
            [kv_cfg.transfer_groups[0].layer_names],
        ),
    )
    monkeypatch.setattr(bw, "get_layers_from_vllm_config", lambda *a, **kw: {})
    monkeypatch.setattr(bw, "get_tensor_model_parallel_rank", rank_getter)
    monkeypatch.setattr(bw, "get_tensor_model_parallel_world_size", world_size_getter)
    monkeypatch.setattr(bw.current_platform, "discover_numa_topology", lambda: [])


def _build_pd_cluster(
    monkeypatch: pytest.MonkeyPatch,
    *,
    p_tp_size: int,
    d_tp_size: int,
    num_blocks: int,
    dedup_enabled: bool,
    pad_bytes: int = 0,
    max_chunk_bytes: int = 32 * 1024 * 1024,
    main_head_size: int = 64,
    uses_dsv41_encoder_only_handoff: bool = False,
) -> tuple[
    list[NixlPullConnector],
    list[dict[str, torch.Tensor]],
    list[dict[str, torch.Tensor]],
    list[dict[str, torch.Tensor]],
    SimulatedTPFabric,
]:
    """Build P producer ranks and D consumer ranks with real NIXL handshakes."""
    current_rank = 0
    current_world = p_tp_size
    _patch_nixl_env(
        monkeypatch,
        rank_getter=lambda: current_rank,
        world_size_getter=lambda: current_world,
    )

    p_kv_cfg = _make_mixed_dsv41_kv_config(
        num_blocks=num_blocks,
        tp_size=p_tp_size,
        main_head_size=main_head_size,
    )
    # Build identical replicated data across all P ranks, and distinct
    # canonical boundary shards on each P rank so hetero-TP slicing is verified.
    base_p_views, _ = _alloc_kv_caches(
        p_kv_cfg, num_blocks=num_blocks, pad_bytes=0, fill_seed=12345
    )
    p_metas: list[NixlAgentMetadata] = []
    p_caches_per_rank: list[dict[str, torch.Tensor]] = []
    for p_rank in range(p_tp_size):
        current_rank = p_rank
        current_world = p_tp_size
        p_vllm_cfg = _make_vllm_config(
            tp_size=p_tp_size,
            kv_role="kv_producer",
            uses_dsv41_encoder_only_handoff=uses_dsv41_encoder_only_handoff,
        )
        p_worker = NixlPullConnectorWorker(p_vllm_cfg, "P", p_kv_cfg)
        p_views: dict[str, torch.Tensor] = {}
        for name, tensor in base_p_views.items():
            cloned = tensor.clone()
            if name == "layers.20.boundary":
                # Tag each canonical shard with unique deterministic bytes:
                # shard s = p_rank * local_shards + h.
                local_shards = cloned.shape[1]
                for h in range(local_shards):
                    canonical_shard = p_rank * local_shards + h
                    for b in range(num_blocks):
                        cloned[b, h].fill_((canonical_shard * 19 + b * 7 + 3) % 251 + 1)
            p_views[name] = cloned
        p_worker.register_kv_caches(p_views)
        p_caches_per_rank.append(p_views)
        assert p_worker.xfer_handshake_metadata is not None
        p_meta = msgspec.msgpack.decode(
            p_worker.xfer_handshake_metadata.agent_metadata_bytes,
            type=NixlAgentMetadata,
        )
        p_metas.append(p_meta)

    fabric = SimulatedTPFabric(d_tp_size)
    d_kv_cfg = _make_mixed_dsv41_kv_config(
        num_blocks=num_blocks,
        tp_size=d_tp_size,
        main_head_size=main_head_size,
    )
    d_connectors: list[NixlPullConnector] = []
    d_views_per_rank: list[dict[str, torch.Tensor]] = []
    d_backings_per_rank: list[dict[str, torch.Tensor]] = []

    for d_rank in range(d_tp_size):
        current_rank = d_rank
        current_world = d_tp_size
        extra: dict[str, Any] = {}
        if dedup_enabled:
            extra["nixl_dedup_replicated_kv"] = True
        d_vllm_cfg = _make_vllm_config(
            tp_size=d_tp_size,
            kv_role="kv_consumer",
            extra_config=extra,
            uses_dsv41_encoder_only_handoff=uses_dsv41_encoder_only_handoff,
        )
        conn = NixlPullConnector(d_vllm_cfg, KVConnectorRole.WORKER, d_kv_cfg)
        worker = cast(NixlPullConnectorWorker, conn.connector_worker)
        if worker._dedup_coordinator is not None:
            worker._dedup_coordinator.backend = fabric.backend_for(d_rank)
            worker._dedup_coordinator.max_chunk_bytes = max_chunk_bytes
        d_views, d_backings = _alloc_kv_caches(
            d_kv_cfg, num_blocks=num_blocks, pad_bytes=pad_bytes, fill_seed=None
        )
        conn.register_kv_caches(d_views)

        # Complete handshake with paired P rank(s) directly (no ZMQ socket).
        assert worker.transfer_topo is not None
        target_p_ranks = worker.transfer_topo.handshake_target_ranks(p_tp_size, 1)
        remote_agents: dict[tuple[int, int], str] = {}
        for p_rank in target_p_ranks:
            agent_name = worker.add_remote_agent(
                p_metas[p_rank],
                remote_tp_rank=p_rank,
                remote_tp_size=p_tp_size,
            )
            remote_agents[(0, p_rank)] = agent_name
        worker._remote_agents["P"] = remote_agents
        worker._engine_clock_offset["P"] = 0.0

        d_connectors.append(conn)
        d_views_per_rank.append(d_views)
        d_backings_per_rank.append(d_backings)

    return (
        d_connectors,
        d_views_per_rank,
        d_backings_per_rank,
        p_caches_per_rank,
        fabric,
    )


def _make_recv_meta(
    req_id: str,
    local_block_ids: list[list[int]],
    remote_block_ids: list[list[int]],
    *,
    p_tp_size: int,
    local_num_computed_blocks: tuple[int, ...] = (),
    remote_num_tokens: int | None = None,
) -> NixlConnectorMetadata:
    meta = NixlConnectorMetadata()
    meta.add_new_req_to_recv(
        request_id=req_id,
        local_block_ids=local_block_ids,
        local_num_computed_blocks=local_num_computed_blocks,
        awaiting_kvs=True,
        kv_transfer_params={
            "remote_engine_id": "P",
            "remote_request_id": f"{req_id}-P",
            "remote_host": "127.0.0.1",
            "remote_port": 5557,
            "tp_size": p_tp_size,
            "remote_block_ids": remote_block_ids,
            "remote_num_tokens": remote_num_tokens,
        },
    )
    return meta


@pytest.mark.cpu_test
@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.parametrize("num_blocks", [0, 1, 3, 7, 8, 13, 25])
@pytest.mark.parametrize("rank_offset", [0, 1, 3])
def test_stripe_range_and_pair_edge_cases(
    world_size: int, num_blocks: int, rank_offset: int
) -> None:
    local = [100 + i for i in range(num_blocks)]
    remote = [200 + i for i in range(num_blocks)]

    counts: list[int] = []
    covered_indices: list[int] = []
    reconstructed_pairs: list[tuple[int, int]] = []
    for r in range(world_size):
        start, end = stripe_range(num_blocks, r, world_size, rank_offset)
        assert 0 <= start <= end <= num_blocks
        counts.append(end - start)
        covered_indices.extend(range(start, end))
        s_local, s_remote = stripe_block_pair(local, remote, r, world_size, rank_offset)
        assert s_local == local[start:end]
        assert s_remote == remote[start:end]
        reconstructed_pairs.extend(zip(s_local, s_remote, strict=True))

    assert sorted(covered_indices) == list(range(num_blocks))
    assert len(set(covered_indices)) == num_blocks
    assert max(counts) - min(counts) <= 1
    assert sorted(reconstructed_pairs) == list(zip(local, remote, strict=True))


@pytest.mark.cpu_test
def test_default_off_preserves_exact_descriptors_and_polling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    d_tp = 8
    p_tp = 4
    connectors, d_views, _, p_caches, _ = _build_pd_cluster(
        monkeypatch,
        p_tp_size=p_tp,
        d_tp_size=d_tp,
        num_blocks=32,
        dedup_enabled=False,
    )
    for conn in connectors:
        worker = cast(NixlPullConnectorWorker, conn.connector_worker)
        assert conn.supports_transfer_polling is True
        assert worker.dedup_replicated_kv_enabled is False

    local_ids = [
        list(range(1, 17)),  # 16 main+indexer blocks
        [2, 3, 4],  # 3 swa blocks
        [5],  # 1 compressor block
        [6, 7],  # 2 boundary blocks
    ]
    remote_ids = [
        list(range(10, 26)),
        [11, 12, 13],
        [14],
        [15, 16],
    ]
    for r, conn in enumerate(connectors):
        worker = cast(NixlPullConnectorWorker, conn.connector_worker)
        worker.start_load_kv(
            _make_recv_meta("req-off", local_ids, remote_ids, p_tp_size=p_tp)
        )
        res = worker.get_transfer_results()
        assert res.finished_recving == {"req-off"}
        assert not res.failed_recving
        wrapper = cast(SimulatedNixlWrapper, worker.nixl_wrapper)
        # Every rank pulls all descriptors: 16*2 (main+indexer) + 3 + 1 + 2 = 38.
        assert len(wrapper.submitted_local_descs) == 1
        assert len(wrapper.submitted_local_descs[0]) == 38
        assert torch.equal(
            d_views[r]["layers.20.main_kv"][local_ids[0]],
            p_caches[0]["layers.20.main_kv"][remote_ids[0]],
        )


@pytest.mark.cpu_test
def test_opt_in_mixed_hma_stripes_replicated_leaves_sharded_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    d_tp = 8
    p_tp = 4
    connectors, d_views, _, p_caches, fabric = _build_pd_cluster(
        monkeypatch,
        p_tp_size=p_tp,
        d_tp_size=d_tp,
        num_blocks=40,
        dedup_enabled=True,
    )
    for conn in connectors:
        worker = cast(NixlPullConnectorWorker, conn.connector_worker)
        assert conn.supports_transfer_polling is False
        assert worker.dedup_replicated_kv_enabled is True
        assert worker._replicated_transfer_groups == frozenset({0, 1, 2})

    # Partial prefix cache hit on Group 0: P has 20 blocks, D only needs last 16.
    local_ids = [
        list(range(1, 17)),  # 16 uncached blocks
        [2, 3, 4],  # 3 swa blocks
        [5],  # 1 compressor block
        [6, 7],  # 2 sharded boundary blocks
    ]
    remote_ids = [
        list(range(10, 30)),  # 20 remote blocks (first 4 already cached on D)
        [10, 11, 12, 13],  # 4 remote swa blocks (last 3 needed)
        [14],  # 1 compressor block
        [15, 16],  # 2 boundary blocks
    ]

    def run_rank(r: int) -> tuple[set[str], set[str], int]:
        worker = cast(NixlPullConnectorWorker, connectors[r].connector_worker)
        worker.start_load_kv(
            _make_recv_meta("req-mixed", local_ids, remote_ids, p_tp_size=p_tp)
        )
        res = worker.get_transfer_results()
        stats = worker.get_kv_connector_stats()
        bytes_pulled = sum(stats.data["bytes_transferred"]) if stats else 0
        return res.finished_recving, res.failed_recving, int(bytes_pulled)

    outputs = _run_all_ranks(d_tp, run_rank)
    total_nixl_bytes = 0
    for r, (done, failed, bytes_pulled) in enumerate(outputs):
        assert done == {"req-mixed"}
        assert not failed
        total_nixl_bytes += bytes_pulled

    # Compute exact unique replicated bytes vs sharded boundary bytes:
    # Group 0: 16 blocks * (4*64 + 4*16) = 16 * 320 = 5120 B (pulled ONCE across TP8)
    # Group 1: 3 blocks * (4*32) = 384 B (pulled ONCE across TP8)
    # Group 2: 1 block * (4*24) = 96 B (pulled ONCE across TP8)
    # Group 3 (sharded): 2 blocks * (1*4*32) = 256 B per rank * 8 ranks = 2048 B
    expected_replicated_unique = 16 * (256 + 64) + 3 * 128 + 1 * 96
    expected_sharded_all_ranks = d_tp * (2 * 128)
    expected_total_dedup = expected_replicated_unique + expected_sharded_all_ranks
    baseline_without_dedup = (
        d_tp * expected_replicated_unique + expected_sharded_all_ranks
    )
    assert total_nixl_bytes == expected_total_dedup
    assert total_nixl_bytes < baseline_without_dedup / 4.0

    # Verify byte-identical replicated KV across all 8 ranks (prefix-trimmed suffix!)
    # AND distinct per-rank boundary shards untouched by fanout.
    for r in range(d_tp):
        assert torch.equal(
            d_views[r]["layers.20.main_kv"][local_ids[0]],
            p_caches[0]["layers.20.main_kv"][remote_ids[0][-16:]],
        )
        assert torch.equal(
            d_views[r]["layers.20.indexer_k"][local_ids[0]],
            p_caches[0]["layers.20.indexer_k"][remote_ids[0][-16:]],
        )
        assert torch.equal(
            d_views[r]["layers.0.swa_kv"][local_ids[1]],
            p_caches[0]["layers.0.swa_kv"][remote_ids[1][-3:]],
        )
        assert torch.equal(
            d_views[r]["layers.2.compressor"][local_ids[2]],
            p_caches[0]["layers.2.compressor"][remote_ids[2]],
        )
        p_rank = r * p_tp // d_tp
        head_offset = r % (d_tp // p_tp)
        expected_boundary = p_caches[p_rank]["layers.20.boundary"][
            remote_ids[3], head_offset : head_offset + 1
        ]
        assert torch.equal(
            d_views[r]["layers.20.boundary"][local_ids[3]], expected_boundary
        )

    assert fabric.state_collectives == 1
    assert fabric.all_gather_calls == 1


@pytest.mark.cpu_test
@pytest.mark.parametrize("num_req_blocks", [0, 1, 3, 8, 13])
@pytest.mark.parametrize("pad_bytes", [0, 16])
@pytest.mark.parametrize("small_chunks", [False, True])
def test_multi_rank_end_to_end_fanout_byte_identical_all_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
    num_req_blocks: int,
    pad_bytes: int,
    small_chunks: bool,
) -> None:
    d_tp = 8
    p_tp = 4
    # Use odd main_head_size=13 when pad_bytes==0 and small_chunks==True to also
    # exercise the unaligned uint8 pack/unpack fallback alongside 8-byte int64.
    main_head_size = 13 if (pad_bytes == 0 and small_chunks) else 64
    chunk_bytes = 512 if small_chunks else 32 * 1024 * 1024

    connectors, d_views, d_backings, p_caches, fabric = _build_pd_cluster(
        monkeypatch,
        p_tp_size=p_tp,
        d_tp_size=d_tp,
        num_blocks=32,
        dedup_enabled=True,
        pad_bytes=pad_bytes,
        max_chunk_bytes=chunk_bytes,
        main_head_size=main_head_size,
    )

    local_blocks = list(range(2, 2 + num_req_blocks))
    remote_blocks = list(range(5, 5 + num_req_blocks))
    local_ids = [local_blocks, [], [], []]
    remote_ids = [remote_blocks, [], [], []]

    def run_rank(r: int) -> tuple[set[str], set[str], int]:
        worker = cast(NixlPullConnectorWorker, connectors[r].connector_worker)
        worker.start_load_kv(
            _make_recv_meta("req-edge", local_ids, remote_ids, p_tp_size=p_tp)
        )
        res = worker.get_transfer_results()
        wrapper = cast(SimulatedNixlWrapper, worker.nixl_wrapper)
        return res.finished_recving, res.failed_recving, len(wrapper.sent_notifs)

    outputs = _run_all_ranks(d_tp, run_rank)
    for done, failed, notif_count in outputs:
        assert done == {"req-edge"}
        assert not failed
        # Every rank must notify its paired P rank so P frees blocks cleanly.
        assert notif_count == 1

    # Exact NIXL descriptor reduction: sum across all 8 ranks == 2 * num_req_blocks
    # (1 main_kv + 1 indexer_k per block, pulled once across the TP8 group).
    total_descs = sum(
        len(arr)
        for conn in connectors
        for arr in cast(
            SimulatedNixlWrapper,
            cast(NixlPullConnectorWorker, conn.connector_worker).nixl_wrapper,
        ).submitted_local_descs
    )
    assert total_descs == 2 * num_req_blocks

    if num_req_blocks == 0:
        assert fabric.broadcast_calls == 0
        assert fabric.all_gather_calls == 0
    elif num_req_blocks == 1:
        assert fabric.broadcast_calls >= 1
        assert fabric.all_gather_calls == 0
    else:
        assert fabric.all_gather_calls >= 1

    # Byte-identical KV across all 8 ranks and padding bytes intact.
    for r in range(d_tp):
        if num_req_blocks > 0:
            assert torch.equal(
                d_views[r]["layers.20.main_kv"][local_blocks],
                p_caches[0]["layers.20.main_kv"][remote_blocks],
            )
            assert torch.equal(
                d_views[r]["layers.20.indexer_k"][local_blocks],
                p_caches[0]["layers.20.indexer_k"][remote_blocks],
            )
        if pad_bytes > 0:
            for name in ("layers.20.main_kv", "layers.20.indexer_k"):
                backing = d_backings[r][name]
                page_bytes = backing.shape[1] - pad_bytes
                assert torch.all(backing[:, page_bytes:] == 0xAA)


@pytest.mark.cpu_test
def test_staggered_polling_and_cross_rank_consensus_no_deadlock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    d_tp = 4
    p_tp = 4
    connectors, d_views, _, p_caches, fabric = _build_pd_cluster(
        monkeypatch,
        p_tp_size=p_tp,
        d_tp_size=d_tp,
        num_blocks=24,
        dedup_enabled=True,
    )
    # Ranks finish RDMA on different steps: rank 0 immediately, ranks 1-2 after
    # 1 poll, rank 3 after 2 polls.
    poll_delays = [0, 1, 1, 2]
    for r, delay in enumerate(poll_delays):
        worker = cast(NixlPullConnectorWorker, connectors[r].connector_worker)
        cast(SimulatedNixlWrapper, worker.nixl_wrapper).next_polls_before_done = delay

    local_ids = [list(range(1, 9)), [], [], []]
    remote_ids = [list(range(10, 18)), [], [], []]

    def start_rank(r: int) -> None:
        worker = cast(NixlPullConnectorWorker, connectors[r].connector_worker)
        worker.start_load_kv(
            _make_recv_meta("req-stagger", local_ids, remote_ids, p_tp_size=p_tp)
        )

    _run_all_ranks(d_tp, start_rank)

    # Step 1: rank 0 ready, ranks 1-3 still PROC -> nobody finishes or fans out.
    step1 = _run_all_ranks(
        d_tp,
        lambda r: cast(
            NixlPullConnectorWorker, connectors[r].connector_worker
        ).get_transfer_results(),
    )
    assert all(not res.finished_recving for res in step1)
    assert fabric.all_gather_calls == 0

    # Step 2: ranks 0-2 ready, rank 3 still PROC -> still waiting cleanly.
    step2 = _run_all_ranks(
        d_tp,
        lambda r: cast(
            NixlPullConnectorWorker, connectors[r].connector_worker
        ).get_transfer_results(),
    )
    assert all(not res.finished_recving for res in step2)
    assert fabric.all_gather_calls == 0

    # Step 3: rank 3 completes -> all 4 ranks agree, fan out, and finish together.
    step3 = _run_all_ranks(
        d_tp,
        lambda r: cast(
            NixlPullConnectorWorker, connectors[r].connector_worker
        ).get_transfer_results(),
    )
    for r, res in enumerate(step3):
        assert res.finished_recving == {"req-stagger"}
        assert not res.failed_recving
        worker = cast(NixlPullConnectorWorker, connectors[r].connector_worker)
        assert worker._dedup_coordinator is not None
        assert worker._dedup_coordinator.active_req_count == 0
        assert torch.equal(
            d_views[r]["layers.20.main_kv"][local_ids[0]],
            p_caches[0]["layers.20.main_kv"][remote_ids[0]],
        )
    assert fabric.all_gather_calls == 1

    # Step 4 (idle step): zero active requests -> zero CPU collectives!
    collectives_before = fabric.state_collectives
    step4 = _run_all_ranks(
        d_tp,
        lambda r: cast(
            NixlPullConnectorWorker, connectors[r].connector_worker
        ).get_transfer_results(),
    )
    assert all(not res.finished_recving for res in step4)
    assert fabric.state_collectives == collectives_before


@pytest.mark.cpu_test
@pytest.mark.parametrize("failure_mode", ["xfer_err", "handshake_err"])
def test_single_rank_failure_propagates_cleanly_without_hang(
    monkeypatch: pytest.MonkeyPatch,
    failure_mode: str,
) -> None:
    d_tp = 4
    p_tp = 4
    connectors, _, _, _, fabric = _build_pd_cluster(
        monkeypatch,
        p_tp_size=p_tp,
        d_tp_size=d_tp,
        num_blocks=24,
        dedup_enabled=True,
    )
    local_ids = [list(range(1, 9)), [], [], []]
    remote_ids = [list(range(10, 18)), [], [], []]

    # Rank 3 finishes 1 poll later; rank 2 fails.
    w3 = cast(NixlPullConnectorWorker, connectors[3].connector_worker)
    cast(SimulatedNixlWrapper, w3.nixl_wrapper).next_polls_before_done = 1
    w2 = cast(NixlPullConnectorWorker, connectors[2].connector_worker)
    if failure_mode == "xfer_err":
        cast(SimulatedNixlWrapper, w2.nixl_wrapper).next_fail_state = "ERR"
    else:
        # Simulate a background handshake failure queued on rank 2 only.
        w2._remote_agents.pop("P", None)
        w2._background_nixl_handshake = (  # type: ignore[method-assign]
            lambda req_id, _eid, _meta: w2._failed_recv_reqs.put(req_id)
        )

    _run_all_ranks(
        d_tp,
        lambda r: cast(
            NixlPullConnectorWorker, connectors[r].connector_worker
        ).start_load_kv(
            _make_recv_meta("req-fail", local_ids, remote_ids, p_tp_size=p_tp)
        ),
    )

    # Step 1: rank 3 still has active DMA ("PROC"), so nobody reports failure
    # prematurely (prevents scheduler from reusing blocks while DMA is in-flight).
    step1 = _run_all_ranks(
        d_tp,
        lambda r: cast(
            NixlPullConnectorWorker, connectors[r].connector_worker
        ).get_transfer_results(),
    )
    assert all(not res.finished_recving and not res.failed_recving for res in step1)
    assert fabric.all_gather_calls == 0

    # Step 2: rank 3 finishes DMA -> all 4 ranks report failure cleanly, no fanout,
    # no leaked metadata or pending notifications.
    step2 = _run_all_ranks(
        d_tp,
        lambda r: cast(
            NixlPullConnectorWorker, connectors[r].connector_worker
        ).get_transfer_results(),
    )
    for r, res in enumerate(step2):
        assert res.finished_recving == {"req-fail"}
        assert res.failed_recving == {"req-fail"}
        worker = cast(NixlPullConnectorWorker, connectors[r].connector_worker)
        assert not worker._recving_metadata
        assert not worker._pending_recv_notifs
        assert worker._dedup_coordinator is not None
        assert worker._dedup_coordinator.active_req_count == 0
        wrapper = cast(SimulatedNixlWrapper, worker.nixl_wrapper)
        assert not wrapper.sent_notifs

    assert fabric.all_gather_calls == 0
    assert fabric.broadcast_calls == 0


@pytest.mark.cpu_test
def test_dsv41_encoder_only_swa_and_boundary_mixed_dedup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DSv4.1 encoder-only handoff alignment + dedup + sharded boundary."""
    d_tp = 8
    p_tp = 4
    connectors, d_views, _, p_caches, fabric = _build_pd_cluster(
        monkeypatch,
        p_tp_size=p_tp,
        d_tp_size=d_tp,
        num_blocks=32,
        dedup_enabled=True,
        uses_dsv41_encoder_only_handoff=True,
    )

    # P produced 14 global blocks (including a discarded final partial block),
    # D already cached 2 blocks locally and needs global blocks [2:13] (11 blocks),
    # SWA tail last 3 blocks, compressor 1 block, and L20 boundary tail 2 blocks.
    local_ids = [
        list(range(1, 12)),  # 11 blocks -> matches remote[2:13]
        [2, 3, 4],  # 3 SWA blocks -> matches remote[-3:]
        [5],  # 1 compressor block -> matches remote[0:1]
        [6, 7],  # 2 boundary blocks (TP-sharded) -> matches remote[-2:]
    ]
    remote_ids = [
        list(range(10, 24)),  # 14 blocks (0..1 cached, 2..12 pulled, 13 discarded)
        [10, 11, 12, 13, 14],  # 5 SWA blocks (last 3 pulled)
        [15, 16],  # 2 compressor blocks (0..1 -> index 0 pulled)
        [17, 18, 19],  # 3 boundary blocks (last 2 pulled)
    ]

    def run_rank(r: int) -> tuple[set[str], set[str]]:
        worker = cast(NixlPullConnectorWorker, connectors[r].connector_worker)
        worker.start_load_kv(
            _make_recv_meta(
                "req-enc",
                local_ids,
                remote_ids,
                p_tp_size=p_tp,
                local_num_computed_blocks=(2, 0, 0, 0),
                remote_num_tokens=54,
            )
        )
        res = worker.get_transfer_results()
        return res.finished_recving, res.failed_recving

    outputs = _run_all_ranks(d_tp, run_rank)
    assert all(done == {"req-enc"} and not failed for done, failed in outputs)
    assert fabric.all_gather_calls == 1

    for r in range(d_tp):
        assert torch.equal(
            d_views[r]["layers.20.main_kv"][local_ids[0]],
            p_caches[0]["layers.20.main_kv"][remote_ids[0][2:13]],
        )
        assert torch.equal(
            d_views[r]["layers.20.indexer_k"][local_ids[0]],
            p_caches[0]["layers.20.indexer_k"][remote_ids[0][2:13]],
        )
        assert torch.equal(
            d_views[r]["layers.0.swa_kv"][local_ids[1]],
            p_caches[0]["layers.0.swa_kv"][remote_ids[1][-3:]],
        )
        assert torch.equal(
            d_views[r]["layers.2.compressor"][local_ids[2]],
            p_caches[0]["layers.2.compressor"][remote_ids[2][0:1]],
        )
        p_rank = r * p_tp // d_tp
        head_offset = r % (d_tp // p_tp)
        assert torch.equal(
            d_views[r]["layers.20.boundary"][local_ids[3]],
            p_caches[p_rank]["layers.20.boundary"][
                remote_ids[3][-2:], head_offset : head_offset + 1
            ],
        )


@pytest.mark.cpu_test
def test_config_guards_and_sleep_shutdown_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rank = 0
    world = 1
    _patch_nixl_env(
        monkeypatch, rank_getter=lambda: rank, world_size_getter=lambda: world
    )

    kv_cfg_tp1 = _make_mixed_dsv41_kv_config(num_blocks=8, tp_size=1)
    # TP=1 -> dedup automatically inactive, polling stays True.
    conn_tp1 = NixlPullConnector(
        _make_vllm_config(tp_size=1, extra_config={"nixl_dedup_replicated_kv": True}),
        KVConnectorRole.WORKER,
        kv_cfg_tp1,
    )
    assert conn_tp1.supports_transfer_polling is True
    worker_tp1 = cast(NixlPullConnectorWorker, conn_tp1.connector_worker)
    assert not worker_tp1.dedup_replicated_kv_enabled

    # Producer role -> dedup inactive, polling stays True.
    world = 4
    kv_cfg_tp4 = _make_mixed_dsv41_kv_config(num_blocks=8, tp_size=4)
    conn_prod = NixlPullConnector(
        _make_vllm_config(
            tp_size=4,
            kv_role="kv_producer",
            extra_config={"nixl_dedup_replicated_kv": True},
        ),
        KVConnectorRole.WORKER,
        kv_cfg_tp4,
    )
    assert conn_prod.supports_transfer_polling is True

    # DCP > 1 -> dedup inactive.
    conn_dcp = NixlPullConnector(
        _make_vllm_config(
            tp_size=4,
            dcp_size=2,
            extra_config={"nixl_dedup_replicated_kv": True},
        ),
        KVConnectorRole.WORKER,
        kv_cfg_tp4,
    )
    assert conn_dcp.supports_transfer_polling is True

    # Pure GQA (no replicated regions) -> auto-disabled in register_kv_caches.
    gqa_spec = AttentionSpec(
        block_size=4, num_kv_heads=2, head_size=16, dtype=torch.uint8
    )
    gqa_cfg = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[make_kv_cache_group(["layers.0.attn"], gqa_spec)],
    )
    conn_gqa = NixlPullConnector(
        _make_vllm_config(
            tp_size=4,
            use_mla=False,
            total_num_kv_heads=8,
            extra_config={"nixl_dedup_replicated_kv": True},
        ),
        KVConnectorRole.WORKER,
        gqa_cfg,
    )
    gqa_views, _ = _alloc_kv_caches(gqa_cfg, num_blocks=8)
    conn_gqa.register_kv_caches(gqa_views)
    assert conn_gqa.supports_transfer_polling is True

    # Invalid extra config values raise ValueError.
    with pytest.raises(ValueError, match="nixl_dedup_replicated_kv"):
        NixlPullConnector(
            _make_vllm_config(
                tp_size=4, extra_config={"nixl_dedup_replicated_kv": "maybe"}
            ),
            KVConnectorRole.WORKER,
            kv_cfg_tp4,
        )
    with pytest.raises(ValueError, match="nixl_dedup_fanout_chunk_mb"):
        NixlPullConnector(
            _make_vllm_config(
                tp_size=4,
                extra_config={
                    "nixl_dedup_replicated_kv": True,
                    "nixl_dedup_fanout_chunk_mb": 0,
                },
            ),
            KVConnectorRole.WORKER,
            kv_cfg_tp4,
        )

    # Sleep unregister/restore + shutdown clear and rebuild region views cleanly.
    conn_active = NixlPullConnector(
        _make_vllm_config(tp_size=4, extra_config={"nixl_dedup_replicated_kv": True}),
        KVConnectorRole.WORKER,
        kv_cfg_tp4,
    )
    views, _ = _alloc_kv_caches(kv_cfg_tp4, num_blocks=8)
    conn_active.register_kv_caches(views)
    worker = cast(NixlPullConnectorWorker, conn_active.connector_worker)
    assert worker._dedup_coordinator is not None
    assert len(worker._dedup_coordinator._region_views) == worker.num_regions
    conn_active.unregister_kv_caches()
    assert worker._dedup_coordinator._region_views == []
    conn_active.restore_kv_caches()
    assert len(worker._dedup_coordinator._region_views) == worker.num_regions
    conn_active.shutdown()
    assert worker._dedup_coordinator._region_views == []
    assert worker._dedup_coordinator.active_req_count == 0
