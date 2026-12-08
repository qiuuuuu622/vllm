# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP-replicated KV block striping and intra-node fanout for NIXL pull loads."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import torch
import torch.distributed as dist

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import ReqId
from vllm.distributed.parallel_state import GroupCoordinator, get_tp_group
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import async_tensor_h2d

logger = init_logger(__name__)

# Per-request local completion states exchanged during TP consensus.
_STATE_IN_PROGRESS: int = 0
_STATE_DONE_NO_FANOUT: int = 1
_STATE_DONE_FANOUT: int = 2
_STATE_FAILED: int = 3

DEFAULT_FANOUT_CHUNK_MB: int = 32


def stripe_range(
    num_blocks: int,
    rank: int,
    world_size: int,
    rank_offset: int = 0,
) -> tuple[int, int]:
    """Return the contiguous ``[start, end)`` block slice owned by ``rank``.

    Balances ``num_blocks`` across ``world_size`` ranks in contiguous chunks
    whose lengths differ by at most one, rotated by ``rank_offset`` so small
    groups (``num_blocks < world_size``) spread across distinct TP ranks.
    """
    if num_blocks <= 0 or world_size <= 1:
        return 0, max(num_blocks, 0)
    slot = (rank - rank_offset) % world_size
    q, rem = divmod(num_blocks, world_size)
    count = q + (1 if slot < rem else 0)
    start = slot * q + min(slot, rem)
    return start, start + count


def stripe_block_pair(
    local_blocks: Sequence[int],
    remote_blocks: Sequence[int],
    rank: int,
    world_size: int,
    rank_offset: int = 0,
) -> tuple[list[int], list[int]]:
    """Return ``rank``'s contiguous slice of paired local and remote blocks."""
    assert len(local_blocks) == len(remote_blocks), (
        f"Paired block lists must have equal length: "
        f"local={len(local_blocks)}, remote={len(remote_blocks)}"
    )
    start, end = stripe_range(len(local_blocks), rank, world_size, rank_offset)
    return list(local_blocks[start:end]), list(remote_blocks[start:end])


@dataclass(frozen=True, slots=True)
class FanoutEntry:
    """One replicated KV region and its full (unstriped) local physical blocks."""

    region_idx: int
    block_ids: tuple[int, ...]
    rank_offset: int = 0


@dataclass(frozen=True, slots=True)
class FanoutPlan:
    """All replicated region transfers that require intra-node fanout."""

    entries: tuple[FanoutEntry, ...]


@dataclass(slots=True)
class ConsensusResult:
    """Requests finalized across all Decode TP ranks in one step."""

    done_recving: set[ReqId]
    failed_recving: set[ReqId]
    fanout_reqs: list[ReqId]


class ReplicatedFanoutBackend(Protocol):
    """Collective transport for cross-rank consensus and intra-node KV fanout."""

    @property
    def rank(self) -> int: ...

    @property
    def world_size(self) -> int: ...

    def all_gather_states(self, local_states: torch.Tensor) -> torch.Tensor: ...

    def broadcast_bytes(self, buf: torch.Tensor, src_rank: int) -> None: ...

    def all_gather_bytes(
        self, recv_buf: torch.Tensor, send_buf: torch.Tensor
    ) -> None: ...


class TPGroupFanoutBackend:
    """Production backend backed by vLLM's local TP ``GroupCoordinator``."""

    def __init__(
        self,
        tp_rank: int,
        tp_size: int,
        tp_group: GroupCoordinator | None = None,
    ) -> None:
        self._rank = tp_rank
        self._world_size = tp_size
        self._tp_group = tp_group

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    def _group(self) -> GroupCoordinator:
        if self._tp_group is None:
            self._tp_group = get_tp_group()
        return self._tp_group

    def all_gather_states(self, local_states: torch.Tensor) -> torch.Tensor:
        group = self._group()
        gathered = [torch.empty_like(local_states) for _ in range(group.world_size)]
        dist.all_gather(gathered, local_states, group=group.cpu_group)
        return torch.stack(gathered, dim=0)

    def broadcast_bytes(self, buf: torch.Tensor, src_rank: int) -> None:
        self._group().broadcast(buf, src=src_rank)

    def all_gather_bytes(
        self, recv_buf: torch.Tensor, send_buf: torch.Tensor
    ) -> None:
        group = self._group()
        if recv_buf.device.type == "cpu":
            chunks = list(recv_buf.unbind(0))
            dist.all_gather(chunks, send_buf, group=group.device_group)
            return
        if group.device_communicator is not None:
            group.all_gather_into(recv_buf.view(-1), send_buf)
        else:
            dist.all_gather_into_tensor(
                recv_buf.view(-1), send_buf, group=group.device_group
            )


@dataclass(frozen=True, slots=True)
class _RegionView:
    """2D byte (and optional int64) view over one registered NIXL KV region."""

    u8: torch.Tensor
    i64: torch.Tensor | None
    block_len: int


def build_region_views(
    device_kv_caches: Mapping[str, torch.Tensor],
    region_names: Sequence[str],
    base_addrs: Sequence[int],
    region_num_blocks: Sequence[int],
    block_lens: Sequence[int],
    block_strides: Sequence[int],
) -> list[_RegionView | None]:
    """Build 2D block views matching each registered NIXL region descriptor."""
    views: list[_RegionView | None] = []
    for name, base_addr, num_blocks, block_len, block_stride in zip(
        region_names,
        base_addrs,
        region_num_blocks,
        block_lens,
        block_strides,
        strict=True,
    ):
        cache = device_kv_caches.get(name)
        if cache is None or cache.device.type == "meta" or block_len <= 0:
            views.append(None)
            continue
        storage = cache.untyped_storage()
        storage_ptr = storage.data_ptr()
        byte_offset = base_addr - storage_ptr
        if byte_offset < 0:
            views.append(None)
            continue
        u8_view = torch.empty(0, dtype=torch.uint8, device=cache.device).set_(
            storage,
            byte_offset,
            (num_blocks, block_len),
            (block_stride, 1),
        )
        i64_view: torch.Tensor | None = None
        if (
            storage_ptr % 8 == 0
            and byte_offset % 8 == 0
            and block_len % 8 == 0
            and block_stride % 8 == 0
        ):
            i64_view = torch.empty(0, dtype=torch.int64, device=cache.device).set_(
                storage,
                byte_offset // 8,
                (num_blocks, block_len // 8),
                (block_stride // 8, 1),
            )
        views.append(_RegionView(u8=u8_view, i64=i64_view, block_len=block_len))
    return views


_ChunkItem = tuple[int, int, tuple[int, ...]]


def _plan_fanout_rounds(
    entries: Sequence[FanoutEntry],
    block_lens: Sequence[int],
    world_size: int,
    max_chunk_bytes: int,
) -> list[list[list[_ChunkItem]]]:
    """Deterministically pack owned replicated blocks into bounded rounds."""
    queues: list[deque[_ChunkItem]] = [deque() for _ in range(world_size)]
    max_single_block = 0
    for entry in entries:
        n_blocks = len(entry.block_ids)
        if n_blocks == 0:
            continue
        block_len = block_lens[entry.region_idx]
        if block_len <= 0:
            continue
        if block_len > max_single_block:
            max_single_block = block_len
        for rank in range(world_size):
            start, end = stripe_range(n_blocks, rank, world_size, entry.rank_offset)
            if end > start:
                queues[rank].append(
                    (entry.region_idx, block_len, entry.block_ids[start:end])
                )

    if max_single_block == 0:
        return []

    per_rank_budget = max(max_single_block, max_chunk_bytes // max(world_size, 1))
    rounds: list[list[list[_ChunkItem]]] = []
    while any(queues):
        round_items: list[list[_ChunkItem]] = [[] for _ in range(world_size)]
        for rank in range(world_size):
            used = 0
            q = queues[rank]
            while q:
                region_idx, block_len, blocks = q[0]
                total_bytes = len(blocks) * block_len
                if used + total_bytes <= per_rank_budget:
                    q.popleft()
                    round_items[rank].append((region_idx, block_len, blocks))
                    used += total_bytes
                else:
                    avail = per_rank_budget - used
                    take = avail // block_len
                    if take == 0:
                        if used == 0:
                            take = 1
                        else:
                            break
                    q[0] = (region_idx, block_len, blocks[take:])
                    round_items[rank].append((region_idx, block_len, blocks[:take]))
                    used += take * block_len
                    break
        rounds.append(round_items)
    return rounds


def _make_index_tensor(blocks: Sequence[int], device: torch.device) -> torch.Tensor:
    if device.type == "cpu":
        return torch.tensor(blocks, dtype=torch.long, device=device)
    return async_tensor_h2d(list(blocks), device, torch.long)


def _pack_items(
    dst_buf: torch.Tensor,
    items: Sequence[_ChunkItem],
    region_views: Sequence[_RegionView | None],
) -> None:
    offset = 0
    for region_idx, block_len, blocks in items:
        view = region_views[region_idx]
        assert view is not None, f"Missing KV view for replicated region {region_idx}"
        k = len(blocks)
        nbytes = k * block_len
        idx = _make_index_tensor(blocks, view.u8.device)
        dst_slice = dst_buf[offset : offset + nbytes]
        if view.i64 is not None and offset % 8 == 0 and dst_slice.data_ptr() % 8 == 0:
            dst_2d = dst_slice.view(torch.int64).view(k, block_len // 8)
            torch.index_select(view.i64, 0, idx, out=dst_2d)
        else:
            dst_2d = dst_slice.view(k, block_len)
            torch.index_select(view.u8, 0, idx, out=dst_2d)
        offset += nbytes


def _unpack_items(
    src_buf: torch.Tensor,
    items: Sequence[_ChunkItem],
    region_views: Sequence[_RegionView | None],
) -> None:
    offset = 0
    for region_idx, block_len, blocks in items:
        view = region_views[region_idx]
        assert view is not None, f"Missing KV view for replicated region {region_idx}"
        k = len(blocks)
        nbytes = k * block_len
        idx = _make_index_tensor(blocks, view.u8.device)
        src_slice = src_buf[offset : offset + nbytes]
        if view.i64 is not None and offset % 8 == 0 and src_slice.data_ptr() % 8 == 0:
            src_2d = src_slice.view(torch.int64).view(k, block_len // 8)
            view.i64.index_copy_(0, idx, src_2d)
        else:
            src_2d = src_slice.view(k, block_len)
            view.u8.index_copy_(0, idx, src_2d)
        offset += nbytes


class ReplicatedKVDedupCoordinator:
    """Cross-rank consensus and intra-node fanout state machine for NIXL pulls.

    Every TP rank registers incoming requests in lockstep during
    ``start_load_kv``. During ``get_transfer_results``, a single CPU
    ``all_gather`` establishes identical completion / failure decisions across
    all TP ranks before any rank launches intra-node device fanout or releases
    blocks back to the scheduler.
    """

    def __init__(
        self,
        backend: ReplicatedFanoutBackend,
        *,
        max_chunk_bytes: int = DEFAULT_FANOUT_CHUNK_MB * 1024 * 1024,
    ) -> None:
        if max_chunk_bytes <= 0:
            raise ValueError(f"max_chunk_bytes must be > 0, got {max_chunk_bytes}")
        self.backend = backend
        self.max_chunk_bytes = max_chunk_bytes
        self._active_reqs: list[ReqId] = []
        self._active_set: set[ReqId] = set()
        self._local_state: dict[ReqId, int] = {}
        self._fanout_plans: dict[ReqId, FanoutPlan] = {}
        self._region_views: list[_RegionView | None] = []
        self._last_fanout_event: Any | None = None

    @property
    def active_req_count(self) -> int:
        return len(self._active_reqs)

    def set_region_views(self, views: list[_RegionView | None]) -> None:
        self._region_views = views

    def clear_region_views(self) -> None:
        self._region_views = []
        self._last_fanout_event = None

    def reset(self) -> None:
        self._active_reqs.clear()
        self._active_set.clear()
        self._local_state.clear()
        self._fanout_plans.clear()
        self._region_views = []
        self._last_fanout_event = None

    def register_req(self, req_id: ReqId) -> None:
        """Track a request that entered ``start_load_kv`` on all TP ranks."""
        if req_id not in self._active_set:
            self._active_reqs.append(req_id)
            self._active_set.add(req_id)
        self._local_state[req_id] = _STATE_IN_PROGRESS
        self._fanout_plans.pop(req_id, None)

    def set_fanout_plan(self, req_id: ReqId, plan: FanoutPlan | None) -> None:
        if req_id not in self._active_set:
            return
        if plan is not None and plan.entries:
            self._fanout_plans[req_id] = plan
        else:
            self._fanout_plans.pop(req_id, None)

    def has_fanout_plan(self, req_id: ReqId) -> bool:
        return req_id in self._fanout_plans

    def wait_prior_fanout_before_rdma(self) -> None:
        """Ensure any previous async fanout kernel finished before new RDMA writes."""
        event = self._last_fanout_event
        if event is None:
            return
        if not event.query():
            with gpu_sync_allowed():
                event.synchronize()
        self._last_fanout_event = None

    def record_local_outcomes(
        self, local_done: set[ReqId], local_failed: set[ReqId]
    ) -> tuple[set[ReqId], set[ReqId]]:
        """Latch local outcomes for tracked requests and pass untracked ones through."""
        passthrough_done: set[ReqId] = set()
        passthrough_failed: set[ReqId] = set()
        for req_id in local_done | local_failed:
            if req_id not in self._active_set:
                if req_id in local_done:
                    passthrough_done.add(req_id)
                if req_id in local_failed:
                    passthrough_failed.add(req_id)
                continue
            if req_id in local_failed:
                self._local_state[req_id] = _STATE_FAILED
            else:
                self._local_state[req_id] = (
                    _STATE_DONE_FANOUT
                    if req_id in self._fanout_plans
                    else _STATE_DONE_NO_FANOUT
                )
        return passthrough_done, passthrough_failed

    def resolve_consensus_and_fanout(
        self, block_lens: Sequence[int]
    ) -> ConsensusResult:
        """Synchronize completion status across TP ranks and fan out ready KV."""
        if not self._active_reqs:
            return ConsensusResult(set(), set(), [])

        local_states = torch.tensor(
            [self._local_state[req_id] for req_id in self._active_reqs],
            dtype=torch.int8,
        )
        all_states = self.backend.all_gather_states(local_states)

        done_recving: set[ReqId] = set()
        failed_recving: set[ReqId] = set()
        fanout_reqs: list[ReqId] = []
        remaining: list[ReqId] = []

        for idx, req_id in enumerate(self._active_reqs):
            col = all_states[:, idx]
            min_state = int(col.min().item())
            if min_state == _STATE_IN_PROGRESS:
                remaining.append(req_id)
                continue
            max_state = int(col.max().item())
            if max_state == _STATE_FAILED:
                done_recving.add(req_id)
                failed_recving.add(req_id)
            elif min_state == _STATE_DONE_FANOUT and max_state == _STATE_DONE_FANOUT:
                done_recving.add(req_id)
                fanout_reqs.append(req_id)
            elif (
                min_state == _STATE_DONE_NO_FANOUT
                and max_state == _STATE_DONE_NO_FANOUT
            ):
                done_recving.add(req_id)
            else:
                logger.error(
                    "Inconsistent NIXL replicated-KV dedup state across TP ranks "
                    "for request %s: %s; failing request safely.",
                    req_id,
                    col.tolist(),
                )
                done_recving.add(req_id)
                failed_recving.add(req_id)

        if fanout_reqs:
            all_entries = [
                entry
                for req_id in fanout_reqs
                for entry in self._fanout_plans[req_id].entries
            ]
            self._execute_fanout(all_entries, block_lens)

        for req_id in done_recving:
            self._active_set.discard(req_id)
            self._local_state.pop(req_id, None)
            self._fanout_plans.pop(req_id, None)
        self._active_reqs = remaining

        return ConsensusResult(
            done_recving=done_recving,
            failed_recving=failed_recving,
            fanout_reqs=fanout_reqs,
        )

    def _execute_fanout(
        self,
        entries: Sequence[FanoutEntry],
        block_lens: Sequence[int],
    ) -> None:
        world_size = self.backend.world_size
        my_rank = self.backend.rank
        rounds = _plan_fanout_rounds(
            entries, block_lens, world_size, self.max_chunk_bytes
        )
        if not rounds:
            return

        first_region = next(
            item[0] for rank_items in rounds[0] for item in rank_items
        )
        first_view = self._region_views[first_region]
        assert first_view is not None, f"Missing KV view for region {first_region}"
        device = first_view.u8.device

        for round_items in rounds:
            round_bytes = [
                sum(len(blocks) * block_len for _, block_len, blocks in items)
                for items in round_items
            ]
            active_ranks = [r for r, n in enumerate(round_bytes) if n > 0]
            if not active_ranks:
                continue
            if len(active_ranks) == 1:
                src = active_ranks[0]
                buf = torch.empty(round_bytes[src], dtype=torch.uint8, device=device)
                if my_rank == src:
                    _pack_items(buf, round_items[src], self._region_views)
                self.backend.broadcast_bytes(buf, src)
                if my_rank != src:
                    _unpack_items(buf, round_items[src], self._region_views)
                continue

            slot_bytes = round_up(max(round_bytes), 8)
            send_buf = torch.empty(slot_bytes, dtype=torch.uint8, device=device)
            recv_buf = torch.empty(
                (world_size, slot_bytes), dtype=torch.uint8, device=device
            )
            if round_items[my_rank]:
                _pack_items(send_buf, round_items[my_rank], self._region_views)
            self.backend.all_gather_bytes(recv_buf, send_buf)
            for peer in active_ranks:
                if peer == my_rank:
                    continue
                _unpack_items(recv_buf[peer], round_items[peer], self._region_views)

        if device.type == "cuda" and torch.cuda.is_available():
            event = torch.cuda.Event()
            event.record()
            self._last_fanout_event = event
