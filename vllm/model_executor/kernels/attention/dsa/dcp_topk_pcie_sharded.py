# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA-Graph-safe owner-sharded PCIe IPC workspace for DCP indexer top-k merge."""

from __future__ import annotations

import atexit
import contextlib
import os
from typing import Any

import torch
import torch.distributed as dist

from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from vllm.distributed.device_communicators.pcie_dma_pairwise import (
    _dev_idx,
    _wrap_bytes,
    close_cuda_ipc_slab,
    open_cuda_ipc_slab,
)
from vllm.distributed.device_communicators.pcie_ipc_envelope import StrategyCurve
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import init_logger
from vllm.model_executor.kernels.attention.dsa.dcp_topk_pcie_barrier import (
    pcie_publish_and_wait,
)
from vllm.model_executor.kernels.attention.dsa.dcp_topk_pcie_kernels import (
    _DEFAULT_BLOCK_SIZE,
    _PACK_SCATTER_DCP_TOPK_KERNEL,
)
from vllm.model_executor.kernels.attention.dsa.dcp_topk_pcie_owner_scatter import (
    _SCATTER_OWNER_FILTERED_DCP_TOPK_KERNEL,
    _UNPACK_OWNER_FILTERED_DCP_TOPK_KERNEL,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv

logger = init_logger(__name__)

MAX_PCIE_SHARDED_DCP_TOPK_ROWS = 512
_ALIGN = 256
_TOPOLOGY_CACHE: dict[str, bool] = {}
_WORKSPACE_CACHE: dict[
    tuple[str, int, int, bool], PCIeShardedDCPTopKWorkspace | None
] = {}


def dcp_topk_pcie_sharded_enabled() -> bool:
    """Whether CUDA-Graph-safe PCIe IPC sharded DCP top-k merge is enabled."""
    val = os.environ.get("VLLM_DCP_TOPK_PCIE_SHARDED", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


def is_pcie_sharded_topk_topology(group: Any, device: torch.device) -> bool:
    """Whether `group` is a single-node PCIe CUDA group with `world_size >= 2`."""
    w = getattr(group, "world_size", 0)
    cpu, name = getattr(group, "cpu_group", None), getattr(group, "unique_name", "")
    if not (
        current_platform.is_cuda() and device.type == "cuda" and w >= 2 and cpu and name
    ):
        return False
    if name in _TOPOLOGY_CACHE:
        return _TOPOLOGY_CACHE[name]
    dev_comm = getattr(group, "device_communicator", None)
    for attr in ("pcie_dma_ring", "fi_pcie_ipc_ag_comm"):
        comm = getattr(dev_comm, attr, None)
        if comm is not None and not getattr(comm, "disabled", True):
            _TOPOLOGY_CACHE[name] = True
            return True
    ok = False
    with contextlib.suppress(Exception):
        if all(in_the_same_node_as(cpu, source_rank=0)):
            phys = current_platform.visible_device_id_to_physical_device_id(
                _dev_idx(device)
            )
            ids: list[int] = [0] * w
            dist.all_gather_object(ids, phys, group=cpu)
            ok = len(set(ids)) == w and not current_platform.is_fully_connected(ids)
    _TOPOLOGY_CACHE[name] = ok
    return ok


class PCIeShardedDCPTopKWorkspace:
    """Double-buffered CUDA IPC owner-sharded inbox for DCP top-k merge."""

    def __init__(
        self,
        group: Any,
        device: torch.device,
        max_rows: int,
        topk: int,
        compact: bool = True,
    ) -> None:
        self.group = group
        self.rank, self.world_size = int(group.rank_in_group), int(group.world_size)
        if max_rows <= 0 or topk <= 0 or self.world_size < 2:
            raise ValueError(
                f"Invalid workspace args ({max_rows=}, {topk=}, W={self.world_size})"
            )
        self.device = torch.device(device)
        self.max_rows, self.topk = int(max_rows), int(topk)
        self.max_shard_rows = cdiv(self.max_rows, self.world_size)
        self.compact, self.use_pdl = (
            bool(compact),
            current_platform.is_arch_support_pdl(),
        )
        self.policy_curve: StrategyCurve[bool] | None = None
        self._closed, self._cudart = False, CudaRTLibrary()

        w, msr, mr, k = self.world_size, self.max_shard_rows, self.max_rows, self.topk
        flags_bytes = (w * 8 + _ALIGN - 1) & -_ALIGN
        out_flags_off = flags_bytes
        inbox_off = out_flags_off + flags_bytes
        inbox_bytes = 2 * w * msr * k * (4 if self.compact else 8)
        out_inbox_off = (inbox_off + inbox_bytes + _ALIGN - 1) & -_ALIGN
        out_inbox_bytes = 2 * mr * k * 4
        cnt_inbox_off = (out_inbox_off + out_inbox_bytes + _ALIGN - 1) & -_ALIGN
        cnt_inbox_bytes = 2 * mr * 4
        self._local_ptr, self._opened_peers, bases = open_cuda_ipc_slab(
            self._cudart,
            group.cpu_group,
            self.device,
            self.rank,
            w,
            cnt_inbox_off + cnt_inbox_bytes,
            label="PCIe sharded DCP top-k",
        )
        lp = self._local_ptr
        self.peer_flag_ptrs = torch.tensor(
            [b + self.rank * 8 for b in bases], dtype=torch.int64, device=self.device
        )
        self.local_flags = _wrap_bytes(lp, w * 8, self.device).view(torch.int64)
        self.write_seq = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self.out_peer_flag_ptrs = torch.tensor(
            [b + out_flags_off + self.rank * 8 for b in bases],
            dtype=torch.int64,
            device=self.device,
        )
        self.out_local_flags = _wrap_bytes(lp + out_flags_off, w * 8, self.device).view(
            torch.int64
        )
        self.out_write_seq = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self.peer_inbox_ptrs = torch.tensor(
            [b + inbox_off for b in bases], dtype=torch.int64, device=self.device
        )
        raw = _wrap_bytes(lp + inbox_off, inbox_bytes, self.device)
        self.inboxes = (
            raw.view(torch.int32).view(2, w, msr, k)
            if self.compact
            else raw.view(torch.float32).view(2, w, msr, k, 2)
        )
        self.peer_out_ptrs = torch.tensor(
            [b + out_inbox_off for b in bases], dtype=torch.int64, device=self.device
        )
        self.out_inboxes = (
            _wrap_bytes(lp + out_inbox_off, out_inbox_bytes, self.device)
            .view(torch.int32)
            .view(2, mr, k)
        )
        self.peer_cnt_ptrs = torch.tensor(
            [b + cnt_inbox_off for b in bases], dtype=torch.int64, device=self.device
        )
        self.cnt_inboxes = (
            _wrap_bytes(lp + cnt_inbox_off, cnt_inbox_bytes, self.device)
            .view(torch.int32)
            .view(2, mr)
        )
        self.local_topk_buf = torch.empty(
            (msr, k), dtype=torch.int32, device=self.device
        )

    def set_policy_curve(self, curve: StrategyCurve[bool] | None) -> None:
        self.policy_curve = curve

    def should_use(self, rows: int) -> bool:
        """Whether `rows` should use owner-sharded PCIe IPC over replicated AG."""
        if (
            self._closed
            or not (0 < rows <= self.max_rows)
            or not dcp_topk_pcie_sharded_enabled()
        ):
            return False
        if self.policy_curve is not None:
            return bool(self.policy_curve.lookup(rows))
        return rows >= self.world_size

    def merge(
        self,
        logits: torch.Tensor,
        topk_indices: torch.Tensor,
        cp_interleave: int,
        row_starts: torch.Tensor | None,
        score_bits: int,
        id_bits: int,
        *,
        wire_score_bits: int = 0,
        local_id_bits: int = 0,
        out: torch.Tensor | None = None,
        owner_filtered: bool = False,
    ) -> None:
        """Fused pack+scatter -> sys barrier -> sharded ping-pong top-k -> broadcast.

        When `owner_filtered` is True, each rank receives only the global top-k
        winners owned by its KV shard (padded with `-1`), reducing broadcast wire
        traffic by `world_size`x while keeping downstream DCP filtering exact.
        """
        from vllm.model_executor.kernels.attention.dsa.dcp_topk_pingpong_cutedsl import (  # noqa: E501
            stable_topk_from_pingpong_rank_major_cutedsl,
        )

        rows = topk_indices.shape[0]
        if rows == 0:
            return
        if self._closed:
            raise RuntimeError("PCIeShardedDCPTopKWorkspace is closed")
        assert 0 < rows <= self.max_rows, f"{rows=} exceeds {self.max_rows=}"
        shard_rows = cdiv(rows, self.world_size)
        _PACK_SCATTER_DCP_TOPK_KERNEL(
            logits,
            topk_indices,
            row_starts if row_starts is not None else topk_indices,
            self.peer_inbox_ptrs,
            self.write_seq,
            num_cols=logits.shape[1],
            num_rows=rows,
            shard_rows=shard_rows,
            max_shard_rows=self.max_shard_rows,
            my_rank=self.rank,
            world_size=self.world_size,
            compact=self.compact,
            wire_score_bits=wire_score_bits,
            local_id_bits=local_id_bits,
            cp_interleave=cp_interleave,
            has_row_starts=row_starts is not None,
            topk=self.topk,
            block_size=_DEFAULT_BLOCK_SIZE,
            launch_pdl=self.use_pdl,
        )
        pcie_publish_and_wait(
            self.peer_flag_ptrs,
            self.local_flags,
            self.write_seq,
            self.world_size,
            launch_pdl=self.use_pdl,
        )
        local_topk = self.local_topk_buf[:shard_rows]
        stable_topk_from_pingpong_rank_major_cutedsl(
            self.inboxes,
            self.write_seq,
            self.topk,
            out=local_topk,
            use_pdl=self.use_pdl,
            score_bits=wire_score_bits if self.compact else score_bits,
            id_bits=id_bits,
            local_id_bits=local_id_bits if self.compact else 0,
            cp_interleave=cp_interleave if self.compact else 1,
        )
        dst = topk_indices if out is None else out
        if owner_filtered and (self.topk & (self.topk - 1)) == 0 and dst.stride(1) == 1:
            _SCATTER_OWNER_FILTERED_DCP_TOPK_KERNEL(
                local_topk,
                self.peer_out_ptrs,
                self.peer_cnt_ptrs,
                self.out_write_seq,
                num_rows=rows,
                shard_rows=shard_rows,
                max_rows=self.max_rows,
                my_rank=self.rank,
                world_size=self.world_size,
                cp_interleave=cp_interleave,
                topk=self.topk,
                launch_pdl=self.use_pdl,
            )
            pcie_publish_and_wait(
                self.out_peer_flag_ptrs,
                self.out_local_flags,
                self.out_write_seq,
                self.world_size,
                launch_pdl=self.use_pdl,
            )
            _UNPACK_OWNER_FILTERED_DCP_TOPK_KERNEL(
                self.out_inboxes,
                self.cnt_inboxes,
                self.out_write_seq,
                dst,
                num_rows=rows,
                max_rows=self.max_rows,
                topk=self.topk,
                block_size=_DEFAULT_BLOCK_SIZE,
                launch_pdl=self.use_pdl,
            )
            return
        gathered = self.group.all_gather(local_topk, dim=0)
        dst.copy_(gathered[:rows])

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close_cuda_ipc_slab(
            self._cudart, self.device, self._local_ptr, self._opened_peers
        )
        self._local_ptr = 0


def get_pcie_sharded_dcp_topk_workspace(
    group: Any,
    device: torch.device,
    max_rows: int,
    topk: int,
    compact: bool = True,
    channel_id: int = 0,
) -> PCIeShardedDCPTopKWorkspace | None:
    if not dcp_topk_pcie_sharded_enabled():
        return None
    if not is_pcie_sharded_topk_topology(group, device):
        return None
    key = (group.unique_name, channel_id, int(topk), bool(compact))
    if key not in _WORKSPACE_CACHE:
        try:
            ws = PCIeShardedDCPTopKWorkspace(group, device, max_rows, topk, compact)
            _WORKSPACE_CACHE[key] = ws
            logger.info_once(
                "PCIe sharded DCP top-k (%s, rows=%d, shard=%d, k=%d, compact=%s).",
                key[0],
                ws.max_rows,
                ws.max_shard_rows,
                ws.topk,
                ws.compact,
            )
        except Exception as exc:
            logger.warning_once(
                "PCIe sharded DCP top-k unavailable (%s): %s", key[0], exc
            )
            _WORKSPACE_CACHE[key] = None
    return _WORKSPACE_CACHE[key]


def lookup_pcie_sharded_dcp_topk_workspace(
    group: Any, topk: int, compact: bool, channel_id: int = 0
) -> PCIeShardedDCPTopKWorkspace | None:
    name = getattr(group, "unique_name", "")
    if not name or not dcp_topk_pcie_sharded_enabled():
        return None
    return _WORKSPACE_CACHE.get((name, channel_id, int(topk), bool(compact)))


def iter_pcie_sharded_dcp_topk_workspaces(
    group_name: str | None = None,
    topk: int | None = None,
    compact: bool | None = None,
) -> list[PCIeShardedDCPTopKWorkspace]:
    return [
        ws
        for (g, _, k, c), ws in _WORKSPACE_CACHE.items()
        if ws
        and not ws._closed
        and (group_name in (None, g))
        and (topk in (None, k))
        and (compact in (None, c))
    ]


def close_pcie_sharded_dcp_topk_workspaces(group_name: str | None = None) -> None:
    for key in [k for k in _WORKSPACE_CACHE if group_name in (None, k[0])]:
        if (ws := _WORKSPACE_CACHE.pop(key, None)) is not None:
            ws.close()
    for name in [n for n in _TOPOLOGY_CACHE if group_name in (None, n)]:
        _TOPOLOGY_CACHE.pop(name, None)


atexit.register(close_pcie_sharded_dcp_topk_workspaces)
