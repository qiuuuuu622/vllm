# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepared FlashInfer b12x PCIe IPC DCP All-to-All wrapper for SM12x."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import init_logger
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator

logger = init_logger(__name__)

_SUPPORTED_WORLD_SIZES = (2, 4, 8, 9, 10, 12, 16)
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)
_SUPPORTED_GATHER_DTYPES = (torch.float16, torch.bfloat16, torch.float8_e4m3fn)
# Bound per-rank PCIe IPC staging memory (~72 MiB at 512x64x576 bf16).
MAX_B12X_PCIE_DCP_A2A_TOKENS = 512
# Dual-socket PCIe TP8 low-batch ceiling where b12x beats 3-step FlashInfer IPC.
TP8_LOW_BATCH_MAX_TOKENS = 16


@dataclass(frozen=True, slots=True)
class _ChannelKey:
    group: Any
    device: torch.device
    total_heads: int
    head_dim: int
    query_head_dim: int
    dtype: torch.dtype
    query_dtype: torch.dtype
    max_batch_size: int


_CHANNEL_CACHE: dict[_ChannelKey, B12xPcieDcpA2A] = {}
_INTRA_NODE_CACHE: dict[Any, bool] = {}


def _normalize_device(device: torch.device | int | str) -> torch.device:
    dev = (
        torch.device("cuda", device)
        if isinstance(device, int)
        else torch.device(device)
    )
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.accelerator.current_device_index())
    return dev


def _load_b12x_pcie_dcp() -> tuple[Any, Any, Any] | None:
    try:
        from b12x.comm import pcie
        from b12x.comm.pcie._dcp_preparation import prepare_call
        from b12x.preparation import PreparationSession
    except ImportError:
        return None
    if not hasattr(pcie, "DcpAllToAll"):
        return None
    return pcie, prepare_call, PreparationSession


def _is_intra_node_group(group: GroupCoordinator) -> bool:
    cached = _INTRA_NODE_CACHE.get(group)
    if cached is None:
        cached = all(in_the_same_node_as(group.cpu_group, source_rank=0))
        _INTRA_NODE_CACHE[group] = cached
    return cached


def _is_supported_bhd_layout(tensor: torch.Tensor) -> bool:
    if tensor.ndim != 3 or int(tensor.stride(2)) != 1:
        return False
    batch, heads, head_dim = (int(v) for v in tensor.shape)
    sb, sh, _ = (int(v) for v in tensor.stride())
    return (sb == heads * head_dim and sh == head_dim) or (
        sb == head_dim and sh >= batch * head_dim and sh % 8 == 0
    )


def _in_tp8_pcie_ipc_midband(
    group: GroupCoordinator, num_tokens: int, width: int, dtype: torch.dtype, rs: bool
) -> bool:
    """Whether TP8 mid-batch should route to FlashInfer 4+4 PCIe IPC."""
    if group.world_size != 8 or num_tokens <= TP8_LOW_BATCH_MAX_TOKENS:
        return False
    comm_attr, ws_attr, rows_attr = (
        ("fi_pcie_ipc_ar_comm", "rs_workspace", "rs_max_rows")
        if rs
        else ("fi_pcie_ipc_ag_comm", "workspace", "max_rows")
    )
    comm = getattr(getattr(group, "device_communicator", None), comm_attr, None)
    ws_dtype, max_rows = getattr(comm, "dtype", None), getattr(comm, rows_attr, None)
    if (
        envs.VLLM_BATCH_INVARIANT
        or comm is None
        or getattr(comm, "disabled", True) is not False
        or getattr(comm, ws_attr, None) is None
        or not isinstance(ws_dtype, torch.dtype)
        or not isinstance(max_rows, dict)
    ):
        return False
    row_bytes = width * dtype.itemsize
    if dtype != ws_dtype and (rs or row_bytes % ws_dtype.itemsize != 0):
        return False
    rows = max_rows.get(row_bytes // ws_dtype.itemsize, 0)
    return isinstance(rows, int) and not isinstance(rows, bool) and num_tokens <= rows


class B12xPcieDcpA2A:
    """Prepared b12x PCIe IPC channel for intra-node MLA DCP collectives."""

    def __init__(
        self,
        spec: _ChannelKey,
        *,
        is_lse_base_on_e: bool = True,
        deps: tuple[Any, Any, Any] | None = None,
    ) -> None:
        resolved = _load_b12x_pcie_dcp() if deps is None else deps
        if resolved is None:
            raise RuntimeError("b12x.comm.pcie.DcpAllToAll is unavailable")
        pcie, prepare_call, session_cls = resolved

        dev, total_h = spec.device, spec.total_heads
        hd, qd = spec.head_dim, spec.query_head_dim
        dt, qdt = spec.dtype, spec.query_dtype
        hpr = total_h // spec.group.world_size
        self.spec, self.device = spec, dev
        self.total_heads, self.heads_per_rank = total_h, hpr
        self.head_dim, self.query_head_dim = hd, qd
        self.dtype, self.max_batch_size = dt, spec.max_batch_size

        # stream_affine=False lets eager warmup (default stream) and CUDA graph
        # capture/replay (capture stream) share one serialized channel via
        # b12x's device-owned epoch counter.
        self.runtime = pcie.DcpAllToAll.from_exchange_group(
            exchange_group=spec.group.device_group,
            device=dev,
            max_batch_size=spec.max_batch_size,
            total_heads=total_h,
            head_dim=hd,
            query_head_dim=qd,
            stream_affine=False,
        )
        self.session = session_cls(device=dev, autotune=False)

        lse_call = {
            "partial_output": torch.zeros((1, total_h, hd), dtype=dt, device=dev),
            "partial_lse": torch.zeros((1, total_h), dtype=torch.float32, device=dev),
            "out": torch.empty((1, hpr, hd), dtype=dt, device=dev),
            "is_lse_base_on_e": is_lse_base_on_e,
        }
        gather_call = {
            "local_input": torch.zeros((1, hpr, qd), dtype=qdt, device=dev),
            "out": torch.empty((1, total_h, qd), dtype=qdt, device=dev),
        }
        self.lse_plan, self.gather_plan = (
            pcie.plan(
                pcie.query_from_runtime(self.runtime, surface=s, call=c),
                runtime=self.runtime,
            )
            for s, c in (
                ("DcpAllToAll.lse_reduce_scatter", lse_call),
                ("DcpAllToAll.all_gather_heads", gather_call),
            )
        )
        self.prepared = self.session.prepare(
            tuple(
                p.request(name=n, prepare_call=lambda st, c=c: prepare_call(st, **c))
                for p, n, c in (
                    (self.lse_plan, "b12x_pcie_dcp_lse_reduce_scatter", lse_call),
                    (self.gather_plan, "b12x_pcie_dcp_all_gather_heads", gather_call),
                )
            )
        )
        if dev.type == "cuda":
            torch.accelerator.synchronize(dev)
        logger.info_once("Initialized b12x PCIe DCP A2A: %s", spec)

    def should_combine(
        self,
        partial_output: torch.Tensor,
        partial_lse: torch.Tensor,
        *,
        prefer_pcie_ipc_midband: bool = False,
    ) -> bool:
        b = partial_output.shape[0] if partial_output.ndim == 3 else 0
        if not (
            0 < b <= self.max_batch_size
            and partial_output.shape[1:] == (self.total_heads, self.head_dim)
            and partial_output.dtype == self.dtype
            and partial_output.device == self.device
            and partial_lse.device == self.device
            and partial_lse.shape == (b, self.total_heads)
        ):
            return False
        w = self.heads_per_rank * self.head_dim
        return not (
            prefer_pcie_ipc_midband
            and _in_tp8_pcie_ipc_midband(self.spec.group, b, w, self.dtype, True)
        )

    def should_gather_query(
        self, query: torch.Tensor, *, prefer_pcie_ipc_midband: bool = False
    ) -> bool:
        b = query.shape[0] if query.ndim == 3 else 0
        if not (
            0 < b <= self.max_batch_size
            and query.shape[1:] == (self.heads_per_rank, self.query_head_dim)
            and query.dtype in _SUPPORTED_GATHER_DTYPES
            and (query.shape[2] * query.element_size()) % 16 == 0
            and query.device == self.device
        ):
            return False
        w = self.heads_per_rank * self.query_head_dim
        return not (
            prefer_pcie_ipc_midband
            and _in_tp8_pcie_ipc_midband(self.spec.group, b, w, query.dtype, False)
        )

    def lse_reduce_scatter(
        self,
        partial_output: torch.Tensor,
        partial_lse: torch.Tensor,
        *,
        is_lse_base_on_e: bool = True,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not _is_supported_bhd_layout(partial_output):
            partial_output = partial_output.contiguous()
        partial_lse = partial_lse.to(torch.float32).contiguous()
        return self.runtime.lse_reduce_scatter(
            partial_output,
            partial_lse,
            out=out,
            plan=self.lse_plan,
            is_lse_base_on_e=is_lse_base_on_e,
        )

    def all_gather_heads(
        self, local_input: torch.Tensor, *, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.runtime.all_gather_heads(
            local_input.contiguous(), out=out, plan=self.gather_plan
        )

    def close(self) -> None:
        if self.runtime is not None:
            if self.device.type == "cuda":
                torch.accelerator.synchronize(self.device)
            self.runtime.close()
            self.prepared.close()
            self.session.close()
            self.runtime = None


def get_b12x_pcie_dcp_a2a(
    group: GroupCoordinator,
    device: torch.device | int | str,
    *,
    total_heads: int,
    head_dim: int,
    query_head_dim: int,
    dtype: torch.dtype,
    query_dtype: torch.dtype | None = None,
    max_num_tokens: int,
    is_lse_base_on_e: bool = True,
) -> B12xPcieDcpA2A | None:
    """Return a cached b12x PCIe IPC DCP A2A channel when eligible, else None."""
    if not envs.VLLM_USE_B12X_PCIE_DCP_A2A or not current_platform.is_cuda():
        return None
    q_dtype = dtype if query_dtype is None else query_dtype
    max_batch = min(int(max_num_tokens), MAX_B12X_PCIE_DCP_A2A_TOKENS)
    if (
        group.world_size not in _SUPPORTED_WORLD_SIZES
        or group.device_group is None
        or group.cpu_group is None
        or min(max_batch, total_heads, head_dim, query_head_dim) <= 0
        or dtype not in _SUPPORTED_DTYPES
        or q_dtype not in _SUPPORTED_GATHER_DTYPES
        or total_heads % group.world_size != 0
        or head_dim % 8 != 0
        or query_head_dim % 8 != 0
        or (query_head_dim * q_dtype.itemsize) % 16 != 0
    ):
        return None

    dev = _normalize_device(device)
    deps = _load_b12x_pcie_dcp()
    if deps is None:
        logger.warning_once(
            "VLLM_USE_B12X_PCIE_DCP_A2A=1 requested, "
            "but b12x DcpAllToAll is unavailable."
        )
        return None
    if not deps[0].is_supported(dev):
        return None
    if not _is_intra_node_group(group):
        logger.warning_once(
            "VLLM_USE_B12X_PCIE_DCP_A2A=1 requires an intra-node DCP group."
        )
        return None

    spec = _ChannelKey(
        group, dev, total_heads, head_dim, query_head_dim, dtype, q_dtype, max_batch
    )
    channel = _CHANNEL_CACHE.get(spec)
    if channel is None:
        channel = B12xPcieDcpA2A(spec, is_lse_base_on_e=is_lse_base_on_e, deps=deps)
        _CHANNEL_CACHE[spec] = channel
    return channel


def clear_b12x_pcie_dcp_a2a_cache() -> None:
    """Clear cached channels and intra-node checks."""
    _CHANNEL_CACHE.clear()
    _INTRA_NODE_CACHE.clear()
